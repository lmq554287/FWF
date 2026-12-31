from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import time
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

from .c_core import CCore
from .admission import ResourceAdmission
from .atomic_io import write_json_atomic
from .blade_case import case_revision
from .config import deep_update, load_config
from .geometry import (
    MESH_LABELS,
    SHAPE_LABELS,
    ParametricModel,
    SceneLine,
    TurbineParameters,
    apply_model_to_config,
    build_model,
)

from .run_history import RunHistoryWindow
from .runtime_forecast import estimate_coupled_runtime, format_duration
from .image_window import ImageWindowManager
from .job_runner import (
    JobManager,
    active_jobs,
    cancel_active_job,
    case_has_live_job,
    paused_jobs,
)
from .solver_control import (
    prepare_resume,
    request_pause,
    update_pause_status,
)
from .startup_ui import StartupSplash
from .memory import check as memory_check
from .memory import gb
from .openfoam_adapter import detect_openfoam
from .openfoam_case import (
    background_cell_for_target,
    generator_revision,
)
from .ogrid3d import (
    MIN_TARGET_CELLS as TURBULENT_TARGET_MIN,
    N_RAD,
    N_WEDGE,
    o_grid_counts,
)
from .result_archive import archive_completed_case
from .viewer3d_raster import MeshView
from .blade_wall_mesh import plan_blade_wall_mesh
from .ui_controller import (
    UI_LANE_CONTROL,
    UI_LANE_HORIZONTAL,
    UI_LANE_VERTICAL,
    UiCommandBus,
    blade_audit_summary,
    centered_geometry,
    job_progress_text,
    resolve_blade_audit_artifact,
    resolve_view_artifact,
    resolve_existing_mesh_preview,
    resolve_live_mesh_preview,
    result_branch,
    status_matches_run_key,
    status_with_case_run_key,
)
from .run_contract import (
    RunSpec,
    RunSpecError,
    build_vof_run_key,
)
from . import single_instance as _single_instance
from .vof_physics import VofPhysicsError, VofPhysicsSettings
from .vawt_geometry import (
    VawtModel,
    VawtRotorParameters,
    build_vawt_model,
)
from .vawt_case import (
    VAWT_MESH_IMAGE,
    VAWT_TORQUE_IMAGE,
    VAWT_WAKE_IMAGE,
    VawtCaseSpec,
)
from .workspace_mode import (
    MODE_LABELS,
    VERTICAL_STUDY_MODES,
    TurbineAxis,
    WorkspaceState,
)


_window_recovery_bounds = _single_instance.window_recovery_bounds
_window_visible_fraction = _single_instance.window_visible_fraction


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASE_CONFIG = load_config(ROOT / "configs" / "oc3_hywind.json")

BG = "#0b1016"
PANEL = "#121a23"
PANEL_2 = "#172230"
LINE = "#263546"
TEXT = "#e7eef7"
MUTED = "#8fa1b6"
BLUE = "#5aa7ff"
GREEN = "#54d49a"
AMBER = "#ffc45c"
RED = "#ff7a7a"

VERTICAL_MESH_DEFAULTS = {
    "vertical_teaching": 260_000,
    "vertical_real": 2_400_000,
    "vertical_alm": 300_000,
}

# Target-cell slider. The ceiling is the VOF case validated on this machine:
# 923,922 cells solved in 615 s and rendered at a 0.88 GB peak.  The planner
# still uses a coarse background + graded wake box, so the slider only sets a
# budget, not a uniform cell size.
MESH_TARGET_MIN = 30000
MESH_TARGET_MAX = 930000
MESH_TARGET_STEP = 1000
MESH_TARGET_DEFAULT = 62000
TURBULENT_TARGET_MAX = 100000
TURBULENT_TARGET_DEFAULT = 70000
WAKE_CELL_THRESHOLD_M = 4.0
GRADED_WAKE_TARGET_MIN = 200_000

# VOF demo: 440k cells on a 600x360x440 m domain.  Roughly 10 min per
# simulated second on one core, so the default run is deliberately short.
VOF_RPM = 12.0
VOF_END_TIME = 2.0
VOF_MESH_TARGET_MIN = 800_000
VOF_MESH_TARGET_MAX = 1_200_000
VOF_MESH_TARGET_STEP = 10_000
VOF_MESH_TARGET_DEFAULT = 930_000
# 4 ranks measured 3.1x faster with bit-identical results; 2 ranks only 1.1x.
VOF_CORES = 4
# Sensible hull scales per shape. Switching the radio button used to keep the
# spar values, so a barge inherited a 120 m draft and the 3D view read as a
# sheared box.
SHAPE_DEFAULTS = {
    "spar": (9.4, 120.0),
    "semi": (60.0, 24.0),
    "barge": (50.0, 14.0),
}


def _json_dict(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _first_number(status: dict, *keys: str) -> float:
    """Read a metric across legacy and current status key spellings."""
    for key in keys:
        value = status.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _case_job_id(case_dir: Path) -> str:
    for name in ("job_control.json", "job_status.json"):
        value = _json_dict(Path(case_dir) / name).get("job_id")
        if value:
            return str(value)
    return ""


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Publish a complete input snapshot without exposing a partial JSON file."""
    write_json_atomic(path, payload)


def _desktop_window_geometry(
    screen_width: int,
    screen_height: int,
) -> tuple[int, int, int, int]:
    """Return a DPI-aware main-window rectangle that stays on screen."""
    width = max(720, min(1440, int(screen_width) - 60))
    height = max(560, min(920, int(screen_height) - 90))
    x = max(0, (int(screen_width) - width) // 2)
    y = max(0, (int(screen_height) - height) // 3)
    return width, height, x, y


def _restore_existing_window(window: int) -> None:
    """Restore, reposition and foreground an existing desktop window."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.RECT),
    ]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.SystemParametersInfoW.argtypes = [
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    user32.SystemParametersInfoW.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.BOOL,
    ]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.SetFocus.argtypes = [wintypes.HWND]
    user32.SetFocus.restype = wintypes.HWND

    hwnd = wintypes.HWND(window)
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    rect = wintypes.RECT()
    work = wintypes.RECT()
    has_rect = user32.GetWindowRect(hwnd, ctypes.byref(rect))
    has_work = user32.SystemParametersInfoW(
        0x0030,  # SPI_GETWORKAREA
        0,
        ctypes.byref(work),
        0,
    )
    if has_rect and has_work:
        current = (rect.left, rect.top, rect.right, rect.bottom)
        area = (work.left, work.top, work.right, work.bottom)
        recovered = _window_recovery_bounds(current, area)
        if recovered is not None:
            left, top, right, bottom = recovered
            swp_showwindow = 0x0040
            hwnd_topmost = wintypes.HWND(-1)
            # A short topmost pulse works even when Windows rejects focus
            # transfer from a just-started second process.
            user32.SetWindowPos(
                hwnd,
                hwnd_topmost,
                left,
                top,
                right - left,
                bottom - top,
                swp_showwindow,
            )
        else:
            # The window is already on-screen; pulse topmost without moving
            # or resizing it so a second launcher can still surface it.
            user32.SetWindowPos(
                hwnd,
                wintypes.HWND(-1),
                0,
                0,
                0,
                0,
                0x0040 | 0x0002 | 0x0001,
            )
            user32.SetWindowPos(
                hwnd,
                wintypes.HWND(-2),
                0,
                0,
                0,
                0,
                0x0040 | 0x0002 | 0x0001,
            )
    foreground = user32.GetForegroundWindow()
    foreground_thread = (
        user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
    )
    current_thread = kernel32.GetCurrentThreadId()
    attached = bool(
        foreground_thread
        and foreground_thread != current_thread
        and user32.AttachThreadInput(current_thread, foreground_thread, True)
    )
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(current_thread, foreground_thread, False)


def _close_single_instance(handle: int | None) -> None:
    """Release a mutex handle returned by ``_acquire_single_instance``."""
    if os.name != "nt" or not handle:
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(wintypes.HANDLE(int(handle)))


def _acquire_single_instance(
    *,
    mutex_name: str = "Local\\FloatingWindFrameworkDesktop",
    window_title: str = "Floating Wind Framework — Desktop",
    wait_seconds: float = 3.0,
):
    """Return a live mutex handle, or ``None`` if the UI is already running.

    During a second launch the first process may still be constructing Tk. In
    that interval the mutex exists before a window can be found. Poll briefly
    instead of silently discarding the second launch, and retry mutex
    acquisition so a failed first process cannot force the user to click
    repeatedly.
    """
    if os.name != "nt":
        return object()
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND

    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    while True:
        handle = kernel32.CreateMutexW(None, False, mutex_name)
        if not handle:
            raise OSError(
                ctypes.get_last_error(),
                "CreateMutexW failed",
            )
        if ctypes.get_last_error() != 183:
            value = ctypes.cast(
                handle,
                ctypes.c_void_p,
            ).value
            if not value:
                kernel32.CloseHandle(handle)
                raise OSError("CreateMutexW returned a null handle")
            return int(value)

        kernel32.CloseHandle(handle)
        window = user32.FindWindowW(None, window_title)
        if window:
            _restore_existing_window(int(window))
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.05)


class DesktopApp:
    def __init__(
        self,
        root: tk.Tk,
        startup_progress=None,
    ):
        self.root = root
        self._startup_progress_callback = startup_progress
        self.root.title("Floating Wind Framework — Desktop")
        try:
            self.root.iconbitmap(
                default=str(ROOT / "packaging" / "FWF.ico")
            )
        except tk.TclError:
            pass
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        window_w, window_h, window_x, window_y = (
            _desktop_window_geometry(screen_w, screen_h)
        )
        self.root.geometry(
            f"{window_w}x{window_h}"
            f"+{window_x}+{window_y}"
        )
        self.root.minsize(min(920, window_w), min(640, window_h))
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.running = False
        self.job_windows: dict[str, dict] = {}
        self._last_job_stage: dict[str, str] = {}
        self._external_job: tuple[Path, dict] | None = None
        self._paused_job: tuple[Path, dict] | None = None
        self._adopted_external_key: str | None = None
        self.pending_vawt_jobs: list[dict] = []
        self._pending_dispatch_job: str | None = None
        self.workspace = WorkspaceState()
        self.turbine_axis = self.workspace.axis.value
        self.simulation_mode = self.workspace.active_mode
        self.last_single_mode = "laminar"
        self.last_vertical_mode = self.workspace.vertical_mode
        self.mesh_options: dict[str, float | int | str] = {}
        self.vof_mesh_target_cells = VOF_MESH_TARGET_DEFAULT
        self._vof_parameters_restored = False
        self.last_cfd_status: dict | None = None
        self.last_case_dir: Path | None = None
        self.results_by_mode: dict[str, tuple[Path, dict]] = {}
        self._result_window: tk.Toplevel | None = None
        self.images = ImageWindowManager(root, BG, PANEL, MUTED)
        self.admission = ResourceAdmission(max_jobs=2)
        job_python = self._job_python()
        self.job_lanes = {
            TurbineAxis.HORIZONTAL.value: JobManager(job_python, ROOT),
            "vertical_teaching": JobManager(job_python, ROOT),
            "vertical_real": JobManager(job_python, ROOT),
            "vertical_alm": JobManager(job_python, ROOT),
        }
        # Backward-compatible alias for the original horizontal workflow.
        self.jobs = self.job_lanes[TurbineAxis.HORIZONTAL.value]
        self.ui_commands = UiCommandBus()
        self._ui_dispatch_scheduled = False
        self.model: ParametricModel | None = None
        self._model_key: tuple | None = None
        self.vawt_model: VawtModel | None = None
        self._vawt_model_key: tuple | None = None
        self._vawt_model_job: str | None = None
        self.vawt_last_status: dict | None = None
        self.entries: dict[str, tk.Entry] = {}
        self.cards: dict[str, tk.Label] = {}
        self.card_labels: dict[str, tk.Label] = {}
        self.shape_var = tk.StringVar(value="spar")
        self._last_shape = "spar"
        self.core: CCore | None = None
        self.core_error = ""
        self._startup_progress("正在初始化计算核心", 0)
        try:
            self.core = CCore()
        except Exception as error:  # noqa: BLE001
            self.core_error = str(error)
        self._startup_progress(
            "计算核心已就绪" if self.core else "计算核心检查完成（降级）",
            1,
        )
        self.openfoam = detect_openfoam()
        self._startup_progress("运行环境检查完成", 2)

        self._build_ui()
        self._startup_progress("界面资源加载完成", 3)
        self._refresh_status()
        self._startup_progress("服务状态同步完成", 4)
        self.refresh_model(show_errors=False)
        self._startup_progress("模型与网格参数已同步", 5)
        self.root.after(200, self._drain_jobs)
        self.root.after(350, self._poll_external_job)
        self.root.bind("<Control-r>", lambda _event: self._request_ui("run"))
        self.root.bind("<Control-h>", lambda _event: self.open_history())
        self.root.bind_all(
            "<Control-KeyPress-1>",
            lambda _event: self._request_ui(
                "set_axis",
                axis=TurbineAxis.HORIZONTAL.value,
            ),
        )
        self.root.bind_all(
            "<Control-KeyPress-2>",
            lambda _event: self._request_ui(
                "set_axis",
                axis=TurbineAxis.VERTICAL.value,
            ),
        )

    def _startup_progress(self, text: str, completed_steps: int) -> None:
        callback = self._startup_progress_callback
        if callback is None:
            return
        try:
            callback(completed_steps, text)
        except Exception:  # noqa: BLE001
            pass

    def _request_ui(self, action: str, **payload) -> None:
        """Event-handler layer: enqueue intent without mutating UI state."""
        if action == "set_axis":
            lane = UI_LANE_CONTROL
        elif action in ("set_group", "set_mode"):
            lane = UI_LANE_HORIZONTAL
        elif action == "set_vertical_mode":
            lane = UI_LANE_VERTICAL
        else:
            lane = (
                UI_LANE_VERTICAL
                if getattr(
                    self,
                    "turbine_axis",
                    TurbineAxis.HORIZONTAL.value,
                )
                == TurbineAxis.VERTICAL.value
                else UI_LANE_HORIZONTAL
            )
        self.ui_commands.post(action, lane=lane, **payload)
        if not self._ui_dispatch_scheduled:
            self._ui_dispatch_scheduled = True
            self.root.after_idle(self._drain_ui_commands)

    def _drain_ui_commands(self) -> None:
        """Single UI-thread command consumer, bounded per scheduler tick."""
        self._ui_dispatch_scheduled = False
        for lane, command in self.ui_commands.drain(limit=9):
            try:
                if command.action == "set_axis":
                    self._set_axis(
                        str(command.payload.get("axis", "horizontal"))
                    )
                elif command.action == "set_group":
                    self._set_group(str(command.payload.get("group", "single")))
                elif command.action == "set_mode":
                    self._set_mode(str(command.payload.get("mode", "laminar")))
                elif command.action == "set_vertical_mode":
                    self._set_vertical_mode(
                        str(
                            command.payload.get(
                                "mode",
                                "vertical_teaching",
                            )
                        )
                    )
                elif command.action == "run":
                    self.run_simulation()
                elif command.action == "pause_job":
                    self._pause_current_job()
                elif command.action == "resume_job":
                    self._resume_current_job()
                elif command.action == "view_mesh":
                    self.prepare_mesh_view()
                elif command.action == "view_cloud":
                    self.open_cloud_map()
                elif command.action == "view_result":
                    self.open_result_data()
            except Exception as error:  # noqa: BLE001
                self._log(
                    f"界面命令处理失败（{lane}/{command.action}）：{error}"
                )
        if self.ui_commands.qsize() and self.root.winfo_exists():
            self._ui_dispatch_scheduled = True
            self.root.after_idle(self._drain_ui_commands)

    def _label(self, parent, text, size=10, color=TEXT, bold=False, **kwargs):
        return tk.Label(
            parent,
            text=text,
            bg=parent["bg"],
            fg=color,
            font=("Microsoft YaHei UI", size, "bold" if bold else "normal"),
            **kwargs,
        )

    def _close_window(self, attribute: str) -> None:
        window = getattr(self, attribute, None)
        if window is not None and window.winfo_exists():
            window.destroy()
        setattr(self, attribute, None)

    def _on_close(self) -> None:
        """Close the client while making an active background job explicit."""
        busy = None
        managers = list(getattr(self, "job_lanes", {}).values())
        legacy_jobs = getattr(self, "jobs", None)
        if legacy_jobs is not None and all(
            legacy_jobs is not manager for manager in managers
        ):
            managers.append(legacy_jobs)
        for jobs in managers:
            busy = jobs.busy_key()
            if busy is not None:
                break
        if busy is not None and not messagebox.askyesno(
            "后台计算仍在运行",
            "关闭主界面不会终止后台 OpenFOAM 计算，"
            "但你将暂时失去进度窗口和结果通知。\n"
            "确定关闭界面吗？",
            parent=self.root,
        ):
            return
        images = getattr(self, "images", None)
        if images is not None:
            images.close_all()
        self.root.destroy()

    def _panel(self, parent):
        frame = tk.Frame(parent, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        return frame

    def _entry(self, parent, key, default, unit, row, column):
        cell = tk.Frame(parent, bg=parent["bg"])
        cell.grid(row=row, column=column, sticky="ew", padx=4, pady=3)
        self._label(cell, f"{key}", 9, MUTED).pack(anchor="w")
        line = tk.Frame(cell, bg=parent["bg"])
        line.pack(fill="x", pady=(4, 0))
        entry = tk.Entry(
            line,
            bg="#0c141d",
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=BLUE,
            font=("Cascadia Code", 10),
        )
        entry.insert(0, str(default))
        entry.pack(side="left", fill="x", expand=True, ipady=4)
        self._label(line, unit, 8, "#64748b").pack(side="left", padx=(6, 0))
        self.entries[key] = entry
        return entry

    def _vertical_entry(
        self,
        parent,
        key,
        default,
        unit,
        row,
        column,
    ):
        cell = tk.Frame(parent, bg=parent["bg"])
        cell.grid(row=row, column=column, sticky="ew", padx=4, pady=3)
        self._label(cell, key, 9, MUTED).pack(anchor="w")
        line = tk.Frame(cell, bg=parent["bg"])
        line.pack(fill="x", pady=(4, 0))
        entry = tk.Entry(
            line,
            bg="#0c141d",
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=BLUE,
            font=("Cascadia Code", 10),
        )
        entry.insert(0, str(default))
        entry.pack(side="left", fill="x", expand=True, ipady=4)
        self._label(line, unit, 8, "#64748b").pack(
            side="left",
            padx=(6, 0),
        )
        self.vertical_entries[key] = entry
        return entry

    def _build_ui(self):
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True, padx=24, pady=(18, 14))

        header = tk.Frame(shell, bg=BG)
        header.pack(fill="x", pady=(0, 12))
        header.grid_columnconfigure(0, weight=1)
        header.grid_columnconfigure(1, weight=0)
        titles = tk.Frame(header, bg=BG)
        titles.configure(width=760, height=98)
        titles.grid_propagate(False)
        titles.grid(row=0, column=0, sticky="w")
        self._header_logo = self._load_header_logo(titles)
        title_copy = tk.Frame(titles, bg=BG)
        title_copy.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self._label(
            title_copy,
            "FLOATING WIND FRAMEWORK / v0.2",
            9,
            BLUE,
            True,
        ).pack(anchor="w")
        self._label(
            title_copy,
            "浮式风机耦合仿真",
            24,
            TEXT,
            True,
        ).pack(anchor="w", pady=(3, 1))
        self.header_subtitle = self._label(
            title_copy,
            "统一几何 · NREL 5 MW 三叶片 · VOF 波浪 · MRF 风轮 · 6DOF",
            10,
            MUTED,
        )
        self.header_subtitle.pack(anchor="w")
        status = tk.Frame(header, bg=BG)
        status.configure(width=236, height=92)
        status.grid_propagate(False)
        status.grid(row=0, column=1, sticky="e")
        self.core_badge = self._label(status, "C core · checking", 9, MUTED, True)
        self.core_badge.pack(anchor="e", pady=2)
        self.openfoam_badge = self._label(status, "OpenFOAM · checking", 9, MUTED, True)
        self.openfoam_badge.pack(anchor="e", pady=2)
        self.geometry_badge = self._label(
            status,
            "Geometry · checking",
            9,
            MUTED,
            True,
        )
        self.geometry_badge.pack(anchor="e", pady=2)

        axis_bar = tk.Frame(
            shell,
            bg="#0e161f",
            highlightbackground=LINE,
            highlightthickness=1,
        )
        axis_bar.pack(fill="x", pady=(0, 12))
        axis_copy = tk.Frame(axis_bar, bg="#0e161f")
        axis_copy.pack(side="left", fill="y", padx=12, pady=7)
        self._label(axis_copy, "风机构型", 9, MUTED, True).pack(anchor="w")
        self.axis_mode_note = self._label(
            axis_copy,
            "顶层工作空间 · Ctrl+1 水平轴 / Ctrl+2 垂直轴",
            8,
            "#6f8297",
        )
        self.axis_mode_note.pack(anchor="w", pady=(2, 0))

        top_actions = tk.Frame(axis_bar, bg="#0e161f")
        top_actions.pack(side="right", padx=9, pady=6)
        self.history_button = tk.Button(
            top_actions,
            text="历史记录 · 全部模式",
            command=self.open_history,
            bg="#16222f",
            fg=BLUE,
            activebackground="#1d2c3c",
            activeforeground=BLUE,
            relief="flat",
            highlightthickness=1,
            highlightbackground="#2b4762",
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self.history_button.pack(side="left", padx=(0, 10))
        axis_switch = tk.Frame(top_actions, bg="#0e161f")
        axis_switch.pack(side="left")
        self.axis_buttons: dict[str, tk.Button] = {}
        for axis, text in (
            (TurbineAxis.HORIZONTAL.value, "水平轴  HAWT"),
            (TurbineAxis.VERTICAL.value, "垂直轴  VAWT"),
        ):
            button = tk.Button(
                axis_switch,
                text=text,
                command=lambda value=axis: self._request_ui(
                    "set_axis",
                    axis=value,
                ),
                bg=PANEL_2,
                fg=MUTED,
                activebackground="#223247",
                activeforeground=TEXT,
                relief="flat",
                highlightthickness=1,
                highlightbackground=LINE,
                font=("Microsoft YaHei UI", 9, "bold"),
                padx=18,
                pady=7,
                cursor="hand2",
            )
            button.pack(side="left", padx=(0, 6))
            self.axis_buttons[axis] = button

        accent = tk.Frame(shell, bg="#18304a", height=1)
        accent.pack(fill="x", pady=(0, 12))

        body = tk.Frame(shell, bg=BG)
        body.pack(fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, minsize=340)
        body.grid_columnconfigure(1, weight=1)

        controls = self._panel(body)
        controls.configure(width=340)
        controls.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        controls.grid_propagate(False)
        controls.grid_columnconfigure(0, weight=1)
        self._build_controls(controls)

        results = self._panel(body)
        results.grid(row=0, column=1, sticky="nsew")
        results.grid_columnconfigure(0, weight=1)
        results.grid_rowconfigure(2, weight=1)
        self._build_results(results)
        self._paint_axis()

        footer = tk.Frame(shell, bg=BG)
        footer.pack(fill="x", pady=(10, 0))
        self.run_label = self._label(footer, "尚未运行", 9, MUTED)
        self.run_label.pack(side="left")
        self._label(footer, str(ROOT), 9, "#617187").pack(side="right")

    def _load_header_logo(self, parent):
        holder = tk.Frame(parent, bg=BG, width=76, height=76)
        holder.pack(side="left", pady=9)
        holder.pack_propagate(False)
        try:
            from PIL import Image, ImageTk

            with Image.open(ROOT / "packaging" / "FWF.ico") as source:
                logo = source.convert("RGBA")
                self._header_logo_image = ImageTk.PhotoImage(
                    logo.resize((72, 72), Image.Resampling.LANCZOS),
                    master=self.root,
                )
            tk.Label(
                holder,
                image=self._header_logo_image,
                bg=BG,
                borderwidth=0,
            ).pack(fill="both", expand=True)
        except (OSError, ValueError):
            self._header_logo_image = None
            tk.Label(
                holder,
                text="FWF",
                bg=BG,
                fg=BLUE,
                font=("Cascadia Code", 16, "bold"),
            ).pack(fill="both", expand=True)
        return holder

    def _build_controls(self, parent):
        footer = tk.Frame(parent, bg=PANEL)
        # place() keeps the action bar pinned even when the parameter canvas
        # is taller than the column; pack() order is unreliable on scaled
        # displays where Tk and the window manager disagree about pixels.
        footer.pack(side="top", fill="x")
        self.controls_footer = footer

        # One action card, ordered by commitment: pick the branch, run it,
        # inspect the output, then touch setup utilities. Equal-width grid
        # cells keep every label readable; four buttons in one 390 px row
        # would squeeze "运行 CFD" down to an unreadable sliver.
        action = tk.Frame(
            footer,
            bg="#0c141d",
            highlightbackground=LINE,
            highlightthickness=1,
        )
        self.action_panel = action
        action.pack(fill="x", padx=12, pady=(8, 8))
        for column in range(3):
            action.grid_columnconfigure(column, weight=1)

        # Solver type lives in the scrolling parameter column; the pinned
        # action bar keeps only the run and inspect buttons so it never clips
        # on a 1366x768 or 150 %-scaled display.

        self.run_button = tk.Button(
            action,
            text="运行 CFD",
            command=lambda: self._request_ui("run"),
            bg=BLUE,
            fg="#07111c",
            activebackground="#7dbdff",
            activeforeground="#07111c",
            relief="flat",
            font=("Microsoft YaHei UI", 10, "bold"),
            padx=10,
            pady=8,
            cursor="hand2",
        )
        self.run_button.grid(
            row=1, column=0, columnspan=3, sticky="ew", padx=10, pady=(6, 4)
        )

        inspect = tk.Frame(action, bg="#0c141d")
        inspect.grid(
            row=2, column=0, columnspan=3, sticky="ew", padx=10, pady=(0, 8)
        )
        for column in range(3):
            inspect.grid_columnconfigure(column, weight=1)
        self.mesh_button = self._button(
            inspect, "网格", lambda: self._request_ui("view_mesh")
        )
        self.mesh_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.cloud_button = self._button(
            inspect, "云图", lambda: self._request_ui("view_cloud")
        )
        self.cloud_button.grid(row=0, column=1, sticky="ew", padx=3)
        self.result_button = self._button(
            inspect, "结果", lambda: self._request_ui("view_result")
        )
        self.result_button.grid(
            row=0, column=2, sticky="ew", padx=(3, 0)
        )

        # The card ends on the three inspect buttons; a second row of two
        # wider buttons broke the vertical grid lines and made the block look
        # lopsided. Mesh setup keeps its entry point in the mesh card, and the
        # history browser lives in the results header where it belongs.

        canvas = tk.Canvas(parent, bg=PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(
            parent,
            orient="vertical",
            command=canvas.yview,
            width=12,
            bg="#223247",
            troughcolor=BG,
            activebackground=BLUE,
            borderwidth=0,
            relief="flat",
            highlightthickness=0,
        )
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        inner = tk.Frame(canvas, bg=PANEL)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(window, width=event.width),
        )
        self.controls_canvas = canvas
        self.controls_scrollbar = scrollbar

        def scroll_controls(event):
            x, y = self.root.winfo_pointerxy()
            left = parent.winfo_rootx()
            top = parent.winfo_rooty()
            if (
                left <= x <= left + canvas.winfo_width()
                and top <= y <= top + parent.winfo_height()
            ):
                canvas.yview_scroll(int(-event.delta / 120), "units")

        canvas.bind_all("<MouseWheel>", scroll_controls, add="+")

        body = tk.Frame(inner, bg=PANEL)
        body.pack(fill="both", expand=True, padx=14, pady=8)
        inner = body
        params_head = self._label(inner, "运行参数", 14, TEXT, True)
        params_head.pack(anchor="w")
        self._label(
            inner,
            "算例：openfoam_cases\n后台运行，完成/失败自动更新",
            9,
            MUTED,
            justify="left",
            wraplength=300,
        ).pack(anchor="w", pady=(2, 6))

        mesh_card = tk.Frame(
            inner,
            bg="#0c141d",
            highlightbackground=LINE,
            highlightthickness=1,
        )
        self.horizontal_mesh_card = mesh_card
        mesh_card.pack(fill="x", pady=(0, 7))
        mesh_card.grid_columnconfigure(0, weight=1)
        self.mesh_options_label = tk.Label(
            mesh_card,
            text="网格参数（自动默认）",
            bg="#0c141d",
            fg=MUTED,
            justify="left",
            anchor="w",
            font=("Microsoft YaHei UI", 8),
        )
        self.mesh_options_label.grid(
            row=0, column=0, sticky="w", padx=8, pady=(5, 1)
        )
        self._label(
            mesh_card,
            "不改就用默认值；点「网格设置」可调四项参数。",
            7,
            "#64748b",
            justify="left",
        ).grid(row=1, column=0, sticky="w", padx=8, pady=(0, 5))
        tk.Button(
            mesh_card,
            text="网格设置",
            command=self.open_mesh_settings,
            bg=PANEL_2,
            fg=TEXT,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            padx=6,
            pady=2,
            font=("Microsoft YaHei UI", 8),
            cursor="hand2",
        ).grid(row=0, column=1, rowspan=2, padx=6, pady=4)

        env = tk.Frame(inner, bg=PANEL)
        self.horizontal_environment = env
        env.pack(fill="x")
        env.grid_columnconfigure(0, weight=1)
        env.grid_columnconfigure(1, weight=1)
        env.grid_columnconfigure(2, weight=1)
        self._label(env, "环境", 10, BLUE, True).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        self._entry(
            env,
            "风速",
            BASE_CONFIG["environment"]["wind_speed"],
            "m/s",
            1,
            0,
        )
        self._entry(
            env,
            "波高",
            BASE_CONFIG["environment"]["wave_height"],
            "m",
            1,
            1,
        )
        self._entry(
            env,
            "波周期",
            BASE_CONFIG["environment"]["wave_period"],
            "s",
            1,
            2,
        )
        self._entry(
            env,
            "仿真时长",
            VOF_END_TIME,
            "s",
            2,
            0,
        )
        self._entry(env, "时间步长", 0.02, "s (初始)", 2, 1)
        self._entry(
            env,
            "水深",
            BASE_CONFIG["environment"]["water_depth"],
            "m",
            2,
            2,
        )
        self.physics_summary_label = self._label(
            env,
            "正在校验物理契约…",
            8,
            "#7dbdff",
            justify="left",
            wraplength=290,
        )
        self.physics_summary_label.grid(
            row=3,
            column=0,
            columnspan=3,
            sticky="w",
            padx=4,
            pady=(3, 1),
        )
        for key in ("风速", "波高", "波周期", "仿真时长", "时间步长", "水深"):
            entry = self.entries[key]
            entry.bind(
                "<KeyRelease>",
                lambda _event: self._update_physics_summary(),
            )
            entry.bind(
                "<FocusOut>",
                lambda _event: self._update_physics_summary(),
            )
        self._update_physics_summary()

        self.vertical_panel = tk.Frame(
            inner,
            bg="#0c141d",
            highlightbackground=LINE,
            highlightthickness=1,
        )
        self._label(
            self.vertical_panel,
            "垂直轴风机设置",
            11,
            TEXT,
            True,
        ).pack(anchor="w", padx=9, pady=(7, 1))
        self._label(
            self.vertical_panel,
            "参数修改后自动重建 H 型转子与海面；运行按钮进入独立 QMH 后台通道。",
            8,
            "#7890a6",
            justify="left",
            wraplength=292,
        ).pack(anchor="w", padx=9, pady=(0, 5))
        vertical_grid = tk.Frame(self.vertical_panel, bg="#0c141d")
        vertical_grid.pack(fill="x", padx=5, pady=(0, 3))
        vertical_grid.grid_columnconfigure(0, weight=1)
        vertical_grid.grid_columnconfigure(1, weight=1)
        self.vertical_entries: dict[str, tk.Entry] = {}
        vertical_defaults = (
            ("转子直径", 38.0, "m", 0, 0),
            ("叶片高度", 62.0, "m", 0, 1),
            ("叶片数", 3, "片", 1, 0),
            ("叶片弦长", 2.6, "m", 1, 1),
            ("支撑臂层数", 3, "层", 2, 0),
            ("支撑臂半径", 0.32, "m", 2, 1),
            ("翼型厚度比", 0.18, "t/c", 3, 0),
            ("转子底部高度", 18.0, "m", 3, 1),
            ("尖速比", 2.5, "λ", 4, 0),
            ("额定功率", 1.5, "MW", 4, 1),
            ("网格目标", VERTICAL_MESH_DEFAULTS["vertical_teaching"], "cells", 5, 0),
            ("迭代上限", 240, "步", 5, 1),
        )
        for key, default, unit, row, column in vertical_defaults:
            entry = self._vertical_entry(
                vertical_grid,
                key,
                default,
                unit,
                row,
                column,
            )
            entry.bind(
                "<KeyRelease>",
                lambda _event: self._update_vertical_summary(),
            )
            entry.bind(
                "<FocusOut>",
                lambda _event: self._update_vertical_summary(),
            )
        self.vertical_summary_label = self._label(
            self.vertical_panel,
            "垂直轴参数待校验",
            8,
            "#7dbdff",
            justify="left",
            wraplength=292,
        )
        self.vertical_summary_label.pack(
            anchor="w",
            padx=9,
            pady=(3, 7),
        )
        self._update_vertical_summary()
        self.vertical_panel.pack_forget()

        # Solver family first, then the model inside that family. Two-phase
        # wave cases are not a third flavour of the single-phase CFD run.
        solver = tk.Frame(action, bg="#0c141d")
        self.horizontal_solver = solver
        solver.grid(
            row=0, column=0, columnspan=3, sticky="ew", padx=10, pady=(4, 2)
        )
        head = tk.Frame(solver, bg="#0c141d")
        head.pack(fill="x", padx=9, pady=(7, 3))
        self._label(head, "求解类型", 9, MUTED).pack(side="left")
        self.mode_hint = self._label(head, "浮体主柱 · 无波浪/叶片", 8, "#6f8297")
        self.mode_hint.pack(side="right")

        groups = tk.Frame(solver, bg="#0c141d")
        groups.pack(fill="x", padx=9)
        groups.grid_columnconfigure(0, weight=1)
        groups.grid_columnconfigure(1, weight=1)
        self.group_single = self._group_button(
            groups, "单相教学",
            lambda: self._request_ui("set_group", group="single"),
        )
        self.group_single.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.group_vof = self._group_button(
            groups, "波浪 + 叶片",
            lambda: self._request_ui("set_group", group="vof"),
        )
        self.group_vof.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.sub_frame = tk.Frame(solver, bg="#0c141d")
        self.sub_frame.pack(fill="x", padx=9, pady=(4, 8))
        self.sub_frame.grid_columnconfigure(0, weight=1)
        self.sub_frame.grid_columnconfigure(1, weight=1)
        self.sub_frame.grid_columnconfigure(2, weight=1)
        self.laminar_button = self._mode_button(
            self.sub_frame,
            "层流",
            lambda: self._request_ui("set_mode", mode="laminar"),
        )
        self.laminar_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.turbulent_button = self._mode_button(
            self.sub_frame,
            "湍流",
            lambda: self._request_ui("set_mode", mode="turbulent"),
        )
        self.turbulent_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        self.blade_wall_button = self._mode_button(
            self.sub_frame,
            "近壁校核",
            lambda: self._request_ui("set_mode", mode="blade_wall"),
        )
        self.blade_wall_button.grid(
            row=0,
            column=2,
            sticky="ew",
            padx=(6, 0),
        )

        self.vof_note = self._label(
            solver,
            "完整风机 · k-ω SST · VOF 波浪 · Stokes5 · 叶片 MRF"
            " · 6DOF · 4 进程并行",
            8,
            "#6f8297",
            justify="left",
        )
        self.vof_note.pack(fill="x", padx=9, pady=(4, 8), anchor="w")
        self.vof_note.pack_forget()

        vertical_solver = tk.Frame(action, bg="#0c141d")
        self.vertical_solver = vertical_solver
        vertical_solver.grid(
            row=0,
            column=0,
            columnspan=3,
            sticky="ew",
            padx=10,
            pady=(4, 2),
        )
        vertical_head = tk.Frame(vertical_solver, bg="#0c141d")
        vertical_head.pack(fill="x", padx=9, pady=(7, 3))
        self._label(
            vertical_head,
            "垂直轴研究分支",
            9,
            MUTED,
        ).pack(side="left")
        self._label(
            vertical_head,
            "C/DMS + OpenFOAM",
            8,
            GREEN,
        ).pack(side="right")
        vertical_modes = tk.Frame(vertical_solver, bg="#0c141d")
        vertical_modes.pack(fill="x", padx=9)
        vertical_modes.grid_columnconfigure(0, weight=1)
        vertical_modes.grid_columnconfigure(1, weight=1)
        self.vertical_teaching_button = self._group_button(
            vertical_modes,
            "教学演示",
            lambda: self._request_ui(
                "set_vertical_mode",
                mode="vertical_teaching",
            ),
        )
        self.vertical_teaching_button.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=(0, 4),
        )
        self.vertical_real_button = self._group_button(
            vertical_modes,
            "真实工况",
            lambda: self._request_ui(
                "set_vertical_mode",
                mode="vertical_real",
            ),
        )
        self.vertical_real_button.grid(
            row=0,
            column=1,
            sticky="ew",
            padx=(4, 0),
        )
        self.vertical_alm_button = self._group_button(
            vertical_modes,
            "致动线",
            lambda: self._request_ui(
                "set_vertical_mode",
                mode="vertical_alm",
            ),
        )
        # ALM is the first stage of the real operating-condition workflow.
        # Keep the legacy lane hidden for reading old histories.
        self.vertical_note = self._label(
            vertical_solver,
            "教学演示：同一几何的轻量映射与参数预检\n"
            "真实工况：ALM 粗解 → C 内核场映射 → kOmegaSST RANS 细解\n"
            "两个阶段严格顺序，不同真实工况任务可按资源并发或排队。",
            8,
            "#7890a6",
            justify="left",
        )
        self.vertical_note.pack(
            fill="x",
            padx=9,
            pady=(5, 8),
            anchor="w",
        )
        vertical_solver.grid_remove()
        self._paint_mode("laminar")

        geometry = tk.Frame(inner, bg=PANEL)
        self.horizontal_geometry = geometry
        geometry.pack(fill="x", pady=(7, 0))
        geometry.grid_columnconfigure(0, weight=1)
        geometry.grid_columnconfigure(1, weight=1)
        self._label(geometry, "平台、风机与网格", 10, BLUE, True).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 3)
        )
        shape_row = tk.Frame(geometry, bg=PANEL)
        shape_row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        self._label(shape_row, "形状", 9, MUTED).pack(side="left", padx=(0, 7))
        for shape, label in SHAPE_LABELS.items():
            tk.Radiobutton(
                shape_row,
                text=label,
                value=shape,
                variable=self.shape_var,
                command=self._on_shape_changed,
                indicatoron=False,
                bg=PANEL_2,
                fg=TEXT,
                selectcolor=BLUE,
                activebackground="#223247",
                activeforeground=TEXT,
                relief="flat",
                padx=5,
                pady=3,
                font=("Microsoft YaHei UI", 8),
                cursor="hand2",
            ).pack(side="left", padx=2)
        diameter_entry = self._entry(geometry, "平台直径", 9.4, "m", 2, 0)
        draft_entry = self._entry(geometry, "吃水深度", 120.0, "m", 2, 1)
        rotor_entry = self._entry(
            geometry,
            "风轮半径",
            BASE_CONFIG["rotor"]["radius"],
            "m",
            3,
            0,
        )
        hub_entry = self._entry(
            geometry,
            "轮毂高度",
            BASE_CONFIG["rotor"]["hub_height"],
            "m",
            3,
            1,
        )
        chord_entry = self._entry(geometry, "弦长倍率", 1.0, "×", 4, 0)
        thickness_entry = self._entry(
            geometry,
            "厚度倍率",
            1.0,
            "×",
            4,
            1,
        )
        mesh_entry = self._entry(geometry, "网格等级", 2, "1粗/2中/3细", 5, 0)
        tower_entry = self._entry(geometry, "塔筒粗细", 1.0, "×", 5, 1)
        for entry in (
            diameter_entry,
            draft_entry,
            rotor_entry,
            hub_entry,
            chord_entry,
            thickness_entry,
            mesh_entry,
            tower_entry,
        ):
            entry.bind("<Return>", lambda _event: self.refresh_model())
            entry.bind("<FocusOut>", lambda _event: self._schedule_model_refresh())
        self.geometry_label = self._label(
            geometry,
            "正在生成参数化模型…",
            8,
            MUTED,
            justify="left",
        )
        self.geometry_label.grid(
            row=6, column=0, columnspan=2, sticky="w", padx=4, pady=(3, 0)
        )
        controller = tk.Frame(inner, bg=PANEL)
        self.horizontal_controller = controller
        controller.pack(fill="x", pady=(6, 0))
        self._label(controller, "PID 变桨 · NI PID Advanced 复刻", 10, BLUE, True).pack(
            anchor="w", pady=(0, 2)
        )
        pid = BASE_CONFIG["rotor"]
        self._label(
            controller,
            (
                f"Kc {pid.get('pitch_kc', 25.0):g} · "
                f"Ti {pid.get('pitch_ti_min', 0.2778):.4g} min · "
                f"Td {pid.get('pitch_td_min', 0.002):.4g} min · "
                f"上限 {pid.get('pitch_max_deg', 25.0):g}°\n"
                "由 C 内核执行，参数在 configs/oc3_hywind.json"
            ),
            8,
            MUTED,
            justify="left",
        ).pack(anchor="w")

        self.status_heading = self._label(inner, "状态", 9, MUTED)
        self.status_heading.pack(anchor="w", pady=(8, 2))
        self.status_line = self._label(inner, "就绪", 9, MUTED, wraplength=350, justify="left")
        self.status_line.pack(fill="x")

    def _button(self, parent, text, command):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=PANEL_2,
            fg=TEXT,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            font=("Microsoft YaHei UI", 9),
            padx=8,
            pady=5,
            cursor="hand2",
        )

    def _mode_button(self, parent, text, command):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=PANEL_2,
            fg=MUTED,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            highlightthickness=0,
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=8,
            pady=6,
            cursor="hand2",
        )

    def _group_button(self, parent, title, command):
        return tk.Button(
            parent,
            text=title,
            command=command,
            bg=PANEL_2,
            fg=MUTED,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            highlightthickness=0,
            font=("Microsoft YaHei UI", 9, "bold"),
            justify="center",
            padx=8,
            pady=8,
            cursor="hand2",
        )

    def _set_group(self, group: str) -> None:
        """Pick a solver family; the single-phase family remembers its model."""
        if group == "vof":
            self._set_mode("vof")
        else:
            self._set_mode(getattr(self, "last_single_mode", "laminar"))

    def _paint_mode(self, mode: str) -> None:
        for key, button in (
            ("laminar", self.laminar_button),
            ("turbulent", self.turbulent_button),
        ):
            active = key == mode
            button.configure(
                bg=BLUE if active else PANEL_2,
                fg="#07111c" if active else MUTED,
                activebackground="#7dbdff" if active else "#223247",
                activeforeground="#07111c" if active else TEXT,
            )
        if hasattr(self, "blade_wall_button"):
            self.blade_wall_button.configure(
                bg=BLUE if mode == "blade_wall" else "#16222f",
                fg="#07111c" if mode == "blade_wall" else "#7dbdff",
                activebackground="#7dbdff" if mode == "blade_wall" else "#1d2c3c",
                activeforeground="#07111c" if mode == "blade_wall" else "#7dbdff",
            )
        group = "vof" if mode == "vof" else "single"
        for key, button in (
            ("single", self.group_single),
            ("vof", self.group_vof),
        ):
            active = key == group
            button.configure(
                bg=BLUE if active else PANEL_2,
                fg="#07111c" if active else MUTED,
                activebackground="#7dbdff" if active else "#223247",
                activeforeground="#07111c" if active else TEXT,
            )
        if group == "vof":
            if self.sub_frame.winfo_manager():
                self.sub_frame.pack_forget()
            if not self.vof_note.winfo_manager():
                self.vof_note.pack(
                    fill="x", padx=9, pady=(4, 8), anchor="w"
                )
        else:
            if self.vof_note.winfo_manager():
                self.vof_note.pack_forget()
            if not self.sub_frame.winfo_manager():
                self.sub_frame.pack(fill="x", padx=9, pady=(4, 8))

    def _build_results(self, parent):
        inner = tk.Frame(parent, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=16, pady=16)
        top = tk.Frame(inner, bg=PANEL)
        top.pack(fill="x")
        self._label(top, "结果", 14, TEXT, True).pack(side="left")
        self.results_flow_label = self._label(
            top, "参数 → 网格 → OpenFOAM → 云图", 9, MUTED
        )
        self.results_flow_label.pack(side="right", padx=(0, 12))
        cards = tk.Frame(inner, bg=PANEL)
        cards.pack(fill="x", pady=(12, 10))
        # At 150 % Windows scaling the side control rail consumes roughly half
        # of a 1366 px screen. Two wider columns keep every metric readable;
        # three caused the last card to render outside the window.
        card_columns = 2
        for column in range(card_columns):
            cards.grid_columnconfigure(column, weight=1)
        for index in range(8):
            card = tk.Frame(
                cards,
                bg="#0c141d",
                width=1,
                height=56,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            card.grid_propagate(False)
            card.grid(
                row=index // card_columns,
                column=index % card_columns,
                sticky="nsew",
                padx=2,
                pady=2,
            )
            key = [
                "surge",
                "heave",
                "pitch",
                "power",
                "thrust",
                "tension",
                "iterations",
                "pitch_command",
            ][index]
            label = tk.Label(
                card,
                text=self._card_label(key),
                bg="#0c141d",
                fg=MUTED,
                font=("Microsoft YaHei UI", 8),
            )
            label.pack(anchor="w", padx=8, pady=(4, 1))
            self.card_labels[key] = label
            value = tk.Label(card, text="—", bg="#0c141d", fg=TEXT, font=("Cascadia Code", 10, "bold"))
            value.pack(anchor="w", padx=8, pady=(0, 4))
            self.cards[key] = value

        self.viewer = MeshView(inner)
        self.viewer.pack(fill="both", expand=True)

    def _card_label(self, key, mode="laminar"):
        labels = {
            "laminar": {
                "surge": "CFD 阻力 kN",
                "heave": "CFD 升力 kN",
                "pitch": "俯仰力矩 MNm",
                "power": "网格单元",
                "thrust": "网格质量",
                "tension": "切片高度 m",
                "iterations": "状态",
                "pitch_command": "备注",
            },
            "turbulent": {
                "surge": "总阻力 kN",
                "heave": "阻力系数 Cd",
                "pitch": "y+ 平均",
                "power": "网格单元",
                "thrust": "y+ 闸门",
                "tension": "首层厚度 mm",
                "iterations": "收敛",
                "pitch_command": "模式",
            },
            "vof": {
                "surge": "转子推力 kN",
                "heave": "转子功率 MW",
                "pitch": "平台纵摇 deg",
                "power": "网格单元",
                "thrust": "网格质量",
                "tension": "平台纵荡 m",
                "iterations": "6DOF 状态",
                "pitch_command": "时长 · 模式",
            },
            "blade_wall": {
                "surge": "轴向力 kN",
                "heave": "横向力 kN",
                "pitch": "轴向力矩 MNm",
                "power": "网格单元",
                "thrust": "网格质量",
                "tension": "y+ 审查",
                "iterations": "求解",
                "pitch_command": "模式",
            },
            "vertical_teaching": {
                "surge": "推力 kN",
                "heave": "侧向力 kN",
                "pitch": "功率 MW",
                "power": "网格单元",
                "thrust": "Cp",
                "tension": "几何质量",
                "iterations": "场类型",
                "pitch_command": "任务标识",
            },
            "vertical_real": {
                "surge": "推力 kN",
                "heave": "侧向力 kN",
                "pitch": "功率 MW",
                "power": "网格单元",
                "thrust": "Cp",
                "tension": "几何质量",
                "iterations": "场类型",
                "pitch_command": "任务标识",
            },
            "vertical_alm": {
                "surge": "致动线推力 kN",
                "heave": "致动线侧向力 kN",
                "pitch": "致动线功率 MW",
                "power": "网格单元",
                "thrust": "Cp",
                "tension": "网格质量",
                "iterations": "场类型",
                "pitch_command": "任务标识",
            },
        }
        return labels.get(mode, labels["laminar"])[key]

    def _refresh_status(self):
        if self.core:
            self.core_badge.configure(text="● C core · ready", fg=GREEN)
        else:
            self.core_badge.configure(text="● C core · unavailable", fg=RED)
        if self.openfoam["available"]:
            self.openfoam_badge.configure(text="● OpenFOAM · ready", fg=GREEN)
        else:
            self.openfoam_badge.configure(text="● OpenFOAM · adapter ready", fg=AMBER)

    def _jobs_for_axis(self, axis: str | None = None):
        lane = axis or getattr(
            self,
            "turbine_axis",
            TurbineAxis.HORIZONTAL.value,
        )
        lanes = getattr(self, "job_lanes", {})
        if lane == TurbineAxis.VERTICAL.value:
            lane = getattr(
                self,
                "simulation_mode",
                "vertical_teaching",
            )
            if lane not in lanes:
                lane = "vertical_teaching"
        return lanes.get(lane, getattr(self, "jobs", None))

    def _axis_has_active_job(self, axis: str) -> bool:
        if axis == TurbineAxis.VERTICAL.value:
            return any(
                jobs.busy_key() is not None
                for key, jobs in getattr(self, "job_lanes", {}).items()
                if key.startswith("vertical_")
            )
        jobs = self._jobs_for_axis(axis)
        return bool(jobs is not None and jobs.busy_key() is not None)

    def _log(self, text):
        self.status_line.configure(text=text.replace("\n", " · "))

    def _value(self, key):
        return float(self.entries[key].get())

    def _vof_physics_settings(self) -> VofPhysicsSettings:
        def value(key: str, default: float) -> float:
            entry = self.entries.get(key)
            return float(default) if entry is None else float(entry.get())

        environment = BASE_CONFIG["environment"]
        return VofPhysicsSettings(
            wind_ms=value("风速", environment["wind_speed"]),
            rpm=VOF_RPM,
            end_time_s=value("仿真时长", VOF_END_TIME),
            initial_delta_t_s=value("时间步长", 0.02),
            wave_height_m=value("波高", environment["wave_height"]),
            wave_period_s=value("波周期", environment["wave_period"]),
            water_depth_m=value("水深", environment["water_depth"]),
            rho_water_kg_m3=environment["rho_water"],
            rho_air_kg_m3=environment["rho_air"],
            gravity_m_s2=environment["gravity"],
        )

    def _update_physics_summary(self) -> None:
        label = getattr(self, "physics_summary_label", None)
        if label is None:
            return
        try:
            settings = self._vof_physics_settings()
        except (ValueError, VofPhysicsError) as error:
            label.configure(text=f"物理参数未通过校验：{error}", fg=RED)
            return
        label.configure(text=settings.ui_summary(), fg="#7dbdff")

    def _update_vertical_summary(self) -> None:
        label = getattr(self, "vertical_summary_label", None)
        entries = getattr(self, "vertical_entries", None)
        if label is None or not entries:
            return
        try:
            diameter = float(entries["转子直径"].get())
            blade_height = float(entries["叶片高度"].get())
            blade_count = int(float(entries["叶片数"].get()))
            chord = float(entries["叶片弦长"].get())
            support_levels = int(float(entries["支撑臂层数"].get()))
            support_radius = float(entries["支撑臂半径"].get())
            thickness_ratio = float(entries["翼型厚度比"].get())
            rotor_bottom = float(entries["转子底部高度"].get())
            tip_speed_ratio = float(entries["尖速比"].get())
            rated_power = float(entries["额定功率"].get())
            target_cells = int(float(entries["网格目标"].get()))
            max_iterations = int(float(entries["迭代上限"].get()))
        except (KeyError, ValueError):
            label.configure(text="垂直轴参数未通过校验", fg=RED)
            return
        if not 10.0 <= diameter <= 160.0:
            label.configure(text="转子直径应在 10–160 m 之间", fg=RED)
            return
        if not 5.0 <= blade_height <= 180.0:
            label.configure(text="叶片高度应在 5–180 m 之间", fg=RED)
            return
        if not 2 <= blade_count <= 6:
            label.configure(text="叶片数应在 2–6 片之间", fg=RED)
            return
        if not 0.3 <= chord <= 8.0:
            label.configure(text="叶片弦长应在 0.3–8 m 之间", fg=RED)
            return
        if not 1 <= support_levels <= 4:
            label.configure(text="支撑臂层数应在 1–4 之间", fg=RED)
            return
        if not 0.1 <= support_radius <= 1.2:
            label.configure(text="支撑臂半径应在 0.1–1.2 m 之间", fg=RED)
            return
        if 2.0 * support_radius >= chord:
            label.configure(text="支撑臂直径必须小于叶片弦长", fg=RED)
            return
        if not 0.08 <= thickness_ratio <= 0.30:
            label.configure(text="翼型厚度比应在 0.08–0.30 之间", fg=RED)
            return
        if rotor_bottom < 0.0:
            label.configure(text="转子底部高度不能为负", fg=RED)
            return
        if not 0.8 <= tip_speed_ratio <= 7.0:
            label.configure(text="尖速比应在 0.8–7.0 之间", fg=RED)
            return
        if rated_power <= 0.0:
            label.configure(text="额定功率必须为正数", fg=RED)
            return
        limit = 300_000 if self.simulation_mode == "vertical_teaching" else 3_000_000
        if not 20_000 <= target_cells <= limit:
            label.configure(
                text=(
                    "网格目标应在 20,000–300,000 之间"
                    if self.simulation_mode == "vertical_teaching"
                    else "网格目标应在 20,000–3,000,000 之间"
                ),
                fg=RED,
            )
            return
        if not 1 <= max_iterations <= 5000:
            label.configure(text="迭代上限应在 1–5000 之间", fg=RED)
            return
        sweep_area = diameter * blade_height
        solidity = blade_count * chord / blade_height
        label.configure(
            text=(
                f"迎风投影 {sweep_area:,.0f} m² · 展弦比 "
                f"{blade_height / max(diameter, 1e-6):.2f}\n"
                f"{blade_count} 片 · 弦长 {chord:g} m · "
                f"实度 {solidity:.3f} · λ={tip_speed_ratio:g}\n"
                f"{support_levels} 层支撑臂 · "
                f"{rated_power:g} MW · {target_cells:,} cells · "
                f"{max_iterations} 步\n"
                "参数变化后自动重建"
            ),
            fg="#7dbdff",
        )
        if (
            getattr(self, "turbine_axis", "")
            == TurbineAxis.VERTICAL.value
        ):
            self._schedule_vawt_model_refresh()

    def _vawt_parameters_from_entries(self) -> VawtRotorParameters:
        entries = self.vertical_entries
        return VawtRotorParameters(
            blade_count=int(float(entries["叶片数"].get())),
            rotor_radius=0.5 * float(entries["转子直径"].get()),
            blade_height=float(entries["叶片高度"].get()),
            chord=float(entries["叶片弦长"].get()),
            thickness_ratio=float(entries["翼型厚度比"].get()),
            support_level_count=int(float(entries["支撑臂层数"].get())),
            support_radius=float(entries["支撑臂半径"].get()),
            rotor_bottom_z=float(entries["转子底部高度"].get()),
        )

    def _vawt_case_spec(self) -> VawtCaseSpec:
        params = self._vawt_parameters_from_entries()
        target = int(float(self.vertical_entries["网格目标"].get()))
        if self.simulation_mode == "vertical_teaching":
            target = min(target, 260_000)
        elif self.simulation_mode == "vertical_alm":
            target = min(target, 600_000)
        return VawtCaseSpec(
            study_mode=self.simulation_mode,
            wind_ms=float(self.entries["风速"].get()),
            wind_shear_alpha=BASE_CONFIG["environment"]["wind_shear_alpha"],
            wave_height_m=float(self.entries["波高"].get()),
            wave_period_s=float(self.entries["波周期"].get()),
            rho_air=BASE_CONFIG["environment"]["rho_air"],
            rho_water=BASE_CONFIG["environment"]["rho_water"],
            gravity=BASE_CONFIG["environment"]["gravity"],
            rated_power_w=(
                float(self.vertical_entries["额定功率"].get()) * 1_000_000.0
            ),
            target_cells=target,
            ranks=min(16, max(1, os.cpu_count() or 4)),
            tip_speed_ratio=float(self.vertical_entries["尖速比"].get()),
            solve_cfd=self.simulation_mode == "vertical_real",
            max_iterations=int(
                float(self.vertical_entries["迭代上限"].get())
            ),
            params=params,
        )

    def _vawt_case_dir(self) -> Path:
        suffix = {
            "vertical_teaching": "teaching",
            "vertical_real": "real",
            "vertical_alm": "alm",
        }.get(self.simulation_mode, "real")
        return ROOT / "openfoam_cases" / f"vawt_{suffix}"

    def _current_vawt_status(self) -> tuple[Path, dict] | None:
        case_dir = self._vawt_case_dir()
        status = _json_dict(case_dir / "job_status.json")
        if not status or status.get("state") != "succeeded":
            return None
        try:
            spec = self._vawt_case_spec()
        except (KeyError, TypeError, ValueError):
            return None
        try:
            actual = (case_dir / "run_key.txt").read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            actual = str(status.get("run_key", ""))
        if actual != spec.run_key():
            return None
        expected_job_id = _case_job_id(case_dir)
        if (
            expected_job_id
            and str(status.get("job_id", "")) != expected_job_id
        ):
            return None
        return case_dir, status

    def _vawt_artifact(self, kind: str) -> Path | None:
        current = self._current_vawt_status()
        if current is None:
            return None
        case_dir, status = current
        key = {
            "mesh": "mesh_image",
            "cloud": "image",
            "torque": "torque_image",
        }.get(kind)
        if key is None:
            return None
        raw = status.get(key)
        if raw:
            path = Path(str(raw))
            if path.is_file():
                return path
        fallback = {
            "mesh": case_dir / VAWT_MESH_IMAGE,
            "cloud": case_dir / VAWT_WAKE_IMAGE,
            "torque": case_dir / VAWT_TORQUE_IMAGE,
        }[kind]
        return fallback if fallback.is_file() else None

    def run_vawt(self) -> None:
        try:
            spec = self._vawt_case_spec()
            self._ensure_vawt_model()
        except (KeyError, TypeError, ValueError) as error:
            messagebox.showerror(
                "垂直轴参数错误",
                str(error),
                parent=self.root,
            )
            return
        case_dir = self._vawt_case_dir()
        manager = self.job_lanes[spec.study_mode]
        key = str(case_dir.resolve())
        if any(item["key"] == key for item in self.pending_vawt_jobs):
            self._log("当前两阶段任务已在等待队列中。")
            self._update_action_buttons()
            return
        if manager.running(key):
            self._open_job_progress(key, spec.study_mode)
            return
        busy = manager.busy_key()
        if busy is not None:
            other_key, other_mode = busy
            self._open_job_progress(other_key, other_mode)
            self._log("该垂直轴模式已有后台任务，请先等待或取消。")
            return
        if case_has_live_job(case_dir):
            messagebox.showinfo(
                "任务仍在运行",
                "这个 VAWT 算例正被另一个进程计算。",
                parent=self.root,
            )
            return
        allowed, estimate, available = memory_check(spec.target_cells)
        if not allowed:
            case_dir.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(
                case_dir / "job_status.json",
                {
                    "state": "blocked",
                    "mode": spec.study_mode,
                    "stage": "内存预算不足，未启动",
                    "run_key": spec.run_key(),
                    "estimated_memory_bytes": estimate,
                    "available_memory_bytes": available,
                },
            )
            self._log(
                f"任务未启动：预计峰值 {gb(estimate)}，"
                f"当前可用 {gb(available)}；请降低网格或改用服务器。"
            )
            return
        previous = _json_dict(case_dir / "job_status.json")
        if previous.get("state") == "succeeded":
            try:
                archive_completed_case(
                    case_dir,
                    RESULTS / "history",
                    previous,
                )
            except OSError as error:
                self._log(f"VAWT 旧结果归档失败：{error}")
        case_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(
            case_dir / "vawt_input.json",
            spec.canonical_payload(),
        )
        (case_dir / "run_key.txt").write_text(
            spec.run_key(),
            encoding="utf-8",
        )
        for name in ("job_status.json", "job.log", "log.streaming"):
            path = case_dir / name
            if path.exists():
                path.unlink()
        _write_json_atomic(
            case_dir / "job_control.json",
            {
                "mode": spec.study_mode,
                "worker_args": [],
                "run_key": spec.run_key(),
            },
        )
        item = {
            "key": key,
            "manager": manager,
            "case_dir": case_dir,
            "spec": spec,
            "estimate": estimate,
            "available": available,
        }
        if not self.admission.try_acquire(key, spec.target_cells):
            self.pending_vawt_jobs.append(item)
            _write_json_atomic(
                case_dir / "job_status.json",
                {
                    "state": "queued",
                    "mode": spec.study_mode,
                    "stage": "等待求解资源，前排任务结束后自动启动",
                    "run_key": spec.run_key(),
                    "queued_at_epoch": time.time(),
                },
            )
            run_label = getattr(self, "run_label", None)
            if run_label is not None:
                run_label.configure(
                    text=(
                        f"VAWT 两阶段真实工况 · {spec.target_cells:,} cells"
                        " · 已排队"
                    )
                )
            self._log("求解槽或内存预算已满，任务已进入自动等待队列。")
            self._dispatch_pending_vawt_jobs()
            self._update_action_buttons()
            return
        self._start_vawt_job(item)
        self._log("VAWT 任务已进入独立 QMH 通道。")

    def _start_vawt_job(self, item: dict) -> bool:
        key = str(item["key"])
        manager = item["manager"]
        case_dir = Path(item["case_dir"])
        spec = item["spec"]
        estimate = int(item["estimate"])
        available = int(item["available"])
        if not manager.start(
            key,
            spec.study_mode,
            case_dir,
            [],
        ):
            self.admission.release(key)
            _write_json_atomic(
                case_dir / "job_status.json",
                {
                    "state": "failed",
                    "mode": spec.study_mode,
                    "stage": "后台任务启动失败",
                    "run_key": spec.run_key(),
                    "job_id": _case_job_id(case_dir),
                    "error": "无法启动 supervisor，请检查 supervisor 日志",
                },
            )
            self._log("VAWT 任务启动失败；已释放准入租约。")
            return False
        for card in self.cards.values():
            card.configure(text="—")
        self.vawt_last_status = None
        run_label = getattr(self, "run_label", None)
        if run_label is not None:
            vertical_label = {
                "vertical_teaching": "教学演示",
                "vertical_real": "两阶段真实工况",
                "vertical_alm": "致动线",
            }.get(spec.study_mode, spec.study_mode)
            run_label.configure(
                text=(
                    f"VAWT {vertical_label}"
                    f" · {spec.target_cells:,} cells · 后台运行"
                )
            )
        self._open_job_progress(
            key,
            spec.study_mode,
            (
                f"目标 {spec.target_cells:,} 单元 · "
                f"预计内存 {gb(estimate)} · 当前可用 {gb(available)}"
            ),
        )
        self._update_action_buttons()
        return True

    def _dispatch_pending_vawt_jobs(self) -> None:
        self._pending_dispatch_job = None
        for item in list(self.pending_vawt_jobs):
            manager = item["manager"]
            key = str(item["key"])
            if manager.busy_key() is not None:
                continue
            if case_has_live_job(Path(item["case_dir"])):
                continue
            if not self.admission.try_acquire(key, item["spec"].target_cells):
                continue
            self.pending_vawt_jobs.remove(item)
            if not self._start_vawt_job(item):
                continue
            self._log("已在资源释放后自动启动排队中的 VAWT 任务。")
        root = getattr(self, "root", None)
        if (
            self.pending_vawt_jobs
            and root is not None
            and self._pending_dispatch_job is None
        ):
            try:
                if root.winfo_exists():
                    self._pending_dispatch_job = root.after(
                        500,
                        self._dispatch_pending_vawt_jobs,
                    )
            except tk.TclError:
                pass

    def _ensure_vawt_model(self) -> VawtModel | None:
        try:
            params = self._vawt_parameters_from_entries()
        except (KeyError, TypeError, ValueError) as error:
            self._log(f"垂直轴模型参数错误：{error}")
            return getattr(self, "vawt_model", None)
        if self.vawt_model is not None and self._vawt_model_key == params:
            return self.vawt_model
        try:
            model = build_vawt_model(params)
        except (TypeError, ValueError) as error:
            self._log(f"垂直轴模型生成失败：{error}")
            return getattr(self, "vawt_model", None)
        self.vawt_model = model
        self._vawt_model_key = params
        return model

    def _schedule_vawt_model_refresh(self) -> None:
        job = getattr(self, "_vawt_model_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except tk.TclError:
                pass
        self._vawt_model_job = self.root.after(
            220,
            self._refresh_vawt_model,
        )

    def _refresh_vawt_model(self) -> None:
        self._vawt_model_job = None
        if (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            != TurbineAxis.VERTICAL.value
        ):
            return
        if self._ensure_vawt_model() is None:
            return
        self._show_vertical_scene(self.simulation_mode)
        self._populate_vertical_cards(self.simulation_mode)
        self._paint_axis()

    def _populate_vertical_cards(self, mode: str) -> None:
        cards = getattr(self, "cards", None)
        model = getattr(self, "vawt_model", None)
        if model is None or not cards:
            return
        values = {
            "surge": "—",
            "heave": "—",
            "pitch": "—",
            "power": (
                (
                    f"{min(260_000, int(float(self.vertical_entries['网格目标'].get()))):,}"
                    if mode == "vertical_teaching"
                    else f"{min(600_000, int(float(self.vertical_entries['网格目标'].get()))):,}"
                    if mode == "vertical_alm"
                    else f"{int(float(self.vertical_entries['网格目标'].get())):,}"
                )
            ),
            "thrust": "—",
            "tension": "PASS" if model.quality["ok"] else "CHECK",
            "iterations": "未运行",
            "pitch_command": model.quality["surface_signature"][:10],
        }
        for key, value in values.items():
            if key in cards:
                cards[key].configure(text=value)

    @staticmethod
    def _vertical_sea_lines(rotor_radius: float = 42.0) -> list[SceneLine]:
        half_extent = max(60.0, 6.0 * float(rotor_radius))
        x0, x1 = -half_extent, half_extent
        y0, y1 = -half_extent, half_extent
        return [
            SceneLine(
                "wave",
                [
                    (x0, y0, 0.0),
                    (x1, y0, 0.0),
                    (x1, y1, 0.0),
                    (x0, y1, 0.0),
                    (x0, y0, 0.0),
                ],
                "#2b8baa",
                1,
            )
        ]

    def _show_vertical_scene(self, mode: str) -> None:
        if not hasattr(self, "viewer"):
            return
        model = self._ensure_vawt_model()
        parts = [] if model is None else model.parts
        lines = self._vertical_sea_lines(
            42.0 if model is None else model.params.rotor_radius
        )
        if model is not None:
            lines.extend(model.lines)
        self.viewer.set_model(
            parts,
            lines,
            scene_info={
                "title": (
                    "H-ROTOR VAWT · TEACHING SEASTATE"
                    if mode == "vertical_teaching"
                    else "H-ROTOR VAWT · REALISTIC SEASTATE"
                    if mode == "vertical_real"
                    else "H-ROTOR VAWT · ACTUATOR LINE"
                ),
                "details": (
                    (
                        "几何 PASS · "
                        f"D {model.params.diameter:g} m · "
                        f"H {model.params.blade_height:g} m · "
                        f"{model.params.blade_count} blades · "
                        f"σ {model.params.solidity:.3f} · "
                        f"{model.quality['surface_signature']}"
                    )
                    if model is not None
                    else "参数化模型未生成"
                )
                + (
                    " · actuator line / OpenFOAM"
                    if mode == "vertical_alm"
                    else " · C/DMS / OpenFOAM"
                ),
            },
        )
        self.viewer.set_sea_state(mode)

    def _horizontal_scene_info(self, model) -> dict[str, str]:
        try:
            physics = self._vof_physics_settings()
        except (TypeError, ValueError, VofPhysicsError):
            physics = VofPhysicsSettings()
        return {
            "title": "NREL 5 MW · THREE-BLADE ROTOR",
            "details": (
                f"D {2.0 * model.rotor_radius:.1f} m · "
                f"R {model.rotor_radius:.1f} m · "
                f"hub {model.hub_height:.1f} m · "
                f"21→{model.quality['blade_span_sections']} NREL sections · "
                f"{model.quality['blade_chord_points']} chord points · "
                f"{physics.rpm:g} rpm · "
                f"mesh {int(self.vof_mesh_target_cells) / 1000:.0f}k · "
                f"tip {physics.rpm * 2.0 * 3.141592653589793 / 60.0 * model.rotor_radius:.1f} m/s · "
                f"Hs {physics.wave_height_m:g}/T {physics.wave_period_s:g} · "
                f"{SHAPE_LABELS[model.params.shape]} "
                f"D{model.params.diameter:g}/T{model.params.draft:g} · "
                f"blade C×{model.turbine.blade_chord_scale:g}"
                f"/t×{model.turbine.blade_thickness_scale:g} · "
                f"tower×{model.turbine.tower_diameter_scale:g} · "
                f"geometry {model.quality['surface_signature']}"
            ),
        }

    def _show_horizontal_scene(self, mode: str) -> None:
        """Replace any VAWT scene before the horizontal-axis UI is painted."""
        if not hasattr(self, "viewer"):
            return
        model = getattr(self, "model", None)
        if model is None:
            self.refresh_model(show_errors=False)
            return
        self.viewer.set_model(
            model.parts,
            model.lines,
            scene_info=self._horizontal_scene_info(model),
        )
        self.viewer.set_sea_state(mode)

    def _schedule_model_refresh(self):
        job = getattr(self, "_model_job", None)
        if job is not None:
            self.root.after_cancel(job)
        self._model_job = self.root.after(
            260, lambda: self.refresh_model(show_errors=False)
        )

    def _on_shape_changed(self) -> None:
        """Switch a shape's default hull scale instead of reusing the spar's."""
        new_shape = self.shape_var.get()
        old_shape = getattr(self, "_last_shape", "spar")
        self._last_shape = new_shape
        if new_shape == old_shape:
            return
        old_d, old_t = SHAPE_DEFAULTS.get(old_shape, SHAPE_DEFAULTS["spar"])
        new_d, new_t = SHAPE_DEFAULTS.get(new_shape, SHAPE_DEFAULTS["spar"])
        try:
            diameter = self._value("平台直径")
            draft = self._value("吃水深度")
        except (KeyError, ValueError):
            self._schedule_model_refresh()
            return
        # Only replace values the user has not edited by hand.
        if abs(diameter - old_d) < 1e-6 and abs(draft - old_t) < 1e-6:
            for key, value in (("平台直径", new_d), ("吃水深度", new_t)):
                entry = self.entries[key]
                entry.delete(0, "end")
                entry.insert(0, f"{value:g}")
        self._schedule_model_refresh()

    def refresh_model(self, show_errors: bool = True) -> bool:
        self._model_job = None
        if (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            == TurbineAxis.VERTICAL.value
        ):
            return True
        try:
            diameter = self._value("平台直径")
            draft = self._value("吃水深度")
            mesh_level = int(round(self._value("网格等级")))
            rotor_radius = self._value("风轮半径")
            hub_height = self._value("轮毂高度")
            chord_scale = self._value("弦长倍率")
            thickness_scale = self._value("厚度倍率")
            tower_scale = self._value("塔筒粗细")
            shape = self.shape_var.get()
        except (ValueError, KeyError) as error:
            if show_errors:
                messagebox.showerror("模型参数错误", str(error))
            self._log(f"模型参数错误：{error}")
            return False

        key = (
            shape,
            round(diameter, 6),
            round(draft, 6),
            mesh_level,
            round(rotor_radius, 6),
            round(hub_height, 6),
            round(chord_scale, 6),
            round(thickness_scale, 6),
            round(tower_scale, 6),
        )
        if key == self._model_key and self.model is not None:
            # Nothing changed; rebuilding and re-projecting 1900 faces would
            # only cost a redraw on every button press.
            return True
        geometry_changed = self.model is not None and key != self._model_key

        try:
            model = build_model(
                shape,
                diameter,
                draft,
                mesh_level,
                BASE_CONFIG["platform"],
                BASE_CONFIG["environment"]["rho_water"],
                rotor_radius,
                hub_height,
                blade_chord_scale=chord_scale,
                blade_thickness_scale=thickness_scale,
                tower_diameter_scale=tower_scale,
            )
        except (ValueError, KeyError) as error:
            if show_errors:
                messagebox.showerror("模型参数错误", str(error))
            self._log(f"模型参数错误：{error}")
            return False

        self._model_key = key
        self.model = model
        if geometry_changed:
            self.last_cfd_status = None
            self.last_case_dir = None
            self.results_by_mode.clear()
            for card in self.cards.values():
                card.configure(text="—")
        self.viewer.set_model(
            model.parts,
            model.lines,
            scene_info=self._horizontal_scene_info(model),
        )
        hydro = model.hydro
        self.geometry_label.configure(
            text=(
                f"{SHAPE_LABELS[model.params.shape]} · 排水 {hydro['displaced_volume']:,.0f} m³ "
                f"/ {hydro['mass'] / 1000.0:,.0f} t\n"
                f"水线 {hydro['waterplane_area']:,.0f} m² · 稳性高 {hydro['metacentric_height']:.1f} m · "
                f"纵摇惯量 {hydro['inertia_y']:.2e} kg·m²\n"
                f"{model.surface_faces:,} 表面面元\n"
                f"预计体网格 {model.mesh['estimated_cells'] / 1e6:.2f} M 单元"
                f"（{MESH_LABELS[model.params.mesh_level]}）"
                f"\n几何质量 {'通过' if model.quality['ok'] else '需检查'}"
                f" · 闭合部件 {model.quality['closed_parts']}/{model.quality['parts']}"
                f" · 零面积面 {model.quality['zero_area_faces']}"
                f"\n叶片最小弦长 {model.quality['blade_min_chord_m']:.2f} m"
                f" · 最大厚度 {model.quality['blade_max_thickness_m']:.2f} m"
                f" · 轮毂半径 {model.quality['hub_radius_m']:.2f} m"
                f" · ID {model.quality['surface_signature']}"
            )
        )
        if hasattr(self, "geometry_badge"):
            self.geometry_badge.configure(
                text=(
                    f"Geometry · {'PASS' if model.quality['ok'] else 'CHECK'}"
                    f" · {model.quality['surface_signature']}"
                ),
                fg=GREEN if model.quality["ok"] else AMBER,
            )
        self._update_mesh_options_label()
        self._log(
            f"模型已联动：{SHAPE_LABELS[model.params.shape]}，"
            f"D={model.params.diameter:g} m，T={model.params.draft:g} m，"
            f"R={model.turbine.rotor_radius:g} m，"
            f"H={model.turbine.hub_height:g} m，"
            f"{model.mesh['estimated_cells'] / 1e6:.2f} M 单元"
        )
        return True

    def run_simulation(self):
        if (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            == TurbineAxis.VERTICAL.value
        ):
            self.run_vawt()
            return
        paused = getattr(self, "_paused_job", None)
        if paused is not None:
            paused_case, paused_status = paused
            self._open_job_progress(
                str(paused_case),
                str(paused_status.get("mode", "vof")),
            )
            return
        external = getattr(self, "_external_job", None)
        if external is not None and self.jobs.busy_key() is None:
            external_case, external_status = external
            self._open_job_progress(
                str(external_case),
                str(external_status.get("mode", "vof")),
            )
            return
        # The main button is now the OpenFOAM-first path. The reduced-order C
        # core remains available only to the legacy CLI/tests, never as the
        # source of the desktop result cards.
        if self.simulation_mode == "vof":
            self.run_vof()
            return
        if self.simulation_mode == "blade_wall":
            self.run_blade_wall()
            return
        if self.simulation_mode == "turbulent":
            self.run_rans_3d()
            return
        self.open_cloud_map()

    def _set_axis(self, axis: str) -> None:
        """Switch the top-level turbine-axis state without crossing solvers."""
        try:
            requested = TurbineAxis(str(axis))
        except ValueError:
            self._log(f"未知风机构型：{axis}")
            return
        target_mode = self.workspace.activate_axis(requested)
        self.turbine_axis = requested.value
        if requested is TurbineAxis.VERTICAL:
            self._set_vertical_mode(target_mode)
        else:
            self._set_mode(target_mode)

    def _set_mode(self, mode: str) -> None:
        """Switch between the platform teaching cases and full coupled VOF."""
        if mode in VERTICAL_STUDY_MODES:
            self._set_vertical_mode(mode)
            return
        if mode not in ("laminar", "turbulent", "blade_wall", "vof"):
            return
        self.turbine_axis = TurbineAxis.HORIZONTAL.value
        workspace = getattr(self, "workspace", None)
        if workspace is not None:
            workspace.select_mode(mode)
        if mode in ("laminar", "turbulent", "blade_wall"):
            self.last_single_mode = mode
        if mode == self.simulation_mode:
            self._show_horizontal_scene(mode)
            self._paint_mode(mode)
            if hasattr(self, "axis_buttons"):
                self._paint_axis()
            return
        self.simulation_mode = mode
        if mode == "vof" and not self._vof_parameters_restored:
            self._restore_last_vof_parameters()
        self._paint_mode(mode)
        if hasattr(self, "axis_buttons"):
            self._paint_axis()
        self._show_horizontal_scene(mode)
        if hasattr(self, "cards"):
            for card_key in self.cards:
                self.cards[card_key].configure(text="—")
        if hasattr(self, "card_labels"):
            for card_key, label in self.card_labels.items():
                label.configure(text=self._card_label(card_key, mode))
        if mode == "vof" and hasattr(self, "cards"):
            case_dir = self._vof_case_dir()
            status = self._current_case_status(case_dir)
            if status:
                self._populate_vof_cards(status, case_dir)
        if hasattr(self, "mode_hint"):
            self.mode_hint.configure(
                text=(
                    "3D RANS · k-ω SST"
                    if mode == "turbulent"
                    else "六层近壁 · MMG 外场 · k-ω SST"
                    if mode == "blade_wall"
                    else "VOF + MRF + 6DOF"
                    if mode == "vof"
                    else "仅浮体主柱 · 无波浪/叶片"
                )
            )
        if hasattr(self, "results_flow_label"):
            self.results_flow_label.configure(
                text=(
                    "参数 → 主柱 O 型网格 → RANS → 云图"
                    if mode == "turbulent"
                    else "叶片 → 六层近壁 → MMG 外场 → RANS → y+/Cp"
                    if mode == "blade_wall"
                    else "完整风机 → VOF + MRF + 6DOF"
                    if mode == "vof"
                    else "浮体主柱 → 单相网格 → OpenFOAM → 云图"
                )
            )
        if hasattr(self, "mesh_options_label"):
            self._update_mesh_options_label()
        if hasattr(self, "run_button") and not self.running:
            self.run_button.configure(
                text=(
                    "运行三维湍流"
                    if mode == "turbulent"
                    else "运行近壁叶片校核"
                    if mode == "blade_wall"
                    else "运行完整耦合"
                    if mode == "vof"
                    else "运行 CFD"
                )
            )
        self._log(
            "已切换到湍流分支（三维 RANS，k-ω SST）"
            if mode == "turbulent"
            else "已切换到六层近壁叶片校核（单叶片研究模型）"
            if mode == "blade_wall"
            else "已切换到完整耦合（VOF + 叶片 MRF + 6DOF；会按内存自动降网格）"
            if mode == "vof"
            else "已切换到单相教学分支（主柱，不考虑波浪）"
        )

    def _set_vertical_mode(self, mode: str) -> None:
        if mode not in VERTICAL_STUDY_MODES:
            return
        previous_mode = getattr(self, "simulation_mode", None)
        workspace = getattr(self, "workspace", None)
        if workspace is not None:
            workspace.select_mode(mode)
        self.turbine_axis = TurbineAxis.VERTICAL.value
        self.simulation_mode = mode
        self.last_vertical_mode = mode
        entry = getattr(self, "vertical_entries", {}).get("网格目标")
        if entry is not None:
            try:
                current_target = int(float(entry.get()))
            except (TypeError, ValueError):
                current_target = 0
            previous_target = (
                VERTICAL_MESH_DEFAULTS.get(previous_mode)
                if previous_mode in VERTICAL_MESH_DEFAULTS
                else VERTICAL_MESH_DEFAULTS["vertical_teaching"]
            )
            next_target = VERTICAL_MESH_DEFAULTS[mode]
            if current_target == previous_target:
                entry.delete(0, tk.END)
                entry.insert(0, str(next_target))
                self._update_vertical_summary()
        if hasattr(self, "vertical_teaching_button"):
            self._paint_vertical_mode(mode)
        if hasattr(self, "axis_buttons"):
            self._paint_axis()
        self._show_vertical_scene(mode)
        for card in getattr(self, "cards", {}).values():
            card.configure(text="—")
        for card_key, label in getattr(self, "card_labels", {}).items():
            label.configure(text=self._card_label(card_key, mode))
        current = self._current_vawt_status()
        if current is not None:
            status_case, current_status = current
            self.last_case_dir = status_case
            self._populate_vawt_cards(current_status, status_case)
        else:
            self._populate_vertical_cards(mode)
        if hasattr(self, "results_flow_label"):
            self.results_flow_label.configure(
                text=(
                    "VAWT 几何 → 三维致动线背景网格 → OpenFOAM 体积力"
                    if mode == "vertical_alm"
                    else "教学映射 → ALM 粗解 → C 场映射 → kOmegaSST RANS"
                    if mode == "vertical_real"
                    else "VAWT 几何 → 2.5D 网格 → C 内核 + OpenFOAM"
                )
            )
        run_label = getattr(self, "run_label", None)
        if run_label is not None:
            quality = getattr(self, "vawt_model", None)
            run_label.configure(
                text=(
                    "垂直轴模型 PASS · 双阶段 ALM→RANS 已就绪"
                    if quality is not None and quality.quality["ok"]
                    else "垂直轴模型 CHECK · 检查参数后运行"
                )
            )
        self._log(
            "已切换到垂直轴教学演示：C/DMS 与网格预览模式"
            if mode == "vertical_teaching"
            else "已切换到垂直轴真实工况：ALM 粗解 + kOmegaSST RANS"
            if mode == "vertical_real"
            else "已切换到垂直轴致动线：固定网格体积力稳态求解"
        )

    def _paint_vertical_mode(self, mode: str) -> None:
        for key, button in (
            ("vertical_teaching", self.vertical_teaching_button),
            ("vertical_real", self.vertical_real_button),
            ("vertical_alm", self.vertical_alm_button),
        ):
            active = key == mode
            button.configure(
                bg=BLUE if active else PANEL_2,
                fg="#07111c" if active else MUTED,
                activebackground="#7dbdff" if active else "#223247",
                activeforeground="#07111c" if active else TEXT,
            )

    def _pack_horizontal_content(self) -> None:
        anchor = getattr(self, "status_heading", None)
        widgets = (
            (
                getattr(self, "horizontal_mesh_card", None),
                {"fill": "x", "pady": (0, 7)},
            ),
            (
                getattr(self, "horizontal_environment", None),
                {"fill": "x"},
            ),
            (
                getattr(self, "horizontal_geometry", None),
                {"fill": "x", "pady": (7, 0)},
            ),
            (
                getattr(self, "horizontal_controller", None),
                {"fill": "x", "pady": (6, 0)},
            ),
        )
        for widget, options in widgets:
            if widget is None:
                continue
            if not widget.winfo_manager():
                if anchor is not None:
                    widget.pack(before=anchor, **options)
                else:
                    widget.pack(**options)

    def _hide_horizontal_content(self) -> None:
        for attribute in (
            "horizontal_mesh_card",
            "horizontal_environment",
            "horizontal_geometry",
            "horizontal_controller",
        ):
            widget = getattr(self, attribute, None)
            if widget is not None and widget.winfo_manager():
                widget.pack_forget()

    def _paint_axis(self) -> None:
        """Project the active top-level axis into header, panels and action."""
        axis = self.turbine_axis
        vertical = axis == TurbineAxis.VERTICAL.value
        for key, button in getattr(self, "axis_buttons", {}).items():
            active = key == axis
            running = self._axis_has_active_job(key)
            label = (
                "水平轴  HAWT"
                if key == TurbineAxis.HORIZONTAL.value
                else "垂直轴  VAWT"
            )
            button.configure(
                text=f"{label} · 运行中" if running else label,
                bg=BLUE if active else PANEL_2,
                fg="#07111c" if active else MUTED,
                activebackground="#7dbdff" if active else "#223247",
                activeforeground="#07111c" if active else TEXT,
                highlightbackground=BLUE if active else LINE,
            )
        horizontal_solver = getattr(self, "horizontal_solver", None)
        vertical_solver = getattr(self, "vertical_solver", None)
        if horizontal_solver is not None:
            if vertical:
                horizontal_solver.grid_remove()
            elif not horizontal_solver.winfo_manager():
                horizontal_solver.grid()
        if vertical_solver is not None:
            if vertical:
                if not vertical_solver.winfo_manager():
                    vertical_solver.grid()
            else:
                vertical_solver.grid_remove()

        vertical_panel = getattr(self, "vertical_panel", None)
        if vertical:
            self._hide_horizontal_content()
            if vertical_panel is not None and not vertical_panel.winfo_manager():
                anchor = getattr(self, "status_heading", None)
                if anchor is not None:
                    vertical_panel.pack(
                        fill="x",
                        before=anchor,
                        pady=(0, 7),
                    )
                else:
                    vertical_panel.pack(fill="x", pady=(0, 7))
        else:
            if vertical_panel is not None and vertical_panel.winfo_manager():
                vertical_panel.pack_forget()
            self._pack_horizontal_content()

        mode = self.simulation_mode
        if hasattr(self, "axis_mode_note"):
            self.axis_mode_note.configure(
                text=(
                    f"当前：垂直轴 / {MODE_LABELS.get(mode, mode)}"
                    " · C 内核 + OpenFOAM"
                    if vertical
                    else f"当前：水平轴 / {MODE_LABELS.get(mode, mode)}"
                    " · 沿用现有求解链"
                )
            )
        if hasattr(self, "header_subtitle"):
            self.header_subtitle.configure(
                text=(
                    "垂直轴 VAWT · 教学演示 / 真实工况 ALM→RANS · "
                    "C 映射内核 + OpenFOAM"
                    if vertical
                    else "统一几何 · NREL 5 MW 三叶片 · "
                    "VOF 波浪 · MRF 风轮 · 6DOF"
                )
            )
        if hasattr(self, "geometry_badge"):
            if vertical:
                vawt = getattr(self, "vawt_model", None)
                self.geometry_badge.configure(
                    text=(
                        "Geometry · VAWT pending"
                        if vawt is None
                        else (
                            f"Geometry · "
                            f"{'PASS' if vawt.quality['ok'] else 'CHECK'}"
                            f" · {vawt.quality['surface_signature']}"
                        )
                    ),
                    fg=(
                        AMBER
                        if vawt is None
                        else GREEN
                        if vawt.quality["ok"]
                        else AMBER
                    ),
                )
            elif getattr(self, "model", None) is not None:
                self.geometry_badge.configure(
                    text=(
                        f"Geometry · "
                        f"{'PASS' if self.model.quality['ok'] else 'CHECK'}"
                        f" · {self.model.quality['surface_signature']}"
                    ),
                    fg=GREEN if self.model.quality["ok"] else AMBER,
                )
        run_button = getattr(self, "run_button", None)
        if run_button is not None:
            if vertical:
                run_button.configure(
                    state="normal",
                    text=self._vertical_run_label(),
                )
                for attribute in (
                    "mesh_button",
                    "cloud_button",
                    "result_button",
                ):
                    button = getattr(self, attribute, None)
                    if button is not None:
                        button.configure(state="normal")
            else:
                run_button.configure(state="normal")
                self._update_action_buttons()

    def _vertical_run_label(self) -> str:
        """Keep the main action explicit for every independent VAWT lane."""
        if any(
            item["spec"].study_mode == self.simulation_mode
            for item in getattr(self, "pending_vawt_jobs", [])
        ):
            return "等待求解资源…"
        if self._axis_has_active_job(TurbineAxis.VERTICAL.value):
            return "查看 VAWT 进度…"
        return {
            "vertical_real": "运行真实工况 · ALM→RANS",
            "vertical_alm": "运行致动线 · OpenFOAM",
        }.get(self.simulation_mode, "运行教学设计 · C/DMS")

    @staticmethod
    def _vawt_torque_caption(mode: str | None = None) -> str:
        if mode == "vertical_alm":
            return "致动线固定网格体积力 · 方位角载荷扫描"
        if mode == "vertical_real":
            return "ALM 初场 + kOmegaSST RANS · 细网格方位角载荷"
        return "C/DMS 一圈方位角转矩"

    @staticmethod
    def _vawt_mesh_caption(mode: str | None = None) -> str:
        if mode == "vertical_alm":
            return "三维致动线背景网格 · front/back patch"
        if mode == "vertical_real":
            return "三维 ALM 初场 + kOmegaSST RANS · front/back patch"
        return "实际单层棱柱网格 · front/back empty"

    def _restore_last_vof_parameters(self) -> None:
        """Restore the latest worker snapshot instead of UI defaults on restart."""
        self._vof_parameters_restored = True
        payload = _json_dict(self._vof_case_dir() / "vof_input.json")
        if not payload or not hasattr(self, "entries"):
            return
        try:
            spec = RunSpec.from_worker_payload(payload)
            physics = VofPhysicsSettings.from_worker_payload(payload)
        except (TypeError, ValueError, RunSpecError) as error:
            self._log(f"最近完整耦合参数无法恢复：{error}")
            return
        self.vof_mesh_target_cells = spec.target_cells
        if hasattr(self, "shape_var"):
            self.shape_var.set(spec.shape)
        values = {
            "风速": spec.wind_ms,
            "平台直径": spec.diameter_m,
            "吃水深度": spec.draft_m,
            "网格等级": spec.mesh_level,
            "风轮半径": spec.rotor_radius_m,
            "轮毂高度": spec.hub_height_m,
            "弦长倍率": spec.blade_chord_scale,
            "厚度倍率": spec.blade_thickness_scale,
            "塔筒粗细": spec.tower_diameter_scale,
            "波高": physics.wave_height_m,
            "波周期": physics.wave_period_s,
            "仿真时长": physics.end_time_s,
            "时间步长": physics.initial_delta_t_s,
            "水深": physics.water_depth_m,
        }
        for key, value in values.items():
            entry = self.entries.get(key)
            if entry is None:
                continue
            entry.delete(0, tk.END)
            entry.insert(0, f"{value:g}")
        self._update_physics_summary()
        self.refresh_model(show_errors=False)

    def run_rans_3d(self):
        """Steady 3D RANS with k-omega SST on the floating platform only."""
        if not self.refresh_model():
            return
        if self.model is None:
            return
        if self.model.params.shape != "spar":
            messagebox.showinfo(
                "三维湍流",
                "当前结构化三维 O 型网格只覆盖单柱式（spar）主柱。"
                "半潜式和驳船需要多柱分区贴体网格，暂不冒充科研结果。",
                parent=self.root,
            )
            return
        self._launch_background_job(
            "ogrid3d", self._turbulent_case_dir(), self.model, self._value("风速")
        )

    def run_vof(self):
        """Full turbine: VOF waves, blade MRF and six-DOF platform motion."""
        if not self.refresh_model():
            return
        self._launch_background_job(
            "vof", self._vof_case_dir(), self.model, self._value("风速")
        )

    def run_blade_wall(self):
        """Run the six-layer single-blade wall-resolved research case."""
        if not self.refresh_model() or self.model is None:
            return
        turbine = self._turbine_parameters()
        unsupported = []
        if abs(turbine.rotor_radius - 63.0) > 1e-9:
            unsupported.append("风轮半径需为 63 m")
        if abs(turbine.hub_height - 90.0) > 1e-9:
            unsupported.append("轮毂高度需为 90 m")
        if abs(turbine.blade_chord_scale - 1.0) > 1e-9:
            unsupported.append("弦长倍率需为 1")
        if abs(turbine.blade_thickness_scale - 1.0) > 1e-9:
            unsupported.append("厚度倍率需为 1")
        if abs(turbine.hub_radius - 1.8) > 1e-9:
            unsupported.append("轮毂半径需为 1.8 m")
        if abs(turbine.blade_root_radius - 1.5) > 1e-9:
            unsupported.append("叶片根部半径需为 1.5 m")
        if unsupported:
            messagebox.showinfo(
                "近壁网格尚未覆盖该几何",
                "当前六层近壁基准网格固定为 NREL 5 MW R=63 m、"
                "轮毂高度 90 m、弦长/厚度倍率 1。\n\n"
                + "、".join(unsupported),
                parent=self.root,
            )
            return
        case_dir = self._blade_wall_case_dir()
        if not (case_dir / "boundary_layer_manifest.json").is_file():
            messagebox.showerror(
                "近壁网格未准备",
                "未找到已验证的六层近壁算例。请先运行一次"
                "“近壁网格准备”，完成后再启动求解。",
                parent=self.root,
            )
            return
        self._launch_background_job(
            "blade_wall",
            case_dir,
            self.model,
            self._value("风速"),
        )

    def _blade_wall_case_dir(self) -> Path:
        return ROOT / "openfoam_cases" / "blade_wall_study_hub90_correct"

    def _vof_case_dir(self) -> Path:
        if getattr(self, "model", None) is None:
            return ROOT / "openfoam_cases" / "vof_blade_nrel5mw_unified"
        params = self.model.params
        target = int(self.vof_mesh_target_cells)
        turbine = self._turbine_parameters()
        if (
            params.shape == "spar"
            and abs(params.diameter - 9.4) < 1e-9
            and abs(params.draft - 120.0) < 1e-9
            and int(params.mesh_level) == 2
            and target == 930_000
            and abs(turbine.rotor_radius - 63.0) < 1e-9
            and abs(turbine.hub_height - 90.0) < 1e-9
            and abs(turbine.hub_radius - 1.8) < 1e-9
            and abs(turbine.blade_chord_scale - 1.0) < 1e-9
            and abs(turbine.blade_thickness_scale - 1.0) < 1e-9
            and abs(turbine.tower_diameter_scale - 1.0) < 1e-9
        ):
            return ROOT / "openfoam_cases" / "vof_blade_nrel5mw_unified"
        return ROOT / "openfoam_cases" / (
            f"vof_{params.shape}"
            f"_D{params.diameter:g}"
            f"_T{params.draft:g}"
            f"_L{int(params.mesh_level)}"
            f"_N{target}"
            f"_R{turbine.rotor_radius:g}"
            f"_H{turbine.hub_height:g}"
            f"_C{turbine.blade_chord_scale:g}"
            f"_t{turbine.blade_thickness_scale:g}"
            f"_W{turbine.tower_diameter_scale:g}"
            f"_G{turbine.signature}"
        )

    def _active_case_dir(self) -> Path:
        if self.simulation_mode == "vof":
            return self._vof_case_dir()
        if self.simulation_mode == "blade_wall":
            return self._blade_wall_case_dir()
        if self.simulation_mode == "turbulent":
            return self._turbulent_case_dir()
        return self._case_dir()

    def _turbine_parameters(self) -> TurbineParameters:
        model = getattr(self, "model", None)
        turbine = getattr(model, "turbine", None)
        return (
            turbine
            if isinstance(turbine, TurbineParameters)
            else TurbineParameters()
        )

    def _vof_worker_payload(self) -> dict:
        if self.model is None:
            raise RuntimeError("模型尚未生成")
        physics = self._vof_physics_settings()
        turbine = self._turbine_parameters()
        return {
            **physics.worker_payload(),
            "cores": VOF_CORES,
            "shape": self.model.params.shape,
            "diameter": float(self.model.params.diameter),
            "draft": float(self.model.params.draft),
            "mesh_level": int(self.model.params.mesh_level),
            "target_cells": int(self.vof_mesh_target_cells),
            "rotor_radius": float(turbine.rotor_radius),
            "hub_height": float(turbine.hub_height),
            "hub_radius": float(turbine.hub_radius),
            "blade_chord_scale": float(turbine.blade_chord_scale),
            "blade_thickness_scale": float(turbine.blade_thickness_scale),
            "tower_diameter_scale": float(turbine.tower_diameter_scale),
            "turbine_signature": turbine.signature,
            "motion": True,
            "local_inflow": True,
            "abl": True,
            "current": 0.0,
            "model_version": "nrel5mw-unified-v1",
        }

    def _turbulent_case_dir(self) -> Path:
        params = self.model.params
        target = int(self._effective_mesh_options()["target_cells"])
        return (
            ROOT
            / "openfoam_cases"
            / (
                f"ogrid3d_{params.shape}_D{params.diameter:g}"
                f"_T{params.draft:g}_N{target}"
            )
        )

    def _case_dir(self) -> Path:
        """One directory per geometry + mesh setting.

        Mesh and contour share it on purpose: the CFD run writes the mesh, and
        the mesh view then reuses that same mesh instead of cutting it again.
        """
        if self.model is None:
            raise RuntimeError("模型尚未生成")
        params = self.model.params
        turbine = self._turbine_parameters()
        options = self._effective_mesh_options()
        wake = int(options.get("wake_level", 1)) if options.get("wake_refinement") else 0
        wake_tag = {
            "graded": "g",
            "near_far": "gf",
        }.get(str(options.get("wake_profile", "single")), "")
        tag = (
            f"n{int(options['target_cells']) // 1000}k"
            f"_s{int(options['snappy_surface_level'])}"
            f"_b{int(options['boundary_layers'])}"
            f"_d{options['domain_factor']:g}"
            f"_w{wake_tag}{wake}"
        )
        return ROOT / "openfoam_cases" / (
            f"cfd_{params.shape}"
            f"_D{params.diameter:g}"
            f"_T{params.draft:g}"
            f"_L{params.mesh_level}"
            f"_{tag}"
            f"_G{turbine.signature}"
        )

    def _run_key(self, speed: float) -> str:
        if self.simulation_mode == "blade_wall":
            rpm = VOF_RPM
            return "|".join(
                (
                    "blade-wall",
                    f"{speed:g}",
                    f"{rpm:g}",
                    "63",
                    "90",
                    "1.5",
                    case_revision(),
                    generator_revision(),
                    self._turbine_parameters().signature,
                )
            )
        if self.simulation_mode == "vof":
            params = self.model.params if self.model else None
            if params is None:
                return ""
            try:
                physics = self._vof_physics_settings()
            except (TypeError, ValueError, VofPhysicsError):
                return ""
            return build_vof_run_key(
                wind=float(speed),
                rpm=physics.rpm,
                end_time=physics.end_time_s,
                shape=params.shape,
                diameter=params.diameter,
                draft=params.draft,
                mesh_level=params.mesh_level,
                target_cells=int(self.vof_mesh_target_cells),
                case_revision=case_revision(),
                generator_revision=generator_revision(),
                turbine_revision=self._turbine_parameters().signature,
                initial_delta_t=physics.initial_delta_t_s,
                wave_height=physics.wave_height_m,
                wave_period=physics.wave_period_s,
            )
        options = self._effective_mesh_options()
        wake = (
            int(options.get("wake_level", 1))
            if options.get("wake_refinement", True)
            else 0
        )
        return "|".join(
            str(item)
            for item in (
                self.model.params.shape if self.model else "",
                f"{self.model.params.diameter:g}" if self.model else "",
                f"{self.model.params.draft:g}" if self.model else "",
                self._turbine_parameters().signature if self.model else "",
                f"{speed:g}",
                int(options["target_cells"]),
                f"{options['background_cell_m']:g}",
                int(options["snappy_surface_level"]),
                f"{options.get('first_layer_ratio', 0):g}",
                int(options["boundary_layers"]),
                f"{options['domain_factor']:g}",
                str(options.get("wake_profile", "single")),
                wake,
            )
        )

    def _mesh_target_max(self) -> int:
        return (
            TURBULENT_TARGET_MAX
            if self.simulation_mode == "turbulent"
            else MESH_TARGET_MAX
        )

    def _default_mesh_options(self) -> dict[str, float | int | str]:
        if self.model is None:
            return {}
        turbulent = self.simulation_mode == "turbulent"
        return {
            "target_cells": (
                TURBULENT_TARGET_DEFAULT if turbulent else MESH_TARGET_DEFAULT
            ),
            "snappy_surface_level": 2,
            "boundary_layers": 3 if turbulent else 2,
            "domain_factor": 6.0,
            "wake_level": 1,
        }

    def _plan_for_target(self, target_cells: int, domain_factor: float) -> dict:
        """Turn a target cell count into cell size and refinement strategy.

        Above the graded threshold, spend the budget on a coarse background
        plus a level-2 wake box instead of a uniform background.  This keeps
        the body cell size (background / 2**surface_level) unchanged while
        making the wake twice as fine; below the threshold, keep the old
        single-box / uniform behaviour.
        """
        target = max(MESH_TARGET_MIN, min(MESH_TARGET_MAX, int(target_cells)))
        cell = background_cell_for_target(self.model, target, domain_factor)
        # Above ~200k the old heuristic switched the wake box off because a
        # fine background "already paid" for the wake.  Measured on this case,
        # the opposite is true: a coarser background plus a graded wake box
        # gives a 1.225 m wake at 343,183 cells (vs 383,772 cells at 2.45 m).
        # Keep the same surface cell size by doubling the background and adding
        # one surface level; spend the saved cells on the wake instead.
        graded = target >= GRADED_WAKE_TARGET_MIN
        if graded:
            cell = min(20.0, cell * 2.0)
            return {
                "target_cells": target,
                "background_cell_m": round(cell, 2),
                "wake_refinement": True,
                "wake_level": 2,
                "wake_profile": "graded",
                "snappy_surface_level": 3,
                "strategy": "尾流分级加密",
            }
        wake = cell > WAKE_CELL_THRESHOLD_M
        if wake:
            # The single wake box adds cells at the background level, so the
            # same target needs a slightly coarser background to land on it.
            cell = min(20.0, cell * 1.10)
        return {
            "target_cells": target,
            "background_cell_m": round(cell, 2),
            "wake_refinement": wake,
            "wake_level": 1,
            "wake_profile": "single" if wake else "none",
            "strategy": "尾流加密" if wake else "均匀划分",
        }

    def _effective_mesh_options(self) -> dict[str, float | int | str]:
        if self.model is None:
            return {}
        # The initialized RunSpec may provide only target_cells. Fill every
        # strategy field from the mode defaults before deriving the plan so a
        # partial initialization cannot fail later in _case_dir().
        base = {
            **self._default_mesh_options(),
            **(self.mesh_options or {}),
        }
        turbulent = self.simulation_mode == "turbulent"
        target = int(base.get("target_cells", MESH_TARGET_DEFAULT))
        if turbulent:
            target = max(
                TURBULENT_TARGET_MIN,
                min(target, TURBULENT_TARGET_MAX),
            )
        plan = self._plan_for_target(
            target,
            float(base.get("domain_factor", 6.0)),
        )
        surface_level = int(base.get("snappy_surface_level", 2))
        if plan.get("wake_profile") in {"graded", "near_far"}:
            # Automatic plan: graded wake needs one extra surface level so the
            # body cell size stays the same while the background is coarsened.
            surface_level = max(
                surface_level,
                int(plan.get("snappy_surface_level", 3)),
            )
        options = {
            **base,
            **plan,
            "snappy_surface_level": surface_level,
            "boundary_layers": int(base.get("boundary_layers", 2)),
        }
        if turbulent:
            # 5 % is the thinnest relative first layer snappy actually
            # extrudes on this STL; the measured y+ is reported in the result
            # instead of being assumed to sit in the wall-function band.
            options["first_layer_ratio"] = 0.05
            options["boundary_layers"] = max(
                3, int(options["boundary_layers"])
            )
        return options

    def _update_mesh_options_label(self) -> None:
        if self.simulation_mode == "vof":
            try:
                physics = self._vof_physics_settings()
            except (TypeError, ValueError, VofPhysicsError) as error:
                self.mesh_options_label.configure(
                    text=f"物理参数未通过校验：{error}",
                    fg=RED,
                )
                return
            turbine = self._turbine_parameters()
            target_cells = int(self.vof_mesh_target_cells)
            wall_plan = plan_blade_wall_mesh(
                wind_ms=physics.wind_ms,
                rpm=physics.rpm,
                rotor_radius_m=float(turbine.rotor_radius),
                requested_rotor_level=5,
                target_cells=target_cells,
            )
            wall_candidate = plan_blade_wall_mesh(
                wind_ms=physics.wind_ms,
                rpm=physics.rpm,
                rotor_radius_m=float(turbine.rotor_radius),
                requested_rotor_level=5,
                target_cells=target_cells,
                enable_layers=True,
            )
            layer_note = (
                f"叶片边界层 {wall_plan.n_layers} 层 · "
                if wall_plan.enabled
                else (
                    "叶片边界层候选 "
                    f"{wall_candidate.n_layers} 层（质量闸门未通过前不启用）· "
                )
            )
            self.mesh_options_label.configure(
                text=(
                    "网格预算（完整耦合）\n"
                    f"目标 {target_cells:,} 单元 · "
                    f"R{turbine.rotor_radius:g}/H{turbine.hub_height:g} · "
                    f"叶片 C×{turbine.blade_chord_scale:g}"
                    f"/t×{turbine.blade_thickness_scale:g} · "
                    f"塔径×{turbine.tower_diameter_scale:g} · "
                    "圆柱距离壳 + 水线分级 + MRF\n"
                    f"U={physics.wind_ms:g} m/s · Ω={physics.rpm:g} rpm"
                    f" · Hs={physics.wave_height_m:g} m"
                    f" · T={physics.wave_period_s:g} s"
                    f" · t={physics.end_time_s:g} s · "
                    f"初始 Δt={physics.initial_delta_t_s:g} s\n"
                    + layer_note
                    + f"候选首层 {wall_candidate.first_layer_m * 1e3:.3g} mm · "
                    f"目标 y+ {wall_candidate.target_y_plus_low:.0f}–"
                    f"{wall_candidate.target_y_plus_high:.0f}"
                ),
                fg=MUTED,
            )
            return
        if self.simulation_mode == "blade_wall":
            turbine = self._turbine_parameters()
            try:
                rpm = self._vof_physics_settings().rpm
            except (TypeError, ValueError, VofPhysicsError):
                rpm = VOF_RPM
            self.mesh_options_label.configure(
                text=(
                    "六层近壁叶片校核（独立研究模型）\n"
                    "pyHyp 六层壳 + TetGen 外场 + MMG 优化 + 非共形界面\n"
                    f"R={turbine.rotor_radius:g} m · H={turbine.hub_height:g} m · "
                    f"U={self._value('风速'):g} m/s · Ω={rpm:g} rpm\n"
                    "固定基准几何：NREL 5 MW，弦长/厚度倍率 1.0"
                ),
                fg=MUTED,
            )
            return
        if self.simulation_mode == "turbulent":
            params = self.model.params if self.model else None
            options = self._effective_mesh_options()
            target = int(options["target_cells"])
            n_tan, n_z = o_grid_counts(target)
            actual = N_WEDGE * N_RAD * n_tan * n_z
            self.mesh_options_label.configure(
                text=(
                    "网格参数（结构化 O 型）\n"
                    f"目标 {target:,} 单元 · "
                    f"O-grid {N_WEDGE}×{N_RAD}×{n_tan}×{n_z}"
                    f" = {actual:,} 单元 · y+ 壁面处理"
                    + (
                        f" · D{params.diameter:g} / T{params.draft:g}"
                        if params
                        else ""
                    )
                )
            )
            return
        options = self._effective_mesh_options()
        if not options:
            return
        tag = "自定义" if self.mesh_options else "自动快速"
        self.mesh_options_label.configure(
            text=(
                f"网格参数（{tag}）\n"
                f"目标 {int(options['target_cells']):,} 单元 · "
                f"背景 {options['background_cell_m']:g} m · "
                f"{options['strategy']} · "
                f"表面 {options['snappy_surface_level']} 级 · "
                f"边界层 {options['boundary_layers']} · "
                "圆柱/水线距离过渡"
                + (
                    f"（首层 {float(options['first_layer_ratio']) * 100:.0f}%）"
                    if options.get("first_layer_ratio")
                    else ""
                )
                + f" · 计算域 {options['domain_factor']:g}×"
            )
        )

    def open_mesh_settings(self):
        if not self.refresh_model():
            return
        if self.simulation_mode == "blade_wall":
            messagebox.showinfo(
                "六层近壁叶片校核",
                "该研究模式使用已验证的固定基准网格："
                "1,643,892 单元、六层近壁、MMG 优化外场。\n"
                "当前阶段不按平台网格滑块重新生成，避免破坏已验收界面。",
                parent=self.root,
            )
            return
        if self.simulation_mode == "vof":
            self._open_vof_mesh_settings()
            return
        model = self.model
        if model is None:
            return
        turbulent = self.simulation_mode == "turbulent"
        defaults = self._default_mesh_options()
        current = self.mesh_options or defaults
        default_target = int(defaults["target_cells"])
        default_level = int(defaults["snappy_surface_level"])
        default_layers = int(defaults["boundary_layers"])
        default_domain = float(defaults["domain_factor"])
        current_target = int(current.get("target_cells", default_target))
        target_min = TURBULENT_TARGET_MIN if turbulent else MESH_TARGET_MIN
        max_target = self._mesh_target_max()
        current_target = max(target_min, min(current_target, max_target))
        current_level = int(current.get("snappy_surface_level", default_level))
        current_layers = int(current.get("boundary_layers", default_layers))
        initial_domain = float(current.get("domain_factor", default_domain))
        top = tk.Toplevel(self.root)
        top.title("网格设置")
        top.geometry("600x420")
        top.configure(bg=BG)
        top.transient(self.root)
        top.grab_set()
        self._label(top, "网格设置", 18, TEXT, True).pack(
            anchor="w", padx=22, pady=(20, 2)
        )
        self._label(
            top,
            "拖动滑条设定目标单元数；加密策略按单元数和平台形态自动选择。",
            9,
            MUTED,
            wraplength=550,
            justify="left",
        ).pack(anchor="w", padx=22, pady=(0, 12))

        target_var = tk.IntVar(value=current_target)
        head = tk.Frame(top, bg=BG)
        head.pack(fill="x", padx=22)
        self._label(head, "目标网格数量", 10, TEXT).pack(side="left")
        slider = tk.Canvas(
            top, height=44, bg=BG, highlightthickness=0, bd=0, takefocus=1
        )
        slider.pack(fill="x", padx=22, pady=(4, 0))

        def slider_bounds() -> tuple[int, int, int]:
            width = max(slider.winfo_width(), 240)
            pad = 12
            return pad, width - pad, 22

        def draw_slider(*_event) -> None:
            slider.delete("all")
            x0, x1, mid = slider_bounds()
            value = int(target_var.get())
            span = max_target - target_min
            fraction = (value - target_min) / span if span else 0.0
            thumb_x = x0 + fraction * (x1 - x0)
            slider.create_line(
                x0, mid, x1, mid, width=10, capstyle="round", fill="#172230"
            )
            if thumb_x > x0 + 1:
                slider.create_line(
                    x0, mid, thumb_x, mid, width=10, capstyle="round", fill="#2f6fb8"
                )
                slider.create_line(
                    x0, mid, thumb_x, mid, width=6, capstyle="round", fill=BLUE
                )
            slider.create_oval(
                thumb_x - 9, mid - 9, thumb_x + 9, mid + 9,
                fill="#e9f3ff", outline=BLUE, width=2,
            )
            label = f"{value:,} 单元"
            if thumb_x + 120 <= x1:
                slider.create_text(
                    thumb_x + 16, mid, text=label, anchor="w",
                    fill="#cfe3ff", font=("Cascadia Code", 9, "bold"),
                )
            else:
                slider.create_text(
                    thumb_x - 16, mid, text=label, anchor="e",
                    fill="#cfe3ff", font=("Cascadia Code", 9, "bold"),
                )

        def set_from_x(x: int) -> None:
            x0, x1, _mid = slider_bounds()
            fraction = (x - x0) / max(x1 - x0, 1)
            fraction = max(0.0, min(1.0, fraction))
            raw = target_min + fraction * (max_target - target_min)
            stepped = int(round(raw / MESH_TARGET_STEP)) * MESH_TARGET_STEP
            target_var.set(
                max(target_min, min(max_target, stepped))
            )

        slider.bind("<Button-1>", lambda event: set_from_x(event.x))
        slider.bind("<B1-Motion>", lambda event: set_from_x(event.x))
        slider.bind("<Configure>", draw_slider)
        slider.bind(
            "<Left>", lambda _e: target_var.set(max(target_min, int(target_var.get()) - MESH_TARGET_STEP))
        )
        slider.bind(
            "<Right>", lambda _e: target_var.set(min(max_target, int(target_var.get()) + MESH_TARGET_STEP))
        )

        fields = {}
        if not turbulent:
            values = [
                ("snappy_surface_level", "表面加密等级", current_level, 1, 5, 1, "级"),
                ("boundary_layers", "边界层数", current_layers, 1, 6, 1, "层"),
                ("domain_factor", "计算域倍率", initial_domain, 3.0, 12.0, 1.0, "倍"),
            ]
            for key, label, default, low, high, step, unit in values:
                row = tk.Frame(top, bg=BG)
                row.pack(fill="x", padx=22, pady=4)
                self._label(row, label, 10, TEXT).pack(side="left")
                var = tk.StringVar(value=f"{default:g}")
                spin = tk.Spinbox(
                    row,
                    from_=low,
                    to=high,
                    increment=step,
                    textvariable=var,
                    width=10,
                    bg="#0c141d",
                    fg=TEXT,
                    insertbackground=TEXT,
                    relief="flat",
                    highlightthickness=1,
                    highlightbackground=LINE,
                    font=("Cascadia Code", 10),
                )
                spin.pack(side="right", padx=(8, 0))
                self._label(row, unit, 9, MUTED).pack(side="right")
                fields[key] = var

        summary = self._label(top, "", 9, "#7dbdff", justify="left", wraplength=550)
        summary.pack(anchor="w", padx=22, pady=(6, 0))
        note = self._label(
            top,
            (
                f"湍流分支按 k-ω SST 快速三维设置，目标网格上限 {TURBULENT_TARGET_MAX:,}；"
                "实际单元数会因表面加密略高。"
                if turbulent
                else "约 20 万以上用尾流分级加密：背景粗、尾流细；"
                "同等尾流分辨率下比均匀划分更省单元。"
            ),
            8,
            "#6f8297",
            wraplength=550,
            justify="left",
        )
        note.pack(anchor="w", padx=22, pady=(6, 10))

        def current_domain() -> float:
            if "domain_factor" not in fields:
                return default_domain
            try:
                return float(fields["domain_factor"].get())
            except ValueError:
                return default_domain

        def refresh_summary(*_event):
            if turbulent:
                target = int(target_var.get())
                n_tan, n_z = o_grid_counts(target)
                actual = N_WEDGE * N_RAD * n_tan * n_z
                error = (actual - target) / max(target, 1) * 100.0
                draw_slider()
                summary.configure(
                    text=(
                        f"O-grid {N_WEDGE}×{N_RAD}×{n_tan}×{n_z}"
                        f" = {actual:,} 单元 · 偏差 {error:+.1f}%"
                    )
                )
                return
            plan = self._plan_for_target(int(target_var.get()), current_domain())
            try:
                surface = int(float(fields["snappy_surface_level"].get() or 2))
            except ValueError:
                surface = 2
            if plan.get("wake_profile") in {"graded", "near_far"}:
                surface = max(
                    surface,
                    int(plan.get("snappy_surface_level", 3)),
                )
            draw_slider()
            summary.configure(
                text=(
                    f"背景 {plan['background_cell_m']:.2f} m · "
                    f"策略：{plan['strategy']} · 表面 {surface} 级"
                )
            )

        target_var.trace_add("write", refresh_summary)
        if "domain_factor" in fields:
            fields["domain_factor"].trace_add("write", refresh_summary)
        refresh_summary()

        def reset_defaults():
            target_var.set(default_target)
            if not turbulent:
                fields["snappy_surface_level"].set(str(default_level))
                fields["boundary_layers"].set(str(default_layers))
                fields["domain_factor"].set(f"{default_domain:g}")
            self._log(
                "O-grid 网格预算已恢复默认"
                if turbulent
                else "网格参数已恢复默认，保存后生效"
            )

        def save_settings():
            target = int(target_var.get())
            if not target_min <= target <= max_target:
                messagebox.showerror("网格设置", "目标网格数量超出范围。", parent=top)
                return
            if turbulent:
                values = {
                    **(self.mesh_options or self._default_mesh_options()),
                    "target_cells": target,
                }
            else:
                try:
                    values = {
                        "target_cells": target,
                        "snappy_surface_level": int(float(fields["snappy_surface_level"].get())),
                        "boundary_layers": int(float(fields["boundary_layers"].get())),
                        "domain_factor": float(fields["domain_factor"].get()),
                        "wake_level": 1,
                    }
                except ValueError:
                    messagebox.showerror("网格设置", "请输入有效数字。", parent=top)
                    return
                if not 1 <= values["snappy_surface_level"] <= 5:
                    messagebox.showerror("网格设置", "表面加密等级应在 1–5。", parent=top)
                    return
                if not 1 <= values["boundary_layers"] <= 6:
                    messagebox.showerror("网格设置", "边界层数应在 1–6。", parent=top)
                    return
                if not 3.0 <= values["domain_factor"] <= 12.0:
                    messagebox.showerror("网格设置", "计算域倍率应在 3–12。", parent=top)
                    return
            self.mesh_options = values
            self._update_mesh_options_label()
            self._log(
                f"O-grid 网格目标已设为 {target:,} 单元"
                if turbulent
                else "网格自定义参数已保存"
            )
            top.destroy()

        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=22, pady=(8, 16))
        self._button(buttons, "恢复默认", reset_defaults).pack(side="left")
        self._button(buttons, "取消", top.destroy).pack(side="right")
        tk.Button(
            buttons,
            text="保存",
            command=save_settings,
            bg=BLUE,
            fg="#07111c",
            activebackground="#7dbdff",
            activeforeground="#07111c",
            relief="flat",
            padx=20,
            pady=6,
            font=("Microsoft YaHei UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def _open_vof_mesh_settings(self) -> None:
        top = tk.Toplevel(self.root)
        top.title("完整耦合网格预算")
        top.withdraw()
        top.configure(bg=BG)
        top.transient(self.root)
        width, height = 650, 350
        top.bind("<Escape>", lambda _event: top.destroy())
        self._label(top, "完整耦合网格预算", 18, TEXT, True).pack(
            anchor="w", padx=22, pady=(20, 3)
        )
        self._label(
            top,
            "只改变背景网格与加密密度；浮体、塔筒、机舱、轮毂、"
            "NREL 三叶片、VOF 波浪、MRF 和 6DOF 物理模型保持完整。",
            9,
            MUTED,
            justify="left",
            wraplength=600,
        ).pack(anchor="w", padx=22, pady=(0, 12))

        target = tk.IntVar(value=int(self.vof_mesh_target_cells))
        value_label = self._label(top, "", 15, BLUE, True)
        value_label.pack(anchor="w", padx=22)
        scale = tk.Scale(
            top,
            from_=VOF_MESH_TARGET_MIN,
            to=VOF_MESH_TARGET_MAX,
            resolution=VOF_MESH_TARGET_STEP,
            orient="horizontal",
            variable=target,
            showvalue=False,
            length=600,
            width=22,
            sliderlength=28,
            bg=BG,
            fg=TEXT,
            troughcolor="#172230",
            activebackground="#7dbdff",
            highlightthickness=0,
            bd=0,
        )
        scale.pack(fill="x", padx=20, pady=(5, 4))
        progress = ttk.Progressbar(
            top,
            mode="determinate",
            maximum=VOF_MESH_TARGET_MAX,
        )
        progress.pack(fill="x", padx=22, pady=(0, 8))
        budget_note = self._label(
            top,
            "",
            9,
            MUTED,
            justify="left",
            wraplength=600,
        )
        budget_note.pack(anchor="w", padx=22, pady=(0, 8))

        def refresh(*_args) -> None:
            cells = int(target.get())
            allowed, estimate, available = memory_check(cells)
            fraction = (
                (cells - VOF_MESH_TARGET_MIN)
                / max(VOF_MESH_TARGET_MAX - VOF_MESH_TARGET_MIN, 1)
            )
            progress.configure(value=fraction * VOF_MESH_TARGET_MAX)
            value_label.configure(text=f"{cells:,} 单元")
            budget_note.configure(
                text=(
                    f"预计峰值内存 {gb(estimate)} · 当前可用 {gb(available)} · "
                    + ("可运行" if allowed else "超出当前安全预算")
                    + "\n建议：先在 80–93 万单元完成首轮验证；"
                    "确认结果和内存余量后再逐档加密。"
                ),
                fg=GREEN if allowed else RED,
            )

        target.trace_add("write", refresh)
        refresh()

        def reset_default() -> None:
            target.set(VOF_MESH_TARGET_DEFAULT)

        def save() -> None:
            cells = int(target.get())
            allowed, _estimate, available = memory_check(cells)
            if not allowed:
                messagebox.showwarning(
                    "内存预算不足",
                    f"目标 {cells:,} 单元预计超出当前可用内存 {gb(available)}。"
                    "请降低网格预算。",
                    parent=top,
                )
                return
            self.vof_mesh_target_cells = cells
            self._update_mesh_options_label()
            self._log(f"完整模式网格预算已设为 {cells:,} 单元")
            top.destroy()

        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=22, pady=(4, 14))
        self._button(buttons, "恢复默认", reset_default).pack(side="left")
        self._button(buttons, "取消", top.destroy).pack(side="right")
        tk.Button(
            buttons,
            text="保存",
            command=save,
            bg=BLUE,
            fg="#07111c",
            activebackground="#7dbdff",
            activeforeground="#07111c",
            relief="flat",
            padx=22,
            pady=6,
            font=("Microsoft YaHei UI", 9, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

        # Build while withdrawn, then position and map once. Mapping first and
        # applying -topmost afterwards lets Windows reset the Toplevel to 0,0.
        self.root.update_idletasks()
        top.update_idletasks()
        top.geometry(
            centered_geometry(
                width,
                height,
                self.root.winfo_rootx(),
                self.root.winfo_rooty(),
                self.root.winfo_width(),
                self.root.winfo_height(),
            )
        )
        top.attributes("-topmost", True)
        top.deiconify()
        top.lift()
        top.grab_set()
        top.after_idle(top.focus_force)

    @staticmethod
    def _is_solver_stage(stage: str) -> bool:
        return any(
            marker in str(stage)
            for marker in (
                "VOF 求解",
                "SIMPLE 迭代",
                "RANS 迭代",
                "OpenFOAM VAWT",
                "VAWT 固定方位角 RANS",
                "叶片 RANS 迭代",
                "六层近壁",
                "k-omega SST",
                "暂停请求",
                "安全暂停",
            )
        )

    def _update_action_buttons(self) -> None:
        jobs = self._jobs_for_axis()
        busy_key = jobs.busy_key() if jobs is not None else None
        external = (
            getattr(self, "_external_job", None)
            if getattr(
                self,
                "turbine_axis",
                TurbineAxis.HORIZONTAL.value,
            )
            == TurbineAxis.HORIZONTAL.value
            else None
        )
        paused = getattr(self, "_paused_job", None)
        busy = busy_key is not None or external is not None
        self.running = busy
        simulation_mode = getattr(self, "simulation_mode", "laminar")
        vertical_axis = (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            == TurbineAxis.VERTICAL.value
        )
        idle_text = (
            "运行三维湍流"
            if simulation_mode == "turbulent"
            else "运行近壁叶片校核"
            if simulation_mode == "blade_wall"
            else "运行完整耦合"
            if simulation_mode == "vof"
            else "运行 CFD"
        )
        run_button = getattr(self, "run_button", None)
        if run_button is not None:
            if vertical_axis:
                vertical_busy = self._axis_has_active_job(
                    TurbineAxis.VERTICAL.value
                )
                run_button.configure(
                    state="normal",
                    text=self._vertical_run_label(),
                )
                mesh_button = getattr(self, "mesh_button", None)
                if mesh_button is not None:
                    mesh_button.configure(
                        state=(
                            "normal"
                            if self._vawt_artifact("mesh") is not None
                            or vertical_busy
                            else "normal"
                        )
                    )
                cloud_button = getattr(self, "cloud_button", None)
                if cloud_button is not None:
                    cloud_button.configure(state="normal")
                result_button = getattr(self, "result_button", None)
                if result_button is not None:
                    result_button.configure(state="normal")
                return
            text = idle_text
            state = "normal"
            if paused is not None:
                text = "查看暂停任务"
            elif busy:
                text = "查看进度…"
            run_button.configure(
                state=state,
                text=text,
            )
        # Post-processing jobs own their lifecycle. Keeping these buttons
        # available prevents one stuck OpenFOAM process from locking the UI.
        mesh_button = getattr(self, "mesh_button", None)
        if mesh_button is not None:
            mesh_button.configure(state="normal")
        cloud_button = getattr(self, "cloud_button", None)
        if cloud_button is not None:
            cloud_button.configure(state="normal")
        result_button = getattr(self, "result_button", None)
        if result_button is not None:
            result_button.configure(state="normal")

    def _archive_displayed_results(self, current_case: Path) -> None:
        """Retire displayed and mode-cached results into history."""
        candidates: dict[str, tuple[Path, dict]] = {}
        if self.last_cfd_status is not None and self.last_case_dir is not None:
            candidates[str(self.last_case_dir.resolve())] = (
                self.last_case_dir,
                self.last_cfd_status,
            )
        for case, status in getattr(self, "results_by_mode", {}).values():
            candidates[str(case.resolve())] = (case, status)
        status = _json_dict(current_case / "job_status.json")
        if status:
            candidates[str(current_case.resolve())] = (current_case, status)
        for case, item_status in candidates.values():
            if item_status.get("state") != "succeeded":
                continue
            try:
                archive_completed_case(
                    case,
                    RESULTS / "history",
                    item_status,
                )
            except OSError as error:
                self._log(f"旧结果归档失败（不阻止新任务）：{error}")

    def _clear_displayed_results(self) -> None:
        self.last_cfd_status = None
        self.last_case_dir = None
        results = getattr(self, "results_by_mode", None)
        if isinstance(results, dict):
            results.clear()
        self._close_window("_result_window")
        cards = getattr(self, "cards", {})
        for card in cards.values():
            card.configure(text="—")
        run_label = getattr(self, "run_label", None)
        if run_label is not None:
            run_label.configure(text="新任务已启动 · 等待当前结果")

    def _job_python(self) -> str:
        executable = Path(sys.executable)
        if executable.name.lower() == "python.exe":
            pythonw = executable.with_name("pythonw.exe")
            if pythonw.exists():
                return str(pythonw)
        return str(executable)

    def _open_job_progress(
        self, key: str, mode: str, memory_note: str = ""
    ) -> None:
        existing = self.job_windows.get(key)
        if existing is not None:
            window = existing.get("window")
            if window is not None and window.winfo_exists():
                window.deiconify()
                window.lift()
                return
        top = tk.Toplevel(self.root)
        top.title(
            "VAWT 教学演示 · 计算中"
            if mode == "vertical_teaching"
            else "VAWT 真实工况 · 计算中"
            if mode == "vertical_real"
            else "网格预览 · 生成中"
            if mode == "mesh"
            else ("三维 RANS · 计算中" if mode == "rans3d" else "云图 · 计算中")
        )
        top.geometry("560x230")
        top.configure(bg=BG)
        top.transient(self.root)
        title = tk.Label(
            top,
            text=(
                "正在计算垂直轴风机"
                if mode in {"vertical_teaching", "vertical_real"}
                else "正在生成网格"
                if mode == "mesh"
                else "正在计算流场"
            ),
            bg=BG,
            fg=TEXT,
            font=("Microsoft YaHei UI", 16, "bold"),
        )
        title.pack(anchor="w", padx=22, pady=(20, 6))
        status = tk.Label(
            top,
            text=memory_note or "后台任务已启动，界面可以继续使用。",
            bg=BG,
            fg=MUTED,
            justify="left",
            anchor="w",
            wraplength=500,
            font=("Microsoft YaHei UI", 9),
        )
        status.pack(fill="x", padx=22)
        bar = ttk.Progressbar(top, mode="determinate", maximum=100, value=0)
        bar.pack(fill="x", padx=22, pady=16)
        controls = tk.Frame(top, bg=BG)
        pause = tk.Button(
            controls,
            text="暂停计算",
            command=lambda: self._request_ui("pause_job"),
            bg=PANEL_2,
            fg=TEXT,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        pause.pack(side="left", padx=(0, 6))
        resume = tk.Button(
            controls,
            text="恢复计算",
            command=lambda: self._request_ui("resume_job"),
            bg=PANEL_2,
            fg=TEXT,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        resume.pack(side="left")
        controls.pack(side="left", padx=22, pady=(0, 14))
        cancel = tk.Button(
            top,
            text="取消任务",
            command=lambda: self._cancel_job(key),
            bg=PANEL_2,
            fg=TEXT,
            activebackground="#223247",
            activeforeground=TEXT,
            relief="flat",
            padx=16,
            pady=6,
            cursor="hand2",
        )
        cancel.pack(side="right", padx=22, pady=(0, 14))
        top.protocol("WM_DELETE_WINDOW", top.destroy)
        self.job_windows[key] = {
            "window": top,
            "status": status,
            "bar": bar,
            "controls": controls,
            "pause": pause,
            "resume": resume,
        }

    def _update_job_progress(
        self,
        key: str,
        stage: str,
        progress=None,
        estimated_remaining_seconds=None,
    ) -> None:
        item = self.job_windows.get(key)
        if item is None:
            return
        window = item.get("window")
        if window is None or not window.winfo_exists():
            self.job_windows.pop(key, None)
            return
        if isinstance(progress, (int, float)):
            value = max(0.0, min(1.0, float(progress))) * 100.0
            item["bar"].configure(value=value)
        item["status"].configure(
            text=job_progress_text(
                stage,
                progress,
                estimated_remaining_seconds,
            )
        )
        live_status = _json_dict(Path(key) / "job_status.json")
        controls = item.get("controls")
        pause = item.get("pause")
        resume = item.get("resume")
        if controls is not None and pause is not None and resume is not None:
            paused = live_status.get("state") == "paused"
            can_pause = self._is_solver_stage(stage) and not (
                paused or live_status.get("pause_requested")
            )
            pause.configure(
                state="normal" if can_pause else "disabled",
                text=(
                    "暂停计算"
                    if self._is_solver_stage(stage) or paused
                    else "求解开始后可暂停"
                ),
            )
            resume.configure(state="normal" if paused else "disabled")

    def _cancel_job(self, key: str) -> None:
        if not messagebox.askyesno(
            "取消后台计算",
            "这会终止当前 OpenFOAM 任务，已算但未写盘的时间步可能丢失。\n"
            "确定要取消吗？",
            parent=getattr(self, "root", None),
        ):
            return
        external = getattr(self, "_external_job", None)
        if external is not None and str(external[0]) == str(Path(key).resolve()):
            cancel_active_job(external[0], external[1])
            self._external_job = None
        else:
            manager = self._job_manager_for_key(key)
            if manager is not None:
                manager.cancel(key)
            else:
                # Backward-compatible horizontal fallback used by older
                # embedders and by the focused cancellation safety test.
                self.jobs.cancel(key)
        admission = getattr(self, "admission", None)
        if admission is not None:
            admission.release(str(Path(key).resolve()))
        self._log("后台任务已取消")
        self._update_action_buttons()

    def _control_job_snapshot(
        self,
    ) -> tuple[Path, dict, list[str]] | None:
        manager = self._jobs_for_axis()
        busy = manager.busy_key() if manager is not None else None
        if busy is not None:
            case = Path(str(busy[0])).resolve()
            return case, _json_dict(case / "job_status.json"), []
        external = getattr(self, "_external_job", None)
        if external is not None:
            case, status = external
            control = _json_dict(case / "job_control.json")
            return case, status, list(control.get("worker_args", []))
        paused = getattr(self, "_paused_job", None)
        if paused is not None:
            case, status = paused
            control = _json_dict(case / "job_control.json")
            return case, status, list(control.get("worker_args", []))
        return None

    def _pause_current_job(self) -> None:
        snapshot = self._control_job_snapshot()
        if snapshot is None:
            return
        case, status, _args = snapshot
        if status.get("state") != "running" or status.get("pause_requested"):
            return
        try:
            request_pause(case)
            update_pause_status(case)
        except (OSError, RuntimeError) as error:
            messagebox.showerror(
                "暂停失败",
                f"无法写入安全暂停请求：{error}",
                parent=self.root,
            )
            return
        self._log("暂停请求已发送，等待当前时间步安全写盘。")
        self._update_job_progress(
            str(case),
            "暂停请求已接收，正在完成安全时间步并写盘",
            status.get("progress"),
        )
        self._update_action_buttons()

    def _resume_current_job(self) -> None:
        paused = getattr(self, "_paused_job", None)
        if paused is None:
            return
        case, status = paused
        mode = str(status.get("mode", "vof"))
        if mode == "blade_wall":
            payload = _json_dict(case / "blade_wall_input.json")
            payload["resume"] = True
            _write_json_atomic(case / "blade_wall_input.json", payload)
        control = _json_dict(case / "job_control.json")
        args = list(control.get("worker_args", []))
        if not args and mode in {"cloud", "rans3d", "ogrid3d"}:
            payload = _json_dict(case / "cfd_input.json")
            if not payload:
                payload = _json_dict(case / "ogrid_input.json")
            draft = float(payload.get("draft", 0.0) or 0.0)
            if draft > 0.0:
                args = ["--slice-z", f"{-0.42 * draft:.6g}"]
        try:
            prepare_resume(case)
        except (OSError, RuntimeError) as error:
            messagebox.showerror(
                "恢复失败",
                f"无法准备恢复：{error}",
                parent=self.root,
            )
            return
        key = str(case)
        manager = self._job_manager_for_key(key) or self._jobs_for_axis(mode)
        admission = getattr(self, "admission", None)
        if admission is not None and not admission.try_acquire(
            key,
            int(status.get("target_cells", status.get("cells", 1))),
        ):
            messagebox.showinfo(
                "求解资源已占满",
                "当前 QMH 并发槽或内存预算已用完，请稍后恢复。",
                parent=self.root,
            )
            return
        if manager is None or not manager.start(key, mode, case, args):
            if admission is not None:
                admission.release(key)
            messagebox.showerror(
                "恢复失败",
                "无法启动后台恢复进程，请查看 supervisor 日志。",
                parent=self.root,
            )
            return
        self._paused_job = None
        self._open_job_progress(key, mode, "从最近一次安全时间步继续。")
        self._update_job_progress(
            key,
            "正在从最新安全时间步恢复",
            status.get("progress"),
        )
        self._log("恢复任务已启动，将从最新完整时间步继续。")
        self._update_action_buttons()

    def _job_manager_for_key(self, key: str):
        resolved = str(Path(key).resolve())
        for manager in getattr(self, "job_lanes", {}).values():
            if manager.running(resolved):
                return manager
        return None

    def _launch_background_job(self, mode: str, case_dir: Path, model, speed: float):
        external = getattr(self, "_external_job", None)
        if external is not None:
            external_case, external_status = external
            self._open_job_progress(
                str(external_case),
                str(external_status.get("mode", "vof")),
            )
            self._log(
                "已有后台计算在运行，必须先完成或明确取消，不能启动新任务。"
            )
            return
        key = str(case_dir.resolve())
        if self.jobs.running(key):
            self._open_job_progress(key, mode)
            self._log("这个案例已经有一个任务在跑，先看它的进度。")
            return

        busy = self.jobs.busy_key()
        if busy is not None:
            other_key, other_mode = busy
            self._open_job_progress(other_key, other_mode)
            self._log("已有后台网格/云图任务在运行，请等它完成后再启动另一个。")
            return

        # A previous app instance may still own this case; two solvers writing
        # the same directory would corrupt the result.
        if case_has_live_job(case_dir):
            self._log("这个案例还有另一个进程在计算，先等它结束。")
            messagebox.showinfo(
                "任务仍在运行",
                "这个案例正被另一个进程计算，等它结束后再点一次。",
                parent=self.root,
            )
            return

        vof_physics = None
        if mode == "vof":
            try:
                vof_physics = self._vof_physics_settings()
            except (TypeError, ValueError, VofPhysicsError) as error:
                messagebox.showerror(
                    "物理参数错误",
                    str(error),
                    parent=self.root,
                )
                self._log(f"物理参数未通过校验：{error}")
                return

        if mode == "vof":
            estimated_cells = int(self.vof_mesh_target_cells)
        elif mode == "blade_wall":
            manifest = _json_dict(
                case_dir / "boundary_layer_manifest.json"
            )
            estimated_cells = int(manifest.get("cells", 1_650_000))
        elif mode == "ogrid3d":
            estimated_cells = int(
                self._effective_mesh_options().get(
                    "target_cells",
                    TURBULENT_TARGET_DEFAULT,
                )
            )
        else:
            options = self._effective_mesh_options()
            estimated_cells = int(
                options.get("target_cells", MESH_TARGET_DEFAULT)
            )
            if mode != "mesh":
                # snappy adds surface/wake refinement on top of the target.
                estimated_cells = int(estimated_cells * 1.6)
        allowed, estimate, available = memory_check(estimated_cells)
        if not allowed:
            messagebox.showerror(
                "内存预算不足",
                f"预计峰值 {gb(estimate)}，当前可用 {gb(available)}。\n"
                "请降低网格目标或关闭其他程序后再运行。",
                parent=self.root,
            )
            self._log("内存预算不足，任务未启动")
            return
        memory_note = f"预计内存 {gb(estimate)} · 当前可用 {gb(available)}"
        if mode == "vof":
            if vof_physics is None:
                return
            forecast = estimate_coupled_runtime(
                cells=estimated_cells,
                end_time_s=vof_physics.end_time_s,
                ranks=VOF_CORES,
            )
            memory_note += (
                f"\n实测基线预计 {format_duration(forecast.expected_seconds)}，"
                f"保守上界 {format_duration(forecast.upper_seconds)}。"
            )

        try:
            if mode == "vof":
                # The UI only writes the run parameters. Copying the template,
                # meshing and solving all happen in the job process, so a slow
                # disk or a big template can never block the event loop.
                case_dir.mkdir(parents=True, exist_ok=True)
                _write_json_atomic(
                    case_dir / "vof_input.json",
                    self._vof_worker_payload(),
                )
            elif mode == "blade_wall":
                turbine = self._turbine_parameters()
                _write_json_atomic(
                    case_dir / "blade_wall_input.json",
                    {
                        "wind": float(speed),
                        "rpm": VOF_RPM,
                        "rotor_radius": float(turbine.rotor_radius),
                        "root_radius": 1.5,
                        "hub_z": float(turbine.hub_height),
                        "rotor_x": -0.13 * float(turbine.rotor_radius),
                        "end_time": 20.0,
                        "resume": False,
                    },
                )
            elif mode == "ogrid3d":
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir / "ogrid_input.json").write_text(
                    json.dumps(
                        {
                            "diameter": model.params.diameter,
                            "draft": model.params.draft,
                            "wind_speed": speed,
                            "target_cells": estimated_cells,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            else:
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir / "cfd_input.json").write_text(
                    json.dumps(
                        {
                            "shape": model.params.shape,
                            "diameter": model.params.diameter,
                            "draft": model.params.draft,
                            "mesh_level": model.params.mesh_level,
                            "rotor_radius": model.turbine.rotor_radius,
                            "hub_height": model.turbine.hub_height,
                            "hub_radius": model.turbine.hub_radius,
                            "blade_chord_scale": model.turbine.blade_chord_scale,
                            "blade_thickness_scale": model.turbine.blade_thickness_scale,
                            "tower_diameter_scale": model.turbine.tower_diameter_scale,
                            "turbine_signature": model.turbine.signature,
                            "wind": speed,
                            "turbulence": mode == "rans3d",
                            "mesh_options": self._effective_mesh_options(),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        except Exception as error:  # noqa: BLE001
            self._log(f"案例准备失败：{error}")
            messagebox.showerror("案例准备失败", str(error))
            return

        self._archive_displayed_results(case_dir)
        for name in ("job_status.json", "job.log"):
            path = case_dir / name
            if path.exists():
                path.unlink()
        (case_dir / "run_key.txt").write_text(
            self._run_key(speed), encoding="utf-8"
        )
        extra: list[str] = []
        if mode in ("cloud", "rans3d", "ogrid3d"):
            extra = ["--slice-z", f"{-0.42 * model.params.draft:.6g}"]
        (case_dir / "job_control.json").write_text(
            json.dumps(
                {
                    "mode": mode,
                    "worker_args": extra,
                    "created_at_epoch": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        admission = getattr(self, "admission", None)
        if admission is not None and not admission.try_acquire(
            key,
            estimated_cells,
        ):
            messagebox.showinfo(
                "求解资源已占满",
                "当前 QMH 并发槽或内存预算已用完，请等待已有任务结束。",
                parent=self.root,
            )
            return
        if not self.jobs.start(key, mode, case_dir, extra):
            if admission is not None:
                admission.release(key)
            self._log("后台任务启动失败")
            messagebox.showerror(
                "后台任务启动失败", "无法启动后台进程，请查看 openfoam_cases 下的日志。"
            )
            return
        self._clear_displayed_results()
        self._open_job_progress(key, mode, memory_note)
        self._update_action_buttons()
        label = {
            "mesh": "网格",
            "rans3d": "三维湍流",
            "ogrid3d": "三维湍流",
            "blade_wall": "六层近壁叶片",
            "vof": "波浪耦合",
        }.get(mode, "云图")
        self._log(
            f"{label}任务已启动（独立后台进程）。"
            "界面不会等待它，完成或失败后会自动回到查看状态。"
        )

    def _poll_external_job(self) -> None:
        """Adopt a live job that survived a previous UI process."""
        owners = self.jobs.busy_key()
        owned_key = str(Path(owners[0]).resolve()) if owners else None
        active = active_jobs(ROOT / "openfoam_cases")
        external = next(
            (
                item
                for item in active
                if str(item[0]) != owned_key
            ),
            None,
        )
        paused_candidates = paused_jobs(ROOT / "openfoam_cases")
        paused = paused_candidates[0] if paused_candidates else None
        previous = getattr(self, "_external_job", None)
        self._external_job = external
        self._paused_job = paused if external is None else None
        if external is not None:
            case, status = external
            self._adopt_external_parameters(case, status)
            stage = str(status.get("stage", "后台计算中"))
            key = str(case)
            if self._last_job_stage.get(key) != stage:
                self._last_job_stage[key] = stage
                self._log(
                    f"已接管后台任务：{case.name} · {stage}"
                )
            if key in self.job_windows:
                self._update_job_progress(
                    key,
                    stage,
                    status.get("progress"),
                    status.get("estimated_remaining_seconds"),
                )
        elif self._paused_job is not None:
            case, status = self._paused_job
            self._adopt_external_parameters(case, status)
            key = str(case)
            if previous is not None:
                self._log("计算已安全暂停，可从最新时间步恢复。")
            if key in self.job_windows:
                self._update_job_progress(
                    key,
                    str(status.get("stage", "已安全暂停")),
                    status.get("progress"),
                )
            self._last_job_stage[key] = str(
                status.get("stage", "已安全暂停")
            )
        elif previous is not None:
            previous_case, _previous_status = previous
            key = str(previous_case)
            final_status = _json_dict(previous_case / "job_status.json")
            item = self.job_windows.pop(key, None)
            if item is not None:
                window = item.get("window")
                if window is not None and window.winfo_exists():
                    window.destroy()
            self._adopted_external_key = None
            self._last_job_stage.pop(key, None)
            if final_status.get("state") == "succeeded":
                self._show_job_result(key, final_status)
            elif final_status.get("state") == "failed":
                self._show_job_failure(
                    key,
                    str(final_status.get("error") or "后台任务失败"),
                )
            elif final_status.get("state") == "cancelled":
                self._log("后台任务已取消。")
            else:
                self._log("后台任务状态已结束，但没有找到最终结果。")
        self._update_action_buttons()
        self.root.after(750, self._poll_external_job)

    def _adopt_external_parameters(
        self,
        case: Path,
        status: dict,
    ) -> None:
        """Restore the exact inputs of a job started by a previous UI."""
        key = str(case)
        if self._adopted_external_key == key or not hasattr(self, "entries"):
            return
        external_mode = str(status.get("mode", ""))
        if (
            external_mode == "blade_wall"
            and self.simulation_mode != "blade_wall"
        ):
            self._set_mode("blade_wall")
        payload: dict = {}
        for name in (
            "vof_input.json",
            "blade_wall_input.json",
            "ogrid_input.json",
            "cfd_input.json",
        ):
            payload = _json_dict(case / name)
            if payload:
                break
        if not payload:
            return
        shape = str(payload.get("shape", self.shape_var.get()))
        if shape in SHAPE_LABELS:
            self.shape_var.set(shape)
            self._last_shape = shape
        target = payload.get("target_cells")
        if target is not None:
            target_value = int(target)
            if str(status.get("mode", "")) == "vof":
                self.vof_mesh_target_cells = target_value
            else:
                self.mesh_options = {
                    **payload.get("mesh_options", {}),
                    "target_cells": target_value,
                }
        mapping = {
            "风速": payload.get("wind", payload.get("wind_speed")),
            "平台直径": payload.get("diameter"),
            "吃水深度": payload.get("draft"),
            "网格等级": payload.get("mesh_level"),
            "风轮半径": payload.get("rotor_radius"),
            "轮毂高度": payload.get("hub_height", payload.get("hub_z")),
            "弦长倍率": payload.get("blade_chord_scale"),
            "厚度倍率": payload.get("blade_thickness_scale"),
            "塔筒粗细": payload.get("tower_diameter_scale"),
            "波高": payload.get("wave_height"),
            "波周期": payload.get("wave_period"),
            "仿真时长": payload.get("end_time"),
            "时间步长": payload.get("initial_delta_t"),
            "水深": payload.get("water_depth"),
        }
        for entry_key, value in mapping.items():
            if value is None or entry_key not in self.entries:
                continue
            entry = self.entries[entry_key]
            entry.delete(0, tk.END)
            entry.insert(0, f"{float(value):g}")
        self._update_physics_summary()
        self._adopted_external_key = key
        self.refresh_model(show_errors=False)
        self._log(f"已同步运行算例参数：{case.name}")

    def _drain_jobs(self) -> None:
        lanes = getattr(self, "job_lanes", {})
        for lane, manager in lanes.items():
            for _ in range(8):
                try:
                    event = manager.events.get_nowait()
                except queue.Empty:
                    break
                self._handle_job_event(lane, manager, event)
        self._paint_axis()
        if self.root.winfo_exists():
            self.root.after(200, self._drain_jobs)

    def _handle_job_event(self, lane: str, manager, event) -> None:
        """Consume one lane event without letting it mutate the other axis."""
        try:
            key = event.key
            expected_job_id = _case_job_id(Path(key))
            if (
                event.job_id
                and expected_job_id
                and event.job_id != expected_job_id
            ):
                self._log(
                    "忽略旧任务代次的迟到事件；当前运行与历史结果保持隔离。"
                )
                return
            lane_label = "水平轴" if lane == TurbineAxis.HORIZONTAL.value else "垂直轴"
            if event.kind in {"done", "paused", "error", "cancelled"}:
                admission = getattr(self, "admission", None)
                if admission is not None:
                    admission.release(str(Path(key).resolve()))
            if event.kind == "progress":
                stage = str(event.payload.get("stage", ""))
                if self._last_job_stage.get(key) != stage:
                    self._last_job_stage[key] = stage
                    self._log(f"{lane_label}后台阶段：{stage}")
                self._update_job_progress(
                    key,
                    stage,
                    event.payload.get("progress"),
                    event.payload.get("estimated_remaining_seconds"),
                )
            elif event.kind == "done":
                self._last_job_stage.pop(key, None)
                item = self.job_windows.pop(key, None)
                if item is not None:
                    window = item.get("window")
                    if window is not None and window.winfo_exists():
                        window.destroy()
                # _show_job_result owns both archive publication and the mode
                # isolation checks. Passing every completion here is required
                # because VAWT lane names ("vertical_real") are not the same as
                # the top-level axis name ("vertical").
                self._show_job_result(key, event.payload)
                self._update_action_buttons()
                manager.cleanup(key)
            elif event.kind == "paused":
                self._last_job_stage.pop(key, None)
                if lane == TurbineAxis.HORIZONTAL.value:
                    self._paused_job = (
                        Path(key).resolve(),
                        dict(event.payload),
                    )
                self._update_job_progress(
                    key,
                    str(event.payload.get("stage", "已安全暂停")),
                    event.payload.get("progress"),
                )
                self._log(f"{lane_label}计算已安全暂停。")
                self._update_action_buttons()
                manager.cleanup(key)
            elif event.kind == "error":
                self._last_job_stage.pop(key, None)
                item = self.job_windows.pop(key, None)
                if item is not None:
                    window = item.get("window")
                    if window is not None and window.winfo_exists():
                        window.destroy()
                payload = event.payload if isinstance(event.payload, dict) else {}
                message = str(
                    payload.get("error")
                    or payload.get("detail")
                    or "后台任务失败，请查看案例目录下的 job.log"
                )
                self._log(f"{lane_label}后台任务失败：{message}")
                self._show_job_failure(key, message)
                self._update_action_buttons()
                manager.cleanup(key)
            elif event.kind == "cancelled":
                self._last_job_stage.pop(key, None)
                item = self.job_windows.pop(key, None)
                if item is not None:
                    window = item.get("window")
                    if window is not None and window.winfo_exists():
                        window.destroy()
                self._log(f"{lane_label}后台任务已取消。")
                self._update_action_buttons()
                manager.cleanup(key)
        except Exception as error:  # noqa: BLE001
            self._log(f"后台事件处理失败（{lane}/{event.kind}）：{error}")
            self._update_action_buttons()
        finally:
            if event.kind in {"done", "paused", "error", "cancelled"}:
                self._dispatch_pending_vawt_jobs()

    def _diagnose_failure(self, message: str) -> str:
        text = (message or "").lower()
        if "cannot find file" in text:
            return "算例缺少文件，准备阶段可能被中断。重新运行一次即可重建。"
        if "patchfield entry" in text:
            return "边界条件和网格 patch 对不上，通常是换了几何后用了旧算例。"
        if "dummy pstream" in text:
            return "并行库没有正确加载，任务已自动回退串行；请重启软件。"
        if "bounding" in text or "nan" in text or "inf" in text:
            return "流场出现非物理值并发散。先降低网格上限或缩短求解时长再试。"
        if "mpi" in text:
            return "并行启动失败。任务会回退串行，速度会慢一些。"
        if "求解失败" in message or "failed" in text:
            return "求解器中途退出。下面的第一行就是它给出的原因。"
        return "任务没有跑完。下面的信息可以帮助定位。"

    def _show_job_failure(self, key: str, message: str) -> None:
        """Friendly failure sheet instead of dumping a wall of solver output."""
        case_dir = Path(key)
        self._close_window("_failure_window")
        top = tk.Toplevel(self.root)
        top.title("计算未完成")
        top.geometry("760x460")
        top.configure(bg=BG)
        self._failure_window = top
        top.protocol("WM_DELETE_WINDOW", lambda: self._close_window("_failure_window"))
        self._label(top, "计算未完成", 18, TEXT, True).pack(
            anchor="w", padx=24, pady=(20, 4)
        )
        self._label(
            top, self._diagnose_failure(message), 10, AMBER, justify="left",
            wraplength=700,
        ).pack(anchor="w", padx=24, pady=(0, 10))
        first = next(
            (line for line in (message or "").splitlines()
             if line.strip() and "\\" not in line and "/*" not in line),
            "（求解器没有给出文字说明）",
        )
        self._label(
            top, f"原因：{first.strip()[:300]}", 9, TEXT, justify="left",
            wraplength=700,
        ).pack(anchor="w", padx=24, pady=(0, 10))
        box = tk.Text(
            top, height=9, bg="#0c141d", fg=MUTED, insertbackground=TEXT,
            relief="flat", wrap="word", font=("Cascadia Code", 9),
        )
        box.insert("1.0", "\n".join((message or "").splitlines()[-40:]))
        box.configure(state="disabled")
        box.pack(fill="both", expand=True, padx=24, pady=(0, 10))
        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=24, pady=(0, 16))
        self._button(buttons, "打开案例目录", lambda: self._open_path(case_dir)).pack(side="left")
        self._button(
            buttons,
            "复制详情",
            lambda: (self.root.clipboard_clear(), self.root.clipboard_append(message or "")),
        ).pack(side="left", padx=8)
        self._button(
            buttons, "关闭", lambda: self._close_window("_failure_window")
        ).pack(side="right")

    def _populate_vawt_cards(self, status: dict, case_dir: Path) -> None:
        if not hasattr(self, "cards"):
            return
        values = {
            "surge": f"{_first_number(status, 'thrust_N', 'thrust_n') / 1e3:.1f}",
            "heave": (
                f"{_first_number(
                    status,
                    'lateral_force_N',
                    'lateral_force_n',
                ) / 1e3:.1f}"
            ),
            "pitch": (
                f"{_first_number(status, 'power_W', 'power_w') / 1e6:.3f}"
            ),
            "power": f"{int(status.get('cells', 0)):,}",
            "thrust": f"{float(status.get('cp', 0.0)):.3f}",
            "tension": str(status.get("quality", "—")),
            "iterations": (
                "ALM"
                if status.get("mode") == "vertical_alm"
                else "ALM→RANS"
                if status.get("mode") == "vertical_real"
                and isinstance(status.get("coupling"), dict)
                else "CFD"
                if "RANS" in str(status.get("field_kind", ""))
                else "C/DMS"
            ),
            "pitch_command": str(status.get("run_key", ""))[:10],
        }
        for key, value in values.items():
            if key in self.cards:
                self.cards[key].configure(text=value)
        self.vawt_last_status = dict(status)
        self.last_case_dir = case_dir
        if hasattr(self, "run_label"):
            self.run_label.configure(
                text=(
                    f"VAWT · {int(status.get('cells', 0)):,} cells · "
                    f"Cp {float(status.get('cp', 0.0)):.3f} · "
                    f"{status.get('field_kind', '')}"
                )
            )

    def _show_vawt_result(self, status: dict, case_dir: Path) -> None:
        self._populate_vawt_cards(status, case_dir)
        self._close_window("_result_window")
        top = tk.Toplevel(self.root)
        top.title("垂直轴风机计算结果")
        top.geometry("900x620")
        top.configure(bg=BG)
        self._result_window = top
        top.protocol(
            "WM_DELETE_WINDOW", lambda: self._close_window("_result_window")
        )
        self._label(top, "H-Rotor VAWT · 计算结果", 20, TEXT, True).pack(
            anchor="w",
            padx=24,
            pady=(20, 4),
        )
        self._label(
            top,
            (
                f"{status.get('field_kind', '')} · "
                f"{status.get('quality', '')} · "
                f"{int(status.get('cells', 0)):,} cells · "
                f"run {str(status.get('run_key', ''))[:12]}"
            ),
            9,
            "#8fb3c9",
            justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 12))
        grid = tk.Frame(top, bg=BG)
        grid.pack(fill="x", padx=20)
        metrics = (
            (
                "推力",
                f"{_first_number(status, 'thrust_N', 'thrust_n') / 1e3:.1f} kN",
            ),
            (
                "侧向力",
                f"{_first_number(
                    status,
                    'lateral_force_N',
                    'lateral_force_n',
                ) / 1e3:.1f} kN",
            ),
            (
                "功率",
                f"{_first_number(status, 'power_W', 'power_w') / 1e6:.3f} MW",
            ),
            (
                "转矩",
                f"{_first_number(status, 'torque_Nm', 'torque_nm') / 1e6:.3f} "
                "MNm",
            ),
            ("Cp", f"{float(status.get('cp', 0.0)):.3f}"),
            ("CT", f"{float(status.get('ct', 0.0)):.3f}"),
        )
        for index, (label, value) in enumerate(metrics):
            card = tk.Frame(
                grid,
                bg=PANEL,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            card.grid(
                row=index // 3,
                column=index % 3,
                sticky="nsew",
                padx=3,
                pady=3,
            )
            grid.grid_columnconfigure(index % 3, weight=1)
            self._label(card, label, 8, MUTED).pack(
                anchor="w", padx=9, pady=(7, 1)
            )
            self._label(card, value, 12, TEXT, True).pack(
                anchor="w", padx=9, pady=(0, 7)
            )
        image_path = Path(str(status.get("image", "")))
        preview = tk.Label(
            top,
            bg="#0c141d",
            fg=MUTED,
            text="云图文件缺失",
        )
        preview.pack(fill="both", expand=True, padx=24, pady=(12, 8))
        if image_path.is_file():
            try:
                from PIL import Image, ImageTk

                image = Image.open(image_path)
                image.thumbnail((820, 330))
                self._vawt_result_photo = ImageTk.PhotoImage(
                    image,
                    master=top,
                )
                preview.configure(image=self._vawt_result_photo, text="")
            except Exception:  # noqa: BLE001
                preview.configure(text=f"无法预览\n{image_path}")
        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=24, pady=(0, 16))
        mesh = Path(str(status.get("mesh_image", "")))
        if mesh.is_file():
            self._button(
                buttons,
                "打开网格",
                lambda: self._open_image_window(
                    "VAWT 计算网格",
                    mesh,
                    f"{int(status.get('cells', 0)):,} 单元 · "
                    f"{status.get('quality', '')}",
                ),
            ).pack(side="left")
        torque = Path(str(status.get("torque_image", "")))
        if torque.is_file():
            torque_caption = self._vawt_torque_caption(
                str(status.get("mode", ""))
            )
            self._button(
                buttons,
                "方位角载荷",
                lambda: self._open_image_window(
                    "VAWT 方位角载荷",
                    torque,
                    torque_caption,
                ),
            ).pack(side="left", padx=8)
        if image_path.is_file():
            self._button(
                buttons,
                "打开云图",
                lambda: self._open_image_window(
                    "VAWT 速度云图",
                    image_path,
                    str(status.get("field_kind", "")),
                ),
            ).pack(side="left")
        self._button(
            buttons,
            "案例目录",
            lambda: self._open_path(case_dir),
        ).pack(side="left", padx=8)
        self._button(
            buttons,
            "关闭",
            lambda: self._close_window("_result_window"),
        ).pack(side="right")

    def _show_job_result(self, key: str, status: dict) -> None:
        status = status_with_case_run_key(Path(key), status)
        expected_job_id = _case_job_id(Path(key))
        if (
            expected_job_id
            and str(status.get("job_id", "")) != expected_job_id
        ):
            self._log(
                "忽略与当前执行代次不匹配的结果事件，避免旧图冒充新结果。"
            )
            return
        try:
            archive_completed_case(
                Path(key),
                RESULTS / "history",
                status,
            )
        except OSError as error:
            self._log(f"结果归档失败（不影响活动算例）：{error}")
        result_mode = str(status.get("mode", ""))
        if result_mode in {
            "vertical_teaching",
            "vertical_real",
            "vertical_alm",
        }:
            if result_mode == self.simulation_mode:
                self._show_vawt_result(status, Path(key))
            else:
                self._log(
                    f"{result_mode} 已完成；结果保存在独立 VAWT 通道。"
                )
            return
        branch = result_branch(result_mode)
        if branch:
            self.results_by_mode[branch] = (Path(key), status)
        if branch and branch != self.simulation_mode:
            self._log(
                f"{branch} 分支已有新结果，已保存在自己的结果槽；"
                "当前界面未串用其他模式数据。"
            )
            return
        if status.get("mode") == "blade_wall":
            case_dir = Path(key)
            self._populate_blade_wall_cards(status, case_dir)
            self._show_blade_wall_result(status, case_dir)
            return
        if status.get("mode") == "vof":
            case_dir = Path(key)
            self._populate_vof_cards(status, case_dir)
            self._show_vof_result(status, case_dir)
            return
        if status.get("mode") == "ogrid3d":
            cells = int(status.get("cells", 0))
            gate = "通过" if status.get("yplus_gate_passed") else "不通过"
            converged = bool(status.get("converged"))
            text = (
                f"三维 O 型网格 · k-ω SST\n"
                f"网格 {cells:,} 单元 · 首层 "
                f"{float(status.get('first_cell_mm', 0)):.2f} mm\n"
                f"目标 {int(status.get('target_cells', 0)):,} 单元 · "
                f"预算偏差 {float(status.get('cell_budget_error_pct', 0)):+.1f}%\n"
                f"y+ 平均 {float(status.get('yplus_avg', 0)):.0f} "
                f"（{float(status.get('yplus_min', 0)):.0f}–"
                f"{float(status.get('yplus_max', 0)):.0f}）· 闸门{gate}\n"
                f"Cd {float(status.get('cd', 0)):.3f} · "
                f"总阻力 {float(status.get('drag_kN_total', 0)):.1f} kN"
            )
            self._log(text)
            self.last_cfd_status = status
            self.last_case_dir = Path(key)
            if self.simulation_mode == "turbulent":
                self.cards["surge"].configure(
                    text=f"{float(status.get('drag_kN_total', 0)):.1f}"
                )
                self.cards["heave"].configure(
                    text=f"{float(status.get('cd', 0)):.3f}"
                )
                self.cards["pitch"].configure(
                    text=f"{float(status.get('yplus_avg', 0)):.0f}"
                )
                self.cards["power"].configure(text=f"{cells:,}")
                self.cards["thrust"].configure(text=gate)
                self.cards["tension"].configure(
                    text=f"{float(status.get('first_cell_mm', 0)):.1f}"
                )
                self.cards["iterations"].configure(
                    text="收敛" if converged else "未收敛"
                )
                self.cards["pitch_command"].configure(text="3D O 型")
            self.run_label.configure(
                text=f"3D RANS · {cells:,} cells · {Path(key).name}"
            )
            image = Path(str(status.get("image", "")))
            if image.exists():
                self._open_image_window(
                    "三维湍流速度云图 · O 型网格",
                    image,
                    (
                        f"{text}\n"
                        f"水平切片 z = {float(status.get('slice_z_m', 0)):.1f} m\n"
                        "几何：单柱式平台主柱（不含塔筒、压载环、垂荡板）。\n"
                        f"{key}"
                    ),
                )
            else:
                messagebox.showinfo("三维湍流结果", text, parent=self.root)
            return
        if status.get("mode") == "rans3d":
            cells = int(status.get("cells", 0))
            yplus_avg = float(status.get("yplus_avg", 0.0))
            yplus_min = float(status.get("yplus_min", 0.0))
            yplus_max = float(status.get("yplus_max", 0.0))
            gate = "通过" if status.get("yplus_gate_passed") else "不通过"
            converged = bool(status.get("converged"))
            text = (
                f"三维 RANS · k-ω SST\n"
                f"网格 {cells:,} 单元 · y+ 平均 {yplus_avg:.0f} "
                f"（{yplus_min:.0f}–{yplus_max:.0f}）· 闸门{gate}\n"
                f"阻力 {float(status.get('drag_N', 0)):.0f} N · "
                f"升力 {float(status.get('lift_N', 0)):.0f} N · "
                f"俯仰力矩 {float(status.get('moment_y_Nm', 0)) / 1e6:.2f} MNm"
            )
            self._log(text)
            self.last_cfd_status = status
            self.last_case_dir = Path(key)
            if self.simulation_mode == "turbulent":
                self.cards["surge"].configure(
                    text=f"{float(status.get('drag_N', 0)) / 1e3:.1f}"
                )
                self.cards["heave"].configure(
                    text=f"{float(status.get('lift_N', 0)) / 1e3:.1f}"
                )
                self.cards["pitch"].configure(
                    text=f"{float(status.get('moment_y_Nm', 0)) / 1e6:.2f}"
                )
                self.cards["power"].configure(text=f"{cells:,}")
                self.cards["thrust"].configure(text=gate)
                self.cards["tension"].configure(text=f"{yplus_avg:.0f}")
                self.cards["iterations"].configure(
                    text="收敛" if converged else "未收敛"
                )
                self.cards["pitch_command"].configure(text="3D SST")
            self.run_label.configure(
                text=f"3D RANS · {cells:,} cells · {Path(key).name}"
            )
            image = Path(str(status.get("image", "")))
            if image.exists():
                self._open_image_window(
                    "三维湍流速度云图 · RANS",
                    image,
                    (
                        f"{text}\n"
                        f"水平切片 z = {float(status.get('slice_z_m', 0)):.1f} m\n"
                        "三维单相固定结构；不含叶片、自由面与六自由度。\n"
                        f"{key}"
                    ),
                )
            else:
                messagebox.showinfo("三维湍流结果", text, parent=self.root)
            return
        image = Path(status.get("image", ""))
        if not image.exists():
            self._log(f"任务完成但结果图不存在：{image}")
            return
        mode = status.get("mode", "cloud")
        if mode == "cloud":
            self.last_cfd_status = status
        cells = int(status.get("cells", 0))
        quality = str(status.get("quality", ""))
        slice_z = status.get("slice_z_m")
        timings = status.get("timings") or {}
        timing_text = " · ".join(
            f"{label} {float(timings[name]):.0f}s"
            for name, label in (
                ("mesh_total", "网格"),
                ("solve", "求解"),
                ("render", "出图"),
            )
            if name in timings
        )
        if mode == "mesh":
            title = "网格预览"
            cell_text = f"{cells:,} cells" if cells else "网格已完成"
            caption = f"{Path(key).name} · {cell_text}"
            if status.get("mesh_reused"):
                caption += " · 复用已有网格"
            caption += f"\n{quality}"
        else:
            title = "速度云图 · 水平切片"
            slice_text = f"{float(slice_z):.1f}" if slice_z is not None else "?"
            force_text = ""
            if "drag_N" in status:
                force_text = (
                    f"OpenFOAM 阻力 {float(status['drag_N']):.1f} N · "
                    f"升力 {float(status.get('lift_N', 0)):.1f} N · "
                    f"俯仰力矩 {float(status.get('moment_y_Nm', 0))/1e6:.2f} MNm\n"
                )
            iterations = int(status.get("iterations", 0) or 0)
            run_text = f"稳态 SIMPLE {iterations} 步" if iterations else "稳态 SIMPLE"
            samples = int(status.get("force_samples", 0) or 0)
            if samples:
                run_text += f" · 载荷取末 {samples} 步平均"
            if timing_text:
                run_text = f"{run_text} · {timing_text}"
            caption = (
                f"Umag | z = {slice_text} m · {cells:,} cells\n"
                f"{force_text}{quality}\n"
                f"{run_text} · 未做网格无关性验证\n{key}"
            )
        self.last_case_dir = Path(key)
        if mode == "cloud":
            self.run_label.configure(
                text=f"OpenFOAM CFD · {cells:,} cells · {Path(key).name}"
            )
            if self.simulation_mode == "laminar":
                self.cards["surge"].configure(
                    text=f"{float(status.get('drag_N', 0))/1e3:.1f}"
                )
                self.cards["heave"].configure(
                    text=f"{float(status.get('lift_N', 0))/1e3:.1f}"
                )
                self.cards["pitch"].configure(
                    text=f"{float(status.get('moment_y_Nm', 0))/1e6:.2f}"
                )
                self.cards["power"].configure(text=f"{cells:,}")
                self.cards["thrust"].configure(
                    text="网格通过" if "非正交" in quality else (quality[:18] or "—")
                )
                self.cards["tension"].configure(
                    text=f"{float(slice_z):.1f}" if slice_z is not None else "—"
                )
                self.cards["iterations"].configure(text="完成")
                self.cards["pitch_command"].configure(text="单相空气")
        self._open_image_window(title, image, caption)
        self._log(f"结果已就绪：{image}")

    def _populate_vof_cards(self, status: dict, case_dir: Path) -> None:
        """Project one completed VOF record into the persistent dashboard cards."""
        cells = int(status.get("cells", 0))
        self.last_cfd_status = status
        self.last_case_dir = Path(case_dir)
        self.cards["surge"].configure(
            text=f"{float(status.get('thrust_N', 0))/1e3:.1f}"
        )
        self.cards["heave"].configure(
            text=f"{float(status.get('rotor_power_W', 0)) / 1e6:.2f}"
        )
        self.cards["pitch"].configure(
            text=f"{float(status.get('pitch_deg', 0)):.2f}"
        )
        self.cards["power"].configure(text=f"{cells:,}")
        self.cards["thrust"].configure(text=str(status.get("quality", "—")))
        self.cards["tension"].configure(
            text=f"{float(status.get('surge_m', 0)):.2f}"
        )
        self.cards["iterations"].configure(
            text="6DOF" if status.get("motion") else "固定"
        )
        self.cards["pitch_command"].configure(
            text=f"{float(status.get('end_time_s', 0)):.1f}s · VOF+MRF"
        )
        self.run_label.configure(
            text=(
                f"VOF+MRF+6DOF · {cells:,} cells · 完整风机 · "
                f"y+ {status.get('yplus_audit_verdict', '未审查')}"
            )
        )
        self._log(
            f"波浪耦合完成：{cells:,} 单元，"
            f"推力 {float(status.get('thrust_N', 0))/1e3:.1f} kN，"
            f"功率 {float(status.get('rotor_power_W', 0))/1e6:.2f} MW"
        )

    def prepare_mesh_view(self):
        if (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            == TurbineAxis.VERTICAL.value
        ):
            self._open_current_vawt_artifact("mesh")
            return
        if not self.refresh_model():
            return
        model = self.model
        if model is None:
            return
        if self.simulation_mode == "vof":
            case_dir = self._vof_case_dir()
            turbine = self._turbine_parameters()
            status = self._current_case_status(case_dir)
            live_status = _json_dict(case_dir / "job_status.json")
            existing_mesh = resolve_existing_mesh_preview(
                case_dir,
                expected={
                    "shape": model.params.shape,
                    "diameter": float(model.params.diameter),
                    "draft": float(model.params.draft),
                    "mesh_level": int(model.params.mesh_level),
                    "target_cells": int(self.vof_mesh_target_cells),
                    "rotor_radius": turbine.rotor_radius,
                    "hub_height": turbine.hub_height,
                    "hub_radius": turbine.hub_radius,
                    "blade_chord_scale": turbine.blade_chord_scale,
                    "blade_thickness_scale": turbine.blade_thickness_scale,
                    "tower_diameter_scale": turbine.tower_diameter_scale,
                    "wind": float(self._value("风速")),
                },
            )
            if existing_mesh is not None:
                state = _json_dict(case_dir / "mesh_state.json")
                solving = live_status.get("state") == "running"
                self._open_image_window(
                    "完整风机 · 已验证网格"
                    + (" · 求解进行中" if solving else ""),
                    existing_mesh,
                    f"{int(state.get('cells', 0)):,} 单元 · "
                    f"{state.get('quality', 'Mesh OK')} · "
                    + (
                        f"当前 {live_status.get('stage', '求解进行中')}"
                        if solving
                        else "尚未求解"
                    ),
                )
                return
            live_mesh = resolve_live_mesh_preview(
                case_dir,
                "vof",
                self._run_key(self._value("风速")),
            )
            if live_mesh is not None and live_status.get("state") == "running":
                state = _json_dict(case_dir / "mesh_state.json")
                self._open_image_window(
                    "完整风机 · 求解中的已验证网格",
                    live_mesh,
                    f"{int(state.get('cells', 0)):,} 单元 · "
                    f"{live_status.get('stage', '求解进行中')}",
                )
                return
            image = resolve_view_artifact(
                "mesh",
                self.simulation_mode,
                status,
                case_dir,
            )
            if image is not None:
                self._open_image_window(
                    "波浪耦合 · 网格", image, f"{case_dir.name} · 单元按尺寸着色"
                )
                return
            messagebox.showinfo(
                "波浪耦合",
                "这个算例还没有网格图。\n"
                "请先点击「运行完整耦合」生成完整浮式风机网格"
                "（含三叶片、轮毂、自由液面和 MRF 转子区）。"
                "查看按钮不会自动启动求解器。",
                parent=self.root,
            )
            return
        if self.simulation_mode == "blade_wall":
            case_dir = self._blade_wall_case_dir()
            live_status = _json_dict(case_dir / "job_status.json")
            live_key = str(live_status.get("run_key", ""))
            expected_key = self._run_key(self._value("风速"))
            if (
                self._case_job_busy(case_dir)
                and live_key == expected_key
                and (case_dir / "blade_wall_mesh.png").is_file()
            ):
                self._open_image_window(
                    "六层近壁叶片 · 求解中的网格",
                    case_dir / "blade_wall_mesh.png",
                    (
                        f"{live_status.get('stage', '求解进行中')}\n"
                        f"{case_dir}"
                    ),
                )
                return
            if self._case_job_busy(case_dir):
                messagebox.showinfo(
                    "计算仍在进行",
                    "六层近壁网格正在求解，当前任务还没有可验证的网格图。",
                    parent=self.root,
                )
                return
            status = self._current_case_status(case_dir)
            image = resolve_view_artifact(
                "mesh",
                "blade_wall",
                status,
                case_dir,
            )
            if image is not None:
                self._open_image_window(
                    "六层近壁叶片 · 网格截面",
                    image,
                    (
                        f"{int(status.get('cells', 0)):,} 单元 · "
                        f"{status.get('quality', 'Mesh OK')}\n"
                        f"{case_dir}"
                    ),
                )
                return
            messagebox.showinfo(
                "暂无近壁网格",
                "请先运行一次六层近壁叶片校核。",
                parent=self.root,
            )
            return
        if self.simulation_mode == "turbulent":
            case_dir = self._turbulent_case_dir()
            status = self._current_case_status(case_dir)
            live_status = _json_dict(case_dir / "job_status.json")
            live_mesh = resolve_live_mesh_preview(
                case_dir,
                "turbulent",
                self._run_key(self._value("风速")),
            )
            if live_mesh is not None and live_status.get("state") == "running":
                self._open_image_window(
                    "三维 O 型网格 · 求解进行中",
                    live_mesh,
                    f"{case_dir.name} · {live_status.get('stage', '')}",
                )
                return
            image = resolve_view_artifact(
                "mesh",
                self.simulation_mode,
                status,
                case_dir,
            )
            if image is not None:
                self._open_image_window(
                    "三维 O 型网格 · 主柱",
                    image,
                    case_dir.name,
                )
                return
            self._log("还没有三维网格；请先点击运行")
            messagebox.showinfo(
                "暂无网格结果",
                "请先点击「运行三维湍流」。查看按钮不会自动启动求解器。",
                parent=self.root,
            )
            return
        case_dir = self._case_dir()
        status = self._current_case_status(case_dir)
        live_status = _json_dict(case_dir / "job_status.json")
        live_mesh = resolve_live_mesh_preview(
            case_dir,
            "laminar",
            self._run_key(self._value("风速")),
        )
        if live_mesh is not None and live_status.get("state") == "running":
            state = _json_dict(case_dir / "mesh_state.json")
            self._open_image_window(
                "单相 CFD · 求解中的已验证网格",
                live_mesh,
                f"{int(state.get('cells', 0)):,} 单元 · "
                f"{live_status.get('stage', '求解进行中')}",
            )
            return
        image = resolve_view_artifact(
            "mesh",
            self.simulation_mode,
            status,
            case_dir,
        )
        if image is not None:
            state = _json_dict(case_dir / "mesh_state.json")
            self._log("复用已有网格预览（网格参数未变）")
            self._show_job_result(
                str(case_dir),
                {
                    "state": "succeeded",
                    "mode": status.get("mode", "mesh"),
                    "image": str(image),
                    "cells": int(state.get("cells", 0)),
                    "quality": str(state.get("quality", "")),
                    "mesh_reused": True,
                },
            )
            return
        messagebox.showinfo(
            "暂无网格结果",
            "请先点击「运行 CFD」。查看按钮不会自动启动求解器。",
            parent=self.root,
        )

    def open_cloud_map(self):
        if (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            == TurbineAxis.VERTICAL.value
        ):
            self._open_current_vawt_artifact("cloud")
            return
        if not self.refresh_model():
            return
        model = self.model
        if model is None:
            return
        case_dir = (
            self._vof_case_dir()
            if self.simulation_mode == "vof"
            else self._blade_wall_case_dir()
            if self.simulation_mode == "blade_wall"
            else self._turbulent_case_dir()
            if self.simulation_mode == "turbulent"
            else self._case_dir()
        )
        if self._case_job_busy(case_dir):
            messagebox.showinfo(
                "计算仍在进行",
                "当前算例正在生成新网格或求解流场。\n"
                "完成前不会把上一轮云图冒充最新结果。",
                parent=self.root,
            )
            return
        status = self._current_case_status(case_dir)
        image = resolve_view_artifact(
            "cloud",
            self.simulation_mode,
            status,
            case_dir,
        )
        if image is not None:
            self._log("参数未变，直接打开上次的计算结果")
            title, caption = (
                (
                    "近壁压力截面",
                    "压力 p | 六层近壁单叶片 MRF",
                )
                if self.simulation_mode == "blade_wall"
                else ("尾流速度云图", "Ux 侧视 · 三叶片 MRF")
            )
            self._open_image_window(title, image, caption)
            return
        messagebox.showinfo(
            "暂无云图结果",
            "请先点击当前模式的主运行按钮。查看按钮不会自动启动求解器。",
            parent=self.root,
        )

    def _open_image_window(self, title: str, path: Path, caption: str):
        self.images.open(title, Path(path), caption)

    def _open_current_vawt_artifact(self, kind: str) -> None:
        case_dir = self._vawt_case_dir()
        live = _json_dict(case_dir / "job_status.json")
        manager = self._jobs_for_axis(self.simulation_mode)
        busy = bool(
            manager is not None
            and (
                manager.running(str(case_dir.resolve()))
                or case_has_live_job(case_dir)
            )
        )
        image = self._vawt_artifact(kind)
        if image is not None:
            titles = {
                "mesh": "VAWT 计算网格",
                "cloud": "VAWT 速度云图",
                "torque": "VAWT 方位角载荷",
            }
            torque_caption = self._vawt_torque_caption(self.simulation_mode)
            captions = {
                "mesh": self._vawt_mesh_caption(self.simulation_mode),
                "cloud": str(live.get("field_kind", "OpenFOAM 流场")),
                "torque": torque_caption,
            }
            self._open_image_window(
                titles[kind],
                image,
                captions[kind],
            )
            return
        if busy:
            self._open_job_progress(
                str(case_dir),
                self.simulation_mode,
            )
            self._log(
                f"VAWT 任务仍在运行：{live.get('stage', '后台计算中')}；"
                "当前步骤尚无可用图片。"
            )
            return
        messagebox.showinfo(
            "暂无 VAWT 图件",
            "当前参数尚未生成对应结果。请先运行当前 VAWT 模式；"
            "若刚修改过几何参数，旧结果会被主动隔离。",
            parent=self.root,
        )

    def _current_case_status(self, case_dir: Path) -> dict:
        status = _json_dict(case_dir / "job_status.json")
        expected = self._run_key(self._value("风速"))
        if not status_matches_run_key(
            case_dir,
            status,
            expected,
            modes=self._artifact_modes(),
        ):
            return {}
        return status_with_case_run_key(case_dir, status)

    def _case_job_busy(self, case_dir: Path) -> bool:
        """Include the in-memory job lease, not only the on-disk status."""
        if case_has_live_job(case_dir):
            return True
        jobs = getattr(self, "jobs", None)
        busy = jobs.busy_key() if jobs is not None else None
        if not busy:
            return False
        try:
            return Path(str(busy[0])).resolve() == Path(case_dir).resolve()
        except OSError:
            return False

    def _result_modes(self) -> tuple[str, ...]:
        if self.simulation_mode == "vof":
            return ("vof",)
        if self.simulation_mode == "blade_wall":
            return ("blade_wall",)
        if self.simulation_mode == "turbulent":
            return ("ogrid3d", "rans3d")
        return ("cloud",)

    def _artifact_modes(self) -> tuple[str, ...]:
        if self.simulation_mode == "vof":
            return ("vof",)
        if self.simulation_mode == "blade_wall":
            return ("blade_wall",)
        if self.simulation_mode == "turbulent":
            return ("ogrid3d", "rans3d")
        return ("mesh", "cloud")

    def open_result_data(self):
        if (
            getattr(self, "turbine_axis", TurbineAxis.HORIZONTAL.value)
            == TurbineAxis.VERTICAL.value
        ):
            current = self._current_vawt_status()
            if current is None:
                case_dir = self._vawt_case_dir()
                live = _json_dict(case_dir / "job_status.json")
                if live.get("state") == "running" or case_has_live_job(case_dir):
                    self._open_job_progress(
                        str(case_dir),
                        self.simulation_mode,
                    )
                    return
                messagebox.showinfo(
                    "暂无 VAWT 结果",
                    "先运行当前垂直轴模式；完成后网格、云图和结果会一次写入。",
                    parent=self.root,
                )
                return
            case_dir, status = current
            self._show_vawt_result(status, case_dir)
            return
        wanted = self._result_modes()
        case_dir = self._active_case_dir()
        if self._case_job_busy(case_dir):
            try:
                live = json.loads(
                    (case_dir / "job_status.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                live = {}
            messagebox.showinfo(
                "计算仍在进行",
                f"{live.get('stage', '后台求解中')}\n"
                "完成前不会把中间图片或中间场冒充最终结果。",
                parent=self.root,
            )
            return
        run_key = self._run_key(self._value("风速"))
        status = self.last_cfd_status
        status_matches = status is not None and status_matches_run_key(
            self.last_case_dir or case_dir,
            status,
            run_key,
            modes=wanted,
        )
        if not status_matches:
            cached = getattr(self, "results_by_mode", {}).get(
                self.simulation_mode
            )
            if cached is not None:
                cached_dir, cached_status = cached
                if status_matches_run_key(
                    cached_dir,
                    cached_status,
                    run_key,
                    modes=wanted,
                ):
                    self.last_case_dir = cached_dir
                    self.last_cfd_status = status_with_case_run_key(
                        cached_dir,
                        cached_status,
                    )
                    status_matches = True
        if not status_matches:
            # Drop a stale in-memory result before searching. Keeping it here
            # reopened an old mesh when no matching newer result existed.
            self.last_cfd_status = None
            self.last_case_dir = None
            latest = self._latest_status(
                wanted,
                expected_run_key=run_key,
            )
            if latest is not None:
                latest_dir, latest_status = latest
                self.last_case_dir = latest_dir
                self.last_cfd_status = status_with_case_run_key(
                    latest_dir,
                    latest_status,
                )
        if self.last_cfd_status is not None:
            self._show_cfd_result()
            return
        action = (
            "运行三维湍流"
            if self.simulation_mode == "turbulent"
            else "运行近壁叶片校核"
            if self.simulation_mode == "blade_wall"
            else "运行波浪耦合"
            if self.simulation_mode == "vof"
            else "运行 CFD"
        )
        messagebox.showinfo(
            "暂无 CFD 结果",
            f"当前分支还没有计算结果。先点「{action}」生成网格和流场。",
            parent=self.root,
        )
        return

    def _latest_status(
        self,
        mode: str | tuple[str, ...],
        *,
        expected_run_key: str | None = None,
    ) -> tuple[Path, dict] | None:
        modes = (mode,) if isinstance(mode, str) else tuple(mode)
        candidates = []
        for path in (ROOT / "openfoam_cases").glob("*/job_status.json"):
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if status_matches_run_key(
                path.parent,
                status,
                expected_run_key,
                modes=modes,
            ):
                candidates.append(
                    (
                        path.stat().st_mtime,
                        path.parent,
                        status_with_case_run_key(path.parent, status),
                    )
                )
        if not candidates:
            return None
        _, case_dir, status = max(candidates, key=lambda item: item[0])
        return case_dir, status

    def _show_cfd_result(self):
        status = self.last_cfd_status or {}
        case_dir = self.last_case_dir or Path(str(status.get("case", ROOT)))
        if status.get("mode") == "blade_wall":
            self._populate_blade_wall_cards(status, case_dir)
            self._show_blade_wall_result(status, case_dir)
            return
        if status.get("mode") == "vof":
            self._show_vof_result(status, case_dir)
            return
        if status.get("mode") in ("rans2d", "rans3d", "ogrid3d"):
            self._show_rans_result(status, case_dir)
            return
        self._close_window("_result_window")
        top = tk.Toplevel(self.root)
        top.title("OpenFOAM 快速计算结果")
        top.geometry("720x520")
        top.configure(bg=BG)
        self._result_window = top
        top.protocol(
            "WM_DELETE_WINDOW", lambda: self._close_window("_result_window")
        )
        self._label(top, "OpenFOAM 快速计算结果", 20, TEXT, True).pack(
            anchor="w", padx=24, pady=(22, 4)
        )
        self._label(
            top,
            "单相稳态空气流场；当前尚未加入波浪和 6 自由度运动。",
            9,
            AMBER,
        ).pack(anchor="w", padx=24, pady=(0, 16))
        metrics = [
            ("阻力", f"{float(status.get('drag_N', 0))/1e3:.2f} kN"),
            ("升力", f"{float(status.get('lift_N', 0))/1e3:.2f} kN"),
            ("俯仰力矩", f"{float(status.get('moment_y_Nm', 0))/1e6:.2f} MNm"),
            ("网格单元", f"{int(status.get('cells', 0)):,}"),
            ("网格质量", str(status.get("quality", "—"))),
            ("切片高度", f"{float(status.get('slice_z_m', 0)):.1f} m"),
        ]
        grid = tk.Frame(top, bg=BG)
        grid.pack(fill="x", padx=24)
        for index, (label, value) in enumerate(metrics):
            card = tk.Frame(
                grid,
                bg=PANEL,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            card.grid(
                row=index // 3,
                column=index % 3,
                sticky="nsew",
                padx=3,
                pady=3,
            )
            grid.grid_columnconfigure(index % 3, weight=1)
            self._label(card, label, 8, MUTED).pack(
                anchor="w", padx=9, pady=(6, 1)
            )
            self._label(card, value, 11, TEXT, True).pack(
                anchor="w", padx=9, pady=(0, 6)
            )
        note = (
            "这是 OpenFOAM 计算出的浮体主柱单相载荷，不是降阶模型结果。\n"
            f"案例目录：{case_dir}"
        )
        self._label(
            top,
            note,
            9,
            MUTED,
            justify="left",
            wraplength=660,
        ).pack(anchor="w", padx=24, pady=18)
        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=24, pady=(0, 18))
        image = Path(str(status.get("image", "")))
        if image.exists():
            self._button(
                buttons,
                "打开云图",
                lambda: self._open_image_window(
                    "速度云图",
                    image,
                    f"Umag | z={float(status.get('slice_z_m', 0)):.1f} m",
                ),
            ).pack(side="left")
        self._button(buttons, "打开案例目录", lambda: self._open_path(case_dir)).pack(
            side="left", padx=8
        )
        self._button(
            buttons, "关闭", lambda: self._close_window("_result_window")
        ).pack(side="right")

    def _populate_blade_wall_cards(
        self,
        status: dict,
        case_dir: Path,
    ) -> None:
        self.last_cfd_status = status
        self.last_case_dir = Path(case_dir)
        forces = status.get("force_summary") or {}
        cells = int(status.get("cells", 0) or 0)
        manifest = _json_dict(case_dir / "boundary_layer_manifest.json")
        check = manifest.get("checkmesh") or {}
        self.cards["surge"].configure(
            text=f"{float(forces.get('force_x_n', 0.0)) / 1e3:.1f}"
        )
        self.cards["heave"].configure(
            text=f"{float(forces.get('force_y_n', 0.0)) / 1e3:.1f}"
        )
        self.cards["pitch"].configure(
            text=f"{float(forces.get('moment_x_nm', 0.0)) / 1e6:.2f}"
        )
        self.cards["power"].configure(text=f"{cells:,}")
        self.cards["thrust"].configure(
            text=(
                f"非正交 {float(check.get('max_non_orthogonality_deg', 0)):.1f}°"
            )
        )
        self.cards["tension"].configure(
            text=str(status.get("yplus_audit_verdict", "未完成"))
        )
        self.cards["iterations"].configure(
            text=f"t={float(status.get('solved_time_s', 0)):g}s"
        )
        self.cards["pitch_command"].configure(text="6层近壁")
        self.run_label.configure(
            text=(
                f"六层近壁叶片 · {cells:,} cells · "
                f"y+ {status.get('yplus_audit_verdict', 'WARN')}"
            )
        )

    def _show_blade_wall_result(
        self,
        status: dict,
        case_dir: Path,
    ) -> None:
        self._close_window("_result_window")
        top = tk.Toplevel(self.root)
        top.title("六层近壁叶片研究结果")
        top.geometry("920x760")
        top.configure(bg=BG)
        self._result_window = top
        top.protocol(
            "WM_DELETE_WINDOW", lambda: self._close_window("_result_window")
        )
        self._label(
            top,
            "六层近壁叶片 · k-ω SST MRF",
            20,
            TEXT,
            True,
        ).pack(anchor="w", padx=24, pady=(22, 4))
        self._label(
            top,
            (
                "单叶片近壁研究模型 · pyHyp 六层壳 + TetGen + MMG + "
                "OpenFOAM 12 非共形耦合"
            ),
            9,
            AMBER,
        ).pack(anchor="w", padx=24, pady=(0, 14))
        forces = status.get("force_summary") or {}
        manifest = _json_dict(case_dir / "boundary_layer_manifest.json")
        check = manifest.get("checkmesh") or {}
        coupling = manifest.get("nonconformal") or {}
        metrics = [
            ("y+ 结论", str(status.get("yplus_audit_verdict", "—"))),
            ("y+ 中位数", f"{float(status.get('yplus_median', 0)):.1f}"),
            ("y+ P95", f"{float(status.get('yplus_p95', 0)):.1f}"),
            (
                "30–300 合格面积",
                f"{100 * float(status.get('yplus_area_fraction_valid', 0)):.1f}%",
            ),
            ("网格单元", f"{int(status.get('cells', 0)):,}"),
            (
                "最大非正交",
                f"{float(check.get('max_non_orthogonality_deg', 0)):.2f}°",
            ),
            ("最大偏斜", f"{float(check.get('max_skewness', 0)):.3f}"),
            (
                "界面覆盖率",
                f"{100 * float(coupling.get('source_coverage_average', 0)):.3f}%",
            ),
            ("轴向力", f"{float(forces.get('force_x_n', 0)) / 1e3:.1f} kN"),
            ("横向力", f"{float(forces.get('force_y_n', 0)) / 1e3:.1f} kN"),
            (
                "轴向力矩",
                f"{float(forces.get('moment_x_nm', 0)) / 1e6:.3f} MNm",
            ),
            ("求解时刻", f"{float(status.get('solved_time_s', 0)):g} s"),
        ]
        grid = tk.Frame(top, bg=BG)
        grid.pack(fill="x", padx=24)
        for index, (label, value) in enumerate(metrics):
            card = tk.Frame(
                grid,
                bg=PANEL,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            card.grid(
                row=index // 4,
                column=index % 4,
                sticky="nsew",
                padx=3,
                pady=3,
            )
            grid.grid_columnconfigure(index % 4, weight=1)
            self._label(card, label, 8, MUTED).pack(
                anchor="w", padx=9, pady=(6, 1)
            )
            colour = (
                GREEN
                if label == "y+ 结论"
                and value == "PASS"
                else AMBER
                if label == "y+ 结论" and value == "WARN"
                else RED
                if label == "y+ 结论"
                else TEXT
            )
            self._label(card, value, 11, colour, True).pack(
                anchor="w", padx=9, pady=(0, 6)
            )
        note = (
            "该入口用于叶片近壁与载荷研究，采用 1.64M 单元六层近壁网格。"
            "平台耦合求解仍使用独立的 VOF + 6DOF 分支。\n"
            "y+ 结论为 WARN 时表示局部首层仍需校准，结果可查看但不能当作"
            "网格无关性证明。\n"
            f"案例目录：{case_dir}"
        )
        self._label(
            top,
            note,
            9,
            MUTED,
            justify="left",
            wraplength=760,
        ).pack(anchor="w", padx=24, pady=14)
        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=24, pady=(0, 18))
        for key, title in (
            ("mesh_image", "网格截面"),
            ("image", "压力截面"),
            ("yplus_histogram_image", "y+ 直方图"),
            ("yplus_span_image", "展向 y+"),
            ("cp_image", "Cp 诊断"),
        ):
            path = resolve_blade_audit_artifact(status, case_dir, key)
            if path is None:
                candidate = Path(str(status.get(key, "")))
                path = candidate if candidate.is_file() else None
            if path is not None:
                self._button(
                    buttons,
                    title,
                    lambda p=path, t=title: self._open_image_window(
                        t,
                        p,
                        note,
                    ),
                ).pack(side="left", padx=(0, 8))
        self._button(
            buttons,
            "案例目录",
            lambda: self._open_path(case_dir),
        ).pack(side="left", padx=(0, 8))
        self._button(
            buttons,
            "关闭",
            lambda: self._close_window("_result_window"),
        ).pack(side="right")

    def _show_vof_result(self, status: dict, case_dir: Path) -> None:
        """Result sheet for the blade-resolved VOF + six-DOF branch."""
        self._close_window("_result_window")
        audit_histogram = resolve_blade_audit_artifact(
            status,
            case_dir,
            "yplus_histogram_image",
        )
        audit_status = status if audit_histogram is not None else {}
        top = tk.Toplevel(self.root)
        top.title("波浪 + 叶片 MRF + 6DOF 结果")
        top.geometry("900x720")
        top.configure(bg=BG)
        self._result_window = top
        top.protocol(
            "WM_DELETE_WINDOW", lambda: self._close_window("_result_window")
        )
        self._label(top, "叶片解析波浪耦合", 20, TEXT, True).pack(
            anchor="w", padx=24, pady=(22, 4)
        )
        self._label(
            top,
            (
                "k-ω SST · VOF 自由液面 · Stokes5 波浪 · 三叶片 MRF"
                " · 浮体六自由度"
                f" · Hs={float(status.get('wave_hs_m') or 0):g} m"
                f"/T={float(status.get('wave_period_s') or 0):g} s"
                f" · 初始 Δt={float(status.get('initial_delta_t_s') or 0):g} s"
            ),
            9,
            AMBER,
        ).pack(anchor="w", padx=24, pady=(0, 14))

        def metric(key: str, scale: float, unit: str, digits: int = 2) -> str:
            value = status.get(key)
            if not isinstance(value, (int, float)):
                return "—"
            return f"{float(value) / scale:.{digits}f} {unit}".strip()

        metrics = [
            ("转子推力", metric("thrust_N", 1e3, "kN", 1)),
            ("转子扭矩", metric("torque_Nm", 1e3, "kN·m", 1)),
            ("转子功率", metric("rotor_power_W", 1e6, "MW")),
            ("叶尖速比", metric("tip_speed_ratio", 1.0, "", 2)),
            ("平台纵荡", metric("surge_m", 1.0, "m")),
            ("平台横荡", metric("sway_m", 1.0, "m")),
            ("平台垂荡", metric("heave_m", 1.0, "m")),
            ("平台横摇", metric("roll_deg", 1.0, "°")),
            ("平台纵摇", metric("pitch_deg", 1.0, "°")),
            ("平台艏摇", metric("yaw_deg", 1.0, "°")),
            ("网格单元", f"{int(status.get('cells', 0)):,}"),
            ("目标网格", f"{int(status.get('target_cells', 0)):,}"),
            ("预算偏差", f"{float(status.get('cell_budget_error_pct', 0)):+.1f}%"),
            ("模拟时长", metric("end_time_s", 1.0, "s", 1)),
            ("来流风速", metric("wind_ms", 1.0, "m/s", 1)),
            ("波浪有效波高", metric("wave_hs_m", 1.0, "m", 2)),
            ("波浪周期", metric("wave_period_s", 1.0, "s", 2)),
            ("波长", metric("wave_length_m", 1.0, "m", 1)),
            ("初始时间步长", metric("initial_delta_t_s", 1.0, "s", 3)),
            ("y+ 审查", str(audit_status.get("yplus_audit_verdict", "未完成"))),
            ("叶片 Cp（当地动压）", (
                f"{metric('cp_min', 1.0, '', 2)} … "
                f"{metric('cp_max', 1.0, '', 2)}"
            )),
            ("前缘平均 Cp", metric("cp_leading_edge_mean", 1.0, "", 2)),
            ("后缘平均 Cp", metric("cp_trailing_edge_mean", 1.0, "", 2)),
            ("耗时", metric("seconds", 60.0, "min", 1)),
        ]
        grid = tk.Frame(top, bg=BG)
        grid.pack(fill="x", padx=24)
        for index, (label, value) in enumerate(metrics):
            card = tk.Frame(
                grid, bg=PANEL, highlightbackground=LINE, highlightthickness=1
            )
            card.grid(
                row=index // 4, column=index % 4, sticky="nsew", padx=3, pady=3
            )
            grid.grid_columnconfigure(index % 4, weight=1)
            self._label(card, label, 8, MUTED).pack(
                anchor="w", padx=9, pady=(6, 1)
            )
            self._label(card, value, 11, TEXT, True).pack(
                anchor="w", padx=9, pady=(0, 6)
            )
        audit_summary = blade_audit_summary(audit_status)
        note = (
            "三叶片、轮毂、塔筒、浮体和自由液面在同一时变网格中耦合，"
            "风轮采用 MRF 贴体旋转区，没有作动盘替代模型。\n"
            f"网格质量：{status.get('quality', '—')}；湍流：k-ω SST；"
            "运动量取完成时刻的刚体状态。\n"
            f"近壁审查：{audit_summary}。PASS 只表示壁面函数适用性，"
            "不单独证明网格无关性。\n"
            "Cp 使用当地相对速度归一化；自由流动压口径仅作为兼容统计保留。\n"
            f"案例目录：{case_dir}"
        )
        self._label(top, note, 9, MUTED, justify="left", wraplength=700).pack(
            anchor="w", padx=24, pady=14
        )
        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=24, pady=(0, 18))
        for key, title, caption in (
            ("wake_image", "尾流速度", "Ux 侧视 | 叶片 MRF"),
            ("surface_image", "液面俯视", "自由液面高度"),
            ("image", "总览", "尾流 + 水线"),
            ("pressure_image", "叶片压力", "叶根到叶尖 Cp 分布"),
        ):
            path = Path(str(status.get(key, "")))
            if path.exists():
                self._button(
                    buttons,
                    title,
                    lambda p=path, t=title, c=caption: self._open_image_window(t, p, c),
                ).pack(side="left", padx=(0, 8))
        for key, title in (
            ("yplus_histogram_image", "y+ 直方图"),
            ("yplus_span_image", "展向 y+"),
        ):
            audit_image = resolve_blade_audit_artifact(status, case_dir, key)
            if audit_image is not None:
                self._button(
                    buttons,
                    title,
                    lambda p=audit_image, t=title: self._open_image_window(
                        t,
                        p,
                        audit_summary,
                    ),
                ).pack(side="left", padx=(0, 8))
        self._button(
            buttons, "案例目录", lambda: self._open_path(case_dir)
        ).pack(side="left", padx=(0, 8))
        self._button(
            buttons, "关闭", lambda: self._close_window("_result_window")
        ).pack(side="right")

    def _show_rans_result(self, status: dict, case_dir: Path) -> None:
        """Result sheet for the RANS branch, with its limits stated."""
        mode = status.get("mode")
        is_3d = mode == "rans3d"
        is_ogrid = mode == "ogrid3d"
        self._close_window("_result_window")
        top = tk.Toplevel(self.root)
        top.title(
            "三维湍流 RANS 结果" if (is_3d or is_ogrid) else "二维湍流 RANS 结果"
        )
        top.geometry("760x580")
        top.configure(bg=BG)
        self._result_window = top
        top.protocol(
            "WM_DELETE_WINDOW", lambda: self._close_window("_result_window")
        )
        self._label(
            top,
            "三维湍流 RANS 结果" if (is_3d or is_ogrid) else "二维湍流 RANS 结果",
            20,
            TEXT,
            True,
        ).pack(anchor="w", padx=24, pady=(22, 4))
        self._label(
            top,
            (
                "三维稳态 RANS · 主柱 O 型网格 · k-ω SST · y+ 壁面处理"
                if is_ogrid
                else (
                    "三维稳态 RANS · k-ω SST · 单相空气 · 不含叶片、自由面与 6DOF"
                    if is_3d
                    else "二维稳态 RANS · k-ω SST · 未做三维验证，不等于完整浮式风机载荷"
                )
            ),
            9,
            AMBER,
        ).pack(anchor="w", padx=24, pady=(0, 16))

        gate_passed = bool(status.get("yplus_gate_passed"))
        gate_limits = status.get("yplus_limits") or [30, 300]
        converged = bool(status.get("converged"))
        yplus_summary = (
            f"{float(status.get('yplus_min', 0)):.0f} – "
            f"{float(status.get('yplus_max', 0)):.0f}"
        )
        gate_label = (
            f"y+ 闸门 {float(gate_limits[0]):.0f}–{float(gate_limits[1]):.0f}"
        )
        if is_3d:
            metrics = [
                (
                    "总阻力",
                    f"{float(status.get('drag_N', 0)) / 1e3:.1f} kN",
                    TEXT,
                ),
                (
                    "升力",
                    f"{float(status.get('lift_N', 0)) / 1e3:.1f} kN",
                    TEXT,
                ),
                (
                    "俯仰力矩",
                    f"{float(status.get('moment_y_Nm', 0)) / 1e6:.2f} MNm",
                    TEXT,
                ),
                ("网格单元", f"{int(status.get('cells', 0)):,}", TEXT),
                ("y+ 平均", f"{float(status.get('yplus_avg', 0)):.0f}", TEXT),
                ("y+ 范围", yplus_summary, TEXT),
                (
                    gate_label,
                    "通过" if gate_passed else "不通过",
                    GREEN if gate_passed else RED,
                ),
                (
                    "收敛",
                    "完全收敛" if converged else "未判定收敛",
                    GREEN if converged else AMBER,
                ),
            ]
        else:
            metrics = [
                (
                    "总阻力",
                    f"{float(status.get('drag_kN_total', 0)):.1f} kN",
                    TEXT,
                ),
                ("阻力系数 Cd", f"{float(status.get('cd', 0)):.3f}", TEXT),
                ("y+ 平均", f"{float(status.get('yplus_avg', 0)):.1f}", TEXT),
                ("y+ 范围", yplus_summary, TEXT),
                ("网格单元", f"{int(status.get('cells', 0)):,}", TEXT),
                (
                    "首层厚度",
                    f"{float(status.get('first_cell_mm', 0)):.2f} mm",
                    TEXT,
                ),
                (
                    gate_label,
                    "通过" if gate_passed else "不通过",
                    GREEN if gate_passed else RED,
                ),
                (
                    "收敛",
                    "完全收敛" if converged else "未判定收敛",
                    GREEN if converged else AMBER,
                ),
            ]
        grid = tk.Frame(top, bg=BG)
        grid.pack(fill="x", padx=24)
        for index, (label, value, color) in enumerate(metrics):
            card = tk.Frame(
                grid,
                bg=PANEL,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            card.grid(
                row=index // 4,
                column=index % 4,
                sticky="nsew",
                padx=3,
                pady=3,
            )
            grid.grid_columnconfigure(index % 4, weight=1)
            self._label(card, label, 8, MUTED).pack(
                anchor="w", padx=9, pady=(6, 1)
            )
            self._label(card, value, 11, color, True).pack(
                anchor="w", padx=9, pady=(0, 6)
            )

        if is_3d:
            note = (
                "三维平台 + 塔筒 + 机舱；载荷取末段平均，水平切片 "
                f"z = {float(status.get('slice_z_m', 0)):.1f} m。\n"
                + (
                    ""
                    if gate_passed
                    else "实测 y+ 未落入壁面函数区间，三维结果用于流场与趋势，"
                    "不作为定量科研结论。\n"
                )
                + f"案例目录：{case_dir}"
            )
        elif is_ogrid:
            note = (
                "几何：单柱式平台主柱（直径与吃水取自当前模型）；"
                "塔筒、压载环、垂荡板不在本网格。\n"
                "三维有限高度柱体，载荷取末段平均；"
                f"水平切片 z = {float(status.get('slice_z_m', 0)):.1f} m。\n"
                f"案例目录：{case_dir}"
            )
        else:
            note = (
                "二维截面阻力按吃水换算为总阻力，载荷取末段平均。\n"
                "当前结果用于验证湍流分支与 y+ 壁面处理，精度仍受二维假设限制。\n"
                f"案例目录：{case_dir}"
            )
        self._label(
            top,
            note,
            9,
            MUTED,
            justify="left",
            wraplength=700,
        ).pack(anchor="w", padx=24, pady=18)
        buttons = tk.Frame(top, bg=BG)
        buttons.pack(fill="x", padx=24, pady=(0, 18))
        cloud = Path(str(status.get("image", "")))
        mesh = Path(str(status.get("mesh_image", "")))
        if cloud.exists():
            self._button(
                buttons,
                "打开速度云图",
                lambda: self._open_image_window(
                    "三维湍流速度云图 · RANS" if is_3d else "湍流速度云图 · 2D RANS",
                    cloud,
                    (
                        f"y+ 平均 {float(status.get('yplus_avg', 0)):.0f} · "
                        f"{'闸门通过' if gate_passed else '闸门未通过'}"
                        if is_3d
                        else f"Cd {float(status.get('cd', 0)):.3f} · "
                        f"y+ 平均 {float(status.get('yplus_avg', 0)):.1f}"
                    ),
                ),
            ).pack(side="left")
        if mesh.exists():
            self._button(
                buttons,
                "打开网格图",
                lambda: self._open_image_window(
                    "三维网格 · RANS" if is_3d else "二维 O 型网格",
                    mesh,
                    f"{int(status.get('cells', 0)):,} cells",
                ),
            ).pack(side="left", padx=8)
        self._button(buttons, "打开案例目录", lambda: self._open_path(case_dir)).pack(
            side="left", padx=8
        )
        self._button(
            buttons, "关闭", lambda: self._close_window("_result_window")
        ).pack(side="right")

    def _open_path(self, path):
        try:
            os.startfile(str(path))
        except OSError as error:
            messagebox.showerror("打开失败", str(error), parent=self.root)

    def open_history(self):
        archive_root = RESULTS / "history"
        # Completed runs are archived before the next task starts. Sweeping
        # every live case here used to freeze the event loop while large
        # OpenFOAM directories were copied. The history viewer now owns an
        # asynchronous scan and opens immediately.
        RunHistoryWindow(self.root, [archive_root])


def smoke_test() -> None:
    # Imported here on purpose: the reduced-order run needs numpy/pandas, the
    # GUI path does not, and pulling them in at module scope made start-up
    # 0.2 s slower and ~40 MB heavier for nothing.
    from .orchestrator import simulate

    config = deep_update(BASE_CONFIG, {"time": {"duration": 2.0}})
    model = build_model(
        "spar",
        9.4,
        120.0,
        2,
        config["platform"],
        config["environment"]["rho_water"],
        config["rotor"]["radius"],
        config["rotor"]["hub_height"],
    )
    config = apply_model_to_config(config, model)
    frame, summary = simulate(config)
    print(
        f"smoke frames={len(frame)} power={summary['mean_power_MW']:.2f} MW "
        f"volume={model.hydro['displaced_volume']:.0f} m3 "
        f"cells={model.mesh['estimated_cells']:.0f}"
    )


def main(
    *,
    root: tk.Tk | None = None,
    splash: StartupSplash | None = None,
    single_instance=None,
) -> None:
    parser = argparse.ArgumentParser(description="Floating wind desktop application")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--mode",
        choices=(
            "laminar",
            "turbulent",
            "blade_wall",
            "vof",
            "vertical_teaching",
            "vertical_real",
            "vertical_alm",
        ),
        default="vof",
    )
    parser.add_argument(
        "--shape",
        choices=tuple(SHAPE_LABELS),
        default="spar",
    )
    parser.add_argument("--open-result", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test()
        return
    started_at = time.perf_counter()
    if root is None or splash is None:
        single_instance = _acquire_single_instance()
        if single_instance is None:
            return
        # Keep Tk and the screenshot in the same pixel space on scaled displays.
        try:
            from ctypes import windll

            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
        root = tk.Tk()
        root.withdraw()
        splash = StartupSplash(
            root,
            ROOT / "packaging" / "FWF.ico",
        )
        splash.update_stage(0, "正在初始化桌面资源")
    try:
        app = DesktopApp(root, startup_progress=splash.update_stage)
    except BaseException:
        splash.close()
        root.destroy()
        raise
    app._set_mode(args.mode)
    if args.shape != app.shape_var.get():
        app.shape_var.set(args.shape)
        app._on_shape_changed()
        app.refresh_model(show_errors=False)
    splash.update_stage(6, "资源加载完成，正在进入主界面")
    if args.open_result:
        root.after(650, app.open_result_data)

    minimum_ms = max(
        0,
        int(800 - (time.perf_counter() - started_at) * 1000),
    )

    def reveal_main_window() -> None:
        splash.close()
        root.state("normal")
        root.deiconify()
        root.lift()
        root.focus_force()
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.FindWindowW.argtypes = [
                wintypes.LPCWSTR,
                wintypes.LPCWSTR,
            ]
            user32.FindWindowW.restype = wintypes.HWND
            window = user32.FindWindowW(
                None,
                "Floating Wind Framework — Desktop",
            )
            if window:
                _restore_existing_window(int(window))
        except Exception:  # noqa: BLE001
            pass

    root.after(minimum_ms, reveal_main_window)
    root.mainloop()


if __name__ == "__main__":
    main()


