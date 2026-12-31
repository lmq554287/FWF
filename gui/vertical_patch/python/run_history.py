"""Run-level history: one row per case, with its mesh, results and contours."""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

from .history_guard import deletion_block_reason
from .ui_controller import centered_geometry

BG = "#0b1118"
PANEL = "#111a24"
TEXT = "#dbe4f0"
MUTED = "#8fa0b4"
ACCENT = "#4f9fd8"

IMAGES = (
    ("mesh", "vof_mesh.png"),
    ("wake", "vof_wake.png"),
    ("surface", "vof_surface.png"),
    ("blade_wall_mesh", "blade_wall_mesh.png"),
    ("blade_wall_pressure", "blade_wall_pressure.png"),
    ("blade_wall_yplus", "blade_audit/blade_yplus_span.png"),
    ("vawt_wake", "vawt_wake.png"),
    ("vawt_mesh", "vawt_mesh.png"),
    ("vawt_torque", "vawt_torque.png"),
)
STATE_LABELS = {
    "succeeded": "已完成",
    "running": "运行中",
    "paused": "已暂停",
    "failed": "失败",
    "cancelled": "已取消",
}


@dataclass
class Run:
    path: Path
    name: str
    mtime: float
    status: dict
    size: int
    images: dict[str, Path]

    @property
    def time_text(self) -> str:
        return datetime.fromtimestamp(self.mtime).strftime("%Y-%m-%d %H:%M")

    @property
    def size_text(self) -> str:
        value = float(self.size)
        for unit in ("B", "KB", "MB", "GB"):
            if value < 1024 or unit == "GB":
                return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
            value /= 1024.0
        return f"{self.size} B"


def _dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def scan_runs(roots: list[Path]) -> list[Run]:
    runs: list[Run] = []
    for base in roots:
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if not child.is_dir():
                continue
            status_path = child / "job_status.json"
            if not status_path.exists():
                continue
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                status = {}
            images = {
                key: child / name for key, name in IMAGES if (child / name).exists()
            }
            runs.append(
                Run(
                    path=child,
                    name=child.name,
                    mtime=status_path.stat().st_mtime,
                    status=status,
                    size=_dir_size(child),
                    images=images,
                )
            )
    runs.sort(key=lambda run: run.mtime, reverse=True)
    return runs


class RunHistoryWindow(tk.Toplevel):
    WINDOW_WIDTH = 1120
    WINDOW_HEIGHT = 620

    def __init__(
        self,
        master,
        roots: list[Path],
        protected_roots: list[Path] | None = None,
        *,
        standalone: bool = False,
    ):
        super().__init__(master)
        self.withdraw()
        self.roots = roots
        self.protected_roots = [path.resolve() for path in protected_roots or []]
        self.runs: list[Run] = []
        self._photo = None
        self._scan_queue: queue.Queue = queue.Queue()
        self._scan_active = False
        self._scan_generation = 0
        self._scan_poll_job: str | None = None
        self.title("历史结果")
        self.configure(bg=BG)
        if not standalone:
            self.transient(master)

        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=14, pady=(12, 6))
        tk.Label(
            header, text="历史结果", bg=BG, fg=TEXT,
            font=("Microsoft YaHei UI", 14, "bold"),
        ).pack(side="left")
        self.count = tk.Label(header, text="", bg=BG, fg=MUTED,
                              font=("Microsoft YaHei UI", 9))
        self.count.pack(side="left", padx=10)
        tk.Label(
            header,
            text="只显示 results 归档 · 支持批量/全部删除",
            bg=BG,
            fg=MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side="left", padx=8)
        self.delete_all_button = self._toolbar_button(
            header,
            "全部删除",
            self.delete_all,
        )
        self.delete_all_button.pack(side="right", padx=4)
        self.delete_button = self._toolbar_button(
            header,
            "删除选中",
            self.delete_selected,
        )
        self.delete_button.pack(side="right", padx=4)
        self._toolbar_button(
            header,
            "打开目录",
            self.open_selected,
        ).pack(side="right", padx=4)
        self.refresh_button = self._toolbar_button(header, "刷新", self.refresh)
        self.refresh_button.pack(side="right", padx=4)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        columns = ("time", "shape", "cells", "thrust", "state", "size", "images")
        self.tree = ttk.Treeview(body, columns=columns, show="headings", height=14)
        self.tree.configure(selectmode="extended")
        for key, label, column_width in (
            ("time", "时间", 150),
            ("shape", "类型", 110),
            ("cells", "单元", 80),
            ("thrust", "推力 kN", 80),
            ("state", "状态", 80),
            ("size", "占用", 80),
            ("images", "图", 60),
        ):
            self.tree.heading(key, text=label)
            self.tree.column(key, width=column_width, anchor="center")
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Treeview", background=PANEL, fieldbackground=PANEL,
            foreground=TEXT, rowheight=24, borderwidth=0,
        )
        style.configure("Treeview.Heading", background="#17222e", foreground=TEXT)
        self.tree.tag_configure("ok", foreground="#9fd8b4")
        self.tree.tag_configure("bad", foreground="#ef9a9a")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._preview())
        self.tree.bind("<Control-a>", self._select_all)
        self.tree.bind("<Delete>", lambda _event: self.delete_selected())

        side = tk.Frame(body, bg=BG, width=360)
        side.pack(side="right", fill="y", padx=(10, 0))
        self.preview = tk.Label(side, bg=PANEL, fg=MUTED, width=48, height=16,
                                text="选一条记录\n看网格 / 云图")
        self.preview.pack(fill="both", expand=True)
        self.detail = tk.Label(side, bg=BG, fg=MUTED, justify="left",
                               anchor="w", font=("Microsoft YaHei UI", 8))
        self.detail.pack(fill="x", pady=6)

        master.update_idletasks()
        self.update_idletasks()
        self.minsize(960, 560)
        parent_x = master.winfo_rootx()
        parent_y = master.winfo_rooty()
        parent_width = master.winfo_width()
        parent_height = master.winfo_height()
        if parent_width <= 1 or parent_height <= 1:
            # The standalone launcher deliberately keeps its root withdrawn,
            # so centre on the screen instead of using the root's 1x1 state.
            parent_x, parent_y = 0, 0
            parent_width = master.winfo_screenwidth()
            parent_height = master.winfo_screenheight()
        self.geometry(
            centered_geometry(
                self.WINDOW_WIDTH,
                self.WINDOW_HEIGHT,
                parent_x,
                parent_y,
                parent_width,
                parent_height,
            )
        )
        self.attributes("-topmost", True)
        self.deiconify()
        self.lift()
        self.after_idle(self.focus_force)
        self.after(20, self.refresh)
        self.after(350, lambda: self.attributes("-topmost", False))
        self.bind("<Escape>", lambda _event: self.destroy())

    def _toolbar_button(self, parent, text, command):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=PANEL,
            fg=TEXT,
            activebackground="#1b2735",
            activeforeground=TEXT,
            relief="flat",
            padx=10,
            pady=3,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9),
        )

    def refresh(self, *, wait: bool = False) -> None:
        """Refresh without blocking Tk's event loop.

        Directory-size calculation walks every archived run. On a long project
        history that can take seconds, so the UI-thread path only starts a
        worker and polls a queue. ``wait=True`` exists for deterministic tests
        and non-interactive callers.
        """
        if wait:
            self.runs = scan_runs(self.roots)
            self._apply_runs()
            return
        if self._scan_active:
            return
        self._scan_active = True
        self._scan_generation += 1
        generation = self._scan_generation
        self.count.configure(text="正在读取历史归档…")
        self.refresh_button.configure(state="disabled")

        def worker() -> None:
            try:
                runs = scan_runs(self.roots)
                self._scan_queue.put((generation, runs, None))
            except Exception as error:  # noqa: BLE001
                self._scan_queue.put((generation, [], str(error)))

        threading.Thread(target=worker, daemon=True).start()
        self._scan_poll_job = self.after(60, self._poll_scan)

    def _poll_scan(self) -> None:
        self._scan_poll_job = None
        try:
            generation, runs, error = self._scan_queue.get_nowait()
        except queue.Empty:
            if self.winfo_exists():
                self._scan_poll_job = self.after(60, self._poll_scan)
            return
        if generation != self._scan_generation:
            if self.winfo_exists():
                self._scan_poll_job = self.after(60, self._poll_scan)
            return
        self._scan_active = False
        self.refresh_button.configure(state="normal")
        if error:
            self.runs = []
            self.count.configure(text="历史读取失败")
            self.detail.configure(text=error)
            return
        self.runs = runs
        self._apply_runs()

    def _apply_runs(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for index, run in enumerate(self.runs):
            status = run.status
            cells = status.get("cells")
            thrust = (
                status.get("thrust_N")
                if isinstance(status.get("thrust_N"), (int, float))
                else status.get("thrust_n")
            )
            raw_state = str(status.get("state", "?"))
            state = STATE_LABELS.get(raw_state, raw_state)
            mode_value = str(status.get("mode", ""))
            shape = {
                "vertical_teaching": "VAWT 教学",
                "vertical_real": "VAWT 真实",
                "vertical_alm": "VAWT 致动线",
            }.get(
                mode_value,
                str(status.get("shape") or mode_value or "-"),
            )
            self.tree.insert(
                "", "end", iid=str(index),
                values=(
                    run.time_text,
                    shape,
                    f"{cells:,}" if isinstance(cells, int) else "-",
                    f"{thrust / 1000:.0f}" if isinstance(thrust, (int, float)) else "-",
                    state,
                    run.size_text,
                    len(run.images),
                ),
                tags=("ok" if raw_state == "succeeded" else "bad",),
            )
        self.count.configure(text=f"{len(self.runs)} 条")
        self.delete_all_button.configure(
            state="normal" if self.runs else "disabled"
        )
        if self.runs:
            self.tree.selection_set("0")

    def _selected_runs(self) -> list[Run]:
        return [
            self.runs[int(item)]
            for item in self.tree.selection()
            if item.isdigit() and int(item) < len(self.runs)
        ]

    def _select_all(self, _event=None) -> str:
        self.tree.selection_set(self.tree.get_children())
        return "break"

    def _current(self) -> Run | None:
        selected = self._selected_runs()
        if not selected:
            return None
        return selected[0]

    def _preview(self) -> None:
        run = self._current()
        if run is None:
            return
        status = run.status
        mode = str(status.get("mode", ""))
        if mode in {"vertical_teaching", "vertical_real", "vertical_alm"}:
            thrust = (
                status.get("thrust_N")
                if isinstance(status.get("thrust_N"), (int, float))
                else status.get("thrust_n", 0)
            )
            lateral = (
                status.get("lateral_force_N")
                if isinstance(status.get("lateral_force_N"), (int, float))
                else status.get("lateral_force_n", 0)
            )
            power = (
                status.get("power_W")
                if isinstance(status.get("power_W"), (int, float))
                else status.get("power_w", 0)
            )
            detail_text = (
                f"{run.path}\n"
                f"单元 {status.get('cells', '-')} · "
                f"{status.get('quality', '-')}\n"
                f"推力 {float(thrust) / 1000:.1f} kN · "
                f"侧向力 {float(lateral) / 1000:.1f} kN\n"
                f"功率 {float(power) / 1e6:.3f} MW · "
                f"Cp {float(status.get('cp', 0)):.3f} · "
                f"CT {float(status.get('ct', 0)):.3f} · "
                f"用时 {status.get('seconds', '-')} s"
            )
            coupling = status.get("coupling")
            if isinstance(coupling, dict):
                mapping = coupling.get("field_mapping", {})
                if isinstance(mapping, dict):
                    detail_text += (
                        f"\nALM→RANS · 粗 {coupling.get('coarse_target_cells', '-')}"
                        f" → 细 {coupling.get('fine_target_cells', '-')} · "
                        f"映射均值误差 "
                        f"{100.0 * float(mapping.get('relative_mean_error', 0.0)):.3f}%"
                    )
        else:
            detail_text = (
                f"{run.path}\n"
                f"单元 {status.get('cells', '-')} · {status.get('quality', '-')}\n"
                f"推力 {status.get('thrust_N', 0) / 1000:.0f} kN · "
                f"y+ {status.get('yplus_audit_verdict', '未审查')} · "
                f"用时 {status.get('seconds', '-')} s"
            )
        self.detail.configure(text=detail_text)
        reason = self._deletion_block_reason(run)
        self.delete_button.configure(
            state="disabled" if reason else "normal",
            cursor="" if reason else "hand2",
        )
        if reason:
            self.detail.configure(
                text=self.detail.cget("text") + f"\n只读：{reason}"
            )
        image = (
            run.images.get("wake")
            or run.images.get("vawt_wake")
            or run.images.get("blade_wall_yplus")
            or run.images.get("mesh")
            or run.images.get("blade_wall_mesh")
        )
        if image is None:
            self.preview.configure(image="", text="没有图片")
            self._photo = None
            return
        try:
            from PIL import Image, ImageTk

            pil = Image.open(image)
            pil.thumbnail((340, 300))
            self._photo = ImageTk.PhotoImage(pil)
            self.preview.configure(image=self._photo, text="")
        except Exception:
            self.preview.configure(image="", text=f"无法预览\n{image.name}")
            self._photo = None

    def open_selected(self) -> None:
        run = self._current()
        if run is None:
            return
        try:
            os.startfile(str(run.path))  # noqa: S606 - Windows-only desktop app
        except OSError as error:
            messagebox.showerror("打开失败", str(error), parent=self)

    def delete_selected(self) -> None:
        runs = self._selected_runs()
        if not runs:
            return
        self._delete_runs(runs, "选中的历史结果")

    def delete_all(self) -> None:
        if not self.runs:
            return
        self._delete_runs(self.runs, "全部历史结果")

    def _delete_runs(self, runs: list[Run], label: str) -> None:
        allowed: list[Run] = []
        blocked: list[str] = []
        for run in runs:
            reason = self._deletion_block_reason(run)
            if reason:
                blocked.append(f"{run.path}: {reason}")
            else:
                allowed.append(run)
        if not allowed:
            messagebox.showwarning(
                "拒绝删除",
                "\n".join(blocked[:8]) or "没有可删除的归档结果",
                parent=self,
            )
            return
        if not messagebox.askyesno(
            "删除结果",
            f"将删除 {len(allowed)} 个{label}目录。\n"
            "只删除 results 归档，不会触碰活动算例。\n\n"
            "这一步不可恢复。",
            parent=self,
        ):
            return
        failed = list(blocked)
        for run in allowed:
            root = run.path.resolve()
            if not any(root.is_relative_to(base.resolve()) for base in self.roots):
                failed.append(f"{root}: 目标不在历史归档目录内")
                continue
            try:
                shutil.rmtree(root)
            except OSError as error:
                failed.append(f"{root}: {error}")
        self.refresh()
        if failed:
            messagebox.showwarning(
                "部分删除失败",
                "\n".join(failed[:8]),
                parent=self,
            )

    def _deletion_block_reason(self, run: Run) -> str:
        reason = deletion_block_reason(run.path)
        if reason:
            return reason
        resolved = run.path.resolve()
        for protected in self.protected_roots:
            if resolved.is_relative_to(protected):
                return "该目录属于当前活动算例，不能从历史窗口删除"
        return ""
