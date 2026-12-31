"""Thread-safe command messages and strict result-artifact routing."""

from __future__ import annotations

import hashlib
import json
import queue
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .native_core import NativeCoreError, native
from .run_contract import vof_run_key_matches


UI_ACTIONS = frozenset(
    {
        "set_axis",
        "set_group",
        "set_mode",
        "set_vertical_mode",
        "run",
        "pause_job",
        "resume_job",
        "view_mesh",
        "view_cloud",
        "view_result",
    }
)

UI_LANE_CONTROL = "control"
UI_LANE_HORIZONTAL = "horizontal"
UI_LANE_VERTICAL = "vertical"
UI_LANES = (
    UI_LANE_CONTROL,
    UI_LANE_HORIZONTAL,
    UI_LANE_VERTICAL,
)


def centered_geometry(
    width: int,
    height: int,
    parent_x: int,
    parent_y: int,
    parent_width: int,
    parent_height: int,
) -> str:
    """Return a DPI-safe geometry string centred over a parent window."""
    width = max(1, int(width))
    height = max(1, int(height))
    x = max(0, int(parent_x) + (max(0, int(parent_width)) - width) // 2)
    y = max(0, int(parent_y) + (max(0, int(parent_height)) - height) // 2)
    return f"{width}x{height}+{x}+{y}"


def job_progress_text(
    stage: str,
    progress: object,
    estimated_remaining_seconds: object = None,
) -> str:
    """Render workflow and physical-solver progress as separate quantities."""
    label = stage or "后台处理中"
    if not isinstance(progress, (int, float)):
        return f"当前阶段：{label}"
    overall = max(0.0, min(1.0, float(progress))) * 100.0
    solver_match = re.search(
        r"VOF 求解\s*([0-9.eE+-]+)\s*/\s*([0-9.eE+-]+)\s*s",
        label,
    )
    if solver_match:
        current = float(solver_match.group(1))
        end = float(solver_match.group(2))
        if end > 0.0:
            solved = max(0.0, min(1.0, current / end)) * 100.0
            text = (
                f"当前阶段：{label} · 总流程 {overall:.0f}%"
                f" · 求解 {solved:.0f}%"
            )
        else:
            text = f"当前阶段：{label} · 总流程 {overall:.0f}%"
    else:
        text = f"当前阶段：{label} · 总流程 {overall:.0f}%"
    if isinstance(estimated_remaining_seconds, (int, float)):
        from .runtime_forecast import format_duration

        text += f" · 预计还需 {format_duration(float(estimated_remaining_seconds))}"
    return text


@dataclass(frozen=True)
class UiCommand:
    action: str
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.action not in UI_ACTIONS:
            raise ValueError(f"unknown UI action: {self.action}")


class UiCommandQueue:
    """Small command queue where the newest user intent wins when saturated."""

    def __init__(self, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._queue: queue.Queue[UiCommand] = queue.Queue(maxsize=capacity)
        self._lock = threading.Lock()
        self.dropped = 0

    def post(self, action: str, **payload: Any) -> UiCommand:
        command = UiCommand(action, dict(payload))
        with self._lock:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
            self._queue.put_nowait(command)
        return command

    def drain(self, limit: int = 8) -> list[UiCommand]:
        commands: list[UiCommand] = []
        for _ in range(max(0, int(limit))):
            try:
                commands.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return commands

    def qsize(self) -> int:
        return self._queue.qsize()


class UiCommandBus:
    """Independent UI lanes drained fairly on the single Tk thread.

    Producers can enqueue horizontal and vertical intents concurrently, while
    the UI consumer still mutates widgets on its owning thread. A saturated
    lane cannot evict commands from the other turbine axis.
    """

    def __init__(self, capacity: int = 8) -> None:
        self._queues = {
            lane: UiCommandQueue(capacity=capacity) for lane in UI_LANES
        }
        self._cursor = 0
        self._lock = threading.Lock()

    @staticmethod
    def _check_lane(lane: str) -> str:
        if lane not in UI_LANES:
            raise ValueError(f"unknown UI lane: {lane}")
        return lane

    def post(
        self,
        action: str,
        *,
        lane: str = UI_LANE_CONTROL,
        **payload: Any,
    ) -> tuple[str, UiCommand]:
        lane = self._check_lane(lane)
        return lane, self._queues[lane].post(action, **payload)

    def drain(self, limit: int = 8) -> list[tuple[str, UiCommand]]:
        commands: list[tuple[str, UiCommand]] = []
        if limit <= 0:
            return commands
        with self._lock:
            start = self._cursor
        lane_count = len(UI_LANES)
        for index in range(max(0, int(limit))):
            lane = UI_LANES[(start + index) % lane_count]
            drained = self._queues[lane].drain(limit=1)
            if drained:
                commands.append((lane, drained[0]))
        with self._lock:
            self._cursor = (start + max(1, len(commands))) % lane_count
        return commands

    def qsize(self, lane: str | None = None) -> int:
        if lane is not None:
            return self._queues[self._check_lane(lane)].qsize()
        return sum(item.qsize() for item in self._queues.values())


_VOF_CLOUD_NAMES = frozenset({"vof_wake.png", "vof_overview.png"})
_VOF_MESH_NAMES = frozenset({"vof_mesh.png"})
_SINGLE_CLOUD_NAMES = frozenset({"cloud_Umag.png"})
_SINGLE_MESH_NAMES = frozenset({"mesh_preview.png"})
_BLADE_WALL_MESH_NAMES = frozenset(
    {"blade_wall_mesh.png", "blade_yplus_histogram.png"}
)
_BLADE_WALL_RESULT_NAMES = frozenset(
    {
        "blade_wall_pressure.png",
        "blade_yplus_span.png",
        "blade_cp_diagnostic.png",
    }
)
_BLADE_AUDIT_ARTIFACTS = {
    "yplus_histogram_image": "blade_yplus_histogram.png",
    "yplus_span_image": "blade_yplus_span.png",
    "cp_image": "blade_cp_diagnostic.png",
}


def _status_image(status: dict[str, Any], key: str) -> Path | None:
    raw = status.get(key)
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    return path if path.is_file() else None


def case_run_key(case_dir: Path, status: dict[str, Any] | None = None) -> str:
    """Return the canonical run identity from status, falling back to its file."""
    if isinstance(status, dict):
        actual = str(status.get("run_key") or "").strip()
        if actual:
            return actual
    try:
        return (case_dir / "run_key.txt").read_text(
            encoding="utf-8"
        ).strip()
    except OSError:
        return ""


def status_matches_run_key(
    case_dir: Path,
    status: dict[str, Any],
    expected_run_key: str | None,
    modes: tuple[str, ...] | None = None,
) -> bool:
    """Require a completed result from the requested branch and run key."""
    if status.get("state") != "succeeded":
        return False
    mode = str(status.get("mode", ""))
    if modes is not None and mode not in modes:
        return False
    if not expected_run_key:
        return True
    actual = case_run_key(case_dir, status)
    if mode == "vof":
        return vof_run_key_matches(actual, expected_run_key)
    return actual == expected_run_key


def status_with_case_run_key(
    case_dir: Path,
    status: dict[str, Any],
) -> dict[str, Any]:
    """Keep the case-file run key in statuses emitted before it is embedded."""
    result = dict(status)
    actual = case_run_key(case_dir, result)
    if actual:
        result["run_key"] = actual
    return result


def _mesh_artifact_matches(
    case_dir: Path,
    image: Path,
    status: dict[str, Any],
) -> bool:
    manifest_path = case_dir / "mesh_artifact.json"
    try:
        manifest = native().mesh_artifact_load(case_dir)
    except (NativeCoreError, OSError, ValueError):
        manifest = None
    if manifest is None:
        if not manifest_path.is_file():
            return True
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(manifest, dict):
            return False
    expected_key = case_run_key(case_dir, status)
    if not expected_key or manifest.get("run_key") != expected_key:
        return False
    try:
        image_path = Path(str(manifest.get("image", ""))).resolve()
        if image_path != image.resolve():
            return False
        digest = native().sha256_file_content(image)
    except (NativeCoreError, OSError):
        return False
    return digest == manifest.get("image_sha256")


def resolve_blade_audit_artifact(
    status: dict[str, Any],
    case_dir: Path,
    artifact_key: str,
) -> Path | None:
    """Return a y+ artifact only when its manifest belongs to this run."""
    expected_name = _BLADE_AUDIT_ARTIFACTS.get(artifact_key)
    if (
        expected_name is None
        or status.get("state") != "succeeded"
        or status.get("yplus_audit_state") != "complete"
    ):
        return None
    image = _status_image(status, artifact_key)
    manifest_path = _status_image(status, "yplus_audit_manifest")
    if image is None or manifest_path is None:
        return None
    try:
        case_root = case_dir.resolve()
        if not image.resolve().is_relative_to(case_root):
            return None
        if not manifest_path.resolve().is_relative_to(case_root):
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    expected_key = case_run_key(case_dir, status)
    if not expected_key or manifest.get("run_key") != expected_key:
        return None
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    record = artifacts.get(expected_name)
    if not isinstance(record, dict):
        return None
    try:
        recorded = Path(str(record.get("path", ""))).resolve()
        if recorded != image.resolve():
            return None
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
    except OSError:
        return None
    return image if digest == record.get("sha256") else None


def blade_audit_summary(status: dict[str, Any]) -> str:
    """Compact, non-misleading wording for the blade near-wall audit."""
    verdict = str(status.get("yplus_audit_verdict") or "").strip()
    if status.get("yplus_audit_state") != "complete" or not verdict:
        return "y+ 审查未完成"
    median = status.get("yplus_median")
    p95 = status.get("yplus_p95")
    fraction = status.get("yplus_area_fraction_valid")
    try:
        return (
            f"{verdict} · 中位 {float(median):.0f} · P95 {float(p95):.0f}"
            f" · 合格面积 {100.0 * float(fraction):.1f}%"
        )
    except (TypeError, ValueError):
        return verdict


def resolve_live_mesh_preview(
    case_dir: Path,
    branch: str,
    expected_run_key: str,
) -> Path | None:
    """Return an already validated mesh image while its solver is still running."""
    try:
        state = json.loads(
            (case_dir / "mesh_state.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if (
        not isinstance(state, dict)
        or state.get("standard_checkmesh_ok") is not True
        or int(state.get("cells", 0) or 0) <= 0
        or not expected_run_key
    ):
        return None
    names = (
        ("vof_mesh_initial.png",)
        if branch == "vof"
        else ("mesh_preview.png",)
    )
    status = {"state": "running", "run_key": expected_run_key}
    for name in names:
        image = case_dir / name
        if image.is_file() and _mesh_artifact_matches(
            case_dir,
            image,
            status,
        ):
            return image
    return None


def resolve_view_artifact(
    intent: str,
    branch: str,
    status: dict[str, Any],
    case_dir: Path,
) -> Path | None:
    """Resolve exactly one view type; never fall back across artifact kinds."""
    if intent not in {"mesh", "cloud"}:
        raise ValueError(f"unsupported artifact intent: {intent}")
    if status.get("state") != "succeeded":
        return None

    mode = str(status.get("mode", ""))
    candidates: list[Path] = []
    allowed_names: frozenset[str]
    if branch == "vof":
        if mode != "vof":
            return None
        keys = ("mesh_image",) if intent == "mesh" else (
            "wake_image",
            "image",
        )
        allowed_names = (
            _VOF_MESH_NAMES if intent == "mesh" else _VOF_CLOUD_NAMES
        )
        candidates.extend(
            path
            for key in keys
            if (path := _status_image(status, key)) is not None
        )
    elif branch == "blade_wall":
        if mode != "blade_wall":
            return None
        keys = ("mesh_image",) if intent == "mesh" else (
            "image",
            "wake_image",
            "cp_image",
        )
        allowed_names = (
            _BLADE_WALL_MESH_NAMES
            if intent == "mesh"
            else _BLADE_WALL_RESULT_NAMES
        )
        candidates.extend(
            path
            for key in keys
            if (path := _status_image(status, key)) is not None
        )
    elif branch == "turbulent":
        if mode not in {"ogrid3d", "rans3d"}:
            return None
        key = "mesh_image" if intent == "mesh" else "image"
        path = _status_image(status, key)
        if path is not None:
            candidates.append(path)
        allowed_names = (
            _SINGLE_MESH_NAMES
            if intent == "mesh"
            else _SINGLE_CLOUD_NAMES
        )
    else:
        if mode not in {"mesh", "cloud"}:
            return None
        key = "mesh_image" if intent == "mesh" else "image"
        path = _status_image(status, key)
        if path is not None:
            candidates.append(path)
        allowed_names = (
            _SINGLE_MESH_NAMES
            if intent == "mesh"
            else _SINGLE_CLOUD_NAMES
        )

    if branch == "vof":
        local_names = (
            ("vof_mesh.png",)
            if intent == "mesh"
            else ("vof_wake.png", "vof_overview.png")
        )
    elif branch == "blade_wall":
        local_names = (
            ("blade_wall_mesh.png",)
            if intent == "mesh"
            else (
                "blade_wall_pressure.png",
                "blade_yplus_span.png",
                "blade_cp_diagnostic.png",
            )
        )
    else:
        local_names = (
            ("mesh_preview.png",)
            if intent == "mesh"
            else ("cloud_Umag.png",)
        )
    candidates.extend(
        path
        for name in local_names
        if (path := case_dir / name).is_file()
    )
    for path in candidates:
        if (
            path.name in allowed_names
            and (
                intent != "mesh"
                or branch == "blade_wall"
                or _mesh_artifact_matches(case_dir, path, status)
            )
        ):
            return path
    return None


def result_branch(mode: str) -> str:
    """Map a producer mode to the UI family that owns its result."""
    if mode == "vof":
        return "vof"
    if mode == "blade_wall":
        return "blade_wall"
    if mode in {"ogrid3d", "rans3d"}:
        return "turbulent"
    if mode == "vertical_teaching":
        return "vertical_teaching"
    if mode == "vertical_real":
        return "vertical_real"
    if mode == "vertical_alm":
        return "vertical_alm"
    if mode in {"mesh", "cloud", "rans2d"}:
        return "laminar"
    return ""


def resolve_existing_mesh_preview(
    case_dir: Path,
    *,
    expected: dict[str, Any] | None = None,
) -> Path | None:
    """Return a validated unsolved-mesh preview without treating it as a result."""
    image = case_dir / "vof_mesh_initial.png"
    try:
        state = json.loads(
            (case_dir / "mesh_state.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    if expected is not None:
        try:
            metadata = json.loads(
                (case_dir / "vof_input.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        if not isinstance(metadata, dict):
            return None
        for key in (
            "shape",
            "diameter",
            "draft",
            "mesh_level",
            "target_cells",
            "wind",
        ):
            if key not in expected:
                continue
            actual = metadata.get(key)
            wanted = expected[key]
            try:
                if isinstance(wanted, str):
                    matches = str(actual) == wanted
                else:
                    matches = abs(float(actual) - float(wanted)) <= 1e-6
            except (TypeError, ValueError):
                matches = False
            if not matches:
                return None
    if (
        state.get("standard_checkmesh_ok") is True
        and int(state.get("cells", 0) or 0) > 0
        and image.is_file()
    ):
        return image
    return None
