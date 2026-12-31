"""Safety rules for historical result deletion.

Active OpenFOAM cases are live inputs, not history artifacts. This module is
the single policy point used by every history UI.
"""

from __future__ import annotations

import json
from pathlib import Path

from .job_runner import is_pid_alive


def is_active_case_path(path: str | Path) -> bool:
    resolved = Path(path).resolve()
    return any(part.casefold() == "openfoam_cases" for part in resolved.parts)


def _case_status_is_running(path: Path) -> bool:
    for parent in (path, *path.parents):
        status_path = parent / "job_status.json"
        if not status_path.is_file():
            continue
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        state = str(status.get("state", ""))
        try:
            supervisor_pid = int(status.get("supervisor_pid", 0) or 0)
        except (TypeError, ValueError):
            supervisor_pid = 0
        if (
            state in {"running", "interrupted", "retrying"}
            and supervisor_pid > 0
            and is_pid_alive(supervisor_pid)
        ):
            return True
        if state != "running":
            return False
        try:
            return is_pid_alive(int(status.get("pid", 0) or 0))
        except (TypeError, ValueError):
            return False
    return False


def deletion_block_reason(path: str | Path) -> str:
    """Return a user-facing reason when ``path`` must not be deleted."""
    if is_active_case_path(path):
        return "活动 openfoam_cases 算例目录只读，不能从历史窗口删除"
    if _case_status_is_running(Path(path).resolve()):
        return "该算例仍在运行，不能删除"
    return ""
