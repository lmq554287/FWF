"""Cooperative pause/resume control shared by every solver mode."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .atomic_io import write_text_atomic


PAUSE_REQUEST = "pause.request"


class SolverPaused(RuntimeError):
    """The solver reached a safe checkpoint after a pause request."""


def pause_requested(case: str | Path) -> bool:
    case = Path(case)
    if (case / PAUSE_REQUEST).is_file():
        return True
    try:
        control = (case / "system" / "controlDict").read_text(encoding="utf-8")
    except OSError:
        return False
    return re.search(r"(?m)^stopAt\s+writeNow\s*;", control) is not None


def clear_pause_request(case: str | Path) -> None:
    try:
        (Path(case) / PAUSE_REQUEST).unlink()
    except OSError:
        pass


def _atomic_write(path: Path, text: str) -> None:
    write_text_atomic(path, text)


def _set_stop_at(path: Path, value: str) -> None:
    text = path.read_text(encoding="utf-8")
    text, count = re.subn(
        r"^stopAt\s+\w+;",
        f"stopAt {value};",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise RuntimeError("controlDict does not expose one stopAt entry")
    _atomic_write(path, text)


def request_pause(case: str | Path) -> None:
    case = Path(case).resolve()
    control = case / "system" / "controlDict"
    if not control.is_file():
        raise RuntimeError("pause requires an initialized controlDict")
    _atomic_write(
        case / PAUSE_REQUEST,
        json.dumps(
            {"requested_at_epoch": time.time(), "pid": os.getpid()},
            ensure_ascii=False,
        ),
    )
    _set_stop_at(control, "writeNow")


def restore_stop_at(case: str | Path, value: str = "endTime") -> None:
    control = Path(case) / "system" / "controlDict"
    if control.is_file():
        _set_stop_at(control, value)


def update_pause_status(case: str | Path) -> None:
    case = Path(case).resolve()
    path = case / "job_status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        status = {}
    if not isinstance(status, dict):
        status = {}
    status.update(
        {
            "state": "running",
            "stage": "暂停请求已接收，正在完成安全时间步并写盘",
            "pause_requested": True,
            "pause_requested_at_epoch": time.time(),
            "updated_at_epoch": time.time(),
        }
    )
    _atomic_write(path, json.dumps(status, ensure_ascii=False, indent=2))


def prepare_resume(case: str | Path) -> None:
    case = Path(case).resolve()
    clear_pause_request(case)
    restore_stop_at(case, "endTime")
    path = case / "job_status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        status = {}
    if not isinstance(status, dict):
        status = {}
    status.update(
        {
            "state": "paused",
            "stage": "正在从最新时间步恢复",
            "resume_requested": True,
            "resume_requested_at_epoch": time.time(),
            "updated_at_epoch": time.time(),
        }
    )
    _atomic_write(path, json.dumps(status, ensure_ascii=False, indent=2))


def paused_status_fields(case: str | Path) -> dict[str, Any]:
    return {
        "pause_requested": False,
        "paused": True,
        "paused_at_epoch": time.time(),
        "pause_marker": str((Path(case) / PAUSE_REQUEST).resolve()),
    }
