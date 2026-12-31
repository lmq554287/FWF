"""OpenFOAM job lifecycle, kept outside the UI state machine.

The UI starts a job and then only reads events from ``JobManager.events``.
It never waits on OpenFOAM or ParaView, and cancelling a job is a request to
this manager rather than something the widget layer has to orchestrate.
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .atomic_io import locked_file, write_json_atomic
from .native_core import native
from .openfoam_adapter import hidden_process_options


PROCESS_EXIT_GRACE_SECONDS = 10.0
WATCHDOG_EXIT_GRACE_SECONDS = 60.0


@dataclass(frozen=True)
class JobEvent:
    kind: str  # progress | done | paused | error | cancelled
    key: str
    payload: dict[str, Any] = field(default_factory=dict)
    job_id: str = ""


def _terminate_process_tree(process: Any) -> None:
    if process is None:
        return
    poll = getattr(process, "poll", None)
    if callable(poll):
        try:
            if poll() is not None:
                return
        except Exception:  # noqa: BLE001
            pass
    terminate_tree = getattr(process, "terminate_tree", None)
    if callable(terminate_tree):
        try:
            terminate_tree()
        except Exception:  # noqa: BLE001
            pass
        return
    pid = getattr(process, "pid", None)
    if os.name == "nt" and pid:
        creationflags, startupinfo = hidden_process_options()
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            startupinfo=startupinfo,
            check=False,
        )
        return
    terminate = getattr(process, "terminate", None)
    if callable(terminate):
        try:
            terminate()
        except Exception:  # noqa: BLE001
            pass


def _write_terminal_status(
    case_dir: Path,
    state: str,
    stage: str,
    *,
    error: str = "",
) -> None:
    target = case_dir / "job_status.json"
    with locked_file(target):
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload.update(
            {
                "state": state,
                "stage": stage,
                "finished_at": time.time(),
            }
        )
        if error:
            payload["error"] = error
        write_json_atomic(target, payload, lock=False)


class NativeWorkerProcess:
    """Process-compatible adapter backed by the C++ supervisor."""

    def __init__(self, command: list[str], cwd: Path) -> None:
        self._supervisor = native().supervisor(1)
        self._returncode: int | None = None
        self._closed = False
        self._poll_lock = threading.Lock()
        self._supervisor.submit("worker", command, cwd)

    def poll(self) -> int | None:
        with self._poll_lock:
            if self._returncode is not None:
                return self._returncode
            for event in self._supervisor.poll():
                self._returncode = int(event["returncode"])
                return self._returncode
            return None

    def terminate_tree(self) -> None:
        with self._poll_lock:
            if self._returncode is None:
                try:
                    self._supervisor.cancel("worker")
                    self._returncode = 130
                except Exception:
                    pass
        self.close()

    def close(self) -> None:
        with self._poll_lock:
            if not self._closed:
                self._supervisor.close()
                self._closed = True


class JobManager:
    def __init__(
        self,
        python_executable: str,
        cwd: Path,
        poll_seconds: float = 0.4,
    ) -> None:
        self.python_executable = python_executable
        self.cwd = Path(cwd)
        self.poll_seconds = poll_seconds
        self.events: queue.Queue[JobEvent] = queue.Queue()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _key(key: str | Path) -> str:
        return str(Path(key).resolve())

    @staticmethod
    def _job_active(job: dict[str, Any]) -> bool:
        for name in ("process", "watchdog"):
            process = job.get(name)
            if process is None:
                continue
            try:
                if process.poll() is None:
                    return True
            except Exception:  # noqa: BLE001
                pass
        observer = job.get("observer")
        try:
            return bool(observer is not None and observer.is_alive())
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _assign_job_id(case_dir: Path, job_id: str) -> None:
        for name in ("job_control.json", "job_status.json"):
            path = case_dir / name
            with locked_file(path):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                payload["job_id"] = job_id
                write_json_atomic(path, payload, lock=False)

    def running(self, key: str) -> bool:
        key = self._key(key)
        with self._lock:
            job = self._jobs.get(key)
            if job is None:
                return False
            if self._job_active(job):
                return True
            self._jobs.pop(key, None)
            return False

    def busy_key(self) -> tuple[str, str] | None:
        with self._lock:
            for key in list(self._jobs):
                job = self._jobs[key]
                if self._job_active(job):
                    return key, str(job.get("mode", "cloud"))
                self._jobs.pop(key, None)
            return None

    def start(
        self,
        key: str,
        mode: str,
        case_dir: Path,
        extra_args: list[str] | None = None,
    ) -> bool:
        case_dir = Path(case_dir).resolve()
        command = [
            self.python_executable,
            "-m",
            "tools.overnight_supervisor",
            "--case",
            str(case_dir),
            "--mode",
            mode,
            "--max-attempts",
            "4",
        ]
        for argument in extra_args or []:
            command.extend(["--worker-arg", argument])
        key = self._key(case_dir)
        with self._lock:
            existing = self._jobs.get(key)
            if existing is not None:
                if self._job_active(existing):
                    return False
                self._jobs.pop(key, None)
            job_id = uuid.uuid4().hex
            self._assign_job_id(case_dir, job_id)
            try:
                process = NativeWorkerProcess(command, self.cwd)
            except OSError as error:
                self.events.put(
                    JobEvent(
                        "error",
                        str(case_dir),
                        {"error": str(error)},
                        job_id=job_id,
                    )
                )
                return False
            except Exception as error:  # noqa: BLE001
                self.events.put(
                    JobEvent(
                        "error",
                        str(case_dir),
                        {"error": str(error)},
                        job_id=job_id,
                    )
                )
                return False
            self._jobs[key] = {
                "mode": mode,
                "job_id": job_id,
                "process": process,
                "watchdog": None,
                "cancelled": False,
                "cancel_event": threading.Event(),
                "observer": None,
            }
            job = self._jobs[key]
            # Keep the lane lock until every helper belongs to the job. This
            # closes the start/cancel race that could otherwise orphan a
            # watchdog started after cancellation had already removed the job.
            if mode == "vof":
                creationflags, startupinfo = hidden_process_options()
                try:
                    job["watchdog"] = subprocess.Popen(
                        [
                            self.python_executable,
                            "-m",
                            "tools.watch_coupled_completion",
                            "--case",
                            str(case_dir),
                        ],
                        cwd=self.cwd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creationflags,
                        startupinfo=startupinfo,
                        close_fds=True,
                    )
                except OSError:
                    # Delivery auditing is optional; failure to launch its
                    # helper must not invalidate the running solver.
                    job["watchdog"] = None
            observer = threading.Thread(
                target=self._watch,
                args=(str(case_dir), mode, process, time.time(), job, job_id),
                daemon=True,
            )
            job["observer"] = observer
            observer.start()
        return True

    def cancel(self, key: str) -> None:
        key = self._key(key)
        with self._lock:
            job = self._jobs.pop(key, None)
            if job is not None:
                job["cancelled"] = True
                cancel_event = job.get("cancel_event")
                if cancel_event is not None:
                    cancel_event.set()
        if job is None:
            return
        case_dir = Path(key)
        if case_dir.is_dir():
            try:
                _write_terminal_status(
                    case_dir,
                    "cancelled",
                    "用户取消",
                )
            except OSError:
                pass
        watchdog = job.get("watchdog")
        _terminate_process_tree(watchdog)
        if watchdog is not None and hasattr(watchdog, "close"):
            try:
                watchdog.close()
            except OSError:
                pass
        _terminate_process_tree(job.get("process"))
        self.events.put(
            JobEvent(
                "cancelled",
                key,
                job_id=str(job.get("job_id", "")),
            )
        )

    def cleanup(self, key: str) -> None:
        """Reap the job tree and its generated helper files.

        Normal jobs exit on their own; this covers a solver that hung after
        its parent died and removes the one-off ParaView script, so repeated
        runs do not slowly accumulate processes or case clutter.
        """
        key = self._key(key)
        with self._lock:
            job = self._jobs.pop(key, None)
        if job is not None:
            process = job.get("process")
            watchdog = job.get("watchdog")
            _terminate_process_tree(watchdog)
            if watchdog is not None and hasattr(watchdog, "close"):
                try:
                    watchdog.close()
                except OSError:
                    pass
            _terminate_process_tree(process)
            if process is not None and hasattr(process, "close"):
                process.close()
        helper = Path(key) / "postprocess_generated.py"
        try:
            helper.unlink()
        except OSError:
            pass

    def _watch(
        self,
        key: str,
        mode: str,
        process: subprocess.Popen,
        started_at: float,
        job: dict[str, Any],
        job_id: str = "",
    ) -> None:
        status_path = Path(key) / "job_status.json"
        last_stage = ""
        last_progress = -1.0
        while True:
            cancel_event = job.get("cancel_event")
            if job.get("cancelled") or (
                cancel_event is not None and cancel_event.is_set()
            ):
                return
            status: dict[str, Any] | None = None
            if status_path.exists():
                try:
                    status = json.loads(status_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    status = None
            if status is not None:
                stage = str(status.get("stage") or status.get("state") or "")
                progress = status.get("progress")
                changed = stage != last_stage
                if isinstance(progress, (int, float)):
                    changed = changed or abs(float(progress) - last_progress) >= 0.005
                if changed:
                    last_stage = stage
                    if isinstance(progress, (int, float)):
                        last_progress = float(progress)
                    self.events.put(
                        JobEvent(
                            "progress",
                            key,
                            {
                                "stage": stage,
                                "progress": progress,
                                **{
                                    field: status[field]
                                    for field in (
                                        "elapsed_seconds",
                                        "estimated_remaining_seconds",
                                        "eta_epoch",
                                        "forecast_expected_seconds",
                                        "forecast_upper_seconds",
                                    )
                                    if field in status
                                },
                            },
                            job_id=job_id,
                        )
                    )
                state = status.get("state")
                if state == "succeeded":
                    deadline = time.monotonic() + PROCESS_EXIT_GRACE_SECONDS
                    try:
                        returncode = process.poll()
                    except Exception as error:  # noqa: BLE001
                        self.events.put(
                            JobEvent(
                                "done",
                                key,
                                {
                                    **status,
                                    "process_exit_error": str(error),
                                },
                                job_id=job_id,
                            )
                        )
                        return
                    while returncode is None and time.monotonic() < deadline:
                        time.sleep(self.poll_seconds)
                        try:
                            returncode = process.poll()
                        except Exception as error:  # noqa: BLE001
                            self.events.put(
                                JobEvent(
                                    "done",
                                    key,
                                    {
                                        **status,
                                        "process_exit_error": str(error),
                                    },
                                    job_id=job_id,
                                )
                            )
                            return
                    watchdog = job.get("watchdog")
                    watchdog_returncode = None
                    if watchdog is not None:
                        watchdog_deadline = (
                            time.monotonic() + WATCHDOG_EXIT_GRACE_SECONDS
                        )
                        try:
                            watchdog_returncode = watchdog.poll()
                            while (
                                watchdog_returncode is None
                                and time.monotonic() < watchdog_deadline
                            ):
                                time.sleep(min(0.25, self.poll_seconds))
                                watchdog_returncode = watchdog.poll()
                        except Exception:  # noqa: BLE001
                            watchdog_returncode = None
                    self.events.put(
                        JobEvent(
                            "done",
                            key,
                            {
                                **status,
                                "process_exit_code": returncode,
                                "process_still_running": returncode is None,
                                "watchdog_exit_code": watchdog_returncode,
                                "watchdog_still_running": (
                                    watchdog is not None
                                    and watchdog_returncode is None
                                ),
                            },
                            job_id=job_id,
                        )
                    )
                    return
                if state == "paused":
                    self.events.put(
                        JobEvent("paused", key, status, job_id=job_id)
                    )
                    return
                if state == "failed":
                    self.events.put(
                        JobEvent("error", key, status, job_id=job_id)
                    )
                    return
                if state == "cancelled":
                    self.events.put(
                        JobEvent("cancelled", key, job_id=job_id)
                    )
                    return
            try:
                process_exited = process.poll() is not None
            except Exception as error:  # noqa: BLE001
                self.events.put(
                    JobEvent(
                        "error",
                        key,
                        {
                            "error": f"无法读取后台进程状态：{error}",
                        },
                        job_id=job_id,
                    )
                )
                return
            if process_exited:
                # An image is not a completion record. A solver can exit after
                # rendering an intermediate time, and promoting that to
                # "succeeded" would present an unfinished run as physical data.
                if status is None:
                    self.events.put(
                        JobEvent(
                            "error",
                            key,
                            {"error": "后台进程退出但没有写状态文件"},
                            job_id=job_id,
                        )
                    )
                elif status.get("state") == "running":
                    error = (
                        "后台求解进程在未完成时退出；已有图片不能"
                        "作为完成结果。请从保存时刻继续计算。"
                    )
                    try:
                        _write_terminal_status(
                            Path(key),
                            "failed",
                            "后台进程异常退出",
                            error=error,
                        )
                    except OSError:
                        pass
                    self.events.put(
                        JobEvent(
                            "error",
                            key,
                            {
                                **status,
                                "error": error,
                            },
                            job_id=job_id,
                        )
                    )
                else:
                    self.events.put(
                        JobEvent(
                            "error",
                            key,
                            {
                                **status,
                                "error": "后台进程退出但任务状态未知，未标记完成",
                            },
                            job_id=job_id,
                        )
                    )
                return
            time.sleep(self.poll_seconds)


def is_pid_alive(pid: int) -> bool:
    """Check a PID without touching it.

    ``os.kill(pid, 0)`` is not usable here: on Windows Python implements it
    with TerminateProcess, so a "liveness probe" would kill the job.
    """
    if pid <= 0:
        return False
    if os.name != "nt":
        return True
    synchronize = 0x00100000
    wait_timeout = 0x00000102
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
    finally:
        kernel32.CloseHandle(handle)


def case_has_live_job(case_dir: Path) -> bool:
    """True when another process is still writing this case."""
    try:
        status = json.loads(
            (Path(case_dir) / "job_status.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    if not isinstance(status, dict):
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
        pid = int(status.get("pid", 0))
    except (TypeError, ValueError):
        pid = 0
    if pid > 0 and is_pid_alive(pid):
        return True
    if state in {"running", "interrupted", "retrying"}:
        try:
            _write_terminal_status(
                Path(case_dir),
                "failed",
                "上次后台进程已异常退出",
                error=(
                    "worker 与 supervisor 均已退出，未留下可继续使用的活动"
                    "任务；旧图片不会被当作完成结果。"
                ),
            )
        except OSError:
            pass
    return False


def active_jobs(cases_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Return every live background job, including jobs owned by an old UI."""
    active: list[tuple[Path, dict[str, Any]]] = []
    for status_path in Path(cases_root).glob("*/job_status.json"):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(status, dict):
            continue
        if status.get("state") not in {"running", "interrupted", "retrying"}:
            continue
        case = status_path.parent
        if case_has_live_job(case):
            active.append((case.resolve(), status))
    active.sort(
        key=lambda item: float(item[1].get("started_at_epoch", 0.0) or 0.0),
        reverse=True,
    )
    return active


def paused_jobs(cases_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Return paused jobs that can resume from their latest checkpoint."""
    paused: list[tuple[Path, dict[str, Any]]] = []
    for status_path in Path(cases_root).glob("*/job_status.json"):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(status, dict) and status.get("state") == "paused":
            paused.append((status_path.parent.resolve(), status))
    paused.sort(
        key=lambda item: float(item[1].get("paused_at_epoch", 0.0) or 0.0),
        reverse=True,
    )
    return paused


def cancel_active_job(case_dir: Path, status: dict[str, Any]) -> None:
    """Cancel a live supervised job that is not owned by this UI process."""
    case = Path(case_dir).resolve()
    try:
        supervisor_pid = int(status.get("supervisor_pid", 0) or 0)
    except (TypeError, ValueError):
        supervisor_pid = 0
    try:
        worker_pid = int(status.get("pid", 0) or 0)
    except (TypeError, ValueError):
        worker_pid = 0
    pid = supervisor_pid if supervisor_pid > 0 else worker_pid
    if pid > 0 and is_pid_alive(pid):
        if os.name == "nt":
            creationflags, startupinfo = hidden_process_options()
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                startupinfo=startupinfo,
                check=False,
            )
        else:
            try:
                os.kill(pid, 15)
            except OSError:
                pass
    _write_terminal_status(
        case,
        "cancelled",
        "用户取消",
    )
