"""Atomic files and locks shared by UI, supervisor and solver workers."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


_LOCK_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _thread_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCK_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def locked_file(
    path: str | Path,
    *,
    timeout_seconds: float = 30.0,
) -> Iterator[None]:
    """Hold a thread and process lock for one read-modify-write transaction.

    Windows uses ``msvcrt`` byte-range locking; POSIX uses ``flock``. The
    companion lock file is deliberately separate from the JSON target so the
    target can always be replaced atomically.
    """
    target = Path(path).resolve()
    lock_path = target.with_name(f"{target.name}.lock")
    thread_lock = _thread_lock(lock_path)
    with thread_lock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as stream:
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            deadline = time.monotonic() + max(0.1, float(timeout_seconds))
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(
                            stream.fileno(),
                            fcntl.LOCK_EX | fcntl.LOCK_NB,
                        )
                    break
                except OSError as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out waiting for file lock: {lock_path}"
                        ) from error
                    time.sleep(0.02)
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _write_text_unlocked(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}."
        f"{time.time_ns()}.tmp"
    )
    try:
        temporary.write_text(text, encoding="utf-8")
        for attempt in range(30):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 29:
                    raise
                time.sleep(0.03)
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def write_text_atomic(
    path: str | Path,
    text: str,
    *,
    lock: bool = True,
) -> None:
    """Publish a complete text file, optionally under its transaction lock."""
    target = Path(path)
    if lock:
        with locked_file(target):
            _write_text_unlocked(target, text)
    else:
        _write_text_unlocked(target, text)


def write_json_atomic(
    path: str | Path,
    payload: dict[str, Any],
    *,
    lock: bool = True,
    indent: int | None = 2,
) -> None:
    write_text_atomic(
        path,
        json.dumps(payload, ensure_ascii=False, indent=indent),
        lock=lock,
    )
