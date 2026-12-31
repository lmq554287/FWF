"""Thread-safe admission control for concurrent solver jobs."""

from __future__ import annotations

import threading
from collections.abc import Callable

from .memory import SAFETY_FRACTION, available_bytes, estimate_bytes


class ResourceAdmission:
    """Reserve coarse memory and job slots before a worker starts.

    This is intentionally process-local: the desktop is single-instance, and
    external CLI workers are protected by their per-case lock. Jobs on
    different QMH lanes may run concurrently only while both the memory budget
    and slot count remain available.
    """

    def __init__(
        self,
        *,
        max_jobs: int = 2,
        available_provider: Callable[[], int] = available_bytes,
    ) -> None:
        if max_jobs < 1:
            raise ValueError("max_jobs must be positive")
        self.max_jobs = int(max_jobs)
        self._available_provider = available_provider
        self._leases: dict[str, int] = {}
        self._lock = threading.Lock()

    def try_acquire(self, key: str, cells: int) -> bool:
        estimate = estimate_bytes(cells)
        with self._lock:
            if key in self._leases:
                return True
            if len(self._leases) >= self.max_jobs:
                return False
            available = int(self._available_provider())
            if available > 0 and (
                sum(self._leases.values()) + estimate
                > int(available * SAFETY_FRACTION)
            ):
                return False
            self._leases[key] = estimate
            return True

    def release(self, key: str) -> None:
        with self._lock:
            self._leases.pop(key, None)

    def leased(self) -> dict[str, int]:
        with self._lock:
            return dict(self._leases)

