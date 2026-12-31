"""Memory budgeting for OpenFOAM jobs.

The UI process is small; the solver fields dominate.  A steady
incompressible k-omega SST run needs roughly 1.5 KB per cell (U, p, k, omega,
nut, phi plus the matrix coefficients), and the case adds a fixed overhead.
The gate is deliberately conservative: refusing a job is cheaper than letting
Windows kill it midway.
"""

from __future__ import annotations

import ctypes
import os

BYTES_PER_CELL = 1536
JOB_BASE_BYTES = 900 * 1024 * 1024
SAFETY_FRACTION = 0.80


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def available_bytes() -> int:
    if os.name != "nt":
        try:
            for line in open("/proc/meminfo", encoding="ascii"):
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except (OSError, IndexError, ValueError):
            return 0
        return 0
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0
    return int(status.ullAvailPhys)


def estimate_bytes(cells: int) -> int:
    return JOB_BASE_BYTES + max(1, int(cells)) * BYTES_PER_CELL


def check(cells: int) -> tuple[bool, int, int]:
    """Return (allowed, estimate, available)."""
    estimate = estimate_bytes(cells)
    available = available_bytes()
    if available <= 0:
        return True, estimate, available
    return estimate <= available * SAFETY_FRACTION, estimate, available


def gb(value: int) -> str:
    return f"{value / (1024 ** 3):.2f} GB"
