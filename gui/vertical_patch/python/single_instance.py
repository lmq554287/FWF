"""Lightweight Win32 single-instance and window-recovery helpers."""

from __future__ import annotations

import os
import time


WINDOW_TITLE = "Floating Wind Framework — Desktop"
MUTEX_NAME = "Local\\FloatingWindFrameworkDesktop"


def window_visible_fraction(
    rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
) -> float:
    """Fraction of a window rectangle that intersects the usable desktop."""
    left, top, right, bottom = rect
    work_left, work_top, work_right, work_bottom = work_area
    width = max(0, right - left)
    height = max(0, bottom - top)
    if width == 0 or height == 0:
        return 0.0
    overlap_w = max(0, min(right, work_right) - max(left, work_left))
    overlap_h = max(0, min(bottom, work_bottom) - max(top, work_top))
    return overlap_w * overlap_h / float(width * height)


def window_recovery_bounds(
    rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Return safe centred bounds when an existing window is unreachable."""
    left, top, right, bottom = rect
    work_left, work_top, work_right, work_bottom = work_area
    work_width = max(1, work_right - work_left)
    work_height = max(1, work_bottom - work_top)
    fallback_width = min(1280, work_width)
    fallback_height = min(834, work_height)
    width = min(work_width, max(fallback_width, right - left))
    height = min(work_height, max(fallback_height, bottom - top))
    needs_recovery = (
        width < 400
        or height < 300
        or window_visible_fraction(rect, work_area) < 0.15
    )
    if not needs_recovery:
        return None
    x = work_left + max(0, (work_width - width) // 2)
    y = work_top + max(0, (work_height - height) // 2)
    return x, y, x + width, y + height


def restore_existing_window(window: int) -> None:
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
        recovered = window_recovery_bounds(current, area)
        if recovered is not None:
            left, top, right, bottom = recovered
            swp_showwindow = 0x0040
            user32.SetWindowPos(
                hwnd,
                wintypes.HWND(-1),
                left,
                top,
                right - left,
                bottom - top,
                swp_showwindow,
            )
        else:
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


def close_single_instance(handle: int | None) -> None:
    """Release a mutex handle returned by ``acquire_single_instance``."""
    if os.name != "nt" or not handle:
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(wintypes.HANDLE(int(handle)))


def acquire_single_instance(
    *,
    mutex_name: str = MUTEX_NAME,
    window_title: str = WINDOW_TITLE,
    wait_seconds: float = 3.0,
):
    """Return a live mutex handle, or ``None`` if the UI is already running."""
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
            value = ctypes.cast(handle, ctypes.c_void_p).value
            if not value:
                kernel32.CloseHandle(handle)
                raise OSError("CreateMutexW returned a null handle")
            return int(value)

        kernel32.CloseHandle(handle)
        window = user32.FindWindowW(None, window_title)
        if window:
            restore_existing_window(int(window))
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.05)
