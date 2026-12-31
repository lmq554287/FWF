"""Crash-reporting Windows bootstrap for the Tk desktop application."""

from __future__ import annotations

import faulthandler
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def default_log_path() -> Path:
    base = Path(
        os.environ.get("LOCALAPPDATA")
        or (Path.home() / "AppData" / "Local")
    )
    return base / "FloatingWindFramework" / "logs" / "desktop-startup.log"


def _rotate_log(path: Path, *, max_bytes: int = 1_000_000) -> None:
    try:
        if path.stat().st_size < max_bytes:
            return
    except OSError:
        return
    rotated = path.with_name(f"{path.name}.1")
    try:
        path.replace(rotated)
    except OSError:
        pass


def _show_startup_error(message: str) -> None:
    if os.name != "nt":
        print(message, file=sys.stderr)
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.MessageBoxW.argtypes = [
            wintypes.HWND,
            wintypes.LPCWSTR,
            wintypes.LPCWSTR,
            wintypes.UINT,
        ]
        user32.MessageBoxW.restype = ctypes.c_int
        user32.MessageBoxW(
            None,
            message,
            "Floating Wind Framework 启动失败",
            0x00000010,
        )
    except Exception:
        pass


def _create_boot_surface():
    """Create the visible startup surface before importing the heavy desktop."""
    from .single_instance import acquire_single_instance

    instance = acquire_single_instance()
    if instance is None:
        return None, None, None
    root = None
    try:
        import tkinter as tk

        from .startup_ui import StartupSplash

        try:
            from ctypes import windll

            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
        root = tk.Tk()
        root.withdraw()
        splash = StartupSplash(root, ROOT / "packaging" / "FWF.ico")
        splash.update_stage(0, "正在加载程序组件")
        return root, splash, instance
    except BaseException:
        if root is not None:
            root.destroy()
        from .single_instance import close_single_instance

        close_single_instance(instance)
        raise


def _launch_bootstrapped(log, *, surface_factory=None, desktop_loader=None) -> None:
    """Load the desktop only after its first startup frame is on screen."""
    factory = surface_factory or _create_boot_surface
    root, splash, instance = factory()
    if root is None:
        log.write(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"existing desktop instance detected pid={os.getpid()}\n"
        )
        log.flush()
        return
    log.write(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"startup surface visible pid={os.getpid()}\n"
    )
    log.flush()
    try:
        splash.update_stage(0, "启动界面已就绪，正在加载计算模块")
        if desktop_loader is None:
            from .desktop import main as desktop_main
        else:
            desktop_main = desktop_loader()
        log.write(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"desktop module loaded pid={os.getpid()}\n"
        )
        log.flush()
        desktop_main(
            root=root,
            splash=splash,
            single_instance=instance,
        )
    except BaseException:
        try:
            splash.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass
        raise


def launch(
    *,
    desktop_main: Callable[[], None] | None = None,
    log_path: Path | None = None,
    show_error: bool = True,
) -> int:
    """Run the desktop and persist any exception that would otherwise vanish."""
    path = Path(log_path) if log_path is not None else default_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _rotate_log(path)
    with path.open("a", encoding="utf-8") as log:
        faulthandler.enable(file=log, all_threads=True)
        log.write(
            f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"starting pid={os.getpid()}\n"
        )
        log.flush()
        try:
            if desktop_main is None:
                _launch_bootstrapped(log)
            else:
                desktop_main()
            log.write(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"desktop exited normally pid={os.getpid()}\n"
            )
            log.flush()
            return 0
        except SystemExit as error:
            code = error.code if isinstance(error.code, int) else 1
            if code == 0:
                log.write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"desktop exited cleanly pid={os.getpid()}\n"
                )
                return 0
            detail = "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            )
            log.write(detail)
        except BaseException as error:  # noqa: BLE001
            detail = "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            )
            log.write(detail)
            log.write(f"startup log: {path}\n")
            log.flush()
            if show_error:
                _show_startup_error(
                    f"程序启动失败：{error}\n\n诊断日志：\n{path}"
                )
            return 1
    return 1


def main() -> int:
    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
