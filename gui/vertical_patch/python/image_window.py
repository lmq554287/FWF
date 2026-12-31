"""Image pop-ups with a bounded lifetime.

Every open window keeps exactly one ``PhotoImage`` alive.  A 1000x1000 PNG
costs about 4 MB once decoded by Tk, so the old "append every image to a list
and never release it" behaviour grew without bound for as long as the app was
running.  Here the reference is dropped on close and reused when the same
image is requested twice.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from PIL import Image, ImageTk


def fit_image_size(
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int]:
    """Downscale an image to fit while preserving its aspect ratio."""
    width = max(1, int(width))
    height = max(1, int(height))
    max_width = max(1, int(max_width))
    max_height = max(1, int(max_height))
    scale = min(1.0, max_width / width, max_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


class ImageWindowManager:
    def __init__(self, root: tk.Tk, bg: str, panel: str, muted: str) -> None:
        self.root = root
        self.bg = bg
        self.panel = panel
        self.muted = muted
        self._windows: dict[str, tk.Toplevel] = {}
        self._images: dict[str, ImageTk.PhotoImage] = {}
        self._stamps: dict[str, float] = {}

    def open(self, title: str, path: Path, caption: str) -> None:
        key = str(path)
        stamp = path.stat().st_mtime if path.exists() else 0.0
        window = self._windows.get(key)
        if window is not None and window.winfo_exists():
            if self._stamps.get(key) == stamp:
                window.deiconify()
                window.lift()
                window.focus_set()
                return
            self._destroy(key)

        try:
            with Image.open(path) as source:
                dpi_scale = max(
                    1.0,
                    float(self.root.winfo_fpixels("1i")) / 96.0,
                )
                logical_screen_width = self.root.winfo_screenwidth() / dpi_scale
                logical_screen_height = self.root.winfo_screenheight() / dpi_scale
                max_width = max(640, int(logical_screen_width * 0.82))
                max_height = max(480, int(logical_screen_height * 0.75))
                display_width, display_height = fit_image_size(
                    source.width,
                    source.height,
                    max_width,
                    max_height,
                )
                image = ImageTk.PhotoImage(
                    source.resize(
                        (display_width, display_height),
                        Image.Resampling.LANCZOS,
                    ),
                    master=self.root,
                )
        except (OSError, ValueError, tk.TclError) as error:
            messagebox.showerror("图像打开失败", f"{path}\n{error}", parent=self.root)
            return
        top = tk.Toplevel(self.root)
        top.title(title)
        top.configure(bg=self.bg)
        top.geometry(f"{display_width + 40}x{display_height + 80}")
        top.minsize(700, 520)
        self._windows[key] = top
        self._images[key] = image
        self._stamps[key] = stamp
        top.protocol("WM_DELETE_WINDOW", lambda: self._destroy(key))
        tk.Label(top, image=image, bg=self.bg).pack(
            fill="both", expand=True, padx=10, pady=(10, 4)
        )
        tk.Label(
            top,
            text=caption,
            bg=self.panel,
            fg=self.muted,
            anchor="w",
            justify="left",
            font=("Microsoft YaHei UI", 9),
            padx=10,
            pady=7,
        ).pack(fill="x", padx=10, pady=(0, 10))

    def _destroy(self, key: str) -> None:
        window = self._windows.pop(key, None)
        if window is not None and window.winfo_exists():
            window.destroy()
        # Dropping these two dict entries frees the decoded bitmap.
        self._images.pop(key, None)
        self._stamps.pop(key, None)

    def close_all(self) -> None:
        for key in list(self._windows):
            self._destroy(key)
