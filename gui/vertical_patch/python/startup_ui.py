"""Early, deterministic startup feedback for the desktop application."""

from __future__ import annotations

import math
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk


STARTUP_STEPS = 6

_BG = "#081018"
_PANEL = "#101b27"
_PANEL_EDGE = "#2d5b87"
_TEXT = "#edf5ff"
_MUTED = "#8da4bb"
_BLUE = "#62b4ff"
_GREEN = "#53d4a3"


class StartupSplash:
    """A frameless logo screen whose progress only advances on real stages."""

    def __init__(
        self,
        root: tk.Tk,
        logo_path: Path,
        *,
        width: int = 520,
        height: int = 360,
    ) -> None:
        self.root = root
        self.width = int(width)
        self.height = int(height)
        self.completed_steps = 0
        self.stage_var = tk.StringVar(value="正在准备启动环境")
        self.counter_var = tk.StringVar(value=f"0 / {STARTUP_STEPS}")
        self.progress_var = tk.DoubleVar(value=0.0)
        self._photo: ImageTk.PhotoImage | None = None

        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.configure(bg=_PANEL_EDGE)

        frame = tk.Frame(
            self.window,
            bg=_BG,
            highlightthickness=0,
        )
        frame.pack(fill="both", expand=True, padx=1, pady=1)

        logo_row = tk.Frame(frame, bg=_BG)
        logo_row.pack(fill="x", padx=34, pady=(32, 16))
        logo_holder = tk.Frame(logo_row, bg=_BG, width=112, height=112)
        logo_holder.pack(side="left")
        logo_holder.pack_propagate(False)
        try:
            with Image.open(logo_path) as source:
                logo = source.convert("RGBA")
                self._photo = ImageTk.PhotoImage(
                    logo.resize((108, 108), Image.Resampling.LANCZOS),
                    master=root,
                )
            tk.Label(
                logo_holder,
                image=self._photo,
                bg=_BG,
                borderwidth=0,
            ).pack(fill="both", expand=True)
        except (OSError, ValueError):
            tk.Label(
                logo_holder,
                text="FWF",
                bg=_BG,
                fg=_BLUE,
                font=("Cascadia Code", 24, "bold"),
            ).pack(fill="both", expand=True)

        title_block = tk.Frame(logo_row, bg=_BG)
        title_block.pack(side="left", fill="both", expand=True, padx=(22, 0))
        tk.Label(
            title_block,
            text="FLOATING WIND",
            bg=_BG,
            fg=_BLUE,
            font=("Cascadia Code", 10, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            title_block,
            text="FRAMEWORK",
            bg=_BG,
            fg=_TEXT,
            font=("Cascadia Code", 21, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(1, 6))
        tk.Label(
            title_block,
            text="浮式风机耦合仿真",
            bg=_BG,
            fg=_TEXT,
            font=("Microsoft YaHei UI", 14, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            title_block,
            text="NREL 5 MW · VOF · MRF · 6DOF",
            bg=_BG,
            fg=_MUTED,
            font=("Cascadia Code", 8),
            anchor="w",
        ).pack(fill="x", pady=(5, 0))

        wave = tk.Canvas(
            frame,
            height=24,
            bg=_BG,
            highlightthickness=0,
        )
        wave.pack(fill="x", padx=34, pady=(0, 5))
        points: list[float] = []
        for index in range(97):
            phase = index / 96.0
            x = 8 + phase * (self.width - 84)
            y = 11 - math.sin(phase * math.pi * 2.0) * 3.2
            points.extend((x, y))
        wave.create_line(
            *points,
            fill=_GREEN,
            width=2,
            smooth=True,
        )

        status = tk.Frame(frame, bg=_BG)
        status.pack(fill="x", padx=34)
        tk.Label(
            status,
            textvariable=self.stage_var,
            bg=_BG,
            fg=_TEXT,
            font=("Microsoft YaHei UI", 10),
            anchor="w",
        ).pack(side="left")
        tk.Label(
            status,
            textvariable=self.counter_var,
            bg=_BG,
            fg=_MUTED,
            font=("Cascadia Code", 9),
            anchor="e",
        ).pack(side="right")

        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "FWF.Startup.Horizontal.TProgressbar",
            troughcolor="#172738",
            background=_BLUE,
            lightcolor=_BLUE,
            darkcolor=_BLUE,
            bordercolor="#172738",
            thickness=7,
        )
        self.progress = ttk.Progressbar(
            frame,
            orient="horizontal",
            mode="determinate",
            maximum=STARTUP_STEPS,
            variable=self.progress_var,
            style="FWF.Startup.Horizontal.TProgressbar",
        )
        self.progress.pack(fill="x", padx=34, pady=(9, 27))

        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        x = max(0, (screen_w - self.width) // 2)
        y = max(0, (screen_h - self.height) // 3)
        self.window.geometry(f"{self.width}x{self.height}+{x}+{y}")
        self.window.deiconify()
        self.window.lift()
        self.window.update_idletasks()
        self.window.update()

    def update_stage(self, completed_steps: int, text: str) -> None:
        self.completed_steps = max(
            0,
            min(STARTUP_STEPS, int(completed_steps)),
        )
        self.stage_var.set(str(text))
        self.counter_var.set(
            f"{self.completed_steps} / {STARTUP_STEPS}"
        )
        self.progress_var.set(float(self.completed_steps))
        self.root.update_idletasks()
        try:
            self.root.update()
        except tk.TclError:
            pass

    def close(self) -> None:
        try:
            self.window.grab_release()
        except tk.TclError:
            pass
        if self.window.winfo_exists():
            self.window.destroy()
