"""Graphical frontend for the installed FWF Linux SIF backend."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shlex
import signal
import subprocess
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk


HOME = Path.home()
FWF_HOME = HOME / "FWF"
SIF = FWF_HOME / "lib" / "fwf-linux-x86_64.sif"
RESULT_ROOT = FWF_HOME / "data" / "results"
HISTORY_ROOT = RESULT_ROOT / "history"
REQUEST_ROOT = FWF_HOME / "gui" / "requests"
LOG_ROOT = FWF_HOME / "logs"
SETTINGS_PATH = HOME / ".config" / "fwf" / "gui_settings.json"
BRIDGE = FWF_HOME / "gui" / "gui_bridge.py"

BG = "#0b1016"
PANEL = "#121a23"
PANEL_2 = "#172230"
FIELD = "#0c141d"
LINE = "#263546"
TEXT = "#e7eef7"
MUTED = "#8fa1b6"
BLUE = "#5aa7ff"
GREEN = "#54d49a"
AMBER = "#ffc45c"
RED = "#ff7a7a"
# The T420 UI uses English labels and the native Debian font families.
FONT_UI = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"


def ui_font(size: int = 10, bold: bool = False) -> tuple[str, int, str]:
    return (FONT_UI, size, "bold" if bold else "normal")


def mono_font(size: int = 10, bold: bool = False) -> tuple[str, int, str]:
    return (FONT_MONO, size, "bold" if bold else "normal")


SHAPE_DEFAULTS = {
    "semi": (60.0, 24.0),
    "spar": (9.4, 120.0),
    "barge": (50.0, 14.0),
}

DEFAULT_VALUES = {
    "shape": "semi",
    "diameter": "60",
    "draft": "24",
    "wind": "11.4",
    "rpm": "12",
    "end_time": "1",
    "initial_dt": "0.02",
    "wave_height": "auto",
    "wave_period": "auto",
    "water_depth": "320",
    "target_cells": "80000",
    "ranks": "1",
    "mesh_level": "2",
}

MESH_ARTIFACT_NAMES = (
    "vawt_mesh.png",
    "vof_mesh.png",
    "mesh_preview.png",
    "vof_mesh_initial.png",
    "blade_wall_mesh.png",
)
CLOUD_ARTIFACT_NAMES = (
    "vawt_wake.png",
    "vof_wake.png",
    "vof_surface.png",
    "vof_pressure.png",
    "cloud_Umag.png",
)


def find_latest_result_case(root: Path = RESULT_ROOT) -> Path | None:
    try:
        candidates = [
            item
            for item in root.iterdir()
            if item.is_dir()
            and (
                (item / "job_status.json").is_file()
                or (item / "vawt_results.json").is_file()
                or any(
                    child.suffix.lower() == ".png"
                    for child in item.iterdir()
                    if child.is_file()
                )
            )
        ]
    except OSError:
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime)


def resolve_case_artifact(case_dir: Path, kind: str) -> Path | None:
    names = MESH_ARTIFACT_NAMES if kind == "mesh" else CLOUD_ARTIFACT_NAMES
    mesh_keys = ("mesh_image",)
    cloud_keys = ("wake_image", "image", "surface_image", "pressure_image")
    try:
        status = json.loads(
            (case_dir / "job_status.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        status = {}
    if isinstance(status, dict):
        for key in mesh_keys if kind == "mesh" else cloud_keys:
            raw = status.get(key)
            if not raw:
                continue
            candidate = Path(str(raw))
            if candidate.is_file():
                return candidate
    for name in names:
        matches = [
            item
            for item in case_dir.rglob(name)
            if item.is_file()
        ]
        if matches:
            return max(matches, key=lambda item: item.stat().st_mtime)
    return None


def find_latest_artifact(
    kind: str,
    root: Path = RESULT_ROOT,
) -> tuple[Path, Path] | None:
    cases: list[Path] = []
    for candidate_root in (root, root / "history"):
        try:
            cases.extend(
                item
                for item in candidate_root.iterdir()
                if item.is_dir()
                and (
                    (item / "job_status.json").is_file()
                    or (item / "vawt_results.json").is_file()
                    or any(child.is_file() for child in item.iterdir())
                )
            )
        except OSError:
            continue
    for case_dir in sorted(
        set(cases),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        artifact = resolve_case_artifact(case_dir, kind)
        if artifact is not None:
            return case_dir, artifact
    return None


class FwfGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Floating Wind Framework · Linux GUI")
        self.root.configure(bg=BG)
        self.root.minsize(1060, 700)
        self._set_geometry()
        self.variables: dict[str, tk.StringVar] = {}
        self.process: subprocess.Popen[str] | None = None
        self.case_dir: Path | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.history_records: list[tuple[Path, dict]] = []
        self._poll_job: str | None = None
        self._model_after: str | None = None
        self.model_yaw = -38.0
        self.model_pitch = 20.0
        self.model_zoom = 1.0
        self.shape_buttons: dict[str, tk.Button] = {}
        self._build()
        self._load_settings()
        self._refresh_history()
        self._schedule_model_refresh()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(120, self._drain_events)

    def _set_geometry(self) -> None:
        width = min(1440, max(1080, self.root.winfo_screenwidth() - 80))
        height = min(920, max(700, self.root.winfo_screenheight() - 100))
        x = max(0, (self.root.winfo_screenwidth() - width) // 2)
        y = max(0, (self.root.winfo_screenheight() - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def _label(
        self,
        parent: tk.Misc,
        text: str,
        size: int = 10,
        color: str = TEXT,
        *,
        bold: bool = False,
        **kwargs,
    ) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=parent.cget("bg"),
            fg=color,
            font=ui_font(size, bold),
            **kwargs,
        )

    def _button(
        self,
        parent: tk.Misc,
        text: str,
        command,
        *,
        primary: bool = False,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=BLUE if primary else PANEL_2,
            fg="#07111c" if primary else TEXT,
            activebackground="#7dbdff" if primary else "#223247",
            activeforeground="#07111c" if primary else TEXT,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            font=ui_font(9, primary),
            padx=12,
            pady=6,
            cursor="hand2",
        )

    def _build(self) -> None:
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True, padx=22, pady=(16, 12))
        header = tk.Frame(shell, bg=BG)
        header.pack(fill="x", pady=(0, 12))
        copy = tk.Frame(header, bg=BG)
        copy.pack(side="left", fill="x", expand=True)
        self._label(
            copy,
            "FLOATING WIND FRAMEWORK / LINUX GUI",
            9,
            BLUE,
            bold=True,
        ).pack(anchor="w")
        self._label(copy, "Floating Wind Simulation", 24, TEXT, bold=True).pack(
            anchor="w", pady=(2, 1)
        )
        self._label(
            copy,
            "Shared SIF backend · VOF + MRF + 6DOF",
            10,
            MUTED,
        ).pack(anchor="w")
        self.status_badge = self._label(
            header,
            "● GUI · ready",
            9,
            GREEN,
            bold=True,
        )
        self.status_badge.pack(side="right", anchor="ne")

        presets = tk.Frame(
            shell,
            bg="#0e161f",
            highlightbackground=LINE,
            highlightthickness=1,
        )
        presets.pack(fill="x", pady=(0, 12))
        self._label(presets, "PRESETS", 9, MUTED, bold=True).pack(
            side="left", padx=12, pady=8
        )
        self._button(
            presets,
            "T420 Short",
            lambda: self._apply_preset("t420"),
            primary=True,
        ).pack(side="left", padx=4, pady=6)
        self._button(
            presets,
            "Standard VOF",
            lambda: self._apply_preset("standard"),
        ).pack(side="left", padx=4, pady=6)
        self._button(
            presets,
            "Vertical H-rotor",
            self._open_vawt_window,
        ).pack(side="left", padx=4, pady=6)
        self._button(
            presets,
            "Check Only",
            self._check_environment,
        ).pack(side="left", padx=4, pady=6)
        self._label(
            presets,
            "T420: 80k cells, 1 core, 1–5 s",
            8,
            "#6f8297",
        ).pack(side="right", padx=12)

        self.notebook = ttk.Notebook(shell)
        self.notebook.pack(fill="both", expand=True)
        self.notebook.configure(style="FWF.TNotebook")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("FWF.TNotebook", background=BG, borderwidth=0)
        style.configure("FWF.TNotebook.Tab", padding=(16, 7), font=ui_font(9))
        style.configure(
            "History.Treeview",
            background=PANEL,
            fieldbackground=PANEL,
            foreground=TEXT,
            rowheight=26,
            borderwidth=0,
        )
        style.configure(
            "History.Treeview.Heading",
            background=PANEL_2,
            foreground=TEXT,
            relief="flat",
        )
        style.configure(
            "FWF.Horizontal.TProgressbar",
            troughcolor=FIELD,
            background=BLUE,
            bordercolor=LINE,
            lightcolor=BLUE,
            darkcolor=BLUE,
            thickness=9,
        )

        self.run_tab = tk.Frame(self.notebook, bg=BG)
        self.history_tab = tk.Frame(self.notebook, bg=BG)
        self.notebook.add(self.run_tab, text="Run")
        self.notebook.add(self.history_tab, text="History")
        self._build_run_tab()
        self._build_history_tab()

    def _build_run_tab(self) -> None:
        body = tk.Frame(self.run_tab, bg=BG)
        body.pack(fill="both", expand=True, pady=(10, 0))
        body.grid_columnconfigure(0, minsize=390)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        controls = tk.Frame(
            body,
            bg=PANEL,
            width=390,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        controls.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        controls.grid_propagate(False)
        self._build_parameters(controls)

        monitor = tk.Frame(
            body,
            bg=PANEL,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        monitor.grid(row=0, column=1, sticky="nsew")
        self._build_monitor(monitor)

    def _build_parameters(self, parent: tk.Misc) -> None:
        footer = tk.Frame(
            parent,
            bg=FIELD,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        footer.pack(side="bottom", fill="x", padx=10, pady=10)
        for column in range(2):
            footer.grid_columnconfigure(column, weight=1)
        self.run_button = self._button(
            footer,
            "Run Simulation",
            self._run,
            primary=True,
        )
        self.run_button.grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(9, 5)
        )
        self.dry_button = self._button(
            footer, "Parameter Check", self._dry_run
        )
        self.dry_button.grid(
            row=1, column=0, sticky="ew", padx=(10, 3), pady=(0, 4)
        )
        self.check_button = self._button(
            footer, "Environment Check", self._check_environment
        )
        self.check_button.grid(
            row=1, column=1, sticky="ew", padx=(3, 10), pady=(0, 4)
        )
        self.stop_button = self._button(footer, "Stop Current Job", self._stop)
        self.stop_button.configure(state="disabled")
        self.stop_button.grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 9)
        )

        canvas = tk.Canvas(parent, bg=PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(
            parent, orient="vertical", command=canvas.yview
        )
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        inner = tk.Frame(canvas, bg=PANEL)
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(window, width=event.width),
        )

        heading = tk.Frame(inner, bg=PANEL)
        heading.pack(fill="x", padx=14, pady=(12, 8))
        self._label(heading, "Run Parameters", 15, TEXT, bold=True).pack(anchor="w")
        self._label(
            heading,
            "GUI values are converted to a RunSpec and passed to the SIF.",
            8,
            MUTED,
        ).pack(anchor="w", pady=(3, 0))

        groups = (
            (
                "Operating Point",
                (
                    ("shape", "Platform", "semi / spar / barge"),
                    ("wind", "Wind speed", "m/s"),
                    ("rpm", "Rotor speed", "rpm"),
                    ("water_depth", "Water depth", "m"),
                ),
            ),
            (
                "Geometry",
                (
                    ("diameter", "Platform diameter", "m"),
                    ("draft", "Draft", "m"),
                    ("mesh_level", "Mesh level", "1–3"),
                ),
            ),
            (
                "Sea State",
                (
                    ("wave_height", "Wave height", "m / auto"),
                    ("wave_period", "Wave period", "s / auto"),
                ),
            ),
            (
                "Time and Resources",
                (
                    ("end_time", "End time", "s"),
                    ("initial_dt", "Initial dt", "s"),
                    ("target_cells", "Target cells", "cells"),
                    ("ranks", "MPI ranks", "cores"),
                ),
            ),
        )
        for title, fields in groups:
            group = tk.Frame(
                inner,
                bg=FIELD,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            group.pack(fill="x", padx=12, pady=(0, 8))
            self._label(group, title, 10, BLUE, bold=True).pack(
                anchor="w", padx=10, pady=(8, 3)
            )
            for key, label, unit in fields:
                line = tk.Frame(group, bg=FIELD)
                line.pack(fill="x", padx=10, pady=(0, 7))
                self._label(line, label, 8, MUTED).pack(anchor="w")
                if key == "shape":
                    variable = tk.StringVar(value=DEFAULT_VALUES[key])
                    self.variables[key] = variable
                    shape_row = tk.Frame(line, bg=FIELD)
                    shape_row.pack(fill="x", pady=(3, 0))
                    for value, text in (
                        ("semi", "Semi-sub"),
                        ("spar", "Spar"),
                        ("barge", "Barge"),
                    ):
                        shape_button = tk.Button(
                            shape_row,
                            text=text,
                            command=lambda shape=value: self._select_shape(shape),
                            bg=PANEL_2,
                            fg=MUTED,
                            activebackground="#223247",
                            activeforeground=TEXT,
                            relief="flat",
                            highlightthickness=1,
                            highlightbackground=LINE,
                            font=ui_font(9, True),
                            padx=8,
                            pady=4,
                            cursor="hand2",
                        )
                        shape_button.pack(
                            side="left", fill="x", expand=True, padx=(0, 4)
                        )
                        self.shape_buttons[value] = shape_button
                    continue
                row = tk.Frame(line, bg=FIELD)
                row.pack(fill="x", pady=(2, 0))
                variable = tk.StringVar(value=DEFAULT_VALUES[key])
                self.variables[key] = variable
                entry = tk.Entry(
                    row,
                    textvariable=variable,
                    bg=FIELD,
                    fg=TEXT,
                    insertbackground=TEXT,
                    relief="flat",
                    highlightthickness=1,
                    highlightbackground=LINE,
                    highlightcolor=BLUE,
                    font=mono_font(10),
                )
                entry.pack(side="left", fill="x", expand=True, ipady=4)
                self._label(row, unit, 8, "#64748b").pack(
                    side="left", padx=(6, 0)
                )
        for variable in self.variables.values():
            variable.trace_add(
                "write",
                lambda *_args: self._schedule_model_refresh(),
            )
        self.variables["shape"].trace_add(
            "write",
            lambda *_args: self._paint_shape_buttons(),
        )
        self._paint_shape_buttons()

    def _build_monitor(self, parent: tk.Misc) -> None:
        top = tk.Frame(parent, bg=PANEL)
        top.pack(fill="x", padx=16, pady=(14, 8))
        self._label(top, "Job Status", 15, TEXT, bold=True).pack(side="left")
        self.case_label = self._label(top, "Not started", 8, MUTED)
        self.case_label.pack(side="right")

        cards = tk.Frame(parent, bg=PANEL)
        cards.pack(fill="x", padx=14)
        self.cards: dict[str, tk.Label] = {}
        titles = (
            ("状态", "STATE"),
            ("进度", "PROGRESS"),
            ("阶段", "STAGE"),
            ("网格", "CELLS"),
            ("用时", "ELAPSED"),
        )
        for column, (key, title) in enumerate(titles):
            cards.grid_columnconfigure(column, weight=1)
            card = tk.Frame(
                cards,
                bg=FIELD,
                highlightbackground=LINE,
                highlightthickness=1,
                height=62,
            )
            card.grid(row=0, column=column, sticky="nsew", padx=3)
            card.grid_propagate(False)
            self._label(card, title, 8, MUTED).pack(
                anchor="w", padx=9, pady=(6, 1)
            )
            value = tk.Label(
                card,
                text="—",
                bg=FIELD,
                fg=TEXT,
                font=mono_font(10, True),
                anchor="w",
            )
            value.pack(fill="x", padx=9)
            self.cards[key] = value

        self.progress = ttk.Progressbar(
            parent,
            maximum=100,
            value=0,
            style="FWF.Horizontal.TProgressbar",
        )
        self.progress.pack(fill="x", padx=16, pady=(12, 5))
        self.stage_label = self._label(parent, "Waiting for a job", 9, MUTED)
        self.stage_label.pack(anchor="w", padx=16, pady=(0, 10))

        inspect = tk.Frame(parent, bg=PANEL)
        inspect.pack(fill="x", padx=14, pady=(0, 10))
        for column in range(3):
            inspect.grid_columnconfigure(column, weight=1)
        for column, (text, command) in enumerate(
            (
                ("MESH", lambda: self._quick_artifact("mesh")),
                ("CLOUD", lambda: self._quick_artifact("cloud")),
                ("RESULTS", self._open_quick_result),
            )
        ):
            button = self._button(inspect, text, command)
            button.grid(
                row=0,
                column=column,
                sticky="ew",
                padx=(0, 3) if column == 0 else (3, 0) if column == 2 else 3,
            )

        model_head = tk.Frame(parent, bg=PANEL)
        model_head.pack(fill="x", padx=16, pady=(0, 4))
        self._label(model_head, "Turbine / Platform Preview", 10, TEXT, bold=True).pack(
            side="left"
        )
        self._button(model_head, "Reset View", self._reset_model_view).pack(
            side="right"
        )
        self.model_canvas = tk.Canvas(
            parent,
            bg="#081018",
            height=245,
            highlightbackground=LINE,
            highlightthickness=1,
            cursor="fleur",
        )
        self.model_canvas.pack(fill="x", padx=14, pady=(0, 10))
        self.model_canvas.bind("<ButtonPress-1>", self._model_drag_start)
        self.model_canvas.bind("<B1-Motion>", self._model_drag_move)
        self.model_canvas.bind("<MouseWheel>", self._model_mousewheel)
        self.model_canvas.bind("<Button-4>", lambda _event: self._zoom_model(1.12))
        self.model_canvas.bind("<Button-5>", lambda _event: self._zoom_model(0.89))

        log_head = tk.Frame(parent, bg=PANEL)
        log_head.pack(fill="x", padx=16, pady=(2, 4))
        self._label(log_head, "Run Log", 10, TEXT, bold=True).pack(side="left")
        self._button(log_head, "Clear", self._clear_log).pack(side="right")
        self.log = tk.Text(
            parent,
            bg=FIELD,
            fg=MUTED,
            insertbackground=TEXT,
            relief="flat",
            highlightbackground=LINE,
            highlightthickness=1,
            wrap="word",
            font=mono_font(9),
            padx=10,
            pady=8,
        )
        self.log.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.log.configure(state="disabled")

    def _model_drag_start(self, event) -> None:
        self._drag_origin = (event.x, event.y)
        self._drag_yaw = self.model_yaw
        self._drag_pitch = self.model_pitch

    def _model_drag_move(self, event) -> None:
        origin = getattr(self, "_drag_origin", None)
        if origin is None:
            return
        dx = event.x - origin[0]
        dy = event.y - origin[1]
        self.model_yaw = (self._drag_yaw + dx * 0.45) % 360.0
        self.model_pitch = max(-75.0, min(75.0, self._drag_pitch + dy * 0.3))
        self._draw_model()

    def _model_mousewheel(self, event) -> None:
        factor = 1.12 if event.delta > 0 else 0.89
        self._zoom_model(factor)

    def _zoom_model(self, factor: float) -> None:
        self.model_zoom = max(0.45, min(2.4, self.model_zoom * factor))
        self._draw_model()

    def _reset_model_view(self) -> None:
        self.model_yaw = -38.0
        self.model_pitch = 20.0
        self.model_zoom = 1.0
        self._draw_model()

    def _schedule_model_refresh(self) -> None:
        if self._model_after is not None:
            try:
                self.root.after_cancel(self._model_after)
            except tk.TclError:
                pass
        self._model_after = self.root.after(180, self._draw_model)

    def _number(self, key: str, default: float) -> float:
        try:
            return float(self.variables[key].get())
        except (KeyError, ValueError):
            return default

    def _draw_model(self) -> None:
        self._model_after = None
        canvas = getattr(self, "model_canvas", None)
        if canvas is None:
            return
        canvas.delete("all")
        width = max(200, canvas.winfo_width())
        height = max(150, canvas.winfo_height())
        shape = self.variables["shape"].get().strip().lower()
        diameter = self._number("diameter", 60.0)
        draft = self._number("draft", 24.0)
        rotor_radius = 63.0
        hub_height = 90.0
        lines: list[tuple[tuple[float, float, float], tuple[float, float, float], str, int, bool]] = []

        def add(
            p0: tuple[float, float, float],
            p1: tuple[float, float, float],
            color: str,
            line_width: int = 1,
            dash: bool = False,
        ) -> None:
            lines.append((p0, p1, color, line_width, dash))

        def box(
            x0: float,
            x1: float,
            y0: float,
            y1: float,
            z0: float,
            z1: float,
            color: str,
        ) -> None:
            corners = (
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y1, z0),
                (x0, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x1, y1, z1),
                (x0, y1, z1),
            )
            for a, b in (
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ):
                add(corners[a], corners[b], color)

        def cylinder(
            radius: float,
            z0: float,
            z1: float,
            color: str,
            center_y: float = 0.0,
        ) -> None:
            ring: list[tuple[float, float, float]] = []
            for index in range(12):
                angle = 2.0 * math.pi * index / 12.0
                ring.append(
                    (
                        radius * math.cos(angle),
                        center_y + radius * math.sin(angle),
                        z0,
                    )
                )
            for index, point in enumerate(ring):
                add(point, ring[(index + 1) % len(ring)], color)
                add(point, (point[0], point[1], z1), color)
            for index in range(12):
                angle = 2.0 * math.pi * index / 12.0
                point = (
                    radius * math.cos(angle),
                    center_y + radius * math.sin(angle),
                    z1,
                )
                next_angle = 2.0 * math.pi * ((index + 1) % 12) / 12.0
                next_point = (
                    radius * math.cos(next_angle),
                    center_y + radius * math.sin(next_angle),
                    z1,
                )
                add(point, next_point, color)

        extent = max(diameter, 50.0)
        water_extent = max(
            80.0,
            1.05 * max(extent, rotor_radius * 1.4),
        )
        for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0):
            offset = fraction * water_extent
            add(
                (-water_extent, offset, 0.0),
                (water_extent, offset, 0.0),
                "#214152",
                1,
                True,
            )
            add(
                (offset, -water_extent, 0.0),
                (offset, water_extent, 0.0),
                "#214152",
                1,
                True,
            )

        if shape == "spar":
            cylinder(diameter / 2.0, -draft, 0.0, "#657b8f")
        elif shape == "barge":
            box(
                -diameter * 0.42,
                diameter * 0.42,
                -diameter * 0.75,
                diameter * 0.75,
                -draft,
                0,
                "#657b8f",
            )
        else:
            for x_center in (-0.40 * diameter, 0.40 * diameter):
                box(
                    x_center - 0.16 * diameter,
                    x_center + 0.16 * diameter,
                    -0.48 * diameter,
                    0.48 * diameter,
                    -draft,
                    -0.18 * draft,
                    "#657b8f",
                )
            box(
                -0.48 * diameter,
                0.48 * diameter,
                -0.12 * diameter,
                0.12 * diameter,
                0,
                4.0,
                "#8397a8",
            )

        tower_radius = max(1.5, rotor_radius * 0.024)
        box(
            -tower_radius,
            tower_radius,
            -tower_radius,
            tower_radius,
            0,
            hub_height,
            "#9aaabd",
        )
        hub_x = rotor_radius * 0.08
        box(
            hub_x - rotor_radius * 0.05,
            hub_x + rotor_radius * 0.055,
            -rotor_radius * 0.035,
            rotor_radius * 0.035,
            hub_height - rotor_radius * 0.025,
            hub_height + rotor_radius * 0.025,
            "#b8c7d8",
        )

        rotor_center = (hub_x, 0.0, hub_height)
        for index in range(24):
            angle0 = 2.0 * math.pi * index / 24.0
            angle1 = 2.0 * math.pi * (index + 1) / 24.0
            radius = rotor_radius * 0.045
            add(
                (
                    rotor_center[0],
                    radius * math.cos(angle0),
                    rotor_center[2] + radius * math.sin(angle0),
                ),
                (
                    rotor_center[0],
                    radius * math.cos(angle1),
                    rotor_center[2] + radius * math.sin(angle1),
                ),
                BLUE,
                2,
            )
        for blade_index in range(3):
            angle = math.radians(90.0 + blade_index * 120.0)
            root_radius = rotor_radius * 0.06
            mid_radius = rotor_radius * 0.56
            tip_radius = rotor_radius
            for start, end, chord_factor in (
                (root_radius, mid_radius, 0.055),
                (mid_radius, tip_radius, 0.035),
            ):
                start_point = (
                    rotor_center[0],
                    start * math.cos(angle),
                    rotor_center[2] + start * math.sin(angle),
                )
                end_point = (
                    rotor_center[0],
                    end * math.cos(angle),
                    rotor_center[2] + end * math.sin(angle),
                )
                add(start_point, end_point, TEXT, 3)
                chord = rotor_radius * chord_factor
                chord_y = chord * -math.sin(angle)
                chord_z = chord * math.cos(angle)
                add(
                    (
                        rotor_center[0],
                        start_point[1] - chord_y * 0.55,
                        start_point[2] - chord_z * 0.55,
                    ),
                    (
                        rotor_center[0],
                        end_point[1] - chord_y,
                        end_point[2] - chord_z,
                    ),
                    "#a9b9ca",
                )
                add(
                    (
                        rotor_center[0],
                        start_point[1] + chord_y * 0.55,
                        start_point[2] + chord_z * 0.55,
                    ),
                    (
                        rotor_center[0],
                        end_point[1] + chord_y,
                        end_point[2] + chord_z,
                    ),
                    "#a9b9ca",
                )

        yaw = math.radians(self.model_yaw)
        pitch = math.radians(self.model_pitch)

        def rotate(point: tuple[float, float, float]) -> tuple[float, float, float]:
            x, y, z = point
            x1 = x * math.cos(yaw) - y * math.sin(yaw)
            y1 = x * math.sin(yaw) + y * math.cos(yaw)
            y2 = y1 * math.cos(pitch) - z * math.sin(pitch)
            z2 = y1 * math.sin(pitch) + z * math.cos(pitch)
            return x1, y2, z2

        projected = [
            (rotate(p0), rotate(p1), color, line_width, dash)
            for p0, p1, color, line_width, dash in lines
        ]
        xs = [point[0] for pair in projected for point in pair[:2]]
        ys = [-point[2] for pair in projected for point in pair[:2]]
        span_x = max(1.0, max(xs) - min(xs))
        span_y = max(1.0, max(ys) - min(ys))
        scale = min((width - 48.0) / span_x, (height - 52.0) / span_y)
        scale *= self.model_zoom
        cx = width / 2.0 - (min(xs) + max(xs)) / 2.0 * scale
        cy = height / 2.0 - (min(ys) + max(ys)) / 2.0 * scale

        for p0, p1, color, line_width, dash in projected:
            x0 = cx + p0[0] * scale
            y0 = cy - p0[2] * scale
            x1 = cx + p1[0] * scale
            y1 = cy - p1[2] * scale
            canvas.create_line(
                x0,
                y0,
                x1,
                y1,
                fill=color,
                width=line_width,
                dash=(4, 5) if dash else (),
            )
        canvas.create_rectangle(
            0,
            0,
            width,
            24,
            fill="#0d1822",
            outline="",
        )
        canvas.create_text(
            12,
            12,
            anchor="w",
            text="NREL 5MW ROTOR / FLOATING PLATFORM",
            fill=BLUE,
            font=("TkDefaultFont", 9, "bold"),
        )
        canvas.create_text(
            12,
            height - 10,
            anchor="sw",
            text=(
                f"{shape.upper()} · D {diameter:g} m · draft {draft:g} m"
                f" · R {rotor_radius:g} m · hub {hub_height:g} m"
            ),
            fill=MUTED,
            font=("TkDefaultFont", 8),
        )
        canvas.create_text(
            width - 10,
            height - 10,
            anchor="se",
            text="Drag to rotate · Wheel to zoom",
            fill="#60768d",
            font=("TkDefaultFont", 8),
        )

    def _build_history_tab(self) -> None:
        top = tk.Frame(self.history_tab, bg=BG)
        top.pack(fill="x", pady=(8, 6))
        self._label(top, "Result History", 15, TEXT, bold=True).pack(side="left")
        self.history_count = self._label(top, "", 9, MUTED)
        self.history_count.pack(side="left", padx=10)
        self._button(top, "Refresh", self._refresh_history).pack(
            side="right", padx=4
        )
        self._button(top, "Open Folder", self._open_selected_history).pack(
            side="right", padx=4
        )

        body = tk.Frame(self.history_tab, bg=BG)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        right = tk.Frame(
            body,
            bg=PANEL,
            width=420,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        right.pack(side="right", fill="y", padx=(12, 0))
        right.pack_propagate(False)
        columns = ("time", "mode", "state", "cells", "size")
        self.history_tree = ttk.Treeview(
            left,
            columns=columns,
            show="headings",
            style="History.Treeview",
        )
        for key, title, width in (
            ("time", "TIME", 160),
            ("mode", "MODE", 120),
            ("state", "STATE", 90),
            ("cells", "CELLS", 90),
            ("size", "SIZE", 80),
        ):
            self.history_tree.heading(key, text=title)
            self.history_tree.column(
                key, width=width, anchor="w" if key == "mode" else "center"
            )
        self.history_tree.pack(fill="both", expand=True)
        self.history_tree.bind(
            "<<TreeviewSelect>>", lambda _event: self._show_history_detail()
        )
        self.history_tree.bind(
            "<Double-1>", lambda _event: self._open_selected_history()
        )
        self._label(right, "Record Details", 11, TEXT, bold=True).pack(
            anchor="w", padx=12, pady=(12, 5)
        )
        image_row = tk.Frame(right, bg=PANEL)
        image_row.pack(fill="x", padx=10, pady=(0, 5))
        self.history_image_var = tk.StringVar()
        self.history_image_combo = ttk.Combobox(
            image_row,
            textvariable=self.history_image_var,
            state="readonly",
            font=ui_font(8),
        )
        self.history_image_combo.pack(side="left", fill="x", expand=True)
        self.history_image_combo.bind(
            "<<ComboboxSelected>>", lambda _event: self._show_history_image()
        )
        self._button(image_row, "Open Image", self._open_history_image).pack(
            side="right", padx=(5, 0)
        )
        self.history_image = tk.Label(
            right,
            bg="#081018",
            fg=MUTED,
            text="Select a run\nto preview mesh or cloud images",
            width=48,
            height=13,
        )
        self.history_image.pack(fill="x", padx=10, pady=(0, 8))
        self._history_photo = None
        self._history_image_paths: dict[str, Path] = {}
        self.history_detail = tk.Text(
            right,
            bg=PANEL,
            fg=MUTED,
            relief="flat",
            wrap="word",
            font=mono_font(9),
            padx=10,
            pady=8,
        )
        self.history_detail.pack(fill="both", expand=True)
        self.history_detail.configure(state="disabled")

    def _apply_preset(self, name: str) -> None:
        if name == "t420":
            values = DEFAULT_VALUES | {
                "shape": "semi",
                "diameter": "60",
                "draft": "24",
                "end_time": "1",
                "target_cells": "80000",
                "ranks": "1",
            }
        elif name == "standard":
            values = DEFAULT_VALUES | {
                "shape": "semi",
                "diameter": "60",
                "draft": "24",
                "end_time": "20",
                "target_cells": "930000",
                "ranks": "4",
            }
        else:
            values = DEFAULT_VALUES
        for key, value in values.items():
            self.variables[key].set(value)
        self._append_log(
            f"Preset applied: { {'t420': 'T420 Short', 'standard': 'Standard VOF', 'check': 'Check Only'}.get(name, name) }"
        )

    def _select_shape(self, shape: str) -> None:
        self.variables["shape"].set(shape)
        diameter, draft = SHAPE_DEFAULTS[shape]
        self.variables["diameter"].set(f"{diameter:g}")
        self.variables["draft"].set(f"{draft:g}")
        self._append_log(
            f"Horizontal-axis platform: { {'semi': 'Semi-sub', 'spar': 'Spar', 'barge': 'Barge'}[shape] }"
        )

    def _paint_shape_buttons(self) -> None:
        current = self.variables["shape"].get()
        for shape, shape_button in self.shape_buttons.items():
            active = shape == current
            shape_button.configure(
                bg=BLUE if active else PANEL_2,
                fg="#07111c" if active else MUTED,
                activebackground="#7dbdff" if active else "#223247",
                activeforeground="#07111c" if active else TEXT,
            )

    def _open_vawt_window(self) -> None:
        from vawt_window import VawtWindow

        VawtWindow(self.root)

    def _load_settings(self) -> None:
        try:
            payload = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        for key, variable in self.variables.items():
            if key in payload:
                variable.set(str(payload[key]))

    def _save_settings(self) -> None:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: variable.get() for key, variable in self.variables.items()}
        temporary = SETTINGS_PATH.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(SETTINGS_PATH)

    def _request_payload(self) -> dict:
        values = {key: variable.get().strip() for key, variable in self.variables.items()}
        if values["shape"] not in SHAPE_DEFAULTS:
            raise ValueError("Platform must be semi, spar, or barge")
        numeric = (
            "diameter",
            "draft",
            "wind",
            "rpm",
            "end_time",
            "initial_dt",
            "water_depth",
            "target_cells",
            "ranks",
            "mesh_level",
        )
        result = dict(values)
        for key in numeric:
            result[key] = float(values[key])
        result["target_cells"] = int(result["target_cells"])
        result["ranks"] = int(result["ranks"])
        result["mesh_level"] = int(result["mesh_level"])
        if result["target_cells"] < 80000:
            raise ValueError("VOF target cells must be at least 80000")
        result["output_root"] = str(RESULT_ROOT)
        return result

    def _make_command(
        self, request_path: Path, *, dry_run: bool
    ) -> list[str]:
        bridge = BRIDGE
        inside = (
            "set +u; "
            ". /opt/openfoam12/etc/bashrc; "
            "set -u; "
            f"export PYTHONPATH={FWF_HOME / 'gui' / 'vertical_patch'}:/opt/fwf/app; "
            f"exec /usr/bin/python3 {shlex.quote(str(bridge))} "
            f"--request {shlex.quote(str(request_path))}"
            + (" --dry-run" if dry_run else "")
        )
        command = [
            "apptainer",
            "exec",
            "--writable-tmpfs",
            "--cleanenv",
            "--bind",
            f"{FWF_HOME}:{FWF_HOME}",
            "--pwd",
            str(FWF_HOME),
            "--env",
            f"FWF_DATA_ROOT={RESULT_ROOT}",
            "--env",
            "PYTHONUNBUFFERED=1",
        ]
        patch_python = FWF_HOME / "gui" / "vertical_patch" / "python"
        if patch_python.is_dir():
            # The worker supervisor resets PYTHONPATH when it spawns its child,
            # so overlay the validated host patch at the package boundary too.
            command.extend(
                ["--bind", f"{patch_python}:/opt/fwf/app/python"]
            )
        if os.environ.get("DISPLAY"):
            runtime_dir = os.environ.get(
                "XDG_RUNTIME_DIR",
                f"/run/user/{os.getuid()}",
            )
            command.extend(
                [
                    "--bind",
                    f"{runtime_dir}:{runtime_dir}",
                    "--env",
                    f"DISPLAY={os.environ['DISPLAY']}",
                ]
            )
            if os.environ.get("XAUTHORITY"):
                command.extend(
                    [
                        "--env",
                        f"XAUTHORITY={os.environ['XAUTHORITY']}",
                    ]
                )
        command.extend(
            [
                str(SIF),
                "/bin/bash",
                "-lc",
                inside,
            ]
        )
        return command

    def _start(self, *, dry_run: bool) -> None:
        if self.process is not None and self.process.poll() is None:
            messagebox.showinfo("Job Running", "A job is already running.", parent=self.root)
            return
        try:
            payload = self._request_payload()
        except ValueError as error:
            messagebox.showerror("Invalid Parameters", str(error), parent=self.root)
            return
        for path in (SIF, BRIDGE):
            if not path.is_file():
                messagebox.showerror(
                    "Incomplete Installation", f"Missing file:\n{path}", parent=self.root
                )
                return
        self._save_settings()
        REQUEST_ROOT.mkdir(parents=True, exist_ok=True)
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        request_path = REQUEST_ROOT / f"{stamp}.json"
        request_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.case_dir = None
        self.progress.configure(value=0)
        self.stage_label.configure(text="Starting container")
        self.cards["状态"].configure(text="STARTING", fg=AMBER)
        self.cards["进度"].configure(text="0%")
        self.cards["阶段"].configure(text="INITIALIZING")
        self.cards["网格"].configure(text="—")
        self.cards["用时"].configure(text="—")
        self.status_badge.configure(text="● GUI · running", fg=AMBER)
        self.run_button.configure(state="disabled")
        self.dry_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._append_log(
            f"{'Parameter check' if dry_run else 'Starting job'}: {request_path}"
        )
        self.process = subprocess.Popen(
            self._make_command(request_path, dry_run=dry_run),
            cwd=str(FWF_HOME),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        threading.Thread(
            target=self._read_process,
            name="fwf-gui-process-reader",
            daemon=True,
        ).start()
        if self.process.poll() is None:
            self._schedule_status_poll()

    def _run(self) -> None:
        self._start(dry_run=False)

    def _dry_run(self) -> None:
        self._start(dry_run=True)

    def _check_environment(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        command = [
            str(FWF_HOME / "bin" / "fwf"),
            "--check",
        ]
        self._start_external(command, "环境检查")

    def _start_external(self, command: list[str], label: str) -> None:
        self._append_log(f"Starting {label}...")
        self.status_badge.configure(text=f"● GUI · {label}", fg=AMBER)
        self.run_button.configure(state="disabled")
        self.dry_button.configure(state="disabled")
        self.check_button.configure(state="disabled")
        self.process = subprocess.Popen(
            command,
            cwd=str(FWF_HOME),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        threading.Thread(
            target=self._read_process,
            name="fwf-gui-external-reader",
            daemon=True,
        ).start()

    def _read_process(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            text = line.rstrip()
            self.events.put(("line", text))
            if text.startswith("CASE_DIR="):
                self.case_dir = Path(text.split("=", 1)[1].strip())
        code = process.wait()
        self.events.put(("exit", str(code)))

    def _schedule_status_poll(self) -> None:
        if self._poll_job is None:
            self._poll_job = self.root.after(700, self._poll_status)

    def _poll_status(self) -> None:
        self._poll_job = None
        if self.case_dir is None:
            if self.process is not None and self.process.poll() is None:
                self._schedule_status_poll()
            return
        status_path = self.case_dir / "job_status.json"
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = {}
        self.case_label.configure(text=str(self.case_dir))
        state = str(status.get("state", "running" if self.process and self.process.poll() is None else "unknown"))
        progress = status.get("progress")
        stage = str(status.get("stage", "Waiting for status"))
        cells = status.get("cells")
        elapsed = status.get("elapsed_seconds") or status.get("seconds")
        percent = int(max(0.0, min(1.0, float(progress))) * 100) if isinstance(progress, (int, float)) else 0
        self.progress.configure(value=percent)
        self.cards["状态"].configure(text=state, fg=GREEN if state == "succeeded" else RED if state == "failed" else AMBER)
        self.cards["进度"].configure(text=f"{percent}%")
        self.cards["阶段"].configure(text=stage[:54])
        self.cards["网格"].configure(text=f"{int(cells):,}" if isinstance(cells, (int, float)) else "—")
        self.cards["用时"].configure(text=f"{float(elapsed):.1f}s" if isinstance(elapsed, (int, float)) else "—")
        self.stage_label.configure(text=stage)
        if self.process is not None and self.process.poll() is None:
            self._schedule_status_poll()

    def _drain_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "line":
                    self._append_log(value)
                elif kind == "exit":
                    self._finish_process(int(value))
                elif kind == "history":
                    self._apply_history(value)
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(120, self._drain_events)

    def _finish_process(self, code: int) -> None:
        self.run_button.configure(state="normal")
        self.dry_button.configure(state="normal")
        self.check_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        final = "ready" if code == 0 else "failed"
        self.status_badge.configure(
            text=f"● GUI · {final}",
            fg=GREEN if code == 0 else RED,
        )
        self._append_log(f"Process exited with code {code}")
        self._refresh_history()

    def _stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        pids: list[int] = []
        if self.case_dir is not None:
            try:
                status = json.loads(
                    (self.case_dir / "job_status.json").read_text(encoding="utf-8")
                )
                for key in ("pid", "supervisor_pid"):
                    value = status.get(key)
                    if isinstance(value, int) and value > 1:
                        pids.append(value)
            except (OSError, ValueError):
                pass
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except OSError:
            pass
        self._append_log("Stop signal sent.")
        self.status_badge.configure(text="● GUI · stopping", fg=AMBER)

    def _append_log(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{stamp}] {text}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _refresh_history(self) -> None:
        threading.Thread(
            target=self._scan_history,
            name="fwf-gui-history-scan",
            daemon=True,
        ).start()

    def _scan_history(self) -> None:
        records: list[tuple[Path, dict]] = []
        for root in (HISTORY_ROOT, RESULT_ROOT):
            if not root.is_dir():
                continue
            for child in root.iterdir():
                if not child.is_dir() or child.name.startswith("."):
                    continue
                status_path = child / "job_status.json"
                if not status_path.is_file():
                    continue
                try:
                    status = json.loads(status_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    status = {}
                records.append((child, status if isinstance(status, dict) else {}))
        records.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
        self.events.put(("history", json.dumps([
            {"path": str(path), "status": status} for path, status in records
        ], ensure_ascii=False)))

    def _apply_history(self, raw: str) -> None:
        try:
            payload = json.loads(raw)
        except ValueError:
            return
        self.history_records = [
            (Path(item["path"]), item.get("status", {}))
            for item in payload
        ]
        self.history_tree.delete(*self.history_tree.get_children())
        for index, (path, status) in enumerate(self.history_records):
            mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            size = sum(
                p.stat().st_size for p in path.rglob("*") if p.is_file()
            )
            self.history_tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    mtime,
                    status.get("mode", "—"),
                    status.get("state", "—"),
                    status.get("cells", "—"),
                    f"{size / 1024 / 1024:.1f} MB",
                ),
            )
        self.history_count.configure(text=f"{len(self.history_records)} records")

    def _selected_history(self) -> Path | None:
        selected = self.history_tree.selection()
        if not selected or not selected[0].isdigit():
            return None
        index = int(selected[0])
        return self.history_records[index][0] if index < len(self.history_records) else None

    def _show_history_detail(self) -> None:
        path = self._selected_history()
        if path is None:
            return
        status = next(
            (item[1] for item in self.history_records if item[0] == path),
            {},
        )
        text = (
            f"path: {path}\n"
            f"state: {status.get('state', '—')}\n"
            f"mode: {status.get('mode', '—')}\n"
            f"stage: {status.get('stage', '—')}\n"
            f"cells: {status.get('cells', '—')}\n"
            f"error: {status.get('error', '')}\n"
        )
        self.history_detail.configure(state="normal")
        self.history_detail.delete("1.0", "end")
        self.history_detail.insert("1.0", text)
        self.history_detail.configure(state="disabled")
        self._load_history_images(path)

    def _load_history_images(self, path: Path) -> None:
        order = {
            "vof_mesh.png": 0,
            "mesh_preview.png": 1,
            "cloud_Umag.png": 2,
            "vof_wake.png": 3,
            "vof_overview.png": 4,
            "vof_surface.png": 5,
            "vawt_mesh.png": 6,
            "vawt_wake.png": 7,
            "vawt_torque.png": 8,
        }
        images = sorted(
            (item for item in path.rglob("*") if item.suffix.lower() == ".png"),
            key=lambda item: (order.get(item.name, 99), str(item)),
        )
        self._history_image_paths = {
            str(item.relative_to(path)): item for item in images
        }
        labels = list(self._history_image_paths)
        self.history_image_combo.configure(values=labels)
        if labels:
            self.history_image_var.set(labels[0])
            self._show_history_image()
        else:
            self.history_image_var.set("")
            self._history_photo = None
            self.history_image.configure(
                image="",
                text="No PNG images in this run",
            )

    def _show_history_image(self) -> None:
        image_path = self._history_image_paths.get(self.history_image_var.get())
        if image_path is None:
            return
        try:
            source = tk.PhotoImage(file=str(image_path))
            factor = max(
                1,
                math.ceil(source.width() / 390),
                math.ceil(source.height() / 230),
            )
            self._history_photo = source.subsample(factor, factor)
            self.history_image.configure(image=self._history_photo, text="")
        except tk.TclError as error:
            self._history_photo = None
            self.history_image.configure(
                image="",
                text=f"Unable to display image\n{error}",
            )

    def _open_history_image(self) -> None:
        image_path = self._history_image_paths.get(self.history_image_var.get())
        if image_path is not None:
            subprocess.Popen(["xdg-open", str(image_path)])

    def _open_selected_history(self) -> None:
        path = self._selected_history()
        if path is not None:
            subprocess.Popen(["xdg-open", str(path)])

    def _quick_case(self) -> Path | None:
        if self.case_dir is not None and self.case_dir.is_dir():
            return self.case_dir
        selected = self._selected_history()
        if selected is not None:
            return selected
        if self.history_records:
            return self.history_records[0][0]
        return find_latest_result_case()

    def _quick_artifact(self, kind: str) -> None:
        case_dir = self._quick_case()
        artifact = (
            resolve_case_artifact(case_dir, kind)
            if case_dir is not None
            else None
        )
        if artifact is None:
            found = find_latest_artifact(kind)
            if found is not None:
                case_dir, artifact = found
        if artifact is None:
            label = "mesh image" if kind == "mesh" else "cloud image"
            messagebox.showinfo(
                "No Image",
                f"No {label} is available in current or historical results.",
                parent=self.root,
            )
            return
        try:
            subprocess.Popen(["xdg-open", str(artifact)])
        except OSError as error:
            messagebox.showerror("Cannot Open Image", str(error), parent=self.root)
            return
        self._append_log(f"Opening {artifact.name}")

    def _open_quick_result(self) -> None:
        case_dir = self._quick_case()
        target = case_dir if case_dir is not None else RESULT_ROOT
        try:
            target.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["xdg-open", str(target)])
        except OSError as error:
            messagebox.showerror("Cannot Open Result Folder", str(error), parent=self.root)
            return
        self._append_log(f"Opening result folder: {target}")

    def _close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno(
                "Job Running",
                "Closing the GUI does not stop the background job. Close anyway?",
                parent=self.root,
            ):
                return
        self.root.destroy()


def run_smoke() -> int:
    root = tk.Tk()
    root.withdraw()
    FwfGui(root)
    root.update_idletasks()
    root.update()
    root.destroy()
    print("gui-smoke: PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FWF Linux graphical interface")
    parser.add_argument("--ui-smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.ui_smoke:
        return run_smoke()
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"Cannot open graphical display: {error}")
        return 2
    FwfGui(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

