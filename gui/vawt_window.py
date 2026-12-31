"""Vertical-axis H-rotor window for the FWF Linux GUI."""

from __future__ import annotations

import json
import math
import os
import queue
import shlex
import signal
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk
import tkinter as tk

from fwf_gui import (
    AMBER,
    BG,
    BLUE,
    FIELD,
    FWF_HOME,
    GREEN,
    LINE,
    LOG_ROOT,
    MUTED,
    PANEL,
    PANEL_2,
    RED,
    REQUEST_ROOT,
    RESULT_ROOT,
    TEXT,
    find_latest_artifact,
    find_latest_result_case,
    mono_font,
    resolve_case_artifact,
    ui_font,
)


MODE_LABELS = {
    "vertical_teaching": "Teaching",
    "vertical_real": "Coupled Real",
    "vertical_alm": "Actuator Line",
}
MODE_NOTES = {
    "vertical_teaching": "C/DMS with a light mesh; best for T420 validation.",
    "vertical_real": "Coarse ALM → field mapping → fine RANS.",
    "vertical_alm": "Fixed-grid OpenFOAM actuator-line solve.",
}
DEFAULT_VALUES = {
    "diameter": "38",
    "blade_height": "62",
    "blade_count": "3",
    "chord": "2.6",
    "support_levels": "3",
    "support_radius": "0.32",
    "thickness_ratio": "0.18",
    "rotor_bottom": "18",
    "tip_speed_ratio": "2.5",
    "rated_power_mw": "1.5",
    "target_cells": "80000",
    "max_iterations": "240",
    "wind": "11.4",
    "wave_height": "2.0",
    "wave_period": "8.0",
    "ranks": "1",
}


class VawtWindow(tk.Toplevel):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.withdraw()
        self.title("FWF · Vertical-Axis H-rotor")
        self.configure(bg=BG)
        self.minsize(1040, 690)
        width = min(1280, max(1040, self.winfo_screenwidth() - 100))
        height = min(860, max(690, self.winfo_screenheight() - 120))
        x = max(0, (self.winfo_screenwidth() - width) // 2)
        y = max(0, (self.winfo_screenheight() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.mode = tk.StringVar(value="vertical_teaching")
        self.variables = {
            key: tk.StringVar(value=value)
            for key, value in DEFAULT_VALUES.items()
        }
        self.process: subprocess.Popen[str] | None = None
        self.case_dir: Path | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self._poll_job: str | None = None
        self.model_yaw = -38.0
        self.model_pitch = 20.0
        self.model_zoom = 1.0
        self._build()
        self._set_mode(self.mode.get())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(120, self._drain_events)
        self.after(150, self._draw_model)
        self.deiconify()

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

    def _button(self, parent: tk.Misc, text: str, command, *, primary=False):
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
        shell = tk.Frame(self, bg=BG)
        shell.pack(fill="both", expand=True, padx=20, pady=(14, 10))
        header = tk.Frame(shell, bg=BG)
        header.pack(fill="x", pady=(0, 10))
        self._label(
            header, "VERTICAL AXIS / H-ROTOR", 9, BLUE, bold=True
        ).pack(anchor="w")
        self._label(header, "Vertical-Axis Turbine", 23, TEXT, bold=True).pack(
            anchor="w", pady=(2, 1)
        )
        self._label(
            header,
            "Teaching, coupled-real and actuator-line modes share the Linux SIF",
            9,
            MUTED,
        ).pack(anchor="w")

        modes = tk.Frame(
            shell,
            bg="#0e161f",
            highlightbackground=LINE,
            highlightthickness=1,
        )
        modes.pack(fill="x", pady=(0, 10))
        self._label(modes, "MODE", 9, MUTED, bold=True).pack(
            side="left", padx=12, pady=8
        )
        self.mode_buttons: dict[str, tk.Button] = {}
        for mode, text in MODE_LABELS.items():
            button = self._button(
                modes,
                text,
                lambda value=mode: self._set_mode(value),
            )
            button.pack(side="left", padx=4, pady=6)
            self.mode_buttons[mode] = button
        self.mode_note = self._label(modes, "", 8, "#6f8297")
        self.mode_note.pack(side="right", padx=12)

        body = tk.Frame(shell, bg=BG)
        body.pack(fill="both", expand=True)
        controls = tk.Frame(
            body,
            bg=PANEL,
            width=390,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        controls.pack(side="left", fill="y", padx=(0, 12))
        controls.pack_propagate(False)
        monitor = tk.Frame(
            body,
            bg=PANEL,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        monitor.pack(side="left", fill="both", expand=True)
        self._build_controls(controls)
        self._build_monitor(monitor)

    def _build_controls(self, parent: tk.Misc) -> None:
        footer = tk.Frame(parent, bg=FIELD)
        footer.pack(side="bottom", fill="x", padx=10, pady=10)
        for column in range(2):
            footer.grid_columnconfigure(column, weight=1)
        self.run_button = self._button(
            footer, "Run Vertical-Axis Case", self._run, primary=True
        )
        self.run_button.grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=9, pady=(8, 4)
        )
        self.dry_button = self._button(footer, "Parameter Check", self._dry_run)
        self.dry_button.grid(
            row=1, column=0, sticky="ew", padx=(9, 3), pady=(0, 4)
        )
        self.stop_button = self._button(footer, "Stop", self._stop)
        self.stop_button.configure(state="disabled")
        self.stop_button.grid(
            row=1, column=1, sticky="ew", padx=(3, 9), pady=(0, 4)
        )
        inspect = tk.Frame(footer, bg=FIELD)
        inspect.grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=9, pady=(0, 8)
        )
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

        canvas = tk.Canvas(parent, bg=PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        body = tk.Frame(canvas, bg=PANEL)
        window = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(window, width=event.width),
        )
        self._label(body, "Rotor and Run Parameters", 14, TEXT, bold=True).pack(
            anchor="w", padx=12, pady=(12, 8)
        )
        groups = (
            (
                "H-ROTOR",
                (
                    ("diameter", "Rotor diameter", "m"),
                    ("blade_height", "Blade height", "m"),
                    ("blade_count", "Blade count", "blades"),
                    ("chord", "Blade chord", "m"),
                    ("thickness_ratio", "Thickness ratio", "t/c"),
                ),
            ),
            (
                "SUPPORT STRUCTURE",
                (
                    ("support_levels", "Support levels", "levels"),
                    ("support_radius", "Support radius", "m"),
                    ("rotor_bottom", "Rotor bottom height", "m"),
                ),
            ),
            (
                "OPERATING POINT",
                (
                    ("wind", "Wind speed", "m/s"),
                    ("wave_height", "Wave height", "m"),
                    ("wave_period", "Wave period", "s"),
                    ("tip_speed_ratio", "Tip-speed ratio", "lambda"),
                    ("rated_power_mw", "Rated power", "MW"),
                ),
            ),
            (
                "COMPUTE",
                (
                    ("target_cells", "Target cells", "cells"),
                    ("max_iterations", "Iteration limit", "steps"),
                    ("ranks", "MPI ranks", "cores"),
                ),
            ),
        )
        for title, fields in groups:
            group = tk.Frame(
                body,
                bg=FIELD,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            group.pack(fill="x", padx=12, pady=(0, 8))
            self._label(group, title, 10, BLUE, bold=True).pack(
                anchor="w", padx=9, pady=(7, 2)
            )
            for key, title_text, unit in fields:
                row = tk.Frame(group, bg=FIELD)
                row.pack(fill="x", padx=9, pady=(0, 7))
                self._label(row, title_text, 8, MUTED).pack(anchor="w")
                line = tk.Frame(row, bg=FIELD)
                line.pack(fill="x", pady=(2, 0))
                entry = tk.Entry(
                    line,
                    textvariable=self.variables[key],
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
                self._label(line, unit, 8, "#64748b").pack(
                    side="left", padx=(6, 0)
                )

    def _build_monitor(self, parent: tk.Misc) -> None:
        top = tk.Frame(parent, bg=PANEL)
        top.pack(fill="x", padx=14, pady=(12, 4))
        self._label(top, "Vertical-Axis Status", 14, TEXT, bold=True).pack(side="left")
        self.case_label = self._label(top, "Not started", 8, MUTED)
        self.case_label.pack(side="right")
        self.status_line = self._label(parent, "Teaching mode is ready", 9, MUTED)
        self.status_line.pack(anchor="w", padx=14, pady=(0, 6))
        self.progress = ttk.Progressbar(
            parent,
            maximum=100,
            value=0,
            style="FWF.Horizontal.TProgressbar",
        )
        self.progress.pack(fill="x", padx=14, pady=(0, 7))

        head = tk.Frame(parent, bg=PANEL)
        head.pack(fill="x", padx=14, pady=(0, 3))
        self._label(head, "H-rotor Parametric Preview", 10, TEXT, bold=True).pack(
            side="left"
        )
        self._button(head, "Reset View", self._reset_view).pack(side="right")
        self.canvas = tk.Canvas(
            parent,
            bg="#081018",
            height=300,
            highlightbackground=LINE,
            highlightthickness=1,
            cursor="fleur",
        )
        self.canvas.pack(fill="x", padx=13, pady=(0, 8))
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda _event: self._zoom(1.12))
        self.canvas.bind("<Button-5>", lambda _event: self._zoom(0.89))

        log_head = tk.Frame(parent, bg=PANEL)
        log_head.pack(fill="x", padx=14, pady=(1, 3))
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
            pady=7,
        )
        self.log.pack(fill="both", expand=True, padx=13, pady=(0, 12))
        self.log.configure(state="disabled")

    def _set_mode(self, mode: str) -> None:
        self.mode.set(mode)
        self.mode_note.configure(text=MODE_NOTES[mode])
        for value, button in self.mode_buttons.items():
            active = value == mode
            button.configure(
                bg=BLUE if active else PANEL_2,
                fg="#07111c" if active else MUTED,
                activebackground="#7dbdff" if active else "#223247",
                activeforeground="#07111c" if active else TEXT,
            )
        self.status_line.configure(
            text=f"Mode: {MODE_LABELS[mode]}",
            fg=GREEN if mode == "vertical_teaching" else AMBER,
        )

    def _request(self) -> dict:
        values = {
            key: variable.get().strip()
            for key, variable in self.variables.items()
        }
        numeric = {
            key: float(value) for key, value in values.items()
        }
        numeric["blade_count"] = int(numeric["blade_count"])
        numeric["support_levels"] = int(numeric["support_levels"])
        numeric["target_cells"] = int(numeric["target_cells"])
        numeric["max_iterations"] = int(numeric["max_iterations"])
        numeric["ranks"] = int(numeric["ranks"])
        if numeric["blade_count"] < 2 or numeric["blade_count"] > 6:
            raise ValueError("Blade count must be between 2 and 6")
        if numeric["support_levels"] < 1 or numeric["support_levels"] > 4:
            raise ValueError("Support levels must be between 1 and 4")
        if numeric["target_cells"] < 20000:
            raise ValueError("Vertical-axis target cells must be at least 20000")
        if self.mode.get() == "vertical_teaching" and numeric["target_cells"] > 300000:
            raise ValueError("Teaching mode is limited to 300000 cells")
        return {
            **numeric,
            "mode": self.mode.get(),
            "output_root": str(RESULT_ROOT),
        }

    def _start(self, dry_run: bool) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        try:
            payload = self._request()
        except ValueError as error:
            messagebox.showerror("Invalid Parameters", str(error), parent=self)
            return
        REQUEST_ROOT.mkdir(parents=True, exist_ok=True)
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        request_path = REQUEST_ROOT / (
            f"vawt_{datetime.now():%Y%m%d_%H%M%S}.json"
        )
        request_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        bridge = FWF_HOME / "gui" / "vawt_bridge.py"
        vertical_python = FWF_HOME / "gui" / "vertical_patch"
        vertical_lib = vertical_python / "openfoam_lib"
        inside = (
            "set +u; . /opt/openfoam12/etc/bashrc; set -u; "
            f"export PYTHONPATH={shlex.quote(str(vertical_python))}:/opt/fwf/app; "
            f"export FOAM_USER_LIBBIN={shlex.quote(str(vertical_lib))}; "
            'export LD_LIBRARY_PATH="$FOAM_USER_LIBBIN:${LD_LIBRARY_PATH:-}"; '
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
            command.extend(["--env", f"XAUTHORITY={os.environ['XAUTHORITY']}"])
        command.extend(
            [
                str(FWF_HOME / "lib" / "fwf-linux-x86_64.sif"),
                "/bin/bash",
                "-lc",
                inside,
            ]
        )
        self.case_dir = None
        self.progress.configure(value=0)
        self.status_line.configure(
            text="Preparing vertical-axis job...",
            fg=AMBER,
        )
        self.run_button.configure(state="disabled")
        self.dry_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._append(f"Starting {MODE_LABELS[self.mode.get()]}: {request_path}")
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
            target=self._reader,
            name="vawt-gui-reader",
            daemon=True,
        ).start()
        self._schedule_poll()

    def _run(self) -> None:
        self._start(False)

    def _dry_run(self) -> None:
        self._start(True)

    def _reader(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            text = line.rstrip()
            self.events.put(("line", text))
            if text.startswith("CASE_DIR="):
                self.case_dir = Path(text.split("=", 1)[1])
        code = process.wait()
        self.events.put(("exit", str(code)))

    def _schedule_poll(self) -> None:
        if self._poll_job is None:
            self._poll_job = self.after(800, self._poll_status)

    def _poll_status(self) -> None:
        self._poll_job = None
        if self.case_dir is None:
            if self.process is not None and self.process.poll() is None:
                self._schedule_poll()
            return
        try:
            status = json.loads(
                (self.case_dir / "job_status.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            status = {}
        progress = status.get("progress")
        percent = (
            int(max(0.0, min(1.0, float(progress))) * 100)
            if isinstance(progress, (int, float))
            else 0
        )
        self.progress.configure(value=percent)
        self.status_line.configure(
            text=(
                f"{status.get('state', 'running')} · {percent}% · "
                f"{status.get('stage', 'Waiting for status')}"
            ),
            fg=GREEN if status.get("state") == "succeeded" else RED if status.get("state") == "failed" else AMBER,
        )
        if self.process is not None and self.process.poll() is None:
            self._schedule_poll()

    def _drain_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "line":
                    self._append(value)
                    if value.startswith("PROGRESS="):
                        try:
                            fraction, stage = value.split("=", 1)[1].split("|", 1)
                            self.progress.configure(value=float(fraction) * 100)
                            self.status_line.configure(text=stage, fg=AMBER)
                        except (ValueError, IndexError):
                            pass
                elif kind == "exit":
                    code = int(value)
                    self.run_button.configure(state="normal")
                    self.dry_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.status_line.configure(
                        text=f"Job finished with exit code {code}",
                        fg=GREEN if code == 0 else RED,
                    )
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(120, self._drain_events)

    def _stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        if self.case_dir is not None:
            try:
                status = json.loads(
                    (self.case_dir / "job_status.json").read_text(encoding="utf-8")
                )
                for key in ("pid", "supervisor_pid"):
                    pid = status.get(key)
                    if isinstance(pid, int) and pid > 1:
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except OSError:
                            pass
            except (OSError, ValueError):
                pass
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except OSError:
            pass
        self._append("Stop signal sent.")

    def _append(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{stamp}] {text}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _quick_case(self) -> Path | None:
        if self.case_dir is not None and self.case_dir.is_dir():
            return self.case_dir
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
                parent=self,
            )
            return
        try:
            subprocess.Popen(["xdg-open", str(artifact)])
        except OSError as error:
            messagebox.showerror("Cannot Open Image", str(error), parent=self)
            return
        self._append(f"Opening {artifact.name}")

    def _open_quick_result(self) -> None:
        case_dir = self._quick_case()
        target = case_dir if case_dir is not None else RESULT_ROOT
        try:
            target.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["xdg-open", str(target)])
        except OSError as error:
            messagebox.showerror("Cannot Open Result Folder", str(error), parent=self)
            return
        self._append(f"Opening result folder: {target}")

    def _drag_start(self, event) -> None:
        self._drag = (event.x, event.y, self.model_yaw, self.model_pitch)

    def _drag_move(self, event) -> None:
        origin = getattr(self, "_drag", None)
        if origin is None:
            return
        self.model_yaw = (origin[2] + (event.x - origin[0]) * 0.45) % 360.0
        self.model_pitch = max(
            -75.0,
            min(75.0, origin[3] + (event.y - origin[1]) * 0.3),
        )
        self._draw_model()

    def _wheel(self, event) -> None:
        self._zoom(1.12 if event.delta > 0 else 0.89)

    def _zoom(self, factor: float) -> None:
        self.model_zoom = max(0.45, min(2.4, self.model_zoom * factor))
        self._draw_model()

    def _reset_view(self) -> None:
        self.model_yaw = -38.0
        self.model_pitch = 20.0
        self.model_zoom = 1.0
        self._draw_model()

    def _as_float(self, key: str, default: float) -> float:
        try:
            return float(self.variables[key].get())
        except ValueError:
            return default

    def _draw_model(self) -> None:
        self.canvas.delete("all")
        width = max(200, self.canvas.winfo_width())
        height = max(160, self.canvas.winfo_height())
        diameter = self._as_float("diameter", 38.0)
        radius = diameter / 2.0
        blade_height = self._as_float("blade_height", 62.0)
        bottom = self._as_float("rotor_bottom", 18.0)
        levels = int(self._as_float("support_levels", 3))
        chord = self._as_float("chord", 2.6)
        blades = int(self._as_float("blade_count", 3))
        segments: list[tuple[tuple[float, float, float], tuple[float, float, float], str, int, bool]] = []

        def add(a, b, color="#a9b9ca", line_width=1, dash=False):
            segments.append((a, b, color, line_width, dash))

        extent = max(radius * 2.8, 80.0)
        for fraction in (-1.0, -0.5, 0.0, 0.5, 1.0):
            offset = fraction * extent
            add((-extent, offset, 0), (extent, offset, 0), "#214152", 1, True)
            add((offset, -extent, 0), (offset, extent, 0), "#214152", 1, True)
        add((-radius, 0, 0), (-radius, 0, bottom + blade_height + 8), "#93a7b8", 3)
        add((radius, 0, 0), (radius, 0, bottom + blade_height + 8), "#93a7b8", 3)
        shaft_radius = max(1.0, radius * 0.06)
        for index in range(12):
            angle0 = 2 * math.pi * index / 12
            angle1 = 2 * math.pi * (index + 1) / 12
            add(
                (shaft_radius * math.cos(angle0), shaft_radius * math.sin(angle0), 0),
                (shaft_radius * math.cos(angle1), shaft_radius * math.sin(angle1), 0),
                BLUE,
            )
            add(
                (shaft_radius * math.cos(angle0), shaft_radius * math.sin(angle0), 0),
                (shaft_radius * math.cos(angle0), shaft_radius * math.sin(angle0), bottom + blade_height),
                "#8da1b5",
            )
        level_heights = [
            bottom + blade_height * (index + 1) / (levels + 1)
            for index in range(levels)
        ]
        for blade_index in range(blades):
            angle = 2 * math.pi * blade_index / blades
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            tangent_x = -math.sin(angle) * chord / 2
            tangent_y = math.cos(angle) * chord / 2
            for z in (bottom, bottom + blade_height):
                add((x - tangent_x, y - tangent_y, z), (x + tangent_x, y + tangent_y, z), TEXT)
            add((x - tangent_x, y - tangent_y, bottom), (x - tangent_x, y - tangent_y, bottom + blade_height), TEXT, 3)
            add((x + tangent_x, y + tangent_y, bottom), (x + tangent_x, y + tangent_y, bottom + blade_height), TEXT, 3)
            for z in level_heights:
                add((0, 0, z), (x, y, z), "#6f8297", 2)

        yaw = math.radians(self.model_yaw)
        pitch = math.radians(self.model_pitch)

        def project(point):
            x, y, z = point
            x1 = x * math.cos(yaw) - y * math.sin(yaw)
            y1 = x * math.sin(yaw) + y * math.cos(yaw)
            y2 = y1 * math.cos(pitch) - z * math.sin(pitch)
            z2 = y1 * math.sin(pitch) + z * math.cos(pitch)
            return x1, y2, z2

        projected = [(project(a), project(b), color, line_width, dash) for a, b, color, line_width, dash in segments]
        xs = [point[0] for pair in projected for point in pair[:2]]
        ys = [-point[2] for pair in projected for point in pair[:2]]
        scale = min(
            (width - 52) / max(1.0, max(xs) - min(xs)),
            (height - 56) / max(1.0, max(ys) - min(ys)),
        ) * self.model_zoom
        cx = width / 2 - (min(xs) + max(xs)) / 2 * scale
        cy = height / 2 - (min(ys) + max(ys)) / 2 * scale
        for a, b, color, line_width, dash in projected:
            self.canvas.create_line(
                cx + a[0] * scale,
                cy - a[2] * scale,
                cx + b[0] * scale,
                cy - b[2] * scale,
                fill=color,
                width=line_width,
                dash=(4, 5) if dash else (),
            )
        self.canvas.create_rectangle(0, 0, width, 24, fill="#0d1822", outline="")
        self.canvas.create_text(
            12,
            12,
            anchor="w",
            text="H-ROTOR VAWT / PARAMETRIC PREVIEW",
            fill=BLUE,
            font=("TkDefaultFont", 9, "bold"),
        )
        self.canvas.create_text(
            12,
            height - 10,
            anchor="sw",
            text=f"D {diameter:g} m · H {blade_height:g} m · {blades} blades · TSR {self.variables['tip_speed_ratio'].get()}",
            fill=MUTED,
            font=("TkDefaultFont", 8),
        )
        self.canvas.create_text(
            width - 10,
            height - 10,
            anchor="se",
            text="Drag to rotate · Wheel to zoom",
            fill="#60768d",
            font=("TkDefaultFont", 8),
        )

    def _close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            if not messagebox.askyesno(
                "Job Running",
                "Closing this window does not stop the vertical-axis job. Close anyway?",
                parent=self,
            ):
                return
        self.destroy()
