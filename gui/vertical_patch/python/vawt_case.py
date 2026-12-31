"""VAWT case orchestration: C-core loads plus an OpenFOAM flow-field plugin."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .atomic_io import locked_file, write_json_atomic, write_text_atomic
from .mesh_acceptance import checkmesh_quality
from .openfoam_adapter import run_openfoam_command, run_openfoam_command_streaming
from .postprocess import render_case_images
from .vawt_core import VawtSolver
from .vawt_geometry import VawtRotorParameters
from .vawt_mesh import MESH_TARGET_MAX, MESH_TARGET_MIN, build_vawt_mesh


VAWT_MESH_IMAGE = "vawt_mesh.png"
VAWT_WAKE_IMAGE = "vawt_wake.png"
VAWT_TORQUE_IMAGE = "vawt_torque.png"
VAWT_RESULTS = "vawt_results.json"


@dataclass(frozen=True)
class VawtCaseSpec:
    study_mode: str = "vertical_teaching"
    wind_ms: float = 11.4
    wind_shear_alpha: float = 0.14
    wave_height_m: float = 2.0
    wave_period_s: float = 8.0
    rho_air: float = 1.225
    rho_water: float = 1025.0
    gravity: float = 9.81
    rated_power_w: float = 1_500_000.0
    cut_in_ms: float = 3.0
    cut_out_ms: float = 25.0
    target_cells: int = 2_400_000
    ranks: int = 8
    azimuth_deg: float = 0.0
    tip_speed_ratio: float = 2.5
    solve_cfd: bool = True
    max_iterations: int = 240
    params: VawtRotorParameters = VawtRotorParameters()

    def __post_init__(self) -> None:
        if self.study_mode not in {
            "vertical_teaching",
            "vertical_real",
            "vertical_alm",
        }:
            raise ValueError("unsupported VAWT study mode")
        if self.study_mode == "vertical_teaching":
            if int(self.target_cells) > 300_000:
                object.__setattr__(
                    self,
                    "target_cells",
                    min(260_000, int(self.target_cells)),
                )
            if not MESH_TARGET_MIN <= int(self.target_cells) <= 300_000:
                raise ValueError("teaching target_cells must be 20k..300k")
        elif not MESH_TARGET_MIN <= int(self.target_cells) <= MESH_TARGET_MAX:
            raise ValueError("real target_cells must be 20k..3M")
        if self.wind_ms <= 0.0 or self.rho_air <= 0.0:
            raise ValueError("wind and air density must be positive")
        if not 1 <= int(self.ranks) <= 64:
            raise ValueError("ranks must be between 1 and 64")
        if not 1 <= int(self.max_iterations) <= 5000:
            raise ValueError("max_iterations must be between 1 and 5000")
        if not math.isfinite(float(self.azimuth_deg)):
            raise ValueError("azimuth must be finite")
        if not math.isfinite(float(self.tip_speed_ratio)) or self.tip_speed_ratio <= 0:
            raise ValueError("tip_speed_ratio must be positive and finite")

    def canonical_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["params"] = asdict(self.params)
        return payload

    def run_key(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "VawtCaseSpec":
        raw_params = payload.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise ValueError("vawt_input params must be an object")
        allowed = {
            field
            for field in VawtRotorParameters.__dataclass_fields__
        }
        params = {
            key: value
            for key, value in raw_params.items()
            if key in allowed and value is not None
        }
        return cls(
            study_mode=str(payload.get("study_mode", "vertical_teaching")),
            wind_ms=float(payload.get("wind_ms", 11.4)),
            wind_shear_alpha=float(payload.get("wind_shear_alpha", 0.14)),
            wave_height_m=float(payload.get("wave_height_m", 2.0)),
            wave_period_s=float(payload.get("wave_period_s", 8.0)),
            rho_air=float(payload.get("rho_air", 1.225)),
            rho_water=float(payload.get("rho_water", 1025.0)),
            gravity=float(payload.get("gravity", 9.81)),
            rated_power_w=float(payload.get("rated_power_w", 1_500_000.0)),
            cut_in_ms=float(payload.get("cut_in_ms", 3.0)),
            cut_out_ms=float(payload.get("cut_out_ms", 25.0)),
            target_cells=int(payload.get("target_cells", 2_400_000)),
            ranks=int(payload.get("ranks", 8)),
            azimuth_deg=float(payload.get("azimuth_deg", 0.0)),
            tip_speed_ratio=float(payload.get("tip_speed_ratio", 2.5)),
            solve_cfd=bool(payload.get("solve_cfd", True)),
            max_iterations=int(payload.get("max_iterations", 240)),
            params=VawtRotorParameters(**params),
        )


def write_status(case: Path, payload: dict | None = None, **fields: Any) -> None:
    case.mkdir(parents=True, exist_ok=True)
    target = case / "job_status.json"
    with locked_file(target):
        data: dict[str, Any] = {}
        if target.exists():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    data.update(existing)
            except (OSError, ValueError):
                pass
        if payload:
            data.update(payload)
        data.update(fields)
        data["updated_at_epoch"] = time.time()
        write_json_atomic(target, data, lock=False)


def _foam_file(class_name: str, object_name: str, body: str, location: str) -> str:
    return (
        "FoamFile\n"
        "{\n"
        "    format ascii;\n"
        f"    class {class_name};\n"
        f"    location \"{location}\";\n"
        f"    object {object_name};\n"
        "}\n\n"
        + body
    )


def _write_solver_case(case: Path, spec: VawtCaseSpec, thickness: float) -> None:
    zero = case / "0"
    zero.mkdir(parents=True, exist_ok=True)
    (case / f"{case.name}.foam").write_bytes(b"")
    patch_walls = "|".join(
        f"blade_{index}" for index in range(1, spec.params.blade_count + 1)
    )
    wind = float(spec.wind_ms)
    (zero / "U").write_text(
        _foam_file(
            "volVectorField",
            "U",
            "dimensions [0 1 -1 0 0 0 0];\n"
            f"internalField uniform ({wind:g} 0 0);\n"
            "boundaryField\n"
            "{\n"
            "    inlet { type fixedValue; value uniform "
            f"({wind:g} 0 0); }}\n"
            "    outlet { type inletOutlet; inletValue uniform (0 0 0); "
            f"value uniform ({wind:g} 0 0); }}\n"
            '    "(top|bottom)" { type slip; }\n'
            '    "(front|back)" { type empty; }\n'
            f'    "({patch_walls})" {{ type noSlip; }}\n'
            "}\n",
            "0",
        ),
        encoding="utf-8",
    )
    (zero / "p").write_text(
        _foam_file(
            "volScalarField",
            "p",
            "dimensions [0 2 -2 0 0 0 0];\n"
            "internalField uniform 0;\n"
            "boundaryField\n"
            "{\n"
            "    inlet { type zeroGradient; }\n"
            "    outlet { type fixedValue; value uniform 0; }\n"
            '    "(top|bottom|' + patch_walls + ')" { type zeroGradient; }\n'
            '    "(front|back)" { type empty; }\n'
            "}\n",
            "0",
        ),
        encoding="utf-8",
    )
    (case / "constant" / "physicalProperties").write_text(
        _foam_file(
            "dictionary",
            "physicalProperties",
            "viscosityModel constant;\n"
            "nu 1.5e-05;\n",
            "constant",
        ),
        encoding="utf-8",
    )
    (case / "constant" / "momentumTransport").write_text(
        _foam_file(
            "dictionary",
            "momentumTransport",
            "simulationType RAS;\n\n"
            "RAS\n"
            "{\n"
            "    model kOmegaSST;\n"
            "    turbulence on;\n"
            "    printCoeffs on;\n"
            "}\n",
            "constant",
        ),
        encoding="utf-8",
    )
    intensity = 0.08
    k_value = 1.5 * (intensity * wind) ** 2
    length_scale = max(1.0, 0.1 * spec.params.diameter)
    omega_value = math.sqrt(k_value) / (0.09**0.25 * length_scale)
    (zero / "k").write_text(
        _foam_file(
            "volScalarField",
            "k",
            "dimensions [0 2 -2 0 0 0 0];\n"
            f"internalField uniform {k_value:g};\n"
            "boundaryField\n"
            "{\n"
            f"    inlet {{ type fixedValue; value uniform {k_value:g}; }}\n"
            "    outlet { type inletOutlet; inletValue uniform "
            f"{k_value:g}; value uniform {k_value:g}; }}\n"
            '    "(top|bottom)" { type zeroGradient; }\n'
            '    "(front|back)" { type empty; }\n'
            f'    "({patch_walls})" {{ type kqRWallFunction; value uniform {k_value:g}; }}\n'
            "}\n",
            "0",
        ),
        encoding="utf-8",
    )
    (zero / "omega").write_text(
        _foam_file(
            "volScalarField",
            "omega",
            "dimensions [0 0 -1 0 0 0 0];\n"
            f"internalField uniform {omega_value:g};\n"
            "boundaryField\n"
            "{\n"
            f"    inlet {{ type fixedValue; value uniform {omega_value:g}; }}\n"
            "    outlet { type inletOutlet; inletValue uniform "
            f"{omega_value:g}; value uniform {omega_value:g}; }}\n"
            '    "(top|bottom)" { type zeroGradient; }\n'
            '    "(front|back)" { type empty; }\n'
            f'    "({patch_walls})" {{ type omegaWallFunction; value uniform {omega_value:g}; }}\n'
            "}\n",
            "0",
        ),
        encoding="utf-8",
    )
    (zero / "nut").write_text(
        _foam_file(
            "volScalarField",
            "nut",
            "dimensions [0 2 -1 0 0 0 0];\n"
            "internalField uniform 0;\n"
            "boundaryField\n"
            "{\n"
            '    "(inlet|outlet)" { type calculated; value uniform 0; }\n'
            '    "(top|bottom)" { type zeroGradient; }\n'
            '    "(front|back)" { type empty; }\n'
            f'    "({patch_walls})" {{ type nutkWallFunction; value uniform 0; }}\n'
            "}\n",
            "0",
        ),
        encoding="utf-8",
    )
    system = case / "system"
    (system / "fvSchemes").write_text(
        _foam_file(
            "dictionary",
            "fvSchemes",
            "ddtSchemes { default steadyState; }\n"
            "gradSchemes { default Gauss linear; }\n"
            "divSchemes\n"
            "{\n"
            "    default none;\n"
            "    div(phi,U) Gauss limitedLinearV 1;\n"
            "    div(phi,k) Gauss limitedLinear 1;\n"
            "    div(phi,omega) Gauss limitedLinear 1;\n"
            "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n"
            "}\n"
            "laplacianSchemes { default Gauss linear corrected; }\n"
            "interpolationSchemes { default linear; }\n"
            "snGradSchemes { default corrected; }\n"
            "wallDist { method meshWave; }\n",
            "system",
        ),
        encoding="utf-8",
    )
    (system / "fvSolution").write_text(
        _foam_file(
            "dictionary",
            "fvSolution",
            "solvers\n"
            "{\n"
            "    p { solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }\n"
            "    U { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "    k { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "    omega { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "}\n"
            "SIMPLE\n"
            "{\n"
            "    nNonOrthogonalCorrectors 2;\n"
            "    consistent yes;\n"
            "    residualControl { p 1e-4; U 1e-5; }\n"
            "}\n"
            "relaxationFactors\n"
            "{\n"
            "    equations { U 0.7; k 0.7; omega 0.7; }\n"
            "}\n",
            "system",
        ),
        encoding="utf-8",
    )
    (system / "controlDict").write_text(
        _foam_file(
            "dictionary",
            "controlDict",
            "application foamRun;\n"
            "startFrom startTime;\n"
            "startTime 0;\n"
            "stopAt endTime;\n"
            f"endTime {int(spec.max_iterations)};\n"
            "deltaT 1;\n"
            "writeControl runTime;\n"
            f"writeInterval {max(1, int(spec.max_iterations) // 4)};\n"
            "purgeWrite 2;\n"
            "writeFormat ascii;\n"
            "writePrecision 8;\n"
            "writeCompression off;\n"
            "timeFormat general;\n"
            "timePrecision 6;\n"
            "runTimeModifiable true;\n"
            "functions\n"
            "{\n"
            "    forces\n"
            "    {\n"
            "        type forces;\n"
            "        libs (\"libforces.so\");\n"
            f"        patches ({patch_walls.replace('|', ' ')});\n"
            "        rho rhoInf;\n"
            f"        rhoInf {spec.rho_air:g};\n"
            "        CofR (0 0 0);\n"
            "        writeControl timeStep;\n"
            "        writeInterval 1;\n"
            "    }\n"
            "}\n",
            "system",
        ),
        encoding="utf-8",
    )


def _solver_inputs(spec: VawtCaseSpec) -> dict[str, float]:
    support_area = (
        spec.params.blade_count
        * spec.params.support_level_count
        * (spec.params.rotor_radius - spec.params.shaft_radius)
        * (2.0 * spec.params.support_radius)
    )
    return {
        "wind_speed": spec.wind_ms,
        "rotor_radius": spec.params.rotor_radius,
        "blade_height": spec.params.blade_height,
        "chord": spec.params.chord,
        "blade_count": spec.params.blade_count,
        "rho_air": spec.rho_air,
        "pitch_deg": spec.params.pitch_deg,
        "tip_speed_ratio": spec.tip_speed_ratio,
        "support_drag_coefficient": 0.7,
        "support_area": support_area,
        "platform_pitch_deg": 0.0,
        "platform_pitch_amplitude_deg": (
            0.0
            if spec.study_mode == "vertical_teaching"
            else min(6.0, 0.8 * spec.wave_height_m)
        ),
        "wave_period": spec.wave_period_s,
        "rated_power_w": spec.rated_power_w,
        "cut_in": spec.cut_in_ms,
        "cut_out": spec.cut_out_ms,
    }


def _write_result_csv(case: Path, samples: tuple[dict[str, float], ...]) -> None:
    fields = list(samples[0]) if samples else []
    text = ",".join(fields) + "\n"
    text += "".join(
        ",".join(f"{row[field]:.9g}" for field in fields) + "\n"
        for row in samples
    )
    (case / "vawt_azimuth.csv").write_text(text, encoding="utf-8")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _write_torque_plot(
    case: Path,
    samples: tuple[dict[str, float], ...],
    summary: dict[str, float | int],
) -> Path:
    width, height = 1200, 720
    image = Image.new("RGB", (width, height), (8, 16, 24))
    draw = ImageDraw.Draw(image)
    title_font = _font(30, True)
    text_font = _font(20)
    draw.text((58, 38), "VAWT AZIMUTHAL LOAD", fill="#edf5ff", font=title_font)
    draw.text(
        (58, 82),
        (
            f"Cp {float(summary['cp']):.3f} · "
            f"CT {float(summary['ct']):.3f} · "
            f"P {float(summary['power_w']) / 1e6:.3f} MW · "
            f"lateral {float(summary['lateral_force_n']) / 1e3:.1f} kN"
        ),
        fill="#8fb3c9",
        font=text_font,
    )
    left, right, top, bottom = 82, 1130, 150, 640
    draw.line((left, bottom, right, bottom), fill="#365267", width=2)
    draw.line((left, top, left, bottom), fill="#365267", width=2)
    values = [float(row["torque"]) for row in samples]
    minimum, maximum = min(values), max(values)
    span = max(maximum - minimum, 1.0)
    points = []
    for index, value in enumerate(values):
        x = left + (right - left) * index / max(1, len(values) - 1)
        y = bottom - (value - minimum) / span * (bottom - top - 20) - 10
        points.append((x, y))
    draw.line(points, fill="#5ab7ee", width=3, joint="curve")
    for index in range(5):
        angle = 72 * index
        x = left + (right - left) * angle / 360.0
        draw.line((x, bottom, x, bottom + 7), fill="#597589", width=2)
        draw.text((x - 12, bottom + 13), f"{angle}°", fill="#7893a8", font=text_font)
    draw.text(
        (left, bottom + 54),
        "Rotor torque through one revolution · C/DMS solver",
        fill="#7893a8",
        font=text_font,
    )
    path = case / VAWT_TORQUE_IMAGE
    image.save(path)
    return path


def _write_teaching_flow(
    case: Path,
    params: VawtRotorParameters,
    wind: float,
) -> Path:
    width, height = 1200, 760
    image = Image.new("RGB", (width, height), (7, 15, 24))
    draw = ImageDraw.Draw(image)
    x = np.linspace(-2.5, 4.5, 640)
    y = np.linspace(-2.2, 2.2, 420)
    xx, yy = np.meshgrid(x, y)
    deficit = np.zeros_like(xx)
    for index in range(params.blade_count):
        angle = 2.0 * math.pi * index / params.blade_count
        bx, by = math.cos(angle), math.sin(angle)
        deficit += 0.34 * np.exp(
            -((xx - bx) ** 2) / 0.055 - ((yy - by) ** 2) / 0.24
        )
        wake = np.clip((xx - bx) / 2.8, 0.0, 1.0)
        deficit += 0.11 * wake * np.exp(
            -((yy - by * 0.65) ** 2) / 0.35
        )
    speed = np.clip(1.0 - deficit, 0.35, 1.1)
    colors = (
        np.stack(
            [
                0.06 + speed * 0.16,
                0.24 + speed * 0.42,
                0.36 + speed * 0.55,
            ],
            axis=2,
        )
        * 255
    ).astype(np.uint8)
    chart = Image.fromarray(colors, "RGB").resize((1000, 560))
    image.paste(chart, (100, 120))
    draw.text(
        (100, 54),
        "VAWT LOW-ORDER FLOW MAP · C/DMS",
        fill="#eef7ff",
        font=_font(30, True),
    )
    draw.text(
        (100, 90),
        f"U∞ {wind:g} m/s · fixed-azimuth visualization · actual CFD available in real mode",
        fill="#8fb3c9",
        font=_font(18),
    )
    path = case / VAWT_WAKE_IMAGE
    image.save(path)
    return path


def _mesh_quality_from_log(log: str, cells: int) -> dict[str, Any]:
    metrics = checkmesh_quality(log)
    warnings = []
    if metrics.get("max_non_orthogonality", 0.0) > 65.0:
        warnings.append("non-orthogonality above 65 deg")
    if metrics.get("max_skewness", 0.0) > 4.0:
        warnings.append("skewness above 4")
    if metrics.get("negative_volume_cells", 0) > 0:
        warnings.append("negative-volume cells")
    return {
        **metrics,
        "cells": int(cells),
        "quality": (
            "Mesh OK"
            if metrics.get("standard_ok") and not warnings
            else "; ".join(warnings) or "Mesh CHECK"
        ),
        "quality_ok": bool(metrics.get("standard_ok")) and not warnings,
    }


def _read_force_summary(case: Path) -> dict[str, float]:
    files = sorted(
        (case / "postProcessing" / "forces").glob("*/forces.dat"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not files:
        return {}
    rows = [
        line.split()
        for line in files[0].read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not rows:
        return {}
    latest = rows[-1]
    try:
        fx = float(latest[1].strip("()"))
        fy = float(latest[2].strip("()"))
    except (IndexError, ValueError):
        return {}
    return {"cfd_force_x_n": fx, "cfd_force_y_n": fy}


def run_vawt_case(
    case: Path,
    *,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    case = Path(case).resolve()
    spec = VawtCaseSpec.from_payload(
        json.loads((case / "vawt_input.json").read_text(encoding="utf-8"))
    )
    run_key = spec.run_key()
    write_text_atomic(case / "run_key.txt", run_key)
    results: dict[str, Any] = {}
    started = time.perf_counter()

    def report(progress_value: float, stage: str) -> None:
        write_status(
            case,
            state="running",
            mode=spec.study_mode,
            stage=stage,
            progress=float(progress_value),
            run_key=run_key,
        )
        if progress is not None:
            progress(progress_value, stage)

    try:
        report(0.02, "C 内核计算方位角气动载荷")
        solver = VawtSolver()
        solution = solver.solve(_solver_inputs(spec), sample_count=72)
        results.update(
            {
                "solver": "vawt_core_c_dms_v1",
                "summary": solution.summary,
                "geometry": asdict(spec.params),
            }
        )
        _write_result_csv(case, solution.azimuth_samples)
        torque_image = _write_torque_plot(
            case,
            solution.azimuth_samples,
            solution.summary,
        )
        (case / VAWT_RESULTS).write_text(
            json.dumps(
                {**results, "azimuth_samples": solution.azimuth_samples},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        report(0.10, "生成 OpenFOAM VAWT 网格")
        mesh = build_vawt_mesh(
            case,
            spec.params,
            target_cells=(
                min(spec.target_cells, 260_000)
                if spec.study_mode == "vertical_teaching"
                else spec.target_cells
            ),
            azimuth_deg=spec.azimuth_deg,
            progress=lambda fraction, stage: report(0.10 + 0.30 * fraction, stage),
        )
        check = run_openfoam_command(case, ["checkMesh"])
        if check.get("status") == "BLOCKED":
            raise RuntimeError(check.get("reason", "checkMesh unavailable"))
        check_log = str(check.get("stdout_full", ""))
        (case / "log.checkMesh").write_text(check_log, encoding="utf-8")
        mesh_quality = _mesh_quality_from_log(check_log, mesh["cells"])
        if not mesh_quality["quality_ok"]:
            raise RuntimeError(
                "checkMesh did not pass the VAWT acceptance gate: "
                + str(mesh_quality["quality"])
            )
        report(0.45, "写入 incompressibleFluid 算例")
        _write_solver_case(case, spec, float(mesh["thickness_m"]))
        if spec.solve_cfd:
            report(0.52, "OpenFOAM VAWT 固定方位角 RANS")
            solve = run_openfoam_command_streaming(
                case,
                ["foamRun", "-solver", "incompressibleFluid"],
                on_line=lambda line: None,
                timeout=24 * 3600,
            )
            if solve.get("status") == "BLOCKED":
                raise RuntimeError(solve.get("reason", "foamRun unavailable"))
            log = str(solve.get("stdout_full", ""))
            if solve.get("returncode") != 0:
                raise RuntimeError(
                    "foamRun failed\n" + str(solve.get("stdout_tail", ""))
                )
            if re.search(r"FOAM FATAL ERROR|FOAM FATAL IO ERROR", log):
                raise RuntimeError("foamRun returned a fatal OpenFOAM error")
            report(0.80, "生成 VAWT 网格与速度云图")
            blades = [
                f"patch/blade_{index}"
                for index in range(1, spec.params.blade_count + 1)
            ]
            render_case_images(
                case,
                mesh_png=None,
                cloud_png=case / VAWT_WAKE_IMAGE,
                field="U",
                slice_z=0.5 * float(mesh["thickness_m"]),
                mesh_regions=blades,
            )
            results.update(_read_force_summary(case))
        else:
            report(0.72, "生成教学低阶流场图")
            _write_teaching_flow(case, spec.params, spec.wind_ms)
        results.update(
            {
                "study_mode": spec.study_mode,
                "run_key": run_key,
                "mesh": mesh,
                "cells": mesh["cells"],
                "quality": mesh_quality["quality"],
                "quality_ok": mesh_quality["quality_ok"],
                "mesh_metrics": mesh_quality,
                "mesh_image": str(case / VAWT_MESH_IMAGE),
                "wake_image": str(case / VAWT_WAKE_IMAGE),
                "torque_image": str(torque_image),
                "shape": "H-rotor VAWT",
                "thrust_N": float(solution.summary["thrust_n"]),
                "lateral_force_N": float(solution.summary["lateral_force_n"]),
                "power_W": float(solution.summary["power_w"]),
                "cp": float(solution.summary["cp"]),
                "ct": float(solution.summary["ct"]),
                "torque_Nm": float(solution.summary["torque_nm"]),
                "seconds": round(time.perf_counter() - started, 2),
                "field_kind": (
                    "fixed-azimuth steady RANS"
                    if spec.solve_cfd
                    else "C/DMS low-order visualization"
                ),
            }
        )
        (case / VAWT_RESULTS).write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_status(
            case,
            results,
            state="succeeded",
            stage="VAWT 计算完成",
            progress=1.0,
            image=str(case / VAWT_WAKE_IMAGE),
            mesh_image=str(case / VAWT_MESH_IMAGE),
            torque_image=str(torque_image),
            run_key=run_key,
            mode=spec.study_mode,
        )
        return results
    except Exception as error:
        detail = traceback.format_exc()
        (case / "job.log").write_text(detail, encoding="utf-8")
        write_status(
            case,
            state="failed",
            mode=spec.study_mode,
            stage="VAWT 计算失败",
            error=str(error),
            log=str(case / "job.log"),
            run_key=run_key,
            seconds=round(time.perf_counter() - started, 2),
        )
        raise

