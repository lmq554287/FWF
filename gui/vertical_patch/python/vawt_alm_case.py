"""OpenFOAM vertical-axis actuator-line branch.

The legacy turbinesFoam source is loaded as a native fvModel.  The case is
deliberately staged from a small, reproducible template and never reuses a
previous run's time directories.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .openfoam_adapter import run_openfoam_command, run_openfoam_command_streaming
from .postprocess import render_case_images
from .vawt_case import (
    VAWT_MESH_IMAGE,
    VAWT_RESULTS,
    VAWT_TORQUE_IMAGE,
    VAWT_WAKE_IMAGE,
    VawtCaseSpec,
    write_status,
)


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "openfoam_extensions" / "cases" / "vawt_alm_smoke"
ALM_BLADE_ELEMENTS = 24
ALM_GEOMETRY_POINTS = 7
ALM_MIN_Z_CELLS = 16


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _profile_data() -> str:
    return """
        naca0018
        {
            data
            (
                (-180 0 0.020)
                (-12  -0.35 0.020)
                (-8   -0.72 0.018)
                (-4   -0.40 0.014)
                (0     0.00 0.012)
                (4     0.40 0.014)
                (8     0.72 0.018)
                (12    0.35 0.020)
                (180   0 0.020)
            );
        }
"""


def _alm_mesh_layout(
    spec: VawtCaseSpec,
) -> tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]:
    """Return a 3D background domain that contains the complete rotor and wake."""

    radius = float(spec.params.rotor_radius)
    height = float(spec.params.blade_height)
    diameter = 2.0 * radius
    bounds = (
        -4.0 * diameter,
        12.0 * diameter,
        -6.0 * diameter,
        6.0 * diameter,
        float(spec.params.rotor_bottom_z) - diameter,
        float(spec.params.rotor_bottom_z) + height + diameter,
    )
    lengths = (
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4],
    )
    target = max(1, int(spec.target_cells))
    spacing = (math.prod(lengths) / target) ** (1.0 / 3.0)
    counts = [
        max(8, round(length / spacing))
        for length in lengths
    ]
    counts[2] = max(ALM_MIN_Z_CELLS, counts[2])

    xy_scale = math.sqrt(target / max(1, math.prod(counts)))
    counts[0] = max(8, round(counts[0] * xy_scale))
    counts[1] = max(8, round(counts[1] * xy_scale))
    counts = [min(1024, value) for value in counts]
    return bounds, (counts[0], counts[1], counts[2])


def _write_background_mesh(case: Path, spec: VawtCaseSpec) -> None:
    bounds, cells = _alm_mesh_layout(spec)
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    nx, ny, nz = cells
    text = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
    ({x_min:g} {y_min:g} {z_min:g})
    ({x_max:g} {y_min:g} {z_min:g})
    ({x_max:g} {y_max:g} {z_min:g})
    ({x_min:g} {y_max:g} {z_min:g})
    ({x_min:g} {y_min:g} {z_max:g})
    ({x_max:g} {y_min:g} {z_max:g})
    ({x_max:g} {y_max:g} {z_max:g})
    ({x_min:g} {y_max:g} {z_max:g})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)
);

boundary
(
    inlet
    {{
        type patch;
        faces ((0 4 7 3));
    }}
    outlet
    {{
        type patch;
        faces ((1 2 6 5));
    }}
    walls
    {{
        type wall;
        faces ((0 1 5 4) (3 7 6 2));
    }}
    frontAndBack
    {{
        type patch;
        faces ((0 3 2 1) (4 5 6 7));
    }}
);
"""
    (case / "system" / "blockMeshDict").write_text(text, encoding="utf-8")


def _write_model(case: Path, spec: VawtCaseSpec) -> None:
    params = spec.params
    library_name = (
        "libfloatingTurbinesFoam.so"
        if os.name == "posix"
        else "libfloatingTurbinesFoam.dll"
    )
    blade_count = max(1, int(params.blade_count))
    radius = float(params.rotor_radius)
    height = float(params.blade_height)
    chord = float(params.chord)
    z_values = [
        height * i / (ALM_GEOMETRY_POINTS - 1)
        for i in range(ALM_GEOMETRY_POINTS)
    ]
    blades = []
    for index in range(blade_count):
        offset = float(spec.azimuth_deg) + 360.0 * index / blade_count
        rows_for_blade = "\n".join(
            f"                ({z:.6g} {radius:.6g} 0 {chord:.6g} 0.25 {params.pitch_deg:.6g})"
            for z in z_values
        )
        blades.append(
            f"""        blade{index + 1}
        {{
            nElements {ALM_BLADE_ELEMENTS};
            elementProfiles (naca0018);
            azimuthalOffset {offset:.6g};
            elementData
            (
{rows_for_blade}
            );
        }}"""
        )
    text = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvModels;
}}

libs
(
    "{library_name}"
);

rotor
{{
    type            crossFlowTurbineALSource;
    active          on;
    selectionMode   cellSet;
    cellSet         turbine;
    fieldNames      (U);
    origin          (0 0 {params.rotor_bottom_z:g});
    axis            (0 0 1);
    freeStreamVelocity ({spec.wind_ms:g} 0 0);
    tipSpeedRatio   {spec.tip_speed_ratio:g};
    rotorRadius     {radius:g};

    dynamicStall
    {{
        active          off;
        dynamicStallModel LeishmanBeddoes;
    }}

    blades
    {{
{chr(10).join(blades)}
    }}

    profileData
    {{
{_profile_data()}
    }}
}}
"""
    (case / "constant" / "fvModels").write_text(text, encoding="utf-8")


def _write_case_controls(case: Path, spec: VawtCaseSpec) -> None:
    control = case / "system" / "controlDict"
    text = control.read_text(encoding="utf-8")
    text = text.replace(
        "libfloatingTurbinesFoam.dll",
        "libfloatingTurbinesFoam.so" if os.name == "posix" else "libfloatingTurbinesFoam.dll",
    )
    text = re.sub(
        r"application\s+[^;]+;",
        "application     foamRun;",
        text,
        count=1,
    )
    text = re.sub(
        r"endTime\s+[^;]+;",
        f"endTime         {max(1, spec.max_iterations)};",
        text,
        count=1,
    )
    control.write_text(text, encoding="utf-8")

    velocity = case / "0" / "U"
    text = velocity.read_text(encoding="utf-8")
    text = text.replace("uniform (10 0 0)", f"uniform ({spec.wind_ms:g} 0 0)")
    text = text.replace("type            empty;", "type            zeroGradient;")
    velocity.write_text(text, encoding="utf-8")

    pressure = case / "0" / "p"
    text = pressure.read_text(encoding="utf-8")
    text = text.replace("type            empty;", "type            zeroGradient;")
    pressure.write_text(text, encoding="utf-8")


def _prepare_case(case: Path, spec: VawtCaseSpec) -> None:
    case.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        TEMPLATE,
        case,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("postProcessing", "[1-9][0-9]*"),
    )
    shutil.rmtree(case / "postProcessing", ignore_errors=True)
    for child in case.iterdir():
        if not child.is_dir():
            continue
        try:
            time_value = float(child.name)
        except ValueError:
            continue
        if time_value != 0.0:
            shutil.rmtree(child)
    _write_background_mesh(case, spec)
    _write_model(case, spec)
    _write_case_controls(case, spec)


def _read_rotor_csv(case: Path) -> list[dict[str, float]]:
    candidates = sorted(
        case.glob("postProcessing/turbines/*/rotor.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return []
    rows: list[dict[str, float]] = []
    with candidates[0].open(encoding="utf-8", errors="ignore") as stream:
        for row in csv.DictReader(stream):
            try:
                rows.append({key: float(value) for key, value in row.items()})
            except (TypeError, ValueError):
                continue
    return rows


def _render_torque(case: Path, rows: list[dict[str, float]], spec: VawtCaseSpec) -> Path:
    width, height = 1200, 720
    image = Image.new("RGB", (width, height), (8, 16, 24))
    draw = ImageDraw.Draw(image)
    values = [row.get("cq", 0.0) for row in rows]
    if not values:
        values = [0.0]
    title = _font(30, True)
    body = _font(18)
    draw.text((55, 38), "VAWT ACTUATOR-LINE LOAD", fill="#edf5ff", font=title)
    draw.text(
        (55, 82),
        f"τ={spec.tip_speed_ratio:g} · U∞={spec.wind_ms:g} m/s · R={spec.params.rotor_radius:g} m",
        fill="#8fb3c9",
        font=body,
    )
    left, right, top, bottom = 78, 1130, 155, 625
    draw.line((left, bottom, right, bottom), fill="#365267", width=2)
    draw.line((left, top, left, bottom), fill="#365267", width=2)
    low, high = min(values), max(values)
    span = max(high - low, 1e-9)
    points = [
        (
            left + (right - left) * index / max(1, len(values) - 1),
            bottom - (value - low) / span * (bottom - top - 20) - 10,
        )
        for index, value in enumerate(values)
    ]
    if len(points) > 1:
        draw.line(points, fill="#5ab7ee", width=3, joint="curve")
    draw.text(
        (left, bottom + 55),
        "Torque coefficient through the actuator-line run",
        fill="#7893a8",
        font=body,
    )
    path = case / VAWT_TORQUE_IMAGE
    image.save(path)
    return path


def run_vawt_alm_case(
    case: Path,
    *,
    progress=None,
) -> dict[str, Any]:
    case = Path(case).resolve()
    spec = VawtCaseSpec.from_payload(
        json.loads(
            (case / "vawt_input.json").read_text(encoding="utf-8")
        )
    )
    run_key = spec.run_key()
    started = time.perf_counter()

    def report(value: float, stage: str) -> None:
        write_status(
            case,
            state="running",
            mode="vertical_alm",
            stage=stage,
            progress=value,
            run_key=run_key,
        )
        if progress is not None:
            progress(value, stage)

    try:
        report(0.03, "准备 VAWT 致动线算例")
        _prepare_case(case, spec)
        write_status(
            case,
            state="running",
            mode="vertical_alm",
            stage="生成 VAWT 致动线背景网格",
            progress=0.08,
            run_key=run_key,
        )
        mesh_run = run_openfoam_command(case, ["blockMesh"])
        if mesh_run.get("returncode") != 0:
            raise RuntimeError(
                "blockMesh failed\n" + str(mesh_run.get("stderr_tail", ""))
            )
        check = run_openfoam_command(case, ["checkMesh"])
        if check.get("returncode") != 0:
            raise RuntimeError(
                "checkMesh failed\n" + str(check.get("stderr_tail", ""))
            )
        check_log = str(check.get("stdout_full", ""))
        (case / "log.checkMesh").write_text(check_log, encoding="utf-8")
        cells = 0
        for line in check_log.splitlines():
            marker = next(
                (
                    token
                    for token in ("nCells:", "cells:")
                    if token in line
                ),
                None,
            )
            if marker is not None:
                try:
                    cells = int(line.split(marker, 1)[1].strip())
                except (IndexError, ValueError):
                    pass
        report(0.15, "VAWT 致动线求解")
        solve = run_openfoam_command_streaming(
            case,
            ["foamRun", "-solver", "incompressibleFluid"],
            on_line=lambda _line: None,
            timeout=24 * 3600,
        )
        if solve.get("returncode") != 0:
            raise RuntimeError(
                "foamRun failed\n" + str(solve.get("stdout_tail", ""))
            )
        rows = _read_rotor_csv(case)
        if not rows:
            raise RuntimeError("actuator-line rotor.csv was not written")
        report(0.72, "生成 VAWT 致动线云图")
        mesh_image = case / VAWT_MESH_IMAGE
        cloud_image = case / VAWT_WAKE_IMAGE
        render_case_images(
            case,
            mesh_png=mesh_image,
            cloud_png=cloud_image,
            field="U",
            slice_z=(
                float(spec.params.rotor_bottom_z)
                + 0.5 * float(spec.params.blade_height)
            ),
            mesh_regions=["internalMesh"],
        )
        torque_image = _render_torque(case, rows, spec)
        last = rows[-1]
        frontal_area = (
            2.0
            * float(spec.params.rotor_radius)
            * float(spec.params.blade_height)
        )
        dynamic_pressure = 0.5 * spec.rho_air * spec.wind_ms**2
        ct = abs(float(last.get("ct", last.get("cd", 0.0))))
        power_w = (
            max(0.0, last.get("cp", 0.0))
            * dynamic_pressure
            * frontal_area
            * spec.wind_ms**3
        )
        torque_nm = (
            abs(float(last.get("cq", 0.0)))
            * dynamic_pressure
            * frontal_area
            * float(spec.params.rotor_radius)
        )
        results = {
            "solver": "floatingTurbinesFoam_crossFlow_ALM_v1",
            "study_mode": "vertical_alm",
            "run_key": run_key,
            "cells": cells,
            "quality": "Mesh OK",
            "quality_ok": True,
            "mesh_image": str(mesh_image),
            "wake_image": str(cloud_image),
            "torque_image": str(torque_image),
            "shape": "H-rotor VAWT actuator line",
            "cp": last.get("cp", 0.0),
            "ct": ct,
            "thrust_N": ct * frontal_area * dynamic_pressure,
            "lateral_force_N": abs(last.get("Fy", 0.0)) * spec.rho_air,
            "power_W": power_w,
            "torque_Nm": torque_nm,
            "field_kind": "actuator-line fixed-mesh steady solve",
            "seconds": round(time.perf_counter() - started, 2),
            "blade_count": spec.params.blade_count,
            "tip_speed_ratio": spec.tip_speed_ratio,
        }
        (case / VAWT_RESULTS).write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_status(
            case,
            results,
            state="succeeded",
            mode="vertical_alm",
            stage="VAWT 致动线计算完成",
            progress=1.0,
            image=str(cloud_image),
            mesh_image=str(mesh_image),
            torque_image=str(torque_image),
        )
        return results
    except Exception as error:
        detail = traceback.format_exc()
        (case / "job.log").write_text(detail, encoding="utf-8")
        write_status(
            case,
            state="failed",
            mode="vertical_alm",
            stage="VAWT 致动线计算失败",
            error=str(error),
            log=str(case / "job.log"),
            run_key=run_key,
            seconds=round(time.perf_counter() - started, 2),
        )
        raise
