"""Assemble and run the validated six-layer blade near-wall research case."""

from __future__ import annotations

import json
import hashlib
import math
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .blade_yplus_audit import _parse_patch_vtk, main as audit_yplus_main
from .mesh_acceptance import checkmesh_quality, strict_blade_mesh_gate
from .openfoam_adapter import (
    run_openfoam_command,
    run_openfoam_command_streaming,
)
from .solver_control import SolverPaused, pause_requested
from tools.merge_openfoam_meshes import merge as merge_meshes


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BladeBoundaryLayerConfig:
    wind_ms: float = 11.4
    rpm: float = 12.0
    rotor_radius_m: float = 63.0
    root_radius_m: float = 1.5
    hub_z_m: float = 90.0
    rotor_x_m: float = -8.19
    end_time_s: float = 20.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def solver_end_reached(log: str) -> bool:
    """Accept CRLF and blank-line padded OpenFOAM normal termination."""
    return re.search(r"(?m)^\s*End\s*$", log or "") is not None


def _status(path: Path, **payload: Any) -> None:
    current = {}
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if not isinstance(current, dict):
        current = {}
    current.update(payload)
    current["updated_at_epoch"] = time.time()
    _atomic_json(path, current)


def _write_system(case: Path, config: BladeBoundaryLayerConfig) -> None:
    system = case / "system"
    system.mkdir(parents=True, exist_ok=True)
    omega = config.rpm * 2.0 * math.pi / 60.0
    (system / "topoSetDict").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}
actions
(
    {{
        name inletSet; type faceSet; action new; source boxToFace;
        sourceInfo {{ box (-100.001 -100.001 -50.001) (-99.999 100.001 180.001); }}
    }}
    {{
        name outletSet; type faceSet; action new; source boxToFace;
        sourceInfo {{ box (99.999 -100.001 -50.001) (100.001 100.001 180.001); }}
    }}
    {{
        name farfieldSet; type faceSet; action new; source boxToFace;
        sourceInfo {{ box (-100.001 -100.001 -50.001) (100.001 -99.999 180.001); }}
    }}
    {{
        name farfieldSet; type faceSet; action add; source boxToFace;
        sourceInfo {{ box (-100.001 99.999 -50.001) (100.001 100.001 180.001); }}
    }}
    {{
        name farfieldSet; type faceSet; action add; source boxToFace;
        sourceInfo {{ box (-100.001 -100.001 -50.001) (100.001 100.001 -49.999); }}
    }}
    {{
        name farfieldSet; type faceSet; action add; source boxToFace;
        sourceInfo {{ box (-100.001 -100.001 179.999) (100.001 100.001 180.001); }}
    }}
    {{
        name rotorZone; type cellZoneSet; action new; source cylinderToCell;
        sourceInfo
        {{
            point1 ({config.rotor_x_m - 4:g} 0 {config.hub_z_m:g});
            point2 ({config.rotor_x_m + 4:g} 0 {config.hub_z_m:g});
            radius 66;
        }}
    }}
);
""",
        encoding="utf-8",
    )
    (system / "createPatchDict").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object createPatchDict; }
pointSync false;
patches
(
    { name inlet; patchInfo { type patch; } constructFrom set; set inletSet; }
    { name outlet; patchInfo { type patch; } constructFrom set; set outletSet; }
    { name farfield; patchInfo { type patch; } constructFrom set; set farfieldSet; }
    {
        name shell_interface; patchInfo { type patch; }
        constructFrom patches; patches (near_outer blade_root blade_tip);
    }
);
""",
        encoding="utf-8",
    )
    (system / "fvSchemes").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) Gauss limitedLinearV 1;
    div(phi,k) Gauss limitedLinear 1;
    div(phi,omega) Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""",
        encoding="utf-8",
    )
    (system / "fvSolution").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }
    k { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.1; }
    omega { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 1e-4; U 1e-5; }
}
relaxationFactors { equations { U 0.7; k 0.7; omega 0.7; } }
""",
        encoding="utf-8",
    )
    (system / "controlDict").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application foamRun;
solver incompressibleFluid;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {config.end_time_s:g};
deltaT 1;
writeControl runTime;
writeInterval 10;
writeFormat ascii;
runTimeModifiable true;
functions
{{
    yPlus
    {{
        type yPlus;
        libs ("libfieldFunctionObjects.so");
        patches (blade_pressure blade_suction blade_trailing_edge);
        writeControl writeTime;
        writeFields true;
    }}
    forces
    {{
        type forces;
        libs ("libforces.so");
        patches (blade_pressure blade_suction blade_trailing_edge);
        rho rhoInf;
        rhoInf 1.225;
        CofR ({config.rotor_x_m:g} 0 {config.hub_z_m:g});
        writeControl timeStep;
        writeInterval 1;
    }}
}}
""",
        encoding="utf-8",
    )
    (case / "constant").mkdir(parents=True, exist_ok=True)
    (case / "constant" / "MRFProperties").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object MRFProperties; }}
MRF
{{
    cellZone rotorZone;
    origin ({config.rotor_x_m:g} 0 {config.hub_z_m:g});
    axis (1 0 0);
    omega {omega:.12g};
}}
""",
        encoding="utf-8",
    )
    (case / "constant" / "momentumTransport").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object momentumTransport; }
simulationType RAS;
RAS { model kOmegaSST; turbulence on; printCoeffs on; }
""",
        encoding="utf-8",
    )
    (case / "constant" / "physicalProperties").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu 1.4607e-05;
""",
        encoding="utf-8",
    )


def _write_fields(case: Path, config: BladeBoundaryLayerConfig) -> None:
    fields = case / "0"
    fields.mkdir(parents=True, exist_ok=True)
    entries = {
        "U": (
            "volVectorField",
            "[0 1 -1 0 0 0 0]",
            f"uniform ({config.wind_ms:g} 0 0)",
            {
                "blade_pressure": "type MRFnoSlip;",
                "blade_suction": "type MRFnoSlip;",
                "blade_trailing_edge": "type MRFnoSlip;",
                "inlet": f"type fixedValue; value uniform ({config.wind_ms:g} 0 0);",
                "outlet": (
                    f"type pressureInletOutletVelocity; "
                    f"value uniform ({config.wind_ms:g} 0 0);"
                ),
                "farfield": (
                    f"type pressureInletOutletVelocity; "
                    f"value uniform ({config.wind_ms:g} 0 0);"
                ),
                "shell_interface": "type slip;",
                "coreInterface": "type slip;",
                "nonConformalCyclic_on_shell_interface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalCyclic_on_coreInterface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalError_on_shell_interface": (
                    "type nonConformalError;"
                ),
                "nonConformalError_on_coreInterface": (
                    "type nonConformalError;"
                ),
            },
        ),
        "p": (
            "volScalarField",
            "[0 2 -2 0 0 0 0]",
            "uniform 0",
            {
                "blade_pressure": "type fixedFluxPressure; value uniform 0;",
                "blade_suction": "type fixedFluxPressure; value uniform 0;",
                "blade_trailing_edge": "type fixedFluxPressure; value uniform 0;",
                "inlet": "type fixedFluxPressure; value uniform 0;",
                "outlet": "type fixedValue; value uniform 0;",
                "farfield": "type fixedValue; value uniform 0;",
                "shell_interface": "type fixedFluxPressure; value uniform 0;",
                "coreInterface": "type fixedFluxPressure; value uniform 0;",
                "nonConformalCyclic_on_shell_interface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalCyclic_on_coreInterface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalError_on_shell_interface": (
                    "type nonConformalError;"
                ),
                "nonConformalError_on_coreInterface": (
                    "type nonConformalError;"
                ),
            },
        ),
        "k": (
            "volScalarField",
            "[0 2 -2 0 0 0 0]",
            "uniform 1.24762",
            {
                "blade_pressure": "type kqRWallFunction; value uniform 0.001;",
                "blade_suction": "type kqRWallFunction; value uniform 0.001;",
                "blade_trailing_edge": (
                    "type kqRWallFunction; value uniform 0.001;"
                ),
                "inlet": (
                    "type inletOutlet; inletValue uniform 1.24762; "
                    "value uniform 1.24762;"
                ),
                "outlet": (
                    "type inletOutlet; inletValue uniform 1.24762; "
                    "value uniform 1.24762;"
                ),
                "farfield": (
                    "type inletOutlet; inletValue uniform 1.24762; "
                    "value uniform 1.24762;"
                ),
                "shell_interface": "type zeroGradient;",
                "coreInterface": "type zeroGradient;",
                "nonConformalCyclic_on_shell_interface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalCyclic_on_coreInterface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalError_on_shell_interface": (
                    "type nonConformalError;"
                ),
                "nonConformalError_on_coreInterface": (
                    "type nonConformalError;"
                ),
            },
        ),
        "omega": (
            "volScalarField",
            "[0 0 -1 0 0 0 0]",
            "uniform 2.16946",
            {
                "blade_pressure": "type omegaWallFunction; value uniform 1;",
                "blade_suction": "type omegaWallFunction; value uniform 1;",
                "blade_trailing_edge": (
                    "type omegaWallFunction; value uniform 1;"
                ),
                "inlet": (
                    "type inletOutlet; inletValue uniform 2.16946; "
                    "value uniform 2.16946;"
                ),
                "outlet": (
                    "type inletOutlet; inletValue uniform 2.16946; "
                    "value uniform 2.16946;"
                ),
                "farfield": (
                    "type inletOutlet; inletValue uniform 2.16946; "
                    "value uniform 2.16946;"
                ),
                "shell_interface": "type zeroGradient;",
                "coreInterface": "type zeroGradient;",
                "nonConformalCyclic_on_shell_interface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalCyclic_on_coreInterface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalError_on_shell_interface": (
                    "type nonConformalError;"
                ),
                "nonConformalError_on_coreInterface": (
                    "type nonConformalError;"
                ),
            },
        ),
        "nut": (
            "volScalarField",
            "[0 2 -1 0 0 0 0]",
            "uniform 0",
            {
                "blade_pressure": "type nutkWallFunction; value uniform 0;",
                "blade_suction": "type nutkWallFunction; value uniform 0;",
                "blade_trailing_edge": "type nutkWallFunction; value uniform 0;",
                "inlet": "type calculated; value uniform 0;",
                "outlet": "type calculated; value uniform 0;",
                "farfield": "type calculated; value uniform 0;",
                "shell_interface": "type calculated; value uniform 0;",
                "coreInterface": "type calculated; value uniform 0;",
                "nonConformalCyclic_on_shell_interface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalCyclic_on_coreInterface": (
                    "type nonConformalCyclic;"
                ),
                "nonConformalError_on_shell_interface": (
                    "type nonConformalError;"
                ),
                "nonConformalError_on_coreInterface": (
                    "type nonConformalError;"
                ),
            },
        ),
    }
    for name, (kind, dimensions, internal, boundaries) in entries.items():
        text = (
            "FoamFile\n{\n"
            "    version 2.0;\n"
            "    format ascii;\n"
            f"    class {kind};\n"
            f"    object {name};\n"
            "}\n\n"
            f"dimensions {dimensions};\n"
            f"internalField {internal};\n\n"
            "boundaryField\n{\n"
        )
        for patch, entry in boundaries.items():
            text += f"    {patch} {{ {entry} }}\n"
        text += "}\n"
        (fields / name).write_text(text, encoding="utf-8")


def _render_images(
    case: Path,
    config: BladeBoundaryLayerConfig,
    time_name: str,
) -> tuple[Path, Path, str]:
    mesh_image = case / "blade_wall_mesh.png"
    pressure_image = case / "blade_wall_pressure.png"
    pvpython = (
        ROOT
        / "runtime"
        / "blueCFD"
        / "2024"
        / "AddOns"
        / "ParaView"
        / "bin"
        / "pvpython.exe"
    )
    if not pvpython.is_file():
        return mesh_image, pressure_image, "ParaView pvpython is missing"
    render = subprocess.run(
        [
            str(pvpython),
            str(ROOT / "tools" / "render_blade_wall_case.py"),
            str(case),
            str(mesh_image),
            str(pressure_image),
            "--time",
            time_name,
            "--hub-x",
            str(config.rotor_x_m),
            "--slice-z",
            str(config.hub_z_m + 0.5 * config.rotor_radius_m),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return (
        mesh_image,
        pressure_image,
        "" if render.returncode == 0 else render.stdout[-2000:],
    )


def assemble_case(
    shell_case: str | Path,
    core_case: str | Path,
    target_case: str | Path,
    *,
    config: BladeBoundaryLayerConfig | None = None,
    report: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Merge accepted shell/core parts and produce a runnable OpenFOAM case."""
    config = config or BladeBoundaryLayerConfig()
    shell_case = Path(shell_case).resolve()
    core_case = Path(core_case).resolve()
    target = Path(target_case).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"target case is not empty: {target}")
    target.mkdir(parents=True, exist_ok=True)

    def say(value: float, stage: str) -> None:
        if report is not None:
            report(value, stage)

    say(0.05, "直接合并六层近壁壳与优化外场")
    merged = merge_meshes(shell_case, core_case, target)
    _write_system(target, config)
    say(0.15, "划分入口、出口、远场与转子区")
    result = run_openfoam_command(target, ["topoSet"], timeout=300)
    if result["returncode"] != 0:
        raise RuntimeError("topoSet failed")
    result = run_openfoam_command(target, ["createPatch", "-overwrite"], timeout=300)
    if result["returncode"] != 0:
        raise RuntimeError("createPatch failed")
    say(0.28, "建立非共形近壁/外场耦合")
    result = run_openfoam_command(
        target,
        [
            "createNonConformalCouples",
            "-overwrite",
            "shell_interface",
            "coreInterface",
        ],
        timeout=600,
    )
    coupling_log = result.get("stdout_full") or result.get("stdout_tail") or ""
    (target / "log.createNonConformalCouples").write_text(
        coupling_log,
        encoding="utf-8",
    )
    if result["returncode"] != 0:
        raise RuntimeError("non-conformal coupling failed")
    _write_fields(target, config)
    _mesh_image, _pressure_image, render_error = _render_images(
        target,
        config,
        "0",
    )

    say(0.36, "全几何与全拓扑网格审计")
    standard_check = run_openfoam_command(target, ["checkMesh"], timeout=600)
    standard_log = (
        standard_check.get("stdout_full")
        or standard_check.get("stdout_tail")
        or ""
    )
    (target / "log.checkMesh").write_text(standard_log, encoding="utf-8")
    if standard_check["returncode"] != 0:
        raise RuntimeError("standard checkMesh failed")
    check = run_openfoam_command(
        target,
        ["checkMesh", "-allGeometry", "-allTopology"],
        timeout=600,
    )
    check_log = check.get("stdout_full") or check.get("stdout_tail") or ""
    (target / "log.checkMesh.all").write_text(check_log, encoding="utf-8")
    gate = strict_blade_mesh_gate(check_log, standard_log=standard_log)
    metrics = checkmesh_quality(check_log)
    coupling = _coupling_metrics(coupling_log)
    if not gate["ok"]:
        raise RuntimeError("blade boundary-layer mesh failed strict gate")
    if coupling.get("source_coverage_average", 0.0) < 0.95:
        raise RuntimeError("non-conformal source coverage is below 0.95")
    manifest = {
        "schema": 1,
        "status": "accepted_solver_case_yplus_pending",
        "solver_ready": True,
        "production_enabled": False,
        "backend": "pyhyp6+tetgen+mmg+openfoam12",
        "config": config.as_dict(),
        "shell_case": str(shell_case),
        "core_case": str(core_case),
        "case": str(target),
        "cells": merged["cells"],
        "checkmesh": metrics,
        "strict_gate": gate,
        "nonconformal": coupling,
        "mesh_image": str(_mesh_image) if _mesh_image.is_file() else "",
        "pressure_image": (
            str(_pressure_image) if _pressure_image.is_file() else ""
        ),
        "render_error": render_error,
    }
    _atomic_json(target / "boundary_layer_manifest.json", manifest)
    return manifest


def _coupling_metrics(log: str) -> dict[str, float | int]:
    from .mesh_acceptance import parse_non_conformal_coupling

    return parse_non_conformal_coupling(log)


def _combine_blade_vtks(case: Path, time_name: str) -> Path:
    root = case / "VTK"
    files = sorted(root.glob(f"blade_*/*_{time_name}.vtk"))
    if len(files) < 3:
        raise RuntimeError("expected pressure, suction and trailing-edge VTKs")
    parsed = [_parse_patch_vtk(path) for path in files]
    points = []
    polygons = []
    point_offset = 0
    point_fields: dict[str, list[np.ndarray]] = {}
    cell_fields: dict[str, list[np.ndarray]] = {}
    for data in parsed:
        points.append(np.asarray(data["points"], dtype=float))
        polygons.extend(
            np.asarray(polygon, dtype=np.int64) + point_offset
            for polygon in data["polygons"]
        )
        for key, values in data["point_fields"].items():
            point_fields.setdefault(key, []).append(np.asarray(values))
        for key, values in data["cell_fields"].items():
            cell_fields.setdefault(key, []).append(np.asarray(values))
        point_offset += len(data["points"])
    all_points = np.vstack(points)
    output = root / f"blades_all_{time_name}.vtk"
    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(
            "# vtk DataFile Version 3.0\n"
            "blade boundary-layer patches\n"
            "ASCII\n"
            "DATASET POLYDATA\n"
        )
        stream.write(f"POINTS {len(all_points)} double\n")
        for point in all_points:
            stream.write(f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g}\n")
        stream.write(
            f"POLYGONS {len(polygons)} "
            f"{sum(len(face) + 1 for face in polygons)}\n"
        )
        for face in polygons:
            stream.write(
                f"{len(face)} " + " ".join(str(int(v)) for v in face) + "\n"
            )

        def write_fields(
            section: str,
            count: int,
            values: dict[str, list[np.ndarray]],
        ) -> None:
            stream.write(f"{section} {count}\n")
            stream.write(f"FIELD FieldData {len(values)}\n")
            for key, arrays in values.items():
                combined = np.concatenate(arrays)
                rows = combined.reshape(len(combined), -1)
                stream.write(
                    f"{key} {rows.shape[1]} {len(rows)} double\n"
                )
                for row in rows:
                    stream.write(
                        " ".join(f"{value:.9g}" for value in row) + "\n"
                    )

        write_fields("CELL_DATA", len(polygons), cell_fields)
        write_fields("POINT_DATA", len(all_points), point_fields)
    return output


def solve_and_audit(
    case: str | Path,
    *,
    config: BladeBoundaryLayerConfig | None = None,
    report: Callable[[float, str], None] | None = None,
    resume_from: float = 0.0,
    run_key: str = "",
    run_solver: bool = True,
) -> dict[str, Any]:
    """Run the accepted case, then compute blade y+ and geometry diagnostics."""
    config = config or BladeBoundaryLayerConfig()
    case = Path(case).resolve()
    status_path = case / "job_status.json"

    def say(value: float, stage: str) -> None:
        _status(
            status_path,
            state="running",
            stage=stage,
            progress=value,
        )
        if report is not None:
            report(value, stage)

    control = case / "system" / "controlDict"
    text = control.read_text(encoding="utf-8")
    text = re.sub(
        r"^startTime\s+\S+;",
        f"startTime {max(0.0, resume_from):g};",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    control.write_text(text, encoding="utf-8")
    say(0.4, "叶片 k-omega SST RANS 求解")
    last_progress = [0.4]

    def on_line(line: str) -> None:
        match = re.search(r"^Time = ([0-9.eE+-]+)s?", line)
        if match is None:
            return
        value = float(match.group(1))
        fraction = min(0.74, 0.4 + 0.34 * value / max(config.end_time_s, 1e-9))
        if fraction - last_progress[0] >= 0.01:
            last_progress[0] = fraction
            say(
                fraction,
                f"叶片 k-omega SST 求解 t={value:g}/{config.end_time_s:g} s",
            )

    if run_solver:
        result = run_openfoam_command_streaming(
            case,
            ["foamRun", "-solver", "incompressibleFluid"],
            on_line,
            timeout=None,
        )
        log = result.get("stdout_full") or result.get("stdout_tail") or ""
    else:
        result = {"returncode": 0}
        log = (case / "log.foamRun").read_text(
            encoding="utf-8",
            errors="replace",
        )
    (case / "log.foamRun").write_text(log, encoding="utf-8")
    if result["returncode"] != 0 or not solver_end_reached(log):
        raise RuntimeError("boundary-layer solver did not complete")
    if pause_requested(case):
        raise SolverPaused("blade boundary-layer solver paused")
    if "FOAM FATAL" in log or "FOAM FATAL ERROR" in log:
        raise RuntimeError("boundary-layer solver reported a fatal error")

    times = sorted(
        (
            (float(path.name), path.name)
            for path in case.iterdir()
            if path.is_dir() and path.name.replace(".", "", 1).isdigit()
        ),
        key=lambda item: item[0],
    )
    if not times:
        raise RuntimeError("solver produced no time directory")
    solved_time, time_name = times[-1]
    say(0.76, f"生成 t={solved_time:g} 的 y+ 与压力诊断")
    for args in (
        [
            "foamPostProcess",
            "-solver",
            "incompressibleFluid",
            "-func",
            "writeCellCentres",
            "-time",
            time_name,
        ],
        [
            "foamToVTK",
            "-time",
            time_name,
            "-ascii",
            "-noInternal",
            "-excludePatches",
            "(inlet outlet farfield coreInterface)",
            "-fields",
            "(yPlus C p U)",
        ],
    ):
        converted = run_openfoam_command(case, args, timeout=600)
        if converted["returncode"] != 0:
            raise RuntimeError(f"{args[0]} failed while generating diagnostics")
    combined = _combine_blade_vtks(case, time_name)
    audit_out = case / "blade_audit"
    audit_yplus_main(
        [
            "--vtk",
            str(combined),
            "--out",
            str(audit_out),
            "--wind",
            str(config.wind_ms),
            "--rpm",
            str(config.rpm),
            "--rotor-radius",
            str(config.rotor_radius_m),
            "--root-radius",
            str(config.root_radius_m),
            "--hub-x",
            str(config.rotor_x_m),
            "--hub-z",
            str(config.hub_z_m),
            "--time",
            str(solved_time),
        ]
    )
    audit_report = json.loads(
        (audit_out / "blade_yplus_audit.json").read_text(encoding="utf-8")
    )
    overall = audit_report["yplus"]["overall"]
    valid = float(audit_report["yplus"]["area_fraction_yplus_30_300"])
    verdict = (
        "PASS"
        if valid >= 0.95
        and 30.0 <= float(overall["median"]) <= 300.0
        and float(overall["p95"]) <= 500.0
        else "WARN"
        if valid >= 0.50
        else "FAIL"
    )
    mesh_image = case / "blade_wall_mesh.png"
    pressure_image = case / "blade_wall_pressure.png"
    render_error = ""
    pvpython = (
        ROOT
        / "runtime"
        / "blueCFD"
        / "2024"
        / "AddOns"
        / "ParaView"
        / "bin"
        / "pvpython.exe"
    )
    if pvpython.is_file():
        render = subprocess.run(
            [
                str(pvpython),
                str(ROOT / "tools" / "render_blade_wall_case.py"),
                str(case),
                str(mesh_image),
                str(pressure_image),
                "--time",
                time_name,
                "--hub-x",
                str(config.rotor_x_m),
                "--slice-z",
                str(config.hub_z_m + 0.5 * config.rotor_radius_m),
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if render.returncode != 0:
            render_error = render.stdout[-2000:]
    force_summary: dict[str, float] = {}
    force_file = case / "postProcessing" / "forces" / "0" / "forces.dat"
    if force_file.is_file():
        last_line = [
            line for line in force_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ][-1]
        numbers = [
            float(value)
            for value in re.findall(
                r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?",
                re.sub(r"^[^()]*", "", last_line),
            )
        ]
        if len(numbers) >= 12:
            values = np.asarray(numbers[:12], dtype=float)
            force = values[0:3] + values[3:6]
            moment = values[6:9] + values[9:12]
            force_summary = {
                "force_x_n": float(force[0]),
                "force_y_n": float(force[1]),
                "force_z_n": float(force[2]),
                "moment_x_nm": float(moment[0]),
                "moment_y_nm": float(moment[1]),
                "moment_z_nm": float(moment[2]),
            }
    artifacts = {
        path.name: {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
        }
        for path in (
            audit_out / "blade_yplus_audit.json",
            audit_out / "blade_yplus_histogram.png",
            audit_out / "blade_yplus_histogram.csv",
            audit_out / "blade_yplus_span.png",
            audit_out / "blade_cp_diagnostic.png",
            combined,
        )
        if path.is_file()
    }
    audit_manifest = audit_out / "manifest.json"
    _atomic_json(
        audit_manifest,
        {
            "schema": 1,
            "run_key": run_key,
            "time_s": solved_time,
            "artifacts": artifacts,
        },
    )
    summary = {
        "schema": 1,
        "state": "succeeded",
        "stage": "六层近壁叶片求解与 y+ 审查完成",
        "progress": 1.0,
        "mode": "blade_wall",
        "run_key": run_key,
        "solved_time_s": solved_time,
        "cells": json.loads(
            (case / "boundary_layer_manifest.json").read_text(encoding="utf-8")
        ).get("cells", 0),
        "yplus_audit_verdict": verdict,
        "yplus_median": float(overall["median"]),
        "yplus_p95": float(overall["p95"]),
        "yplus_area_fraction_valid": valid,
        "yplus_audit_state": "complete",
        "quality": "Mesh OK · 六层近壁 · MMG 优化外场",
        "render_error": render_error,
        "yplus_audit_report": str(audit_out / "blade_yplus_audit.json"),
        "yplus_audit_manifest": str(audit_manifest),
        "yplus_histogram_image": str(
            audit_out / "blade_yplus_histogram.png"
        ),
        "yplus_span_image": str(audit_out / "blade_yplus_span.png"),
        "cp_image": str(audit_out / "blade_cp_diagnostic.png"),
        "image": (
            str(pressure_image)
            if pressure_image.is_file()
            else str(audit_out / "blade_cp_diagnostic.png")
        ),
        "wake_image": str(audit_out / "blade_yplus_span.png"),
        "mesh_image": (
            str(mesh_image)
            if mesh_image.is_file()
            else str(audit_out / "blade_yplus_histogram.png")
        ),
        "force_summary": force_summary,
        "thrust_N": force_summary.get("force_x_n", 0.0),
        "torque_Nm": abs(force_summary.get("moment_x_nm", 0.0)),
        "updated_at_epoch": time.time(),
    }
    manifest_path = case / "boundary_layer_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    if isinstance(manifest, dict):
        manifest.update(
            {
                "yplus_audit_verdict": verdict,
                "yplus_median": summary["yplus_median"],
                "yplus_p95": summary["yplus_p95"],
                "yplus_area_fraction_valid": valid,
                "force_summary": force_summary,
                "production_enabled": verdict == "PASS",
                "status": (
                    "accepted_boundary_layer_case"
                    if verdict == "PASS"
                    else "accepted_solver_case_with_local_yplus_warning"
                ),
            }
        )
        _atomic_json(manifest_path, manifest)
    _atomic_json(status_path, summary)
    return summary


def copy_assembly(source: str | Path, target: str | Path) -> Path:
    """Copy an already assembled case to a fresh location without changing it."""
    source = Path(source).resolve()
    target = Path(target).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"target case is not empty: {target}")
    shutil.copytree(source, target)
    return target
