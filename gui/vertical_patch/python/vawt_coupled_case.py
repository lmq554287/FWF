"""Native coarse-to-fine ALM + RANS VAWT workflow.

The actuator-line stage runs first on a structured three-dimensional coarse
mesh. Its converged velocity field is transferred to a refined mesh by the C
core, and the refined actuator-line RANS stage may start only after the native
mapping and mesh gates pass.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from .openfoam_adapter import run_openfoam_command, run_openfoam_command_streaming
from .postprocess import render_case_images
from .vawt_alm_case import (
    _alm_mesh_layout,
    _prepare_case,
    _read_rotor_csv,
    _render_torque,
    run_vawt_alm_case,
)
from .vawt_case import (
    VAWT_MESH_IMAGE,
    VAWT_RESULTS,
    VAWT_TORQUE_IMAGE,
    VAWT_WAKE_IMAGE,
    VawtCaseSpec,
    write_status,
)
from .vawt_core import VawtSolver, VawtStructuredGrid


ALM_STAGE = "alm_coarse"
MAPPING_STAGE = "native_field_mapping"
RANS_STAGE = "rans_fine"
COUPLED_FIELD_KIND = "ALM-initialized kOmegaSST fine RANS"
COARSE_TARGET_MIN = 20_000
COARSE_TARGET_MAX = 600_000
FINE_TO_COARSE_RATIO = 4


def _write_input(case: Path, spec: VawtCaseSpec) -> None:
    case.mkdir(parents=True, exist_ok=True)
    (case / "vawt_input.json").write_text(
        json.dumps(spec.canonical_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _advance_stage(
    solver: VawtSolver,
    current: int,
    *,
    gate_passed: bool,
    stage_name: str,
) -> int:
    next_stage = solver.advance_stage(current, gate_passed=gate_passed)
    if next_stage is None:
        raise RuntimeError(
            f"native coupled-stage gate rejected transition from {stage_name}"
        )
    return next_stage


def _latest_time(case: Path) -> str:
    times: list[tuple[float, str]] = []
    for path in case.iterdir():
        if not path.is_dir() or path.name == "postProcessing":
            continue
        try:
            times.append((float(path.name), path.name))
        except ValueError:
            continue
    if not times:
        raise RuntimeError(f"no solved time directory in {case}")
    return max(times)[1]


def _read_internal_vectors(case: Path, field_name: str) -> list[tuple[float, float, float]]:
    path = case / _latest_time(case) / field_name
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        section = text.split("internalField", 1)[1].split("boundaryField", 1)[0]
    except IndexError as error:
        raise RuntimeError(f"{path} has no internalField section") from error
    if "nonuniform" not in section:
        match = re.search(
            r"uniform\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+"
            r"([-+0-9.eE]+)\s*\)",
            section,
        )
        if match is None:
            raise RuntimeError(f"{path} has an unsupported vector field format")
        return [tuple(float(value) for value in match.groups())]  # type: ignore[list-item]
    vectors = [
        tuple(float(value) for value in match)
        for match in re.findall(
            r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)",
            section,
        )
    ]
    if not vectors:
        raise RuntimeError(f"{path} contains no internal vectors")
    return vectors  # type: ignore[return-value]


def _foam_file(class_name: str, object_name: str, body: str) -> str:
    return (
        "FoamFile\n"
        "{\n"
        "    version 2.0;\n"
        "    format ascii;\n"
        f"    class {class_name};\n"
        f"    object {object_name};\n"
        "}\n\n"
        + body
    )


def _write_vector_field(
    case: Path,
    values: tuple[float, ...],
    *,
    wind: float,
) -> None:
    if len(values) % 3:
        raise ValueError("mapped velocity array must contain vector triples")
    rows = "".join(
        f"({values[index]:.9g} {values[index + 1]:.9g} "
        f"{values[index + 2]:.9g})\n"
        for index in range(0, len(values), 3)
    )
    body = (
        "dimensions [0 1 -1 0 0 0 0];\n"
        f"internalField nonuniform List<vector>\n{len(values) // 3}\n(\n"
        f"{rows}"
        ")\n;\n"
        "boundaryField\n"
        "{\n"
        f"    inlet {{ type fixedValue; value uniform ({wind:g} 0 0); }}\n"
        "    outlet { type zeroGradient; }\n"
        "    walls { type noSlip; }\n"
        "    frontAndBack { type zeroGradient; }\n"
        "}\n"
    )
    (case / "0" / "U").write_text(
        _foam_file("volVectorField", "U", body),
        encoding="utf-8",
    )


def _write_scalar_field(
    case: Path,
    name: str,
    dimensions: str,
    value: float,
    wall_type: str,
) -> None:
    body = (
        f"dimensions {dimensions};\n"
        f"internalField uniform {value:.9g};\n"
        "boundaryField\n"
        "{\n"
        f"    inlet {{ type fixedValue; value uniform {value:.9g}; }}\n"
        "    outlet { type zeroGradient; }\n"
        f"    walls {{ type {wall_type}; value uniform {value:.9g}; }}\n"
        "    frontAndBack { type zeroGradient; }\n"
        "}\n"
    )
    (case / "0" / name).write_text(
        _foam_file("volScalarField", name, body),
        encoding="utf-8",
    )


def _write_rans_dictionaries(case: Path, spec: VawtCaseSpec) -> None:
    intensity = 0.05
    k_value = 1.5 * (intensity * spec.wind_ms) ** 2
    length_scale = max(0.5, 0.1 * spec.params.diameter)
    omega_value = math.sqrt(k_value) / (0.09**0.25 * length_scale)
    _write_scalar_field(case, "k", "[0 2 -2 0 0 0 0]", k_value, "kqRWallFunction")
    _write_scalar_field(
        case,
        "omega",
        "[0 0 -1 0 0 0 0]",
        omega_value,
        "omegaWallFunction",
    )
    _write_scalar_field(
        case,
        "nut",
        "[0 2 -1 0 0 0 0]",
        0.0,
        "nutkWallFunction",
    )
    (case / "constant" / "momentumTransport").write_text(
        _foam_file(
            "dictionary",
            "momentumTransport",
            "simulationType RAS;\n"
            "RAS\n"
            "{\n"
            "    model kOmegaSST;\n"
            "    turbulence on;\n"
            "    printCoeffs on;\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    (case / "constant" / "physicalProperties").write_text(
        _foam_file(
            "dictionary",
            "physicalProperties",
            "viscosityModel constant;\nnu 1e-05;\n",
        ),
        encoding="utf-8",
    )
    (case / "system" / "fvSchemes").write_text(
        _foam_file(
            "dictionary",
            "fvSchemes",
            "ddtSchemes { default steadyState; }\n"
            "gradSchemes { default Gauss linear; }\n"
            "divSchemes\n"
            "{\n"
            "    default none;\n"
            "    div(phi,U) Gauss linearUpwind grad(U);\n"
            "    div(phi,k) Gauss limitedLinear 1;\n"
            "    div(phi,omega) Gauss limitedLinear 1;\n"
            "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n"
            "}\n"
            "laplacianSchemes { default Gauss linear corrected; }\n"
            "interpolationSchemes { default linear; }\n"
            "snGradSchemes { default corrected; }\n"
            "wallDist { method meshWave; }\n",
        ),
        encoding="utf-8",
    )
    (case / "system" / "fvSolution").write_text(
        _foam_file(
            "dictionary",
            "fvSolution",
            "solvers\n"
            "{\n"
            "    p { solver GAMG; smoother GaussSeidel; "
            "tolerance 1e-7; relTol 0.1; }\n"
            "    U { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "    k { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "    omega { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "}\n"
            "SIMPLE\n"
            "{\n"
            "    nNonOrthogonalCorrectors 1;\n"
            "    consistent yes;\n"
            "    residualControl { p 1e-4; U 1e-5; }\n"
            "}\n"
            "relaxationFactors\n"
            "{\n"
            "    fields { p 0.3; }\n"
            "    equations { U 0.7; k 0.7; omega 0.7; }\n"
            "}\n",
        ),
        encoding="utf-8",
    )


def _check_mesh(case: Path, stage: str) -> dict[str, Any]:
    check = run_openfoam_command(case, ["checkMesh"], timeout=300)
    if check.get("returncode") != 0:
        raise RuntimeError(
            f"{stage} checkMesh failed\n{check.get('stderr_tail', '')}"
        )
    log = str(check.get("stdout_full", ""))
    (case / "log.checkMesh").write_text(log, encoding="utf-8")
    if "Mesh OK." not in log and "Failed 0 mesh checks" not in log:
        raise RuntimeError(f"{stage} mesh did not pass checkMesh")
    return check


def _run_solver(case: Path, stage: str) -> None:
    result = run_openfoam_command_streaming(
        case,
        ["foamRun", "-solver", "incompressibleFluid"],
        on_line=lambda _line: None,
        timeout=24 * 3600,
    )
    log = str(result.get("stdout_full", ""))
    (case / "log.streaming").write_text(log, encoding="utf-8")
    if result.get("returncode") != 0:
        raise RuntimeError(
            f"{stage} foamRun failed\n{result.get('stdout_tail', '')}"
        )
    if re.search(r"FOAM FATAL (?:IO )?ERROR", log):
        raise RuntimeError(f"{stage} foamRun emitted a fatal OpenFOAM error")


def _metrics_from_rows(
    rows: list[dict[str, float]],
    spec: VawtCaseSpec,
) -> dict[str, float]:
    if not rows:
        raise RuntimeError("fine actuator-line run wrote no rotor.csv rows")
    last = rows[-1]
    frontal_area = (
        2.0 * spec.params.rotor_radius * spec.params.blade_height
    )
    dynamic_pressure = 0.5 * spec.rho_air * spec.wind_ms**2
    ct = abs(float(last.get("ct", last.get("cd", 0.0))))
    power = (
        max(0.0, float(last.get("cp", 0.0)))
        * dynamic_pressure
        * frontal_area
        * spec.wind_ms**3
    )
    torque = (
        abs(float(last.get("cq", 0.0)))
        * dynamic_pressure
        * frontal_area
        * spec.params.rotor_radius
    )
    return {
        "cp": float(last.get("cp", 0.0)),
        "ct": ct,
        "thrust_N": ct * frontal_area * dynamic_pressure,
        "lateral_force_N": abs(float(last.get("Fy", 0.0))) * spec.rho_air,
        "power_W": power,
        "torque_Nm": torque,
    }


def run_vawt_coupled_case(
    case: Path,
    *,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    case = Path(case).resolve()
    spec = VawtCaseSpec.from_payload(
        json.loads((case / "vawt_input.json").read_text(encoding="utf-8"))
    )
    if spec.study_mode != "vertical_real":
        raise ValueError("coupled VAWT workflow requires vertical_real mode")
    run_key = spec.run_key()
    started = time.perf_counter()
    coarse_target = max(
        COARSE_TARGET_MIN,
        min(COARSE_TARGET_MAX, int(spec.target_cells) // FINE_TO_COARSE_RATIO),
    )
    coarse_spec = replace(
        spec,
        study_mode="vertical_alm",
        target_cells=coarse_target,
    )
    fine_spec = replace(
        spec,
        study_mode="vertical_real",
        target_cells=int(spec.target_cells),
    )
    coarse_case = case / ALM_STAGE
    fine_case = case / RANS_STAGE
    solver = VawtSolver()
    stage = 0

    def report(value: float, text: str) -> None:
        write_status(
            case,
            state="running",
            mode="vertical_real",
            stage=text,
            progress=float(value),
            run_key=run_key,
            coupling_stage=text,
        )
        if progress is not None:
            progress(value, text)

    try:
        for path in (coarse_case, fine_case):
            shutil.rmtree(path, ignore_errors=True)
        _write_input(coarse_case, coarse_spec)
        report(0.02, "两阶段耦合：准备 ALM 粗网格")
        coarse_result = run_vawt_alm_case(
            coarse_case,
            progress=lambda fraction, text: report(
                0.02 + 0.28 * float(fraction),
                f"ALM 粗阶段：{text}",
            ),
        )
        _check_mesh(coarse_case, "ALM coarse")
        stage = _advance_stage(
            solver,
            stage,
            gate_passed=True,
            stage_name="ALM coarse completion",
        )

        report(0.31, "两阶段耦合：读取 ALM 粗场")
        coarse_bounds, coarse_counts = _alm_mesh_layout(coarse_spec)
        fine_bounds, fine_counts = _alm_mesh_layout(fine_spec)
        if coarse_bounds != fine_bounds:
            raise RuntimeError("coarse and fine coupling domains differ")
        coarse_vectors = _read_internal_vectors(coarse_case, "U")
        source_grid = VawtStructuredGrid.create(
            (coarse_bounds[0], coarse_bounds[2], coarse_bounds[4]),
            (coarse_bounds[1], coarse_bounds[3], coarse_bounds[5]),
            coarse_counts,
        )
        target_grid = VawtStructuredGrid.create(
            (fine_bounds[0], fine_bounds[2], fine_bounds[4]),
            (fine_bounds[1], fine_bounds[3], fine_bounds[5]),
            fine_counts,
        )
        if len(coarse_vectors) != source_grid.cells:
            raise RuntimeError(
                "ALM coarse field size does not match the structured mesh: "
                f"{len(coarse_vectors)} vs {source_grid.cells}"
            )
        stage = _advance_stage(
            solver,
            stage,
            gate_passed=True,
            stage_name="coarse field validation",
        )
        report(0.36, "两阶段耦合：C 内核粗网格到细网格映射")
        mapped_velocity, mapping_stats = solver.map_fields(
            source_grid,
            target_grid,
            [component for vector in coarse_vectors for component in vector],
            field_count=3,
        )
        if not math.isfinite(float(mapping_stats["relative_mean_error"])):
            raise RuntimeError("native field mapping returned a non-finite error")
        if float(mapping_stats["relative_mean_error"]) > 0.25:
            raise RuntimeError(
                "native field mapping changed the cell-average velocity by "
                f"{100.0 * float(mapping_stats['relative_mean_error']):.2f}%"
            )
        stage = _advance_stage(
            solver,
            stage,
            gate_passed=True,
            stage_name="native field mapping",
        )

        report(0.42, "两阶段耦合：生成细网格 RANS 算例")
        _write_input(fine_case, fine_spec)
        _prepare_case(fine_case, fine_spec)
        mesh = run_openfoam_command(fine_case, ["blockMesh"], timeout=600)
        if mesh.get("returncode") != 0:
            raise RuntimeError(
                "fine blockMesh failed\n" + str(mesh.get("stderr_tail", ""))
            )
        _check_mesh(fine_case, "fine RANS")
        _write_vector_field(
            fine_case,
            mapped_velocity,
            wind=fine_spec.wind_ms,
        )
        _write_rans_dictionaries(fine_case, fine_spec)

        report(0.50, "两阶段耦合：ALM 初场上的 kOmegaSST RANS")
        _run_solver(fine_case, "fine RANS")
        if not (fine_case / _latest_time(fine_case) / "U").is_file():
            raise RuntimeError("fine RANS did not write a final U field")
        stage = _advance_stage(
            solver,
            stage,
            gate_passed=True,
            stage_name="fine RANS completion",
        )

        report(0.88, "两阶段耦合：生成最终云图与载荷")
        rows = _read_rotor_csv(fine_case)
        metrics = _metrics_from_rows(rows, fine_spec)
        mesh_image = fine_case / VAWT_MESH_IMAGE
        cloud_image = fine_case / VAWT_WAKE_IMAGE
        render_case_images(
            fine_case,
            mesh_png=mesh_image,
            cloud_png=cloud_image,
            field="U",
            slice_z=(
                float(fine_spec.params.rotor_bottom_z)
                + 0.5 * float(fine_spec.params.blade_height)
            ),
            mesh_regions=["internalMesh"],
        )
        torque_image = _render_torque(fine_case, rows, fine_spec)
        for source in (mesh_image, cloud_image, torque_image):
            shutil.copy2(source, case / source.name)

        results = {
            "solver": "crossFlow-ALM-to-kOmegaSST-RANS-v1",
            "study_mode": "vertical_real",
            "run_key": run_key,
            "shape": "H-rotor VAWT coupled ALM + RANS",
            "field_kind": COUPLED_FIELD_KIND,
            "cells": target_grid.cells,
            "quality": "Mesh OK",
            "quality_ok": True,
            "mesh_image": str(case / VAWT_MESH_IMAGE),
            "wake_image": str(case / VAWT_WAKE_IMAGE),
            "torque_image": str(case / VAWT_TORQUE_IMAGE),
            "image": str(case / VAWT_WAKE_IMAGE),
            "seconds": round(time.perf_counter() - started, 2),
            "coarse_cells": coarse_result["cells"],
            "fine_cells": target_grid.cells,
            "coupling": {
                "stage": "complete",
                "coarse_target_cells": coarse_target,
                "fine_target_cells": int(spec.target_cells),
                "coarse_counts": list(coarse_counts),
                "fine_counts": list(fine_counts),
                "field_mapping": mapping_stats,
                "coarse_cp": coarse_result["cp"],
                "fine_cp": metrics["cp"],
            },
            **metrics,
        }
        (case / VAWT_RESULTS).write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_status(
            case,
            results,
            state="succeeded",
            stage="两阶段耦合完成：ALM 粗解 → C 场映射 → kOmegaSST RANS",
            progress=1.0,
            coupling_stage="complete",
        )
        return results
    except Exception as error:
        (case / "job.log").write_text(
            f"coupled VAWT workflow failed at native stage {stage}: {error}\n",
            encoding="utf-8",
        )
        write_status(
            case,
            state="failed",
            mode="vertical_real",
            stage="两阶段耦合失败",
            progress=0.0,
            run_key=run_key,
            coupling_stage=stage,
            error=str(error),
        )
        raise
