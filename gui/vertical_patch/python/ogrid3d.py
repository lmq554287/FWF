"""Three-dimensional O-grid RANS for the spar main column.

The snappyHexMesh route cannot extrude a millimetre wall layer on this STL:
at 160k cells it put the first cell at y+ ~7,000, far outside the 30-300
wall-function band. A structured O-grid with explicit radial grading does
reach that band at ~100k cells, because the first layer is set directly
rather than produced by layer insertion.

Geometry scope is the spar main column (diameter and draft from the model).
The ballast band, heave plate and tower are not part of this mesh; they need
a separate body-fitted zone.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Any

from .openfoam_adapter import run_openfoam_command, run_openfoam_command_streaming
from .mesh_budget import cell_budget_metrics
from .solver_control import SolverPaused, pause_requested
from .rans2d import _foam_file, _geometric_radii

N_WEDGE = 8
N_RAD = 20
N_TAN = 36
N_Z = 18
RATIO = 1.5
R_OUT_FACTOR = 12.0
YPLUS_MIN = 30.0
YPLUS_MAX = 300.0
MIN_TARGET_CELLS = N_WEDGE * N_RAD * 20 * 20


def o_grid_counts(target_cells: int | float) -> tuple[int, int]:
    """Choose tangential and axial layers for the radial O-grid budget."""
    target = float(target_cells)
    if target < MIN_TARGET_CELLS:
        raise ValueError(
            f"O-grid 目标至少为 {MIN_TARGET_CELLS:,} 单元，"
            "更低预算无法同时保证壁面层和可接受长宽比"
        )
    n_z = max(20, int(round(20.0 * math.sqrt(target / MIN_TARGET_CELLS))))
    tangential = max(
        20,
        int(round(target / (N_WEDGE * N_RAD * n_z))),
    )
    return tangential, n_z


def _block_mesh_dict(
    radii: list[float],
    z_min: float,
    z_max: float,
    n_tan: int,
    n_z: int,
) -> str:
    nr = len(radii)
    # Axial clustering: progressively refine towards the waterline. The
    # cosine term keeps the bottom layer below the aspect-ratio gate while
    # still giving the free surface the finest axial cells.
    def z_at(iz: int) -> float:
        s = iz / n_z
        graded = s + 0.24 * math.sin(2.0 * math.pi * s) / (2.0 * math.pi)
        return z_min + (z_max - z_min) * graded

    vertices = []
    for iz in range(n_z + 1):
        z = z_at(iz)
        for wedge in range(N_WEDGE):
            angle = 2.0 * math.pi * wedge / N_WEDGE
            for radius in radii:
                vertices.append(
                    (radius * math.cos(angle), radius * math.sin(angle), z)
                )

    def vid(iz: int, wedge: int, k: int) -> int:
        return (iz * N_WEDGE + (wedge % N_WEDGE)) * nr + k

    blocks, walls, fars, bottoms, tops = [], [], [], [], []
    for iz in range(n_z):
        for wedge in range(N_WEDGE):
            for k in range(nr - 1):
                a0, a1 = vid(iz, wedge, k), vid(iz, wedge + 1, k)
                b0, b1 = vid(iz, wedge, k + 1), vid(iz, wedge + 1, k + 1)
                c0, c1 = vid(iz + 1, wedge, k), vid(iz + 1, wedge + 1, k)
                d0, d1 = vid(iz + 1, wedge, k + 1), vid(iz + 1, wedge + 1, k + 1)
                blocks.append(
                    f"    hex ({a0} {b0} {b1} {a1} {c0} {d0} {d1} {c1}) "
                    f"(1 {n_tan} 1) simpleGrading (1 1 1)"
                )
                if k == 0:
                    walls.append(f"({a0} {a1} {c1} {c0})")
                if k == nr - 2:
                    fars.append(f"({b0} {b1} {d1} {d0})")
                if iz == 0:
                    bottoms.append(f"({a0} {b0} {b1} {a1})")
                if iz == n_z - 1:
                    tops.append(f"({c0} {d0} {d1} {c1})")

    edges = []
    for iz in range(n_z + 1):
        z = z_at(iz)
        for wedge in range(N_WEDGE):
            middle = 2.0 * math.pi * (wedge + 0.5) / N_WEDGE
            for k, radius in enumerate(radii):
                a = vid(iz, wedge, k)
                b = vid(iz, wedge + 1, k)
                edges.append(
                    f"    arc {a} {b} "
                    f"({radius * math.cos(middle):.6f} "
                    f"{radius * math.sin(middle):.6f} {z:.6f})"
                )

    def indent(items: list[str]) -> str:
        return "\n".join(f"            {item}" for item in items)

    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
{chr(10).join('    (%.6f %.6f %.6f)' % v for v in vertices)}
);

blocks
(
{chr(10).join(blocks)}
);

edges
(
{chr(10).join(edges)}
);

boundary
(
    cylinder
    {{
        type wall;
        faces
        (
{indent(walls)}
        );
    }}
    farfield
    {{
        type patch;
        faces
        (
{indent(fars)}
        );
    }}
    bottom
    {{
        type patch;
        faces
        (
{indent(bottoms)}
        );
    }}
    top
    {{
        type patch;
        faces
        (
{indent(tops)}
        );
    }}
);

mergePatchPairs
();
"""


def write_case(
    case_dir: str | Path,
    diameter: float,
    draft: float,
    wind_speed: float,
    *,
    rho_air: float = 1.225,
    nu: float = 1.5e-05,
    end_time: int = 600,
    target_cells: int = N_WEDGE * N_RAD * N_TAN * N_Z,
) -> dict[str, Any]:
    case = Path(case_dir)
    for sub in ("system", "constant", "0"):
        (case / sub).mkdir(parents=True, exist_ok=True)

    radius = diameter / 2.0
    radii = _geometric_radii(radius, radius * R_OUT_FACTOR)
    n_tan, n_z = o_grid_counts(target_cells)
    # The column extends from the keel to the deck; the freeboard is not
    # modelled here, so the mesh stops at the waterline.
    z_min, z_max = -draft, 0.0
    (case / "system" / "blockMeshDict").write_text(
        _block_mesh_dict(radii, z_min, z_max, n_tan, n_z),
        encoding="utf-8",
    )

    k_inf = 1.5 * (0.08 * wind_speed) ** 2
    omega_inf = k_inf**0.5 / (0.09**0.25 * max(0.5, 0.1 * diameter))

    (case / "0" / "U").write_text(
        _foam_file(
            "volVectorField",
            "U",
            "dimensions      [0 1 -1 0 0 0 0];\n"
            f"internalField   uniform ({wind_speed:.6g} 0 0);\n\n"
            "boundaryField\n{\n"
            "    farfield\n    {\n"
            "        type            freestream;\n"
            f"        freestreamValue uniform ({wind_speed:.6g} 0 0);\n"
            "    }\n"
            "    cylinder { type noSlip; }\n"
            "    bottom { type slip; }\n"
            "    top { type slip; }\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    (case / "0" / "p").write_text(
        _foam_file(
            "volScalarField",
            "p",
            "dimensions      [0 2 -2 0 0 0 0];\n"
            "internalField   uniform 0;\n\n"
            "boundaryField\n{\n"
            "    farfield { type freestreamPressure; freestreamValue uniform 0; }\n"
            "    cylinder { type zeroGradient; }\n"
            "    bottom { type zeroGradient; }\n"
            "    top { type zeroGradient; }\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    (case / "0" / "k").write_text(
        _foam_file(
            "volScalarField",
            "k",
            f"dimensions      [0 2 -2 0 0 0 0];\n"
            f"internalField   uniform {k_inf:.6g};\n\n"
            "boundaryField\n{\n"
            "    farfield\n    {\n"
            "        type            inletOutlet;\n"
            f"        inletValue      uniform {k_inf:.6g};\n"
            f"        value           uniform {k_inf:.6g};\n"
            "    }\n"
            "    cylinder { type kqRWallFunction; value uniform 0.001; }\n"
            "    bottom { type zeroGradient; }\n"
            "    top { type zeroGradient; }\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    (case / "0" / "omega").write_text(
        _foam_file(
            "volScalarField",
            "omega",
            f"dimensions      [0 0 -1 0 0 0 0];\n"
            f"internalField   uniform {omega_inf:.6g};\n\n"
            "boundaryField\n{\n"
            "    farfield\n    {\n"
            "        type            inletOutlet;\n"
            f"        inletValue      uniform {omega_inf:.6g};\n"
            f"        value           uniform {omega_inf:.6g};\n"
            "    }\n"
            "    cylinder { type omegaWallFunction; value uniform 1; }\n"
            "    bottom { type zeroGradient; }\n"
            "    top { type zeroGradient; }\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    (case / "0" / "nut").write_text(
        _foam_file(
            "volScalarField",
            "nut",
            "dimensions      [0 2 -1 0 0 0 0];\n"
            "internalField   uniform 0;\n\n"
            "boundaryField\n{\n"
            "    farfield { type calculated; value uniform 0; }\n"
            "    cylinder { type nutkWallFunction; value uniform 0; }\n"
            "    bottom { type zeroGradient; }\n"
            "    top { type zeroGradient; }\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    (case / "constant" / "physicalProperties").write_text(
        _foam_file(
            "dictionary",
            "physicalProperties",
            f"viscosityModel  constant;\nnu              {nu};\n",
        ),
        encoding="utf-8",
    )
    (case / "constant" / "momentumTransport").write_text(
        _foam_file(
            "dictionary",
            "momentumTransport",
            "simulationType  RAS;\n\nRAS\n"
            "{\n    model           kOmegaSST;\n    turbulence      on;\n"
            "    printCoeffs     on;\n}\n",
        ),
        encoding="utf-8",
    )
    (case / "system" / "fvSchemes").write_text(
        _foam_file(
            "dictionary",
            "fvSchemes",
            "ddtSchemes { default steadyState; }\n\n"
            "gradSchemes { default Gauss linear; }\n\n"
            "divSchemes\n{\n    default none;\n"
            "    div(phi,U)      Gauss limitedLinearV 1;\n"
            "    div(phi,k)      Gauss limitedLinear 1;\n"
            "    div(phi,omega)  Gauss limitedLinear 1;\n"
            "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n\n"
            "laplacianSchemes { default Gauss linear corrected; }\n\n"
            "interpolationSchemes { default linear; }\n\n"
            "snGradSchemes { default corrected; }\n\n"
            "wallDist { method meshWave; }\n",
        ),
        encoding="utf-8",
    )
    (case / "system" / "fvSolution").write_text(
        _foam_file(
            "dictionary",
            "fvSolution",
            "solvers\n{\n"
            "    p { solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }\n"
            "    U { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-8; relTol 0.1; }\n"
            "    k { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-7; relTol 0.1; }\n"
            "    omega { solver smoothSolver; smoother symGaussSeidel; "
            "tolerance 1e-7; relTol 0.1; }\n"
            "}\n\n"
            "SIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n    consistent yes;\n"
            "    residualControl { p 1e-4; U 1e-5; }\n}\n\n"
            "relaxationFactors\n{\n    equations { U 0.7; k 0.7; omega 0.7; }\n}\n",
        ),
        encoding="utf-8",
    )
    (case / "system" / "controlDict").write_text(
        _foam_file(
            "dictionary",
            "controlDict",
            "application     foamRun;\n"
            "startFrom       startTime;\nstartTime       0;\n"
            f"stopAt          endTime;\nendTime         {end_time};\ndeltaT          1;\n"
            "writeControl    runTime;\nwriteInterval   100;\npurgeWrite      2;\n"
            "writeFormat     ascii;\n\n"
            "functions\n{\n"
            "    yPlus\n    {\n        type            yPlus;\n"
            "        libs            (\"libfieldFunctionObjects.so\");\n"
            "        writeControl    timeStep;\n        writeInterval   1;\n    }\n"
            "    forces\n    {\n        type            forces;\n"
            "        libs            (\"libforces.so\");\n"
            "        patches         (cylinder);\n        rho             rhoInf;\n"
            f"        rhoInf          {rho_air};\n        CofR            (0 0 0);\n"
            "        writeControl    timeStep;\n        writeInterval   1;\n    }\n"
            "}\n",
        ),
        encoding="utf-8",
    )
    return {
        "radius_m": radius,
        "draft_m": draft,
        "domain_radius_m": radii[-1],
        "first_cell_mm": round((radii[1] - radii[0]) * 1000, 3),
        "cells": N_WEDGE * N_RAD * n_tan * n_z,
        "target_cells": int(target_cells),
        "n_tangential": n_tan,
        "n_axial": n_z,
        "z_min_m": z_min,
        "z_max_m": z_max,
    }


def _last_yplus(case: Path) -> dict[str, float]:
    files = sorted((case / "postProcessing" / "yPlus").glob("*/yPlus.dat"))
    if not files:
        return {}
    rows = [
        line.split()
        for line in files[-1].read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    rows = [row for row in rows if len(row) >= 5 and row[1] == "cylinder"]
    if not rows:
        return {}
    newest = rows[-1]
    return {
        "yplus_min": float(newest[2]),
        "yplus_max": float(newest[3]),
        "yplus_avg": float(newest[4]),
    }


def _drag_per_m(case: Path, height_m: float, window: int = 100) -> float:
    files = sorted(
        (case / "postProcessing" / "forces").glob("*/forces.dat"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not files:
        return 0.0
    samples: list[float] = []
    for line in files[0].read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        values = line.replace("(", " ").replace(")", " ").split()
        try:
            numbers = [float(value) for value in values]
        except ValueError:
            continue
        if len(numbers) >= 12:
            samples.append(numbers[1] + numbers[4])
    if not samples:
        return 0.0
    tail = samples[-max(1, min(window, len(samples))):]
    # The 3D patch spans the whole column; report force per metre of span so
    # it is directly comparable with the 2D verification case.
    return abs(sum(tail) / len(tail)) / max(height_m, 1e-9)


def _latest_complete_time(case: Path) -> int:
    latest = 0
    for child in case.iterdir():
        if not child.is_dir():
            continue
        if not all((child / name).is_file() for name in ("U", "p", "k", "omega")):
            continue
        try:
            latest = max(latest, int(float(child.name)))
        except ValueError:
            continue
    return latest


def _set_window(case: Path, start: int, end: int) -> None:
    path = case / "system" / "controlDict"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"^startFrom\s+\w+;", "startFrom startTime;", text, count=1, flags=re.M)
    text = re.sub(r"^startTime\s+[\d.eE+-]+;", f"startTime {start};", text, count=1, flags=re.M)
    text = re.sub(r"^endTime\s+[\d.eE+-]+;", f"endTime {end};", text, count=1, flags=re.M)
    path.write_text(text, encoding="utf-8")


def _clear_solution_times(case: Path) -> None:
    for child in case.iterdir():
        if not child.is_dir():
            continue
        try:
            value = float(child.name)
        except ValueError:
            continue
        if value > 0.0:
            shutil.rmtree(child)


def run(
    case_dir: str | Path,
    diameter: float,
    draft: float,
    wind_speed: float,
    end_time: int = 600,
    on_progress=None,
    target_cells: int = N_WEDGE * N_RAD * N_TAN * N_Z,
    resume: bool = False,
    on_mesh_ready=None,
) -> dict[str, Any]:
    case = Path(case_dir).resolve()
    restart_from = _latest_complete_time(case) if resume else 0
    if restart_from > 0 and (case / "system" / "blockMeshDict").is_file():
        n_tan, n_z = o_grid_counts(target_cells)
        radius = diameter / 2.0
        radii = _geometric_radii(radius, radius * R_OUT_FACTOR)
        info = {
            "radius_m": radius,
            "draft_m": draft,
            "domain_radius_m": radii[-1],
            "first_cell_mm": round((radii[1] - radii[0]) * 1000, 3),
            "cells": N_WEDGE * N_RAD * n_tan * n_z,
            "target_cells": int(target_cells),
            "n_tangential": n_tan,
            "n_axial": n_z,
        }
    else:
        restart_from = 0
        info = write_case(
            case,
            diameter,
            draft,
            wind_speed,
            end_time=end_time,
            target_cells=target_cells,
        )
        _clear_solution_times(case)
        shutil.rmtree(case / "postProcessing", ignore_errors=True)

    if on_progress:
        on_progress(0.02, "生成 O 型网格")
    mesh = run_openfoam_command(case, ["blockMesh"], timeout=None)
    if mesh.get("returncode") != 0:
        raise RuntimeError("blockMesh failed:\n" + (mesh.get("stdout_tail") or ""))

    if on_progress:
        on_progress(0.05, "检查 O 型网格质量")
    check = run_openfoam_command(case, ["checkMesh"], timeout=None)
    check_log = "\n".join(
        part
        for part in (
            check.get("stdout_full") or check.get("stdout_tail") or "",
            check.get("stderr_tail") or "",
        )
        if part
    )
    (case / "log.checkMesh").write_text(check_log, encoding="utf-8")
    if (
        check.get("returncode") != 0
        or (
            "Mesh OK." not in check_log
            and "Failed 0 mesh checks" not in check_log
        )
    ):
        raise RuntimeError(
            "O-grid checkMesh 未通过：\n" + check_log[-3000:]
        )
    cells_match = re.search(
        r"^\s*cells:\s*(\d+)",
        check_log,
        re.MULTILINE,
    )
    actual_cells = int(cells_match.group(1)) if cells_match else info["cells"]
    budget = cell_budget_metrics(info["target_cells"], actual_cells)
    if not budget["cell_budget_ok"]:
        raise RuntimeError(
            f"O-grid 网格数偏离目标：{budget['cell_budget_error_pct']:+.1f}%"
        )
    if on_mesh_ready is not None:
        on_mesh_ready()

    if on_progress:
        on_progress(0.08, "启动三维 RANS")

    logs: list[str] = []
    start = restart_from
    window = (
        start + max(600, int(end_time))
        if start > 0
        else max(1, int(end_time))
    )
    while True:
        _set_window(case, start, window)

        def on_line(line: str, *, _start=start, _window=window) -> None:
            match = re.match(r"^\s*Time\s*=\s*(\d+)", line)
            if match and on_progress:
                step = int(match.group(1))
                fraction = 0.08 + 0.87 * min(
                    1.0, max(0, step - _start) / max(1, _window - _start)
                )
                on_progress(
                    fraction,
                    f"三维 RANS 迭代 {step}/{_window}",
                )

        solve = run_openfoam_command_streaming(
            case,
            ["foamRun", "-solver", "incompressibleFluid"],
            on_line,
            timeout=None,
        )
        chunk = solve.get("stdout_full") or solve.get("stdout_tail") or ""
        logs.append(chunk)
        if solve.get("returncode") != 0:
            raise RuntimeError("foamRun failed:\n" + chunk[-3000:])
        if pause_requested(case):
            raise SolverPaused("O-grid RANS paused at a safe checkpoint")
        if "SIMPLE solution converged" in chunk:
            break
        latest = _latest_complete_time(case)
        if latest <= start:
            raise RuntimeError(
                "RANS 退出但没有新的完整时间步，不能判定为完成"
            )
        start = latest
        window = latest + max(600, int(end_time))
        if on_progress:
            on_progress(
                0.92,
                f"未达到收敛判据，从 t={latest} 自动续算到 t={window}",
            )
    log = "".join(logs)
    (case / "log.foamRun").write_text(log, encoding="utf-8")

    yplus = _last_yplus(case)
    drag = _drag_per_m(case, draft)
    dynamic = 0.5 * 1.225 * wind_speed * wind_speed
    cd = drag / (dynamic * diameter) if diameter else 0.0
    in_range = (
        YPLUS_MIN <= yplus.get("yplus_avg", 0.0) <= YPLUS_MAX
        and yplus.get("yplus_min", 0.0) >= YPLUS_MIN
    )
    return {
        "mode": "ogrid3d",
        "solver": "kOmegaSST",
        "state": "succeeded",
        "cells": actual_cells,
        **budget,
        "n_tangential": info["n_tangential"],
        "n_axial": info["n_axial"],
        "first_cell_mm": info["first_cell_mm"],
        "domain_radius_m": info["domain_radius_m"],
        "drag_N_per_m": drag,
        "cd": cd,
        "drag_kN_total": drag * draft / 1e3,
        "converged": True,
        "yplus_gate_passed": in_range,
        "yplus_limits": [YPLUS_MIN, YPLUS_MAX],
        **yplus,
    }
