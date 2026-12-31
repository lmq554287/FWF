"""Two-dimensional RANS (k-omega SST) of the submerged cylinder.

The 3D case cannot be wall-resolved on a 16 GB workstation: the surface cell
is 1.4 m, which puts y+ near 2e4, while wall functions need 30-300.  A 2D
cross-section removes the cell-count constraint entirely, so the near-wall
mesh can be built explicitly and the turbulence model becomes physically
meaningful.

The mesh is a hand-written O-grid: 20 explicit radial blocks whose thickness
follows a geometric series, so the first cell height is exact rather than the
result of a mesher's layer insertion.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from .openfoam_adapter import run_openfoam_command

N_WEDGE = 8
N_RAD = 20
N_TAN = 36
RATIO = 1.5
R_OUT_FACTOR = 12.0
YPLUS_MIN = 30.0
YPLUS_MAX = 300.0


def _geometric_radii(r_in: float, r_out: float, count: int = N_RAD) -> list[float]:
    first = (r_out - r_in) * (RATIO - 1.0) / (RATIO ** count - 1.0)
    radii = [r_in]
    for _ in range(count):
        radii.append(radii[-1] + first)
        first *= RATIO
    return radii


def _block_mesh_dict(radii: list[float]) -> str:
    vertices = []
    for z in (0.0, 1.0):
        for wedge in range(N_WEDGE):
            angle = 2.0 * math.pi * wedge / N_WEDGE
            for radius in radii:
                vertices.append(
                    (radius * math.cos(angle), radius * math.sin(angle), z)
                )

    def vid(z_index: int, wedge: int, k: int) -> int:
        return (
            z_index * (N_WEDGE * len(radii))
            + (wedge % N_WEDGE) * len(radii)
            + k
        )

    blocks, walls, fars, empties = [], [], [], []
    for wedge in range(N_WEDGE):
        for k in range(len(radii) - 1):
            a0, a1 = vid(0, wedge, k), vid(0, wedge + 1, k)
            b0, b1 = vid(0, wedge, k + 1), vid(0, wedge + 1, k + 1)
            t0, t1 = vid(1, wedge, k), vid(1, wedge + 1, k)
            u0, u1 = vid(1, wedge, k + 1), vid(1, wedge + 1, k + 1)
            blocks.append(
                f"    hex ({a0} {b0} {b1} {a1} {t0} {u0} {u1} {t1}) "
                f"(1 {N_TAN} 1) simpleGrading (1 1 1)"
            )
            if k == 0:
                walls.append(f"({a0} {a1} {t1} {t0})")
            if k == len(radii) - 2:
                fars.append(f"({b0} {b1} {u1} {u0})")
            empties.append(f"({a0} {b0} {b1} {a1})")
            empties.append(f"({t0} {u0} {u1} {t1})")

    edges = []
    for z_index, z in enumerate((0.0, 1.0)):
        for wedge in range(N_WEDGE):
            middle = 2.0 * math.pi * (wedge + 0.5) / N_WEDGE
            for k, radius in enumerate(radii):
                a = vid(z_index, wedge, k)
                b = vid(z_index, wedge + 1, k)
                edges.append(
                    f"    arc {a} {b} "
                    f"({radius * math.cos(middle):.6f} "
                    f"{radius * math.sin(middle):.6f} {z:.1f})"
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
{chr(10).join('    (%.6f %.6f %.1f)' % v for v in vertices)}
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
    frontAndBack
    {{
        type empty;
        faces
        (
{indent(empties)}
        );
    }}
);

mergePatchPairs
();
"""


def _foam_file(class_name: str, object_name: str, body: str) -> str:
    return (
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n"
        f"    class {class_name};\n    object {object_name};\n}}\n\n{body}"
    )


def write_case(
    case_dir: str | Path,
    diameter: float,
    draft: float,
    wind_speed: float,
    *,
    rho_air: float = 1.225,
    nu: float = 1.5e-05,
    end_time: int = 400,
) -> dict[str, Any]:
    case = Path(case_dir)
    for sub in ("system", "constant", "0"):
        (case / sub).mkdir(parents=True, exist_ok=True)

    radius = diameter / 2.0
    radii = _geometric_radii(radius, radius * R_OUT_FACTOR)
    (case / "system" / "blockMeshDict").write_text(
        _block_mesh_dict(radii), encoding="utf-8"
    )

    k_inf = 1.5 * (0.05 * wind_speed) ** 2
    omega_inf = k_inf ** 0.5 / (0.09 ** 0.25 * 0.07 * diameter)

    (case / "0" / "U").write_text(_foam_file(
        "volVectorField", "U",
        "dimensions      [0 1 -1 0 0 0 0];\n"
        f"internalField   uniform ({wind_speed} 0 0);\n\n"
        "boundaryField\n{\n"
        f"    farfield {{ type inletOutlet; inletValue uniform ({wind_speed} 0 0); "
        f"value uniform ({wind_speed} 0 0); }}\n"
        "    cylinder { type noSlip; }\n"
        "    frontAndBack { type empty; }\n}\n"), encoding="utf-8")
    (case / "0" / "p").write_text(_foam_file(
        "volScalarField", "p",
        "dimensions      [0 2 -2 0 0 0 0];\ninternalField   uniform 0;\n\n"
        "boundaryField\n{\n"
        "    farfield { type fixedValue; value uniform 0; }\n"
        "    cylinder { type zeroGradient; }\n"
        "    frontAndBack { type empty; }\n}\n"), encoding="utf-8")
    (case / "0" / "k").write_text(_foam_file(
        "volScalarField", "k",
        f"dimensions      [0 2 -2 0 0 0 0];\ninternalField   uniform {k_inf:.6g};\n\n"
        "boundaryField\n{\n"
        f"    farfield {{ type inletOutlet; inletValue uniform {k_inf:.6g}; "
        f"value uniform {k_inf:.6g}; }}\n"
        "    cylinder { type kqRWallFunction; value uniform 0.001; }\n"
        "    frontAndBack { type empty; }\n}\n"), encoding="utf-8")
    (case / "0" / "omega").write_text(_foam_file(
        "volScalarField", "omega",
        f"dimensions      [0 0 -1 0 0 0 0];\ninternalField   uniform {omega_inf:.6g};\n\n"
        "boundaryField\n{\n"
        f"    farfield {{ type inletOutlet; inletValue uniform {omega_inf:.6g}; "
        f"value uniform {omega_inf:.6g}; }}\n"
        "    cylinder { type omegaWallFunction; value uniform 1; }\n"
        "    frontAndBack { type empty; }\n}\n"), encoding="utf-8")
    (case / "0" / "nut").write_text(_foam_file(
        "volScalarField", "nut",
        "dimensions      [0 2 -1 0 0 0 0];\ninternalField   uniform 0;\n\n"
        "boundaryField\n{\n"
        "    farfield { type calculated; value uniform 0; }\n"
        "    cylinder { type nutkWallFunction; value uniform 0; }\n"
        "    frontAndBack { type empty; }\n}\n"), encoding="utf-8")

    (case / "constant" / "physicalProperties").write_text(_foam_file(
        "dictionary", "physicalProperties",
        f"viscosityModel  constant;\nnu              {nu};\n"),
        encoding="utf-8")
    (case / "constant" / "momentumTransport").write_text(_foam_file(
        "dictionary", "momentumTransport",
        "simulationType  RAS;\n\nRAS\n{\n    model           kOmegaSST;\n"
        "    turbulence      on;\n}\n"), encoding="utf-8")

    (case / "system" / "fvSchemes").write_text(_foam_file(
        "dictionary", "fvSchemes",
        "ddtSchemes { default steadyState; }\n\n"
        "gradSchemes { default Gauss linear; }\n\n"
        "divSchemes\n{\n    default none;\n"
        "    div(phi,U)      Gauss limitedLinearV 1;\n"
        "    div(phi,k)      Gauss upwind;\n"
        "    div(phi,omega)  Gauss upwind;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n\n"
        "laplacianSchemes { default Gauss linear corrected; }\n\n"
        "interpolationSchemes { default linear; }\n\n"
        "snGradSchemes { default corrected; }\n\n"
        "wallDist { method meshWave; }\n"), encoding="utf-8")
    (case / "system" / "fvSolution").write_text(_foam_file(
        "dictionary", "fvSolution",
        "solvers\n{\n"
        "    p { solver GAMG; tolerance 1e-7; relTol 0.01; smoother GaussSeidel; }\n"
        "    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }\n"
        "    k { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.1; }\n"
        "    omega { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.1; }\n"
        "}\n\n"
        "SIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n    consistent yes;\n"
        "    residualControl { p 1e-4; U 1e-5; }\n}\n\n"
        "relaxationFactors\n{\n    equations { U 0.7; k 0.7; omega 0.7; }\n}\n"),
        encoding="utf-8")
    (case / "system" / "controlDict").write_text(_foam_file(
        "dictionary", "controlDict",
        "application     foamRun;\nstartFrom       startTime;\nstartTime       0;\n"
        f"stopAt          endTime;\nendTime         {end_time};\ndeltaT          1;\n"
        "writeControl    timeStep;\nwriteInterval   100;\nwriteFormat     ascii;\n\n"
        "functions\n{\n"
        "    yPlus\n    {\n        type            yPlus;\n"
        "        libs            (\"libfieldFunctionObjects.so\");\n"
        "        writeControl    writeTime;\n    }\n"
        "    forces\n    {\n        type            forces;\n"
        "        libs            (\"libforces.so\");\n"
        "        patches         (cylinder);\n        rho             rhoInf;\n"
        f"        rhoInf          {rho_air};\n        CofR            (0 0 0);\n"
        "        writeControl    timeStep;\n        writeInterval   1;\n    }\n"
        "}\n"), encoding="utf-8")

    return {
        "radius_m": radius,
        "domain_radius_m": radii[-1],
        "first_cell_mm": round((radii[1] - radii[0]) * 1000, 3),
        "blocks": N_WEDGE * (N_RAD + 1) * N_TAN,
    }


def _last_yplus(case: Path) -> dict[str, float]:
    files = sorted((case / "postProcessing" / "yPlus").glob("*/yPlus.dat"))
    if not files:
        return {}
    rows = [
        line.split()
        for line in files[-1].read_text(encoding="utf-8", errors="ignore").splitlines()
        if not line.startswith("#")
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


def _drag_per_m(case: Path) -> float:
    files = sorted((case / "postProcessing" / "forces").glob("*/forces.dat"))
    if not files:
        return 0.0
    samples = []
    for line in files[-1].read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        values = line.replace("(", " ").replace(")", " ").split()
        try:
            numbers = [float(v) for v in values]
        except ValueError:
            continue
        if len(numbers) >= 12:
            samples.append(abs(numbers[1] + numbers[4]))
    tail = samples[-100:]
    return sum(tail) / len(tail) if tail else 0.0


_RENDER = """
from paraview.simple import *

CASE = {case!r}
MESH_OUT = {mesh_out!r}
CLOUD_OUT = {cloud_out!r}

view = GetActiveViewOrCreate("RenderView")
view.ViewSize = [1000, 760]
view.BackgroundColorMode = "Single Color"
view.UseColorPaletteForBackground = 0
view.Background = [0.025, 0.035, 0.055]
view.OrientationAxesVisibility = 0

marker = CASE + "/case.foam"
open(marker, "w").close()
reader = OpenFOAMReader(registrationName="case", FileName=marker)
reader.MeshRegions = ["internalMesh"]
reader.CellArrays = ["U", "p"]
reader.UpdatePipeline()

bounds = reader.GetDataInformation().GetBounds()
span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])
centre = [(bounds[0] + bounds[1]) / 2.0, (bounds[2] + bounds[3]) / 2.0]

slice_filter = Slice(Input=reader)
slice_filter.SliceType = "Plane"
slice_filter.SliceType.Origin = [0.0, 0.0, 0.5]
slice_filter.SliceType.Normal = [0.0, 0.0, 1.0]
calculator = Calculator(Input=slice_filter)
calculator.ResultArrayName = "Umag"
calculator.Function = "mag(U)"

display = Show(calculator, view)
ColorBy(display, ("POINTS", "Umag"))
display.RescaleTransferFunctionToDataRange(True, False)
display.SetScalarBarVisibility(view, True)
view.ResetCamera()
camera = view.GetActiveCamera()
camera.SetPosition(centre[0], centre[1], 400.0)
camera.SetFocalPoint(centre[0], centre[1], 0.5)
camera.SetViewUp(0.0, 1.0, 0.0)
camera.SetParallelProjection(1)
camera.SetParallelScale(span * 0.55)
Render()
SaveScreenshot(CLOUD_OUT, view, ImageResolution=[1000, 760])

surface = ExtractSurface(Input=reader)
surface.UpdatePipeline()
display2 = Show(surface, view)
display2.Representation = "Surface With Edges"
display2.ColorArrayName = ["POINTS", ""]
display2.AmbientColor = [0.16, 0.24, 0.34]
display2.DiffuseColor = [0.16, 0.24, 0.34]
display2.EdgeColor = [0.55, 0.76, 1.0]
Hide(display, view)
view.ResetCamera()
camera.SetParallelScale(span * 0.55)
Render()
SaveScreenshot(MESH_OUT, view, ImageResolution=[1000, 760])
"""


def render_images(case_dir: str | Path, mesh_png: str | Path,
                  cloud_png: str | Path) -> dict[str, Any]:
    """Render the 2D slice contour and the mesh outline in one pvpython run."""
    from .postprocess import _run_pvpython

    case = Path(case_dir).resolve()
    mesh_out = Path(mesh_png).resolve()
    cloud_out = Path(cloud_png).resolve()
    script = _RENDER.format(
        case=str(case), mesh_out=str(mesh_out), cloud_out=str(cloud_out)
    )
    run = _run_pvpython(case, script)
    if not cloud_out.exists() or not mesh_out.exists():
        raise RuntimeError("ParaView did not produce the 2D images")
    return {"mesh_image": str(mesh_out), "image": str(cloud_out), **run}


def run(
    case_dir: str | Path,
    diameter: float,
    draft: float,
    wind_speed: float,
    end_time: int = 400,
) -> dict[str, Any]:
    case = Path(case_dir).resolve()
    info = write_case(case, diameter, draft, wind_speed, end_time=end_time)

    mesh = run_openfoam_command(case, ["blockMesh"], timeout=300)
    if mesh.get("returncode") != 0:
        raise RuntimeError("blockMesh failed:\n" + (mesh.get("stdout_tail") or ""))

    solve = run_openfoam_command(
        case, ["foamRun", "-solver", "incompressibleFluid"], timeout=900
    )
    log = solve.get("stdout_full") or ""
    if solve.get("returncode") != 0:
        raise RuntimeError("foamRun failed:\n" + log[-3000:])

    yplus = _last_yplus(case)
    drag = _drag_per_m(case)
    dynamic = 0.5 * 1.225 * wind_speed * wind_speed
    cd = drag / (dynamic * diameter) if diameter else 0.0
    in_range = (
        YPLUS_MIN <= yplus.get("yplus_avg", 0.0) <= YPLUS_MAX
        and yplus.get("yplus_min", 0.0) >= YPLUS_MIN
    )
    cells = 0
    match = re.search(r"nCells:\s*(\d+)", log)
    if match:
        cells = int(match.group(1))

    images: dict[str, Any] = {}
    try:
        images = render_images(
            case, case / "mesh_preview.png", case / "cloud_Umag.png"
        )
    except Exception:  # noqa: BLE001
        images = {}

    return {
        "mode": "rans2d",
        "solver": "kOmegaSST",
        "state": "succeeded",
        "cells": cells or info["blocks"],
        "first_cell_mm": info["first_cell_mm"],
        "domain_radius_m": info["domain_radius_m"],
        "drag_N_per_m": drag,
        "cd": cd,
        "drag_kN_total": drag * draft / 1e3,
        "converged": "SIMPLE solution converged" in log,
        "yplus_gate_passed": in_range,
        "yplus_limits": [YPLUS_MIN, YPLUS_MAX],
        **images,
        **yplus,
    }
