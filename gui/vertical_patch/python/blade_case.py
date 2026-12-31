"""Blade-resolved rotor case: NREL 5 MW surfaces + MRF rotating zone.

This is the fidelity step above the actuator disk: three lofted blades built
from the shared NREL 5 MW station table, a cylindrical MRF cell zone, steady
k-omega SST RANS and a forces function object on the blade patches.
"""

from __future__ import annotations

import math
from pathlib import Path

from .blade_geometry import (
    HUB_RADIUS,
    blade_surface,
    case_revision as case_revision,
    hub_surface,
)


def _tri(out: list[str], a, b, c) -> None:
    out.append("  facet normal 0 0 0\n    outer loop\n")
    for p in (a, b, c):
        out.append(f"      vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}\n")
    out.append("    endloop\n  endfacet\n")


def write_blades_stl(
    path: Path,
    *,
    rotor_radius: float = 63.0,
    rotor_x: float = -8.0,
    hub_z: float = 90.0,
    blades: int = 3,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_hub_radius: float = 1.5,
) -> None:
    out = ["solid blades\n"]
    for k in range(blades):
        theta = 2.0 * math.pi * k / blades
        vertices, faces = blade_surface(
            rotor_radius=rotor_radius,
            rotor_x=rotor_x,
            hub_z=hub_z,
            angle=theta,
            chord_scale=chord_scale,
            thickness_scale=thickness_scale,
            root_hub_radius=root_hub_radius,
        )
        for a, b, c in faces:
            _tri(out, vertices[a], vertices[b], vertices[c])
    out.append("endsolid blades\n")
    path.write_text("".join(out), encoding="utf-8")


def write_hub_stl(
    path: Path,
    *,
    rotor_x: float = -8.0,
    hub_z: float = 90.0,
    hub_radius: float = HUB_RADIUS,
) -> None:
    out = ["solid hub\n"]
    vertices, faces = hub_surface(
        rotor_x=rotor_x,
        hub_z=hub_z,
        radius=hub_radius,
    )
    for a, b, c in faces:
        _tri(out, vertices[a], vertices[b], vertices[c])
    out.append("endsolid hub\n")
    path.write_text("".join(out), encoding="utf-8")


def write_tower_stl(path: Path, *, tower_x: float, hub_z: float, radius: float = 3.2) -> None:
    out = ["solid tower\n"]
    n = 16
    for i in range(n):
        a0 = 2 * math.pi * i / n
        a1 = 2 * math.pi * (i + 1) / n
        p0 = (tower_x + radius * math.cos(a0), radius * math.sin(a0), 0.0)
        p1 = (tower_x + radius * math.cos(a1), radius * math.sin(a1), 0.0)
        q0 = (p0[0], p0[1], hub_z)
        q1 = (p1[0], p1[1], hub_z)
        _tri(out, p0, p1, q1)
        _tri(out, p0, q1, q0)
    # caps keep the surface closed so snappy does not leak
    for z, flip in ((0.0, True), (hub_z, False)):
        centre = (tower_x, 0.0, z)
        for i in range(n):
            a0 = 2 * math.pi * i / n
            a1 = 2 * math.pi * (i + 1) / n
            p0 = (tower_x + radius * math.cos(a0), radius * math.sin(a0), z)
            p1 = (tower_x + radius * math.cos(a1), radius * math.sin(a1), z)
            if flip:
                _tri(out, centre, p1, p0)
            else:
                _tri(out, centre, p0, p1)
    out.append("endsolid tower\n")
    path.write_text("".join(out), encoding="utf-8")


def write_case(
    case: str | Path,
    *,
    wind: float = 11.4,
    rpm: float = 12.0,
    rotor_radius: float = 63.0,
    hub_z: float = 90.0,
    rotor_x: float = -8.0,
    hub_radius: float = HUB_RADIUS,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_hub_radius: float = 1.5,
    surface_level: int = 5,
    surface_layer_count: int = 0,
    first_layer_m: float = 0.006,
    end_time: int = 1000,
) -> Path:
    """Steady blade-resolved MRF case. Returns the case directory."""
    case = Path(case)
    if not 3 <= surface_level <= 7:
        raise ValueError("surface_level must be between 3 and 7")
    if surface_layer_count < 0:
        raise ValueError("surface_layer_count must be non-negative")
    if surface_layer_count and first_layer_m <= 0.0:
        raise ValueError("first_layer_m must be positive when layers are enabled")
    for sub in ("0", "constant/triSurface", "system"):
        (case / sub).mkdir(parents=True, exist_ok=True)
    write_blades_stl(
        case / "constant" / "triSurface" / "blades.stl",
        rotor_radius=rotor_radius,
        rotor_x=rotor_x,
        hub_z=hub_z,
        chord_scale=chord_scale,
        thickness_scale=thickness_scale,
        root_hub_radius=root_hub_radius,
    )
    write_hub_stl(
        case / "constant" / "triSurface" / "hub.stl",
        rotor_x=rotor_x,
        hub_z=hub_z,
        hub_radius=hub_radius,
    )
    write_tower_stl(
        case / "constant" / "triSurface" / "tower.stl",
        tower_x=0.0,
        hub_z=hub_z,
    )

    r = rotor_radius
    x0, x1 = -2.2 * r, 4.2 * r
    hy = 2.2 * r
    z0, z1 = 0.0, hub_z + 1.6 * r
    bg = 8.0
    nx = int(round((x1 - x0) / bg))
    ny = int(round(2 * hy / bg))
    nz = int(round((z1 - z0) / bg))
    (case / "system" / "blockMeshDict").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 1;
vertices
(
    ({x0:g} {-hy:g} {z0:g})
    ({x1:g} {-hy:g} {z0:g})
    ({x1:g} {hy:g} {z0:g})
    ({x0:g} {hy:g} {z0:g})
    ({x0:g} {-hy:g} {z1:g})
    ({x1:g} {-hy:g} {z1:g})
    ({x1:g} {hy:g} {z1:g})
    ({x0:g} {hy:g} {z1:g})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet   {{ type patch; faces ((0 4 7 3)); }}
    outlet  {{ type patch; faces ((2 6 5 1)); }}
    sides   {{ type patch; faces ((1 5 4 0) (3 7 6 2)); }}
    ground  {{ type wall;  faces ((0 3 2 1)); }}
    top     {{ type patch; faces ((4 5 6 7)); }}
);
mergePatchPairs ();
""",
        encoding="utf-8",
    )

    add_layers = surface_layer_count > 0
    layer_patch_entries = (
        f'blades {{ nSurfaceLayers {surface_layer_count}; }}\n        '
        f'hub {{ nSurfaceLayers {surface_layer_count}; }}\n        '
        f'tower {{ nSurfaceLayers {max(2, surface_layer_count - 1)}; }}'
        if add_layers
        else ""
    )
    (case / "system" / "snappyHexMeshDict").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
castellatedMesh true;
snap true;
addLayers {str(add_layers).lower()};
geometry
{{
    blades.stl {{ type triSurfaceMesh; file "blades.stl"; name blades; }}
    hub.stl    {{ type triSurfaceMesh; file "hub.stl";    name hub;    }}
    tower.stl  {{ type triSurfaceMesh; file "tower.stl";  name tower;  }}
    rotorZone  {{ type searchableBox; min ({rotor_x - 6:g} {-r:g} {hub_z - r:g});
                                     max ({rotor_x + 6:g} {r:g} {hub_z + r:g}); }}
    wake       {{ type searchableBox; min (0 {-0.9 * r:g} {hub_z - r:g});
                                     max ({x1:g} {0.9 * r:g} {hub_z + r:g}); }}
}}
castellatedMeshControls
{{
    maxLocalCells 3000000;
    maxGlobalCells 4000000;
    minRefinementCells 20;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 3;
    features ();
    refinementSurfaces
    {{
        blades {{ level ({surface_level} {surface_level}); patchInfo {{ type wall; }} }}
        hub    {{ level ({surface_level} {surface_level}); patchInfo {{ type wall; }} }}
        tower  {{ level (3 3); patchInfo {{ type wall; }} }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        rotorZone {{ mode inside; levels ((1e15 2)); }}
        wake      {{ mode inside; levels ((1e15 1)); }}
    }}
    locationInMesh ({x0 + 5:g} 0 {z1 - 5:g});
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 30;
    nRelaxIter 5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    layers {{ {layer_patch_entries} }}
    relativeSizes false;
    firstLayerThickness {first_layer_m:g};
    expansionRatio 1.2;
    minThickness {first_layer_m * 0.35:g};
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.8;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 70;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality -1e15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.02;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
}}
debug 0;
mergeTolerance 1e-6;
""",
        encoding="utf-8",
    )

    (case / "system" / "topoSetDict").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}
actions
(
    {{
        name rotorZone; type cellZoneSet; action new;
        source cylinderToCell;
        sourceInfo {{ point1 ({rotor_x - 4:g} 0 {hub_z:g});
                      point2 ({rotor_x + 4:g} 0 {hub_z:g});
                      radius {r + 0.5:g}; }}
    }}
);
""",
        encoding="utf-8",
    )

    omega = rpm * 2.0 * math.pi / 60.0
    (case / "constant" / "MRFProperties").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object MRFProperties; }}
MRF
{{
    cellZone    rotorZone;
    origin      ({rotor_x:g} 0 {hub_z:g});
    axis        (1 0 0);
    omega       {omega:.9g};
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
viscosityModel  constant;
nu              1.5e-05;
""",
        encoding="utf-8",
    )

    (case / "0" / "U").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({wind:g} 0 0);
boundaryField
{{
    inlet  {{ type fixedValue; value uniform ({wind:g} 0 0); }}
    outlet {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
    sides  {{ type slip; }}
    top    {{ type slip; }}
    ground {{ type slip; }}
    blades {{ type MRFnoSlip; }}
    hub    {{ type MRFnoSlip; }}
    tower  {{ type noSlip; }}
}}
""",
        encoding="utf-8",
    )
    (case / "0" / "p").write_text(
        """FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet  { type fixedFluxPressure; value uniform 0; }
    outlet { type fixedValue; value uniform 0; }
    sides  { type fixedFluxPressure; value uniform 0; }
    top    { type fixedFluxPressure; value uniform 0; }
    ground { type fixedFluxPressure; value uniform 0; }
    blades { type fixedFluxPressure; value uniform 0; }
    hub    { type fixedFluxPressure; value uniform 0; }
    tower  { type fixedFluxPressure; value uniform 0; }
}
""",
        encoding="utf-8",
    )
    (case / "0" / "k").write_text(
        """FoamFile { version 2.0; format ascii; class volScalarField; object k; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0.5;
boundaryField
{
    inlet  { type fixedValue; value uniform 0.5; }
    outlet { type inletOutlet; inletValue uniform 0.5; value uniform 0.5; }
    sides  { type slip; }
    top    { type slip; }
    ground { type slip; }
    blades { type kqRWallFunction; value uniform 0.5; }
    hub    { type kqRWallFunction; value uniform 0.5; }
    tower  { type kqRWallFunction; value uniform 0.5; }
}
""",
        encoding="utf-8",
    )
    (case / "0" / "omega").write_text(
        """FoamFile { version 2.0; format ascii; class volScalarField; object omega; }
dimensions [0 0 -1 0 0 0 0];
internalField uniform 5;
boundaryField
{
    inlet  { type fixedValue; value uniform 5; }
    outlet { type inletOutlet; inletValue uniform 5; value uniform 5; }
    sides  { type slip; }
    top    { type slip; }
    ground { type slip; }
    blades { type omegaWallFunction; value uniform 5; }
    hub    { type omegaWallFunction; value uniform 5; }
    tower  { type omegaWallFunction; value uniform 5; }
}
""",
        encoding="utf-8",
    )
    (case / "0" / "nut").write_text(
        """FoamFile { version 2.0; format ascii; class volScalarField; object nut; }
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet  { type calculated; value uniform 0; }
    outlet { type calculated; value uniform 0; }
    sides  { type calculated; value uniform 0; }
    top    { type calculated; value uniform 0; }
    ground { type calculated; value uniform 0; }
    blades { type nutkWallFunction; value uniform 0; }
    hub    { type nutkWallFunction; value uniform 0; }
    tower  { type nutkWallFunction; value uniform 0; }
}
""",
        encoding="utf-8",
    )
    (case / "system" / "fvSchemes").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) Gauss linearUpwind grad(U);
    div(phi,k) Gauss upwind;
    div(phi,omega) Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""",
        encoding="utf-8",
    )
    (case / "system" / "fvSolution").write_text(
        """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; smoother DIC; tolerance 1e-8; relTol 0.05; nCellsInCoarsestLevel 20; }
    U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-7; relTol 0.1; }
    "(k|omega)" { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-7; relTol 0.1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 1e-4; U 1e-5; "(k|omega)" 1e-5; }
}
relaxationFactors
{
    equations { ".*" 0.7; }
    fields { p 0.3; }
}
""",
        encoding="utf-8",
    )
    (case / "system" / "controlDict").write_text(
        f"""FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application foamRun;
solver incompressibleFluid;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {end_time};
deltaT 1;
writeControl timeStep;
writeInterval 100;
writeFormat binary;
runTimeModifiable yes;
functions
{{
    forces
    {{
        type forces;
        libs ("libforces.so");
        patches (blades hub);
        rho rhoInf;
        rhoInf 1.225;
        CofR ({rotor_x:g} 0 {hub_z:g});
        writeControl timeStep;
        writeInterval 20;
    }}
    yPlus
    {{
        type yPlus;
        libs ("libfieldFunctionObjects.so");
        patches (blades);
        writeControl timeStep;
        writeInterval 20;
    }}
}}
""",
        encoding="utf-8",
    )
    (case / "system" / "decomposeParDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
        "numberOfSubdomains 4;\nmethod scotch;\n",
        encoding="utf-8",
    )
    return case
