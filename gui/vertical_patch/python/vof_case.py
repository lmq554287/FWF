"""Blade-resolved wave + free-surface case, built from a bundled template.

The template under ``openfoam/vof_coupled`` stores only dictionaries, the
platform surface and uniform initial fields.  Every run regenerates the volume
mesh, the rotor cell zone, the Stokes5 wave field and the air-side inflow, so
the case directory stays small (about 1 MB) and ships with the package.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .openfoam_adapter import (
    PROJECT_ROOT,
    run_openfoam_command,
    run_openfoam_command_streaming,
)
from .blade_case import (
    case_revision as rotor_case_revision,
    write_blades_stl,
    write_hub_stl,
)
from .blade_geometry import (
    CHORD_SAMPLES,
    REFERENCE_RADIUS,
    SPAN_SUBDIVISIONS,
    smooth_sections,
)
from .blade_wall_mesh import BladeWallMeshPlan, plan_blade_wall_mesh
from .geometry import TurbineParameters
from .mesh_budget import cell_budget_metrics
from .mesh_acceptance import (
    blade_layer_gate,
    parse_blade_layer_coverage,
    surface_check_gate,
)
from .fowt_design import design_for
from .mesh_refinement import (
    RefinementRegion,
    cylinder_region,
    plane_region,
    render_refinement_regions,
)
from .native_core import native
from .mesh_cache import MESH_CACHE_VERSION, MeshCache
from .vof_physics import finite_depth_wavelength

TEMPLATE = PROJECT_ROOT / "openfoam" / "vof_coupled"

DEFAULT_WIND = 11.4
DEFAULT_RPM = 12.0
DEFAULT_END_TIME = 2.0
# Four ranks measured 3.1x on this machine (126.6 s -> 41.0 s for the same
# 0.1 s of flow, identical thrust). Two ranks only gave 1.1x.
DEFAULT_CORES = min(4, max(1, (os.cpu_count() or 4) // 2))

# Background cell size for the wave/rotor case.  Halving this from 10 m to
# 8 m densifies every refinement level with it (level n = bg / 2**n), which is
# how "important regions get more cells" and "the whole field gets finer" are
# delivered at the same time.
BACKGROUND_CELL = 7.0
# Calibrated for the full blade-resolution mesh with independent tower,
# nacelle, MRF-core and local wake refinement. The old 970k reference described
# the pre-upgrade mesh and produced more than twice the requested cells once the
# curvature/wake refinements were enabled.
REFERENCE_MESH_CELLS = 1_700_000
DEFAULT_MESH_TARGET = 930_000

# --- ABL / sea-state constants ------------------------------------------------
# von Karman constant and the k-omega SST closure constant used by OpenFOAM's
# atmBoundaryLayer class.  With these the log-law inlet is self-consistent:
#   U(z)  = u*/kappa ln((z+z0)/z0)
#   k     = u*^2/sqrt(Cmu)              (constant with height)
#   omega = u*/(kappa (z+z0) sqrt(Cmu)) (= epsilon/(Cmu k), the k-omega image
#                                        of the standard ABL epsilon profile)
KAPPA = 0.41
CMU = 0.09
# Charnock (1955) open-sea roughness: z0 = alpha u*^2/g.  0.0144 is the value
# used for fully developed wind seas; it gives z0 ~ 2e-4 m at 10 m/s, i.e. a
# smooth sea, in contrast to the 0.03 m land/canopy value used before.
CHARNOCK = 0.0144
ZREF = 90.0


def geometry_signature(
    shape: str,
    diameter: float,
    draft: float,
    mesh_level: int,
    rotor_radius: float,
    hub_height: float,
    target_cells: int = DEFAULT_MESH_TARGET,
    turbine: dict[str, float] | None = None,
    wall_policy: dict[str, bool | float | int] | None = None,
) -> str:
    """Stable identity of all geometry inputs shared by UI and CFD."""
    from .openfoam_case import generator_revision

    payload = {
        "shape": str(shape),
        "diameter": round(float(diameter), 6),
        "draft": round(float(draft), 6),
        "mesh_level": int(mesh_level),
        "rotor_radius": round(float(rotor_radius), 6),
        "hub_height": round(float(hub_height), 6),
        "turbine": {
            key: round(float(value), 6)
            for key, value in sorted((turbine or {}).items())
        },
        "target_cells": int(target_cells),
        "blade_wall_policy": wall_policy or {},
        "rotor_revision": rotor_case_revision(),
        "platform_generator_revision": generator_revision(),
    }
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    )
    return digest.hexdigest()[:16]


def background_cell_for_target(
    target_cells: int | float,
    shape: str = "spar",
) -> float:
    """Background cell size for an approximate full-case cell budget."""
    target = max(float(target_cells), 100_000.0)
    cell = BACKGROUND_CELL * (REFERENCE_MESH_CELLS / target) ** (1.0 / 3.0)
    shape_factor = {
        "spar": 1.00,
        "semi": 1.11,
        "barge": 0.94,
    }.get(str(shape), 1.0)
    return round(max(4.5, min(18.0, cell * shape_factor)), 4)


def _domain(rotor_radius: float, hub_height: float, draft: float) -> dict:
    """Wave case extents driven by the rotor, not by a fixed template."""
    r = float(rotor_radius)
    return {
        "x0": -2.0 * r,
        "x1": 6.0 * r,
        "half_y": 3.0 * r,
        "z0": min(-1.2 * float(draft), -60.0),
        "z1": float(hub_height) + 1.6 * r,
        "split": max(2.0, 0.05 * r),
    }


def friction_velocity(wind: float, z0: float, zref: float = ZREF) -> float:
    """u* from the log law: U(zref) = u*/kappa ln((zref+z0)/z0)."""
    z0 = max(float(z0), 1e-6)
    return KAPPA * float(wind) / math.log((float(zref) + z0) / z0)


def charnock_z0(wind: float, zref: float = ZREF, alpha: float = CHARNOCK) -> float:
    """Aerodynamic roughness of the sea surface from the Charnock relation.

    u* depends on z0 and z0 depends on u*, so iterate to a fixed point.  The
    result is clipped to 1e-5..5e-3 m: below that the log law is meaningless
    on a 0.5 m cell, above it the sea is no longer "open water".
    """
    z0 = 1e-3
    for _ in range(24):
        ustar = friction_velocity(wind, z0, zref)
        z0 = min(max(alpha * ustar * ustar / 9.81, 1e-5), 5e-3)
    return z0


def abl_state(wind: float, z0: float | None = None, zref: float = ZREF) -> dict:
    """Friction velocity, k and the omega profile of a neutral ABL."""
    z0 = charnock_z0(wind, zref) if z0 is None else max(float(z0), 1e-6)
    ustar = friction_velocity(wind, z0, zref)
    return {
        "z0": z0,
        "ustar": ustar,
        "k": ustar * ustar / math.sqrt(CMU),
        "omega": lambda z: ustar
        / (KAPPA * max(float(z) + z0, z0) * math.sqrt(CMU)),
        "intensity": ustar / max(float(wind), 1e-6),
    }


def pm_sea_state(wind: float, z0: float, zref: float = ZREF) -> dict:
    """Fully developed (Pierson-Moskowitz) sea driven by the hub wind.

    Hs = 0.21 U10^2/g and Tp = 0.729 U10, the standard PM relations.  Wave
    steepness kA is capped at 0.14, the usual limit before Stokes V stops
    being a valid description and breaking has to be modelled instead.
    """
    z0 = max(float(z0), 1e-6)
    u10 = float(wind) * math.log((10.0 + z0) / z0) / math.log((zref + z0) / z0)
    hs = 0.21 * u10 * u10 / 9.81
    tp = 0.729 * u10
    lam = 9.81 * tp * tp / (2.0 * math.pi)
    steep = math.pi * hs / max(lam, 1e-6)
    capped = steep > 0.14
    if capped:
        hs = 0.14 * lam / math.pi
    return {
        "hs": hs,
        "period": tp,
        "length": lam,
        "u10": u10,
        "steepness": min(steep, 0.14),
        "capped": capped,
    }


def _edge_ratio(total: float, cells: int, edge: float, at_end: bool) -> float:
    """Expansion ratio that puts one cell at ``edge`` metres on one side.

    blockMesh grades a block with a single geometric ratio, so the cell next to
    the waterline can only be thin if the far side pays for it.  The ratio is
    found by bisection on the closed-form geometric series; when the requested
    edge is unreachable (it is larger than the uniform spacing) the block stays
    uniform.
    """
    total = float(total)
    cells = int(cells)
    edge = float(edge)
    if cells < 2 or total <= 0 or edge <= 0:
        return 1.0
    uniform = total / cells
    if at_end:
        # last cell = a r^(n-1), a = T (r-1)/(r^n-1); grows with r in (0,1]
        if edge >= uniform:
            return 1.0
        lo, hi = 0.05, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            a = total * (mid - 1.0) / (mid**cells - 1.0)
            if a * mid ** (cells - 1) < edge:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    # first cell = a; grows with r above 1
    if edge >= uniform:
        return 1.0
    lo, hi = 1.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        a = total * (mid - 1.0) / (mid**cells - 1.0)
        if a > edge:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _z_layout(dom: dict, bg: float = 10.0, waterline_dz: float = 0.6) -> tuple:
    z0, z1, zs = dom["z0"], dom["z1"], dom["split"]
    # One continuous water block and one continuous air block. Splitting each
    # phase at arbitrary z stations created visible cell-size steps even when
    # both blocks were individually graded.
    zc = [z0, zs, z1]
    counts = [
        max(12, int(round((zs - z0) / bg))),
        max(12, int(round((z1 - zs) / bg))),
    ]
    ratios = [
        _edge_ratio(zs - z0, counts[0], waterline_dz, at_end=True),
        _edge_ratio(z1 - zs, counts[1], waterline_dz, at_end=False),
    ]
    return zc, counts, ratios


def _layer_edges(total: float, cells: int, ratio: float) -> list[float]:
    """Cumulative offsets of each cell in a graded block."""
    a = total * (ratio - 1.0) / (ratio**cells - 1.0)
    out, z = [], 0.0
    for i in range(cells):
        z += a * ratio**i
        out.append(z)
    return out


def mesh_resolution(dom: dict, bg: float = 10.0, waterline_dz: float = 0.6) -> dict:
    """Achieved background resolution, for the UI and the mesh figure."""
    zc, counts, ratios = _z_layout(dom, bg, waterline_dz)
    water = _layer_edges(zc[1] - zc[0], counts[0], ratios[0])
    dz = water[-1] - water[-2] if len(water) > 1 else waterline_dz
    return {
        "cells_2d": max(8, round((dom["x1"] - dom["x0"]) / bg))
        * max(8, round(2 * dom["half_y"] / bg)),
        "z_cells": sum(counts),
        "waterline_dz": round(dz, 3),
        "background": bg,
        "blade_span_sections": len(
            smooth_sections(
                REFERENCE_RADIUS,
                subdivisions=SPAN_SUBDIVISIONS,
            )
        ),
        "blade_chord_points": 2 * CHORD_SAMPLES + 1,
        "blade_edge_sampling": "cosine-clustered leading/trailing edges",
        "surface_feature_angle_deg": 20,
        "refinement_transition_cells": 4,
    }


def _block_mesh_dict(dom: dict, bg: float = 10.0, waterline_dz: float = 0.6) -> str:
    """Background mesh graded towards the waterline.

    The mesh budget is spent where the physics needs it.  A single geometric
    grading per block puts ~0.6 m cells on the free surface and lets them grow
    to tens of metres at the seabed and at the top of the domain, at the same
    cell count a uniform 10 m background would use.  The four z-blocks keep the
    grading moderate (a single block cannot span 150 m and still resolve 0.6 m
    at one end) and give blockMesh conforming faces for free.
    """
    x0, x1 = dom["x0"], dom["x1"]
    hy = dom["half_y"]
    nx = max(8, int(round((x1 - x0) / bg)))
    ny = max(8, int(round(2 * hy / bg)))

    # z cuts: water | air
    zc, counts, ratios = _z_layout(dom, bg, waterline_dz)

    vertices = []
    for i in range(2):
        x = x0 if i == 0 else x1
        for j in range(2):
            y = -hy if j == 0 else hy
            for z in zc:
                vertices.append(f"    ({x:g} {y:g} {z:g})")

    def v(i: int, j: int, k: int) -> int:
        return i * 2 * len(zc) + j * len(zc) + k

    blocks = []
    for k in range(len(zc) - 1):
        blocks.append(
            "    hex ({a} {b} {c} {d} {e} {f} {g} {h})   "
            "({nx} {ny} {nz}) simpleGrading (1 1 {r:g})".format(
                a=v(0, 0, k), b=v(1, 0, k), c=v(1, 1, k), d=v(0, 1, k),
                e=v(0, 0, k + 1), f=v(1, 0, k + 1), g=v(1, 1, k + 1),
                h=v(0, 1, k + 1), nx=nx, ny=ny, nz=counts[k], r=ratios[k],
            )
        )

    water_faces = [f"({v(0, 0, 0)} {v(0, 0, 1)} {v(0, 1, 1)} {v(0, 1, 0)})"]
    air_faces = [f"({v(0, 0, 1)} {v(0, 0, 2)} {v(0, 1, 2)} {v(0, 1, 1)})"]
    water_out = [f"({v(1, 1, 0)} {v(1, 1, 1)} {v(1, 0, 1)} {v(1, 0, 0)})"]
    air_out = [f"({v(1, 1, 1)} {v(1, 1, 2)} {v(1, 0, 2)} {v(1, 0, 1)})"]
    sides = []
    for k in range(len(zc) - 1):
        sides.append(f"({v(1, 0, k)} {v(1, 0, k + 1)} {v(0, 0, k + 1)} {v(0, 0, k)})")
        sides.append(f"({v(0, 1, k)} {v(0, 1, k + 1)} {v(1, 1, k + 1)} {v(1, 1, k)})")
    bottom = f"({v(0, 0, 0)} {v(0, 1, 0)} {v(1, 1, 0)} {v(1, 0, 0)})"
    top = (f"({v(0, 0, len(zc) - 1)} {v(1, 0, len(zc) - 1)} "
           f"{v(1, 1, len(zc) - 1)} {v(0, 1, len(zc) - 1)})")

    return f"""FoamFile
{{
    version 2.0;
    format ascii;
    class dictionary;
    object blockMeshDict;
}}

scale 1;

vertices
(
{chr(10).join(vertices)}
);

blocks
(
{chr(10).join(blocks)}
);

edges
();

boundary
(
    inletWater    {{ type patch; faces ({' '.join(water_faces)}); }}
    inletAir      {{ type patch; faces ({' '.join(air_faces)}); }}
    outletWater   {{ type patch; faces ({' '.join(water_out)}); }}
    outletAir     {{ type patch; faces ({' '.join(air_out)}); }}
    sideWalls     {{ type patch; faces ({' '.join(sides)}); }}
    bottom        {{ type wall; faces ({bottom}); }}
    atmosphere    {{ type patch; faces ({top}); }}
);

mergePatchPairs
();
"""


def _snappy_dict(
    dom: dict,
    rotor_radius: float,
    hub_height: float,
    *,
    surface_level: int = 3,
    background: float = 10.0,
    heave_plate: tuple[float, float, float] | None = None,
    strakes: bool = False,
    wall_plan: BladeWallMeshPlan | None = None,
    separate_turbine_surfaces: bool = False,
    platform_footprint: float | None = None,
    platform_draft: float | None = None,
    platform_columns: tuple[tuple[str, float, float, float, float, float], ...] = (),
    tower_base_diameter: float | None = None,
    hub_radius: float | None = None,
) -> str:
    """Refinement layout built from wake-spreading and wave-resolution rules.

    Literature rules used here
    --------------------------
    * Actuator-disk near wake: 15-25 cells across the rotor radius (the
      convergence studies of the WakeBench/AD comparison literature); the
      shear layer at r = R is the feature that has to be resolved, so the 2.5 m
      band is kept for 2R downstream and then handed to a coarser cone.
    * Far wake: Jensen (1983) / Bastankhah & Porte-Agel (2014) give a linear
      width growth r = R + k (x-x_rotor) with k ~ 0.05 for offshore flow.  The
      cone follows that growth instead of one large box.
    * Free surface: the vertical grading of the background mesh already gives
      ~0.6 m at the waterline; one refinement level gives 0.3 m and 5 m in plan,
      i.e. >20 cells per wavelength for a 70-120 m wave, without refining the
      whole 500 m domain.
    """
    r = float(rotor_radius)
    if wall_plan is None:
        wall_plan = plan_blade_wall_mesh(
            wind_ms=DEFAULT_WIND,
            rpm=DEFAULT_RPM,
            rotor_radius_m=r,
            requested_rotor_level=4,
            target_cells=DEFAULT_MESH_TARGET,
        )
    rotor_level = wall_plan.rotor_level
    xr = -0.13 * r
    zs = dom["split"]
    x1 = dom["x1"]
    k_wake = 0.05
    footprint = max(
        float(platform_footprint or 0.0),
        0.5 * r,
    )
    draft = max(float(platform_draft or hub_height * 0.5), 1.0)
    tower_d = max(float(tower_base_diameter or 4.6), 1.0)
    hub_r = max(float(hub_radius or 1.8), 0.5)

    def half_width(downstream: float) -> float:
        # Jensen-style linear spread, capped so the cone stays inside the domain.
        return min(r + k_wake * downstream, 0.55 * dom["half_y"])

    reach = min(6.0 * r, x1 - xr - 1.0)
    # 3.2R of level-2 wake instead of 2.5R: measured +~100k cells on the spar
    # and the cell count stays inside the 2x budget we validated.
    near = min(4.6 * r, reach - 1.2 * r)
    mid = min(near + 0.6 * r, reach - 0.4 * r)
    platform_wake_start = min(0.55 * footprint, x1 - 2.0)
    platform_wake_end = min(
        platform_wake_start + max(2.8 * footprint, 1.8 * r),
        x1 - 1.0,
    )
    platform_mid_end = min(
        platform_wake_end + max(4.0 * footprint, 3.0 * r),
        x1 - 1.0,
    )
    regions: list[RefinementRegion] = [
        plane_region(
            "platformWaterline",
            (0.0, 0.0, zs),
            (0.0, 0.0, 1.0),
            ((0.55, 2), (1.8, 1)),
        ),
        cylinder_region(
            "rotorZone",
            (xr - 0.24 * r, 0.0, hub_height),
            (xr + 0.24 * r, 0.0, hub_height),
            1.10 * r,
            ((1e15, max(1, rotor_level - 4)),),
        ),
        cylinder_region(
            "rotorHalo",
            (xr - 0.28 * r, 0.0, hub_height),
            (xr + 0.28 * r, 0.0, hub_height),
            1.22 * r,
            ((1e15, 1),),
        ),
        cylinder_region(
            "nearWake",
            (xr + 0.20 * r, 0.0, hub_height),
            (xr + near, 0.0, hub_height),
            max(0.88 * r, 0.45 * footprint),
            ((1e15, 2),),
        ),
        cylinder_region(
            "midWake",
            (xr + near, 0.0, hub_height),
            (xr + mid, 0.0, hub_height),
            max(1.28 * r, 0.70 * footprint),
            ((1e15, 1),),
        ),
        cylinder_region(
            "platformNearWake",
            (platform_wake_start, 0.0, -0.42 * draft),
            (platform_wake_end, 0.0, -0.42 * draft),
            max(0.52 * footprint, 0.20 * draft),
            ((1e15, max(2, rotor_level - 3)),),
        ),
        cylinder_region(
            "platformMidWake",
            (platform_wake_end, 0.0, -0.38 * draft),
            (platform_mid_end, 0.0, -0.38 * draft),
            max(0.82 * footprint, 0.34 * draft),
            ((1e15, 1),),
        ),
        cylinder_region(
            "towerWindward",
            (0.0, 0.0, 0.0),
            (0.0, 0.0, hub_height),
            max(3.0, 0.10 * r, 0.75 * tower_d, 1.35 * hub_r),
            ((1e15, max(3, rotor_level - 2)),),
        ),
        cylinder_region(
            "towerNearWake",
            (0.0, 0.0, 0.0),
            (0.0, 0.0, hub_height),
            max(4.5, 0.19 * r, 1.50 * tower_d, 2.40 * hub_r),
            ((0.12 * r, 2), (0.24 * r, 1)),
            mode="distance",
        ),
        cylinder_region(
            "towerBase",
            (0.0, 0.0, -4.0),
            (0.0, 0.0, 20.0),
            max(5.2, 0.16 * r, 1.75 * tower_d, 2.80 * hub_r),
            ((1e15, 2),),
        ),
    ]
    for name, cx, cy, z0, z1, radius in platform_columns:
        regions.append(
            cylinder_region(
                f"column_core_{name}",
                (cx, cy, z0),
                (cx, cy, z1),
                max(1.08 * radius, 0.2),
                ((1e15, 2),),
            )
        )
        regions.append(
            cylinder_region(
                f"column_halo_{name}",
                (cx, cy, z0),
                (cx, cy, z1),
                max(1.30 * radius, 0.3),
                ((0.35 * radius, 2), (0.80 * radius, 1)),
                mode="distance",
            )
        )
    if heave_plate is not None:
        plate_keel, plate_top, plate_radius = heave_plate
        regions.append(
            cylinder_region(
                "heavePlate",
                (0.0, 0.0, plate_keel - 0.6),
                (0.0, 0.0, plate_top + 0.6),
                1.10 * plate_radius,
                ((0.6, 3), (1.5, 2), (3.5, 1)),
                mode="distance",
            )
        )
    geom, refinement_regions = render_refinement_regions(regions)
    strake_geom = ""
    strake_surfaces = ""
    if strakes:
        strake_geom = (
            "    strakes\n    {\n        type triSurfaceMesh;\n"
            '        file "strakes.stl";\n        name strakes;\n    }\n'
        )
        strake_surfaces = (
            "        strakes\n        {\n            level (6 6);\n"
            "            patchInfo { type wall; }\n        }\n"
        )
    tower_geometry = ""
    tower_surfaces = ""
    if separate_turbine_surfaces:
        tower_level = max(surface_level + 1, rotor_level)
        tower_geometry = (
            "    tower.stl\n"
            "    {\n"
            "        type triSurfaceMesh;\n"
            '        file \"tower.stl\";\n'
            "        name tower;\n"
            "    }\n"
            "    nacelle.stl\n"
            "    {\n"
            "        type triSurfaceMesh;\n"
            '        file \"nacelle.stl\";\n'
            "        name nacelle;\n"
            "    }\n"
        )
        tower_surfaces = (
            "        tower\n"
            "        {\n"
            f"            level ({tower_level} {tower_level});\n"
            "            patchInfo { type wall; }\n"
            "        }\n"
            "        nacelle\n"
            "        {\n"
            f"            level ({tower_level} {tower_level});\n"
            "            patchInfo { type wall; }\n"
            "        }\n"
        )
    turbine_layer_entries = (
        f"        blades {{ nSurfaceLayers {wall_plan.n_layers}; }}\n"
        f"        hub {{ nSurfaceLayers {max(2, wall_plan.n_layers - 1)}; }}\n"
        if wall_plan.enabled
        else ""
    )
    configured_first_layer = (
        wall_plan.first_layer_m if wall_plan.enabled else 1.2e-4
    )
    configured_min_thickness = (
        wall_plan.min_thickness_m if wall_plan.enabled else 4.0e-5
    )
    strake_layer_entry = (
        "        strakes { nSurfaceLayers 2; }\n"
        if strakes and wall_plan.enabled
        else ""
    )
    return f"""FoamFile
{{
    version 2.0;
    format ascii;
    class dictionary;
    object snappyHexMeshDict;
}}

castellatedMesh true;
snap true;
addLayers {str(wall_plan.enabled).lower()};

geometry
{{
    floating.stl
    {{
        type triSurfaceMesh;
        file "floating.stl";
        name floating;
    }}
    blades.stl
    {{
        type triSurfaceMesh;
        file "blades.stl";
        name blades;
    }}
    hub.stl
    {{
        type triSurfaceMesh;
        file "hub.stl";
        name hub;
    }}
{tower_geometry}{strake_geom}{geom}}}

castellatedMeshControls
{{
    maxLocalCells 3000000;
    maxGlobalCells 4000000;
    minRefinementCells 20;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 4;
    features ();
    refinementSurfaces
    {{
        floating
        {{
            level ({surface_level} {surface_level});
            patchInfo {{ type wall; }}
        }}
        blades
        {{
            level ({rotor_level} {rotor_level});
            patchInfo {{ type wall; }}
        }}
        hub
        {{
            level ({rotor_level} {rotor_level});
            patchInfo {{ type wall; }}
        }}
{tower_surfaces}{strake_surfaces}    }}
    resolveFeatureAngle 25;
    refinementRegions
    {{
{refinement_regions}    }}
    locationInMesh (0 0 {(dom["z1"] - 5.0):g});
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 3;
    tolerance 0.8;
    nSolveIter 60;
    nRelaxIter 8;
    nFeatureSnapIter 15;
    implicitFeatureSnap true;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    layers
    {{
{turbine_layer_entries}
{strake_layer_entry}
    }}
    relativeSizes false;
    expansionRatio {wall_plan.expansion_ratio:g};
    firstLayerThickness {configured_first_layer:.9g};
    minThickness {configured_min_thickness:.9g};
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
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality 1e-15;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.001;
    minFaceWeight 0.02;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 24;
    errorReduction 0.35;
}}

debug 0;
mergeTolerance 1e-6;
"""


def _toposet_dict(
    rotor_radius: float,
    hub_height: float,
    *,
    separate_turbine_surfaces: bool = False,
) -> str:
    r = float(rotor_radius)
    xr = -0.13 * r
    tower_face_sets = (
        "    {\n"
        "        name towerFaces; type faceSet; action new;\n"
        "        source patchToFace;\n"
        "        sourceInfo { patch tower; }\n"
        "    }\n"
        if separate_turbine_surfaces
        else ""
    )
    return f"""FoamFile
{{
    version 2.0;
    format ascii;
    class dictionary;
    object topoSetDict;
}}

actions
(
    {{
        name    rotorZone;
        type    cellZoneSet;
        action  new;
        source  cylinderToCell;
        sourceInfo
        {{
            point1 ({xr - 4:g} 0 {hub_height:g});
            point2 ({xr + 4:g} 0 {hub_height:g});
            radius {r + 0.5:g};
        }}
    }}
    {{
        name    bladeFaces;
        type    faceSet;
        action  new;
        source  patchToFace;
        sourceInfo {{ patch blades; }}
    }}
{tower_face_sets}
);
"""


def platform_column_refinements(
    model: Any,
    diameter: float,
    draft: float,
) -> tuple[tuple[str, float, float, float, float, float], ...]:
    """Return finite-cylinder shells for the round platform columns."""
    columns = []
    for part in getattr(model, "parts", ()):
        name = str(part.name)
        if not name.startswith(("center_column", "outer_column")):
            continue
        xs = [point[0] for point in part.vertices]
        ys = [point[1] for point in part.vertices]
        zs = [point[2] for point in part.vertices]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        radius = max(
            math.hypot(x - cx, y - cy)
            for x, y in zip(xs, ys, strict=True)
        )
        columns.append(
            (
                name.replace("center_column", "center").replace(
                    "outer_column_", "outer_"
                ),
                cx,
                cy,
                min(zs),
                max(zs),
                radius,
            )
        )
    if not columns and getattr(model.params, "shape", "") == "spar":
        columns.append(
            (
                "center",
                0.0,
                0.0,
                -draft,
                float(getattr(model.params, "freeboard", 10.0)),
                0.5 * diameter,
            )
        )
    return tuple(columns)


def _patch(path: Path, pattern: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"template patch failed in {path.name}: {pattern}")
    path.write_text(text, encoding="utf-8")


def _patch_block(path: Path, patch: str, body: str) -> None:
    """Replace the inner lines of a patch entry, keeping its indentation."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"(^    {patch}\s*\n    \{{)(.*?)(\n    \}})", re.M | re.S)
    inner = "\n".join(f"        {line}" if line else "" for line in body.splitlines())
    new, count = pattern.subn(lambda m: m.group(1) + "\n" + inner + m.group(3), text, count=1)
    if count != 1:
        raise RuntimeError(f"patch block {patch} missing from {path.name}")
    path.write_text(new, encoding="utf-8")


def _append_patch(path: Path, name: str, body: str) -> None:
    """Add a patch entry at the end of a field's boundaryField block."""
    text = path.read_text(encoding="utf-8")
    index = text.rstrip().rfind("}")
    if index < 0:
        raise RuntimeError(f"{path.name} has no closing brace")
    inner = "\n".join(f"        {line}" if line else "" for line in body.splitlines())
    entry = f"    {name}\n    {{\n{inner}\n    }}\n"
    path.write_text(text[:index] + entry + text[index:], encoding="utf-8")


def _append_function_object(path: Path, name: str, body: str) -> None:
    """Add a function object to an existing ``functions`` dictionary."""
    text = path.read_text(encoding="utf-8")
    index = text.rstrip().rfind("}")
    if index < 0:
        raise RuntimeError(f"{path.name} has no closing brace")
    inner = "\n".join(f"        {line}" if line else "" for line in body.splitlines())
    entry = f"    {name}\n    {{\n{inner}\n    }}\n"
    path.write_text(text[:index] + entry + text[index:], encoding="utf-8")


def ensure_pause_control(case: str | Path) -> None:
    """Install OpenFOAM's runtime stop-file hook exactly once."""
    case = Path(case).resolve()
    control = case / "system" / "controlDict"
    text = control.read_text(encoding="utf-8")
    if re.search(r"(?m)^\s*pauseRequest\s*$", text):
        return
    if not re.search(r"(?m)^functions\s*$", text):
        index = text.rstrip().rfind("}")
        if index < 0:
            raise RuntimeError("controlDict has no closing brace")
        text = text[:index] + "functions\n{\n}\n" + text[index:]
        control.write_text(text, encoding="utf-8")
    _append_function_object(
        control,
        "pauseRequest",
        "type stopAtFile;\n"
        'libs ("libutilityFunctionObjects.so");\n'
        'file "$FOAM_CASE/pause.request";\n'
        "action writeNow;",
    )


def _ensure_motion_output(case: Path) -> None:
    """Repair reporting dictionaries in cases created by older versions."""
    dynamic = case / "constant" / "dynamicMeshDict"
    control = case / "system" / "controlDict"
    if not dynamic.exists() or not control.exists():
        return
    if "rigidBodyMotion" not in dynamic.read_text(
        encoding="utf-8", errors="ignore"
    ):
        return
    text = control.read_text(encoding="utf-8")
    repaired = text.replace(
        "        phase water;\n        rho rhoInf;",
        "        phase water;\n"
        "        U U;\n"
        "        p p;\n"
        "        rho rhoInf;",
    ).replace(
        "        phase air;\n        rho rhoInf;",
        "        phase air;\n"
        "        U U;\n"
        "        p p;\n"
        "        rho rhoInf;",
    )
    if repaired != text:
        control.write_text(repaired, encoding="utf-8")
        text = repaired
    if "rigidBodyState" in text:
        fixed = re.sub(
            r"(?m)^(\s*)angleUnits\s+deg\s*;",
            r"\1angleUnits [deg];",
            text,
            count=1,
        )
        if fixed != text:
            control.write_text(fixed, encoding="utf-8")
        return
    _append_function_object(
        control,
        "rigidBodyState",
        "type rigidBodyState;\n"
        'libs ("librigidBodyState.so");\n'
        "angleUnits [deg];\n"
        "angularVelocityUnits [deg/s];\n"
        "writeControl timeStep;\n"
        "writeInterval 10;",
    )


def preflight_case(case: str | Path) -> None:
    """Validate VOF/reporting contracts before spending time on meshing."""
    case = Path(case).resolve()
    required = {
        "U": case / "0" / "U",
        "p_rgh": case / "0" / "p_rgh",
        "alpha.water": case / "0" / "alpha.water",
        "k": case / "0" / "k",
        "omega": case / "0" / "omega",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise RuntimeError("求解前检查失败：缺少字段 " + ", ".join(missing))

    _ensure_motion_output(case)
    ensure_pause_control(case)
    control_path = case / "system" / "controlDict"
    control = control_path.read_text(encoding="utf-8")
    for function_name in ("forces", "rotorForces"):
        match = re.search(
            rf"^\s*{function_name}\s*\{{(.*?)^\s*\}}",
            control,
            re.MULTILINE | re.DOTALL,
        )
        if not match:
            continue
        block = match.group(1)
        phase = re.search(r"^\s*phase\s+(\w+)\s*;", block, re.MULTILINE)
        if not phase:
            continue
        u_name = re.search(r"^\s*U\s+([\w.]+)\s*;", block, re.MULTILINE)
        p_name = re.search(r"^\s*p\s+([\w.]+)\s*;", block, re.MULTILINE)
        if not u_name or not p_name:
            raise RuntimeError(
                f"求解前检查失败：{function_name} 设置了 phase {phase.group(1)}，"
                "但未显式绑定 U 和 p"
            )
        u_field = u_name.group(1)
        p_field = p_name.group(1)
        if not (case / "0" / u_field).is_file():
            raise RuntimeError(
                f"求解前检查失败：{function_name} 引用了不存在的 {u_field}"
            )
        if p_field == "p":
            if not required["p_rgh"].is_file():
                raise RuntimeError(
                    f"求解前检查失败：{function_name} 需要 p_rgh"
                )
        elif not (case / "0" / p_field).is_file():
            raise RuntimeError(
                f"求解前检查失败：{function_name} 引用了不存在的 {p_field}"
            )

    parsed = run_openfoam_command(
        case,
        ["foamDictionary", "system/controlDict", "-entry", "functions", "-value"],
        timeout=60,
    )
    if parsed.get("returncode") != 0:
        raise RuntimeError(
            "求解前检查失败：controlDict 函数对象无法解析："
            + fatal_message(
                (parsed.get("stdout_tail") or "")
                + "\n"
                + (parsed.get("stderr_tail") or "")
            )
        )


def _omega_table(z0: float, ustar: float, top: float, count: int = 24) -> str:
    """Inline (z, omega) table for the ABL inlet."""
    rows = []
    for i in range(count):
        z = top * (i / (count - 1)) ** 1.6
        omega = ustar / (KAPPA * max(z + z0, z0) * math.sqrt(CMU))
        rows.append(f"                ({z:.4f} {omega:.6g})")
    return "\n".join(rows)


def _abl_band_edges(base: float, top: float, h0: float = 0.6, ratio: float = 1.18) -> list[float]:
    """Band edges that match the graded mesh: fine at the waterline.

    setFields can only fill boxes with one value, so the log profile is
    approximated by bands.  Using the same geometric growth as the background
    mesh keeps each band inside a single cell layer, which removes the visible
    horizontal steps a uniform 30 m banding left in the first seconds.
    """
    edges = [float(base)]
    height = float(h0)
    z = float(base)
    while z < top - 1e-9:
        z = min(z + height, float(top))
        edges.append(z)
        height *= ratio
    return edges


def prepare_case(
    target: str | Path,
    *,
    wind: float = DEFAULT_WIND,
    rpm: float = DEFAULT_RPM,
    end_time: float = DEFAULT_END_TIME,
    model: object | None = None,
    rotor_radius: float | None = None,
    hub_height: float | None = None,
    motion: bool = True,
    local_inflow: bool = True,
    abl: bool = True,
    z0: float | None = None,
    wave_height: float | None = None,
    wave_period: float | None = None,
    wave_length: float | None = None,
    water_depth: float = 320.0,
    initial_delta_t: float = 0.005,
    rho_water: float = 1025.0,
    rho_air: float = 1.225,
    gravity: float = 9.81,
    max_co: float = 1.0,
    max_alpha_co: float = 0.8,
    current: float = 0.0,
    hull_roughness: float = 1.5e-3,
    target_cells: int = DEFAULT_MESH_TARGET,
) -> Path:
    """Copy the template and stamp the run parameters into it."""
    target = Path(target).resolve()
    if target.exists():
        # The supervisor owns job_status.json and may be polling it while the
        # worker rebuilds the case. On Windows, unlinking an open status file
        # raises WinError 32 and aborts the rebuild. Keep the supervisor's
        # control files in place while replacing every other case entry.
        for child in target.iterdir():
            if (
                child.name in {"job_status.json", "job_status.json.lock"}
                or child.name.startswith(".job_status.json.")
            ):
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    shutil.copytree(TEMPLATE, target, dirs_exist_ok=True)
    turbine_used = getattr(model, "turbine", None)
    rotor_radius_used = float(
        getattr(turbine_used, "rotor_radius", rotor_radius or 63.0)
    )
    hub_height_used = float(
        getattr(turbine_used, "hub_height", hub_height or ZREF)
    )
    hub_radius_used = float(getattr(turbine_used, "hub_radius", 1.8))
    chord_scale_used = float(
        getattr(turbine_used, "blade_chord_scale", 1.0)
    )
    thickness_scale_used = float(
        getattr(turbine_used, "blade_thickness_scale", 1.0)
    )
    root_hub_radius_used = float(
        getattr(turbine_used, "blade_root_radius", 1.5)
    )
    turbine_payload = (
        turbine_used.as_dict()
        if turbine_used is not None
        else {
            "rotor_radius": rotor_radius_used,
            "hub_height": hub_height_used,
            "hub_radius": hub_radius_used,
            "blade_chord_scale": chord_scale_used,
            "blade_thickness_scale": thickness_scale_used,
            "tower_diameter_scale": 1.0,
        }
    )
    rotor_x = -0.13 * rotor_radius_used
    shape_name = str(getattr(getattr(model, "params", None), "shape", "spar"))
    diameter_value = float(
        getattr(getattr(model, "params", None), "diameter", 9.4)
    )
    draft_value = float(
        getattr(getattr(model, "params", None), "draft", 120.0)
    )
    mesh_value = int(
        getattr(getattr(model, "params", None), "mesh_level", 2)
    )
    surface_level = {1: 3, 2: 4, 3: 5}[mesh_value]
    target_cells = max(100_000, int(target_cells))
    background_cell = background_cell_for_target(target_cells, shape_name)
    requested_rotor_level = {1: 4, 2: 5, 3: 6}[mesh_value]
    wall_plan = plan_blade_wall_mesh(
        wind_ms=wind,
        rpm=rpm,
        rotor_radius_m=rotor_radius_used,
        requested_rotor_level=requested_rotor_level,
        target_cells=target_cells,
    )
    (target / "geometry_signature.txt").write_text(
        geometry_signature(
            shape_name,
            diameter_value,
            draft_value,
            mesh_value,
            rotor_radius_used,
            hub_height_used,
            target_cells,
            turbine_payload,
            wall_plan.mesh_identity(),
        ),
        encoding="utf-8",
    )
    # The rotor and the visible UI model use the same source generator.
    write_blades_stl(
        target / "constant" / "triSurface" / "blades.stl",
        rotor_radius=rotor_radius_used,
        rotor_x=rotor_x,
        hub_z=hub_height_used,
        chord_scale=chord_scale_used,
        thickness_scale=thickness_scale_used,
        root_hub_radius=root_hub_radius_used,
    )
    write_hub_stl(
        target / "constant" / "triSurface" / "hub.stl",
        rotor_x=rotor_x,
        hub_z=hub_height_used,
        hub_radius=hub_radius_used,
    )

    z0_used = charnock_z0(wind) if z0 is None else max(float(z0), 1e-6)
    state = abl_state(wind, z0_used)
    sea = pm_sea_state(wind, z0_used)
    hs = sea["hs"] if wave_height is None else max(float(wave_height), 1e-3)
    wave_depth = max(float(water_depth), 1e-3)
    gravity_used = max(float(gravity), 1e-6)
    if wave_period is not None:
        period_used = max(float(wave_period), 1e-3)
        lam = finite_depth_wavelength(
            period_used,
            wave_depth,
            gravity_used,
        )
    elif wave_length is not None:
        lam = max(float(wave_length), 1e-3)
        wavenumber = 2.0 * math.pi / lam
        period_used = 2.0 * math.pi / math.sqrt(
            gravity_used * wavenumber * math.tanh(wavenumber * wave_depth)
        )
    else:
        period_used = sea["period"]
        lam = sea["length"]
        wavenumber = 2.0 * math.pi / lam
        period_used = 2.0 * math.pi / math.sqrt(
            gravity_used * wavenumber * math.tanh(wavenumber * wave_depth)
        )
    steepness = math.pi * hs / lam
    requested_hs = hs
    if steepness > 0.14:
        # Stokes V (as shipped by setWaves) stops being valid for steep waves;
        # cap the height rather than silently generating a breaking sea the
        # solver cannot represent.
        hs = 0.14 * lam / math.pi
        steepness = 0.14

    if model is not None and rotor_radius and hub_height:
        # Shape-specific geometry: the hull STL, domain, refinement boxes and
        # rotor zone all follow the selected platform/rotor.
        from .openfoam_case import (
            _nacelle_parts,
            _platform_parts,
            _tower_parts,
            _write_stl,
        )

        hull_parts = [
            part
            for part in _platform_parts(model)
            if part.name != "strakes"
        ]
        strake_parts = [
            part
            for part in _platform_parts(model)
            if part.name == "strakes"
        ]
        tower_parts = _tower_parts(model)
        nacelle_parts = _nacelle_parts(model)
        _write_stl(
            model,
            target / "constant" / "triSurface" / "floating.stl",
            hull_parts,
        )
        _write_stl(
            model,
            target / "constant" / "triSurface" / "tower.stl",
            tower_parts,
        )
        _write_stl(
            model,
            target / "constant" / "triSurface" / "nacelle.stl",
            nacelle_parts,
        )
        if strake_parts:
            _write_stl(
                model,
                target / "constant" / "triSurface" / "strakes.stl",
                strake_parts,
            )
            for field_name, body in (
                ("alpha.water", "type            zeroGradient;"),
                ("U", "type            movingWallVelocity;\nvalue           uniform (0 0 0);"),
                ("p_rgh", "type            fixedFluxPressure;\nvalue           uniform 0;"),
                ("k", "type            kqRWallFunction;\nvalue           uniform 0.1;"),
                ("omega", "type            omegaWallFunction;\nvalue           uniform 1;"),
                ("nut", "type            nutkWallFunction;\nvalue           uniform 0;"),
                ("pointDisplacement", "type            fixedValue;\nvalue           uniform (0 0 0);"),
            ):
                field = target / "0" / field_name
                if field.exists():
                    _append_patch(field, "strakes", body)
        dom = _domain(rotor_radius, hub_height, float(model.params.draft))
        (target / "system" / "blockMeshDict").write_text(
            _block_mesh_dict(dom, bg=background_cell), encoding="utf-8"
        )
        plate = None
        if getattr(model.params, "shape", "") == "spar":
            shape = design_for(
                float(model.params.diameter),
                float(model.params.draft),
                float(getattr(model.params, "freeboard", 10.0)),
            )
            plate = (shape.plate_keel, shape.plate_top_z, shape.r_plate)
        (target / "system" / "snappyHexMeshDict").write_text(
            _snappy_dict(
                dom,
                rotor_radius,
                hub_height,
                heave_plate=plate,
                strakes=bool(strake_parts),
                background=background_cell,
                separate_turbine_surfaces=True,
                surface_level=surface_level,
                wall_plan=wall_plan,
                platform_footprint=float(model.hydro["footprint_radius"]),
                platform_draft=float(model.params.draft),
                platform_columns=platform_column_refinements(
                    model,
                    diameter_value,
                    draft_value,
                ),
                tower_base_diameter=float(
                    getattr(model, "quality", {}).get(
                        "tower_base_diameter_m",
                        4.6,
                    )
                ),
                hub_radius=hub_radius_used,
            ),
            encoding="utf-8",
        )
        (target / "system" / "topoSetDict").write_text(
            _toposet_dict(
                rotor_radius,
                hub_height,
                separate_turbine_surfaces=True,
            ),
            encoding="utf-8",
        )
        mesh_info = mesh_resolution(dom, bg=background_cell)
        mesh_info.update(
            {
                "surface_level": surface_level,
                "rotor_surface_level": wall_plan.rotor_level,
                "blade_wall": wall_plan.as_dict(),
                "platform_footprint_m": round(
                    float(model.hydro["footprint_radius"]),
                    3,
                ),
                "platform_refinement": [
                    "platformWaterline:plane-distance",
                    "rotorZone:cylinder",
                    "rotorHalo:cylinder",
                    "nearWake:cylinder",
                    "midWake:cylinder",
                    "platformNearWake:cylinder",
                    "platformMidWake:cylinder",
                    "towerWindward:cylinder",
                    "towerNearWake:cylinder",
                    "platform-columns:cylinder-shells",
                ],
                "target_cells": target_cells,
                "turbine": turbine_payload,
                "blade_min_chord_m": round(
                    float(model.mesh["blade_min_chord_m"]),
                    4,
                ),
                "blade_max_thickness_m": round(
                    float(model.mesh["blade_max_thickness_m"]),
                    4,
                ),
                "tower_base_diameter_m": round(
                    float(
                        getattr(model, "quality", {}).get(
                            "tower_base_diameter_m",
                            4.6,
                        )
                    ),
                    4,
                ),
                "refinement_transition_cells": 4,
            }
        )
        (target / "mesh_report.json").write_text(
            json.dumps(mesh_info, indent=2),
            encoding="utf-8",
        )
        omega = float(rpm) * 2.0 * math.pi / 60.0
        (target / "constant" / "MRFProperties").write_text(
            "FoamFile { version 2.0; format ascii; class dictionary;"
            " object MRFProperties; }\n"
            "MRF\n{\n"
            "    cellZone rotorZone;\n"
            f"    origin ({rotor_x:g} 0 {float(hub_height):g});\n"
            "    axis (1 0 0);\n"
            f"    omega {omega:.9g};\n"
            "}\n",
            encoding="utf-8",
        )
        domain_depth = -dom["z0"]
        text = (target / "constant" / "fvModels").read_text(encoding="utf-8")
        text = re.sub(
            r"origins\s*\(\s*\([^)]*\)\s*\([^)]*\)\s*\);",
            f"origins\n    (\n        ({dom['x0']:g} 0 0)\n"
            f"        ({dom['x1']:g} 0 0)\n    );",
            text,
            count=1,
        )
        (target / "constant" / "fvModels").write_text(text, encoding="utf-8")
    else:
        dom = _domain(rotor_radius_used, hub_height_used, 120.0)
        domain_depth = -dom["z0"]
        (target / "system" / "blockMeshDict").write_text(
            _block_mesh_dict(dom, bg=BACKGROUND_CELL), encoding="utf-8"
        )
        (target / "system" / "snappyHexMeshDict").write_text(
            _snappy_dict(
                dom,
                rotor_radius_used,
                hub_height_used,
                background=BACKGROUND_CELL,
                separate_turbine_surfaces=False,
                surface_level=3,
                wall_plan=wall_plan,
                platform_footprint=0.5 * rotor_radius_used,
                platform_draft=120.0,
            ),
            encoding="utf-8",
        )
        (target / "system" / "topoSetDict").write_text(
            _toposet_dict(
                rotor_radius_used,
                hub_height_used,
                separate_turbine_surfaces=False,
            ),
            encoding="utf-8",
        )
        omega = float(rpm) * 2.0 * math.pi / 60.0
        (target / "constant" / "MRFProperties").write_text(
            "FoamFile { version 2.0; format ascii; class dictionary;"
            " object MRFProperties; }\nMRF\n{\n"
            "    cellZone rotorZone;\n"
            f"    origin ({rotor_x:g} 0 {hub_height_used:g});\n"
            "    axis (1 0 0);\n"
            f"    omega {omega:.9g};\n"
            "}\n",
            encoding="utf-8",
        )

    (target / "constant" / "waveProperties").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary;"
        " object waveProperties; }\n"
        "origin (0 0 0);\n"
        "direction (1 0 0);\n\n"
        "waves\n(\n"
        "    Stokes5\n    {\n"
        f"        length {lam:g};\n"
        f"        amplitude {0.5 * hs:g};\n"
        f"        depth {wave_depth:g};\n"
        "        phase 0;\n"
        "        angle 0;\n"
        "    }\n);\n\n"
        f"UMean ({current:g} 0 0);\n",
        encoding="utf-8",
    )

    for field_name, blade_body, structure_body in (
            ("alpha.water", "type zeroGradient;", "type zeroGradient;"),
            ("U", "type MRFnoSlip;", "type movingWallVelocity;\nvalue uniform (0 0 0);"),
            (
                "p_rgh",
                "type fixedFluxPressure;\nvalue uniform 0;",
                "type fixedFluxPressure;\nvalue uniform 0;",
            ),
            (
                "k",
                "type kqRWallFunction;\nvalue uniform 0.1;",
                "type kqRWallFunction;\nvalue uniform 0.1;",
            ),
            (
                "omega",
                "type omegaWallFunction;\nvalue uniform 1;",
                "type omegaWallFunction;\nvalue uniform 1;",
            ),
            (
                "nut",
                "type nutkWallFunction;\nvalue uniform 0;",
                "type nutkWallFunction;\nvalue uniform 0;",
            ),
            ("pointDisplacement", "type calculated;", "type calculated;"),
    ):
        field = target / "0" / field_name
        if field.exists():
            _append_patch(field, "blades", blade_body)
            _append_patch(field, "hub", blade_body)
            if model is not None:
                _append_patch(field, "tower", structure_body)
                _append_patch(field, "nacelle", structure_body)

    _patch(target / "system" / "controlDict", r"^endTime\s+\S+;", f"endTime {end_time:g};")
    _patch(
        target / "system" / "controlDict",
        r"^deltaT\s+\S+;",
        f"deltaT {initial_delta_t:g};",
    )
    _patch(
        target / "system" / "controlDict",
        r"^maxDeltaT\s+\S+;",
        f"maxDeltaT {initial_delta_t:g};",
    )
    _patch(
        target / "system" / "controlDict",
        r"^maxCo\s+\S+;",
        f"maxCo {max_co:g};",
    )
    _patch(
        target / "system" / "controlDict",
        r"^maxAlphaCo\s+\S+;",
        f"maxAlphaCo {max_alpha_co:g};",
    )
    # Guarantee at least four writes: a run shorter than the template's 0.2 s
    # interval used to finish with no result directory at all.
    _patch(
        target / "system" / "controlDict",
        r"^writeInterval\s+\S+;",
        f"writeInterval {min(0.2, max(end_time / 4.0, 1e-3)):g};",
    )
    _patch(
        target / "0" / "U",
        r"value\s+uniform \(11\.4 0 0\);",
        f"value           uniform ({wind:g} 0 0);",
    )
    # Keep the phase densities explicit. The rotor force is now evaluated
    # directly on resolved blade/hub surfaces.
    _patch(
        target / "constant" / "physicalProperties.air",
        r"^rho\s+\S+;",
        f"rho             {rho_air:g};",
    )
    _patch(
        target / "constant" / "physicalProperties.water",
        r"^rho\s+\S+;",
        f"rho             {rho_water:g};",
    )
    gravity_file = target / "constant" / "g"
    if gravity_file.exists():
        _patch(
            gravity_file,
            r"value\s+\([^)]*\);",
            f"value           (0 0 {-gravity_used:g});",
        )
    # Coated steel with light marine growth: Ks = 1.5 mm.  The boundary layer
    # on a 9.4 m spar is a small part of the load but it is free to include.
    if hull_roughness > 0:
        _patch_block(
            target / "0" / "nut",
            "floating",
            "type            nutkRoughWallFunction;\n"
            f"Ks              uniform {hull_roughness:g};\n"
            "Cs              uniform 0.5;\n"
            "value           uniform 0;",
        )
    if abl:
        # Neutral atmospheric boundary layer, self-consistent in U, k and
        # omega.  Without the k/omega part the inlet carries the right mean
        # shear but the wrong turbulence: the old uniform omega=1 gives
        # nut = k/omega = 0.1 instead of ~8 m2/s at hub height.
        _patch_block(
            target / "0" / "U",
            "inletAir",
            "type            atmBoundaryLayerInletVelocity;\n"
            'libs            ("libatmosphericModels.so");\n'
            "flowDir         (1 0 0);\n"
            "zDir            (0 0 1);\n"
            f"Uref            {wind:g};\n"
            f"Zref            {ZREF:g};\n"
            f"z0              uniform {z0_used:g};\n"
            "zGround         uniform 0;\n"
            f"value           uniform ({wind:g} 0 0);",
        )
        _patch_block(
            target / "0" / "k",
            "inletAir",
            "type            atmBoundaryLayerInletK;\n"
            'libs            ("libatmosphericModels.so");\n'
            "flowDir         (1 0 0);\n"
            "zDir            (0 0 1);\n"
            f"Uref            {wind:g};\n"
            f"Zref            {ZREF:g};\n"
            f"z0              uniform {z0_used:g};\n"
            "zGround         uniform 0;\n"
            f"value           uniform {state['k']:.6g};",
        )
        _patch_block(
            target / "0" / "omega",
            "inletAir",
            "type            fixedProfile;\n"
            "profile         table;\n"
            "profileCoeffs\n"
            "{\n"
            "    values\n"
            "    (\n"
            f"{_omega_table(z0_used, state['ustar'], 240.0)}\n"
            "    );\n"
            "}\n"
            "direction       (0 0 1);\n"
            "origin          0;\n"
            f"value           uniform {state['omega'](ZREF):.6g};",
        )
        # The interior has to start from the same profile, otherwise a 2 s run
        # only sees the uniform initial field and never develops the shear.
        top = 240.0
        base = 0.0
        if model is not None and rotor_radius and hub_height:
            dom = _domain(rotor_radius, hub_height, float(model.params.draft))
            top = float(dom["z1"])
            base = float(dom["split"]) + 0.0
        edges = _abl_band_edges(base, top, h0=0.6, ratio=1.22)
        regions = ""
        for a, b in zip(edges, edges[1:], strict=False):
            if b <= a:
                continue
            zc = 0.5 * (a + b)
            u = (
                state["ustar"] / KAPPA * math.log((zc + z0_used) / z0_used)
            )
            regions += (
                "    boxToCell\n    {\n"
                f"        box (-400 -300 {a:g}) (700 300 {b:g});\n"
                "        fieldValues\n        (\n"
                f"            volVectorFieldValue U ({u:.6g} 0 0)\n"
                f"            volScalarFieldValue k {state['k']:.6g}\n"
                f"            volScalarFieldValue omega {state['omega'](zc):.6g}\n"
                "        );\n    }\n"
            )
        (target / "system" / "setFieldsDict").write_text(
            "FoamFile { version 2.0; format ascii; class dictionary;"
            " object setFieldsDict; }\n"
            "defaultFieldValues ();\nregions\n(\n" + regions + ");\n",
            encoding="utf-8",
        )
    if motion:
        # Float the complete turbine as a six-degree-of-freedom rigid body.
        source = target / "constant" / "dynamicMeshDict.6dof"
        if source.exists():
            shutil.copyfile(source, target / "constant" / "dynamicMeshDict")
            if model is not None:
                # Mass and pitch/yaw inertia now come from the optimised hull
                # profile, not from the hard-coded OC3 numbers in the template.
                hydro = getattr(model, "hydro", {})
                if hydro.get("mass"):
                    ixx = float(hydro["inertia_y"])
                    izz = float(hydro.get("inertia_z", ixx))
                    _patch(
                        target / "constant" / "dynamicMeshDict",
                        r"^[ \t]*mass[ \t]+[\d.eE+-]+;",
                        f"            mass {float(hydro['mass']):.6g};",
                    )
                    _patch(
                        target / "constant" / "dynamicMeshDict",
                        r"centreOfMass[ \t]*\([^)]*\);",
                        f"            centreOfMass (0 0 {float(hydro.get('kg', 0.0)):.6g});",
                    )
                    _patch(
                        target / "constant" / "dynamicMeshDict",
                        r"^[ \t]*inertia[ \t]+\([^)]*\);",
                        f"            inertia ({ixx:.6g} 0 0 {ixx:.6g} 0 {izz:.6g});",
                    )
                    dynamic_patches = ["floating", "blades", "hub"]
                    dynamic_patches.extend(["tower", "nacelle"])
                    if any(
                        getattr(part, "name", "") == "strakes"
                        for part in getattr(model, "parts", [])
                    ):
                        dynamic_patches.append("strakes")
                    _patch(
                        target / "constant" / "dynamicMeshDict",
                        r"patches\s*\(floating blades hub[^;]*\);",
                        "            patches ("
                        + " ".join(dynamic_patches)
                        + ");",
                    )
            _patch(
                target / "system" / "fvSolution",
                r"nOuterCorrectors\s+2;",
                "nOuterCorrectors    4;",
            )
    _append_function_object(
        target / "system" / "controlDict",
        "rotorForces",
        "type forces;\n"
        'libs ("libforces.so");\n'
        "patches (blades hub);\n"
        "phase air;\n"
        "U U;\n"
        "p p;\n"
        "rho rhoInf;\n"
        "rhoInf 1.225;\n"
        f"CofR ({rotor_x:g} 0 {hub_height_used:g});\n"
        "writeControl timeStep;\n"
        "writeInterval 1;",
    )
    _append_function_object(
        target / "system" / "controlDict",
        "rotorYPlus",
        "type yPlus;\n"
        'libs ("libfieldFunctionObjects.so");\n'
        "patches (blades);\n"
        "writeFields true;\n"
        "executeControl writeTime;\n"
        "writeControl writeTime;",
    )
    if model is not None:
        _append_function_object(
            target / "system" / "controlDict",
            "rotorPressure",
            "type surfaceFieldValue;\n"
            'libs ("libfieldFunctionObjects.so");\n'
            "regionType patch;\n"
            "name blades;\n"
            "operation areaAverage;\n"
            "fields (p);\n"
            "writeFields false;\n"
            "writeControl timeStep;\n"
            "writeInterval 10;",
        )
        _append_function_object(
            target / "system" / "controlDict",
            "towerPressure",
            "type surfaceFieldValue;\n"
            'libs ("libfieldFunctionObjects.so");\n'
            "regionType patch;\n"
            "name tower;\n"
            "operation areaAverage;\n"
            "fields (p);\n"
            "writeFields false;\n"
            "writeControl timeStep;\n"
            "writeInterval 10;",
        )
    _append_function_object(
        target / "system" / "controlDict",
        "rigidBodyState",
        "type rigidBodyState;\n"
        'libs ("librigidBodyState.so");\n'
        "angleUnits [deg];\n"
        "angularVelocityUnits [deg/s];\n"
        "writeControl timeStep;\n"
        "writeInterval 10;",
    )
    (target / "case_revision.txt").write_text(
        rotor_case_revision(),
        encoding="utf-8",
    )
    metadata = {
        "shape": shape_name,
        "diameter": diameter_value,
        "draft": draft_value,
        "mesh_level": mesh_value,
        "target_cells": target_cells,
        "background_cell_m": background_cell,
        "wind": wind,
        "rpm": rpm,
        "end_time": end_time,
        "abl": abl,
        "z0": z0_used,
        "friction_velocity": round(state["ustar"], 5),
        "turbulence_k": round(state["k"], 5),
        "omega_hub": round(state["omega"](ZREF), 6),
        "rotor_mode": "blade_mrf",
        "rotor_case_revision": rotor_case_revision(),
        "rotor_radius": rotor_radius_used,
        "hub_height": hub_height_used,
        "hub_radius": hub_radius_used,
        "blade_root_radius": root_hub_radius_used,
        "blade_chord_scale": chord_scale_used,
        "blade_thickness_scale": thickness_scale_used,
        "tower_diameter_scale": float(
            turbine_payload.get("tower_diameter_scale", 1.0)
        ),
        "turbine_signature": (
            str(turbine_used.signature)
            if turbine_used is not None
            else TurbineParameters(
                rotor_radius=rotor_radius_used,
                hub_height=hub_height_used,
                hub_radius=hub_radius_used,
                blade_chord_scale=chord_scale_used,
                blade_thickness_scale=thickness_scale_used,
                tower_diameter_scale=float(
                    turbine_payload.get("tower_diameter_scale", 1.0)
                ),
            ).signature
        ),
        "rotor_x": rotor_x,
        "blade_wall_mesh": wall_plan.as_dict(),
        "wave_height": round(hs, 4),
        "wave_period": round(period_used, 3),
        "wave_length": round(lam, 3),
        "wave_steepness": round(steepness, 5),
        "wave_height_requested": round(requested_hs, 4),
        "wave_height_capped": bool(hs != requested_hs),
        "wave_water_depth": round(wave_depth, 4),
        "domain_water_depth": round(domain_depth, 4),
        "initial_delta_t": float(initial_delta_t),
        "rho_water": float(rho_water),
        "rho_air": float(rho_air),
        "gravity": float(gravity_used),
        "max_co": float(max_co),
        "max_alpha_co": float(max_alpha_co),
        "turbulence_model": "kOmegaSST",
        "multiphase_model": "VOF air/water",
        "wave_theory": "Stokes5",
        "rotor_model": "blade_mrf",
        "motion_model": "6DOF" if motion else "fixed",
        "current": current,
    }
    serialised = json.dumps(metadata, ensure_ascii=False, indent=2)
    (target / "vof_input.json").write_text(serialised, encoding="utf-8")
    (target / "vof_metadata.json").write_text(serialised, encoding="utf-8")
    return target


def refresh_physics_case(
    target: str | Path,
    *,
    wind: float = DEFAULT_WIND,
    rpm: float = DEFAULT_RPM,
    end_time: float = DEFAULT_END_TIME,
    model: object | None = None,
    rotor_radius: float | None = None,
    hub_height: float | None = None,
    motion: bool = True,
    local_inflow: bool = True,
    abl: bool = True,
    z0: float | None = None,
    wave_height: float | None = None,
    wave_period: float | None = None,
    wave_length: float | None = None,
    water_depth: float = 320.0,
    initial_delta_t: float = 0.005,
    rho_water: float = 1025.0,
    rho_air: float = 1.225,
    gravity: float = 9.81,
    max_co: float = 1.0,
    max_alpha_co: float = 0.8,
    current: float = 0.0,
    target_cells: int = DEFAULT_MESH_TARGET,
) -> Path:
    """Refresh physics dictionaries and fields while preserving the mesh."""
    target = Path(target).resolve()
    if not (target / "constant" / "polyMesh" / "points").is_file():
        raise RuntimeError("physics refresh requires an existing polyMesh")
    temporary = Path(
        tempfile.mkdtemp(prefix="fwf-physics-", dir=str(target.parent))
    )
    try:
        prepared = prepare_case(
            temporary,
            wind=wind,
            rpm=rpm,
            end_time=end_time,
            model=model,
            rotor_radius=rotor_radius,
            hub_height=hub_height,
            motion=motion,
            local_inflow=local_inflow,
            abl=abl,
            z0=z0,
            wave_height=wave_height,
            wave_period=wave_period,
            wave_length=wave_length,
            water_depth=water_depth,
            initial_delta_t=initial_delta_t,
            rho_water=rho_water,
            rho_air=rho_air,
            gravity=gravity,
            max_co=max_co,
            max_alpha_co=max_alpha_co,
            current=current,
            target_cells=target_cells,
        )
        shutil.copytree(prepared / "0", target / "0", dirs_exist_ok=True)
        for source in (prepared / "constant").iterdir():
            if source.name in {"polyMesh", "triSurface"}:
                continue
            destination = target / "constant" / source.name
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        mesh_only = {
            "blockMeshDict",
            "snappyHexMeshDict",
            "topoSetDict",
            "topoSetDict.refineMesh",
            "topoSetDict.floatingObject",
            "refineMeshDict.1",
            "refineMeshDict.2",
            "decomposeParDict",
        }
        for source in (prepared / "system").iterdir():
            if source.name in mesh_only:
                continue
            destination = target / "system" / source.name
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        for name in ("vof_input.json", "vof_metadata.json"):
            source = prepared / name
            if source.is_file():
                shutil.copy2(source, target / name)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return target


def _ok(result: dict[str, Any], label: str) -> str:
    if result.get("returncode") != 0:
        raise RuntimeError(
            f"{label} failed:\n"
            + (result.get("stdout_tail") or "")
            + "\n"
            + (result.get("stderr_tail") or "")
        )
    return result.get("stdout_full") or result.get("stdout_tail") or ""


def fatal_message(text: str) -> str:
    """Pull the one useful line out of an OpenFOAM failure dump."""
    match = re.search(
        r"--> FOAM FATAL (?:IO )?ERROR:(.*?)(?:\n\s*\n|FOAM exiting)",
        text or "",
        re.S,
    )
    if match:
        return " ".join(match.group(1).split())[:400]
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1][:400] if lines else "未知错误"


def _kill_stale_ranks() -> None:
    """Kill orphaned -parallel foamRun ranks before a serial fallback.

    When mpiexec aborts, the Windows ranks can survive and keep writing to
    processor*/. A serial fallback then runs alongside them.
    """
    if os.name != "nt":
        return
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name='foamRun.exe'\" | "
        "Where-Object { $_.CommandLine -match '-parallel' } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", script],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _clear_processor_dirs(case: str | Path) -> list[str]:
    """Remove rank directories after reconstructPar produced serial fields."""
    case = Path(case)
    removed: list[str] = []
    for path in case.iterdir():
        if path.is_dir() and re.fullmatch(r"processor\d+", path.name):
            try:
                shutil.rmtree(path)
            except OSError:
                continue
            removed.append(path.name)
    return sorted(removed, key=lambda name: int(name.removeprefix("processor")))


def _mesh_numbers(log: str) -> tuple[int, str]:
    cells = 0
    non_ortho = None
    skew = None
    for line in log.splitlines():
        text = line.strip()
        if "cells:" in text and not cells:
            try:
                cells = int(text.split("cells:")[1].split()[0])
            except (ValueError, IndexError):
                pass
        if text.startswith("Mesh non-orthogonality Max:"):
            try:
                non_ortho = float(text.split("Max:")[1].split()[0])
            except (ValueError, IndexError):
                pass
        if "Max skewness" in text:
            try:
                skew = float(text.split("=")[1].split(",")[0])
            except (ValueError, IndexError):
                pass
    parts = []
    if non_ortho is not None:
        parts.append(f"最大非正交 {non_ortho:.1f}°")
    if skew is not None:
        parts.append(f"最大偏斜 {skew:.2f}")
    return cells, " · ".join(parts)


def _mesh_cache_paths(case: Path) -> list[Path]:
    names = (
        "system/blockMeshDict",
        "system/snappyHexMeshDict",
        "system/topoSetDict",
    )
    paths = [case / name for name in names if (case / name).is_file()]
    paths.extend(sorted((case / "constant" / "triSurface").glob("*.stl")))
    return paths


def mesh_cache_key(case: str | Path) -> str:
    case = Path(case).resolve()
    try:
        geometry = (
            case / "geometry_signature.txt"
        ).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise RuntimeError("mesh cache requires geometry_signature.txt") from error
    paths = _mesh_cache_paths(case)
    if not paths:
        raise RuntimeError("mesh cache has no mesh dictionaries or surfaces")
    return native().mesh_cache_key(geometry, paths)


def _mesh_files_exist(case: Path) -> bool:
    poly = case / "constant" / "polyMesh"
    required = all(
        (poly / name).is_file()
        for name in (
            "points",
            "faces",
            "owner",
            "neighbour",
            "boundary",
            "cellZones",
        )
    )
    return required and all(
        (poly / "sets" / name).is_file()
        for name in ("bladeFaces", "towerFaces")
    )


def _rotor_zone_present(case: Path) -> bool:
    path = case / "constant" / "polyMesh" / "cellZones"
    try:
        return path.is_file() and "rotorZone" in path.read_text(
            encoding="utf-8",
            errors="ignore",
        )
    except OSError:
        return False


def _ensure_rotor_zone(case: Path) -> None:
    if _rotor_zone_present(case):
        return
    _ok(
        run_openfoam_command(case, ["topoSet"], timeout=None),
        "topoSet",
    )
    if not _rotor_zone_present(case):
        raise RuntimeError("topoSet completed without creating rotorZone")


def _quality_from_report(report: dict[str, Any]) -> str:
    parts: list[str] = []
    non_ortho = report.get("max_non_orthogonality_deg")
    if isinstance(non_ortho, (int, float)):
        parts.append(f"最大非正交 {float(non_ortho):.1f}°")
    skew = report.get("max_skewness")
    if isinstance(skew, (int, float)):
        parts.append(f"最大偏斜 {float(skew):.2f}")
    parts.append(
        "严格拓扑通过"
        if report.get("strict_topology_ok")
        else "严格拓扑有提示"
    )
    waterline = report.get("waterline_dz")
    if isinstance(waterline, (int, float)):
        parts.append(f"水线垂向 {float(waterline):.2f} m")
    return " · ".join(parts)


def _validated_mesh_budget_state(
    case: Path,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    """Require a cached mesh to match the case's current cell budget."""
    required = (
        "target_cells",
        "actual_cells",
        "cell_budget_error_pct",
        "cell_budget_tolerance_pct",
        "cell_budget_ok",
    )
    if not all(key in state for key in required):
        return None
    try:
        report = json.loads(
            (case / "mesh_report.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if (
        not isinstance(report, dict)
        or report.get("standard_checkmesh_ok") is not True
    ):
        return None
    try:
        target = int(report.get("target_cells", 0) or 0)
        cells = int(state.get("cells", 0) or 0)
        report_cells = int(report.get("cells", 0) or 0)
        cached_target = int(state.get("target_cells", 0) or 0)
        cached_actual = int(state.get("actual_cells", 0) or 0)
    except (TypeError, ValueError):
        return None
    if target <= 0 or cells <= 0:
        return None
    if report_cells > 0 and report_cells != cells:
        return None
    budget = cell_budget_metrics(target, cells)
    if (
        cached_target != target
        or cached_actual != cells
        or state.get("cell_budget_ok") is not True
        or not budget["cell_budget_ok"]
    ):
        return None
    return {**state, **budget}


def _load_valid_mesh_state(case: Path, key: str) -> dict[str, Any] | None:
    if not _mesh_files_exist(case):
        return None
    path = case / "mesh_state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = None
    if isinstance(state, dict):
        try:
            cells = int(state.get("cells", 0) or 0)
        except (TypeError, ValueError):
            return None
    else:
        cells = 0
    if (
        isinstance(state, dict)
        and state.get("cache_version") == MESH_CACHE_VERSION
        and state.get("mesh_key") == key
        and state.get("standard_checkmesh_ok") is True
        and cells > 0
    ):
        validated = _validated_mesh_budget_state(case, state)
        if validated is None:
            return None
        path.write_text(
            json.dumps(validated, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return validated
    if isinstance(state, dict):
        # A present but stale or incomplete state is not a legacy mesh. Rebuild
        # it instead of silently promoting old metadata through the fallback.
        return None

    # Adopt a mesh produced by the pre-cache implementation only when its
    # persisted standard checkMesh result, cell budget and polyMesh are valid.
    try:
        report = json.loads(
            (case / "mesh_report.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if (
        not isinstance(report, dict)
        or report.get("standard_checkmesh_ok") is not True
        or int(report.get("cells", 0)) <= 0
        or int(report.get("target_cells", 0) or 0) <= 0
        or report.get("cell_budget_ok") is not True
        or not (case / "log.checkMesh.all").is_file()
    ):
        return None
    migrated = {
        "cache_version": MESH_CACHE_VERSION,
        "mesh_key": key,
        "cells": int(report["cells"]),
        "quality": _quality_from_report(report),
        "standard_checkmesh_ok": True,
        "strict_topology_ok": bool(report.get("strict_topology_ok")),
        **{
            key_name: report[key_name]
            for key_name in (
                "target_cells",
                "actual_cells",
                "cell_budget_error_pct",
                "cell_budget_tolerance_pct",
                "cell_budget_ok",
            )
            if key_name in report
        },
        "source": "legacy-validated-mesh",
    }
    validated = _validated_mesh_budget_state(case, migrated)
    if validated is None:
        return None
    path.write_text(
        json.dumps(validated, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return validated


def _write_mesh_state(
    case: Path,
    key: str,
    cells: int,
    quality: str,
    report: dict[str, Any],
) -> None:
    state = {
        "cache_version": MESH_CACHE_VERSION,
        "mesh_key": key,
        "cells": int(cells),
        "quality": quality,
        "standard_checkmesh_ok": bool(report.get("standard_checkmesh_ok")),
        "strict_topology_ok": bool(report.get("strict_topology_ok")),
        **{
            key_name: report[key_name]
            for key_name in (
                "target_cells",
                "actual_cells",
                "cell_budget_error_pct",
                "cell_budget_tolerance_pct",
                "cell_budget_ok",
            )
            if key_name in report
        },
        **{
            key_name: report[key_name]
            for key_name in ("blade_wall", "blade_layer_acceptance")
            if key_name in report
        },
        "source": "native-hash-cache",
    }
    (case / "mesh_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _restore_air_inlet(
    case: Path, wind: float, abl: bool = False, z0: float | None = None
) -> None:
    """setWaves rewrites every patch value with wave kinematics.

    The air inlet must keep the prescribed wind, so its block is replaced after
    the wave and field utilities have run.  ``latin-1`` keeps the binary patch
    values of the other patches byte-identical.
    """
    path = case / "0" / "U"
    # Byte-level round-trip: text mode would translate newlines inside the
    # binary patch values and corrupt the field.
    text = path.read_bytes().decode("latin-1")
    index = text.rfind("    inletAir")
    if index < 0:
        raise RuntimeError("inletAir patch missing from 0/U")
    end = text.find("\n    }", index)
    if end < 0:
        raise RuntimeError("inletAir block is not terminated")
    if abl:
        z0 = charnock_z0(wind) if z0 is None else max(float(z0), 1e-6)
        block = (
            "    inletAir\n"
            "    {\n"
            "        type            atmBoundaryLayerInletVelocity;\n"
            '        libs            ("libatmosphericModels.so");\n'
            "        flowDir         (1 0 0);\n"
            "        zDir            (0 0 1);\n"
            f"        Uref            {wind:g};\n"
            f"        Zref            {ZREF:g};\n"
            f"        z0              uniform {z0:g};\n"
            "        zGround         uniform 0;\n"
            f"        value           uniform ({wind:g} 0 0);\n"
        )
    else:
        block = (
            "    inletAir\n"
            "    {\n"
            "        type            fixedValue;\n"
            f"        value           uniform ({wind:g} 0 0);\n"
        )
    path.write_bytes((text[:index] + block + text[end:]).encode("latin-1"))


def ensure_mesh(
    case: str | Path,
    report: Callable[[float, str], None] | None = None,
    *,
    cache_root: str | Path | None = None,
) -> tuple[int, str, bool]:
    """Build the mesh once per identical geometry/mesh content signature."""
    case = Path(case).resolve()

    def say(fraction: float, stage: str) -> None:
        if report is not None:
            report(fraction, stage)

    say(0.02, "计算原生网格缓存键")
    cache_key = mesh_cache_key(case)
    mesh_cache = MeshCache(cache_root) if cache_root is not None else None
    cached = _load_valid_mesh_state(case, cache_key)
    if cached is not None:
        if not _rotor_zone_present(case):
            say(0.34, "网格缓存缺少 rotorZone，补建旋转区")
            _ensure_rotor_zone(case)
        if mesh_cache is not None:
            with mesh_cache.lock(cache_key):
                mesh_cache.store(case, cache_key)
        say(0.32, "网格缓存命中，跳过重复建网格")
        return (
            int(cached["cells"]),
            str(cached.get("quality", "网格缓存命中")),
            True,
        )
    if mesh_cache is not None:
        with mesh_cache.lock(cache_key):
            shared = mesh_cache.load(case, cache_key)
            if shared is not None:
                validated = _validated_mesh_budget_state(case, shared)
                if validated is not None:
                    _ensure_rotor_zone(case)
                    (case / "mesh_state.json").write_text(
                        json.dumps(validated, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    say(0.32, "跨算例网格缓存命中，跳过重复建网格")
                    return (
                        int(validated["cells"]),
                        str(validated.get("quality", "网格缓存命中")),
                        True,
                    )
            # Hold the cross-process lock for the complete build so concurrent
            # parameter cases cannot mesh the same content key twice.
            cells, quality, reused = ensure_mesh(case, report)
            mesh_cache.store(case, cache_key)
            return cells, quality, reused

    say(0.03, "检查叶片与浮体表面拓扑")
    surface_gates: dict[str, dict[str, Any]] = {}
    for surface_name in ("blades", "hub", "floating", "tower", "nacelle"):
        surface_path = (
            case / "constant" / "triSurface" / f"{surface_name}.stl"
        )
        if not surface_path.is_file():
            continue
        checked = run_openfoam_command(
            case,
            [
                "surfaceCheck",
                "-checkSelfIntersection",
                surface_path.relative_to(case).as_posix(),
            ],
            timeout=120,
        )
        surface_log = (
            (checked.get("stdout_full") or checked.get("stdout_tail") or "")
            + "\n"
            + (checked.get("stderr_tail") or "")
        )
        (case / f"log.surfaceCheck.{surface_name}").write_text(
            surface_log,
            encoding="utf-8",
        )
        gate = surface_check_gate(
            surface_log,
            allow_component_overlap=(surface_name == "floating"),
        )
        surface_gates[surface_name] = gate
        if checked.get("returncode") != 0 or not gate["ok"]:
            raise RuntimeError(
                f"{surface_name} surface failed: {gate['message']}\n"
                + surface_log[-2000:]
            )

    extent = "背景网格"
    try:
        text = (case / "system" / "blockMeshDict").read_text(encoding="utf-8")
        pts = [
            (float(a), float(b), float(c))
            for a, b, c in re.findall(
                r"^\s*\(\s*(-?[\d.eE+]+)\s+(-?[\d.eE+]+)\s+(-?[\d.eE+]+)\s*\)\s*$",
                text,
                re.M,
            )
        ]
        if pts:
            extent = (
                f"{max(p[0] for p in pts) - min(p[0] for p in pts):.0f}×"
                f"{max(p[1] for p in pts) - min(p[1] for p in pts):.0f}×"
                f"{max(p[2] for p in pts) - min(p[2] for p in pts):.0f} m"
            )
    except OSError:
        pass
    say(0.02, f"生成背景网格（{extent}）")
    _ok(run_openfoam_command(case, ["blockMesh"], timeout=None), "blockMesh")

    say(0.10, "贴体加密：立柱、自由液面、尾流")
    snappy_log = _ok(
        run_openfoam_command(case, ["snappyHexMesh", "-overwrite"], timeout=None),
        "snappyHexMesh",
    )
    layer_gate: dict[str, Any] | None = None
    try:
        generated_report = json.loads(
            (case / "mesh_report.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        generated_report = {}
    requested_layers = int(
        generated_report.get("blade_wall", {}).get("n_layers", 0) or 0
    )
    if requested_layers:
        layer_gate = blade_layer_gate(
            actual_layers=parse_blade_layer_coverage(snappy_log),
            requested_layers=requested_layers,
        )
        if not layer_gate["ok"]:
            raise RuntimeError(layer_gate["message"] + "\n" + snappy_log[-3000:])

    say(0.32, "检查网格质量")
    log = _ok(run_openfoam_command(case, ["checkMesh"], timeout=None), "checkMesh")
    cells, quality = _mesh_numbers(log)
    report_info: dict[str, Any] = {}
    if (case / "mesh_report.json").exists():
        try:
            loaded = json.loads(
                (case / "mesh_report.json").read_text(encoding="utf-8")
            )
            if isinstance(loaded, dict):
                report_info = loaded
        except (OSError, ValueError):
            report_info = {}
    target_cells = int(report_info.get("target_cells", 0) or 0)
    budget = cell_budget_metrics(target_cells, cells) if target_cells else {}
    if budget and not budget["cell_budget_ok"]:
        raise RuntimeError(
            "网格单元数偏离用户目标："
            f"目标 {target_cells:,}，实际 {cells:,}，"
            f"误差 {budget['cell_budget_error_pct']:.1f}%，"
            f"允许 ±{budget['cell_budget_tolerance_pct']:.1f}%"
        )
    say(0.34, "全几何与全拓扑网格审计")
    strict = run_openfoam_command(
        case,
        ["checkMesh", "-allGeometry", "-allTopology"],
        timeout=None,
    )
    strict_log = (
        (strict.get("stdout_full") or strict.get("stdout_tail") or "")
        + "\n"
        + (strict.get("stderr_tail") or "")
    )
    (case / "log.checkMesh.all").write_text(strict_log, encoding="utf-8")
    strict_ok = (
        strict.get("returncode") == 0
        and (
            "Mesh OK." in strict_log
            or "Failed 0 mesh checks" in strict_log
        )
    )
    quality += " · 严格拓扑通过" if strict_ok else " · 严格拓扑有提示"
    report_path = case / "mesh_report.json"
    if report_path.exists():
        try:
            info = json.loads(report_path.read_text(encoding="utf-8"))
            info["cells"] = cells
            info.update(budget)
            points_match = re.search(r"^\s*points:\s*(\d+)", log, re.M)
            faces_match = re.search(r"^\s*faces:\s*(\d+)", log, re.M)
            non_ortho_match = re.search(
                r"Mesh non-orthogonality Max:\s*([0-9.]+)", log
            )
            skewness_match = re.search(
                r"Max skewness\s*=\s*([0-9.]+)", log
            )
            info["points"] = int(points_match.group(1)) if points_match else 0
            info["faces"] = int(faces_match.group(1)) if faces_match else 0
            info["max_non_orthogonality_deg"] = (
                float(non_ortho_match.group(1)) if non_ortho_match else None
            )
            info["max_skewness"] = (
                float(skewness_match.group(1)) if skewness_match else None
            )
            info["standard_checkmesh_ok"] = "Mesh OK." in log
            info["strict_topology_ok"] = strict_ok
            info["surface_checks"] = surface_gates
            if layer_gate is not None:
                info["blade_layer_acceptance"] = layer_gate
            patch_notes = {}
            for patch_name in ("blades", "hub", "tower", "nacelle"):
                match = re.search(
                    rf"^\s*{patch_name}\s+\d+\s+\d+\s+(.+)$",
                    strict_log,
                    re.MULTILINE,
                )
                if match:
                    patch_notes[patch_name] = match.group(1).strip()
            info["patch_notes"] = patch_notes
            if "waterline_dz" in info:
                quality = (
                    f"{quality} · 水线垂向 {info['waterline_dz']:.2f} m".lstrip(" ·")
                )
            if budget:
                quality = (
                    f"{quality} · 目标 {target_cells:,} / 实际 {cells:,}"
                    f"（{budget['cell_budget_error_pct']:+.1f}%）"
                )
            report_path.write_text(
                json.dumps(info, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except (ValueError, OSError):
            pass
    if "Mesh OK." not in log and "Failed 0 mesh checks" not in log:
        raise RuntimeError("checkMesh did not report Mesh OK:\n" + log[-3000:])
    floating_checks = surface_gates.get("floating", {}).get("checks", {})
    if floating_checks and not all(floating_checks.values()):
        quality += " · 浮体装配接口有重叠（布尔并集待优化）"

    say(0.36, "创建叶片 MRF 旋转区")
    _ensure_rotor_zone(case)
    report_data: dict[str, Any] = {}
    if report_path.exists():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                report_data = loaded
        except (OSError, ValueError):
            pass
    _write_mesh_state(case, cache_key, cells, quality, report_data)
    if mesh_cache is not None:
        with mesh_cache.lock(cache_key):
            mesh_cache.store(case, cache_key)

    return cells, quality, False


def initialize_fields(
    case: str | Path,
    report: Callable[[float, str], None] | None = None,
    *,
    wind: float = DEFAULT_WIND,
    abl: bool = False,
    z0: float | None = None,
) -> None:
    """Initialise physics on a newly built or reused mesh."""
    case = Path(case).resolve()

    def say(fraction: float, stage: str) -> None:
        if report is not None:
            report(fraction, stage)

    say(0.40, "初始化 Stokes5 波浪场")
    _ok(run_openfoam_command(case, ["setWaves"], timeout=None), "setWaves")

    say(0.44, "写入 11.4 m/s 风来流")
    _ok(run_openfoam_command(case, ["setFields"], timeout=None), "setFields")
    _restore_air_inlet(case, wind, abl=abl, z0=z0)


def build(
    case: str | Path,
    report: Callable[[float, str], None] | None = None,
    *,
    wind: float = DEFAULT_WIND,
    abl: bool = False,
    z0: float | None = None,
) -> tuple[int, str]:
    """Backward-compatible wrapper around cached mesh and field initialisation."""
    cells, quality, _reused = ensure_mesh(case, report)
    initialize_fields(case, report, wind=wind, abl=abl, z0=z0)
    return cells, quality


def solve(
    case: str | Path,
    end_time: float,
    on_time: Callable[[float], None] | None = None,
    cores: int = DEFAULT_CORES,
) -> dict[str, Any]:
    case = Path(case).resolve()
    _ensure_motion_output(case)
    log_lines: list[str] = []

    def on_line(line: str) -> None:
        log_lines.append(line)
        match = re.match(r"^Time\s*=\s*([0-9.eE+-]+)s?", line.strip())
        if match and on_time is not None:
            try:
                on_time(float(match.group(1)))
            except ValueError:
                pass

    result = None
    if cores > 1:
        parallel_started = time.perf_counter()
        (case / "system" / "decomposeParDict").write_text(
            "FoamFile { version 2.0; format ascii; class dictionary;"
            " object decomposeParDict; }\n"
            f"numberOfSubdomains {int(cores)};\n"
            "method scotch;\n",
            encoding="utf-8",
        )
        split = run_openfoam_command(case, ["decomposePar", "-force"], timeout=None)
        if split.get("returncode") == 0:
            result = run_openfoam_command_streaming(
                case,
                [
                    "mpiexec",
                    "-n",
                    str(int(cores)),
                    "foamRun",
                    "-parallel",
                    "-solver",
                    "incompressibleVoF",
                ],
                on_line,
                timeout=None,
            )
            if result.get("returncode") == 0:
                # The renderer and the UI read the serial case.
                rebuilt = run_openfoam_command(
                    case, ["reconstructPar", "-latestTime"], timeout=None
                )
                if (
                    rebuilt.get("returncode") != 0
                    or latest_complete_time(case) in (None, "0")
                ):
                    tail = (rebuilt.get("stdout_tail") or "") + (
                        rebuilt.get("stderr_tail") or ""
                    )
                    raise RuntimeError(
                        "并行求解完成但结果没有重建到算例目录（reconstructPar）："
                        + fatal_message(tail)
                    )
                _clear_processor_dirs(case)
            else:
                (case / "log.parallel.txt").write_text(
                    result.get("stdout_full") or "", encoding="utf-8"
                )
                if time.perf_counter() - parallel_started > 180.0:
                    # A long run that died mid-way is not a launch problem;
                    # restarting from zero in serial would waste the progress.
                    tail = result.get("stdout_full") or ""
                    raise RuntimeError(
                        f"并行求解中断：{fatal_message(tail)}"
                    )
                _kill_stale_ranks()
    if result is None or result.get("returncode") != 0:
        # Fall back to the serial solver; a partial parallel run leaves the
        # processor directories behind but the serial run starts from 0.
        result = run_openfoam_command_streaming(
            case, ["foamRun"], on_line, timeout=None
        )
        (case / "log.serial.txt").write_text(
            result.get("stdout_full") or "", encoding="utf-8"
        )
    (case / "log.foamRun").write_text(
        "\n".join(log_lines), encoding="utf-8", errors="ignore"
    )
    if result.get("returncode") != 0:
        tail = (result.get("stdout_tail") or "") + "\n" + (result.get("stderr_tail") or "")
        raise RuntimeError(f"求解失败：{fatal_message(tail)}")
    _clear_processor_dirs(case)
    return result


def latest_time(case: str | Path) -> str | None:
    times: list[tuple[float, str]] = []
    for path in Path(case).iterdir():
        if not path.is_dir():
            continue
        try:
            times.append((float(path.name), path.name))
        except ValueError:
            continue
    if not times:
        return None
    return max(times)[1]


def latest_complete_time(case: str | Path) -> str | None:
    """Newest serial time that contains every solved VOF field."""
    times: list[tuple[float, str]] = []
    required = ("U", "p_rgh", "alpha.water", "k", "omega")
    for path in Path(case).iterdir():
        if not path.is_dir():
            continue
        if not all((path / field).is_file() for field in required):
            continue
        try:
            times.append((float(path.name), path.name))
        except ValueError:
            continue
    return max(times)[1] if times else None


def _float_vector(text: str) -> list[float]:
    try:
        return [float(item) for item in text.split()]
    except ValueError:
        return []


def _last_logged_vector(text: str, label: str) -> list[float]:
    matches = list(re.finditer(rf"^\s*{label}:\s*\(([^)]*)\)", text, re.M))
    return _float_vector(matches[-1].group(1)) if matches else []


def rigid_body_metrics(case: str | Path) -> dict[str, float]:
    """Latest six-DOF translation and rotation of the turbine body.

    ``rigidBodyState`` is the authoritative source. Older jobs that did not
    have that function object can still be reported from the last rigid-body
    block in the solver log, without inventing zero motion.
    """
    case = Path(case)
    samples = sorted(
        (case / "postProcessing" / "rigidBodyState").glob("*/*.dat"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for sample_file in samples:
        rows = [
            line
            for line in sample_file.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not rows:
            continue
        vectors = re.findall(r"\(([^()]*)\)", rows[-1])
        if len(vectors) < 4:
            continue
        position = _float_vector(vectors[0])
        angles = _float_vector(vectors[1])
        velocity = _float_vector(vectors[2])
        angular = _float_vector(vectors[3])
        if len(position) != 3 or len(angles) != 3 or len(velocity) != 3:
            continue
        return {
            "surge_m": position[0],
            "sway_m": position[1],
            "heave_m": position[2],
            "roll_deg": angles[0],
            "pitch_deg": angles[1],
            "yaw_deg": angles[2],
            "surge_velocity_ms": velocity[0],
            "sway_velocity_ms": velocity[1],
            "heave_velocity_ms": velocity[2],
            "roll_rate_deg_s": angular[0] if len(angular) == 3 else 0.0,
            "pitch_rate_deg_s": angular[1] if len(angular) == 3 else 0.0,
            "yaw_rate_deg_s": angular[2] if len(angular) == 3 else 0.0,
        }

    logs = [
        path
        for path in (
            case / "log.streaming",
            case / "log.foamRun",
        )
        if path.exists()
    ]
    if not logs:
        return {}
    text = max(logs, key=lambda path: path.stat().st_mtime).read_text(
        encoding="utf-8", errors="ignore"
    )
    position = _last_logged_vector(text, "Centre of rotation")
    orientation = _last_logged_vector(text, "Orientation")
    velocity = _last_logged_vector(text, "Linear velocity")
    angular = _last_logged_vector(text, "Angular velocity")
    if (
        len(position) != 3
        or len(velocity) != 3
        or len(angular) != 3
        or len(orientation) not in (3, 9)
    ):
        return {}
    if len(orientation) == 9:
        # spatialTransform prints its row-major rotation matrix. These are the
        # conventional XYZ Euler angles for a small-angle floating platform.
        r20 = max(-1.0, min(1.0, orientation[6]))
        roll = math.degrees(math.atan2(orientation[7], orientation[8]))
        pitch = math.degrees(math.asin(r20))
        yaw = math.degrees(math.atan2(orientation[1], orientation[0]))
    else:
        roll, pitch, yaw = (
            math.degrees(orientation[0]),
            math.degrees(orientation[1]),
            math.degrees(orientation[2]),
        )
    return {
        "surge_m": position[0],
        "sway_m": position[1],
        "heave_m": position[2],
        "roll_deg": roll,
        "pitch_deg": pitch,
        "yaw_deg": yaw,
        "surge_velocity_ms": velocity[0],
        "sway_velocity_ms": velocity[1],
        "heave_velocity_ms": velocity[2],
        "roll_rate_deg_s": math.degrees(angular[0]),
        "pitch_rate_deg_s": math.degrees(angular[1]),
        "yaw_rate_deg_s": math.degrees(angular[2]),
    }


def rotor_metrics(case: str | Path) -> dict[str, float]:
    """Thrust, torque and power from the blade/hub surface forces."""
    case = Path(case)
    files = sorted(
        (case / "postProcessing" / "rotorForces").glob("*/forces.dat"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    samples: list[tuple[float, float]] = []
    for line in (
        files[0].read_text(encoding="utf-8", errors="ignore").splitlines()
        if files
        else []
    ):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        tokens = line.replace("(", " ").replace(")", " ").split()
        try:
            values = [float(token) for token in tokens]
        except ValueError:
            continue
        if len(values) >= 13:
            samples.append((values[1] + values[4], values[7] + values[10]))
    metrics: dict[str, float] = {}
    if samples:
        tail = samples[-min(20, len(samples)):]
        thrust = sum(item[0] for item in tail) / len(tail)
        torque = sum(item[1] for item in tail) / len(tail)
        rpm = DEFAULT_RPM
        try:
            rpm = float(json.loads(
                (case / "vof_input.json").read_text(encoding="utf-8")
            ).get("rpm", DEFAULT_RPM))
        except (OSError, ValueError, TypeError):
            pass
        metrics["thrust_N"] = abs(thrust)
        metrics["torque_Nm"] = abs(torque)
        metrics["rotor_power_W"] = abs(torque) * rpm * 2.0 * math.pi / 60.0
        metrics["force_samples"] = float(len(tail))
    return metrics
