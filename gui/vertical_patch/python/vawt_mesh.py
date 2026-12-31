"""Generate a one-layer OpenFOAM prism mesh for a planar VAWT slice.

gmsh owns the 2D triangulation. This module converts that mesh directly into
OpenFOAM polyMesh files, which avoids the fragile "3D snappy on a very thin
slab then extract 2D" workflow. The mesh remains a genuine 2D formulation:
front and back are one-cell-thick empty patches.
"""

from __future__ import annotations

import math
import shutil
import threading
from pathlib import Path
from typing import Callable

import gmsh
from PIL import Image, ImageDraw, ImageFont

from .vawt_geometry import VawtRotorParameters, symmetric_section_loop


MESH_TARGET_MIN = 20_000
MESH_TARGET_MAX = 3_000_000
_GMSH_LOCK = threading.Lock()


def _foam_file(
    class_name: str,
    object_name: str,
    body: str,
    *,
    location: str = "constant/polyMesh",
    note: str = "",
) -> str:
    note_line = f'    note "{note}";\n' if note else ""
    return (
        "FoamFile\n"
        "{\n"
        "    format ascii;\n"
        f"    class {class_name};\n"
        f"    location \"{location}\";\n"
        f"    object {object_name};\n"
        f"{note_line}"
        "}\n\n"
        + body
    )


def _world_loop(
    params: VawtRotorParameters,
    azimuth_deg: float,
) -> list[tuple[float, float]]:
    angle = math.radians(azimuth_deg)
    radial_x, radial_y = math.cos(angle), math.sin(angle)
    tangent_x, tangent_y = -radial_y, radial_x
    loop = symmetric_section_loop(
        params.chord,
        params.thickness_ratio,
        pitch_deg=params.pitch_deg,
        samples=params.chord_samples,
        trailing_edge_thickness_m=params.trailing_edge_thickness,
    )
    return [
        (
            radial_x * (params.rotor_radius + radial)
            + tangent_x * tangential,
            radial_y * (params.rotor_radius + radial)
            + tangent_y * tangential,
        )
        for tangential, radial in loop
    ]


def _generate_2d_gmsh_locked(
    case: Path,
    params: VawtRotorParameters,
    *,
    azimuth_deg: float,
    spacing: float,
) -> dict:
    mesh_file = case / "vawt_2d.msh"
    diameter = params.diameter
    x_min = -4.0 * diameter
    x_max = 12.0 * diameter
    y_min = -6.0 * diameter
    y_max = 6.0 * diameter
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.model.add("vawt_2d")
        outer = gmsh.model.occ.addRectangle(
            x_min,
            y_min,
            0.0,
            x_max - x_min,
            y_max - y_min,
        )
        holes = []
        blade_angles = [
            360.0 * index / params.blade_count + azimuth_deg
            for index in range(params.blade_count)
        ]
        for angle in blade_angles:
            points = [
                gmsh.model.occ.addPoint(x, y, 0.0)
                for x, y in _world_loop(params, angle)
            ]
            spline = gmsh.model.occ.addSpline([*points, points[0]])
            wire = gmsh.model.occ.addCurveLoop([spline])
            holes.append((2, gmsh.model.occ.addPlaneSurface([wire])))
        gmsh.model.occ.synchronize()
        cut, _ = gmsh.model.occ.cut([(2, outer)], holes)
        fluid = cut[0][1]
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), spacing)
        blade_size = max(params.chord / 36.0, spacing * 0.18)
        boundary = gmsh.model.getBoundary(
            [(2, fluid)],
            oriented=False,
            recursive=False,
        )
        curve_patch: dict[int, str] = {}
        for dim, tag in boundary:
            if dim != 1:
                continue
            x0, y0, _z0, x1, y1, _z1 = gmsh.model.getBoundingBox(1, tag)
            xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            radius = math.hypot(xm, ym)
            if x1 <= x_min + spacing * 1e-5:
                name = "inlet"
            elif x0 >= x_max - spacing * 1e-5:
                name = "outlet"
            elif y1 <= y_min + spacing * 1e-5:
                name = "bottom"
            elif y0 >= y_max - spacing * 1e-5:
                name = "top"
            elif abs(radius - params.rotor_radius) <= 2.5 * params.chord:
                curve_points = [
                    item
                    for item in gmsh.model.getBoundary(
                        [(1, tag)],
                        oriented=False,
                        recursive=True,
                    )
                    if item[0] == 0
                ]
                gmsh.model.mesh.setSize(curve_points, blade_size)
                point_angle = math.atan2(ym, xm)
                best = min(
                    range(params.blade_count),
                    key=lambda index: abs(
                        (
                            point_angle
                            - math.radians(blade_angles[index])
                            + math.pi
                        )
                        % (2.0 * math.pi)
                        - math.pi
                    ),
                )
                name = f"blade_{best + 1}"
            else:
                raise RuntimeError(f"unclassified VAWT mesh boundary {tag}")
            curve_patch[tag] = name
        gmsh.model.addPhysicalGroup(2, [fluid], name="fluid")
        for name in [
            "inlet",
            "outlet",
            "bottom",
            "top",
            *[
                f"blade_{index}"
                for index in range(1, params.blade_count + 1)
            ],
        ]:
            tags = [tag for tag, value in curve_patch.items() if value == name]
            if not tags:
                raise RuntimeError(f"missing mesh boundary group {name}")
            gmsh.model.addPhysicalGroup(1, tags, name=name)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(mesh_file))
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        node_index = {
            int(tag): index for index, tag in enumerate(node_tags.tolist())
        }
        triangle_tags, triangle_nodes = gmsh.model.mesh.getElementsByType(2)
        triangles = [
            tuple(node_index[int(node)] for node in triangle_nodes[offset:offset + 3])
            for offset in range(0, len(triangle_nodes), 3)
        ]
        edges: dict[tuple[int, int], str] = {}
        for patch in set(curve_patch.values()):
            for curve_tag, curve_name in curve_patch.items():
                if curve_name != patch:
                    continue
                _element_types, _element_tags, line_nodes = (
                    gmsh.model.mesh.getElements(1, curve_tag)
                )
                if len(line_nodes) == 0:
                    continue
                flat = []
                for chunk in line_nodes:
                    flat.extend(int(node) for node in chunk.tolist())
                for offset in range(0, len(flat), 2):
                    a = node_index[int(flat[offset])]
                    b = node_index[int(flat[offset + 1])]
                    edges[(min(a, b), max(a, b))] = patch
        points = [
            (float(coords[offset]), float(coords[offset + 1]))
            for offset in range(0, len(coords), 3)
        ]
        return {
            "points": points,
            "triangles": triangles,
            "boundary_edges": edges,
            "spacing": spacing,
            "mesh_file": mesh_file,
        }
    finally:
        gmsh.finalize()


def _generate_2d_gmsh(
    case: Path,
    params: VawtRotorParameters,
    *,
    azimuth_deg: float,
    spacing: float,
) -> dict:
    """Serialize gmsh's process-global session across worker threads."""
    with _GMSH_LOCK:
        return _generate_2d_gmsh_locked(
            case,
            params,
            azimuth_deg=azimuth_deg,
            spacing=spacing,
        )


def _polygon_normal(vertices: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    nx = ny = nz = 0.0
    for index, current in enumerate(vertices):
        following = vertices[(index + 1) % len(vertices)]
        nx += (current[1] - following[1]) * (current[2] + following[2])
        ny += (current[2] - following[2]) * (current[0] + following[0])
        nz += (current[0] - following[0]) * (current[1] + following[1])
    return nx, ny, nz


def _outward(
    vertices: list[int],
    points3d: list[tuple[float, float, float]],
    cell_center: tuple[float, float, float],
) -> list[int]:
    face_points = [points3d[index] for index in vertices]
    normal = _polygon_normal(face_points)
    face_center = tuple(
        sum(point[axis] for point in face_points) / len(face_points)
        for axis in range(3)
    )
    direction = tuple(face_center[axis] - cell_center[axis] for axis in range(3))
    if sum(normal[axis] * direction[axis] for axis in range(3)) < 0.0:
        return list(reversed(vertices))
    return vertices


def _write_poly_mesh(
    case: Path,
    mesh: dict,
    *,
    thickness: float,
) -> int:
    points2d = mesh["points"]
    triangles = mesh["triangles"]
    boundary_edges = mesh["boundary_edges"]
    used = {
        index
        for triangle in triangles
        for index in triangle
    }
    used.update(index for edge in boundary_edges for index in edge)
    remap = {
        old: new for new, old in enumerate(sorted(used))
    }
    points2d = [points2d[index] for index in sorted(used)]
    triangles = [
        tuple(remap[index] for index in triangle)
        for triangle in triangles
    ]
    boundary_edges = {
        (min(remap[a], remap[b]), max(remap[a], remap[b])): name
        for (a, b), name in boundary_edges.items()
    }
    point_count = len(points2d)
    points3d = [
        (x, y, 0.0) for x, y in points2d
    ] + [
        (x, y, thickness) for x, y in points2d
    ]
    records = []
    for cell, triangle in enumerate(triangles):
        a, b, c = triangle
        bottom = list(triangle)
        top = [index + point_count for index in triangle]
        cell_center = (
            sum(points3d[index][0] for index in [*bottom, *top]) / 6.0,
            sum(points3d[index][1] for index in [*bottom, *top]) / 6.0,
            sum(points3d[index][2] for index in [*bottom, *top]) / 6.0,
        )
        candidates = [
            (bottom, "front"),
            (top, "back"),
        ]
        for edge_a, edge_b in ((a, b), (b, c), (c, a)):
            patch = boundary_edges.get(
                (min(edge_a, edge_b), max(edge_a, edge_b))
            )
            candidates.append(
                (
                    [
                        edge_a,
                        edge_b,
                        edge_b + point_count,
                        edge_a + point_count,
                    ],
                    patch,
                )
            )
        for vertices, patch in candidates:
            oriented = _outward(vertices, points3d, cell_center)
            records.append(
                {
                    "cell": cell,
                    "vertices": oriented,
                    "key": tuple(sorted(oriented)),
                    "patch": patch,
                }
            )

    grouped: dict[tuple[int, ...], list[dict]] = {}
    for record in records:
        grouped.setdefault(record["key"], []).append(record)
    internal = []
    boundary = []
    for group in grouped.values():
        if len(group) == 1:
            record = group[0]
            if record["patch"] is None:
                raise RuntimeError("unmatched cell face became an external boundary")
            boundary.append(record)
        elif len(group) == 2:
            left, right = group
            owner_record = left if left["cell"] < right["cell"] else right
            other = right if owner_record is left else left
            internal.append(
                {
                    "vertices": owner_record["vertices"],
                    "owner": owner_record["cell"],
                    "neighbour": other["cell"],
                }
            )
        else:
            raise RuntimeError("non-manifold edge in generated VAWT prism mesh")

    blade_patches = sorted(
        {
            name
            for name in boundary_edges.values()
            if name.startswith("blade_")
        }
    )
    patch_names = [
        "front",
        "back",
        "inlet",
        "outlet",
        "bottom",
        "top",
        *blade_patches,
    ]
    patch_names = list(dict.fromkeys(patch_names))
    grouped_boundary = {
        name: [record for record in boundary if record["patch"] == name]
        for name in patch_names
    }
    if any(not items for items in grouped_boundary.values()):
        missing = [name for name, items in grouped_boundary.items() if not items]
        raise RuntimeError(f"empty OpenFOAM boundary patches: {missing}")
    ordered_boundary = [
        record for name in patch_names for record in grouped_boundary[name]
    ]
    internal.sort(key=lambda item: (item["owner"], item["neighbour"]))
    all_faces = [item["vertices"] for item in internal] + [
        item["vertices"] for item in ordered_boundary
    ]
    owners = [item["owner"] for item in internal] + [
        item["cell"] for item in ordered_boundary
    ]
    neighbours = [item["neighbour"] for item in internal]
    patch_counts = [
        (name, len(grouped_boundary[name])) for name in patch_names
    ]
    start = len(internal)
    patch_headers = []
    for name, count in patch_counts:
        patch_type = "empty" if name in {"front", "back"} else "patch"
        if name.startswith("blade_"):
            patch_type = "wall"
        patch_headers.append(
            f"    {name}\n"
            "    {\n"
            f"        type            {patch_type};\n"
            f"        nFaces          {count};\n"
            f"        startFace       {start};\n"
            "    }\n"
        )
        start += count

    poly = case / "constant" / "polyMesh"
    poly.mkdir(parents=True, exist_ok=True)
    note = (
        f"nPoints:{len(points3d)} nCells:{len(triangles)} "
        f"nFaces:{len(all_faces)} nInternalFaces:{len(internal)}"
    )
    (poly / "points").write_text(
        _foam_file(
            "vectorField",
            "points",
            f"{len(points3d)}\n(\n"
            + "".join(f"({x:.9g} {y:.9g} {z:.9g})\n" for x, y, z in points3d)
            + ")\n",
            note=note,
        ),
        encoding="utf-8",
    )
    (poly / "faces").write_text(
        _foam_file(
            "faceList",
            "faces",
            f"{len(all_faces)}\n(\n"
            + "".join(
                f"{len(face)}({' '.join(str(index) for index in face)})\n"
                for face in all_faces
            )
            + ")\n",
            note=note,
        ),
        encoding="utf-8",
    )
    (poly / "owner").write_text(
        _foam_file(
            "labelList",
            "owner",
            f"{len(owners)}\n(\n"
            + "".join(f"{index}\n" for index in owners)
            + ")\n",
            note=note,
        ),
        encoding="utf-8",
    )
    (poly / "neighbour").write_text(
        _foam_file(
            "labelList",
            "neighbour",
            f"{len(neighbours)}\n(\n"
            + "".join(f"{index}\n" for index in neighbours)
            + ")\n",
            note=note,
        ),
        encoding="utf-8",
    )
    (poly / "boundary").write_text(
        _foam_file(
            "polyBoundaryMesh",
            "boundary",
            f"{len(patch_names)}\n(\n" + "".join(patch_headers) + ")\n",
            note=note,
        ),
        encoding="utf-8",
    )
    return len(triangles)


def _mesh_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
    except OSError:
        return ImageFont.load_default()


def render_actual_mesh_preview(
    output: Path,
    params: VawtRotorParameters,
    mesh: dict,
    *,
    cells: int,
    target_cells: int,
) -> Path:
    width, height = 1400, 980
    image = Image.new("RGB", (width, height), (8, 15, 23))
    draw = ImageDraw.Draw(image)
    title_font = _mesh_font(30, True)
    body_font = _mesh_font(17)
    draw.text(
        (54, 34),
        "VAWT COMPUTATIONAL MESH",
        fill="#edf5ff",
        font=title_font,
    )
    draw.text(
        (54, 74),
        (
            f"actual one-layer prism mesh · {cells:,} cells · "
            f"target {target_cells:,}"
        ),
        fill="#8fb3c9",
        font=body_font,
    )
    left, top, right, bottom = 64, 126, width - 64, height - 70
    radius = params.rotor_radius
    x0, x1 = -1.8 * radius, 3.4 * radius
    y0, y1 = -1.8 * radius, 1.8 * radius

    def screen(x: float, y: float) -> tuple[float, float]:
        px = left + (x - x0) / (x1 - x0) * (right - left)
        py = bottom - (y - y0) / (y1 - y0) * (bottom - top)
        return px, py

    triples = []
    points = mesh["points"]
    for triangle in mesh["triangles"]:
        coords = [points[index] for index in triangle]
        if not all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in coords):
            continue
        triples.append(
            [screen(x, y) for x, y in coords]
        )
    stride = max(1, len(triples) // 9000)
    for coords in triples[::stride]:
        draw.polygon(coords, outline=(39, 92, 120))
    for index in range(params.blade_count):
        angle = 2.0 * math.pi * index / params.blade_count
        loop = _world_loop(params, math.degrees(angle))
        draw.polygon(
            [screen(x, y) for x, y in loop],
            fill=(224, 236, 247),
            outline=(120, 190, 220),
        )
    draw.rectangle(
        (left, top, right, bottom),
        outline=(44, 77, 96),
        width=2,
    )
    draw.text(
        (left, bottom + 18),
        "Rotor-local grid window · front/back are empty 2D patches",
        fill="#7893a8",
        font=body_font,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    return output


def build_vawt_mesh(
    case: Path,
    params: VawtRotorParameters,
    *,
    target_cells: int,
    azimuth_deg: float = 0.0,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    target_cells = max(MESH_TARGET_MIN, min(MESH_TARGET_MAX, int(target_cells)))
    if progress is not None:
        progress(0.05, "生成 VAWT 二维截面")
    case.mkdir(parents=True, exist_ok=True)
    for name in ("constant", "0", "system", "postProcessing"):
        path = case / name
        if path.is_dir():
            shutil.rmtree(path)
    (case / "system").mkdir(parents=True, exist_ok=True)
    (case / "system" / "controlDict").write_text(
        _foam_file(
            "dictionary",
            "controlDict",
            "application foamRun;\n"
            "startFrom startTime;\n"
            "startTime 0;\n"
            "stopAt endTime;\n"
            "endTime 1;\n"
            "deltaT 1;\n"
            "writeControl timeStep;\n"
            "writeInterval 1;\n",
            location="system",
        ),
        encoding="utf-8",
    )
    diameter = params.diameter
    area = (16.0 * diameter) * (12.0 * diameter)
    spacing = math.sqrt(area / (0.4330127019 * target_cells))
    mesh = _generate_2d_gmsh(
        case,
        params,
        azimuth_deg=azimuth_deg,
        spacing=spacing,
    )
    cell_count = len(mesh["triangles"])
    if cell_count > target_cells * 1.35 or cell_count < target_cells * 0.65:
        spacing *= math.sqrt(cell_count / max(1, target_cells))
        if progress is not None:
            progress(0.11, "按目标单元数重标定 VAWT 网格")
        mesh = _generate_2d_gmsh(
            case,
            params,
            azimuth_deg=azimuth_deg,
            spacing=spacing,
        )
        cell_count = len(mesh["triangles"])
    thickness = max(0.5, 0.08 * diameter)
    if progress is not None:
        progress(0.22, "生成单层棱柱体积网格")
    cells = _write_poly_mesh(case, mesh, thickness=thickness)
    if cells <= 0:
        raise RuntimeError("VAWT mesh contains no cells")
    mesh_preview = render_actual_mesh_preview(
        case / "vawt_mesh.png",
        params,
        mesh,
        cells=cells,
        target_cells=target_cells,
    )
    return {
        "cells": cells,
        "target_cells": target_cells,
        "background_spacing_m": spacing,
        "thickness_m": thickness,
        "azimuth_deg": azimuth_deg,
        "patches": [
            "front",
            "back",
            "inlet",
            "outlet",
            "bottom",
            "top",
            *sorted(
                {
                    name
                    for name in mesh["boundary_edges"].values()
                    if name.startswith("blade_")
                }
            ),
        ],
        "mesh_file": str(mesh["mesh_file"]),
        "mesh_image": str(mesh_preview),
    }

