from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

from .blade_geometry import (
    CHORD_SAMPLES,
    HUB_RADIUS,
    ROOT_HUB_R,
    blade_surface,
    smooth_sections,
)
from .fowt_design import BargeDesign, SemiDesign, ballast_layout, design_for


Vec3 = tuple[float, float, float]
Triangle = tuple[int, int, int]


@dataclass(frozen=True)
class PlatformParameters:
    shape: str = "spar"
    diameter: float = 9.4
    draft: float = 120.0
    mesh_level: int = 2
    freeboard: float = 10.0
    strakes: int = 0


@dataclass
class MeshPart:
    name: str
    color: str
    vertices: list[Vec3]
    faces: list[Triangle]
    edges: bool = True
    visible: bool = True


@dataclass
class SceneLine:
    name: str
    points: list[Vec3]
    color: str
    width: int = 1
    dash: tuple[int, ...] | None = None


@dataclass(frozen=True)
class TurbineParameters:
    """Immutable turbine dimensions shared by preview, STL and mesh logic."""

    rotor_radius: float = 63.0
    hub_height: float = 90.0
    hub_radius: float = HUB_RADIUS
    blade_chord_scale: float = 1.0
    blade_thickness_scale: float = 1.0
    tower_diameter_scale: float = 1.0

    def __post_init__(self) -> None:
        if not 20.0 <= self.rotor_radius <= 140.0:
            raise ValueError("风轮半径应在 20–140 m 之间")
        if not 25.0 <= self.hub_height <= 220.0:
            raise ValueError("轮毂高度应在 25–220 m 之间")
        if self.hub_height <= 12.0:
            raise ValueError("轮毂高度必须高于甲板")
        if not 0.8 <= self.hub_radius <= 5.0:
            raise ValueError("轮毂半径应在 0.8–5.0 m 之间")
        for name, value in (
            ("叶片弦长倍率", self.blade_chord_scale),
            ("叶片厚度倍率", self.blade_thickness_scale),
            ("塔筒直径倍率", self.tower_diameter_scale),
        ):
            if not 0.5 <= value <= 1.5:
                raise ValueError(f"{name}应在 0.5–1.5 之间")

    @property
    def rotor_scale(self) -> float:
        return self.rotor_radius / 63.0

    @property
    def blade_root_radius(self) -> float:
        """Root radius preserving the reference 0.3 m hub overlap."""
        return max(0.75, self.hub_radius - 0.3 * self.rotor_scale)

    @property
    def signature(self) -> str:
        payload = (
            f"{self.rotor_radius:.6f}|{self.hub_height:.6f}|"
            f"{self.hub_radius:.6f}|{self.blade_chord_scale:.6f}|"
            f"{self.blade_thickness_scale:.6f}|"
            f"{self.tower_diameter_scale:.6f}"
        )
        return hashlib.sha256(payload.encode("ascii")).hexdigest()[:16]

    def as_dict(self) -> dict[str, float]:
        return {
            "rotor_radius": float(self.rotor_radius),
            "hub_height": float(self.hub_height),
            "hub_radius": float(self.hub_radius),
            "blade_chord_scale": float(self.blade_chord_scale),
            "blade_thickness_scale": float(self.blade_thickness_scale),
            "tower_diameter_scale": float(self.tower_diameter_scale),
        }


@dataclass
class ParametricModel:
    params: PlatformParameters
    parts: list[MeshPart]
    lines: list[SceneLine]
    hydro: dict[str, float]
    mesh: dict[str, float]
    bounds: tuple[Vec3, Vec3]
    rotor_radius: float
    hub_height: float
    quality: dict[str, Any] = field(default_factory=dict)
    turbine: TurbineParameters = field(default_factory=TurbineParameters)

    @property
    def surface_faces(self) -> int:
        return sum(len(part.faces) for part in self.parts)

    @property
    def surface_vertices(self) -> int:
        return sum(len(part.vertices) for part in self.parts)

    @property
    def surface_signature(self) -> str:
        digest = hashlib.sha256()
        for part in sorted(self.parts, key=lambda item: item.name):
            digest.update(part.name.encode("utf-8"))
            for vertex in part.vertices:
                digest.update(
                    ("%.6f,%.6f,%.6f;" % vertex).encode("ascii")
                )
            for face in part.faces:
                digest.update(("%d,%d,%d;" % face).encode("ascii"))
        return digest.hexdigest()[:16]


SHAPE_LABELS = {
    "spar": "单柱式",
    "semi": "半潜多柱式",
    "barge": "驳船式",
}

MESH_LABELS = {
    1: "粗",
    2: "中",
    3: "细",
}


def _cylinder_mesh(
    x: float,
    y: float,
    z0: float,
    z1: float,
    radius: float,
    segments: int,
) -> tuple[list[Vec3], list[Triangle]]:
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    for z in (z0, z1):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append(
                (x + radius * math.cos(angle), y + radius * math.sin(angle), z)
            )
    bottom_center = len(vertices)
    vertices.append((x, y, z0))
    top_center = len(vertices)
    vertices.append((x, y, z1))

    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((index, nxt, segments + nxt))
        faces.append((index, segments + nxt, segments + index))
        faces.append((bottom_center, nxt, index))
        faces.append((top_center, segments + index, segments + nxt))
    return vertices, faces


def _revolve_profile_mesh(
    profile: list[tuple[float, float]],
    segments: int,
    cx: float = 0.0,
    cy: float = 0.0,
) -> tuple[list[Vec3], list[Triangle]]:
    """Closed surface of revolution around the z axis.

    ``profile`` runs from the lower axis point to the upper axis point, so the
    result is one watertight solid: no internal caps where the column, the
    conical transition and the heave plate meet.  Overlapping closed shells
    (the previous spar) gave snappyHexMesh spurious internal walls.
    """
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    rings: list[list[int]] = []
    for radius, z in profile:
        if radius <= 1e-9:
            rings.append([len(vertices)])
            vertices.append((cx, cy, z))
            continue
        ring = []
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            ring.append(len(vertices))
            vertices.append(
                (cx + radius * math.cos(angle), cy + radius * math.sin(angle), z)
            )
        rings.append(ring)

    for lower, upper in zip(rings, rings[1:], strict=False):
        if len(lower) == 1 and len(upper) == 1:
            continue
        if len(lower) == 1:
            axis = lower[0]
            for index in range(segments):
                nxt = (index + 1) % segments
                faces.append((axis, upper[nxt], upper[index]))
        elif len(upper) == 1:
            axis = upper[0]
            for index in range(segments):
                nxt = (index + 1) % segments
                faces.append((axis, lower[index], lower[nxt]))
        else:
            for index in range(segments):
                nxt = (index + 1) % segments
                faces.append((lower[index], lower[nxt], upper[nxt]))
                faces.append((lower[index], upper[nxt], upper[index]))
    return vertices, faces


def _loft_mesh(
    stations: list[tuple[float, list[tuple[float, float]]]],
) -> tuple[list[Vec3], list[Triangle]]:
    """Watertight loft between equal-length station loops in the (y, z) plane."""
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    rings: list[list[int]] = []
    for x, loop in stations:
        ring = []
        for y, z in loop:
            ring.append(len(vertices))
            vertices.append((x, y, z))
        rings.append(ring)
    n = len(rings[0])
    for lower, upper in zip(rings, rings[1:], strict=False):
        for index in range(n):
            nxt = (index + 1) % n
            faces.append((lower[index], lower[nxt], upper[nxt]))
            faces.append((lower[index], upper[nxt], upper[index]))
    first_x = stations[0][0]
    last_x = stations[-1][0]
    for ring, x, flip in ((rings[0], first_x, True), (rings[-1], last_x, False)):
        centre = len(vertices)
        vertices.append(
            (
                x,
                sum(vertices[i][1] for i in ring) / n,
                sum(vertices[i][2] for i in ring) / n,
            )
        )
        for index in range(n):
            nxt = (index + 1) % n
            if flip:
                faces.append((centre, ring[nxt], ring[index]))
            else:
                faces.append((centre, ring[index], ring[nxt]))
    return vertices, faces


def _helical_strake_mesh(
    z0: float,
    z1: float,
    radius: float,
    pitch: float,
    height: float,
    thickness: float,
    blades: int = 3,
    step: float = 2.0,
) -> tuple[list[Vec3], list[Triangle]]:
    """Solid helical strakes wrapped on a cylinder.

    Each strake is a rectangular ribbon swept along a helix: three turns of a
    fin are the standard VIV suppression geometry (height ~0.1 D, pitch ~5 D).
    """
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    count = max(8, int((z1 - z0) / step))
    for blade in range(blades):
        phase = 2.0 * math.pi * blade / blades
        rings: list[list[int]] = []
        for index in range(count + 1):
            z = z0 + (z1 - z0) * index / count
            theta = phase + 2.0 * math.pi * (z - z0) / pitch
            c, s = math.cos(theta), math.sin(theta)
            ring = []
            for radial, tang in (
                (radius, -0.5 * thickness),
                (radius, 0.5 * thickness),
                (radius + height, 0.5 * thickness),
                (radius + height, -0.5 * thickness),
            ):
                ring.append(len(vertices))
                vertices.append((radial * c - tang * s, radial * s + tang * c, z))
            rings.append(ring)
        for lower, upper in zip(rings, rings[1:], strict=False):
            for index in range(4):
                nxt = (index + 1) % 4
                faces.append((lower[index], lower[nxt], upper[nxt]))
                faces.append((lower[index], upper[nxt], upper[index]))
        for ring, flip in ((rings[0], True), (rings[-1], False)):
            a, b, c, d = ring
            if flip:
                faces.append((a, c, b))
                faces.append((a, d, c))
            else:
                faces.append((a, b, c))
                faces.append((a, c, d))
    return vertices, faces


def _tapered_cylinder_mesh(
    x: float,
    y: float,
    z0: float,
    z1: float,
    radius0: float,
    radius1: float,
    segments: int,
) -> tuple[list[Vec3], list[Triangle]]:
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    for z, radius in ((z0, radius0), (z1, radius1)):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append(
                (x + radius * math.cos(angle), y + radius * math.sin(angle), z)
            )
    bottom_center = len(vertices)
    vertices.append((x, y, z0))
    top_center = len(vertices)
    vertices.append((x, y, z1))
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((index, nxt, segments + nxt))
        faces.append((index, segments + nxt, segments + index))
        faces.append((bottom_center, nxt, index))
        faces.append((top_center, segments + index, segments + nxt))
    return vertices, faces


def _chamfered_plan(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    chamfer: float,
) -> list[tuple[float, float]]:
    """Rounded-looking octagonal deck outline with explicit chamfers."""
    c = max(0.0, min(chamfer, 0.25 * min(x1 - x0, y1 - y0)))
    return [
        (x0 + c, y0),
        (x1 - c, y0),
        (x1, y0 + c),
        (x1, y1 - c),
        (x1 - c, y1),
        (x0 + c, y1),
        (x0, y1 - c),
        (x0, y0 + c),
    ]


def _extruded_plan_mesh(
    plan: list[tuple[float, float]],
    z0: float,
    z1: float,
) -> tuple[list[Vec3], list[Triangle]]:
    """Closed vertical extrusion of an XY outline."""
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    rings: list[list[int]] = []
    for z in (z0, z1):
        ring = []
        for x, y in plan:
            ring.append(len(vertices))
            vertices.append((x, y, z))
        rings.append(ring)
    count = len(plan)
    for index in range(count):
        nxt = (index + 1) % count
        faces.append((rings[0][index], rings[0][nxt], rings[1][nxt]))
        faces.append((rings[0][index], rings[1][nxt], rings[1][index]))
    for ring, z, flip in ((rings[0], z0, True), (rings[1], z1, False)):
        centre = len(vertices)
        vertices.append(
            (
                sum(vertices[index][0] for index in ring) / count,
                sum(vertices[index][1] for index in ring) / count,
                z,
            )
        )
        for index in range(count):
            nxt = (index + 1) % count
            if flip:
                faces.append((centre, ring[nxt], ring[index]))
            else:
                faces.append((centre, ring[index], ring[nxt]))
    return vertices, faces


def _tower_mesh(
    freeboard: float,
    hub_height: float,
    radius_base: float,
    radius_top: float,
    segments: int,
) -> tuple[list[Vec3], list[Triangle]]:
    """One watertight tower with a flared deck collar and smooth taper."""
    height = max(hub_height - freeboard, 1.0)
    collar_top = freeboard + min(1.8, 0.05 * height)
    profile: list[tuple[float, float]] = [
        (0.0, freeboard),
        (1.12 * radius_base, freeboard),
        (1.04 * radius_base, collar_top),
    ]
    for index in range(1, 8):
        t = index / 8.0
        z = collar_top + (hub_height - collar_top) * t
        blend = t * t * (3.0 - 2.0 * t)
        radius = radius_base + (radius_top - radius_base) * blend
        profile.append((radius, z))
    profile.append((0.0, hub_height))
    return _revolve_profile_mesh(profile, segments)


def _nacelle_mesh(
    hub_height: float,
    length: float,
    half_width: float,
    half_height: float,
) -> tuple[list[Vec3], list[Triangle]]:
    """Chamfered, tapered aerodynamic housing rather than a plain box."""
    stations = []
    for fraction, scale in (
        (-0.55, 0.68),
        (-0.46, 0.90),
        (-0.20, 1.00),
        (0.22, 1.00),
        (0.45, 0.76),
    ):
        width = half_width * scale
        height = half_height * scale
        plan = [
            (-width + 0.28 * width, -height),
            (width - 0.28 * width, -height),
            (width, -height + 0.32 * height),
            (width, height - 0.32 * height),
            (width - 0.28 * width, height),
            (-width + 0.28 * width, height),
            (-width, height - 0.32 * height),
            (-width, -height + 0.32 * height),
        ]
        stations.append(
            (
                fraction * length,
                [(y, hub_height + z) for y, z in plan],
            )
        )
    return _loft_mesh(stations)


def _cylinder_x_mesh(
    x0: float,
    x1: float,
    y: float,
    z: float,
    radius: float,
    segments: int,
) -> tuple[list[Vec3], list[Triangle]]:
    vertices: list[Vec3] = []
    faces: list[Triangle] = []
    for x in (x0, x1):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append(
                (x, y + radius * math.cos(angle), z + radius * math.sin(angle))
            )
    left_center = len(vertices)
    vertices.append((x0, y, z))
    right_center = len(vertices)
    vertices.append((x1, y, z))
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((index, segments + index, segments + nxt))
        faces.append((index, segments + nxt, nxt))
        faces.append((left_center, nxt, index))
        faces.append((right_center, segments + index, segments + nxt))
    return vertices, faces


_AIRFOIL_STATIONS = (
    0.0, 0.006, 0.02, 0.05, 0.1, 0.18, 0.3,
    0.45, 0.6, 0.75, 0.88, 0.96, 1.0,
)
_BLADE_CHORD = ((0.0, 0.085), (0.18, 0.130), (0.45, 0.105), (0.75, 0.070), (1.0, 0.028))
_BLADE_TWIST = ((0.0, 16.0), (0.2, 12.0), (0.5, 6.0), (0.8, 2.0), (1.0, 0.0))
_BLADE_THICKNESS = ((0.0, 0.32), (0.15, 0.22), (0.5, 0.16), (1.0, 0.12))
_BLADE_CAMBER = ((0.0, 0.0), (0.35, 0.045), (1.0, 0.01))


def _table_lookup(table: tuple[tuple[float, float], ...], t: float) -> float:
    """Piecewise interpolation with a smoothstep blend, so taper has no kinks."""
    if t <= table[0][0]:
        return table[0][1]
    for (t0, v0), (t1, v1) in zip(table[:-1], table[1:], strict=True):
        if t <= t1:
            span = t1 - t0
            if span <= 0.0:
                return v1
            f = (t - t0) / span
            f = f * f * (3.0 - 2.0 * f)
            return v0 + (v1 - v0) * f
    return table[-1][1]


def _blade_profile(
    rel_thickness: float,
    camber: float,
) -> list[tuple[float, float]]:
    """Closed NACA-style loop: upper surface leading->trailing, lower back."""
    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    p = 0.4
    for x in _AIRFOIL_STATIONS:
        thickness = 5.0 * rel_thickness * (
            0.2969 * math.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x * x
            + 0.2843 * x ** 3
            - 0.1015 * x ** 4
        )
        if x < p:
            y_camber = camber / (p * p) * (2.0 * p * x - x * x)
            slope = 2.0 * camber / (p * p) * (p - x)
        else:
            y_camber = camber / ((1.0 - p) ** 2) * (
                (1.0 - 2.0 * p) + 2.0 * p * x - x * x
            )
            slope = 2.0 * camber / ((1.0 - p) ** 2) * (p - x)
        theta = math.atan(slope)
        upper.append(
            (x - thickness * math.sin(theta), y_camber + thickness * math.cos(theta))
        )
        lower.append(
            (x + thickness * math.sin(theta), y_camber - thickness * math.cos(theta))
        )
    return upper + list(reversed(lower[1:-1]))


def _blade_mesh(
    hub_x: float,
    hub_y: float,
    hub_z: float,
    radius: float,
    angle: float,
    hub_radius: float = HUB_RADIUS,
    root_hub_radius: float = ROOT_HUB_R,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
) -> tuple[list[Vec3], list[Triangle]]:
    """Return the exact blade surface shared with the CFD STL export."""
    vertices, faces = blade_surface(
        rotor_radius=radius,
        rotor_x=hub_x,
        hub_z=hub_z,
        angle=angle,
        root_hub_radius=root_hub_radius,
        chord_scale=chord_scale,
        thickness_scale=thickness_scale,
    )
    if hub_y:
        vertices = [(x, y + hub_y, z) for x, y, z in vertices]
    return vertices, faces


def _box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> tuple[list[Vec3], list[Triangle]]:
    vertices = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    quads = [
        (0, 4, 7, 3),
        (1, 2, 6, 5),
        (0, 1, 5, 4),
        (3, 7, 6, 2),
        (0, 3, 2, 1),
        (4, 5, 6, 7),
    ]
    faces: list[Triangle] = []
    for a, b, c, d in quads:
        faces.append((a, b, c))
        faces.append((a, c, d))
    return vertices, faces


def _beam_mesh(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_center: float,
    width: float,
    height: float,
) -> tuple[list[Vec3], list[Triangle]]:
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return [], []
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    half_w = width * 0.5
    half_h = height * 0.5
    vertices: list[Vec3] = []
    for z in (z_center - half_h, z_center + half_h):
        vertices.extend(
            [
                (x0 + px * half_w, y0 + py * half_w, z),
                (x1 + px * half_w, y1 + py * half_w, z),
                (x1 - px * half_w, y1 - py * half_w, z),
                (x0 - px * half_w, y0 - py * half_w, z),
            ]
        )
    quads = [
        (0, 4, 7, 3),
        (1, 2, 6, 5),
        (0, 1, 5, 4),
        (3, 7, 6, 2),
        (0, 3, 2, 1),
        (4, 5, 6, 7),
    ]
    faces: list[Triangle] = []
    for a, b, c, d in quads:
        faces.append((a, b, c))
        faces.append((a, c, d))
    return vertices, faces


def _rounded_beam_mesh(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_center: float,
    width: float,
    height: float,
    *,
    segments: int = 12,
    stations: int = 9,
) -> tuple[list[Vec3], list[Triangle]]:
    """Closed oval pontoon with tapered ends instead of a rectangular beam."""
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length <= 1e-9 or width <= 0.0 or height <= 0.0:
        return [], []
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    rings: list[list[int]] = []
    vertices: list[Vec3] = []
    stations = max(3, int(stations))
    segments = max(8, int(segments))
    for station in range(stations):
        t = station / (stations - 1)
        # The ends blend into the columns; the mid-span retains the full oval.
        scale = 0.72 + 0.28 * math.sin(math.pi * t)
        cx = x0 + dx * t
        cy = y0 + dy * t
        ring = []
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            offset = 0.5 * width * scale * math.cos(angle)
            vertical = 0.5 * height * scale * math.sin(angle)
            ring.append(len(vertices))
            vertices.append(
                (
                    cx + px * offset,
                    cy + py * offset,
                    z_center + vertical,
                )
            )
        rings.append(ring)
    faces: list[Triangle] = []
    for lower, upper in zip(rings, rings[1:], strict=False):
        for index in range(segments):
            nxt = (index + 1) % segments
            faces.append((lower[index], lower[nxt], upper[nxt]))
            faces.append((lower[index], upper[nxt], upper[index]))
    for ring, center, flip in (
        (
            rings[0],
            (x0, y0, z_center),
            True,
        ),
        (
            rings[-1],
            (x1, y1, z_center),
            False,
        ),
    ):
        center_index = len(vertices)
        vertices.append(center)
        for index in range(segments):
            nxt = (index + 1) % segments
            if flip:
                faces.append((center_index, ring[nxt], ring[index]))
            else:
                faces.append((center_index, ring[index], ring[nxt]))
    return vertices, faces


def _mesh_quality(parts: list[MeshPart]) -> dict[str, Any]:
    """Fast topology and curvature checks for the models shown in the UI."""
    closed_parts = 0
    zero_area_faces = 0
    for part in parts:
        edge_use: dict[tuple[int, int], int] = {}
        for face in part.faces:
            a, b, c = (part.vertices[index] for index in face)
            ax, ay, az = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            bx, by, bz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx = ay * bz - az * by
            ny = az * bx - ax * bz
            nz = ax * by - ay * bx
            if nx * nx + ny * ny + nz * nz <= 1e-18:
                zero_area_faces += 1
            for left, right in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edge = (left, right) if left < right else (right, left)
                edge_use[edge] = edge_use.get(edge, 0) + 1
        if edge_use and all(count == 2 for count in edge_use.values()):
            closed_parts += 1
    return {
        "parts": len(parts),
        "closed_parts": closed_parts,
        "all_parts_closed": closed_parts == len(parts),
        "zero_area_faces": zero_area_faces,
    }


def _hydrostatics(
    shape: str,
    diameter: float,
    draft: float,
    base_platform: dict[str, Any],
    rho_water: float,
) -> dict[str, float]:
    radius = diameter * 0.5
    design = None
    shape_inertia = {"spar": 1.0, "semi": 1.45, "barge": 1.75}[shape]
    shape_stiffness = {"spar": 1.0, "semi": 1.18, "barge": 1.32}[shape]

    if shape == "spar":
        design = design_for(diameter, draft)
        state = design.hydrostatics(rho_water)
        volume = state["displaced_volume"]
        waterplane = state["waterplane_area"]
        waterplane_i = state["waterplane_inertia"]
        footprint = design.r_plate
        # Wetted and frontal area from the same revolved profile.
        lateral = 0.0
        frontal = 0.0
        steps = 600
        for index in range(steps):
            z = -draft + (index + 0.5) * draft / steps
            r = design.radius_at(z)
            lateral += 2.0 * math.pi * r * (draft / steps)
            frontal += 2.0 * r * (draft / steps)
        wetted = lateral + math.pi * design.r_plate**2
        drag_area = frontal
        mooring_radius = design.r_main
    elif shape == "semi":
        semi = SemiDesign(
            diameter=diameter,
            draft=draft,
            column_d=min(max(0.22 * diameter, 8.0), 18.0),
            pontoon_d=min(max(0.12 * diameter, 5.0), 10.0),
        )
        state = semi.hydrostatics(rho_water)
        spacing = semi.spacing
        volume = state["displaced_volume"]
        waterplane = state["waterplane_area"]
        waterplane_i = state["waterplane_inertia"]
        pontoon_width = semi.pontoon_d
        pontoon_height = semi.pontoon_d
        pontoon_length = spacing
        wetted = 4.0 * math.pi * diameter * draft
        wetted += 3.0 * (
            2.0 * (pontoon_length + pontoon_width) * pontoon_height
            + 2.0 * pontoon_length * pontoon_width
        )
        drag_area = 4.0 * diameter * draft + 3.0 * pontoon_width * pontoon_height
        footprint = spacing + radius
        mooring_radius = spacing + semi.r_col
    else:
        barge = BargeDesign(
            length=diameter * 1.2,
            beam=diameter * 0.75,
            draft=draft,
            bilge=min(0.12 * draft, 2.0),
        )
        state = barge.hydrostatics(rho_water)
        volume = state["displaced_volume"]
        waterplane = state["waterplane_area"]
        waterplane_i = state["waterplane_inertia"]
        length = barge.length
        width = barge.beam
        wetted = 2.0 * (length + width) * draft + waterplane
        drag_area = length * draft
        footprint = 0.5 * math.hypot(length, width)
        mooring_radius = 0.5 * barge.beam

    mass = rho_water * volume
    ref_mass = max(float(base_platform["mass"]), 1.0)
    ref_draft = max(float(base_platform["draft"]), 1.0)
    ref_inertia = max(float(base_platform["inertia_y"]), 1.0)
    if shape == "spar":
        assert design is not None
        # Pitch inertia about the system CoM, including the turbine at hub
        # height.  The hull-only value is about half of the real one.
        layout = ballast_layout(
            design,
            gm_target=float(base_platform.get("metacentric_height", 12.0)),
            rho=rho_water,
        )
        inertia = layout["inertia_system"]
    else:
        inertia = (
            ref_inertia
            * (mass / ref_mass)
            * (draft / ref_draft) ** 2
            * shape_inertia
        )

    added_ratios = {
        "spar": (0.80, 1.00, 0.55),
        "semi": (1.00, 1.28, 0.78),
        "barge": (0.62, 1.42, 0.92),
    }[shape]
    if shape == "spar":
        # GM is a design target (the config value).  The ballast CoM that
        # delivers it follows from GM = KB + BM - KG, so the report can state
        # the implied KG instead of pretending the CoM is at the waterline.
        kb = state["kb"]
        bm = state["bm"]
        metacentric_height = float(base_platform.get("metacentric_height", 12.0))
        kg = kb + bm - metacentric_height
    else:
        metacentric_height = max(0.5, 0.10 * draft + waterplane_i / max(volume, 1.0))
        metacentric_height *= shape_stiffness
        kb = -0.5 * draft
        bm = waterplane_i / max(volume, 1.0)
        kg = kb + bm - metacentric_height

    ref_wetted = max(
        math.pi * float(base_platform["diameter"]) * float(base_platform["draft"])
        + math.pi * (float(base_platform["diameter"]) * 0.5) ** 2,
        1.0,
    )
    ref_waterplane = math.pi * (float(base_platform["diameter"]) * 0.5) ** 2
    damping_surge = float(base_platform["damping_surge"]) * math.sqrt(wetted / ref_wetted)
    damping_heave = float(base_platform["damping_heave"]) * math.sqrt(
        waterplane / max(ref_waterplane, 1.0)
    )
    damping_pitch = float(base_platform["damping_pitch"]) * math.sqrt(inertia / ref_inertia)

    return {
        "displaced_volume": volume,
        "waterplane_area": waterplane,
        "waterplane_inertia": waterplane_i,
        "wetted_area": wetted,
        "drag_area": drag_area,
        "footprint_radius": footprint,
        # Radius at which the mooring lines attach; the heave plate does not
        # move the fairleads, so it must not scale the mooring stiffness.
        "mooring_radius": mooring_radius,
        "mass": mass,
        "inertia_y": inertia,
        "inertia_z": (
            state["inertia_z"] if shape == "spar"
            else inertia * (1.0 / max(shape_inertia, 1e-6))
        ),
        "metacentric_height": metacentric_height,
        "kb": kb,
        "bm": bm,
        "kg": kg,
        "added_mass_surge": mass * added_ratios[0],
        "added_mass_heave": mass * added_ratios[1],
        "added_inertia_pitch": inertia * added_ratios[2],
        "damping_surge": damping_surge,
        "damping_heave": damping_heave,
        "damping_pitch": damping_pitch,
        "z_cb": kb,
        "z_cg": kg,
    }


def _waterline_lines(half: float, platform_radius: float) -> list[SceneLine]:
    lines: list[SceneLine] = []
    step = half / 6.0
    for index in range(-6, 7):
        value = index * step
        lines.append(
            SceneLine(
                "waterline",
                [(-half, value, 0.0), (half, value, 0.0)],
                "#1d648d",
                1,
                (4, 4),
            )
        )
        lines.append(
            SceneLine(
                "waterline",
                [(value, -half, 0.0), (value, half, 0.0)],
                "#1d648d",
                1,
                (4, 4),
            )
        )
    for row in range(-4, 5):
        y = row * half / 4.0
        points: list[Vec3] = []
        for index in range(41):
            x = -half + 2.0 * half * index / 40.0
            z = 0.30 * math.sin(x / 9.0 + y / 13.0)
            points.append((x, y, z))
        lines.append(SceneLine("wave", points, "#28617e", 1))
    for scale, color in ((1.35, "#3f9fbd"), (2.4, "#286f8b")):
        radius = max(3.0, float(platform_radius) * scale)
        ring = [
            (
                radius * math.cos(2.0 * math.pi * index / 48),
                radius * math.sin(2.0 * math.pi * index / 48),
                0.08,
            )
            for index in range(49)
        ]
        lines.append(SceneLine("platform_ripple", ring, color, 1))
    return lines


def _rotor_lines(
    hub_x: float,
    rotor_radius: float,
    hub_height: float,
    segments: int,
) -> list[SceneLine]:
    lines: list[SceneLine] = []
    circle: list[Vec3] = []
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        circle.append(
            (
                hub_x,
                rotor_radius * math.cos(angle),
                hub_height + rotor_radius * math.sin(angle),
            )
        )
    circle.append(circle[0])
    lines.append(SceneLine("rotor", circle, "#2e628a", 1, (2, 4)))
    return lines


def build_model(
    shape: str,
    diameter: float,
    draft: float,
    mesh_level: int,
    base_platform: dict[str, Any],
    rho_water: float,
    rotor_radius: float,
    hub_height: float,
    strakes: int = 0,
    *,
    blade_chord_scale: float = 1.0,
    blade_thickness_scale: float = 1.0,
    tower_diameter_scale: float = 1.0,
    hub_radius: float | None = None,
) -> ParametricModel:
    if shape not in SHAPE_LABELS:
        raise ValueError(f"未知平台形状：{shape}")
    # A spar is a slender column; semi-submersibles and barges are footprints
    # several tens of metres across and much shallower. A single 3-40 m /
    # 5-200 m window let a barge inherit a 120 m spar draft, which drew as a
    # tall sheared box and read as a rendering fault.
    limits = {
        "spar": (3.0, 40.0, 5.0, 200.0),
        "semi": (20.0, 120.0, 5.0, 60.0),
        "barge": (20.0, 150.0, 3.0, 40.0),
    }
    d_min, d_max, t_min, t_max = limits[shape]
    if not d_min <= diameter <= d_max:
        raise ValueError(
            f"{SHAPE_LABELS[shape]}直径应在 {d_min:g}–{d_max:g} m 之间"
        )
    if not t_min <= draft <= t_max:
        raise ValueError(
            f"{SHAPE_LABELS[shape]}吃水应在 {t_min:g}–{t_max:g} m 之间"
        )
    mesh_level = int(mesh_level)
    if mesh_level not in MESH_LABELS:
        raise ValueError("网格等级应为 1、2 或 3")

    params = PlatformParameters(shape, diameter, draft, mesh_level, strakes=int(strakes))
    rotor_radius = float(rotor_radius)
    hub_height = float(hub_height)
    derived_hub_radius = HUB_RADIUS * rotor_radius / 63.0
    turbine = TurbineParameters(
        rotor_radius=rotor_radius,
        hub_height=hub_height,
        hub_radius=(
            max(0.8, min(5.0, derived_hub_radius))
            if hub_radius is None
            else float(hub_radius)
        ),
        blade_chord_scale=float(blade_chord_scale),
        blade_thickness_scale=float(blade_thickness_scale),
        tower_diameter_scale=float(tower_diameter_scale),
    )
    segments = {1: 12, 2: 24, 3: 36}[mesh_level]
    radius = diameter * 0.5
    freeboard = params.freeboard
    if hub_height <= freeboard + 5.0:
        raise ValueError("轮毂高度必须高于甲板至少 5 m")
    hydro = _hydrostatics(shape, diameter, draft, base_platform, rho_water)
    parts: list[MeshPart] = []
    mooring_base: list[Vec3] = []
    deck_top = freeboard
    design = (
        design_for(diameter, draft, freeboard)
        if shape == "spar"
        else None
    )

    if shape == "spar":
        assert design is not None
        vertices, faces = _revolve_profile_mesh(design.profile(), segments)
        parts.append(
            MeshPart("platform", "#2f83c7", vertices, faces, edges=False)
        )
        if params.strakes:
            vertices, faces = _helical_strake_mesh(
                -0.92 * draft,
                design.taper_top,
                design.r_main,
                pitch=5.0 * diameter,
                height=0.12 * diameter,
                thickness=0.03 * diameter,
                blades=params.strakes,
            )
            parts.append(
                MeshPart("strakes", "#1d4e6f", vertices, faces, edges=False)
            )
        for azimuth in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
            mooring_base.append(
                (
                    radius * math.cos(azimuth),
                    radius * math.sin(azimuth),
                    -draft * 0.82,
                )
            )
        footprint = design.r_plate
    elif shape == "semi":
        semi = SemiDesign(
            diameter=diameter,
            draft=draft,
            freeboard=freeboard,
            column_d=min(max(0.22 * diameter, 8.0), 18.0),
            pontoon_d=min(max(0.12 * diameter, 5.0), 10.0),
        )
        spacing = semi.spacing
        column_color = "#2f83c7"
        r_col = semi.r_col
        r_wl = r_col * semi.flare
        column_profile = [
            (0.0, -draft), (r_col, -draft), (r_col, semi.flare_top),
            (r_wl, semi.flare_top), (r_wl, freeboard), (0.0, freeboard),
        ]
        vertices, faces = _revolve_profile_mesh(column_profile, segments)
        parts.append(
            MeshPart(
                "center_column",
                column_color,
                vertices,
                faces,
                edges=False,
            )
        )
        vertices, faces = _tapered_cylinder_mesh(
            0.0,
            0.0,
            freeboard,
            freeboard + 0.8,
            r_wl * 1.02,
            r_col * 1.28,
            segments,
        )
        parts.append(
            MeshPart(
                "deck_fairing_center",
                "#4f8fbd",
                vertices,
                faces,
                edges=False,
                visible=False,
            )
        )
        vertices, faces = _cylinder_mesh(
            0.0, 0.0, -draft - 1.0, -draft + 1.0,
            r_col * semi.plate_ratio, segments,
        )
        parts.append(
            MeshPart(
                "heave_plate_center",
                "#193f5e",
                vertices,
                faces,
                edges=False,
            )
        )
        for index, azimuth in enumerate(
            (math.pi / 2.0, math.pi / 2.0 + 2.0 * math.pi / 3.0,
             math.pi / 2.0 + 4.0 * math.pi / 3.0)
        ):
            cx = spacing * math.cos(azimuth)
            cy = spacing * math.sin(azimuth)
            vertices, faces = _revolve_profile_mesh(column_profile, segments, cx, cy)
            parts.append(
                MeshPart(
                    f"outer_column_{index + 1}",
                    column_color,
                    vertices,
                    faces,
                    edges=False,
                )
            )
            vertices, faces = _tapered_cylinder_mesh(
                cx,
                cy,
                freeboard,
                freeboard + 0.8,
                r_wl * 1.02,
                r_col * 1.28,
                segments,
            )
            parts.append(
                MeshPart(
                    f"deck_fairing_{index + 1}",
                    "#4f8fbd",
                    vertices,
                    faces,
                    edges=False,
                    visible=False,
                )
            )
            vertices, faces = _cylinder_mesh(
                cx, cy, -draft - 1.0, -draft + 1.0,
                r_col * semi.plate_ratio, segments,
            )
            parts.append(
                MeshPart(
                    f"heave_plate_{index + 1}",
                    "#193f5e",
                    vertices,
                    faces,
                    edges=False,
                )
            )
            vertices, faces = _rounded_beam_mesh(
                0.0,
                0.0,
                cx,
                cy,
                -draft + 0.5 * semi.pontoon_d,
                semi.pontoon_d,
                semi.pontoon_d,
                segments=max(10, segments),
            )
            parts.append(
                MeshPart(
                    f"pontoon_{index + 1}",
                    "#235f91",
                    vertices,
                    faces,
                    edges=False,
                )
            )
            mooring_base.append((cx, cy, -draft * 0.78))
        deck_half = spacing + r_col
        deck_plan = _chamfered_plan(
            -0.775 * deck_half,
            0.775 * deck_half,
            -1.05 * deck_half,
            1.05 * deck_half,
            chamfer=0.10 * deck_half,
        )
        vertices, faces = _extruded_plan_mesh(
            deck_plan,
            freeboard,
            freeboard + semi.deck_height,
        )
        deck_top = freeboard + semi.deck_height
        parts.append(
            MeshPart(
                "deck",
                "#d6e6f4",
                vertices,
                faces,
            )
        )
        footprint = math.hypot(0.775, 1.05) * deck_half
    else:
        barge = BargeDesign(
            length=diameter * 1.2,
            beam=diameter * 0.75,
            draft=draft,
            freeboard=freeboard,
            bilge=min(0.12 * draft, 2.0),
        )
        length = barge.length
        width = barge.beam
        stations = []
        count = 9
        for index in range(count):
            x = -0.5 * length + length * index / (count - 1)
            stations.append((x, barge.section(x)))
        vertices, faces = _loft_mesh(stations)
        parts.append(
            MeshPart("barge", "#2f83c7", vertices, faces, edges=False)
        )
        house_plan = _chamfered_plan(
            -0.42 * length,
            0.42 * length,
            -0.30 * width,
            0.30 * width,
            chamfer=0.08 * length,
        )
        vertices, faces = _extruded_plan_mesh(
            house_plan,
            freeboard,
            freeboard + 6.0,
        )
        deck_top = freeboard + 6.0
        parts.append(
            MeshPart(
                "deck_house",
                "#d6e6f4",
                vertices,
                faces,
            )
        )
        for azimuth in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
            mooring_base.append(
                (
                    radius * 0.85 * math.cos(azimuth),
                    radius * 0.85 * math.sin(azimuth),
                    -draft * 0.82,
                )
            )
        footprint = 0.5 * math.hypot(length, width)

    # One watertight flared tower avoids a visible seam at the deck and at the
    # intermediate taper station.
    if shape == "spar":
        assert design is not None
        tower_base_d, tower_top_d = design.tower_base_d, design.tower_top_d
    else:
        # The tower belongs to the NREL 5 MW rotor, not to the floating
        # footprint. Scaling a 60 m semi footprint by 42 % produced a 25 m
        # tower that was physically implausible and visually dominated the
        # platform, so use the same rotor-scaled two-stage tower for all shapes.
        rotor_scale = rotor_radius / 63.0
        tower_base_d = max(3.6, 4.6 * rotor_scale)
        tower_top_d = max(2.2, 2.8 * rotor_scale)
    tower_base_d *= turbine.tower_diameter_scale
    tower_top_d *= turbine.tower_diameter_scale
    r_base = 0.5 * tower_base_d
    r_top = 0.5 * tower_top_d
    tower_base_z = deck_top
    vertices, faces = _tower_mesh(
        tower_base_z,
        hub_height,
        r_base,
        r_top,
        segments,
    )
    parts.append(
        MeshPart("tower", "#d8e4f2", vertices, faces, edges=False)
    )

    # Keep the UI rotor on the same upstream side as the CFD case
    # (rotor_x = -0.13 R). The nacelle extends downwind from that hub.
    nacelle_length = max(10.0, 0.22 * rotor_radius)
    vertices, faces = _nacelle_mesh(
        hub_height,
        nacelle_length,
        half_width=0.22 * nacelle_length,
        half_height=0.19 * nacelle_length,
    )
    parts.append(MeshPart("nacelle", "#9aacbf", vertices, faces))

    hub_x = -0.13 * rotor_radius
    vertices, faces = _cylinder_x_mesh(
        hub_x - 1.8,
        hub_x + 1.8,
        0.0,
        hub_height,
        turbine.hub_radius,
        max(10, segments),
    )
    parts.append(
        MeshPart("hub", "#cbd9e7", vertices, faces, edges=False)
    )
    for blade_index, angle in enumerate(
        (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    ):
        vertices, faces = _blade_mesh(
            hub_x,
            0.0,
            hub_height,
            rotor_radius,
            angle,
            root_hub_radius=turbine.blade_root_radius,
            chord_scale=turbine.blade_chord_scale,
            thickness_scale=turbine.blade_thickness_scale,
        )
        parts.append(
            MeshPart(
                f"blade_{blade_index + 1}",
                "#e8f1fa",
                vertices,
                faces,
                edges=False,
            )
        )

    lines = _waterline_lines(
        max(12.0 * footprint, 18.0 * diameter, 300.0),
        radius,
    )
    lines.extend(_rotor_lines(hub_x, rotor_radius, hub_height, segments))
    for index, base_point in enumerate(mooring_base):
        angle = math.atan2(base_point[1], base_point[0])
        anchor_radius = max(2.0 * footprint, 4.0 * diameter)
        anchor = (
            anchor_radius * math.cos(angle),
            anchor_radius * math.sin(angle),
            -min(draft * 1.18, draft + 35.0),
        )
        curve: list[Vec3] = []
        for step in range(13):
            t = step / 12.0
            sag = 0.10 * draft * math.sin(math.pi * t)
            curve.append(
                (
                    base_point[0] * (1.0 - t) + anchor[0] * t,
                    base_point[1] * (1.0 - t) + anchor[1] * t,
                    base_point[2] * (1.0 - t) + anchor[2] * t - sag,
                )
            )
        lines.append(
            SceneLine(
                f"mooring_{index + 1}",
                curve,
                "#72859b",
                1,
                (5, 3),
            )
        )

    all_points = [point for part in parts for point in part.vertices]
    minimum = (
        min(point[0] for point in all_points),
        min(point[1] for point in all_points),
        min(point[2] for point in all_points),
    )
    maximum = (
        max(point[0] for point in all_points),
        max(point[1] for point in all_points),
        max(point[2] for point in all_points),
    )
    cell_size = {1: 6.0, 2: 3.5, 3: 1.8}[mesh_level]
    domain_size = max(10.0 * diameter, 8.0 * footprint)
    estimated_cells = int(
        domain_size * domain_size * max(1.5 * draft, hub_height + 2.0 * diameter)
        / cell_size**3
    )
    blade_rows = smooth_sections(
        rotor_radius,
        chord_scale=turbine.blade_chord_scale,
        thickness_scale=turbine.blade_thickness_scale,
    )
    chord_values = [row[1] for row in blade_rows]
    twist_values = [row[2] for row in blade_rows]
    spans = [row[0] for row in blade_rows]
    chord_slopes = [
        (chord_values[index + 1] - chord_values[index])
        / (spans[index + 1] - spans[index])
        for index in range(len(spans) - 1)
    ]
    quality = _mesh_quality(parts)
    quality.update(
        {
            "blade_span_sections": len(blade_rows),
            "blade_chord_points": 2 * CHORD_SAMPLES + 1,
            "blade_chord_c1": max(
                (
                    abs(chord_slopes[index + 1] - chord_slopes[index])
                    for index in range(len(chord_slopes) - 1)
                ),
                default=0.0,
            )
            < 20.0,
            "blade_twist_c1": max(
                (
                    abs(twist_values[index + 1] - twist_values[index])
                    for index in range(len(twist_values) - 1)
                ),
                default=0.0,
            )
            < 2.0,
            "blade_tip_chord_m": blade_rows[-1][1],
            "blade_min_chord_m": min(chord_values),
            "blade_max_thickness_m": max(
                row[1] * row[3] for row in blade_rows
            ),
            "root_hub_overlap_m": max(
                0.0,
                turbine.hub_radius - turbine.blade_root_radius,
            ),
            "hub_radius_m": turbine.hub_radius,
            "blade_root_radius_m": turbine.blade_root_radius,
            "tower_base_diameter_m": tower_base_d,
            "tower_top_diameter_m": tower_top_d,
            "tower_taper_ratio": r_base / max(r_top, 1e-9),
            "tower_base_z_m": tower_base_z,
            "tower_deck_overlap_m": max(0.0, deck_top - tower_base_z),
            "tower_deck_connected": abs(tower_base_z - deck_top) <= 1e-9,
            "nacelle_tower_overlap_m": 0.19 * nacelle_length,
            "blade_chord_scale": turbine.blade_chord_scale,
            "blade_thickness_scale": turbine.blade_thickness_scale,
            "tower_diameter_scale": turbine.tower_diameter_scale,
            "turbine_signature": turbine.signature,
            "surface_signature": "",
        }
    )
    quality["ok"] = (
        quality["all_parts_closed"]
        and quality["zero_area_faces"] == 0
        and quality["blade_chord_c1"]
        and quality["blade_twist_c1"]
        and quality["blade_tip_chord_m"] > 0.0
        and quality["root_hub_overlap_m"] > 0.0
        and quality["tower_taper_ratio"] >= 1.0
        and quality["tower_deck_connected"]
        and quality["nacelle_tower_overlap_m"] > 0.0
    )
    mesh = {
        "segments": float(segments),
        "surface_faces": float(sum(len(part.faces) for part in parts)),
        "estimated_cells": float(estimated_cells),
        "background_cell_m": cell_size,
        "snappy_level": float(mesh_level + 1),
        "blade_min_chord_m": min(chord_values),
        "blade_max_thickness_m": max(
            row[1] * row[3] for row in blade_rows
        ),
    }
    result = ParametricModel(
        params,
        parts,
        lines,
        hydro,
        mesh,
        (minimum, maximum),
        rotor_radius,
        hub_height,
        quality,
        turbine,
    )
    quality["surface_signature"] = result.surface_signature
    return result


def apply_model_to_config(
    config: dict[str, Any],
    model: ParametricModel,
) -> dict[str, Any]:
    result = copy.deepcopy(config)
    result["rotor"].update(
        {
            "radius": model.turbine.rotor_radius,
            "hub_height": model.turbine.hub_height,
            "hub_radius": model.turbine.hub_radius,
            "blade_chord_scale": model.turbine.blade_chord_scale,
            "blade_thickness_scale": model.turbine.blade_thickness_scale,
            "tower_diameter_scale": model.turbine.tower_diameter_scale,
        }
    )
    platform = result["platform"]
    h = model.hydro
    platform.update(
        {
            "shape": model.params.shape,
            "mesh_level": model.params.mesh_level,
            "mass": h["mass"],
            "inertia_y": h["inertia_y"],
            "diameter": model.params.diameter,
            "draft": model.params.draft,
            "z_cg": h["z_cg"],
            "z_cb": h["z_cb"],
            "metacentric_height": h["metacentric_height"],
            "added_mass_surge": h["added_mass_surge"],
            "added_mass_heave": h["added_mass_heave"],
            "added_inertia_pitch": h["added_inertia_pitch"],
            "damping_surge": h["damping_surge"],
            "damping_heave": h["damping_heave"],
            "damping_pitch": h["damping_pitch"],
            "displaced_volume": h["displaced_volume"],
            "waterplane_area": h["waterplane_area"],
            "waterplane_inertia": h["waterplane_inertia"],
            "wetted_area": h["wetted_area"],
            "drag_area": h["drag_area"],
            "footprint_radius": h["footprint_radius"],
        }
    )
    base_platform = config["platform"]
    base_mooring = config["mooring"]
    reference_footprint = max(float(base_platform["diameter"]) * 0.5, 1.0)
    reference_waterplane = math.pi * (float(base_platform["diameter"]) * 0.5) ** 2
    footprint_ratio = max(
        0.25,
        float(h.get("mooring_radius", h["footprint_radius"])) / reference_footprint,
    )
    waterplane_ratio = max(0.25, h["waterplane_area"] / max(reference_waterplane, 1.0))
    result["mooring"].update(
        {
            "k_surge": float(base_mooring["k_surge"]) * footprint_ratio,
            # Vertical mooring stiffness comes from line pretension and
            # geometry, not from the hull waterplane: scaling it by the
            # waterplane made a slender spar far too soft in heave.
            "k_heave": float(base_mooring["k_heave"]),
            "k_pitch": float(base_mooring["k_pitch"]) * footprint_ratio**2,
            "c_surge": float(base_mooring["c_surge"]) * math.sqrt(footprint_ratio),
            "c_heave": float(base_mooring["c_heave"]) * math.sqrt(waterplane_ratio),
            "c_pitch": float(base_mooring["c_pitch"]) * footprint_ratio,
        }
    )
    return result
