"""Parametric H-rotor geometry shared by the desktop preview and CAD."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

from .blade_geometry import _oriented_blade_faces
from .geometry import MeshPart, SceneLine, Vec3


@dataclass(frozen=True)
class VawtRotorParameters:
    """Reference H-rotor dimensions in metres.

    The first model is intentionally an H-rotor: straight vertical blades,
    tangential chord, three radial support levels, and a stationary lower
    pedestal. Curved Darrieus blades will be a separate family rather than a
    hidden branch in this shape.
    """

    blade_count: int = 3
    rotor_radius: float = 19.0
    blade_height: float = 62.0
    chord: float = 2.6
    thickness_ratio: float = 0.18
    pitch_deg: float = 0.0
    chord_tip_ratio: float = 0.94
    twist_tip_deg: float = 0.0
    support_level_count: int = 3
    support_radius: float = 0.32
    shaft_radius: float = 1.0
    rotor_bottom_z: float = 18.0
    tower_base_radius: float = 2.8
    tower_top_radius: float = 1.6
    bearing_radius: float = 2.1
    bearing_height: float = 3.2
    segments: int = 32
    chord_samples: int = 32
    span_samples: int = 17
    trailing_edge_thickness: float = 0.012

    def __post_init__(self) -> None:
        if not 2 <= self.blade_count <= 6:
            raise ValueError("垂直轴叶片数应在 2–6 之间")
        if not 5.0 <= self.rotor_radius <= 80.0:
            raise ValueError("垂直轴转子半径应在 5–80 m 之间")
        if not 5.0 <= self.blade_height <= 180.0:
            raise ValueError("垂直轴叶片高度应在 5–180 m 之间")
        if not 0.3 <= self.chord <= 8.0:
            raise ValueError("垂直轴弦长应在 0.3–8 m 之间")
        if not 0.08 <= self.thickness_ratio <= 0.30:
            raise ValueError("垂直轴翼型厚度比应在 0.08–0.30 之间")
        if not -10.0 <= self.pitch_deg <= 10.0:
            raise ValueError("垂直轴安装角应在 -10°–10° 之间")
        if not 0.65 <= self.chord_tip_ratio <= 1.0:
            raise ValueError("叶尖弦长比应在 0.65–1.0 之间")
        if not -10.0 <= self.twist_tip_deg <= 10.0:
            raise ValueError("叶尖扭角应在 -10°–10° 之间")
        if not 1 <= self.support_level_count <= 4:
            raise ValueError("支撑臂层数应在 1–4 之间")
        if not 0.1 <= self.support_radius <= 1.2:
            raise ValueError("支撑臂半径应在 0.1–1.2 m 之间")
        if self.support_radius * 2.0 >= self.chord:
            raise ValueError("支撑臂直径必须小于叶片弦长")
        if not 0.25 <= self.shaft_radius <= 5.0:
            raise ValueError("主轴半径应在 0.25–5 m 之间")
        if self.rotor_bottom_z < 0.0:
            raise ValueError("转子底部高度不能为负")
        if self.tower_base_radius <= self.tower_top_radius:
            raise ValueError("塔架必须由底部向顶部收径")
        if self.bearing_radius <= self.shaft_radius:
            raise ValueError("轴承座半径必须大于主轴半径")
        if self.segments < 16 or self.chord_samples < 12 or self.span_samples < 5:
            raise ValueError("分段数量不足，无法生成闭合叶片")
        if self.trailing_edge_thickness <= 0.0:
            raise ValueError("后缘必须保留有限厚度")

    @property
    def rotor_top_z(self) -> float:
        return self.rotor_bottom_z + self.blade_height

    @property
    def diameter(self) -> float:
        return 2.0 * self.rotor_radius

    @property
    def swept_area(self) -> float:
        return self.diameter * self.blade_height

    @property
    def solidity(self) -> float:
        return self.blade_count * self.chord / self.blade_height

    @property
    def height_diameter_ratio(self) -> float:
        return self.blade_height / self.diameter

    @property
    def support_levels(self) -> tuple[float, ...]:
        if self.support_level_count == 1:
            return (0.5,)
        return tuple(
            0.22 + 0.56 * index / (self.support_level_count - 1)
            for index in range(self.support_level_count)
        )

    @property
    def signature(self) -> str:
        payload = (
            f"{self.blade_count}|{self.rotor_radius:.6f}|"
            f"{self.blade_height:.6f}|{self.chord:.6f}|"
            f"{self.thickness_ratio:.6f}|{self.pitch_deg:.6f}|"
            f"{self.chord_tip_ratio:.6f}|{self.twist_tip_deg:.6f}|"
            f"{self.support_level_count}|{self.support_radius:.6f}|"
            f"{self.shaft_radius:.6f}|{self.rotor_bottom_z:.6f}|"
            f"{self.tower_base_radius:.6f}|{self.tower_top_radius:.6f}|"
            f"{self.bearing_radius:.6f}|{self.bearing_height:.6f}"
        )
        return hashlib.sha256(payload.encode("ascii")).hexdigest()[:16]


@dataclass
class VawtModel:
    params: VawtRotorParameters
    parts: list[MeshPart]
    lines: list[SceneLine]
    bounds: tuple[Vec3, Vec3]
    mesh: dict[str, float]
    quality: dict[str, Any] = field(default_factory=dict)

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
                digest.update(("%.6f,%.6f,%.6f;" % vertex).encode("ascii"))
            for face in part.faces:
                digest.update(("%d,%d,%d;" % face).encode("ascii"))
        return digest.hexdigest()[:16]


def _smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _airfoil_half_thickness(x: float, thickness_ratio: float) -> float:
    return 5.0 * thickness_ratio * (
        0.2969 * math.sqrt(max(0.0, x))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )


def symmetric_section_loop(
    chord: float,
    thickness_ratio: float,
    *,
    pitch_deg: float,
    samples: int,
    trailing_edge_thickness_m: float,
) -> tuple[tuple[float, float], ...]:
    """Closed NACA0018-style loop as tangential/radial offsets in metres."""
    if chord <= 0.0 or samples < 6:
        raise ValueError("airfoil chord and sampling must be positive")
    half_te = 0.5 * max(0.0, trailing_edge_thickness_m)
    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    for index in range(samples + 1):
        x = 0.5 * (1.0 - math.cos(math.pi * index / samples))
        half = max(half_te, _airfoil_half_thickness(x, thickness_ratio) * chord)
        chordwise = (x - 0.25) * chord
        upper.append((chordwise, half))
        if 0 < index < samples:
            lower.append((chordwise, -half))
    lower_te_x = 0.75 * chord
    loop = [*upper, (lower_te_x, -half_te), *reversed(lower)]
    pitch = math.radians(pitch_deg)
    cosine, sine = math.cos(pitch), math.sin(pitch)
    return tuple(
        (
            chordwise * cosine - radial * sine,
            chordwise * sine + radial * cosine,
        )
        for chordwise, radial in loop
    )


def blade_surface(
    params: VawtRotorParameters,
    *,
    azimuth_deg: float,
) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    """One closed H-rotor blade with finite-thickness root and tip caps."""
    azimuth = math.radians(azimuth_deg)
    radial_x, radial_y = math.cos(azimuth), math.sin(azimuth)
    tangential_x, tangential_y = -radial_y, radial_x
    vertices: list[Vec3] = []
    faces: list[tuple[int, int, int]] = []
    rings: list[int] = []
    ring_size = 0
    for section in range(params.span_samples):
        fraction = section / (params.span_samples - 1)
        smooth = _smoothstep(fraction)
        chord = params.chord * (
            1.0 + (params.chord_tip_ratio - 1.0) * smooth
        )
        pitch = params.pitch_deg + (
            params.twist_tip_deg - params.pitch_deg
        ) * smooth
        loop = symmetric_section_loop(
            chord,
            params.thickness_ratio,
            pitch_deg=pitch,
            samples=params.chord_samples,
            trailing_edge_thickness_m=params.trailing_edge_thickness,
        )
        if ring_size and len(loop) != ring_size:
            raise ValueError("all VAWT blade sections must have equal points")
        ring_size = len(loop)
        rings.append(len(vertices))
        z = params.rotor_bottom_z + params.blade_height * fraction
        for tangential, radial in loop:
            radius = params.rotor_radius + radial
            vertices.append(
                (
                    radial_x * radius + tangential_x * tangential,
                    radial_y * radius + tangential_y * tangential,
                    z,
                )
            )
    for lower, upper in zip(rings, rings[1:], strict=False):
        for index in range(ring_size):
            following = (index + 1) % ring_size
            a0, a1 = lower + index, lower + following
            b0, b1 = upper + index, upper + following
            faces.append((a0, a1, b1))
            faces.append((a0, b1, b0))
    root, tip = rings[0], rings[-1]
    root_points = vertices[root:root + ring_size]
    tip_points = vertices[tip:tip + ring_size]
    root_center = len(vertices)
    vertices.append(
        tuple(
            sum(point[index] for point in root_points) / ring_size
            for index in range(3)
        )
    )
    tip_center = len(vertices)
    vertices.append(
        tuple(
            sum(point[index] for point in tip_points) / ring_size
            for index in range(3)
        )
    )
    for index in range(ring_size):
        following = (index + 1) % ring_size
        faces.append((root_center, root + following, root + index))
        faces.append((tip_center, tip + index, tip + following))
    faces = _oriented_blade_faces(vertices, faces)
    return vertices, faces


def _vertical_frustum_mesh(
    radius_bottom: float,
    radius_top: float,
    z_bottom: float,
    z_top: float,
    segments: int,
) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    vertices: list[Vec3] = []
    faces: list[tuple[int, int, int]] = []
    for radius, z in ((radius_bottom, z_bottom), (radius_top, z_top)):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append(
                (radius * math.cos(angle), radius * math.sin(angle), z)
            )
    bottom_center = len(vertices)
    vertices.append((0.0, 0.0, z_bottom))
    top_center = len(vertices)
    vertices.append((0.0, 0.0, z_top))
    for index in range(segments):
        following = (index + 1) % segments
        faces.append((index, following, segments + following))
        faces.append((index, segments + following, segments + index))
        faces.append((bottom_center, following, index))
        faces.append((top_center, segments + index, segments + following))
    return vertices, _oriented_blade_faces(vertices, faces)


def _radial_strut_mesh(
    params: VawtRotorParameters,
    *,
    azimuth_deg: float,
    z: float,
) -> tuple[list[Vec3], list[tuple[int, int, int]]]:
    azimuth = math.radians(azimuth_deg)
    radial_x, radial_y = math.cos(azimuth), math.sin(azimuth)
    tangential_x, tangential_y = -radial_y, radial_x
    start = max(0.35 * params.shaft_radius, 0.15)
    end = params.rotor_radius + 0.18
    radius = params.support_radius
    vertices: list[Vec3] = []
    for axial in (start, end):
        for index in range(params.segments):
            angle = 2.0 * math.pi * index / params.segments
            tangent = radius * math.cos(angle)
            vertical = radius * math.sin(angle)
            vertices.append(
                (
                    radial_x * axial + tangential_x * tangent,
                    radial_y * axial + tangential_y * tangent,
                    z + vertical,
                )
            )
    start_center = len(vertices)
    vertices.append(
        (radial_x * start, radial_y * start, z)
    )
    end_center = len(vertices)
    vertices.append((radial_x * end, radial_y * end, z))
    faces: list[tuple[int, int, int]] = []
    for index in range(params.segments):
        following = (index + 1) % params.segments
        faces.append((index, following, params.segments + following))
        faces.append((index, params.segments + following, params.segments + index))
        faces.append((start_center, following, index))
        faces.append((end_center, params.segments + index, params.segments + following))
    return vertices, _oriented_blade_faces(vertices, faces)


def _signed_volume(
    vertices: list[Vec3],
    faces: list[tuple[int, int, int]],
) -> float:
    total = 0.0
    for a_index, b_index, c_index in faces:
        a, b, c = vertices[a_index], vertices[b_index], vertices[c_index]
        total += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
    return total


def _mesh_quality(parts: list[MeshPart]) -> dict[str, Any]:
    closed_parts = 0
    zero_area_faces = 0
    positive_volumes = 0
    volumes: dict[str, float] = {}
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
            for left, right in (
                (face[0], face[1]),
                (face[1], face[2]),
                (face[2], face[0]),
            ):
                edge = (left, right) if left < right else (right, left)
                edge_use[edge] = edge_use.get(edge, 0) + 1
        if edge_use and all(count == 2 for count in edge_use.values()):
            closed_parts += 1
        volume = _signed_volume(part.vertices, part.faces)
        volumes[part.name] = volume
        if volume > 0.0:
            positive_volumes += 1
    return {
        "parts": len(parts),
        "closed_parts": closed_parts,
        "all_parts_closed": closed_parts == len(parts),
        "positive_volumes": positive_volumes,
        "all_positive_volumes": positive_volumes == len(parts),
        "zero_area_faces": zero_area_faces,
        "volumes_m3": {name: round(value, 6) for name, value in volumes.items()},
    }


def build_vawt_model(
    params: VawtRotorParameters | None = None,
) -> VawtModel:
    params = params or VawtRotorParameters()
    parts: list[MeshPart] = []
    blade_volumes: list[float] = []
    for blade_index in range(params.blade_count):
        angle = 360.0 * blade_index / params.blade_count
        vertices, faces = blade_surface(params, azimuth_deg=angle)
        blade_volumes.append(_signed_volume(vertices, faces))
        parts.append(
            MeshPart(
                f"vawt_blade_{blade_index + 1}",
                "#e5edf5",
                vertices,
                faces,
                edges=False,
            )
        )

    shaft_vertices, shaft_faces = _vertical_frustum_mesh(
        params.shaft_radius,
        params.shaft_radius,
        params.rotor_bottom_z,
        params.rotor_top_z + 1.8,
        params.segments,
    )
    parts.append(
        MeshPart(
            "vawt_shaft",
            "#7890a6",
            shaft_vertices,
            shaft_faces,
            edges=False,
        )
    )

    bearing_bottom = params.rotor_bottom_z - 0.5 * params.bearing_height
    bearing_top = params.rotor_bottom_z + 0.5 * params.bearing_height
    bearing_vertices, bearing_faces = _vertical_frustum_mesh(
        params.bearing_radius,
        params.bearing_radius,
        bearing_bottom,
        bearing_top,
        params.segments,
    )
    parts.append(
        MeshPart(
            "vawt_bearing",
            "#47657d",
            bearing_vertices,
            bearing_faces,
            edges=False,
        )
    )

    base_vertices, base_faces = _vertical_frustum_mesh(
        params.tower_base_radius * 1.28,
        params.tower_base_radius * 1.28,
        -1.2,
        1.1,
        params.segments,
    )
    parts.append(
        MeshPart(
            "vawt_base_flange",
            "#4f687c",
            base_vertices,
            base_faces,
            edges=False,
        )
    )

    tower_top = bearing_bottom + 0.35
    tower_vertices, tower_faces = _vertical_frustum_mesh(
        params.tower_base_radius,
        params.tower_top_radius,
        0.0,
        tower_top,
        params.segments,
    )
    parts.append(
        MeshPart(
            "vawt_tower",
            "#607d94",
            tower_vertices,
            tower_faces,
            edges=False,
        )
    )

    strut_count = 0
    for blade_index in range(params.blade_count):
        angle = 360.0 * blade_index / params.blade_count
        for level_index, fraction in enumerate(params.support_levels):
            z = params.rotor_bottom_z + fraction * params.blade_height
            vertices, faces = _radial_strut_mesh(
                params,
                azimuth_deg=angle,
                z=z,
            )
            parts.append(
                MeshPart(
                    f"vawt_strut_{blade_index + 1}_{level_index + 1}",
                    "#8ba2b5",
                    vertices,
                    faces,
                    edges=False,
                )
            )
            strut_count += 1

    sweep_radius = params.rotor_radius
    sweep_z = params.rotor_bottom_z + 0.5 * params.blade_height
    sweep = [
        (
            sweep_radius * math.cos(2.0 * math.pi * index / 96),
            sweep_radius * math.sin(2.0 * math.pi * index / 96),
            sweep_z,
        )
        for index in range(97)
    ]
    lines = [
        SceneLine("rotor", sweep, "#50a6d7", 1, (2, 5)),
        SceneLine(
            "axis",
            [
                (0.0, 0.0, 0.0),
                (0.0, 0.0, params.rotor_top_z + 3.0),
            ],
            "#4c7188",
            1,
            (1, 5),
        ),
    ]

    all_points = [point for part in parts for point in part.vertices]
    minimum = tuple(min(point[index] for point in all_points) for index in range(3))
    maximum = tuple(max(point[index] for point in all_points) for index in range(3))
    quality = _mesh_quality(parts)
    max_half_thickness = 0.5 * params.chord * params.thickness_ratio
    quality.update(
        {
            "blade_count": params.blade_count,
            "blade_span_sections": params.span_samples,
            "blade_chord_points": 2 * params.chord_samples + 1,
            "blade_chord_m": params.chord,
            "blade_tip_chord_m": params.chord * params.chord_tip_ratio,
            "blade_min_chord_m": params.chord * min(1.0, params.chord_tip_ratio),
            "blade_height_m": params.blade_height,
            "rotor_diameter_m": params.diameter,
            "swept_area_m2": params.swept_area,
            "solidity": params.solidity,
            "height_diameter_ratio": params.height_diameter_ratio,
            "support_strut_count": strut_count,
            "support_mount_overlap_m": max(
                0.0,
                params.rotor_radius
                + 0.18
                - (params.rotor_radius - max_half_thickness),
            ),
            "shaft_mount_overlap_m": max(
                0.0,
                params.shaft_radius - 0.35 * params.shaft_radius,
            ),
            "bearing_shaft_overlap_m": max(
                0.0,
                params.bearing_radius - params.shaft_radius,
            ),
            "tower_bearing_overlap_m": max(
                0.0,
                bearing_bottom + 0.35 - tower_top,
            ),
            "tower_base_overlap_m": 1.1,
            "rotor_signature": params.signature,
            "surface_signature": "",
        }
    )
    quality["blade_volumes_equal"] = (
        not blade_volumes
        or max(blade_volumes) - min(blade_volumes) < 1e-6
    )
    quality["ok"] = (
        quality["all_parts_closed"]
        and quality["all_positive_volumes"]
        and quality["zero_area_faces"] == 0
        and quality["blade_volumes_equal"]
        and quality["support_strut_count"]
        == params.blade_count * params.support_level_count
        and quality["support_mount_overlap_m"] > 0.0
        and quality["shaft_mount_overlap_m"] > 0.0
        and quality["bearing_shaft_overlap_m"] > 0.0
        and quality["tower_base_overlap_m"] > 0.0
        and 0.04 <= params.solidity <= 0.60
    )
    mesh = {
        "surface_faces": float(sum(len(part.faces) for part in parts)),
        "estimated_cells": float(
            max(
                120_000,
                int(params.diameter * params.blade_height * 1800),
            )
        ),
        "blade_min_chord_m": quality["blade_min_chord_m"],
        "blade_max_thickness_m": params.chord * params.thickness_ratio,
    }
    model = VawtModel(
        params,
        parts,
        lines,
        (minimum, maximum),
        mesh,
        quality,
    )
    quality["surface_signature"] = model.surface_signature
    return model

