"""NREL 5 MW reference-station blade used by preview and MRF case.

Station table from Jonkman, Butterfield, Musial & Scott, *Definition of a
5-MW Reference Wind Turbine for Offshore System Development* (NREL/TP-500-
38060, 2009), blade section table: radius, chord, twist and relative
thickness.  Radius is scaled linearly for other rotor sizes.

The station radius, chord, twist and relative thickness come from the NREL
table.  Cross-sections are parameterized 4-digit-like profiles rather than
digitized DU/JF/NACA64 coordinates, so this is not a manufacturing-exact
reference blade.  A real aerodynamic polar table is still required for BEM.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

HUB_RADIUS = 1.8
ROOT_STATION_R = 1.5
ROOT_HUB_R = ROOT_STATION_R
REFERENCE_RADIUS = 63.0
# Three C1 sub-intervals per published station give 61 span sections.  The
# cosine chord sampling contributes 65 points around each closed section,
# including distinct upper/lower trailing-edge points with finite thickness.
SPAN_SUBDIVISIONS = 3
CHORD_SAMPLES = 32
ROOT_BLEND_START_RADIUS = 5.6
ROOT_BLEND_END_RADIUS = 14.9
REFERENCE_TRAILING_EDGE_THICKNESS = 0.003

# r [m], chord [m], twist [deg], relative thickness [-]
_NREL5MW = (
    (1.5, 3.542, 13.308, 1.00),
    (5.6, 4.652, 13.308, 0.90),
    (8.7, 4.557, 13.308, 0.80),
    (11.8, 4.249, 13.308, 0.70),
    (14.9, 4.007, 11.480, 0.60),
    (18.0, 3.748, 10.162, 0.50),
    (21.1, 3.502, 9.011, 0.42),
    (24.2, 3.256, 7.795, 0.35),
    (27.3, 3.010, 6.544, 0.30),
    (30.4, 2.764, 5.361, 0.27),
    (33.5, 2.518, 4.188, 0.25),
    (36.6, 2.313, 3.125, 0.23),
    (39.7, 2.086, 2.319, 0.21),
    (42.8, 1.419, 1.526, 0.20),
    (45.9, 1.462, 0.863, 0.19),
    (49.0, 1.462, 0.370, 0.18),
    (52.1, 1.462, 0.106, 0.18),
    (54.2, 1.462, -0.423, 0.18),
    (57.3, 1.462, -1.000, 0.18),
    (60.0, 1.462, -1.500, 0.18),
    (61.5, 1.462, -1.500, 0.18),
)


@lru_cache(maxsize=32)
def sections(
    rotor_radius: float,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
) -> tuple[tuple[float, float, float, float], ...]:
    """(radius fraction, chord, twist, thickness) scaled to ``rotor_radius``."""
    scale = float(rotor_radius) / REFERENCE_RADIUS
    return tuple(
        (
            r / REFERENCE_RADIUS,
            chord * scale * float(chord_scale),
            twist,
            thick * float(thickness_scale),
        )
        for r, chord, twist, thick in _NREL5MW
    )


# Backwards-compatible name used by blade_case.py.
SECTIONS = sections(REFERENCE_RADIUS)


def _smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def root_blend_at_radius(
    radius: float,
    *,
    rotor_radius: float = REFERENCE_RADIUS,
    blend_start_radius: float = ROOT_BLEND_START_RADIUS,
    blend_end_radius: float = ROOT_BLEND_END_RADIUS,
) -> float:
    """Return the circular-to-airfoil blend at a physical blade radius."""
    scale = float(rotor_radius) / REFERENCE_RADIUS
    start = float(blend_start_radius) * scale
    end = float(blend_end_radius) * scale
    if end <= start:
        raise ValueError("root blend end radius must exceed its start radius")
    if radius <= start:
        return 1.0
    if radius >= end:
        return 0.0
    return 1.0 - _smoothstep((radius - start) / (end - start))


def _oriented_blade_faces(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Make every closed blade component consistently outward-facing.

    The lofted root/tip caps can inherit the opposite winding from the side
    quads after a span rotation. Signed total volume alone can hide that error,
    while snappyHexMesh then produces degenerate cells during layer addition.
    """
    edge_uses: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    face_edges: list[list[tuple[tuple[int, int], int]]] = []
    for face_index, (a, b, c) in enumerate(faces):
        uses = []
        for first, second in ((a, b), (b, c), (c, a)):
            key = tuple(sorted((first, second)))
            sign = 1 if first < second else -1
            edge_uses[key].append((face_index, sign))
            uses.append((key, sign))
        face_edges.append(uses)
    if any(len(uses) != 2 for uses in edge_uses.values()):
        raise ValueError("blade surface is not a closed two-manifold mesh")

    flip = [False] * len(faces)
    visited = [False] * len(faces)
    components: list[list[int]] = []
    for seed in range(len(faces)):
        if visited[seed]:
            continue
        visited[seed] = True
        queue = deque([seed])
        component = []
        while queue:
            face_index = queue.popleft()
            component.append(face_index)
            current_sign = -1 if flip[face_index] else 1
            for key, edge_sign in face_edges[face_index]:
                first, second = edge_uses[key]
                other_index, other_edge_sign = (
                    second if first[0] == face_index else first
                )
                desired_other_sign = -edge_sign * current_sign
                desired_flip = desired_other_sign != other_edge_sign
                if not visited[other_index]:
                    visited[other_index] = True
                    flip[other_index] = desired_flip
                    queue.append(other_index)
                elif flip[other_index] != desired_flip:
                    raise ValueError("blade surface has a non-orientable edge")
        components.append(component)

    oriented = [
        (a, c, b) if flip[index] else (a, b, c)
        for index, (a, b, c) in enumerate(faces)
    ]
    for component in components:
        volume = 0.0
        for face_index in component:
            a, b, c = (vertices[value] for value in oriented[face_index])
            volume += (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
            ) / 6.0
        if volume < 0.0:
            for face_index in component:
                a, b, c = oriented[face_index]
                oriented[face_index] = (a, c, b)
    return oriented


def _pchip_slopes(xs: list[float], ys: list[float]) -> list[float]:
    """Monotone cubic slopes: C1 continuous and no chord/thickness overshoot."""
    count = len(xs)
    if count == 2:
        slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
        return [slope, slope]
    intervals = [xs[index + 1] - xs[index] for index in range(count - 1)]
    secants = [
        (ys[index + 1] - ys[index]) / intervals[index]
        for index in range(count - 1)
    ]
    slopes = [0.0] * count
    for index in range(1, count - 1):
        left, right = secants[index - 1], secants[index]
        if left == 0.0 or right == 0.0 or left * right < 0.0:
            slopes[index] = 0.0
            continue
        w1 = 2.0 * intervals[index] + intervals[index - 1]
        w2 = intervals[index] + 2.0 * intervals[index - 1]
        slopes[index] = (w1 + w2) / (w1 / left + w2 / right)

    def endpoint(h0: float, h1: float, d0: float, d1: float) -> float:
        value = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if value * d0 <= 0.0:
            return 0.0
        if d0 * d1 < 0.0 and abs(value) > abs(3.0 * d0):
            return 3.0 * d0
        return value

    slopes[0] = endpoint(intervals[0], intervals[1], secants[0], secants[1])
    slopes[-1] = endpoint(
        intervals[-1],
        intervals[-2],
        secants[-1],
        secants[-2],
    )
    return slopes


def _pchip_value(
    xs: list[float],
    ys: list[float],
    slopes: list[float],
    value: float,
) -> float:
    if value <= xs[0]:
        return ys[0]
    if value >= xs[-1]:
        return ys[-1]
    for index in range(len(xs) - 1):
        if value > xs[index + 1]:
            continue
        h = xs[index + 1] - xs[index]
        t = (value - xs[index]) / h
        t2 = t * t
        t3 = t2 * t
        return (
            (2.0 * t3 - 3.0 * t2 + 1.0) * ys[index]
            + (t3 - 2.0 * t2 + t) * h * slopes[index]
            + (-2.0 * t3 + 3.0 * t2) * ys[index + 1]
            + (t3 - t2) * h * slopes[index + 1]
        )
    return ys[-1]


@lru_cache(maxsize=32)
def smooth_sections(
    rotor_radius: float,
    *,
    subdivisions: int | tuple[int, ...] = SPAN_SUBDIVISIONS,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
) -> tuple[tuple[float, float, float, float], ...]:
    """C1-interpolate the stations with optional per-interval subdivision."""
    raw = sections(rotor_radius, chord_scale, thickness_scale)
    if isinstance(subdivisions, int):
        counts = (max(1, subdivisions),) * (len(raw) - 1)
    else:
        counts = tuple(max(1, int(count)) for count in subdivisions)
        if len(counts) != len(raw) - 1:
            raise ValueError(
                f"span subdivision tuple must contain {len(raw) - 1} counts"
            )
    xs = [row[0] for row in raw]
    fields = [
        [row[column] for row in raw]
        for column in (1, 2, 3)
    ]
    slopes = [_pchip_slopes(xs, values) for values in fields]
    dense: list[tuple[float, float, float, float]] = []
    for index in range(len(raw) - 1):
        count = counts[index]
        for offset in range(count):
            fraction = offset / count
            x = xs[index] + (xs[index + 1] - xs[index]) * fraction
            dense.append(
                (
                    x,
                    _pchip_value(xs, fields[0], slopes[0], x),
                    _pchip_value(xs, fields[1], slopes[1], x),
                    _pchip_value(xs, fields[2], slopes[2], x),
                )
            )
    dense.append(raw[-1])
    return tuple(dense)


def prebend(radius_fraction: float, rotor_radius: float = REFERENCE_RADIUS) -> float:
    """Out-of-plane prebend [m]: exactly zero at the root and 1.5 m at the tip."""
    scale = float(rotor_radius) / REFERENCE_RADIUS
    root_fraction = ROOT_STATION_R / REFERENCE_RADIUS
    fraction = max(0.0, min(1.0, float(radius_fraction)))
    span_fraction = max(
        0.0,
        min(1.0, (fraction - root_fraction) / (1.0 - root_fraction)),
    )
    return 1.5 * scale * span_fraction**2.2


@lru_cache(maxsize=64)
def naca4(thickness: float, camber: float = 0.02, n: int = 14):
    """Cosine-spaced 4-digit-like section: (x/c, upper y/c, lower y/c)."""
    m, p = camber, 0.4
    pts = []
    for i in range(n + 1):
        x = 0.5 * (1.0 - math.cos(math.pi * i / n))
        yt = 5 * thickness * (
            0.2969 * math.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )
        if x < p:
            yc = m / p**2 * (2 * p * x - x * x)
        else:
            yc = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x * x)
        pts.append((x, yc + yt, yc - yt))
    return tuple(pts)


def section_loop(
    chord: float,
    twist_deg: float,
    thickness: float = 0.18,
    n: int = CHORD_SAMPLES,
    *,
    root_blend: float = 0.0,
    trailing_edge_thickness: float = 0.0,
):
    """Closed C1-sampled loop blended from a circular root to an airfoil."""
    tw = math.radians(twist_deg)
    ct, st = math.cos(tw), math.sin(tw)
    root_blend = max(root_blend, 1.0 if thickness >= 0.95 else 0.0)
    root_blend = max(0.0, min(1.0, root_blend))
    airfoil = []
    points = naca4(thickness, n=n)
    trailing_half = 0.5 * max(0.0, float(trailing_edge_thickness))
    for point_index, (x, yu, yl) in enumerate(points):
        c = (x - 0.25) * chord
        tu = yu * chord
        if point_index == len(points) - 1:
            tu = 0.5 * (yu + yl) * chord + trailing_half
        airfoil.append((c * ct - tu * st, c * st + tu * ct))
    if trailing_half > 0.0:
        x, yu, yl = points[-1]
        c = (x - 0.25) * chord
        tl = 0.5 * (yu + yl) * chord - trailing_half
        airfoil.append((c * ct - tl * st, c * st + tl * ct))
    # The leading and trailing edge points are already present on the upper
    # side; repeating them creates zero-area cap triangles and non-manifold STL
    # edges even though the signed volume still looks plausible.
    for x, _yu, yl in reversed(points[1:-1]):
        c = (x - 0.25) * chord
        tl = yl * chord
        airfoil.append((c * ct - tl * st, c * st + tl * ct))
    count = len(airfoil)
    circular = []
    radius = 0.5 * chord
    for index in range(count):
        angle = math.pi - 2.0 * math.pi * index / count
        circular.append(
            (radius * math.cos(angle), radius * math.sin(angle))
        )
    return [
        (
            circular[index][0] * root_blend
            + airfoil[index][0] * (1.0 - root_blend),
            circular[index][1] * root_blend
            + airfoil[index][1] * (1.0 - root_blend),
        )
        for index in range(count)
    ]


def blade_surface(
    *,
    rotor_radius: float = REFERENCE_RADIUS,
    rotor_x: float = 0.0,
    hub_z: float = 0.0,
    angle: float = 0.0,
    span_subdivisions: int = SPAN_SUBDIVISIONS,
    chord_samples: int = CHORD_SAMPLES,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_hub_radius: float = ROOT_HUB_R,
    trailing_edge_thickness: float = REFERENCE_TRAILING_EDGE_THICKNESS,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Return a closed blade surface using only vertex and face lists."""
    vertices, faces, _patches = blade_surface_with_patches(
        rotor_radius=rotor_radius,
        rotor_x=rotor_x,
        hub_z=hub_z,
        angle=angle,
        span_subdivisions=span_subdivisions,
        chord_samples=chord_samples,
        chord_scale=chord_scale,
        thickness_scale=thickness_scale,
        root_hub_radius=root_hub_radius,
        trailing_edge_thickness=trailing_edge_thickness,
    )
    return vertices, faces


def blade_surface_with_patches(
    *,
    rotor_radius: float = REFERENCE_RADIUS,
    rotor_x: float = 0.0,
    hub_z: float = 0.0,
    angle: float = 0.0,
    span_subdivisions: int = SPAN_SUBDIVISIONS,
    chord_samples: int = CHORD_SAMPLES,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_hub_radius: float = ROOT_HUB_R,
    trailing_edge_thickness: float = REFERENCE_TRAILING_EDGE_THICKNESS,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[str],
]:
    """Return one closed NREL blade in the global rotor coordinate system.

    ``x`` is the axial direction, while ``angle=0`` points radially along
    ``+z``.  The preview, STL export and blade CFD all use this function so a
    twist, station-radius or prebend change cannot diverge between them.
    """
    radial_sin, radial_cos = math.sin(angle), math.cos(angle)
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    patches: list[str] = []
    rings: list[int] = []
    ring_size = 0
    station_rows = smooth_sections(
        rotor_radius,
        subdivisions=span_subdivisions,
        chord_scale=chord_scale,
        thickness_scale=thickness_scale,
    )
    first_fraction = station_rows[0][0]
    last_fraction = station_rows[-1][0]
    for radius_fraction, chord, twist, thickness in station_rows:
        span_fraction = (radius_fraction - first_fraction) / (
            last_fraction - first_fraction
        )
        root_radius = float(root_hub_radius)
        radius = root_radius + (rotor_radius - root_radius) * span_fraction
        root_blend = root_blend_at_radius(
            radius,
            rotor_radius=rotor_radius,
        )
        loop = section_loop(
            chord,
            twist,
            thickness,
            n=chord_samples,
            root_blend=root_blend,
            trailing_edge_thickness=trailing_edge_thickness * (
                rotor_radius / REFERENCE_RADIUS
            ),
        )
        if ring_size and len(loop) != ring_size:
            raise ValueError("all blade sections must use the same loop size")
        ring_size = len(loop)
        rings.append(len(vertices))
        bend = prebend(radius_fraction, rotor_radius)
        for chordwise, thickwise in loop:
            vertices.append(
                (
                    rotor_x + bend + thickwise,
                    chordwise * radial_cos + radius * radial_sin,
                    -chordwise * radial_sin + radius * radial_cos + hub_z,
                )
            )
    for root, tip in zip(rings, rings[1:], strict=False):
        for index in range(ring_size):
            following = (index + 1) % ring_size
            a0, a1 = root + index, root + following
            b0, b1 = tip + index, tip + following
            faces.append((a0, a1, b1))
            faces.append((a0, b1, b0))
            if index < chord_samples:
                label = "suction"
            elif index == chord_samples:
                label = "trailing_edge"
            else:
                label = "pressure"
            patches.extend((label, label))
    root, tip = rings[0], rings[-1]
    for index in range(1, ring_size - 1):
        faces.append((root, root + index, root + index + 1))
        patches.append("root")
        faces.append((tip, tip + index + 1, tip + index))
        patches.append("tip")
    oriented = _oriented_blade_faces(vertices, faces)
    if len(patches) != len(oriented):
        raise ValueError("blade patch labels do not match the face list")
    return vertices, oriented, patches


def hub_surface(
    *,
    rotor_x: float = 0.0,
    hub_z: float = 0.0,
    radius: float = HUB_RADIUS,
    half_length: float = 1.8,
    segments: int = 32,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Closed cylindrical hub with its axis along the rotor ``x`` axis."""
    if radius <= 0.0 or half_length <= 0.0 or segments < 8:
        raise ValueError("hub dimensions and segment count must be positive")
    x0, x1 = rotor_x - half_length, rotor_x + half_length
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for x in (x0, x1):
        for index in range(segments):
            theta = 2.0 * math.pi * index / segments
            vertices.append(
                (x, radius * math.cos(theta), hub_z + radius * math.sin(theta))
            )
    left_center = len(vertices)
    vertices.append((x0, 0.0, hub_z))
    right_center = len(vertices)
    vertices.append((x1, 0.0, hub_z))
    for index in range(segments):
        following = (index + 1) % segments
        faces.append((index, following, segments + following))
        faces.append((index, segments + following, segments + index))
        faces.append((left_center, following, index))
        faces.append((right_center, segments + index, segments + following))
    return vertices, faces


def case_revision() -> str:
    """Hash the physical blade sources used to identify a cached CFD result."""
    digest = hashlib.sha1()
    for name in ("blade_geometry.py", "blade_case.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()[:16]
