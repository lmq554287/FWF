"""Fast, anti-aliased software renderer for the embedded wind turbine view."""

from __future__ import annotations

import math
import time
import tkinter as tk
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

from .geometry import MeshPart, SceneLine, Vec3


BG_TOP = (5, 12, 21)
BG_HORIZON = (22, 53, 72)
TEXT = "#e7eef7"
MUTED = "#8fa1b6"
STATIC_SUPERSAMPLE = 2.0
DRAG_SUPERSAMPLE = 1.25
MAX_RENDER_PIXELS = 6_000_000
MAX_PAINTER_TRIANGLE_PIXELS = 24.0
MAX_TRIANGLE_SUBDIVISIONS = 128


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    if len(value) != 6:
        return (47, 131, 199)
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def _hex(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(color[0]))),
        max(0, min(255, int(color[1]))),
        max(0, min(255, int(color[2]))),
    )


def _mix(color_a: str, color_b: str, amount: float) -> str:
    left, right = _rgb(color_a), _rgb(color_b)
    amount = max(0.0, min(1.0, amount))
    return _hex(
        tuple(
            int(a * (1.0 - amount) + b * amount)
            for a, b in zip(left, right, strict=True)
        )
    )


def _shade(color: str, factor: float) -> str:
    return _hex(tuple(value * max(0.25, min(1.7, factor)) for value in _rgb(color)))


def _normal(points: list[Vec3]) -> Vec3:
    ax = points[1][0] - points[0][0]
    ay = points[1][1] - points[0][1]
    az = points[1][2] - points[0][2]
    bx = points[2][0] - points[0][0]
    by = points[2][1] - points[0][1]
    bz = points[2][2] - points[0][2]
    nx, ny, nz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length <= 1e-12:
        return (0.0, 0.0, 1.0)
    return (nx / length, ny / length, nz / length)


def _signed_volume(part: MeshPart) -> float:
    total = 0.0
    for face in part.faces:
        a, b, c = (part.vertices[index] for index in face)
        total += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
    return total / 6.0


def _outward_winding(part: MeshPart) -> MeshPart:
    if _signed_volume(part) >= 0.0:
        return part
    return MeshPart(
        part.name,
        part.color,
        part.vertices,
        [(face[0], face[2], face[1]) for face in part.faces],
        part.edges,
        part.visible,
    )


def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    points = sorted(set(points))
    if len(points) <= 2:
        return points

    def cross(
        origin: tuple[float, float],
        left: tuple[float, float],
        right: tuple[float, float],
    ) -> float:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _subdivide_screen_triangle(
    points: np.ndarray,
    depths: np.ndarray,
    mean_depth: float | None = None,
) -> list[tuple[list[tuple[float, float]], float]]:
    """Split a large screen triangle into locally sortable depth fragments.

    Painter's algorithm is exact for non-intersecting small triangles but a
    deck-sized triangle can have a centroid far behind a column cap that it
    actually occludes.  Barycentric subdivision bounds that error to roughly
    24 render pixels without changing the surface geometry.
    """
    screen = np.asarray(points, dtype=float)
    vertex_depths = np.asarray(depths, dtype=float)
    edge_a = screen[1] - screen[0]
    edge_b = screen[2] - screen[0]
    area = 0.5 * abs(
        float(edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0])
    )
    if area <= MAX_PAINTER_TRIANGLE_PIXELS:
        return [
            (
                [(float(x), float(y)) for x, y in screen],
                (
                    float(mean_depth)
                    if mean_depth is not None
                    else float(vertex_depths.mean())
                ),
            )
        ]

    divisions = min(
        MAX_TRIANGLE_SUBDIVISIONS,
        max(
            2,
            int(math.ceil(math.sqrt(area / MAX_PAINTER_TRIANGLE_PIXELS))),
        ),
    )
    vertices: dict[tuple[int, int], tuple[np.ndarray, float]] = {}

    def vertex(i: int, j: int) -> tuple[np.ndarray, float]:
        key = (i, j)
        cached = vertices.get(key)
        if cached is not None:
            return cached
        t = i / divisions
        u = j / divisions
        weights = np.asarray((1.0 - t - u, t, u), dtype=float)
        result = (weights @ screen, float(weights @ vertex_depths))
        vertices[key] = result
        return result

    fragments = []
    for i in range(divisions):
        for j in range(divisions - i):
            a, depth_a = vertex(i, j)
            b, depth_b = vertex(i + 1, j)
            c, depth_c = vertex(i, j + 1)
            fragments.append(
                (
                    _expand_triangle(
                        [
                            (float(a[0]), float(a[1])),
                            (float(b[0]), float(b[1])),
                            (float(c[0]), float(c[1])),
                        ],
                        1.0,
                    ),
                    (depth_a + depth_b + depth_c) / 3.0,
                )
            )
            if i + j + 1 < divisions:
                d, depth_d = vertex(i + 1, j + 1)
                fragments.append(
                    (
                        _expand_triangle(
                            [
                                (float(b[0]), float(b[1])),
                                (float(d[0]), float(d[1])),
                                (float(c[0]), float(c[1])),
                            ],
                            1.0,
                        ),
                        (depth_b + depth_d + depth_c) / 3.0,
                    )
                )
    return fragments


def _expand_triangle(
    points: list[tuple[float, float]],
    pixels: float,
) -> list[tuple[float, float]]:
    """Overlap adjacent painter fragments slightly to close raster cracks."""
    centre_x = sum(point[0] for point in points) / len(points)
    centre_y = sum(point[1] for point in points) / len(points)
    expanded = []
    for x, y in points:
        dx, dy = x - centre_x, y - centre_y
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            expanded.append((x, y))
            continue
        factor = (length + pixels) / length
        expanded.append((centre_x + dx * factor, centre_y + dy * factor))
    return expanded


class MeshView(tk.Canvas):
    """Image-backed 3D view with cached static geometry and anti-aliasing."""

    def __init__(self, master, **kwargs):
        super().__init__(
            master,
            bg="#050b12",
            highlightthickness=0,
            cursor="fleur",
            **kwargs,
        )
        self.parts: list[MeshPart] = []
        self.lines: list[SceneLine] = []
        self.scene_info: dict[str, str] = {}
        self.yaw = -1.08
        self.elevation = 0.22
        self.zoom = 1.34
        self.sea_mode = "laminar"
        self._drag_origin: tuple[int, int] | None = None
        self._dragging = False
        self._render_job: str | None = None
        self._wave_job: str | None = None
        self._wave_phase = 0.0
        self._last_wave_frame = 0.0
        self._last_full_draw = 0.0
        self._last_render_ms = 0.0
        self._scene_cache: dict | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._last_image: Image.Image | None = None
        self._background_cache: dict[tuple[int, int], Image.Image] = {}
        self._font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
        self._model_revision = 0
        self._stars = self._make_stars()
        self.bind("<Configure>", lambda _event: self._invalidate_and_schedule())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", self._reset_view)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Button-4>", lambda _event: self._zoom_by(1.12))
        self.bind("<Button-5>", lambda _event: self._zoom_by(1.0 / 1.12))
        self._wave_job = self.after(350, self._wave_tick)

    @staticmethod
    def _make_stars() -> list[tuple[float, float, float]]:
        state = 0x5EED1234
        stars = []
        for _ in range(90):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            x = (state & 0xFFFF) / 65535.0
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            y = (state & 0xFFFF) / 65535.0 * 0.48
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            alpha = 0.18 + 0.62 * (state & 0xFF) / 255.0
            stars.append((x, y, alpha))
        return stars

    def _font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (size, bold)
        if key not in self._font_cache:
            name = "msyhbd.ttc" if bold else "msyh.ttc"
            try:
                self._font_cache[key] = ImageFont.truetype(
                    f"C:/Windows/Fonts/{name}", size
                )
            except OSError:
                self._font_cache[key] = ImageFont.load_default()
        return self._font_cache[key]

    def _invalidate_and_schedule(self) -> None:
        self._scene_cache = None
        self._schedule()

    def _wave_tick(self) -> None:
        if not self.winfo_exists():
            return
        speed = (
            0.26
            if self.sea_mode in ("turbulent", "vof", "vertical_real")
            else 0.15
        )
        self._wave_phase = (self._wave_phase + speed) % (2.0 * math.pi)
        now = time.perf_counter()
        adaptive_interval = self._animation_interval(
            self.sea_mode,
            self._last_render_ms,
        )
        if now - self._last_wave_frame >= adaptive_interval:
            self._last_wave_frame = now
            self._schedule()
        self._wave_job = self.after(100, self._wave_tick)

    @staticmethod
    def _animation_interval(sea_mode: str, last_render_ms: float) -> float:
        base = (
            0.24
            if sea_mode in ("turbulent", "vof", "vertical_real")
            else 0.32
        )
        return min(1.0, max(base, max(0.0, last_render_ms) / 1000.0 * 2.5))

    def set_sea_state(self, mode: str) -> None:
        if mode == self.sea_mode:
            return
        self.sea_mode = mode
        self._scene_cache = None
        self._schedule()

    def set_model(
        self,
        parts: Iterable[MeshPart],
        lines: Iterable[SceneLine],
        scene_info: dict[str, str] | None = None,
    ) -> None:
        self.parts = [
            _outward_winding(part) for part in parts if part.visible
        ]
        self.lines = list(lines)
        if scene_info is not None:
            self.scene_info = dict(scene_info)
        self._model_revision += 1
        self._scene_cache = None
        self._schedule()

    def _schedule(self) -> None:
        if self._render_job is not None:
            return
        fps = 30 if self._dragging else 10
        interval = 1.0 / fps
        elapsed = time.perf_counter() - self._last_full_draw
        delay = max(1, int(max(0.0, interval - elapsed) * 1000))
        self._render_job = self.after(delay, self._draw)

    def _press(self, event) -> None:
        self._drag_origin = (event.x, event.y)
        self._dragging = True
        self.focus_set()

    def _drag(self, event) -> None:
        if self._drag_origin is None:
            return
        last_x, last_y = self._drag_origin
        self.yaw += (event.x - last_x) * 0.012
        self.elevation += (event.y - last_y) * 0.010
        self.elevation = max(-1.15, min(1.15, self.elevation))
        self._drag_origin = (event.x, event.y)
        self._scene_cache = None
        self._schedule()

    def _release(self, _event) -> None:
        self._drag_origin = None
        self._dragging = False
        self._invalidate_and_schedule()

    def _wheel(self, event) -> None:
        self._zoom_by(1.10 if event.delta > 0 else 1.0 / 1.10)

    def _zoom_by(self, factor: float) -> None:
        self.zoom = max(0.45, min(4.0, self.zoom * factor))
        self._invalidate_and_schedule()

    def _reset_view(self, _event=None) -> None:
        self.yaw = -1.08
        self.elevation = 0.22
        self.zoom = 1.34
        self._invalidate_and_schedule()

    def destroy(self) -> None:
        for attribute in ("_render_job", "_wave_job"):
            job = getattr(self, attribute, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(self, attribute, None)
        self._scene_cache = None
        self._photo = None
        self._last_image = None
        super().destroy()

    def _transform(
        self, points: list[Vec3], center: Vec3
    ) -> list[tuple[float, float, float]]:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        ce, se = math.cos(self.elevation), math.sin(self.elevation)
        result = []
        for x, y, z in points:
            x -= center[0]
            y -= center[1]
            z -= center[2]
            x1 = cy * x - sy * y
            y1 = sy * x + cy * y
            y2 = ce * y1 - se * z
            z2 = se * y1 + ce * z
            result.append((x1, y2, z2))
        return result

    def _scene_key(self, width: int, height: int, low_lod: bool) -> tuple:
        return (
            self._model_revision,
            width,
            height,
            round(self.yaw, 5),
            round(self.elevation, 5),
            round(self.zoom, 5),
            self.sea_mode,
            low_lod,
            tuple(sorted(self.scene_info.items())),
        )

    @staticmethod
    def _render_quality(width: int, height: int, low_lod: bool) -> float:
        if low_lod:
            return DRAG_SUPERSAMPLE
        pixels = max(1, int(width) * int(height))
        budget_scale = math.sqrt(MAX_RENDER_PIXELS / pixels)
        return max(1.35, min(STATIC_SUPERSAMPLE, budget_scale))

    @staticmethod
    def _finalize_image(
        image: Image.Image,
        width: int,
        height: int,
        low_lod: bool,
        sharpen: bool | None = None,
    ) -> Image.Image:
        if (image.width, image.height) != (width, height):
            image = image.resize(
                (width, height),
                Image.Resampling.LANCZOS,
            )
        if sharpen is None:
            sharpen = not low_lod
        if sharpen:
            image = image.filter(
                ImageFilter.UnsharpMask(
                    radius=1.0,
                    percent=42,
                    threshold=3,
                )
            )
        return image

    def _build_scene(
        self,
        width: int,
        height: int,
        render_scale: float,
        low_lod: bool,
    ) -> dict:
        if not self.parts and not self.lines:
            return {}
        rw, rh = int(width * render_scale), int(height * render_scale)
        all_points = (
            [point for part in self.parts for point in part.vertices]
            if self.parts
            else [point for line in self.lines for point in line.points]
        )
        minimum = tuple(min(point[i] for point in all_points) for i in range(3))
        maximum = tuple(max(point[i] for point in all_points) for i in range(3))
        center = tuple((minimum[i] + maximum[i]) * 0.5 for i in range(3))
        transformed_parts = [
            (part, self._transform(part.vertices, center)) for part in self.parts
        ]
        transformed_lines = [
            (line, self._transform(line.points, center)) for line in self.lines
        ]
        framing_lines = (
            [
                (line, points)
                for line, points in transformed_lines
                if line.name not in ("wave", "waterline")
            ]
            if self.parts
            else transformed_lines
        )
        projected = [
            point for _part, points in transformed_parts for point in points
        ] + [
            point for _line, points in framing_lines for point in points
        ]
        min_x = min(point[0] for point in projected)
        max_x = max(point[0] for point in projected)
        min_y = min(point[2] for point in projected)
        max_y = max(point[2] for point in projected)
        span_x, span_y = max(max_x - min_x, 1e-6), max(max_y - min_y, 1e-6)
        depths = [point[1] for point in projected]
        depth_centre = (min(depths) + max(depths)) * 0.5
        depth_radius = max((max(depths) - min(depths)) * 0.5, 1e-6)
        camera = 7.4 * depth_radius
        scale = min(rw / span_x, rh / span_y)
        cx = rw * 0.5 - (min_x + max_x) * 0.5 * scale
        cy = rh * 0.52 + (min_y + max_y) * 0.5 * scale

        def screen(point: tuple[float, float, float]) -> tuple[float, float]:
            distance = max(camera + point[1] - depth_centre, camera * 0.35)
            factor = camera / distance
            return cx + point[0] * scale * factor, cy - point[2] * scale * factor

        framed = [
            screen(point)
            for _part, points in transformed_parts
            for point in points
        ] + [
            screen(point)
            for _line, points in framing_lines
            for point in points
        ]
        fx0, fx1 = min(p[0] for p in framed), max(p[0] for p in framed)
        fy0, fy1 = min(p[1] for p in framed), max(p[1] for p in framed)
        correction = min(
            rw * 0.76 / max(fx1 - fx0, 1e-6),
            rh * 0.76 / max(fy1 - fy0, 1e-6),
        )
        applied = correction * self.zoom
        scale *= applied
        cx = rw * 0.5 + (cx - (fx0 + fx1) * 0.5) * applied
        cy = rh * 0.52 + (cy - (fy0 + fy1) * 0.5) * applied

        background_cache = getattr(self, "_background_cache", None)
        if background_cache is None:
            background_cache = {}
            self._background_cache = background_cache
        background = background_cache.get((rw, rh))
        if background is None:
            background = Image.new("RGB", (rw, rh), BG_TOP)
            draw_bg = ImageDraw.Draw(background)
            for y in range(rh):
                amount = (y / max(1, rh - 1)) ** 1.45
                color = tuple(
                    int(a + (b - a) * amount)
                    for a, b in zip(BG_TOP, BG_HORIZON, strict=True)
                )
                draw_bg.line((0, y, rw, y), fill=color)
            for x, y, alpha in self._stars:
                px, py = x * rw, y * rh
                color = int(125 + 110 * alpha)
                draw_bg.point(
                    (px, py),
                    fill=(color, color, min(255, color + 18)),
                )
            background_cache.clear()
            background_cache[(rw, rh)] = background

        overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        line_scale = max(1, int(round(render_scale)))

        for line, points in transformed_lines:
            if line.name == "wave":
                continue
            coords = [screen(point) for point in points]
            if len(coords) >= 2:
                width_px = max(1, int(round(line.width * render_scale)))
                if line.dash:
                    draw.line(coords, fill=_rgb(line.color), width=width_px)
                else:
                    draw.line(coords, fill=_rgb(line.color), width=width_px)

        faces = []
        key_light = (-0.38, -0.52, 0.77)
        fill_light = (0.68, 0.30, -0.61)
        if low_lod:
            for part, points in transformed_parts:
                world = np.asarray(points, dtype=float)
                if world.size == 0:
                    continue
                # The drag view is a silhouette preview. Sampling a bounded
                # number of vertices keeps pointer tracking smooth while the
                # release frame restores the exact high-quality mesh.
                stride = max(1, len(world) // 180)
                sample = world[::stride]
                distances = np.maximum(
                    camera + sample[:, 1] - depth_centre,
                    camera * 0.35,
                )
                factors = camera / distances
                projected_part = list(
                    zip(
                        (
                            cx + sample[:, 0] * scale * factors
                        ).tolist(),
                        (
                            cy - sample[:, 2] * scale * factors
                        ).tolist(),
                        strict=True,
                    )
                )
                hull = _convex_hull(projected_part)
                if len(hull) < 3:
                    continue
                depth = float(world[:, 1].mean())
                faces.append(
                    (
                        depth,
                        hull,
                        _rgb(_shade(part.color, 0.92)),
                        True,
                    )
                )
        else:
            for part, points in transformed_parts:
                faces_array = np.asarray(part.faces, dtype=np.intp)
                if faces_array.size == 0:
                    continue
                world = np.asarray(points, dtype=float)[faces_array]
                edge1 = world[:, 1] - world[:, 0]
                edge2 = world[:, 2] - world[:, 0]
                normals = np.cross(edge1, edge2)
                lengths = np.linalg.norm(normals, axis=1)
                lengths[lengths <= 1e-12] = 1.0
                normals /= lengths[:, None]
                visible = (
                    (normals[:, 1] < 0.0)
                    & (
                        world[:, :, 1].min(axis=1)
                        + camera
                        - depth_centre
                        >= camera * 0.35
                    )
                )
                if not visible.any():
                    continue
                normals = normals[visible]
                world = world[visible]
                key = np.maximum(0.0, normals @ np.asarray(key_light))
                fill = np.maximum(0.0, normals @ np.asarray(fill_light))
                brightness = 0.42 + 0.58 * key + 0.20 * fill
                highlight = key**10
                base = np.asarray(_rgb(part.color), dtype=float)
                colors = (
                    base[None, :] * brightness[:, None]
                    + 255.0 * 0.24 * highlight[:, None]
                )
                source = np.asarray(part.vertices, dtype=float)[
                    faces_array[visible], 2
                ].mean(axis=1)
                if not part.name.startswith(("blade", "hub")):
                    amount = np.where(
                        source < 0.0,
                        np.minimum(0.72, -source / 24.0 + 0.28),
                        0.0,
                    )
                    deep = np.asarray(_rgb("#0a5268"), dtype=float)
                    colors = colors * (1.0 - amount[:, None]) + deep * amount[:, None]
                depth = world[:, :, 1].mean(axis=1)
                colors = np.clip(colors, 0, 255).astype(np.uint8)
                distances = np.maximum(
                    camera + world[:, :, 1] - depth_centre,
                    camera * 0.35,
                )
                factors = camera / distances
                screen_x = cx + world[:, :, 0] * scale * factors
                screen_y = cy - world[:, :, 2] * scale * factors
                triangle_area = 0.5 * np.abs(
                    (screen_x[:, 1] - screen_x[:, 0])
                    * (screen_y[:, 2] - screen_y[:, 0])
                    - (screen_y[:, 1] - screen_y[:, 0])
                    * (screen_x[:, 2] - screen_x[:, 0])
                )
                for index in range(len(depth)):
                    color = tuple(int(channel) for channel in colors[index])
                    if (
                        triangle_area[index]
                        <= MAX_PAINTER_TRIANGLE_PIXELS
                    ):
                        points = [
                            (
                                float(screen_x[index, vertex]),
                                float(screen_y[index, vertex]),
                            )
                            for vertex in range(3)
                        ]
                        faces.append(
                            (
                                float(depth[index]),
                                points,
                                color,
                                part.edges,
                            )
                        )
                        continue
                    polygon = np.stack(
                        (screen_x[index], screen_y[index]),
                        axis=1,
                    )
                    fragments = _subdivide_screen_triangle(
                        polygon,
                        world[index, :, 1],
                        float(depth[index]),
                    )
                    for fragment, fragment_depth in fragments:
                        faces.append(
                            (
                                fragment_depth,
                                fragment,
                                color,
                                part.edges and len(fragments) == 1,
                            )
                        )

        faces.sort(key=lambda item: item[0], reverse=True)
        for _depth, points, color, edges in faces:
            draw.polygon(points, fill=color)
            if edges:
                edge = tuple(max(0, channel - 34) for channel in color)
                draw.line(points + [points[0]], fill=edge, width=line_scale)

        hint_font = self._font(max(9, int(8 * render_scale)))
        info_title_font = self._font(max(11, int(11 * render_scale)), bold=True)
        info_font = self._font(max(10, int(9 * render_scale)))
        if self.scene_info:
            title = self.scene_info.get("title", "")
            details = self.scene_info.get("details", "")
            panel_w = min(
                rw - 28 * render_scale,
                max(
                    draw.textlength(title, font=info_title_font),
                    draw.textlength(details, font=info_font),
                )
                + 30 * render_scale,
            )
            panel_h = 52 * render_scale
            draw.rounded_rectangle(
                (
                    14 * render_scale,
                    12 * render_scale,
                    14 * render_scale + panel_w,
                    12 * render_scale + panel_h,
                ),
                radius=7 * render_scale,
                fill=(7, 18, 28, 210),
                outline=(53, 91, 116, 205),
                width=max(1, line_scale),
            )
            draw.rectangle(
                (
                    14 * render_scale,
                    17 * render_scale,
                    17 * render_scale,
                    59 * render_scale,
                ),
                fill=_rgb("#ffbf69"),
            )
            draw.text(
                (26 * render_scale, 18 * render_scale),
                title,
                font=info_title_font,
                fill=_rgb("#eef7ff"),
            )
            draw.text(
                (26 * render_scale, 38 * render_scale),
                details,
                font=info_font,
                fill=_rgb("#8fb5ca"),
            )
        vertical_axis = self.sea_mode in (
            "vertical_teaching",
            "vertical_real",
        )
        draw.text(
            (16 * render_scale, rh - 46 * render_scale),
            "拖动旋转 · 滚轮缩放 · 双击复位",
            font=hint_font,
            fill=_rgb("#7e93a9"),
        )
        draw.text(
            (16 * render_scale, rh - 26 * render_scale),
            (
                "垂直轴界面 · H 型转子与海面已接入 · 求解器就绪"
                if vertical_axis
                else "虚线：水线 / 系泊   蓝圈：风轮扫掠面"
            ),
            font=hint_font,
            fill=_rgb("#7890a6"),
        )
        label = (
            "海况 · 波浪耦合 · 湍流碎浪"
            if self.sea_mode == "vof"
            else "垂直轴 · 教学演示 · 规则波面"
            if self.sea_mode == "vertical_teaching"
            else "垂直轴 · 真实工况 · 不规则波面"
            if self.sea_mode == "vertical_real"
            else "静止水面 · 单相教学"
            if self.sea_mode == "laminar"
            else "海况 · 湍流碎浪"
            if self.sea_mode == "turbulent"
            else "海况 · 规则涌浪"
        )
        label_box = draw.textbbox((0, 0), label, font=hint_font)
        draw.rounded_rectangle(
            (
                rw - 24 * render_scale - (label_box[2] - label_box[0]),
                10 * render_scale,
                rw - 12 * render_scale,
                16 * render_scale + (label_box[3] - label_box[1]),
            ),
            radius=5 * render_scale,
            fill=(8, 21, 31, 185),
        )
        draw.text(
            (
                rw - 18 * render_scale - (label_box[2] - label_box[0]),
                13 * render_scale,
            ),
            label,
            font=hint_font,
            fill=_rgb("#8cc5e4"),
        )
        if scale > 0:
            bar_world = 10.0 ** math.floor(math.log10(max(span_x, 1.0) / 4.0))
            bar_pixels = max(18.0, min(120.0 * render_scale, bar_world * scale))
            x0, y0 = rw - bar_pixels - 28 * render_scale, rh - 31 * render_scale
            draw.line((x0, y0, x0 + bar_pixels, y0), fill=_rgb(TEXT), width=line_scale)
            draw.text(
                (x0 + bar_pixels / 2, y0 - 14 * render_scale),
                f"{bar_world:g} m",
                anchor="mm",
                font=hint_font,
                fill=_rgb(MUTED),
            )
        water_points = [
            point
            for line in self.lines
            if line.name in ("waterline", "wave")
            for point in line.points
        ]
        sea = None
        if water_points:
            sea = {
                "x0": min(point[0] for point in water_points),
                "x1": max(point[0] for point in water_points),
                "y0": min(point[1] for point in water_points),
                "y1": max(point[1] for point in water_points),
                "center": center,
                "camera": camera,
                "depth_centre": depth_centre,
                "scale": scale,
                "cx": cx,
                "cy": cy,
                "render_scale": render_scale,
            }
        return {
            "background": background,
            "overlay": overlay,
            "sea": sea,
            "photowidth": rw,
            "photoheight": rh,
        }

    @staticmethod
    def _screen_for_sea(point, sea):
        distance = max(
            sea["camera"] + point[1] - sea["depth_centre"],
            sea["camera"] * 0.35,
        )
        factor = sea["camera"] / distance
        return (
            sea["cx"] + point[0] * sea["scale"] * factor,
            sea["cy"] - point[2] * sea["scale"] * factor,
        )

    def _draw_water(
        self,
        image: Image.Image,
        sea: dict,
        phase: float | None = None,
        *,
        animated: bool = False,
    ) -> None:
        draw = ImageDraw.Draw(image)
        center = sea["center"]
        x0, x1, y0, y1 = sea["x0"], sea["x1"], sea["y0"], sea["y1"]
        corners = [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]
        projected = self._transform(corners, center)
        coords = [self._screen_for_sea(point, sea) for point in projected]
        draw.polygon(coords, fill=_rgb("#082535"))

        span_x, span_y = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        turbulent = self.sea_mode in (
            "turbulent",
            "vof",
            "vertical_real",
        )
        teaching_vertical = self.sea_mode == "vertical_teaching"
        chop = 1.18 if self.sea_mode == "vof" else 1.0
        if self.sea_mode == "laminar":
            amplitude = 0.0
        elif teaching_vertical:
            amplitude = max(0.45, span_x * 0.0042)
        else:
            amplitude = (
                max(0.8, span_x * (0.012 if turbulent else 0.007))
                * chop
            )
        kx = 2.0 * math.pi / max(10.0, span_x * (0.15 if turbulent else 0.24))
        ky = 2.0 * math.pi / max(10.0, span_y * (0.20 if turbulent else 0.32))
        phase = self._wave_phase if phase is None else phase

        def height(x: float, y: float) -> float:
            value = amplitude * math.sin(kx * x + phase)
            value += amplitude * 0.56 * math.sin(ky * y - 0.75 * phase + 0.7)
            if turbulent or teaching_vertical:
                value += amplitude * 0.28 * math.sin(
                    2.3 * kx * x + 1.7 * ky * y - 1.6 * phase
                )
            if teaching_vertical:
                value += amplitude * 0.16 * math.sin(
                    0.62 * kx * x - 0.43 * ky * y + 1.15 * phase
                )
                value += amplitude * 0.12 * math.sin(
                    1.37 * kx * x + 0.83 * ky * y + 2.05
                )
                value += amplitude * 0.08 * math.sin(
                    -0.71 * kx * x + 1.91 * ky * y - 0.55 * phase
                )
            return value

        render_scale = float(sea["render_scale"])
        ultra_surface = render_scale >= 1.8
        fine_surface = render_scale >= 1.2
        if animated:
            nx, ny = (
                (44, 30)
                if turbulent
                else (58, 40)
                if teaching_vertical
                else (36, 24)
            )
        elif turbulent:
            nx, ny = (
                (96, 64)
                if ultra_surface
                else (60, 40)
                if fine_surface
                else (26, 17)
            )
        else:
            nx, ny = (
                (72, 48)
                if ultra_surface
                else (48, 30)
                if fine_surface
                else (22, 15)
            )
        xs = [x0 + span_x * col / nx for col in range(nx + 1)]
        ys = [y0 + span_y * row / ny for row in range(ny + 1)]
        heights = [[height(x, y) for x in xs] for y in ys]
        flat = [
            (xs[col], ys[row], heights[row][col])
            for row in range(ny + 1)
            for col in range(nx + 1)
        ]
        transformed = self._transform(flat, center)
        stride = nx + 1
        grid = [
            transformed[row * stride:(row + 1) * stride]
            for row in range(ny + 1)
        ]
        screen = [
            [self._screen_for_sea(point, sea) for point in row] for row in grid
        ]
        cells = []
        for row in range(ny):
            for col in range(nx):
                depth = sum(
                    grid[rr][cc][1]
                    for rr, cc in (
                        (row, col),
                        (row, col + 1),
                        (row + 1, col + 1),
                        (row + 1, col),
                    )
                ) * 0.25
                cells.append((depth, row, col))
        cells.sort(key=lambda item: -item[0])
        dx, dy = span_x / nx, span_y / ny
        for _depth, row, col in cells:
            h00 = heights[row][col]
            h10 = heights[row][col + 1]
            h01 = heights[row + 1][col]
            h11 = heights[row + 1][col + 1]
            hmean = (h00 + h10 + h01 + h11) * 0.25
            sx = (h10 + h11 - h00 - h01) / (2.0 * dx)
            sy = (h01 + h11 - h00 - h10) / (2.0 * dy)
            norm = math.sqrt(sx * sx + sy * sy + 1.0)
            light = max(0.0, (-0.45 * sx - 0.55 * sy + 0.72) / norm)
            level = (
                0.5
                if amplitude <= 1e-12
                else (hmean / max(amplitude, 1e-9) + 1.0) * 0.5
            )
            if teaching_vertical:
                color = _mix("#0b3548", "#4a9fb6", level)
            elif turbulent:
                color = _mix("#06202e", "#2ba6c4", level)
            else:
                color = _mix("#082536", "#2aa3c7", level)
            color = _shade(
                color,
                (0.88 + 0.18 * light)
                if teaching_vertical
                else (0.80 + 0.28 * light),
            )
            points = (
                screen[row][col],
                screen[row][col + 1],
                screen[row + 1][col + 1],
                screen[row + 1][col],
            )
            draw.polygon(points, fill=_rgb(color))

    def _draw(self) -> None:
        draw_started = time.perf_counter()
        self._render_job = None
        self._last_full_draw = time.perf_counter()
        width = max(80, self.winfo_width())
        height = max(80, self.winfo_height())
        if not self.parts and not self.lines:
            self.delete("all")
            self.create_text(
                width / 2,
                height / 2,
                text="参数化模型尚未生成",
                fill=MUTED,
                font=("Microsoft YaHei UI", 12),
            )
            return
        low_lod = self._dragging
        key = self._scene_key(width, height, low_lod)
        if self._scene_cache is None or self._scene_cache.get("key") != key:
            quality = self._render_quality(width, height, low_lod)
            scene = self._build_scene(width, height, quality, low_lod)
            self._scene_cache = {"key": key, **scene}
        scene = self._scene_cache
        if not scene:
            return
        frame_count = 8 if scene["sea"] is not None else 1
        frame_index = (
            int(self._wave_phase / (2.0 * math.pi) * frame_count)
            % frame_count
        )
        photos = scene.setdefault("photos", {})
        self._photo = photos.get(frame_index)
        if self._photo is None:
            animated = scene["sea"] is not None and frame_index != 0
            if animated:
                background_small = scene.get("background_small")
                if background_small is None:
                    background_small = scene["background"].resize(
                        (width, height),
                        Image.Resampling.LANCZOS,
                    )
                    scene["background_small"] = background_small
                image = background_small.convert("RGBA")
            else:
                image = scene["background"].copy()
            if scene["sea"] is not None:
                water = Image.new(
                    "RGBA",
                    (scene["photowidth"], scene["photoheight"]),
                    (0, 0, 0, 0),
                )
                self._draw_water(
                    water,
                    scene["sea"],
                    2.0 * math.pi * frame_index / frame_count,
                    animated=animated,
                )
                if animated:
                    water = water.resize(
                        (width, height),
                        Image.Resampling.BILINEAR,
                    )
                image = Image.alpha_composite(image.convert("RGBA"), water)
            if animated:
                overlay = scene.get("overlay_small")
                if overlay is None:
                    overlay = scene["overlay"].resize(
                        (width, height),
                        Image.Resampling.LANCZOS,
                    )
                    scene["overlay_small"] = overlay
            else:
                overlay = scene["overlay"]
            image = Image.alpha_composite(image.convert("RGBA"), overlay)
            image = self._finalize_image(
                image,
                width,
                height,
                low_lod,
                sharpen=not low_lod and not animated,
            )
            self._last_image = image
            self._photo = ImageTk.PhotoImage(
                image.convert("RGB"),
                master=self,
            )
            photos[frame_index] = self._photo
        self.delete("all")
        self.create_image(0, 0, image=self._photo, anchor="nw")
        self._last_render_ms = (
            time.perf_counter() - draw_started
        ) * 1000.0

