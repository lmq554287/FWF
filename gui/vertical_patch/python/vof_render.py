"""Render a wave/rotor snapshot without ParaView.

``foamToVTK`` gives a legacy unstructured grid; the slice at the symmetry
plane is binned into a smooth axial-velocity map and the free surface is drawn
from the top.  Pillow and numpy are already requirements of the application.
"""

from __future__ import annotations

import math
import re
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .openfoam_adapter import run_openfoam_command
from .blade_geometry import ROOT_HUB_R, smooth_sections

_FONTS: dict[int, ImageFont.ImageFont] = {}
_CJK: bool | None = None
_FONT_PATH: Path | None = None


def _cjk_font_path() -> Path | None:
    global _FONT_PATH
    if _FONT_PATH is not None:
        return _FONT_PATH
    for name in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhl.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/droid/DroidSansFallback.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    ):
        candidate = Path(name)
        if candidate.is_file():
            _FONT_PATH = candidate
            return candidate
    return None


def _font(size: int = 16) -> ImageFont.ImageFont:
    """A CJK-capable font, or Pillow's default when the machine has none."""
    global _CJK
    if size not in _FONTS:
        found = None
        font_path = _cjk_font_path()
        if font_path is not None:
            try:
                found = ImageFont.truetype(str(font_path), size)
            except OSError:
                found = None
        _FONTS[size] = found or ImageFont.load_default()
        _CJK = found is not None
    return _FONTS[size]


def _t(zh: str, en: str) -> str:
    _font()
    # The T420 image stack is configured for English labels to avoid missing
    # CJK glyphs in headless matplotlib and Pillow rendering.
    return en


def _mesh_cells(case: Path) -> int:
    """Cell count from polyMesh/owner: the VTK count is after polyhedral splitting."""
    owner = case / "constant" / "polyMesh" / "owner"
    try:
        head = owner.read_bytes()[:4096].decode("latin-1")
    except OSError:
        return 0
    match = re.search(r"nCells:(\d+)", head)
    return int(match.group(1)) if match else 0


def _read_block(handle, count: int) -> np.ndarray:
    """Read ``count`` numbers from an open text stream, one line at a time.

    Streaming keeps the peak at roughly the size of the accumulated string
    instead of materialising the whole 350 MB file plus a list of its lines.
    """
    chunks: list[str] = []
    total = 0
    while total < count:
        line = handle.readline()
        if not line:
            break
        text = line.strip()
        if not text:
            continue
        chunks.append(text)
        total += text.count(" ") + 1
    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.fromstring(" ".join(chunks), sep=" ", dtype=np.float64)[:count]


def _next_line(handle) -> str | None:
    while True:
        line = handle.readline()
        if not line:
            return None
        text = line.strip()
        if text:
            return text


def _parse_vtk(path: Path) -> dict:
    points = None
    cells = None
    counts = None
    scalars: dict[str, np.ndarray] = {}
    vectors: dict[str, np.ndarray] = {}
    region = "cell"
    with open(path, "r", errors="ignore") as handle:
        for line in handle:
            tok = line.split()
            if not tok:
                continue
            key = tok[0].upper()
            if key == "POINTS":
                n = int(tok[1])
                points = _read_block(handle, 3 * n).reshape(n, 3)
            elif key == "CELLS":
                n_cells = int(tok[1])
                size = int(tok[2])
                flat = _read_block(handle, size).astype(np.int64)
                cells = np.zeros((n_cells, 8), dtype=np.int64)
                counts = np.zeros(n_cells, dtype=np.int64)
                pos = 0
                for index in range(n_cells):
                    count = int(flat[pos])
                    cells[index, :count] = flat[pos + 1:pos + 1 + count]
                    counts[index] = count
                    pos += 1 + count
            elif key in ("POINT_DATA", "CELL_DATA"):
                region = "point" if key == "POINT_DATA" else "cell"
            elif key == "FIELD":
                n_fields = int(tok[2])
                for _ in range(n_fields):
                    head = _next_line(handle)
                    if head is None:
                        break
                    parts = head.split()
                    if len(parts) < 3:
                        break
                    name, ncomp, ntuples = parts[0], int(parts[1]), int(parts[2])
                    arr = _read_block(handle, ncomp * ntuples).reshape(ntuples, ncomp)
                    if region == "cell":
                        if ncomp == 1:
                            scalars[name] = arr[:, 0]
                        else:
                            vectors[name] = arr
                if region == "cell" and scalars:
                    # The POINT_DATA block repeats the same fields; the plots
                    # never read it, so stop here instead of parsing another
                    # 40 % of the file.
                    break
    return {"points": points, "cells": cells, "counts": counts,
            "scalars": scalars, "vectors": vectors}


def _parse_polydata(path: Path) -> dict:
    """Read point coordinates and point fields from a legacy VTK POLYDATA."""
    points = None
    polygons: list[np.ndarray] = []
    point_scalars: dict[str, np.ndarray] = {}
    point_vectors: dict[str, np.ndarray] = {}
    region = "cell"
    with open(path, "r", errors="ignore") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens:
                continue
            key = tokens[0].upper()
            if key == "POINTS":
                count = int(tokens[1])
                points = _read_block(handle, 3 * count).reshape(count, 3)
            elif key == "POLYGONS":
                count = int(tokens[1])
                flat = _read_block(handle, int(tokens[2])).astype(np.int64)
                position = 0
                for _ in range(count):
                    size = int(flat[position])
                    polygons.append(flat[position + 1:position + 1 + size])
                    position += size + 1
            elif key in ("POINT_DATA", "CELL_DATA"):
                region = "point" if key == "POINT_DATA" else "cell"
            elif key == "FIELD":
                fields = int(tokens[2])
                for _ in range(fields):
                    header = _next_line(handle)
                    if header is None:
                        break
                    parts = header.split()
                    if len(parts) < 3:
                        break
                    name, components, count = (
                        parts[0],
                        int(parts[1]),
                        int(parts[2]),
                    )
                    values = _read_block(handle, components * count)
                    if region != "point":
                        continue
                    if components == 1:
                        point_scalars[name] = values
                    else:
                        point_vectors[name] = values.reshape(count, components)
    return {
        "points": points,
        "polygons": polygons,
        "scalars": point_scalars,
        "vectors": point_vectors,
    }


_RAMP = np.array(
    [
        (0.06, 0.09, 0.28),
        (0.13, 0.30, 0.72),
        (0.10, 0.62, 0.86),
        (0.15, 0.78, 0.55),
        (0.75, 0.85, 0.20),
        (0.98, 0.62, 0.10),
        (0.86, 0.16, 0.10),
    ]
)


def _colormap(v, vmin, vmax):
    """Interpolated turbo-like ramp; smooth, monotonic in lightness."""
    t = np.clip((np.asarray(v) - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    pos = t * (len(_RAMP) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(_RAMP) - 1)
    f = (pos - lo)[..., None]
    rgb = _RAMP[lo] * (1 - f) + _RAMP[hi] * f
    return (rgb * 255).astype(np.uint8)


def _blur(field: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Mask-aware separable Gaussian: smooths the field, never the holes."""
    if sigma <= 0.25:
        return field
    radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    def conv(a: np.ndarray) -> np.ndarray:
        def one(m: np.ndarray) -> np.ndarray:
            # np.convolve(..., "same") grows short rows to len(kernel); slice
            # the full convolution instead so the grid shape never changes.
            full = np.convolve(m, kernel, mode="full")
            start = (len(kernel) - 1) // 2
            return full[start:start + len(m)]

        out = np.apply_along_axis(one, 0, a)
        return np.apply_along_axis(one, 1, out)

    num = conv(np.where(mask, field, 0.0))
    den = conv(mask.astype(float))
    with np.errstate(all="ignore"):
        out = num / den
    out[den < 1e-6] = np.nan
    return out


def _fill(field: np.ndarray, mask: np.ndarray, rounds: int = 14) -> np.ndarray:
    """Grow values into empty bins so the picture has no black pinholes."""
    field = np.where(mask, field, np.nan)
    for _ in range(rounds):
        if np.isfinite(field).all():
            break
        acc = np.zeros_like(field)
        cnt = np.zeros_like(field)
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(field, dz, 0), dx, 1)
                ok = np.isfinite(shifted)
                acc[ok] += shifted[ok]
                cnt[ok] += 1
        hole = ~np.isfinite(field) & (cnt > 0)
        field[hole] = acc[hole] / cnt[hole]
    return field


def _contours(field, mask, levels, width, height):
    """Marching-squares segments in image coordinates."""
    nz, nx = field.shape
    segs = []
    for level in levels:
        for j in range(nz - 1):
            for i in range(nx - 1):
                vals = (field[j, i], field[j, i + 1], field[j + 1, i + 1], field[j + 1, i])
                if any(not np.isfinite(v) for v in vals):
                    continue
                bits = [v >= level for v in vals]
                if all(bits) or not any(bits):
                    continue
                corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                pts = []
                for k in range(4):
                    a, b = vals[k], vals[(k + 1) % 4]
                    if (a >= level) != (b >= level):
                        t = (level - a) / (b - a) if b != a else 0.5
                        (x0, y0), (x1, y1) = corners[k], corners[(k + 1) % 4]
                        pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                if len(pts) >= 2:
                    p0, p1 = pts[0], pts[1]
                    segs.append(
                        (
                            p0[0] / (nx - 1) * (width - 1),
                            p0[1] / (nz - 1) * (height - 1),
                            p1[0] / (nx - 1) * (width - 1),
                            p1[1] / (nz - 1) * (height - 1),
                        )
                    )
    return segs


def _binned(x, z, values, extent, step, vmin, vmax, size, sigma: float = 0.65):
    """Bin cell centres onto a grid, then smooth before upscaling.

    The old version upscaled the raw bins with bilinear interpolation, which
    kept the cell pattern as square blocks.  Now the binned field is filled,
    smoothed with a mask-aware Gaussian (one cell wide) and only then resized,
    so the iso-lines follow the physics instead of the mesh.
    """
    nx = int((extent[1] - extent[0]) / step) + 1
    nz = int((extent[3] - extent[2]) / step) + 1
    ix = np.clip(((x - extent[0]) / step).astype(int), 0, nx - 1)
    iz = np.clip(((z - extent[2]) / step).astype(int), 0, nz - 1)
    s = np.zeros((nz, nx))
    c = np.zeros((nz, nx))
    np.add.at(s, (iz, ix), values)
    np.add.at(c, (iz, ix), 1)
    with np.errstate(all="ignore"):
        mean = s / c
    mask = c > 0
    mean = _fill(mean, mask)
    mean = _blur(mean, np.isfinite(mean), sigma=sigma)
    # Row 0 of an image is the top: flip so that z increases upwards.
    mean = mean[::-1]
    body = np.zeros((nz, nx, 3), dtype=np.uint8)
    body[:, :] = (12, 16, 24)
    ok = np.isfinite(mean)
    body[ok] = _colormap(mean[ok], vmin, vmax)
    img = Image.fromarray(body).resize(size, Image.BICUBIC)
    d = ImageDraw.Draw(img)
    levels = np.linspace(vmin + 0.08 * (vmax - vmin), vmax - 0.08 * (vmax - vmin), 8)
    for x0, y0, x1, y1 in _contours(mean, ok, levels, *size):
        d.line([x0, y0, x1, y1], fill=(15, 18, 26), width=1)
    return img


def render_blade_pressure(
    case: str | Path,
    time: str,
    out: Path,
    *,
    wind: float = 11.4,
    rpm: float = 12.0,
    rotor_radius: float = 63.0,
    hub_z: float = 90.0,
    chord_scale: float = 1.0,
    thickness_scale: float = 1.0,
    root_hub_radius: float = ROOT_HUB_R,
) -> dict[str, float | str]:
    """Plot surface pressure on the three blades from OpenFOAM patch VTK."""
    case = Path(case).resolve()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    excluded = (
        "inletWater inletAir outletWater outletAir sideWalls bottom "
        "atmosphere floating tower nacelle hub"
    )
    result = run_openfoam_command(
        case,
        [
            "foamToVTK",
            "-time",
            str(time),
            "-ascii",
            "-noInternal",
            "-excludePatches",
            f"({excluded})",
            "-fields",
            "(p U)",
        ],
        timeout=1800,
    )
    if result.get("returncode") != 0:
        raise RuntimeError(
            "blade pressure VTK failed:\n"
            + str(result.get("stdout_tail") or result.get("stderr_tail") or "")
        )
    candidates = sorted(
        (case / "VTK" / "blades").glob("blades_*.vtk"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("foamToVTK did not write a blades patch")
    data = _parse_polydata(candidates[0])
    points = data["points"]
    pressure = data["scalars"].get("p")
    velocity = data["vectors"].get("U")
    if points is None or pressure is None:
        raise RuntimeError("blades patch VTK has no point pressure field")

    sections = smooth_sections(
        rotor_radius,
        chord_scale=chord_scale,
        thickness_scale=thickness_scale,
    )
    first_fraction = sections[0][0]
    last_fraction = sections[-1][0]
    table_radius = np.array(
        [
            float(root_hub_radius)
            + (rotor_radius - float(root_hub_radius))
            * (row[0] - first_fraction)
            / (last_fraction - first_fraction)
            for row in sections
        ],
        dtype=float,
    )
    table_chord = np.array([row[1] for row in sections], dtype=float)
    table_twist = np.array([row[2] for row in sections], dtype=float)

    y = points[:, 1]
    z = points[:, 2] - hub_z
    radius = np.hypot(y, z)
    pressure_ref = float(np.median(pressure))
    wind_head = max(0.5 * float(wind) ** 2, 1e-9)
    omega = float(rpm) * 2.0 * math.pi / 60.0
    rotor_speed = omega * radius
    if velocity is not None and np.asarray(velocity).shape == (len(points), 3):
        sampled_speed = np.linalg.norm(np.asarray(velocity, dtype=float), axis=1)
    else:
        sampled_speed = rotor_speed
    local_speed = np.sqrt(
        np.maximum(sampled_speed, rotor_speed) ** 2 + float(wind) ** 2
    )
    local_head = np.maximum(0.5 * local_speed**2, 1e-9)
    cp_wind = (pressure - pressure_ref) / wind_head
    cp = (pressure - pressure_ref) / local_head
    blade_panels: list[dict[str, np.ndarray | int]] = []
    for blade_index in range(3):
        rotor_angle = 2.0 * math.pi * blade_index / 3.0
        sin_a, cos_a = math.sin(rotor_angle), math.cos(rotor_angle)
        tangential = y * cos_a - z * sin_a
        radial = y * sin_a + z * cos_a
        span = (radius - root_hub_radius) / max(
            rotor_radius - root_hub_radius,
            1e-9,
        )
        station_radius = root_hub_radius + (
            rotor_radius - root_hub_radius
        ) * np.clip(span, 0.0, 1.0)
        chord = np.interp(radius, table_radius, table_chord)
        twist = np.radians(np.interp(radius, table_radius, table_twist))
        d_radial = radial - station_radius
        local_chord = (
            tangential * np.cos(twist) + d_radial * np.sin(twist)
        )
        local_thickness = (
            -tangential * np.sin(twist) + d_radial * np.cos(twist)
        )
        chord_fraction = local_chord / np.maximum(chord, 1e-9) + 0.25
        angular = np.abs(
            np.angle(np.exp(1j * (np.arctan2(y, z) - rotor_angle)))
        )
        select = (
            (span >= 0.0)
            & (span <= 1.0)
            & (chord_fraction >= 0.0)
            & (chord_fraction <= 1.0)
            & (angular < np.radians(42.0))
        )
        blade_panels.append(
            {
                "index": blade_index + 1,
                "span": span[select],
                "chord": chord_fraction[select],
                "cp": cp[select],
                "upper": (local_thickness >= 0.0)[select],
            }
        )

    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        font_path = _cjk_font_path()
        if font_path is not None:
            from matplotlib import font_manager

            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(
                fname=str(font_path)
            ).get_name()
            matplotlib.rcParams["font.sans-serif"] = [
                font_name,
                "DejaVu Sans",
            ]
        else:
            matplotlib.rcParams["font.sans-serif"] = [
                "Microsoft YaHei",
                "SimHei",
                "DejaVu Sans",
            ]
        matplotlib.rcParams["axes.unicode_minus"] = False
        selected_cp = np.concatenate(
            [np.asarray(panel["cp"], dtype=float) for panel in blade_panels]
        )
        limit = float(np.nanpercentile(np.abs(selected_cp), 98)) if len(
            selected_cp
        ) else 1.0
        limit = max(limit, 0.05)
        fig = Figure(figsize=(12, 9), dpi=180, facecolor="#07111b")
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(3, 2, sharex=True, sharey=True)
        for row, panel in enumerate(blade_panels):
            for col, (side_name, side_mask) in enumerate(
                (
                    ("pressure side", ~np.asarray(panel["upper"])),
                    ("suction side", np.asarray(panel["upper"])),
                )
            ):
                ax = axes[row, col]
                ax.set_facecolor("#0b1723")
                scatter = ax.scatter(
                    np.asarray(panel["chord"])[side_mask],
                    np.asarray(panel["span"])[side_mask],
                    c=np.asarray(panel["cp"])[side_mask],
                    cmap="coolwarm",
                    vmin=-limit,
                    vmax=limit,
                    s=7,
                    linewidths=0,
                )
                ax.set_title(
                    f"Blade {panel['index']} · {side_name}",
                    color="#e7eef7",
                    fontsize=10,
                    loc="left",
                )
                ax.grid(color="#314253", alpha=0.25, linewidth=0.5)
                ax.tick_params(colors="#8fa1b6", labelsize=8)
                for spine in ax.spines.values():
                    spine.set_color("#314253")
        axes[-1, 0].set_xlabel("Chord position x/c", color="#8fa1b6")
        axes[-1, 1].set_xlabel("Chord position x/c", color="#8fa1b6")
        axes[0, 0].set_ylabel("Span r/R", color="#8fa1b6")
        cbar = fig.colorbar(scatter, ax=axes, shrink=0.72, pad=0.03)
        cbar.set_label("Relative pressure coefficient Cp", color="#e7eef7")
        cbar.ax.tick_params(colors="#8fa1b6")
        fig.suptitle("Blade Surface Pressure · Root to Tip", color="#e7eef7", fontsize=16)
        target = out / "vof_pressure.png"
        canvas.print_figure(target, facecolor=fig.get_facecolor())
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(f"blade pressure plot failed: {error}") from error
    leading_edge: list[float] = []
    trailing_edge: list[float] = []
    for panel in blade_panels:
        chord = np.asarray(panel["chord"], dtype=float)
        cp_values = np.asarray(panel["cp"], dtype=float)
        if np.any(chord <= 0.10):
            leading_edge.extend(cp_values[chord <= 0.10].tolist())
        if np.any(chord >= 0.90):
            trailing_edge.extend(cp_values[chord >= 0.90].tolist())
    return {
        "pressure_image": str(target),
        "cp_min": round(float(np.nanmin(selected_cp)), 4),
        "cp_max": round(float(np.nanmax(selected_cp)), 4),
        "cp_wind_min": round(float(np.nanmin(cp_wind)), 4),
        "cp_wind_max": round(float(np.nanmax(cp_wind)), 4),
        "cp_normalization": "local_relative_speed",
        "cp_leading_edge_mean": (
            round(float(np.nanmean(leading_edge)), 4)
            if leading_edge
            else 0.0
        ),
        "cp_trailing_edge_mean": (
            round(float(np.nanmean(trailing_edge)), 4)
            if trailing_edge
            else 0.0
        ),
    }


def render(
    case: str | Path,
    time: str,
    out: str | Path,
) -> dict[str, str | float]:
    """Write wake/surface/overview PNGs and return their paths."""
    case = Path(case).resolve()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (case / str(time)).is_dir():
        raise RuntimeError(
            f"case has no result directory for t={time}; a parallel run that "
            "failed to reconstruct must not be rendered as a valid result"
        )
    try:
        run_payload = json.loads(
            (case / "vof_input.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        run_payload = {}

    vtk_dir = case / "VTK"
    before = {p: p.stat().st_mtime_ns for p in vtk_dir.glob("*.vtk")} if vtk_dir.exists() else {}
    result = run_openfoam_command(case, ["foamToVTK", "-time", time, "-ascii"], timeout=1800)
    if result.get("returncode") != 0:
        raise RuntimeError("foamToVTK failed:\n" + (result.get("stdout_tail") or ""))
    files = [p for p in vtk_dir.glob("*.vtk") if before.get(p) != p.stat().st_mtime_ns]
    if not files:
        raise RuntimeError(f"no VTK written for t={time}")
    vtk = max(files, key=lambda p: p.stat().st_mtime_ns)

    data = _parse_vtk(vtk)
    pts = data["points"]
    cells = data["cells"]
    counts = data["counts"]
    mask = np.arange(8)[None, :] < counts[:, None]
    centres = (pts[cells] * mask[..., None]).sum(axis=1) / counts[:, None]
    U = data["vectors"]["U"]
    alpha = data["scalars"]["alpha.water"]
    ux = U[:, 0]
    P = np.where(mask[..., None], pts[cells], np.nan)
    with np.errstate(all="ignore"):
        xmin = np.nanmin(P[:, :, 0], axis=1)
        xmax = np.nanmax(P[:, :, 0], axis=1)
        ymin = np.nanmin(P[:, :, 1], axis=1)
        ymax = np.nanmax(P[:, :, 1], axis=1)
        zmin = np.nanmin(P[:, :, 2], axis=1)
        zmax = np.nanmax(P[:, :, 2], axis=1)

    # The rotor is at x=-0.13R, z=90 m for a 126 m rotor; the plot windows and
    # the velocity scale follow the actual field instead of a hard-coded 7-12
    # m/s band that clipped the whole recirculation to one dark-blue value.
    hub = float(run_payload.get("hub_height", 90.0))
    radius = float(run_payload.get("rotor_radius", 63.0))
    draft = float(run_payload.get("draft", 120.0))
    xr = -0.13 * radius
    slab = np.abs(centres[:, 1]) < 6.0
    wind = float(run_payload.get("wind", 11.4))
    # Physically anchored scale: 35 % of the freestream at the bottom (the
    # rotor core and the tower shadow saturate there) and 105 % at the top.
    # Percentile scaling was tried but a single near-zero cell in the tower
    # shadow dragged the whole map back to 0 m/s and flattened the wake.
    vmin = math.floor(0.35 * wind * 2) / 2
    vmax = math.ceil(1.05 * wind * 2) / 2
    if vmax - vmin < 1.0:
        vmax = vmin + 1.0
    ux_plot = np.clip(ux, vmin, vmax)

    def panel(extent, size, title, step, marks=()):
        pick = (
            slab
            & (centres[:, 0] > extent[0]) & (centres[:, 0] < extent[1])
            & (centres[:, 2] > extent[2]) & (centres[:, 2] < extent[3])
        )
        img = _binned(
            centres[pick, 0], centres[pick, 2], ux_plot[pick],
            extent, step, vmin, vmax, size,
        )
        d = ImageDraw.Draw(img)
        d.text((12, 8), title, fill=(232, 236, 244), font=_font(17))
        sx = size[0] / (extent[1] - extent[0])
        sz = size[1] / (extent[3] - extent[2])
        for mark in marks:
            if mark[0] == "v":
                _, x, z0, z1, label = mark
                px = (x - extent[0]) * sx
                d.line([(px, (extent[3] - z1) * sz), (px, (extent[3] - z0) * sz)],
                       fill=(238, 240, 246), width=2)
                d.text((px + 6, (extent[3] - z1) * sz + 4), label,
                       fill=(238, 240, 246), font=_font(13))
            else:
                _, z, label = mark
                py = (extent[3] - z) * sz
                d.line([(0, py), (size[0], py)], fill=(120, 200, 230), width=1)
                d.text((8, py + 2), label, fill=(150, 215, 240), font=_font(13))
        return img

    near = panel(
        (xr - 1.3 * radius, xr + 1.9 * radius, hub - 1.35 * radius, hub + 1.35 * radius),
        (1000, 780), _t("近场：平台 / 转子 / 自由液面", "near field"), 1.0,
        marks=[
            ("v", xr, hub - radius, hub + radius, _t("转子盘", "rotor")),
            ("h", 3.15, _t("水线", "waterline")),
        ],
    )
    # The convective distance is what the plot should show: at t=0.6 s the
    # wake has travelled 7 m, so a 6R window would be 98 % freestream.  The
    # window grows with the run until the 6R mesh limit.
    try:
        t_now = float(time)
    except ValueError:
        t_now = 0.0
    span = min(6.0 * radius, max(1.2 * radius, 2.4 * 11.4 * max(t_now, 0.0)))
    far = panel(
        (xr - 0.3 * radius, xr + span, hub - 1.5 * radius, hub + 1.5 * radius),
        (1240, 470),
        _t(
            f"尾流发展：转子下游 0 → {span / radius:.1f}R"
            f"（已对流 {11.4 * max(t_now, 0.0):.0f} m）",
            f"wake, 0..{span / radius:.1f}R",
        ),
        2.0,
    )

    wake = Image.new("RGB", (1240, 1290), (10, 13, 20))
    wake.paste(near, (120, 62))
    wake.paste(far, (0, 800))
    d = ImageDraw.Draw(wake)
    d.text(
        (20, 16),
        _t(f"尾流轴向速度 Ux [m/s] · t = {time} s · y = 0 切片",
           f"axial velocity Ux [m/s], t = {time} s, y = 0"),
        fill=(238, 241, 248), font=_font(19),
    )
    d.text(
        (20, 38),
        _t("三叶片 MRF 风轮 · 轮毂 z = 90 m · 等值线 8 级",
           "three-blade MRF rotor, hub z=90 m, 8 iso-levels"),
        fill=(150, 160, 176), font=_font(14),
    )
    # vertical colour bar
    for k in range(360):
        value = vmax - (vmax - vmin) * k / 359
        d.line([(16, 90 + k), (36, 90 + k)],
               fill=tuple(int(c) for c in _colormap(np.array([value]), vmin, vmax)[0]))
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        value = vmin + (vmax - vmin) * frac
        y = 90 + (1 - frac) * 360
        d.line([(36, y), (46, y)], fill=(220, 224, 232))
        d.text((50, y - 6), f"{value:.0f}", fill=(220, 224, 232), font=_font(14))
    near_path = out / "vof_near.png"
    near.save(near_path)
    wake_path = out / "vof_wake.png"
    wake.save(wake_path)

    # Free surface as a phase map on the centreline.  Deriving a scalar eta
    # from cell centres is ambiguous (the alpha-0.5 crossing sits anywhere in a
    # 0.15-0.6 m layer), so the plot shows alpha itself: red = water, blue =
    # air, with the interface at the iso-line.  That is exactly the field the
    # solver transports, no post-hoc reconstruction.
    surf_extent = (-150.0, 230.0, -4.5, 4.5)
    surface = _binned(
        centres[slab, 0], centres[slab, 2], alpha[slab],
        surf_extent, 3.0, 0.0, 1.0, (1200, 420),
    )
    sd = ImageDraw.Draw(surface)
    sd.text((14, 8), _t("自由液面：水相体积分数 α（红=水，蓝=空气）· y ≈ 0",
                        "alpha.water on y=0"), fill=(232, 236, 244), font=_font(17))
    for x_mark, name in ((xr, "rotor"), (0.0, "platform")):
        px = (x_mark - surf_extent[0]) / (surf_extent[1] - surf_extent[0]) * 1199
        sd.line([(px, 40), (px, 419)], fill=(240, 240, 246), width=1)
        sd.text((px + 4, 44), name, fill=(240, 240, 246), font=_font(13))
    surface_path = out / "vof_surface.png"
    surface.save(surface_path)

    overview = wake.copy()
    overview_path = out / "vof_overview.png"
    overview.save(overview_path)

    # --- mesh picture: cells coloured by their own size -------------------
    size_m = np.maximum(xmax - xmin, zmax - zmin)
    sl = np.abs(centres[:, 1]) < 3.0

    def mesh_panel(extent, px, title):
        pick = (sl & (centres[:, 0] > extent[0]) & (centres[:, 0] < extent[1])
                & (centres[:, 2] > extent[2]) & (centres[:, 2] < extent[3]))
        # Beyond ~120k visible cells the per-cell rectangles stop adding
        # information (a 1.75 m cell is 3 px wide) and cost tens of seconds.
        # Fall back to a binned cell-size map, which is the same colour scale.
        if int(pick.sum()) > 120_000:
            img = _binned(
                centres[pick, 0], centres[pick, 2], np.log10(size_m[pick]),
                extent, max(1.0, (extent[1] - extent[0]) / 420.0),
                np.log10(0.2), np.log10(12.0), px,
            )
            ImageDraw.Draw(img).text(
                (10, 8), title, fill=(230, 236, 245), font=_font(15)
            )
            return img
        img = Image.new("RGB", px, (8, 10, 16))
        d = ImageDraw.Draw(img)
        sx = (px[0] - 1) / (extent[1] - extent[0])
        sz = (px[1] - 1) / (extent[3] - extent[2])
        t = np.clip((np.log10(np.maximum(size_m[pick], 0.2)) - np.log10(0.2))
                    / (np.log10(12.0) - np.log10(0.2)), 0, 1)
        cols = _colormap(t, 0.0, 1.0)
        for a, b, c, e, col in zip(xmin[pick], xmax[pick], zmin[pick],
                                   zmax[pick], cols, strict=True):
            x0 = (a - extent[0]) * sx
            x1 = (b - extent[0]) * sx
            y0 = (extent[3] - e) * sz
            y1 = (extent[3] - c) * sz
            if x1 - x0 > 2.5 or y1 - y0 > 2.5:
                d.rectangle([x0, y0, x1, y1], fill=tuple(col),
                            outline=(10, 14, 20))
        d.text((10, 8), title, fill=(230, 236, 245), font=_font(15))
        return img

    def median_size(region, extent) -> float:
        if not region.any():
            return float("nan")
        return float(np.median(extent[region]))

    dz_surface = median_size(
        sl & (np.abs(centres[:, 2] - 3.0) < 4.0) & (np.abs(centres[:, 0]) < 60),
        zmax - zmin,
    )
    dy_wake = median_size(
        sl & (centres[:, 0] > 20) & (centres[:, 0] < 120)
        & (np.abs(centres[:, 2] - 90) < 40),
        ymax - ymin,
    )
    full = mesh_panel(
        (
            -2.06 * radius,
            6.03 * radius,
            -1.2 * draft,
            hub + 1.67 * radius,
        ),
        (1100, 620),
        _t("全域 y=0 切片：颜色 = 单元尺寸（蓝细红粗）", "cell size, y=0 slice"),
    )
    close = mesh_panel(
        (-0.71 * radius, 0.71 * radius, -25.0, 35.0),
        (820, 620),
        _t("平台水线放大：自由液面附近加密", "waterline detail"),
    )
    mesh_canvas = Image.new("RGB", (1100 + 820 + 8, 660), (8, 10, 16))
    mesh_canvas.paste(full, (0, 30))
    mesh_canvas.paste(close, (1108, 30))
    md = ImageDraw.Draw(mesh_canvas)
    try:
        bg = float(
            json.loads((case / "mesh_report.json").read_text(encoding="utf-8")).get(
                "background", 10.0
            )
        )
    except (OSError, ValueError, TypeError):
        bg = 10.0
    md.text(
        (10, 8),
        _t(
            f"{_mesh_cells(case) or len(cells):,} 单元 · 水线中位垂向 {dz_surface:.2f} m · "
            f"近尾流横向 {dy_wake:.2f} m · 背景 {bg:g} m",
            f"{_mesh_cells(case) or len(cells):,} cells, waterline dz {dz_surface:.2f} m, "
            f"wake dy {dy_wake:.2f} m, bg {bg:g} m",
        ),
        fill=(200, 210, 225), font=_font(15),
    )
    mesh_path = out / "vof_mesh.png"
    mesh_canvas.save(mesh_path)

    pressure: dict[str, str | float] = {}
    try:
        pressure = render_blade_pressure(
            case,
            str(time),
            out,
            wind=wind,
            rpm=float(run_payload.get("rpm", 12.0)),
            rotor_radius=radius,
            hub_z=hub,
            chord_scale=float(run_payload.get("blade_chord_scale", 1.0)),
            thickness_scale=float(
                run_payload.get("blade_thickness_scale", 1.0)
            ),
            root_hub_radius=float(
                run_payload.get(
                    "blade_root_radius",
                    max(0.75, float(run_payload.get("hub_radius", 1.8)) - 0.3),
                )
            ),
        )
    except Exception as error:  # noqa: BLE001
        pressure = {"pressure_error": str(error)}

    def probe(z0: float, x0: float = 10.0) -> float:
        pick = ((np.abs(centres[:, 1]) < 6)
                & (np.abs(centres[:, 2] - z0) < 6)
                & (np.abs(centres[:, 0] - x0) < 6))
        return float(ux[pick].mean()) if pick.any() else 0.0

    return {
        "image": str(overview_path),
        "wake_image": str(wake_path),
        "surface_image": str(surface_path),
        "mesh_image": str(mesh_path),
        "wake_ux": round(probe(120.0), 3),
        "tower_ux": round(probe(60.0), 3),
        **pressure,
    }
