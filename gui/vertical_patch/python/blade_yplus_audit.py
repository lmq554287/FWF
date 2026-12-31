"""Audit blade-wall y+ and pressure statistics from an OpenFOAM patch VTK.

This tool is read-only.  It expects a legacy POLYDATA patch VTK containing
``yPlus``, ``C``, ``p``, and ``U`` on cells, plus ``p``, ``U``,
``yPlus``, and ``C`` on points.  The case used by the y+ audit is generated
with:

    foamToVTK -time 2 -ascii -noInternal \
        -excludePatches '(inletWater inletAir outletWater outletAir \
        sideWalls bottom atmosphere floating hub tower nacelle)' \
        -fields '(yPlus C p U)'

The adjacent-cell distance is measured from each wall-face centre to its
centre ``C``.  Twice this distance is reported as a geometric first-cell
thickness estimate.  It is an estimate, not a substitute for reading every
layer's cell-to-cell spacing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _read_numbers(handle, count: int) -> np.ndarray:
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
        total += len(text.split())
    if not chunks:
        return np.zeros(0, dtype=float)
    return np.fromstring(" ".join(chunks), sep=" ", dtype=float)[:count]


def _next_nonempty(handle) -> str | None:
    while True:
        line = handle.readline()
        if not line:
            return None
        text = line.strip()
        if text:
            return text


def _parse_patch_vtk(path: Path) -> dict[str, object]:
    points = None
    polygons: list[np.ndarray] = []
    cell_fields: dict[str, np.ndarray] = {}
    point_fields: dict[str, np.ndarray] = {}
    region = "cell"
    with path.open("r", errors="ignore") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens:
                continue
            key = tokens[0].upper()
            if key == "POINTS":
                points = _read_numbers(handle, 3 * int(tokens[1])).reshape(-1, 3)
            elif key == "POLYGONS":
                flat = _read_numbers(handle, int(tokens[2])).astype(np.int64)
                pos = 0
                for _ in range(int(tokens[1])):
                    n = int(flat[pos])
                    polygons.append(flat[pos + 1:pos + 1 + n])
                    pos += n + 1
            elif key in ("CELL_DATA", "POINT_DATA"):
                region = "cell" if key == "CELL_DATA" else "point"
            elif key == "FIELD":
                fields = int(tokens[2])
                target = cell_fields if region == "cell" else point_fields
                for _ in range(fields):
                    header = _next_nonempty(handle)
                    if header is None:
                        break
                    parts = header.split()
                    if len(parts) < 3:
                        raise ValueError(f"Invalid VTK FIELD header: {header!r}")
                    name = parts[0]
                    n_components = int(parts[1])
                    n_tuples = int(parts[2])
                    values = _read_numbers(handle, n_components * n_tuples)
                    if n_components == 1:
                        target[name] = values
                    else:
                        target[name] = values.reshape(n_tuples, n_components)
    if points is None or not polygons:
        raise ValueError(f"{path} does not contain POLYDATA points and polygons")
    return {
        "points": points,
        "polygons": polygons,
        "cell_fields": cell_fields,
        "point_fields": point_fields,
    }


def _face_geometry(
    points: np.ndarray, polygons: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centres = np.empty((len(polygons), 3), dtype=float)
    areas = np.empty(len(polygons), dtype=float)
    edge_aspect = np.empty(len(polygons), dtype=float)
    unique_edges: set[tuple[int, int]] = set()
    origin = np.zeros(3, dtype=float)
    for index, vertices in enumerate(polygons):
        xyz = points[vertices]
        centres[index] = xyz.mean(axis=0)
        edge_lengths = []
        cross_sum = origin.copy()
        for i in range(len(xyz)):
            cross_sum += np.cross(xyz[i], xyz[(i + 1) % len(xyz)])
            j = (i + 1) % len(xyz)
            edge_lengths.append(float(np.linalg.norm(xyz[j] - xyz[i])))
            unique_edges.add(tuple(sorted((int(vertices[i]), int(vertices[j])))))
        areas[index] = 0.5 * float(np.linalg.norm(cross_sum))
        edge_aspect[index] = max(edge_lengths) / max(min(edge_lengths), 1e-15)
    edge_array = np.array(
        [np.linalg.norm(points[j] - points[i]) for i, j in sorted(unique_edges)],
        dtype=float,
    )
    return centres, areas, edge_aspect, edge_array


def _statistics(values: np.ndarray, weights: np.ndarray | None = None) -> dict:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    result = {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        result["area_weighted_mean"] = float(np.average(values, weights=weights))
        cumulative = np.cumsum(weights[order])
        result["area_weighted_median"] = float(
            sorted_values[np.searchsorted(cumulative, 0.5 * cumulative[-1])]
        )
    return result


def _weighted_histogram(
    values: np.ndarray, weights: np.ndarray, bins: np.ndarray
) -> list[dict]:
    counts, _ = np.histogram(values, bins=bins)
    mass, _ = np.histogram(values, bins=bins, weights=weights)
    total_mass = float(mass.sum())
    result = []
    for index in range(len(bins) - 1):
        upper = "+inf" if math.isinf(bins[index + 1]) else f"{bins[index + 1]:g}"
        result.append(
            {
                "bin": f"[{bins[index]:g}, {upper})",
                "faces": int(counts[index]),
                "face_fraction": float(counts[index] / len(values)),
                "area_fraction": float(mass[index] / total_mass),
            }
        )
    return result


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _plot_histogram(rows: list[dict], output: Path, time_s: float) -> None:
    width, height = 1200, 720
    left, right, top, bottom = 110, 40, 95, 155
    plot_w = width - left - right
    plot_h = height - top - bottom
    image = Image.new("RGB", (width, height), "#f5f7fa")
    draw = ImageDraw.Draw(image)
    title_font, text_font, small_font = _font(28), _font(18), _font(14)
    draw.text((left, 28), "Blade-surface y+ histogram", fill="#172033", font=title_font)
    draw.text(
        (left, 62),
        f"Area-weighted distribution; independent recomputation at t = {time_s:g} s",
        fill="#53627a",
        font=text_font,
    )
    max_fraction = max(max(row["area_fraction"], row["face_fraction"]) for row in rows)
    scale = max(max_fraction, 1e-9)
    bar_w = plot_w / len(rows)
    for tick in np.linspace(0, 1, 6):
        y = top + plot_h - tick * plot_h
        draw.line((left, y, width - right, y), fill="#d7deea", width=1)
        draw.text(
            (18, y - 9),
            f"{tick * scale * 100:5.1f}%",
            fill="#53627a",
            font=small_font,
        )
    colours = ["#3976c6", "#2c9b9b", "#5ca34a", "#d79c25", "#d66b2f", "#b54842", "#8d4f8f"]
    for index, row in enumerate(rows):
        x0 = left + index * bar_w + 16
        x1 = left + (index + 1) * bar_w - 16
        area_h = row["area_fraction"] / scale * plot_h
        face_h = row["face_fraction"] / scale * plot_h
        draw.rectangle((x0, top + plot_h - area_h, x1, top + plot_h), fill=colours[index % len(colours)])
        face_x = (x0 + x1) / 2
        draw.line(
            (face_x, top + plot_h - face_h, face_x, top + plot_h),
            fill="#101827",
            width=3,
        )
        draw.text(
            (x0 + 5, top + plot_h - area_h - 25),
            f"{row['area_fraction'] * 100:.1f}%",
            fill="#172033",
            font=small_font,
        )
        label = row["bin"].replace(", ", "–").replace("[", "").replace(")", "")
        draw.text((x0, top + plot_h + 10), label, fill="#334155", font=small_font)
    draw.line((left, top + plot_h, width - right, top + plot_h), fill="#172033", width=2)
    draw.text((left, height - 42), "y+ bins", fill="#334155", font=text_font)
    draw.text((width - 340, height - 42), "bar: area    line: face count", fill="#334155", font=small_font)
    image.save(output)


def _span_curves(values: np.ndarray, span: np.ndarray, output: Path) -> list[dict]:
    edges = np.linspace(0.0, 1.0, 21)
    curves = []
    for i in range(len(edges) - 1):
        mask = (span >= edges[i]) & (
            span < edges[i + 1] if i < len(edges) - 2 else span <= edges[i + 1]
        )
        if not np.any(mask):
            continue
        sample = values[mask]
        curves.append(
            {
                "span_start": float(edges[i]),
                "span_end": float(edges[i + 1]),
                "faces": int(sample.size),
                "median": float(np.median(sample)),
                "p95": float(np.percentile(sample, 95)),
                "max": float(np.max(sample)),
            }
        )
    width, height = 1200, 720
    left, right, top, bottom = 100, 55, 95, 100
    plot_w = width - left - right
    plot_h = height - top - bottom
    image = Image.new("RGB", (width, height), "#f5f7fa")
    draw = ImageDraw.Draw(image)
    title_font, text_font, small_font = _font(28), _font(18), _font(14)
    draw.text((left, 28), "Blade y+ across the span", fill="#172033", font=title_font)
    draw.text(
        (left, 62),
        "Median and P95 per 5% span bin; r/R based on 1.8 m root and 63 m tip",
        fill="#53627a",
        font=text_font,
    )
    y_min, y_max = 1.0, 1.0e5
    log_min, log_max = math.log10(y_min), math.log10(y_max)

    def ypixel(value: float) -> float:
        clipped = min(max(value, y_min), y_max)
        ratio = (math.log10(clipped) - log_min) / (log_max - log_min)
        return top + plot_h * (1.0 - ratio)

    def xpixel(value: float) -> float:
        return left + plot_w * value

    for value in (1, 10, 30, 100, 300, 1000, 10000, 100000):
        y = ypixel(value)
        draw.line((left, y, width - right, y), fill="#d7deea", width=1)
        draw.text((18, y - 9), f"{value:g}", fill="#53627a", font=small_font)
    for boundary in (1 / 3, 2 / 3):
        x = xpixel(boundary)
        draw.line((x, top, x, top + plot_h), fill="#94a3b8", width=2)
    draw.line((left, ypixel(30), width - right, ypixel(30)), fill="#2c9b9b", width=2)
    draw.line((left, ypixel(300), width - right, ypixel(300)), fill="#d66b2f", width=2)
    draw.text((width - right - 180, ypixel(30) - 22), "y+ = 30", fill="#2c9b9b", font=small_font)
    draw.text((width - right - 180, ypixel(300) - 22), "y+ = 300", fill="#d66b2f", font=small_font)

    median_pts = [
        (xpixel(0.5 * (row["span_start"] + row["span_end"])), ypixel(row["median"]))
        for row in curves
    ]
    p95_pts = [
        (xpixel(0.5 * (row["span_start"] + row["span_end"])), ypixel(row["p95"]))
        for row in curves
    ]
    draw.line(p95_pts, fill="#c33c54", width=3)
    draw.line(median_pts, fill="#2166ac", width=4)
    for x, y in median_pts:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#2166ac")
    for x, y in p95_pts:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#c33c54")
    for label, pos in (("0", 0.0), ("1/3", 1 / 3), ("2/3", 2 / 3), ("1", 1.0)):
        draw.text((xpixel(pos) - 12, top + plot_h + 15), label, fill="#334155", font=small_font)
    draw.text((18, top + plot_h - 8), "y+", fill="#334155", font=text_font)
    draw.text((width - 210, height - 38), "median   P95", fill="#334155", font=small_font)
    draw.line((width - 270, height - 28, width - 230, height - 28), fill="#2166ac", width=4)
    draw.line((width - 160, height - 28, width - 120, height - 28), fill="#c33c54", width=3)
    image.save(output)
    return curves


def _plot_cp_diagnostics(
    cp_wind: np.ndarray,
    cp_local: np.ndarray,
    output: Path,
) -> dict:
    robust = {}
    for name, values in (("wind_normalised", cp_wind), ("local_speed_normalised", cp_local)):
        abs_values = np.abs(values)
        robust[name] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(np.median(values)),
            "p01": float(np.percentile(values, 1)),
            "p99": float(np.percentile(values, 99)),
            "abs_gt_5_faces": int(np.count_nonzero(abs_values > 5)),
            "abs_gt_10_faces": int(np.count_nonzero(abs_values > 10)),
            "abs_gt_20_faces": int(np.count_nonzero(abs_values > 20)),
        }
    width, height = 1200, 720
    left, right, top, bottom = 90, 45, 100, 145
    plot_w = width - left - right
    plot_h = height - top - bottom
    image = Image.new("RGB", (width, height), "#f5f7fa")
    draw = ImageDraw.Draw(image)
    title_font, text_font, small_font = _font(28), _font(18), _font(14)
    draw.text((left, 28), "Cp normalisation diagnostic", fill="#172033", font=title_font)
    draw.text(
        (left, 62),
        "UI node-pressure formula vs local wall-speed normalisation",
        fill="#53627a",
        font=text_font,
    )
    bins = np.array([0, 0.5, 1, 2, 5, 10, 20, 70, math.inf])
    hist_wind, _ = np.histogram(np.abs(cp_wind), bins)
    hist_local, _ = np.histogram(np.abs(cp_local), bins)
    max_count = max(hist_wind.max(), hist_local.max(), 1)
    group_w = plot_w / len(bins[:-1])
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:], strict=True)):
        x0 = left + i * group_w + 8
        x1 = left + (i + 1) * group_w - 8
        mid = (x0 + x1) / 2
        hw = (x1 - x0) * 0.40
        y_home = top + plot_h
        for colour, counts, shift in (
            ("#2f6db3", hist_wind, -hw / 2),
            ("#d16438", hist_local, hw / 2),
        ):
            bar_h = counts[i] / max_count * plot_h
            draw.rectangle((mid + shift - hw / 2, y_home - bar_h, mid + shift + hw / 2, y_home), fill=colour)
        upper = "∞" if math.isinf(hi) else f"{hi:g}"
        draw.text((x0, y_home + 12), f"{lo:g}–{upper}", fill="#334155", font=small_font)
    draw.line((left, top + plot_h, width - right, top + plot_h), fill="#172033", width=2)
    draw.text((left, height - 38), "|Cp| bins (surface-node count)", fill="#334155", font=text_font)
    draw.rectangle((width - 360, 30, width - 344, 46), fill="#2f6db3")
    draw.text((width - 336, 28), "wind q", fill="#172033", font=small_font)
    draw.rectangle((width - 260, 30, width - 244, 46), fill="#d16438")
    draw.text((width - 236, 28), "local speed q", fill="#172033", font=small_font)
    draw.text(
        (left, height - 70),
        f"wind-normalised range: {robust['wind_normalised']['min']:.2f} to "
        f"{robust['wind_normalised']['max']:.2f}; "
        f"local-normalised range: {robust['local_speed_normalised']['min']:.2f} to "
        f"{robust['local_speed_normalised']['max']:.2f}",
        fill="#53627a",
        font=small_font,
    )
    image.save(output)
    return robust


def summarize_for_job(report: dict) -> dict[str, float | str]:
    """Project a detailed audit into the small status contract consumed by UI."""
    yplus = report.get("yplus", {})
    overall = yplus.get("overall", {})
    zones = report.get("zones", {})
    valid_fraction = float(yplus.get("area_fraction_yplus_30_300", 0.0) or 0.0)
    median = float(overall.get("median", 0.0) or 0.0)
    p95 = float(overall.get("p95", 0.0) or 0.0)
    if valid_fraction >= 0.95 and 30.0 <= median <= 300.0 and p95 <= 500.0:
        verdict = "PASS"
    elif valid_fraction >= 0.50:
        verdict = "WARN"
    else:
        verdict = "FAIL"
    return {
        "yplus_audit_verdict": verdict,
        "yplus_median": median,
        "yplus_p95": p95,
        "yplus_area_fraction_valid": valid_fraction,
        "yplus_root_median": float(
            zones.get("root_0_33", {}).get("yplus", {}).get("median", 0.0) or 0.0
        ),
        "yplus_mid_median": float(
            zones.get("mid_33_67", {}).get("yplus", {}).get("median", 0.0) or 0.0
        ),
        "yplus_tip_median": float(
            zones.get("tip_67_100", {}).get("yplus", {}).get("median", 0.0) or 0.0
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_required(case: Path, command: list[str]) -> None:
    from .openfoam_adapter import run_openfoam_command

    result = run_openfoam_command(case, command, timeout=300)
    if result.get("returncode") != 0:
        detail = (
            result.get("stderr_tail")
            or result.get("stdout_tail")
            or "no diagnostic output"
        )
        raise RuntimeError(f"{command[0]} failed: {detail}")


def audit_completed_case(
    case: str | Path,
    *,
    time_s: float,
    run_key: str,
    wind_ms: float,
    rpm: float,
    rotor_radius_m: float,
    root_radius_m: float = 1.8,
    hub_x_m: float = -8.19,
    hub_z_m: float = 90.0,
) -> dict[str, str | float]:
    """Generate a fresh y+ field, detailed report and run-bound manifest."""
    case = Path(case).resolve()
    time_text = f"{float(time_s):g}"
    _run_required(
        case,
        [
            "foamPostProcess",
            "-solver",
            "incompressibleVoF",
            "-func",
            "yPlus",
            "-time",
            time_text,
        ],
    )
    _run_required(
        case,
        [
            "foamToVTK",
            "-time",
            time_text,
            "-ascii",
            "-noInternal",
            "-excludePatches",
            (
                "(inletWater inletAir outletWater outletAir sideWalls bottom "
                "atmosphere floating hub tower nacelle)"
            ),
            "-fields",
            "(yPlus C p U)",
        ],
    )
    candidates = sorted(
        (case / "VTK" / "blades").glob("blades_*.vtk"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("blade y+ audit did not produce a blade patch VTK")
    vtk = candidates[0]
    output = case / "blade_audit"
    main(
        [
            "--vtk",
            str(vtk),
            "--out",
            str(output),
            "--wind",
            str(float(wind_ms)),
            "--rpm",
            str(float(rpm)),
            "--rotor-radius",
            str(float(rotor_radius_m)),
            "--root-radius",
            str(float(root_radius_m)),
            "--hub-x",
            str(float(hub_x_m)),
            "--hub-z",
            str(float(hub_z_m)),
            "--time",
            time_text,
            "--mesh-report",
            str(case / "mesh_report.json"),
        ]
    )
    report_path = output / "blade_yplus_audit.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = summarize_for_job(report)
    artifacts = {
        path.name: {"path": str(path), "sha256": _sha256(path)}
        for path in (
            report_path,
            output / "blade_yplus_histogram.png",
            output / "blade_yplus_histogram.csv",
            output / "blade_yplus_span.png",
            output / "blade_cp_diagnostic.png",
            vtk,
        )
        if path.is_file()
    }
    inputs = {}
    for field_name in ("yPlus", "p", "U"):
        field_path = case / time_text / field_name
        if field_path.is_file():
            inputs[f"field.{field_name}"] = {
                "path": str(field_path),
                "sha256": _sha256(field_path),
            }
    mesh_report_path = case / "mesh_report.json"
    if mesh_report_path.is_file():
        inputs["mesh_report.json"] = {
            "path": str(mesh_report_path),
            "sha256": _sha256(mesh_report_path),
        }
    manifest = {
        "schema": 1,
        "run_key": str(run_key),
        "time_s": float(time_s),
        "generated_at_epoch": time.time(),
        "source_vtk": str(vtk),
        "artifacts": artifacts,
        "inputs": inputs,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        **summary,
        "yplus_audit_state": "complete",
        "yplus_audit_report": str(report_path),
        "yplus_audit_manifest": str(manifest_path),
        "yplus_histogram_image": str(output / "blade_yplus_histogram.png"),
        "yplus_span_image": str(output / "blade_yplus_span.png"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vtk", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--wind", type=float, default=11.4)
    parser.add_argument("--rpm", type=float, default=12.0)
    parser.add_argument("--rotor-radius", type=float, default=63.0)
    parser.add_argument("--root-radius", type=float, default=1.8)
    parser.add_argument("--hub-x", type=float, default=-8.19)
    parser.add_argument("--hub-z", type=float, default=90.0)
    parser.add_argument("--time", type=float, default=2.0)
    parser.add_argument("--mesh-report", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    mesh_report: dict = {}
    if args.mesh_report is not None and args.mesh_report.is_file():
        try:
            loaded_mesh_report = json.loads(
                args.mesh_report.read_text(encoding="utf-8")
            )
            if isinstance(loaded_mesh_report, dict):
                mesh_report = loaded_mesh_report
        except (OSError, ValueError):
            mesh_report = {}

    data = _parse_patch_vtk(args.vtk)
    points = np.asarray(data["points"])
    polygons = data["polygons"]
    cells = data["cell_fields"]
    point_fields = data["point_fields"]
    required_cells = ("yPlus", "C", "p", "U")
    required_points = ("yPlus", "C", "p", "U")
    missing = [name for name in required_cells if name not in cells]
    missing += [f"point.{name}" for name in required_points if name not in point_fields]
    if missing:
        raise ValueError(f"Missing VTK fields: {', '.join(missing)}")

    centres, areas, face_edge_aspect, edge_lengths = _face_geometry(points, polygons)
    c_cells = np.asarray(cells["C"])
    yplus = np.asarray(cells["yPlus"], dtype=float)
    pressure = np.asarray(cells["p"], dtype=float)
    velocity = np.asarray(cells["U"], dtype=float)
    d_wall = np.linalg.norm(c_cells - centres, axis=1)
    first_cell_estimate = 2.0 * d_wall

    radius = np.hypot(centres[:, 1], centres[:, 2] - args.hub_z)
    span = np.clip(
        (radius - args.root_radius) / (args.rotor_radius - args.root_radius),
        0.0,
        1.0,
    )
    zones = {
        "root_0_33": span < (1.0 / 3.0),
        "mid_33_67": (span >= (1.0 / 3.0)) & (span < (2.0 / 3.0)),
        "tip_67_100": span >= (2.0 / 3.0),
    }
    zone_stats = {}
    for name, mask in zones.items():
        zone_area = float(np.sum(areas[mask]))
        zone_yplus = yplus[mask]
        zone_stats[name] = {
            "span_definition": {
                "root_0_33": "0 <= normalised span < 1/3",
                "mid_33_67": "1/3 <= normalised span < 2/3",
                "tip_67_100": "2/3 <= normalised span <= 1",
            }[name],
            "yplus": _statistics(zone_yplus, areas[mask]),
            "area_fraction_yplus_30_300": float(
                np.sum(areas[mask][(zone_yplus >= 30.0) & (zone_yplus <= 300.0)])
                / zone_area
            ),
            "area_fraction_yplus_gt_300": float(
                np.sum(areas[mask][zone_yplus > 300.0]) / zone_area
            ),
            "wall_centre_distance_m": _statistics(d_wall[mask], areas[mask]),
            "first_cell_thickness_estimate_m": _statistics(
                first_cell_estimate[mask], areas[mask]
            ),
        }

    bins = np.array([0, 30, 100, 300, 1000, 3000, 10000, 30000, 60000, math.inf])
    histogram = _weighted_histogram(yplus, areas, bins)

    p_nodes = np.asarray(point_fields["p"], dtype=float)
    u_nodes = np.asarray(point_fields["U"], dtype=float)
    node_radius = np.hypot(points[:, 1], points[:, 2] - args.hub_z)
    q_wind = max(0.5 * args.wind**2, 1e-12)
    p_ref_nodes = float(np.median(p_nodes))
    cp_wind_nodes = (p_nodes - p_ref_nodes) / q_wind

    omega = 2.0 * math.pi * args.rpm / 60.0
    rotational_speed = omega * node_radius
    wall_speed = np.linalg.norm(u_nodes, axis=1)
    local_speed = np.sqrt(
        np.maximum(wall_speed, rotational_speed) ** 2 + args.wind**2
    )
    q_local = np.maximum(0.5 * local_speed**2, 1e-12)
    cp_local_nodes = (p_nodes - p_ref_nodes) / q_local

    p_ref_cells = float(np.median(pressure))
    cp_wind_cells = (pressure - p_ref_cells) / q_wind
    cell_rot = omega * radius
    cell_speed = np.linalg.norm(velocity, axis=1)
    q_cells = np.maximum(
        0.5 * (np.maximum(cell_speed, cell_rot) ** 2 + args.wind**2), 1e-12
    )
    cp_local_cells = (pressure - p_ref_cells) / q_cells

    cp_robust = _plot_cp_diagnostics(
        cp_wind_nodes, cp_local_nodes, args.out / "blade_cp_diagnostic.png"
    )
    _plot_histogram(histogram, args.out / "blade_yplus_histogram.png", args.time)
    span_curves = _span_curves(yplus, span, args.out / "blade_yplus_span.png")

    def cp_stat(values: np.ndarray) -> dict:
        return {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p01": float(np.percentile(values, 1)),
            "p99": float(np.percentile(values, 99)),
        }

    def location(index: int, values: np.ndarray) -> dict:
        return {
            "value": float(values[index]),
            "face_index": int(index),
            "centre_xyz_m": [float(x) for x in centres[index]],
            "radius_m": float(radius[index]),
            "r_over_R": float(radius[index] / args.rotor_radius),
            "normalised_span": float(span[index]),
            "zone": next(name for name, mask in zones.items() if mask[index]),
            "yplus": float(yplus[index]),
            "face_area_m2": float(areas[index]),
            "face_edge_aspect_ratio": float(face_edge_aspect[index]),
            "wall_centre_distance_m": float(d_wall[index]),
            "first_cell_thickness_estimate_m": float(first_cell_estimate[index]),
            "pressure_m2_s2": float(pressure[index]),
            "speed_m_s": float(cell_speed[index]),
        }

    def point_location(index: int, values: np.ndarray) -> dict:
        point_radius = float(radius_at_point[index])
        return {
            "value": float(values[index]),
            "point_index": int(index),
            "centre_xyz_m": [float(x) for x in points[index]],
            "radius_m": point_radius,
            "r_over_R": float(point_radius / args.rotor_radius),
            "normalised_span": float(
                np.clip(
                    (point_radius - args.root_radius)
                    / (args.rotor_radius - args.root_radius),
                    0.0,
                    1.0,
                )
            ),
            "pressure_m2_s2": float(p_nodes[index]),
            "speed_m_s": float(np.linalg.norm(u_nodes[index])),
        }

    radius_at_point = node_radius
    cell_cp_min = int(np.argmin(cp_wind_cells))
    cell_cp_max = int(np.argmax(cp_wind_cells))
    point_cp_min = int(np.argmin(cp_wind_nodes))
    point_cp_max = int(np.argmax(cp_wind_nodes))
    cell_abs_cp = np.abs(cp_wind_cells)
    pressure_by_zone = {
        name: {
            "faces": int(np.count_nonzero(mask)),
            "cell_cp_wind_normalised": cp_stat(cp_wind_cells[mask]),
            "cell_cp_local_speed_normalised": cp_stat(cp_local_cells[mask]),
        }
        for name, mask in zones.items()
    }
    high_re = (yplus >= 30.0) & (yplus <= 300.0)
    inside_wide = (yplus >= 30.0) & (yplus <= 500.0)
    report = {
        "schema": 2,
        "time_s": args.time,
        "source_vtk": str(args.vtk),
        "face_count": int(len(polygons)),
        "point_count": int(len(points)),
        "yplus": {
            "overall": _statistics(yplus, areas),
            "histogram": histogram,
            "area_fraction_yplus_30_300": float(
                np.sum(areas[high_re]) / np.sum(areas)
            ),
            "area_fraction_yplus_30_500": float(
                np.sum(areas[inside_wide]) / np.sum(areas)
            ),
            "area_fraction_yplus_gt_300": float(
                np.sum(areas[yplus > 300.0]) / np.sum(areas)
            ),
            "area_fraction_yplus_gt_1000": float(
                np.sum(areas[yplus > 1000.0]) / np.sum(areas)
            ),
            "area_fraction_yplus_gt_10000": float(
                np.sum(areas[yplus > 10000.0]) / np.sum(areas)
            ),
        },
        "surface_mesh": {
            "face_area_m2": _statistics(areas),
            "surface_edge_length_m": _statistics(edge_lengths),
            "face_edge_aspect_ratio": _statistics(face_edge_aspect),
            "wall_centre_distance_m": _statistics(d_wall, areas),
            "first_cell_thickness_estimate_m": _statistics(
                first_cell_estimate, areas
            ),
            "max_non_orthogonality_deg": mesh_report.get(
                "max_non_orthogonality_deg"
            ),
            "max_skewness": mesh_report.get("max_skewness"),
            "strict_topology_ok": mesh_report.get("strict_topology_ok"),
            "surface_checks": mesh_report.get("surface_checks", {}),
            "blade_layer_acceptance": mesh_report.get(
                "blade_layer_acceptance"
            ),
        },
        "zones": zone_stats,
        "pressure": {
            "reference_pressure_m2_s2": p_ref_nodes,
            "wind_dynamic_head_m2_s2": q_wind,
            "node_cp_wind_normalised": cp_stat(cp_wind_nodes),
            "cell_cp_wind_normalised": cp_stat(cp_wind_cells),
            "cell_cp_local_speed_normalised": cp_stat(cp_local_cells),
            "wind_normalised_abs_gt_10_faces": int(np.count_nonzero(np.abs(cp_wind_nodes) > 10)),
            "wind_normalised_abs_gt_20_faces": int(np.count_nonzero(np.abs(cp_wind_nodes) > 20)),
            "wind_normalised_abs_gt_40_faces": int(np.count_nonzero(np.abs(cp_wind_nodes) > 40)),
            "cell_abs_gt_10_faces": int(np.count_nonzero(cell_abs_cp > 10)),
            "cell_abs_gt_20_faces": int(np.count_nonzero(cell_abs_cp > 20)),
            "point_min_location": point_location(point_cp_min, cp_wind_nodes),
            "point_max_location": point_location(point_cp_max, cp_wind_nodes),
            "cell_min_location": location(cell_cp_min, cp_wind_cells),
            "cell_max_location": location(cell_cp_max, cp_wind_cells),
            "node_cp_robustness": cp_robust,
            "by_zone": pressure_by_zone,
            "log_yplus_abs_cell_cp_pearson": float(
                np.corrcoef(np.log(np.maximum(yplus, 1e-12)), cell_abs_cp)[0, 1]
            ),
        },
        "span_curves": span_curves,
        "assumptions": {
            "normalised_span": f"(r-{args.root_radius})/({args.rotor_radius}-{args.root_radius})",
            "root_zone": "normalised span < 1/3",
            "mid_zone": "1/3 <= normalised span < 2/3",
            "tip_zone": "normalised span >= 2/3",
            "local_cp_speed": "max(|U_wall|, omega*r), combined with wind speed in quadrature",
            "first_cell_thickness_estimate": "twice wall-face-centre to adjacent-cell-centre distance",
        },
    }
    (args.out / "blade_yplus_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out / "blade_yplus_histogram.csv").write_text(
        "bin,faces,face_fraction,area_fraction\n"
        + "\n".join(
            f"{row['bin']},{row['faces']},{row['face_fraction']:.8g},{row['area_fraction']:.8g}"
            for row in histogram
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": str(args.out / "blade_yplus_audit.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
