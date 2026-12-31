"""Small, explicit acceptance checks for generated CFD meshes."""

from __future__ import annotations

import re
from typing import Any


def parse_blade_layer_coverage(
    snappy_log: str,
    patch: str = "blades",
) -> float | None:
    """Return the final reported average layer count for ``patch``."""
    values: list[float] = []
    prefix = f"{patch} "
    for raw_line in (snappy_log or "").splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        fields = line.split()
        if len(fields) < 3:
            continue
        try:
            values.append(float(fields[2]))
        except ValueError:
            continue
    return values[-1] if values else None


def blade_layer_gate(
    *,
    actual_layers: float | None,
    requested_layers: int,
    minimum_fraction: float = 0.95,
) -> dict[str, Any]:
    """Reject silent snappy layer rollback instead of solving a degraded mesh."""
    requested = max(0, int(requested_layers))
    if requested == 0:
        return {
            "ok": True,
            "actual_layers": 0.0,
            "requested_layers": 0,
            "coverage": 1.0,
            "message": "boundary layers not requested",
        }
    actual = max(0.0, float(actual_layers or 0.0))
    coverage = actual / requested
    ok = coverage >= float(minimum_fraction)
    return {
        "ok": ok,
        "actual_layers": actual,
        "requested_layers": requested,
        "coverage": coverage,
        "message": (
            "边界层覆盖率通过"
            if ok
            else (
                "边界层覆盖率不足："
                f"实际 {actual:g}/{requested}，要求至少 "
                f"{minimum_fraction:.0%}"
            )
        ),
    }


def surface_check_gate(
    surface_check_log: str,
    *,
    allow_component_overlap: bool = False,
) -> dict[str, Any]:
    """Require legal surface geometry, with an explicit assembly exception.

    Multi-part floating assemblies intentionally contain component interfaces
    inside the exported STL. For that one class, legal triangles remain a hard
    requirement while inter-component overlap is recorded instead of rejected.
    """
    text = surface_check_log or ""
    parts_match = re.search(r"Number of unconnected parts\s*:\s*(\d+)", text)
    zones_match = re.search(
        r"Number of zones \(connected area with consistent normal\)\s*:\s*(\d+)",
        text,
    )
    parts = int(parts_match.group(1)) if parts_match else None
    zones = int(zones_match.group(1)) if zones_match else None
    checks = {
        "legal_triangles": "Surface has no illegal triangles." in text,
        "closed": "Surface is closed. All edges connected to two faces." in text,
        "non_intersecting": "Surface is not self-intersecting" in text,
        "consistent_normals": (
            parts is not None and zones is not None and zones <= parts
        ),
    }
    if allow_component_overlap:
        ok = checks["legal_triangles"]
    else:
        ok = all(checks.values())
    return {
        "ok": ok,
        "checks": checks,
        "allow_component_overlap": bool(allow_component_overlap),
        "message": (
            "装配表面通过（允许部件接口重叠）"
            if ok and allow_component_overlap
            else "表面几何通过"
            if ok
            else "表面几何不合格：" + ", ".join(
                name for name, passed in checks.items() if not passed
            )
        ),
    }


def checkmesh_quality(log: str) -> dict[str, float | int | bool]:
    """Parse independent OpenFOAM checks used by mesh acceptance studies."""
    text = log or ""

    def number(pattern: str, default: float = 0.0) -> float:
        match = re.search(pattern, text, re.MULTILINE)
        return float(match.group(1)) if match else default

    open_cells = int(
        number(r"\*{0,3}Open cells found, .*number of open cells\s+(\d+)")
    )
    negative_cells = int(
        number(
            r"\*{0,3}Zero or negative cell volume detected.*"
            r"Number of negative volume cells:\s*(\d+)"
        )
    )
    concave_cells = int(
        number(r"\*{0,3}Concave cells .*number of cells:\s*(\d+)")
    )
    bad_face_tets = int(
        number(r"\*{0,3}Error in face tets:\s*(\d+) faces")
    )
    max_non_orthogonality = number(
        r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)"
    )
    max_skewness = number(
        r"\*{0,3}Max skewness\s*=\s*([0-9.eE+-]+)"
    )
    standard_ok = (
        "Failed 0 mesh checks" in text
        or re.search(r"^\s*Mesh OK\.\s*$", text, re.MULTILINE) is not None
    )
    return {
        "standard_ok": standard_ok,
        "open_cells": open_cells,
        "negative_volume_cells": negative_cells,
        "concave_cells": concave_cells,
        "bad_face_tets": bad_face_tets,
        "default_faces": "defaultFaces" in text,
        "max_non_orthogonality_deg": max_non_orthogonality,
        "max_skewness": max_skewness,
    }


def parse_non_conformal_coupling(log: str) -> dict[str, float | int]:
    """Parse the patch-to-patch audit emitted by OpenFOAM 12."""
    text = log or ""
    counts = re.search(
        r"patchToPatch: Calculating couplings between\s+(\d+)\s+"
        r"source faces and\s+(\d+)\s+target faces",
        text,
    )
    source = re.search(
        r"^\s*Source min/average/max coverage\s*=\s*"
        r"([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)",
        text,
        re.MULTILINE,
    )
    target = re.search(
        r"^\s*Target min/average/max coverage\s*=\s*"
        r"([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)",
        text,
        re.MULTILINE,
    )
    source_average = re.search(
        r"^\s*Source average openness/error/depth/angle\s*=\s*"
        r"([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)",
        text,
        re.MULTILINE,
    )
    source_maximum = re.search(
        r"^\s*Source max openness/error/depth/angle\s*=\s*"
        r"([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)",
        text,
        re.MULTILINE,
    )
    coupling_count = re.search(r"^\s*(\d+)\s+couplings calculated", text, re.MULTILINE)
    if not all((counts, source, target, source_average, source_maximum)):
        return {}
    return {
        "source_faces": int(counts.group(1)),
        "target_faces": int(counts.group(2)),
        "source_coverage_min": float(source.group(1)),
        "source_coverage_average": float(source.group(2)),
        "source_coverage_max": float(source.group(3)),
        "target_coverage_min": float(target.group(1)),
        "target_coverage_average": float(target.group(2)),
        "target_coverage_max": float(target.group(3)),
        "source_average_error": float(source_average.group(2)),
        "source_average_depth": float(source_average.group(3)),
        "source_max_error": float(source_maximum.group(2)),
        "source_max_depth": float(source_maximum.group(3)),
        "couplings": int(coupling_count.group(1)) if coupling_count else 0,
    }


def non_conformal_coupling_gate(
    log: str,
    *,
    minimum_average_coverage: float = 0.95,
    maximum_source_error: float = 1.0,
) -> dict[str, Any]:
    """Reject interfaces with missing projections or long extrapolation stencils."""
    metrics = parse_non_conformal_coupling(log)
    failures: list[str] = []
    if not metrics:
        failures.append("未找到 OpenFOAM 非共形耦合审计")
    else:
        if float(metrics["source_coverage_average"]) < minimum_average_coverage:
            failures.append(
                "源面平均覆盖率不足：" f"{metrics['source_coverage_average']:.4f}"
            )
        if float(metrics["source_max_error"]) > maximum_source_error:
            failures.append(
                "源面最大插值误差过大：" f"{metrics['source_max_error']:.4f}"
            )
        if int(metrics["couplings"]) <= 0:
            failures.append("未建立任何非共形耦合")
    return {
        "ok": not failures,
        "metrics": metrics,
        "failures": failures,
        "criteria": {
            "minimum_average_coverage": minimum_average_coverage,
            "maximum_source_error": maximum_source_error,
            "couplings_gt": 0,
        },
    }


def strict_blade_mesh_gate(
    log: str,
    *,
    standard_log: str | None = None,
    max_non_orthogonality_deg: float = 65.0,
    max_skewness: float = 4.0,
    allow_concave_cells: bool = False,
) -> dict[str, Any]:
    """Apply blade-boundary-layer acceptance limits without relaxation."""
    metrics = checkmesh_quality(log)
    standard_ok = (
        checkmesh_quality(standard_log)["standard_ok"]
        if standard_log is not None
        else metrics["standard_ok"]
    )
    failures: list[str] = []
    if not standard_ok:
        failures.append("标准 checkMesh 未通过")
    if metrics["open_cells"] != 0:
        failures.append(f"开口单元 {metrics['open_cells']}")
    if metrics["negative_volume_cells"] != 0:
        failures.append(f"负体积单元 {metrics['negative_volume_cells']}")
    if metrics["bad_face_tets"] != 0:
        failures.append(f"错误面四面体分解 {metrics['bad_face_tets']}")
    if metrics["default_faces"]:
        failures.append("存在 defaultFaces")
    if not allow_concave_cells and int(metrics["concave_cells"]) != 0:
        failures.append(f"凹单元 {metrics['concave_cells']}")
    if (
        float(metrics["max_non_orthogonality_deg"])
        >= float(max_non_orthogonality_deg)
    ):
        failures.append(
            f"最大非正交 {metrics['max_non_orthogonality_deg']:.2f}°"
        )
    if float(metrics["max_skewness"]) >= float(max_skewness):
        failures.append(f"最大偏斜 {metrics['max_skewness']:.3f}")
    return {
        "ok": not failures,
        "metrics": metrics,
        "standard_checkmesh_ok": standard_ok,
        "failures": failures,
        "criteria": {
            "open_cells": 0,
            "negative_volume_cells": 0,
            "bad_face_tets": 0,
            "default_faces": False,
            "concave_cells": None if allow_concave_cells else 0,
            "max_non_orthogonality_deg_lt": max_non_orthogonality_deg,
            "max_skewness_lt": max_skewness,
        },
    }
