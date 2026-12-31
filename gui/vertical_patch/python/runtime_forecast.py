"""Empirical runtime forecasts from completed coupled runs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


PROFILE_PATH = Path(__file__).resolve().parents[1] / "configs" / "runtime_profiles.json"


@dataclass(frozen=True)
class RuntimeForecast:
    lower_seconds: float
    expected_seconds: float
    upper_seconds: float
    basis: str


@lru_cache(maxsize=1)
def _profiles() -> tuple[dict, dict]:
    payload = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    profiles = payload["profiles"]
    if not profiles:
        raise ValueError("runtime profile file contains no measured profiles")
    return payload, profiles[0]


def estimate_coupled_runtime(
    *,
    cells: int,
    end_time_s: float,
    ranks: int = 4,
    mesh_reused: bool = False,
) -> RuntimeForecast:
    """Estimate one coupled run without pretending rank scaling is linear."""
    payload, profile = _profiles()
    cells = max(1, int(cells))
    end_time_s = max(1e-9, float(end_time_s))
    ranks = max(1, int(ranks))
    cell_ratio = cells / float(profile["cells"])
    time_ratio = end_time_s / float(profile["end_time_s"])
    # Cell count affects pressure and transport work superlinearly. The
    # exponent is a conservative interpolation, not a solver law.
    cell_factor = cell_ratio**1.10
    # Only four ranks are measured. Extra ranks receive a capped, explicitly
    # low-confidence benefit instead of the impossible ideal 1/ranks curve.
    rank_factor = min(1.0, (float(profile["ranks"]) / ranks) ** 0.75)
    setup_seconds = max(
        0.0,
        float(profile["total_seconds"]) - float(profile["solver_seconds"]),
    )
    if mesh_reused:
        setup_seconds *= 0.10
    expected = (
        setup_seconds
        + float(profile["solver_seconds"]) * cell_factor * time_ratio * rank_factor
    )
    uncertainty = payload["uncertainty"]
    minimum = float(uncertainty["minimum_seconds"])
    lower = max(minimum, expected * float(uncertainty["lower_fraction"]))
    upper = max(minimum, expected * float(uncertainty["upper_fraction"]))
    basis = (
        f"{profile['name']}: {int(profile['cells']):,} cells, "
        f"{float(profile['end_time_s']):g} s, {int(profile['ranks'])} ranks; "
        "rank scaling above four remains unbenchmarked"
    )
    return RuntimeForecast(lower, expected, upper, basis)


def dynamic_remaining_seconds(
    *,
    solver_elapsed_s: float,
    physical_time_s: float,
    end_time_s: float,
    postprocess_seconds: float = 900.0,
) -> float | None:
    """Project remaining wall time from the observed physical-time rate."""
    if solver_elapsed_s < 0.0 or physical_time_s <= 0.0 or end_time_s <= 0.0:
        return None
    fraction = min(1.0, float(physical_time_s) / float(end_time_s))
    if fraction < 0.005:
        return None
    projected_solver_total = float(solver_elapsed_s) / fraction
    return max(
        0.0,
        projected_solver_total
        - float(solver_elapsed_s)
        + max(0.0, float(postprocess_seconds)),
    )


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(float(seconds)):
        return "待估算"
    value = max(0, int(round(float(seconds))))
    days, remainder = divmod(value, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, _ = divmod(remainder, 60)
    if days:
        return f"{days}天{hours}小时"
    if hours:
        return f"{hours}小时{minutes}分"
    return f"{max(1, minutes)}分钟"
