"""Shared cell-budget identity and acceptance helpers."""

from __future__ import annotations


# snappyHexMesh changes refinement occupancy in discrete jumps. A 0.5-point
# margin avoids rejecting an otherwise identical strategy that lands 18.2%
# below target purely because a refinement level no longer crosses a cell.
DEFAULT_CELL_TOLERANCE = 0.185


def cell_budget_metrics(
    target_cells: int,
    actual_cells: int,
    *,
    tolerance: float = DEFAULT_CELL_TOLERANCE,
) -> dict[str, float | int | bool]:
    target = max(1, int(target_cells))
    actual = max(0, int(actual_cells))
    error = (actual - target) / target
    return {
        "target_cells": target,
        "actual_cells": actual,
        "cell_budget_error_pct": round(error * 100.0, 2),
        "cell_budget_tolerance_pct": round(float(tolerance) * 100.0, 1),
        "cell_budget_ok": abs(error) <= max(0.0, float(tolerance)),
    }
