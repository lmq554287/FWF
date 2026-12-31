"""Top-level turbine-axis state shared by the desktop workflow.

The desktop historically exposed horizontal-axis solver variants directly in
the main window.  A turbine axis is a broader state: switching it must preserve
the last study mode on each side and keep vertical-axis scaffolding from
silently entering a horizontal solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TurbineAxis(str, Enum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


HORIZONTAL_SOLVER_MODES = ("laminar", "turbulent", "blade_wall", "vof")
VERTICAL_STUDY_MODES = (
    "vertical_teaching",
    "vertical_real",
    "vertical_alm",
)

AXIS_LABELS = {
    TurbineAxis.HORIZONTAL.value: "水平轴",
    TurbineAxis.VERTICAL.value: "垂直轴",
}

MODE_LABELS = {
    "laminar": "单相教学",
    "turbulent": "三维湍流",
    "blade_wall": "近壁校核",
    "vof": "波浪 + 叶片",
    "vertical_teaching": "教学演示",
    "vertical_real": "真实工况 ALM→RANS",
    "vertical_alm": "致动线（兼容旧记录）",
}


def axis_for_mode(mode: str) -> TurbineAxis:
    if mode in VERTICAL_STUDY_MODES:
        return TurbineAxis.VERTICAL
    if mode in HORIZONTAL_SOLVER_MODES:
        return TurbineAxis.HORIZONTAL
    raise ValueError(f"未知工作模式：{mode}")


def _coerce_axis(axis: TurbineAxis | str) -> TurbineAxis:
    try:
        return axis if isinstance(axis, TurbineAxis) else TurbineAxis(str(axis))
    except ValueError as error:
        raise ValueError(f"未知风机构型：{axis}") from error


@dataclass
class WorkspaceState:
    """Remember one active mode per axis and expose the current leaf mode."""

    axis: TurbineAxis = TurbineAxis.HORIZONTAL
    horizontal_mode: str = "laminar"
    vertical_mode: str = "vertical_teaching"

    def activate_axis(self, axis: TurbineAxis | str) -> str:
        self.axis = _coerce_axis(axis)
        return self.active_mode

    def select_mode(self, mode: str) -> None:
        selected_axis = axis_for_mode(mode)
        self.axis = selected_axis
        if selected_axis is TurbineAxis.HORIZONTAL:
            self.horizontal_mode = mode
        else:
            self.vertical_mode = mode

    @property
    def active_mode(self) -> str:
        if self.axis is TurbineAxis.VERTICAL:
            return self.vertical_mode
        return self.horizontal_mode

