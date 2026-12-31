"""Curved and graded snappyHexMesh refinement regions.

The mesh around a curved body should not be defined by a rectangular patch
whose boundary jumps directly from one refinement level to another.  These
small value objects emit either cylindrical or plane searchable surfaces and
use distance-graded levels so snappy can blend the cell size over several
intermediate layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RefinementRegion:
    name: str
    kind: str
    geometry: str
    mode: str
    levels: tuple[tuple[float, int], ...]

    def geometry_entry(self, indent: str = "    ") -> str:
        body = "\n".join(
            f"{indent}{line}" for line in self.geometry.splitlines()
        )
        return f"{indent}{self.name}\n{indent}{{\n{body}\n{indent}}}\n"

    def control_entry(self, indent: str = "        ") -> str:
        levels = " ".join(
            f"({distance:.7g} {level})"
            for distance, level in self.levels
        )
        return (
            f"{indent}{self.name}\n"
            f"{indent}{{\n"
            f"{indent}    mode {self.mode};\n"
            f"{indent}    levels ({levels});\n"
            f"{indent}}}\n"
        )


def cylinder_region(
    name: str,
    point1: tuple[float, float, float],
    point2: tuple[float, float, float],
    radius: float,
    levels: tuple[tuple[float, int], ...],
    *,
    mode: str = "inside",
) -> RefinementRegion:
    if radius <= 0.0:
        raise ValueError(f"{name}: cylinder radius must be positive")
    geometry = (
        "type searchableCylinder;\n"
        f"point1 ({point1[0]:.7g} {point1[1]:.7g} {point1[2]:.7g});\n"
        f"point2 ({point2[0]:.7g} {point2[1]:.7g} {point2[2]:.7g});\n"
        f"radius {radius:.7g};"
    )
    return RefinementRegion(name, "cylinder", geometry, mode, levels)


def plane_region(
    name: str,
    point: tuple[float, float, float],
    normal: tuple[float, float, float],
    levels: tuple[tuple[float, int], ...],
    *,
    mode: str = "distance",
) -> RefinementRegion:
    geometry = (
        "type searchablePlane;\n"
        "planeType pointAndNormal;\n"
        f"point ({point[0]:.7g} {point[1]:.7g} {point[2]:.7g});\n"
        f"normal ({normal[0]:.7g} {normal[1]:.7g} {normal[2]:.7g});"
    )
    return RefinementRegion(name, "plane", geometry, mode, levels)


def render_refinement_regions(
    regions: Iterable[RefinementRegion],
) -> tuple[str, str]:
    """Return ``(geometry_entries, refinement_region_entries)``."""
    geometry: list[str] = []
    controls: list[str] = []
    for region in regions:
        geometry.append(region.geometry_entry())
        controls.append(region.control_entry())
    return "".join(geometry), "".join(controls)
