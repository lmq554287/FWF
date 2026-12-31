"""Single source of truth for the optimised OC3-class spar.

The shape follows three literature-backed decisions:

* **Waterline waist** — the OC3-Hywind reference spar is 9.4 m in diameter
  below the waterline and 6.5 m above it, with a short conical transition
  (Jonkman, *Definition of the Floating System for Phase IV of OC3*, 2010).
  A smaller waterplane cuts the wave-excitation area at the free surface.
* **Keel heave plate** — a plate of 1.9-2.0 column diameters with a conical
  transition raises heave added mass and sheds vortices that damp the heave
  resonance ("Heave damping of spar platform for offshore wind turbine with
  heave plate", Ocean Engineering 2016; "Effects of heave plate on dynamic
  response ...", Ocean Engineering 2020).
* **Tapered tower** — a two-stage taper keeps the wall angle realistic instead
  of the single straight cone the preview used to draw.

Everything here is in metres, z=0 at the still water line.  The CAD model in
``cad/fowt_optimised.py`` and the CFD STL in ``python/geometry.py`` both read
this module, so the SolidWorks hand-off and the solver see the same shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RHO_SEAWATER = 1025.0


@dataclass(frozen=True)
class SparDesign:
    draft: float = 120.0
    freeboard: float = 10.0
    d_main: float = 9.4
    d_waterline: float = 6.5
    taper_top: float = -4.0
    plate_diameter: float = 18.0
    plate_thickness: float = 1.2
    cone_top: float = -114.0
    tower_base_d: float = 4.6
    tower_top_d: float = 2.8

    def __post_init__(self) -> None:
        if self.d_waterline >= self.d_main:
            raise ValueError("waterline diameter must be smaller than the main column")
        if self.plate_diameter <= self.d_main:
            raise ValueError("heave plate must be wider than the column")
        if not (self.taper_top < 0.0):
            raise ValueError("taper must start below the waterline")
        if not (-self.draft < self.cone_top < self.taper_top):
            raise ValueError("cone top must sit between the keel and the taper")

    @property
    def r_main(self) -> float:
        return 0.5 * self.d_main

    @property
    def r_waterline(self) -> float:
        return 0.5 * self.d_waterline

    @property
    def r_plate(self) -> float:
        return 0.5 * self.plate_diameter

    @property
    def plate_keel(self) -> float:
        return -self.draft

    @property
    def plate_top_z(self) -> float:
        return -self.draft + self.plate_thickness

    def profile(self) -> list[tuple[float, float]]:
        """(radius, z) polyline from the keel axis to the deck axis."""
        transition = []
        steps = 7
        for index in range(steps + 1):
            t = index / steps
            z = self.taper_top * (1.0 - t)
            blend = t * t * (3.0 - 2.0 * t)
            radius = self.r_main + (self.r_waterline - self.r_main) * blend
            transition.append((radius, z))
        return [
            (0.0, self.plate_keel),
            (self.r_plate, self.plate_keel),
            (self.r_plate, self.plate_top_z),
            (self.r_main, self.cone_top),
            *transition,
            (self.r_waterline, self.freeboard),
            (0.0, self.freeboard),
        ]

    def radius_at(self, z: float) -> float:
        """Outer radius at height z (0 outside the solid)."""
        for (r0, z0), (r1, z1) in zip(self.profile(), self.profile()[1:], strict=False):
            if z0 == z1:
                continue
            lo, hi = (z0, z1) if z0 < z1 else (z1, z0)
            if lo <= z <= hi:
                t = (z - z0) / (z1 - z0)
                return r0 + t * (r1 - r0)
        return 0.0

    def hydrostatics(self, rho: float = RHO_SEAWATER, slices: int = 4000) -> dict:
        """Volume, waterplane, KB, BM and inertia from the revolved profile.

        Numeric integration over thin discs keeps the frustum and plate
        transitions exact enough (4000 slices over 130 m is 3 cm) and avoids a
        second set of closed-form formulas that could drift from the mesh.
        """
        z_lo = self.plate_keel
        z_hi = 0.0
        dz = (z_hi - z_lo) / slices
        volume = 0.0
        moment_z = 0.0
        inertia = 0.0
        inertia_z = 0.0
        for index in range(slices):
            z = z_lo + (index + 0.5) * dz
            r = self.radius_at(z)
            if r <= 0.0:
                continue
            area = math.pi * r * r
            dv = area * dz
            volume += dv
            moment_z += dv * z
            # Disc of mass dm: transverse inertia about its own centre r^2/4.
            inertia += dv * (0.25 * r * r)
            # Yaw inertia of a disc about the axis: dm r^2/2.
            inertia_z += dv * (0.5 * r * r)
        kb = moment_z / volume
        # Parallel-axis term about the volume centroid.
        for index in range(slices):
            z = z_lo + (index + 0.5) * dz
            r = self.radius_at(z)
            if r <= 0.0:
                continue
            inertia += math.pi * r * r * dz * (z - kb) ** 2

        r_wl = self.radius_at(0.0)
        waterplane = math.pi * r_wl * r_wl
        waterplane_i = math.pi * r_wl**4 / 4.0
        bm = waterplane_i / volume
        return {
            "displaced_volume": volume,
            "waterplane_area": waterplane,
            "waterplane_inertia": waterplane_i,
            "kb": kb,
            "bm": bm,
            "inertia_per_rho": inertia,
            "inertia_z_per_rho": inertia_z,
            "mass": rho * volume,
            "inertia_y": rho * inertia,
            "inertia_z": rho * inertia_z,
            "z_cb": kb,
            "r_waterline": r_wl,
            "plate_diameter": self.plate_diameter,
            "plate_thickness": self.plate_thickness,
        }


def design_for(diameter: float, draft: float, freeboard: float = 10.0) -> SparDesign:
    """Scale the reference spar to a user diameter/draft, keeping the ratios."""
    scale = float(diameter) / 9.4
    return SparDesign(
        draft=float(draft),
        freeboard=float(freeboard),
        d_main=float(diameter),
        d_waterline=round(6.5 * scale, 3),
        taper_top=-4.0 * scale,
        plate_diameter=round(18.0 * scale, 3),
        plate_thickness=max(0.6, 1.2 * scale),
        cone_top=-114.0 * (float(draft) / 120.0),
        tower_base_d=round(4.6 * scale, 3),
        tower_top_d=round(2.8 * scale, 3),
    )


def ballast_layout(
    design: SparDesign,
    *,
    structure_mass: float = 2.0e6,
    structure_z: float = -55.0,
    rotor_mass: float = 3.5e5,
    rotor_z: float = 90.0,
    gm_target: float = 12.0,
    rho: float = RHO_SEAWATER,
) -> dict:
    """Ballast mass and centroid that deliver the target GM.

    Four masses have to balance: hull steel and equipment, ballast, the turbine
    at hub height, and the displaced water.  Solving KG = (sum m z)/(sum m)
    with GM = KB + BM - KG gives one equation for the ballast centroid.
    """
    state = design.hydrostatics(rho)
    total = state["mass"]
    kg_total = state["kb"] + state["bm"] - gm_target
    platform = total - rotor_mass
    kg_platform = (total * kg_total - rotor_mass * rotor_z) / platform
    ballast = platform - structure_mass
    if ballast <= 0:
        raise ValueError("structure mass exceeds the platform displacement")
    z_ballast = (platform * kg_platform - structure_mass * structure_z) / ballast
    # Pitch inertia about the system CoM: platform about its own centroid,
    # then parallel-axis to KG, then the turbine at hub height.  Using only the
    # platform value makes the pitch period ~20 % too short.
    inertia_system = (
        state["inertia_y"]
        + platform * (kg_total - state["kb"]) ** 2
        + rotor_mass * (rotor_z - kg_total) ** 2
    )
    return {
        "displacement_mass": total,
        "structure_mass": structure_mass,
        "structure_z": structure_z,
        "ballast_mass": ballast,
        "ballast_z": z_ballast,
        "rotor_mass": rotor_mass,
        "rotor_z": rotor_z,
        "kg": kg_total,
        "kb": state["kb"],
        "bm": state["bm"],
        "gm": gm_target,
        "inertia_system": inertia_system,
    }


@dataclass(frozen=True)
class SemiDesign:
    """Four-column semi-submersible with a waterline flare and a deck box."""

    diameter: float = 60.0          # footprint scale, also drives column spacing
    draft: float = 24.0
    freeboard: float = 10.0
    column_d: float = 14.0
    flare: float = 1.15             # waterline radius / column radius
    flare_top: float = -6.0
    plate_ratio: float = 1.35
    pontoon_d: float = 8.0
    deck_height: float = 6.0

    @property
    def spacing(self) -> float:
        # Diameter is the footprint scale, not the column spacing: OC4-class
        # semi-submersibles put the outer columns about 50 m from the centre.
        return 0.85 * self.diameter

    @property
    def r_col(self) -> float:
        return 0.5 * self.column_d

    def hydrostatics(self, rho: float = RHO_SEAWATER) -> dict:
        r = self.r_col
        flare_h = -self.flare_top
        col_vol = math.pi * r * r * (self.draft - flare_h)
        col_vol += (
            math.pi * flare_h / 3.0
            * (r * r + r * r * self.flare + (r * self.flare) ** 2)
        )
        volume = 4.0 * col_vol
        pontoon = self.spacing * self.pontoon_d * self.pontoon_d
        volume += 3.0 * pontoon
        r_wl = r * self.flare
        waterplane = 4.0 * math.pi * r_wl * r_wl
        i_col = math.pi * r_wl**4 / 4.0
        waterplane_i = 4.0 * i_col + 1.5 * math.pi * r_wl**2 * self.spacing**2
        return {
            "displaced_volume": volume,
            "waterplane_area": waterplane,
            "waterplane_inertia": waterplane_i,
            "mass": rho * volume,
            "bm": waterplane_i / volume,
            "r_waterline": r_wl,
        }


@dataclass(frozen=True)
class BargeDesign:
    """Shallow barge with a chamfered bilge and a tapered plan form."""

    length: float = 80.0
    beam: float = 40.0
    draft: float = 14.0
    freeboard: float = 10.0
    bilge: float = 1.2
    end_taper: float = 0.72         # half-beam at the ends / mid-ship half-beam

    def half_beam_at(self, x: float) -> float:
        half_length = 0.5 * self.length
        if abs(x) >= half_length:
            return 0.5 * self.beam * self.end_taper
        t = abs(x) / half_length
        # Cosine plan form: full beam amidships, tapered ends.
        return 0.5 * self.beam * (1.0 - (1.0 - self.end_taper) * t**2)

    def section(self, x: float) -> list[tuple[float, float]]:
        """Closed (y, z) loop for the station at x."""
        hb = self.half_beam_at(x)
        c = min(self.bilge, hb * 0.5, self.draft * 0.5)
        # Match the mesh-validated Windows desktop outline. The extra bilge
        # arc points added on Linux produced nearly coincident spanwise facets
        # that snappyHexMesh turned into one skew face above the 4.0 limit.
        return [
            (0.0, -self.draft),
            (hb - c, -self.draft),
            (hb, -self.draft + c),
            (hb, self.freeboard),
            (-hb, self.freeboard),
            (-hb, -self.draft + c),
            (-(hb - c), -self.draft),
        ]

    def hydrostatics(self, rho: float = RHO_SEAWATER, stations: int = 41) -> dict:
        dx = self.length / (stations - 1)
        volume = 0.0
        waterplane = 0.0
        waterplane_i = 0.0
        for index in range(stations - 1):
            x0 = -0.5 * self.length + index * dx
            x1 = x0 + dx
            b0 = self.half_beam_at(x0)
            b1 = self.half_beam_at(x1)
            c0 = min(self.bilge, b0 * 0.5)
            c1 = min(self.bilge, b1 * 0.5)
            area0 = 2.0 * b0 * self.draft - c0 * c0
            area1 = 2.0 * b1 * self.draft - c1 * c1
            volume += 0.5 * (area0 + area1) * dx
            waterplane += 0.5 * (2.0 * b0 + 2.0 * b1) * dx
            waterplane_i += (1.0 / 12.0) * (
                (2.0 * b0) ** 3 + (2.0 * b1) ** 3
            ) * 0.5 * dx
        return {
            "displaced_volume": volume,
            "waterplane_area": waterplane,
            "waterplane_inertia": waterplane_i,
            "mass": rho * volume,
            "bm": waterplane_i / volume,
            "r_waterline": 0.5 * self.beam,
        }
