"""Shared near-wall mesh policy for every blade-resolved turbine mode."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


_REFERENCE_RPM = 12.0
_REFERENCE_RADIUS_M = 63.0
_REFERENCE_TIP_CHORD_M = 1.4
_AIR_KINEMATIC_VISCOSITY_M2_S = 1.4607e-5
_STABLE_TEMPLATE_FIRST_LAYER_M = 1.2e-4
_POLICY_VERSION = "sst-highre-layer-candidate-v4"


def estimate_flat_plate_first_layer(
    *,
    relative_speed_ms: float,
    chord_m: float,
    design_y_plus: float,
    kinematic_viscosity_m2_s: float = _AIR_KINEMATIC_VISCOSITY_M2_S,
) -> float:
    """Estimate full first-layer thickness for a turbulent flat-plate layer.

    Prandtl--Schlichting gives ``Cf = 0.0592 Re_c^-0.2``. With
    ``u_tau = U sqrt(Cf / 2)`` and OpenFOAM evaluating y+ at the adjacent
    cell centre, the full first-layer thickness is ``2 y+ nu / u_tau``.
    This estimate is only a design starting point for the rotating blade.
    """
    speed = float(relative_speed_ms)
    chord = float(chord_m)
    target = float(design_y_plus)
    nu = float(kinematic_viscosity_m2_s)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError("relative_speed_ms must be finite and positive")
    if not math.isfinite(chord) or chord <= 0.0:
        raise ValueError("chord_m must be finite and positive")
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("design_y_plus must be finite and positive")
    if not math.isfinite(nu) or nu <= 0.0:
        raise ValueError("kinematic viscosity must be finite and positive")
    reynolds = speed * chord / nu
    if reynolds < 5.0e5:
        raise ValueError("flat-plate correlation requires Re_c >= 5e5")
    friction_coefficient = 0.0592 * reynolds ** -0.2
    friction_velocity = speed * math.sqrt(0.5 * friction_coefficient)
    return 2.0 * target * nu / friction_velocity


@dataclass(frozen=True)
class BladeWallMeshPlan:
    """Layer controls selected from rotor speed and the requested mesh budget."""

    enabled: bool
    policy_version: str
    n_layers: int
    expansion_ratio: float
    first_layer_m: float
    min_thickness_m: float
    rotor_level: int
    target_y_plus_low: float
    target_y_plus_high: float
    design_y_plus: float
    reference_rpm: float
    reference_radius_m: float

    def as_dict(self) -> dict[str, bool | float | int]:
        return asdict(self)

    def mesh_identity(self) -> dict[str, bool | int | str]:
        """Return only values that can change the generated mesh."""
        if not self.enabled:
            return {
                "enabled": False,
                "policy_version": self.policy_version,
                "n_layers": 0,
            }
        return asdict(self)


def plan_blade_wall_mesh(
    *,
    wind_ms: float,
    rpm: float,
    rotor_radius_m: float,
    requested_rotor_level: int,
    target_cells: int,
    design_y_plus: float = 150.0,
    enable_layers: bool = False,
) -> BladeWallMeshPlan:
    """Return one consistent high-Re SST wall-function mesh policy.

    The 1.6 mm reference first-layer thickness is a provisional design estimate
    for the 63 m, 12 rpm NREL 5 MW rotor. It targets a first-cell-centre
    y+ around 150 near the tip using a turbulent flat-plate skin-friction
    correlation; the root estimate remains in the log-law band. Friction
    velocity is approximated as proportional to local relative speed, so the
    first layer scales inversely with ``hypot(omega*R, wind)``. This is not a
    validated final calibration: rotation, pressure gradients and separation
    require field y+ and A/B-grid verification. The candidate is opt-in because
    current sharp trailing-edge meshes still fail the strict quality gate.
    """
    rpm = float(rpm)
    radius = float(rotor_radius_m)
    wind = float(wind_ms)
    level = int(requested_rotor_level)
    target_cells = int(target_cells)
    design_y_plus = float(design_y_plus)
    if not math.isfinite(rpm) or rpm <= 0.0:
        raise ValueError("rpm must be finite and positive")
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("rotor_radius must be finite and positive")
    if not math.isfinite(wind) or wind < 0.0:
        raise ValueError("wind_ms must be finite and non-negative")
    if level < 3:
        raise ValueError("requested_rotor_level must be at least 3")
    if target_cells < 80_000:
        raise ValueError("target_cells must be at least 80000")
    if not 30.0 <= design_y_plus <= 300.0:
        raise ValueError("design_y_plus must lie in the 30-300 band")

    reference_speed = math.hypot(
        _REFERENCE_RPM * 2.0 * math.pi / 60.0 * _REFERENCE_RADIUS_M,
        11.4,
    )
    local_speed = math.hypot(rpm * 2.0 * math.pi / 60.0 * radius, wind)
    reference_first_layer = estimate_flat_plate_first_layer(
        relative_speed_ms=reference_speed,
        chord_m=_REFERENCE_TIP_CHORD_M,
        design_y_plus=design_y_plus,
    )
    if not enable_layers:
        n_layers, rotor_level = 0, level
        first_layer = _STABLE_TEMPLATE_FIRST_LAYER_M
    else:
        # The research target is six layers. Production stays
        # disabled until the generated candidate passes the layer coverage,
        # standard checkMesh and full-geometry/topology gates.
        n_layers = 6
        rotor_level = max(5, level)
        first_layer = min(
            5.0e-3,
            max(
                2.0e-5,
                reference_first_layer * reference_speed / local_speed,
            ),
        )

    return BladeWallMeshPlan(
        enabled=bool(enable_layers),
        policy_version=_POLICY_VERSION,
        n_layers=n_layers,
        expansion_ratio=1.2,
        first_layer_m=first_layer,
        min_thickness_m=first_layer / 3.0,
        rotor_level=rotor_level,
        target_y_plus_low=30.0,
        target_y_plus_high=300.0,
        design_y_plus=design_y_plus,
        reference_rpm=_REFERENCE_RPM,
        reference_radius_m=_REFERENCE_RADIUS_M,
    )
