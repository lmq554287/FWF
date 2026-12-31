"""Canonical physical settings for the blade-resolved VOF case.

The desktop, worker, case writer and run identity all consume this immutable
contract.  A value shown in the UI therefore has one meaning from the first
write until the OpenFOAM dictionaries and result metadata are produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


TURBULENCE_MODEL = "kOmegaSST"
MULTIPHASE_MODEL = "VOF air/water"
WAVE_THEORY = "Stokes5"
ROTOR_MODEL = "MRF"
MOTION_MODEL = "6DOF"
MAX_STOKES5_STEEPNESS = 0.14


class VofPhysicsError(ValueError):
    """Raised when a physical setting is invalid or outside the model."""


def _positive(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise VofPhysicsError(f"{name} must be finite and positive")
    return number


def finite_depth_wavelength(
    period_s: float,
    depth_m: float,
    gravity: float = 9.81,
) -> float:
    """Return the linear-dispersion wavelength for finite water depth."""
    period = _positive("wave_period_s", period_s)
    depth = _positive("water_depth_m", depth_m)
    gravity = _positive("gravity", gravity)
    omega = 2.0 * math.pi / period

    def residual(wavenumber: float) -> float:
        return (
            gravity * wavenumber * math.tanh(wavenumber * depth)
            - omega * omega
        )

    lower = 1.0e-9
    upper = max(omega * omega / gravity, 1.0e-9)
    while residual(upper) < 0.0:
        upper *= 2.0
    for _ in range(80):
        middle = 0.5 * (lower + upper)
        if residual(middle) > 0.0:
            upper = middle
        else:
            lower = middle
    return 2.0 * math.pi / (0.5 * (lower + upper))


@dataclass(frozen=True)
class VofPhysicsSettings:
    """One validated set of environmental and operating-point inputs."""

    wind_ms: float = 11.4
    rpm: float = 12.0
    end_time_s: float = 2.0
    initial_delta_t_s: float = 0.02
    wave_height_m: float = 2.0
    wave_period_s: float = 8.0
    water_depth_m: float = 320.0
    rho_water_kg_m3: float = 1025.0
    rho_air_kg_m3: float = 1.225
    gravity_m_s2: float = 9.81
    max_co: float = 1.0
    max_alpha_co: float = 0.8

    def __post_init__(self) -> None:
        for name in (
            "wind_ms",
            "rpm",
            "end_time_s",
            "initial_delta_t_s",
            "wave_height_m",
            "wave_period_s",
            "water_depth_m",
            "rho_water_kg_m3",
            "rho_air_kg_m3",
            "gravity_m_s2",
            "max_co",
            "max_alpha_co",
        ):
            _positive(name, getattr(self, name))
        if self.initial_delta_t_s > 0.1:
            raise VofPhysicsError("initial_delta_t_s must not exceed 0.1 s")
        if self.wave_height_m >= 2.0 * self.water_depth_m:
            raise VofPhysicsError(
                "wave_height_m must be smaller than twice water_depth_m"
            )
        if self.steepness > MAX_STOKES5_STEEPNESS + 1.0e-12:
            raise VofPhysicsError(
                "Stokes5 wave steepness exceeds 0.14; reduce wave_height_m "
                "or increase wave_period_s"
            )

    @property
    def wavelength_m(self) -> float:
        return finite_depth_wavelength(
            self.wave_period_s,
            self.water_depth_m,
            self.gravity_m_s2,
        )

    @property
    def steepness(self) -> float:
        return math.pi * self.wave_height_m / self.wavelength_m

    def ui_summary(self) -> str:
        return (
            f"{TURBULENCE_MODEL} · {MULTIPHASE_MODEL} · {WAVE_THEORY}"
            f" · {ROTOR_MODEL} · {MOTION_MODEL}\n"
            f"U={self.wind_ms:g} m/s · Ω={self.rpm:g} rpm"
            f" · Hs={self.wave_height_m:g} m"
            f" · T={self.wave_period_s:g} s"
            f" · λ={self.wavelength_m:.1f} m\n"
            f"t={self.end_time_s:g} s · 初始 Δt={self.initial_delta_t_s:g} s"
            f" · 水深={self.water_depth_m:g} m"
            f" · Co={self.max_co:g}"
        )

    def worker_payload(self) -> dict[str, Any]:
        return {
            "wind": float(self.wind_ms),
            "rpm": float(self.rpm),
            "end_time": float(self.end_time_s),
            "initial_delta_t": float(self.initial_delta_t_s),
            "wave_height": float(self.wave_height_m),
            "wave_period": float(self.wave_period_s),
            "water_depth": float(self.water_depth_m),
            "rho_water": float(self.rho_water_kg_m3),
            "rho_air": float(self.rho_air_kg_m3),
            "gravity": float(self.gravity_m_s2),
            "max_co": float(self.max_co),
            "max_alpha_co": float(self.max_alpha_co),
            "turbulence_model": TURBULENCE_MODEL,
            "multiphase_model": MULTIPHASE_MODEL,
            "wave_theory": WAVE_THEORY,
            "rotor_model": ROTOR_MODEL,
            "motion_model": MOTION_MODEL,
            "physics_contract_version": 1,
        }

    @classmethod
    def from_worker_payload(
        cls,
        payload: Mapping[str, Any],
    ) -> "VofPhysicsSettings":
        def number(name: str, default: float) -> float:
            value = payload.get(name, default)
            return default if value in (None, "") else float(value)

        return cls(
            wind_ms=number("wind", 11.4),
            rpm=number("rpm", 12.0),
            end_time_s=number("end_time", 2.0),
            initial_delta_t_s=number("initial_delta_t", 0.02),
            wave_height_m=number("wave_height", 2.0),
            wave_period_s=number("wave_period", 8.0),
            water_depth_m=number("water_depth", 320.0),
            rho_water_kg_m3=number("rho_water", 1025.0),
            rho_air_kg_m3=number("rho_air", 1.225),
            gravity_m_s2=number("gravity", 9.81),
            max_co=number("max_co", 1.0),
            max_alpha_co=number("max_alpha_co", 0.8),
        )
