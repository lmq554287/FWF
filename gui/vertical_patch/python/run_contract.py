"""Transport-neutral run contracts for desktop, API and Linux workers.

The desktop may remain the current UI during migration, but the data exchanged
between a client and a compute worker should already have one canonical shape.
This module intentionally has no Tk, OpenFOAM or Windows dependency.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .native_core import native


class RunSpecError(ValueError):
    """Raised when a client sends an invalid or unsafe run request."""


@dataclass(frozen=True)
class ResourceRequest:
    cores: int
    memory_gb: float
    scratch_gb: float

    def __post_init__(self) -> None:
        if int(self.cores) <= 0:
            raise RunSpecError("resource cores must be positive")
        for name, value in (
            ("resource memory_gb", self.memory_gb),
            ("resource scratch_gb", self.scratch_gb),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise RunSpecError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ResourceCapacity:
    """Resources available to the scheduler after safety reserves."""

    cores: int
    memory_gb: float
    scratch_gb: float

    def __post_init__(self) -> None:
        if int(self.cores) < 0:
            raise RunSpecError("resource capacity cores must not be negative")
        for name, value in (
            ("resource capacity memory_gb", self.memory_gb),
            ("resource capacity scratch_gb", self.scratch_gb),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise RunSpecError(f"{name} must be finite and non-negative")

    def fits(self, request: ResourceRequest) -> bool:
        return (
            int(request.cores) <= int(self.cores)
            and float(request.memory_gb) <= float(self.memory_gb)
            and float(request.scratch_gb) <= float(self.scratch_gb)
        )


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise RunSpecError(f"{name} must be finite and positive")
    return value


@dataclass(frozen=True)
class RunSpec:
    """One immutable CFD run request shared by every future transport."""

    wind_ms: float = 11.4
    rpm: float = 12.0
    end_time_s: float = 2.0
    initial_delta_t_s: float = 0.02
    shape: str = "spar"
    diameter_m: float = 9.4
    draft_m: float = 120.0
    mesh_level: int = 2
    target_cells: int = 930_000
    rotor_radius_m: float = 63.0
    hub_height_m: float = 90.0
    blade_chord_scale: float = 1.0
    blade_thickness_scale: float = 1.0
    tower_diameter_scale: float = 1.0
    hub_radius_m: float = 1.8
    ranks: int = 4
    motion: bool = True
    local_inflow: bool = True
    abl: bool = True
    wave_height_m: float | None = None
    wave_period_s: float | None = None
    water_depth_m: float = 320.0
    current_ms: float = 0.0
    model_version: str = "nrel5mw-unified-v1"

    def __post_init__(self) -> None:
        _positive("wind_ms", self.wind_ms)
        _positive("rpm", self.rpm)
        _positive("end_time_s", self.end_time_s)
        _positive("initial_delta_t_s", self.initial_delta_t_s)
        _positive("diameter_m", self.diameter_m)
        _positive("draft_m", self.draft_m)
        _positive("target_cells", self.target_cells)
        _positive("water_depth_m", self.water_depth_m)
        if not 20.0 <= float(self.rotor_radius_m) <= 140.0:
            raise RunSpecError("rotor_radius_m must be between 20 and 140")
        if not 25.0 <= float(self.hub_height_m) <= 220.0:
            raise RunSpecError("hub_height_m must be between 25 and 220")
        if not 0.8 <= float(self.hub_radius_m) <= 5.0:
            raise RunSpecError("hub_radius_m must be between 0.8 and 5.0")
        for name in (
            "blade_chord_scale",
            "blade_thickness_scale",
            "tower_diameter_scale",
        ):
            if not 0.5 <= float(getattr(self, name)) <= 1.5:
                raise RunSpecError(f"{name} must be between 0.5 and 1.5")
        if self.shape not in {"spar", "semi", "barge"}:
            raise RunSpecError(f"unsupported platform shape: {self.shape}")
        if not 1 <= int(self.mesh_level) <= 3:
            raise RunSpecError("mesh_level must be between 1 and 3")
        if not 1 <= int(self.ranks) <= 64:
            raise RunSpecError("ranks must be between 1 and 64")
        for name in ("wave_height_m", "wave_period_s"):
            value = getattr(self, name)
            if value is not None:
                _positive(name, value)
        if not math.isfinite(float(self.current_ms)):
            raise RunSpecError("current_ms must be finite")
        if not str(self.model_version).strip():
            raise RunSpecError("model_version must not be empty")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "geometry": {
                "shape": self.shape,
                "diameter_m": float(self.diameter_m),
                "draft_m": float(self.draft_m),
                "mesh_level": int(self.mesh_level),
            },
            "turbine": {
                "rotor_radius_m": float(self.rotor_radius_m),
                "hub_height_m": float(self.hub_height_m),
                "hub_radius_m": float(self.hub_radius_m),
                "blade_chord_scale": float(self.blade_chord_scale),
                "blade_thickness_scale": float(self.blade_thickness_scale),
                "tower_diameter_scale": float(self.tower_diameter_scale),
            },
            "physics": {
                "wind_ms": float(self.wind_ms),
                "rpm": float(self.rpm),
                "end_time_s": float(self.end_time_s),
                "initial_delta_t_s": float(self.initial_delta_t_s),
                "wave_height_m": self.wave_height_m,
                "wave_period_s": self.wave_period_s,
                "water_depth_m": float(self.water_depth_m),
                "current_ms": float(self.current_ms),
                "motion": bool(self.motion),
                "local_inflow": bool(self.local_inflow),
                "abl": bool(self.abl),
            },
            "mesh": {"target_cells": int(self.target_cells)},
            "execution": {"ranks": int(self.ranks)},
        }

    def idempotency_key(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def worker_payload(self) -> dict[str, Any]:
        """Existing vof_input.json-compatible payload for the current worker."""
        return {
            "wind": float(self.wind_ms),
            "rpm": float(self.rpm),
            "end_time": float(self.end_time_s),
            "initial_delta_t": float(self.initial_delta_t_s),
            "cores": int(self.ranks),
            "shape": self.shape,
            "diameter": float(self.diameter_m),
            "draft": float(self.draft_m),
            "mesh_level": int(self.mesh_level),
            "target_cells": int(self.target_cells),
            "rotor_radius": float(self.rotor_radius_m),
            "hub_height": float(self.hub_height_m),
            "hub_radius": float(self.hub_radius_m),
            "blade_chord_scale": float(self.blade_chord_scale),
            "blade_thickness_scale": float(self.blade_thickness_scale),
            "tower_diameter_scale": float(self.tower_diameter_scale),
            "turbine_signature": hashlib.sha256(
                json.dumps(
                    {
                        "rotor_radius": float(self.rotor_radius_m),
                        "hub_height": float(self.hub_height_m),
                        "hub_radius": float(self.hub_radius_m),
                        "blade_chord_scale": float(self.blade_chord_scale),
                        "blade_thickness_scale": float(
                            self.blade_thickness_scale
                        ),
                        "tower_diameter_scale": float(
                            self.tower_diameter_scale
                        ),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:16],
            "motion": bool(self.motion),
            "local_inflow": bool(self.local_inflow),
            "abl": bool(self.abl),
            "wave_height": self.wave_height_m,
            "wave_period": self.wave_period_s,
            "water_depth": float(self.water_depth_m),
            "current": float(self.current_ms),
            "model_version": self.model_version,
        }

    def resource_request(self) -> ResourceRequest:
        """Conservative local estimate until per-case profiling is recorded."""
        cells = float(self.target_cells)
        return ResourceRequest(
            cores=int(self.ranks),
            memory_gb=max(2.5, 1.5 + cells * 2.0e-6),
            scratch_gb=max(2.0, 0.75 + cells * 3.0e-6),
        )

    @classmethod
    def from_worker_payload(cls, payload: Mapping[str, Any]) -> "RunSpec":
        """Restore the immutable spec from a current or future worker snapshot."""

        def optional_number(name: str) -> float | None:
            value = payload.get(name)
            return None if value in (None, "") else float(value)

        return cls(
            wind_ms=float(payload.get("wind", 11.4)),
            rpm=float(payload.get("rpm", 12.0)),
            end_time_s=float(payload.get("end_time", 2.0)),
            initial_delta_t_s=float(payload.get("initial_delta_t", 0.02)),
            shape=str(payload.get("shape", "spar")),
            diameter_m=float(payload.get("diameter", 9.4)),
            draft_m=float(payload.get("draft", 120.0)),
            mesh_level=int(payload.get("mesh_level", 2)),
            target_cells=int(payload.get("target_cells", 930_000)),
            rotor_radius_m=float(payload.get("rotor_radius", 63.0)),
            hub_height_m=float(payload.get("hub_height", 90.0)),
            hub_radius_m=float(payload.get("hub_radius", 1.8)),
            blade_chord_scale=float(payload.get("blade_chord_scale", 1.0)),
            blade_thickness_scale=float(
                payload.get("blade_thickness_scale", 1.0)
            ),
            tower_diameter_scale=float(
                payload.get("tower_diameter_scale", 1.0)
            ),
            ranks=int(payload.get("cores", 4)),
            motion=bool(payload.get("motion", True)),
            local_inflow=bool(payload.get("local_inflow", True)),
            abl=bool(payload.get("abl", True)),
            wave_height_m=optional_number("wave_height"),
            wave_period_s=optional_number("wave_period"),
            water_depth_m=float(payload.get("water_depth", 320.0)),
            current_ms=float(payload.get("current", 0.0) or 0.0),
            model_version=str(payload.get("model_version", "nrel5mw-unified-v1")),
        )

    @classmethod
    def from_canonical_payload(cls, payload: Mapping[str, Any]) -> "RunSpec":
        geometry = payload.get("geometry")
        physics = payload.get("physics")
        mesh = payload.get("mesh")
        turbine = payload.get("turbine", {})
        execution = payload.get("execution")
        if not all(
            isinstance(section, Mapping)
            for section in (geometry, physics, mesh, execution)
        ):
            raise RunSpecError("canonical payload has missing sections")
        assert isinstance(geometry, Mapping)
        assert isinstance(physics, Mapping)
        assert isinstance(mesh, Mapping)
        assert isinstance(execution, Mapping)
        return cls(
            wind_ms=float(physics["wind_ms"]),
            rpm=float(physics["rpm"]),
            end_time_s=float(physics["end_time_s"]),
            initial_delta_t_s=float(physics.get("initial_delta_t_s", 0.02)),
            shape=str(geometry["shape"]),
            diameter_m=float(geometry["diameter_m"]),
            draft_m=float(geometry["draft_m"]),
            mesh_level=int(geometry["mesh_level"]),
            target_cells=int(mesh["target_cells"]),
            rotor_radius_m=float(turbine.get("rotor_radius_m", 63.0)),
            hub_height_m=float(turbine.get("hub_height_m", 90.0)),
            hub_radius_m=float(turbine.get("hub_radius_m", 1.8)),
            blade_chord_scale=float(turbine.get("blade_chord_scale", 1.0)),
            blade_thickness_scale=float(
                turbine.get("blade_thickness_scale", 1.0)
            ),
            tower_diameter_scale=float(
                turbine.get("tower_diameter_scale", 1.0)
            ),
            ranks=int(execution["ranks"]),
            motion=bool(physics.get("motion", True)),
            local_inflow=bool(physics.get("local_inflow", True)),
            abl=bool(physics.get("abl", True)),
            wave_height_m=(
                None
                if physics.get("wave_height_m") is None
                else float(physics["wave_height_m"])
            ),
            wave_period_s=(
                None
                if physics.get("wave_period_s") is None
                else float(physics["wave_period_s"])
            ),
            water_depth_m=float(physics.get("water_depth_m", 320.0)),
            current_ms=float(physics.get("current_ms", 0.0)),
            model_version=str(payload.get("model_version", "nrel5mw-unified-v1")),
        )


@dataclass(frozen=True)
class ComputePlan:
    ranks_per_case: int
    concurrent_cases: int
    cores_reserved: int
    memory_reserved_gb: float


def plan_compute(
    *,
    physical_cores: int,
    memory_gb: float,
    requested_ranks: int,
    memory_per_case_gb: float,
    max_ranks_per_case: int = 32,
    reserve_cores: int = 1,
    reserve_memory_gb: float = 3.0,
) -> ComputePlan:
    """Choose a safe maximum concurrency without nested oversubscription.

    MPI ranks parallelise one case. Independent parameter points run as separate
    cases; their count is bounded by both remaining physical cores and memory.
    """
    try:
        planned = native().plan_compute(
            physical_cores=physical_cores,
            memory_gb=memory_gb,
            requested_ranks=requested_ranks,
            memory_per_case_gb=memory_per_case_gb,
            max_ranks_per_case=max_ranks_per_case,
            reserve_cores=reserve_cores,
            reserve_memory_gb=reserve_memory_gb,
        )
    except Exception as error:
        raise RunSpecError(str(error)) from error
    return ComputePlan(
        ranks_per_case=int(planned["ranks_per_case"]),
        concurrent_cases=int(planned["concurrent_cases"]),
        cores_reserved=int(planned["cores_reserved"]),
        memory_reserved_gb=float(planned["memory_reserved_gb"]),
    )


def local_resource_capacity(
    scratch_path: str | Path,
    *,
    reserve_cores: int = 1,
    reserve_memory_gb: float = 3.0,
    reserve_scratch_gb: float = 10.0,
    scratch_fraction: float = 0.90,
) -> ResourceCapacity:
    """Read current host limits and retain headroom for the UI and OS."""
    system = native().system_capacity()
    disk = native().disk_capacity(scratch_path)
    gib = 1024.0**3
    return ResourceCapacity(
        cores=max(0, int(system["physical_cores"]) - int(reserve_cores)),
        memory_gb=max(
            0.0,
            float(system["available_memory_gb"]) - float(reserve_memory_gb),
        ),
        scratch_gb=max(
            0.0,
            float(disk["available_bytes"]) / gib * float(scratch_fraction)
            - float(reserve_scratch_gb),
        ),
    )


def parameter_grid(
    dimensions: Mapping[str, Sequence[Any]],
) -> list[dict[str, Any]]:
    """Expand independent sweep dimensions in native, stable Cartesian order."""
    if not dimensions:
        return [{}]
    names = list(dimensions)
    values: list[Sequence[float]] = []
    for name in names:
        candidates = tuple(dimensions[name])
        if not candidates:
            raise RunSpecError(f"parameter dimension {name!r} is empty")
        try:
            values.append(tuple(float(value) for value in candidates))
        except (TypeError, ValueError) as error:
            raise RunSpecError(
                f"parameter dimension {name!r} must be numeric"
            ) from error
    native_rows = native().cartesian_grid(values)
    return [
        dict(zip(names, combination, strict=True))
        for combination in native_rows
    ]


def build_vof_run_key(
    *,
    wind: float,
    rpm: float,
    end_time: float,
    shape: str,
    diameter: float,
    draft: float,
    mesh_level: int,
    target_cells: int,
    case_revision: str,
    generator_revision: str,
    motion: bool = True,
    local_inflow: bool = True,
    abl: bool = True,
    current: float = 0.0,
    wave_height: float | None = None,
    wave_period: float | None = None,
    initial_delta_t: float | None = None,
    turbine_revision: str = "",
) -> str:
    """Build the single canonical identity for a coupled VOF run."""
    generator_identity = (
        generator_revision
        if not turbine_revision
        else f"{generator_revision}@{turbine_revision}"
    )
    if initial_delta_t is not None:
        generator_identity += f"@dt{float(initial_delta_t):g}"
    return native().vof_run_key(
        wind=wind,
        rpm=rpm,
        end_time=end_time,
        shape=shape,
        diameter=diameter,
        draft=draft,
        mesh_level=mesh_level,
        target_cells=target_cells,
        case_revision=case_revision,
        generator_revision=generator_identity,
        motion=motion,
        local_inflow=local_inflow,
        abl=abl,
        current=current,
        wave_height=wave_height,
        wave_period=wave_period,
    )


def vof_run_key_matches(actual: str, expected: str) -> bool:
    """Return true only when both keys identify the same complete run."""
    if actual == expected:
        return True
    # Pre-physics-key results remain readable when the current UI still uses
    # the same defaults. New writes always use the complete key.
    legacy_prefix = "|".join(expected.split("|")[:11])
    return bool(legacy_prefix) and actual == legacy_prefix
