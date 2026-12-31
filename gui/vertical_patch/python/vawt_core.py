"""ctypes boundary for the pure-C vertical-axis turbine solver."""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


CONFIG_FIELDS = (
    "wind_speed",
    "rotor_radius",
    "blade_height",
    "chord",
    "blade_count",
    "rho_air",
    "pitch_deg",
    "tip_speed_ratio",
    "support_drag_coefficient",
    "support_area",
    "platform_pitch_deg",
    "platform_pitch_amplitude_deg",
    "wave_period",
    "rated_power_w",
    "cut_in",
    "cut_out",
)

OUTPUT_FIELDS = (
    "power_w",
    "torque_nm",
    "cp",
    "ct",
    "cq",
    "thrust_n",
    "lateral_force_n",
    "mean_normal_force_n",
    "omega_rad_s",
    "tip_speed_ms",
    "solidity",
    "tip_speed_ratio",
)

SAMPLE_FIELDS = (
    "azimuth_deg",
    "relative_velocity",
    "angle_of_attack_deg",
    "lift_coefficient",
    "drag_coefficient",
    "tangential_force",
    "normal_force",
    "torque",
    "force_x",
    "force_y",
)


class VawtConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in CONFIG_FIELDS]


class VawtOutputs(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_double) for name in OUTPUT_FIELDS),
        ("parked", ctypes.c_int),
    ]


class VawtAzimuthSample(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in SAMPLE_FIELDS]


class VawtStructuredGrid(ctypes.Structure):
    _fields_ = [
        ("minimum", ctypes.c_double * 3),
        ("maximum", ctypes.c_double * 3),
        ("nx", ctypes.c_size_t),
        ("ny", ctypes.c_size_t),
        ("nz", ctypes.c_size_t),
    ]

    @classmethod
    def create(
        cls,
        minimum: tuple[float, float, float],
        maximum: tuple[float, float, float],
        counts: tuple[int, int, int],
    ) -> "VawtStructuredGrid":
        nx, ny, nz = (int(value) for value in counts)
        if nx < 1 or ny < 1 or nz < 1:
            raise ValueError("structured grid counts must be positive")
        if any(
            not math.isfinite(float(high))
            or not math.isfinite(float(low))
            or float(high) <= float(low)
            for low, high in zip(minimum, maximum, strict=True)
        ):
            raise ValueError("structured grid bounds must be finite and increasing")
        return cls(
            minimum=(ctypes.c_double * 3)(*map(float, minimum)),
            maximum=(ctypes.c_double * 3)(*map(float, maximum)),
            nx=nx,
            ny=ny,
            nz=nz,
        )

    @property
    def cells(self) -> int:
        return int(self.nx) * int(self.ny) * int(self.nz)


class VawtFieldMapStats(ctypes.Structure):
    _fields_ = [
        ("mapped_cells", ctypes.c_size_t),
        ("field_count", ctypes.c_size_t),
        ("source_minimum", ctypes.c_double),
        ("source_maximum", ctypes.c_double),
        ("target_minimum", ctypes.c_double),
        ("target_maximum", ctypes.c_double),
        ("source_mean", ctypes.c_double),
        ("target_mean", ctypes.c_double),
        ("relative_mean_error", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class VawtSolution:
    summary: dict[str, float | int]
    azimuth_samples: tuple[dict[str, float], ...]


class VawtSolver:
    def __init__(self, dll_path: str | Path | None = None):
        path = (
            Path(dll_path)
            if dll_path is not None
            else Path(__file__).resolve().parents[1]
            / "c_core"
            / (
                "libvawt_core.so"
                if os.name == "posix"
                else "vawt_core.dll"
            )
        )
        self.dll_path = Path(path)
        if not self.dll_path.exists():
            raise FileNotFoundError(
                f"VAWT C core DLL not found: {self.dll_path}. "
                "Run build_core.bat first."
            )
        self.lib = ctypes.CDLL(str(self.dll_path))
        self.lib.vawt_solve_steady.argtypes = [
            ctypes.POINTER(VawtConfig),
            ctypes.c_size_t,
            ctypes.POINTER(VawtOutputs),
            ctypes.POINTER(VawtAzimuthSample),
        ]
        self.lib.vawt_solve_steady.restype = ctypes.c_int
        self.lib.vawt_config_size.restype = ctypes.c_size_t
        self.lib.vawt_outputs_size.restype = ctypes.c_size_t
        self.lib.vawt_sample_size.restype = ctypes.c_size_t
        self.lib.vawt_structured_grid_size.restype = ctypes.c_size_t
        self.lib.vawt_field_map_stats_size.restype = ctypes.c_size_t
        self.lib.vawt_map_structured_fields.argtypes = [
            ctypes.POINTER(VawtStructuredGrid),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(VawtStructuredGrid),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(VawtFieldMapStats),
        ]
        self.lib.vawt_map_structured_fields.restype = ctypes.c_int
        self.lib.vawt_coupled_advance_stage.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.vawt_coupled_advance_stage.restype = ctypes.c_int
        self._verify_abi()

    def _verify_abi(self) -> None:
        checks = (
            ("VawtConfig", ctypes.sizeof(VawtConfig), self.lib.vawt_config_size()),
            ("VawtOutputs", ctypes.sizeof(VawtOutputs), self.lib.vawt_outputs_size()),
            (
                "VawtAzimuthSample",
                ctypes.sizeof(VawtAzimuthSample),
                self.lib.vawt_sample_size(),
            ),
            (
                "VawtStructuredGrid",
                ctypes.sizeof(VawtStructuredGrid),
                self.lib.vawt_structured_grid_size(),
            ),
            (
                "VawtFieldMapStats",
                ctypes.sizeof(VawtFieldMapStats),
                self.lib.vawt_field_map_stats_size(),
            ),
        )
        for name, python_size, c_size in checks:
            if python_size != int(c_size):
                raise RuntimeError(
                    f"VAWT C core ABI mismatch for {name}: "
                    f"ctypes={python_size}, DLL={int(c_size)}"
                )

    @staticmethod
    def config_from_mapping(values: Mapping[str, Any]) -> VawtConfig:
        missing = [name for name in CONFIG_FIELDS if name not in values]
        if missing:
            raise ValueError(f"missing VAWT solver inputs: {', '.join(missing)}")
        config = VawtConfig(
            **{name: float(values[name]) for name in CONFIG_FIELDS}
        )
        if not (
            config.wind_speed >= 0.0
            and config.rotor_radius > 0.0
            and config.blade_height > 0.0
            and config.chord > 0.0
            and config.blade_count >= 2.0
            and config.rho_air > 0.0
            and config.tip_speed_ratio >= 0.0
        ):
            raise ValueError("VAWT solver inputs failed pre-validation")
        return config

    def solve(
        self,
        config: VawtConfig | Mapping[str, Any],
        *,
        sample_count: int = 72,
    ) -> VawtSolution:
        if isinstance(config, Mapping):
            config = self.config_from_mapping(config)
        if not 1 <= int(sample_count) <= 360:
            raise ValueError("sample_count must be between 1 and 360")
        outputs = VawtOutputs()
        sample_array = (VawtAzimuthSample * int(sample_count))()
        ok = self.lib.vawt_solve_steady(
            ctypes.byref(config),
            ctypes.c_size_t(int(sample_count)),
            ctypes.byref(outputs),
            sample_array,
        )
        if not ok:
            raise RuntimeError("VAWT C core rejected the input")
        summary: dict[str, float | int] = {
            name: float(getattr(outputs, name)) for name in OUTPUT_FIELDS
        }
        summary["parked"] = int(outputs.parked)
        for name, value in summary.items():
            if name != "parked" and not math.isfinite(float(value)):
                raise RuntimeError(f"VAWT C core returned non-finite {name}")
        samples = tuple(
            {
                name: float(getattr(sample, name))
                for name in SAMPLE_FIELDS
            }
            for sample in sample_array
        )
        return VawtSolution(summary, samples)

    def map_fields(
        self,
        source: VawtStructuredGrid,
        target: VawtStructuredGrid,
        source_values: list[float] | tuple[float, ...],
        *,
        field_count: int = 3,
    ) -> tuple[tuple[float, ...], dict[str, float | int]]:
        fields = int(field_count)
        if fields < 1:
            raise ValueError("field_count must be positive")
        expected_source = source.cells * fields
        if len(source_values) != expected_source:
            raise ValueError(
                f"source_values must contain {expected_source} entries"
            )
        source_array = (ctypes.c_double * expected_source)(*source_values)
        target_array = (ctypes.c_double * (target.cells * fields))()
        stats = VawtFieldMapStats()
        code = self.lib.vawt_map_structured_fields(
            ctypes.byref(source),
            source_array,
            ctypes.byref(target),
            ctypes.c_size_t(fields),
            target_array,
            ctypes.byref(stats),
        )
        if code == 2:
            raise RuntimeError("VAWT field mapping produced a non-finite value")
        if code != 0:
            raise RuntimeError(f"VAWT field mapping failed with code {code}")
        summary: dict[str, float | int] = {
            name: (
                int(getattr(stats, name))
                if name in {"mapped_cells", "field_count", "checksum"}
                else float(getattr(stats, name))
            )
            for name, _ctype in VawtFieldMapStats._fields_
        }
        return tuple(float(value) for value in target_array), summary

    def advance_stage(
        self,
        current_stage: int,
        *,
        gate_passed: bool,
    ) -> int | None:
        next_stage = ctypes.c_int()
        advanced = self.lib.vawt_coupled_advance_stage(
            int(current_stage),
            1 if gate_passed else 0,
            ctypes.byref(next_stage),
        )
        return int(next_stage.value) if advanced else None
