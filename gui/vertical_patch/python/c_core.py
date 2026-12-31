from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any

CONFIG_FIELDS = [
    "wind_speed",
    "wind_shear_alpha",
    "wave_height",
    "wave_period",
    "water_depth",
    "rho_water",
    "rho_air",
    "gravity",
    "rotor_radius",
    "hub_height",
    "tsr_opt",
    "rated_omega",
    "min_omega",
    "cut_in",
    "cut_out",
    "pitch_max_deg",
    "pitch_gain_deg_per_ms",
    "rotor_tau",
    "platform_mass",
    "inertia_y",
    "diameter",
    "draft",
    "z_cg",
    "z_cb",
    "metacentric_height",
    "added_mass_surge",
    "added_mass_heave",
    "added_inertia_pitch",
    "damping_surge",
    "damping_heave",
    "damping_pitch",
    "drag_coefficient",
    "wave_force_factor",
    "displaced_volume",
    "waterplane_area",
    "wetted_area",
    "drag_area",
    "mooring_k_surge",
    "mooring_k_heave",
    "mooring_k_pitch",
    "mooring_c_surge",
    "mooring_c_heave",
    "mooring_c_pitch",
]

OUTPUT_FIELDS = [
    "thrust",
    "power",
    "pitch_deg",
    "tsr",
    "cp",
    "ct",
    "wind_hub",
    "wave_elevation",
    "mooring_tension",
    "omega_cmd",
]


STATE_DIM = 7


class FwtConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in CONFIG_FIELDS]


class FwtOutputs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in OUTPUT_FIELDS]


class FwtPidState(ctypes.Structure):
    _fields_ = [
        ("integral", ctypes.c_double),
        ("previous_measurement", ctypes.c_double),
        ("previous_setpoint", ctypes.c_double),
        ("filtered_derivative", ctypes.c_double),
        ("sample_time", ctypes.c_double),
        ("output", ctypes.c_double),
        ("auto_mode", ctypes.c_int),
        ("initialized", ctypes.c_int),
    ]


class FwtPidConfig(ctypes.Structure):
    _fields_ = [
        ("kc", ctypes.c_double),
        ("ti_min", ctypes.c_double),
        ("td_min", ctypes.c_double),
        ("beta", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("alpha", ctypes.c_double),
        ("linearity", ctypes.c_double),
        ("out_min", ctypes.c_double),
        ("out_max", ctypes.c_double),
        ("integral_min", ctypes.c_double),
        ("integral_max", ctypes.c_double),
    ]


class CCore:
    def __init__(self, dll_path: str | Path | None = None):
        if dll_path is None:
            dll_path = Path(__file__).resolve().parents[1] / "c_core" / "fwt_core.dll"
        self.dll_path = Path(dll_path)
        if not self.dll_path.exists():
            raise FileNotFoundError(
                f"C core DLL not found: {self.dll_path}. Run build_core.bat first."
            )
        self.lib = ctypes.CDLL(str(self.dll_path))
        self.lib.fwt_derivatives.argtypes = [
            ctypes.POINTER(FwtConfig),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(FwtOutputs),
        ]
        self.lib.fwt_derivatives.restype = ctypes.c_int
        self.lib.fwt_pid_reset.argtypes = [ctypes.POINTER(FwtPidState)]
        self.lib.fwt_pid_reset.restype = None
        self.lib.fwt_pid_step.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(FwtPidState),
        ]
        self.lib.fwt_pid_step.restype = ctypes.c_double
        self.lib.fwt_pid_adv_step.argtypes = [
            ctypes.POINTER(FwtPidState),
            ctypes.POINTER(FwtPidConfig),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self.lib.fwt_pid_adv_step.restype = ctypes.c_double
        self.lib.fwt_pid_state_size.restype = ctypes.c_size_t
        self.lib.fwt_pid_config_size.restype = ctypes.c_size_t
        self.lib.fwt_state_dimension.restype = ctypes.c_size_t
        self.lib.fwt_config_size.restype = ctypes.c_size_t
        self.lib.fwt_outputs_size.restype = ctypes.c_size_t
        self._verify_abi()

    def _verify_abi(self) -> None:
        """Fail loudly if the header and the ctypes mirrors ever drift apart.

        A silent mismatch here means Python and C disagree about where a
        struct ends, which is exactly how a memory-corrupting write starts.
        """
        checks = (
            (
                "FwtConfig",
                ctypes.sizeof(FwtConfig),
                int(self.lib.fwt_config_size()),
            ),
            (
                "FwtOutputs",
                ctypes.sizeof(FwtOutputs),
                int(self.lib.fwt_outputs_size()),
            ),
            (
                "FwtPidState",
                ctypes.sizeof(FwtPidState),
                int(self.lib.fwt_pid_state_size()),
            ),
            (
                "FwtPidConfig",
                ctypes.sizeof(FwtPidConfig),
                int(self.lib.fwt_pid_config_size()),
            ),
        )
        for name, python_size, c_size in checks:
            if python_size != c_size:
                raise RuntimeError(
                    f"C core ABI mismatch for {name}: "
                    f"ctypes={python_size} bytes, DLL={c_size} bytes. "
                    "Rebuild c_core/fwt_core.dll."
                )
        dimension = int(self.lib.fwt_state_dimension())
        if dimension != STATE_DIM:
            raise RuntimeError(
                f"C core state dimension is {dimension}, expected {STATE_DIM}."
            )

    def build_config(self, config: dict[str, Any]) -> FwtConfig:
        env = config["environment"]
        rotor = config["rotor"]
        platform = config["platform"]
        mooring = config["mooring"]
        values = {
            "wind_speed": env["wind_speed"],
            "wind_shear_alpha": env["wind_shear_alpha"],
            "wave_height": env["wave_height"],
            "wave_period": env["wave_period"],
            "water_depth": env["water_depth"],
            "rho_water": env["rho_water"],
            "rho_air": env["rho_air"],
            "gravity": env["gravity"],
            "rotor_radius": rotor["radius"],
            "hub_height": rotor["hub_height"],
            "tsr_opt": rotor["tsr_opt"],
            "rated_omega": rotor["rated_omega_rpm"] * 2.0 * math.pi / 60.0,
            "min_omega": rotor["min_omega_rpm"] * 2.0 * math.pi / 60.0,
            "cut_in": rotor["cut_in"],
            "cut_out": rotor["cut_out"],
            "pitch_max_deg": rotor["pitch_max_deg"],
            "pitch_gain_deg_per_ms": rotor["pitch_gain_deg_per_ms"],
            "rotor_tau": rotor["rotor_tau"],
            "platform_mass": platform["mass"],
            "inertia_y": platform["inertia_y"],
            "diameter": platform["diameter"],
            "draft": platform["draft"],
            "z_cg": platform["z_cg"],
            "z_cb": platform["z_cb"],
            "metacentric_height": platform["metacentric_height"],
            "added_mass_surge": platform["added_mass_surge"],
            "added_mass_heave": platform["added_mass_heave"],
            "added_inertia_pitch": platform["added_inertia_pitch"],
            "damping_surge": platform["damping_surge"],
            "damping_heave": platform["damping_heave"],
            "damping_pitch": platform["damping_pitch"],
            "drag_coefficient": platform["drag_coefficient"],
            "wave_force_factor": platform["wave_force_factor"],
            "displaced_volume": platform.get("displaced_volume", 0.0),
            "waterplane_area": platform.get("waterplane_area", 0.0),
            "wetted_area": platform.get("wetted_area", 0.0),
            "drag_area": platform.get("drag_area", 0.0),
            "mooring_k_surge": mooring["k_surge"],
            "mooring_k_heave": mooring["k_heave"],
            "mooring_k_pitch": mooring["k_pitch"],
            "mooring_c_surge": mooring["c_surge"],
            "mooring_c_heave": mooring["c_heave"],
            "mooring_c_pitch": mooring["c_pitch"],
        }
        return FwtConfig(**values)

    def derivatives(
        self,
        config: FwtConfig,
        time: float,
        state: Any,
        pitch_command_deg: float = 0.0,
    ) -> tuple[Any, dict[str, float]]:
        values = [float(value) for value in state]
        if len(values) != STATE_DIM:
            raise ValueError(
                f"state must have {STATE_DIM} entries, got {len(values)}"
            )
        state_buffer = (ctypes.c_double * STATE_DIM)(*values)
        deriv_buffer = (ctypes.c_double * STATE_DIM)()
        outputs = FwtOutputs()
        ok = self.lib.fwt_derivatives(
            ctypes.byref(config),
            ctypes.c_double(float(time)),
            state_buffer,
            ctypes.c_double(float(pitch_command_deg)),
            deriv_buffer,
            ctypes.byref(outputs),
        )
        if not ok:
            raise RuntimeError("C core rejected the state or produced a non-finite derivative")
        # numpy is imported here rather than at module scope: the desktop app
        # only needs the PID entry points and should not pay for numpy/pandas
        # at start-up.
        import numpy as np

        deriv = np.array(list(deriv_buffer), dtype=float)
        output_dict = {name: float(getattr(outputs, name)) for name in OUTPUT_FIELDS}
        return deriv, output_dict

    def pid_reset(self, state: FwtPidState) -> None:
        self.lib.fwt_pid_reset(ctypes.byref(state))

    def pid_step(
        self,
        state: FwtPidState,
        kp: float,
        ki: float,
        kd: float,
        dt: float,
        setpoint: float,
        measurement: float,
        output_min: float,
        output_max: float,
        integral_min: float,
        integral_max: float,
        derivative_filter_tau: float,
    ) -> float:
        return float(
            self.lib.fwt_pid_step(
                ctypes.c_double(kp),
                ctypes.c_double(ki),
                ctypes.c_double(kd),
                ctypes.c_double(dt),
                ctypes.c_double(setpoint),
                ctypes.c_double(measurement),
                ctypes.c_double(output_min),
                ctypes.c_double(output_max),
                ctypes.c_double(integral_min),
                ctypes.c_double(integral_max),
                ctypes.c_double(derivative_filter_tau),
                ctypes.byref(state),
            )
        )

    def pid_adv_step(
        self,
        state: FwtPidState,
        config: FwtPidConfig,
        setpoint: float,
        measurement: float,
        automatic: bool,
        manual_output: float,
        dt: float,
    ) -> float:
        return float(
            self.lib.fwt_pid_adv_step(
                ctypes.byref(state),
                ctypes.byref(config),
                ctypes.c_double(setpoint),
                ctypes.c_double(measurement),
                ctypes.c_int(1 if automatic else 0),
                ctypes.c_double(manual_output),
                ctypes.c_double(dt),
            )
        )
