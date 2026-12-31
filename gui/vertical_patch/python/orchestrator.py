from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .c_core import CCore, FwtConfig, FwtPidConfig, FwtPidState


SCALE = np.array([1.0, 1.0, 0.01, 1.0, 1.0, 0.01, 0.1])


def aitken_relaxation(
    residual: np.ndarray,
    previous_residual: np.ndarray | None,
    previous_relaxation: float,
    lower: float,
    upper: float,
) -> float:
    if previous_residual is None:
        return 1.0
    delta = residual - previous_residual
    denominator = float(np.dot(delta, delta))
    if denominator <= 1e-18:
        return float(np.clip(previous_relaxation, lower, upper))
    value = -previous_relaxation * float(np.dot(previous_residual, delta)) / denominator
    return float(np.clip(value, lower, upper))


def initial_rotor_speed(config: dict[str, Any]) -> float:
    rotor = config["rotor"]
    env = config["environment"]
    target = rotor["tsr_opt"] * max(env["wind_speed"], 0.0) / rotor["radius"]
    return float(
        np.clip(
            target,
            rotor["min_omega_rpm"] * 2.0 * math.pi / 60.0,
            rotor["rated_omega_rpm"] * 2.0 * math.pi / 60.0,
        )
    )


def pitch_pid_config(rotor: dict[str, Any]) -> FwtPidConfig:
    """Build the LabVIEW-style PID configuration for blade pitch.

    The NI "PID Advanced (DBL)" VI takes a proportional gain Kc and integral
    and derivative times in minutes.  Legacy configs that stored parallel
    gains (pitch_kp/pitch_ki/pitch_kd) are converted exactly:
    Ki = Kc/(Ti*60) and Kd = Kc*Td*60.
    """
    config = FwtPidConfig()
    kc = float(rotor.get("pitch_kc", rotor.get("pitch_kp", 25.0)))
    if "pitch_ti_min" in rotor:
        ti_min = float(rotor["pitch_ti_min"])
    else:
        ki = float(rotor.get("pitch_ki", 1.5))
        ti_min = kc / (ki * 60.0) if ki > 0.0 and kc > 0.0 else 0.0
    if "pitch_td_min" in rotor:
        td_min = float(rotor["pitch_td_min"])
    else:
        kd = float(rotor.get("pitch_kd", 3.0))
        td_min = kd / (kc * 60.0) if kd > 0.0 and kc > 0.0 else 0.0

    config.kc = kc
    config.ti_min = ti_min
    config.td_min = td_min
    config.beta = float(rotor.get("pitch_beta", 1.0))
    config.gamma = float(rotor.get("pitch_gamma", 0.0))
    config.alpha = float(rotor.get("pitch_alpha", 1.0))
    config.linearity = float(rotor.get("pitch_linearity", 1.0))
    config.out_min = 0.0
    config.out_max = float(rotor["pitch_max_deg"])
    config.integral_min = 0.0
    config.integral_max = float(
        rotor.get("pitch_integral_limit_deg", rotor["pitch_max_deg"])
    )
    return config


def simulate(config: dict[str, Any], core: CCore | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    core = core or CCore()
    c_config: FwtConfig = core.build_config(config)
    dt = float(config["time"]["dt"])
    steps = int(round(float(config["time"]["duration"]) / dt))
    max_iter = int(config["time"]["max_iter"])
    tolerance = float(config["time"]["tol"])
    relax_min = float(config["time"]["relax_min"])
    relax_max = float(config["time"]["relax_max"])

    state = np.zeros(7)
    state[6] = initial_rotor_speed(config)
    pid_state = FwtPidState()
    core.pid_reset(pid_state)
    pitch_command = 0.0
    rotor_config = config["rotor"]
    pitch_pid = pitch_pid_config(rotor_config)
    rated_power = float(rotor_config["rated_power"])
    rated_wind = float(config["environment"]["wind_speed"])
    time = 0.0
    history: list[dict[str, float]] = []
    iterations: list[int] = []

    for _ in range(steps):
        f0, _ = core.derivatives(c_config, time, state, pitch_command)
        predicted = state + dt * f0
        target = predicted
        candidate = predicted.copy()
        previous_residual: np.ndarray | None = None
        relaxation = 1.0
        converged = False
        iteration = 1

        # `iteration` is consumed after the loop, not inside it.
        for iteration in range(1, max_iter + 1):  # noqa: B007
            try:
                f1, _ = core.derivatives(c_config, time + dt, candidate, pitch_command)
            except RuntimeError:
                candidate = state + dt * f0
                break
            target = state + 0.5 * dt * (f0 + f1)
            residual = target - candidate
            error = float(np.linalg.norm(residual / SCALE))
            if error < tolerance:
                converged = True
                break
            relaxation = aitken_relaxation(
                residual,
                previous_residual,
                relaxation,
                relax_min,
                relax_max,
            )
            candidate = candidate + relaxation * residual
            previous_residual = residual.copy()

        if not converged:
            candidate = target
        candidate = np.asarray(candidate, dtype=float)
        candidate[0] = np.clip(candidate[0], -200.0, 200.0)
        candidate[1] = np.clip(candidate[1], -50.0, 50.0)
        candidate[2] = np.clip(candidate[2], -0.6, 0.6)
        candidate[3] = np.clip(candidate[3], -10.0, 10.0)
        candidate[4] = np.clip(candidate[4], -10.0, 10.0)
        candidate[5] = np.clip(candidate[5], -2.0, 2.0)
        candidate[6] = np.clip(candidate[6], 0.0, 2.0 * config["rotor"]["rated_omega_rpm"] * 2.0 * math.pi / 60.0)
        state = candidate
        time += dt
        iterations.append(iteration)

        _, out = core.derivatives(c_config, time, state, pitch_command)
        history.append(
            {
                "time": time,
                "surge": state[0],
                "heave": state[1],
                "pitch_deg": math.degrees(state[2]),
                "surge_velocity": state[3],
                "heave_velocity": state[4],
                "pitch_rate_deg_s": math.degrees(state[5]),
                "rotor_rpm": state[6] * 60.0 / (2.0 * math.pi),
                "wind_hub": out["wind_hub"],
                "wave_elevation": out["wave_elevation"],
                "thrust_kN": out["thrust"] / 1e3,
                "power_MW": out["power"] / 1e6,
                "pitch_command_deg": out["pitch_deg"],
                "tsr": out["tsr"],
                "cp": out["cp"],
                "ct": out["ct"],
                "mooring_tension_MN": out["mooring_tension"] / 1e6,
                "convergence_iterations": iteration,
            }
        )

        if out["wind_hub"] > rated_wind or out["power"] > 0.98 * rated_power:
            normalized_error_measurement = 1.0 - out["power"] / rated_power
            pitch_command = core.pid_adv_step(
                pid_state,
                pitch_pid,
                0.0,
                normalized_error_measurement,
                True,
                0.0,
                dt,
            )
        else:
            pitch_command = 0.0
            core.pid_reset(pid_state)

    frame = pd.DataFrame(history)
    summary = {
        "model": "concept-level 3-DOF floating wind turbine (C core)",
        "duration_s": config["time"]["duration"],
        "dt_s": dt,
        "mean_convergence_iterations": float(np.mean(iterations)),
        "max_convergence_iterations": int(np.max(iterations)),
        "surge_min_m": float(frame["surge"].min()),
        "surge_max_m": float(frame["surge"].max()),
        "heave_min_m": float(frame["heave"].min()),
        "heave_max_m": float(frame["heave"].max()),
        "pitch_min_deg": float(frame["pitch_deg"].min()),
        "pitch_max_deg": float(frame["pitch_deg"].max()),
        "mean_power_MW": float(frame["power_MW"].mean()),
        "max_thrust_kN": float(frame["thrust_kN"].max()),
        "max_mooring_tension_MN": float(frame["mooring_tension_MN"].max()),
        "max_pitch_command_deg": float(frame["pitch_command_deg"].max()),
        "config": config,
    }
    return frame, summary


def save_results(
    frame: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: str | Path,
    stem: str | None = None,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_name = f"time_history_{stem}.csv" if stem else "time_history.csv"
    json_name = f"summary_{stem}.json" if stem else "summary.json"
    frame.to_csv(output / csv_name, index=False, encoding="utf-8-sig")
    (output / json_name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
