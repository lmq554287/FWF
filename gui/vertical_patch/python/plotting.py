from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_history(
    frame: pd.DataFrame,
    output_dir: str | Path,
    filename: str = "time_series.png",
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)

    axes[0, 0].plot(frame["time"], frame["surge"], label="surge")
    axes[0, 0].plot(frame["time"], frame["heave"], label="heave")
    axes[0, 0].set_ylabel("displacement [m]")
    axes[0, 0].legend()
    axes[0, 1].plot(frame["time"], frame["pitch_deg"], color="tab:orange")
    axes[0, 1].set_ylabel("pitch [deg]")
    axes[1, 0].plot(frame["time"], frame["thrust_kN"], color="tab:red")
    axes[1, 0].set_ylabel("thrust [kN]")
    axes[1, 1].plot(frame["time"], frame["power_MW"], color="tab:green")
    axes[1, 1].axhline(5.0, color="gray", linestyle="--", linewidth=1)
    axes[1, 1].set_ylabel("power [MW]")
    axes[2, 0].plot(frame["time"], frame["rotor_rpm"], color="tab:blue")
    axes[2, 0].set_ylabel("rotor speed [rpm]")
    axes[2, 0].set_xlabel("time [s]")
    axes[2, 1].plot(frame["time"], frame["mooring_tension_MN"], color="tab:brown")
    axes[2, 1].set_ylabel("mooring tension [MN]")
    axes[2, 1].set_xlabel("time [s]")

    for axis in axes.ravel():
        axis.grid(True, alpha=0.3)
    fig.suptitle("Floating wind framework — C core response")
    path = output / filename
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
