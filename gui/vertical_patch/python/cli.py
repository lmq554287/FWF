from __future__ import annotations

import argparse
from pathlib import Path

from .config import deep_update, load_config
from .orchestrator import save_results, simulate
from .plotting import plot_history


def main() -> None:
    parser = argparse.ArgumentParser(description="Floating wind framework CLI")
    parser.add_argument("--config", default="configs/oc3_hywind.json")
    parser.add_argument("--out", default="results/cli")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--dt", type=float)
    args = parser.parse_args()

    config = load_config(args.config)
    overrides = {}
    if args.duration is not None or args.dt is not None:
        overrides["time"] = {}
        if args.duration is not None:
            overrides["time"]["duration"] = args.duration
        if args.dt is not None:
            overrides["time"]["dt"] = args.dt
        config = deep_update(config, overrides)

    frame, summary = simulate(config)
    save_results(frame, summary, args.out)
    plot = plot_history(frame, args.out)
    print(f"results: {Path(args.out).resolve()}")
    print(f"plot:    {plot.resolve()}")
    print(
        f"surge {summary['surge_min_m']:.2f}..{summary['surge_max_m']:.2f} m, "
        f"heave {summary['heave_min_m']:.2f}..{summary['heave_max_m']:.2f} m, "
        f"pitch {summary['pitch_min_deg']:.2f}..{summary['pitch_max_deg']:.2f} deg, "
        f"mean power {summary['mean_power_MW']:.2f} MW"
    )
    print(
        f"coupling iterations: mean {summary['mean_convergence_iterations']:.2f}, "
        f"max {summary['max_convergence_iterations']}"
    )


if __name__ == "__main__":
    main()
