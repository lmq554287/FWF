"""Container-side bridge for the VAWT GUI window."""

from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path

from python.vawt_alm_case import run_vawt_alm_case
from python.vawt_case import VawtCaseSpec, run_vawt_case, write_status
from python.vawt_coupled_case import run_vawt_coupled_case
from python.vawt_geometry import VawtRotorParameters
from python.result_archive import archive_completed_case
from python.vawt_mesh import MESH_TARGET_MIN


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    mode = str(request["mode"])
    output_root = Path(request["output_root"]).expanduser().resolve()
    case = output_root / (
        f"vawt_{datetime.now():%Y%m%d_%H%M%S}_{mode.removeprefix('vertical_')}"
    )
    case.mkdir(parents=True, exist_ok=False)
    params = VawtRotorParameters(
        blade_count=int(request["blade_count"]),
        rotor_radius=0.5 * float(request["diameter"]),
        blade_height=float(request["blade_height"]),
        chord=float(request["chord"]),
        thickness_ratio=float(request["thickness_ratio"]),
        support_level_count=int(request["support_levels"]),
        support_radius=float(request["support_radius"]),
        rotor_bottom_z=float(request["rotor_bottom"]),
        shaft_radius=float(request.get("shaft_radius", 1.0)),
        tower_base_radius=float(request.get("tower_base_radius", 2.8)),
        tower_top_radius=float(request.get("tower_top_radius", 1.6)),
        bearing_radius=float(request.get("bearing_radius", 2.1)),
        bearing_height=float(request.get("bearing_height", 3.2)),
    )
    spec = VawtCaseSpec(
        study_mode=mode,
        wind_ms=float(request["wind"]),
        wave_height_m=float(request["wave_height"]),
        wave_period_s=float(request["wave_period"]),
        rated_power_w=1_000_000.0 * float(request["rated_power_mw"]),
        target_cells=int(request["target_cells"]),
        ranks=int(request["ranks"]),
        tip_speed_ratio=float(request["tip_speed_ratio"]),
        solve_cfd=mode == "vertical_real",
        max_iterations=int(request["max_iterations"]),
        params=params,
    )
    (case / "vawt_input.json").write_text(
        json.dumps(spec.canonical_payload(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"CASE_DIR={case}", flush=True)
    print(f"RUN_KEY={spec.run_key()}", flush=True)
    if args.dry_run:
        write_status(
            case,
            state="prepared",
            mode=mode,
            stage="垂直轴参数预检完成",
            progress=1.0,
            run_key=spec.run_key(),
        )
        print("DRY_RUN_COMPLETE", flush=True)
        return 0

    def report(fraction: float, stage: str) -> None:
        print(
            f"PROGRESS={max(0.0, min(1.0, float(fraction))):.6f}|{stage}",
            flush=True,
        )

    try:
        if mode == "vertical_real":
            result = run_vawt_coupled_case(case, progress=report)
        elif mode == "vertical_alm":
            result = run_vawt_alm_case(case, progress=report)
        else:
            result = run_vawt_case(case, progress=report)
        archive_completed_case(case, output_root / "history")
        print(
            "RESULT=" + json.dumps(result, ensure_ascii=False, default=str),
            flush=True,
        )
        return 0
    except Exception as error:  # noqa: BLE001
        detail = traceback.format_exc()
        (case / "job.log").write_text(detail, encoding="utf-8")
        write_status(
            case,
            state="failed",
            mode=mode,
            stage="垂直轴计算失败",
            error=str(error),
            log=str(case / "job.log"),
            run_key=spec.run_key(),
        )
        print(f"ERROR={error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

