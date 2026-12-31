"""Container-side adapter used by the standalone Tk GUI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from python.linux_solver import _monitor, _new_case, _spawn_supervisor
from python.result_archive import archive_completed_case
from python.run_contract import RunSpec


def _optional_float(value: object) -> float | None:
    if value in (None, "", "auto"):
        return None
    return float(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    payload = json.loads(args.request.read_text(encoding="utf-8"))
    spec = RunSpec(
        wind_ms=float(payload["wind"]),
        rpm=float(payload["rpm"]),
        end_time_s=float(payload["end_time"]),
        initial_delta_t_s=float(payload["initial_dt"]),
        shape=str(payload["shape"]),
        diameter_m=float(payload["diameter"]),
        draft_m=float(payload["draft"]),
        mesh_level=int(payload.get("mesh_level", 2)),
        target_cells=int(payload["target_cells"]),
        ranks=int(payload["ranks"]),
        motion=bool(payload.get("motion", True)),
        local_inflow=bool(payload.get("local_inflow", True)),
        abl=bool(payload.get("abl", True)),
        wave_height_m=_optional_float(payload.get("wave_height")),
        wave_period_s=_optional_float(payload.get("wave_period")),
        water_depth_m=float(payload["water_depth"]),
        current_ms=float(payload.get("current", 0.0) or 0.0),
    )
    output_root = Path(
        payload.get("output_root")
        or str(Path.home() / "FWF" / "data" / "results")
    ).expanduser()
    case = _new_case(output_root, spec)
    print(f"CASE_DIR={case}", flush=True)
    print(f"RUN_KEY={spec.idempotency_key()}", flush=True)
    if args.dry_run:
        print("DRY_RUN_COMPLETE", flush=True)
        return 0
    process = _spawn_supervisor(case)
    code = _monitor(case, process)
    if code == 0:
        archive_completed_case(case, output_root / "history")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

