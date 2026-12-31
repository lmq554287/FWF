"""Interactive, transport-neutral Linux terminal entry point."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .openfoam_adapter import detect_openfoam
from .run_contract import RunSpec, RunSpecError
from .solver_control import prepare_resume


ROOT = Path(__file__).resolve().parents[1]
SHAPE_DEFAULTS = {
    "spar": (9.4, 120.0),
    "semi": (60.0, 24.0),
    "barge": (50.0, 14.0),
}
SUMMARY_FIELDS = (
    "thrust_N",
    "torque_Nm",
    "rotor_power_W",
    "tip_speed_ratio",
    "surge_m",
    "sway_m",
    "heave_m",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "cells",
    "quality",
    "yplus_audit_verdict",
    "yplus_median",
    "yplus_p95",
    "yplus_area_fraction_valid",
    "cp_min",
    "cp_max",
)


def _default_output_root() -> Path:
    configured = os.environ.get("FWF_DATA_ROOT")
    return Path(configured).expanduser() if configured else Path.cwd() / "results"


def _prompt(text: str, default: str) -> str:
    try:
        value = input(f"{text} [{default}]: ").strip()
    except EOFError:
        return default
    return value or default


def _prompt_text(text: str, default: str, choices: tuple[str, ...]) -> str:
    while True:
        value = _prompt(f"{text} ({'/'.join(choices)})", default).lower()
        if value in choices:
            return value
        print(f"请输入 {', '.join(choices)}")


def _prompt_float(text: str, default: float) -> float:
    while True:
        try:
            return float(_prompt(text, f"{default:g}"))
        except ValueError:
            print("请输入有效数值")


def _prompt_optional_float(text: str, default: float | None) -> float | None:
    label = "auto" if default is None else f"{default:g}"
    while True:
        value = _prompt(text, label)
        if value.lower() in {"auto", ""}:
            return None
        try:
            return float(value)
        except ValueError:
            print("请输入数值或 auto")


def _prompt_int(text: str, default: int) -> int:
    while True:
        try:
            return int(_prompt(text, str(default)))
        except ValueError:
            print("请输入整数")


def _interactive_spec() -> RunSpec:
    print("\n求解参数（直接回车采用默认值）")
    shape = _prompt_text("浮体类型", "semi", ("spar", "semi", "barge"))
    diameter_default, draft_default = SHAPE_DEFAULTS[shape]
    diameter = _prompt_float("浮体直径 m", diameter_default)
    draft = _prompt_float("吃水深度 m", draft_default)
    wind = _prompt_float("风速 m/s", 11.4)
    rpm = _prompt_float("风轮转速 rpm", 12.0)
    end_time = _prompt_float("仿真时长 s", 20.0)
    initial_dt = _prompt_float("初始时间步长 s", 0.02)
    wave_height = _prompt_optional_float("波高 m", None)
    wave_period = _prompt_optional_float("波周期 s", None)
    water_depth = _prompt_float("水深 m", 320.0)
    target_cells = _prompt_int("目标网格数", 930_000)
    ranks = _prompt_int("并行核数", min(4, os.cpu_count() or 1))
    return RunSpec(
        wind_ms=wind,
        rpm=rpm,
        end_time_s=end_time,
        initial_delta_t_s=initial_dt,
        shape=shape,
        diameter_m=diameter,
        draft_m=draft,
        mesh_level=2,
        target_cells=target_cells,
        ranks=ranks,
        motion=True,
        local_inflow=True,
        abl=True,
        wave_height_m=wave_height,
        wave_period_s=wave_period,
        water_depth_m=water_depth,
        current_ms=0.0,
    )


def _print_spec(spec: RunSpec) -> None:
    payload = spec.worker_payload()
    print("\n" + "=" * 62)
    print("Floating Wind Framework · Linux Solver")
    print("k-ω SST · VOF air/water · Stokes5 · Blade MRF · 6DOF")
    print("=" * 62)
    for key, label in (
        ("shape", "浮体"),
        ("diameter", "直径 m"),
        ("draft", "吃水 m"),
        ("wind", "风速 m/s"),
        ("rpm", "转速 rpm"),
        ("end_time", "仿真时长 s"),
        ("initial_delta_t", "初始 dt s"),
        ("wave_height", "波高 m"),
        ("wave_period", "波周期 s"),
        ("water_depth", "水深 m"),
        ("target_cells", "目标网格"),
        ("cores", "并行核数"),
    ):
        value = payload.get(key)
        print(f"  {label:<12} {value if value is not None else 'auto'}")


def _doctor(output_root: Path) -> int:
    checks: list[tuple[str, bool, str]] = []
    openfoam = detect_openfoam()
    checks.append(("OpenFOAM", bool(openfoam.get("available")), str(openfoam.get("root") or "")))
    for name in ("foamRun", "blockMesh", "snappyHexMesh", "mpiexec", "pvpython"):
        path = openfoam.get(name) or shutil.which(name)
        checks.append((name, path is not None, path or "not found"))
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        probe = output_root / ".fwf-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = True
        detail = str(output_root.resolve())
    except OSError as error:
        writable = False
        detail = str(error)
    checks.append(("输出目录可写", writable, detail))
    print("\n环境诊断")
    print("-" * 62)
    for label, ok, detail in checks:
        print(f"{'OK' if ok else 'MISSING':<8} {label:<18} {detail}")
    return 0 if all(ok for _, ok, _ in checks if _ != "mpiexec") else 1


def _new_case(output_root: Path, spec: RunSpec) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    key = spec.idempotency_key()[:8]
    case = output_root / f"vof_{stamp}_{key}"
    case.mkdir(parents=False, exist_ok=False)
    payload = spec.worker_payload()
    (case / "vof_input.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (case / "linux_run_spec.json").write_text(
        json.dumps(spec.canonical_payload(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return case


def _latest_case(output_root: Path) -> Path | None:
    cases = sorted(
        (
            path
            for path in output_root.glob("vof_*")
            if path.is_dir() and (path / "vof_input.json").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return cases[0] if cases else None


def _spawn_supervisor(case: Path) -> subprocess.Popen:
    log_path = case / "terminal_worker.log"
    stream = log_path.open("ab")
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    command = [
        sys.executable,
        "-m",
        "tools.overnight_supervisor",
        "--case",
        str(case),
        "--mode",
        "vof",
        "--max-attempts",
        "4",
    ]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=stream,
        stderr=subprocess.STDOUT,
        start_new_session=os.name != "nt",
    )
    stream.close()
    return process


def _read_status(case: Path) -> dict[str, Any]:
    try:
        value = json.loads((case / "job_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_summary(case: Path, status: dict[str, Any]) -> tuple[Path, Path]:
    summary = {
        "case": str(case.resolve()),
        "state": status.get("state"),
        "stage": status.get("stage"),
        **{key: status.get(key) for key in SUMMARY_FIELDS if key in status},
        "artifacts": {
            key: status.get(key)
            for key in (
                "mesh_image",
                "image",
                "wake_image",
                "surface_image",
                "pressure_image",
                "yplus_histogram_image",
                "yplus_span_image",
                "cp_image",
            )
            if status.get(key)
        },
    }
    json_path = case / "summary.json"
    csv_path = case / "summary.csv"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    columns = [key for key in SUMMARY_FIELDS if key in status]
    def quote(value: Any) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    csv_path.write_text(
        ",".join(quote(name) for name in columns) + "\n"
        + ",".join(quote(status.get(name, "")) for name in columns)
        + "\n",
        encoding="utf-8-sig",
    )
    return json_path, csv_path


def _monitor(case: Path, process: subprocess.Popen | None = None) -> int:
    last_stage = ""
    while True:
        status = _read_status(case)
        state = str(status.get("state", ""))
        stage = str(status.get("stage", "等待 worker 状态"))
        progress = status.get("progress")
        line = stage
        if isinstance(progress, (int, float)):
            line = f"[{float(progress) * 100:5.1f}%] {stage}"
        if line != last_stage:
            print(line, flush=True)
            last_stage = line
        if state in {"succeeded", "failed", "paused", "cancelled"}:
            break
        if (
            state == "interrupted"
            and process is not None
            and process.poll() is not None
        ):
            break
        if process is not None and process.poll() is not None and not status:
            print(
                f"worker 已退出且没有状态文件，请查看 {case / 'terminal_worker.log'}",
                flush=True,
            )
            return 1
        time.sleep(1.0)
    if state == "succeeded":
        summary_json, summary_csv = _write_summary(case, status)
        print("\n求解完成")
        for key in (
            "thrust_N",
            "torque_Nm",
            "rotor_power_W",
            "cells",
            "quality",
            "yplus_audit_verdict",
            "yplus_median",
            "yplus_area_fraction_valid",
        ):
            if key in status:
                print(f"  {key:<24} {status[key]}")
        print(f"\n结果目录: {case}")
        print(f"数值摘要: {summary_json}")
        print(f"表格摘要: {summary_csv}")
        return 0
    if state == "paused":
        print(f"\n任务已安全暂停，可恢复: {case}")
        return 0
    print(f"\n任务未完成: {status.get('error') or status.get('stage')}")
    print(f"日志: {case / 'terminal_worker.log'}")
    return 1


def _resume(case: Path) -> int:
    status = _read_status(case)
    if status.get("state") != "paused":
        print("指定算例不是可恢复的暂停任务")
        return 1
    prepare_resume(case)
    process = _spawn_supervisor(case)
    return _monitor(case, process)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FWF Linux interactive VOF + MRF + 6DOF solver"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_default_output_root(),
        help="运行结果根目录（默认当前目录下的 results）",
    )
    parser.add_argument("--defaults", action="store_true", help="使用全部默认参数")
    parser.add_argument("--dry-run", action="store_true", help="只写参数文件，不启动求解")
    parser.add_argument("--check", action="store_true", help="只做环境诊断")
    parser.add_argument("--status", type=Path, help="查看并汇总指定算例")
    parser.add_argument("--resume", type=Path, help="恢复已暂停的算例")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output_root = args.output_root.expanduser().resolve()
    if args.check:
        return _doctor(output_root)
    if args.status:
        case = args.status.expanduser()
        status = _read_status(case)
        if not status:
            print(f"没有状态文件: {case / 'job_status.json'}")
            return 1
        _write_summary(case, status)
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return 0
    if args.resume:
        return _resume(args.resume.expanduser())
    try:
        if args.defaults:
            spec = RunSpec(
                shape="semi",
                diameter_m=60.0,
                draft_m=24.0,
                end_time_s=20.0,
                ranks=min(4, os.cpu_count() or 1),
            )
        else:
            spec = _interactive_spec()
        _print_spec(spec)
    except RunSpecError as error:
        print(f"参数错误: {error}")
        return 2
    case = _new_case(output_root, spec)
    print(f"\n算例目录: {case}")
    if args.dry_run:
        print("dry-run 完成，未启动求解")
        return 0
    process = _spawn_supervisor(case)
    try:
        return _monitor(case, process)
    except KeyboardInterrupt:
        print("\n已断开监视，后台求解继续运行。")
        print(f"重新查看: fwf --status {case}")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
