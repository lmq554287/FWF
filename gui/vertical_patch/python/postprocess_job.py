"""Background CFD job: mesh, solve and render for one case directory.

This process is launched by the desktop UI and owns the whole OpenFOAM
lifecycle.  The UI only observes ``job_status.json``; it never waits on the
solver.  Everything here is written so the job can be re-run safely:

* the volume mesh is reused when the mesh dictionaries and surface are
  unchanged, so viewing the mesh after a CFD run costs nothing;
* the mesh preview and the contour are rendered in a single ParaView
  session, because one pvpython start-up is several seconds by itself.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .atomic_io import locked_file, write_json_atomic
from .openfoam_adapter import run_openfoam_command, run_openfoam_command_streaming
from .postprocess import render_case_images
from .mesh_budget import cell_budget_metrics
from .native_core import NativeCoreError, native
from .solver_control import (
    SolverPaused,
    pause_requested,
    paused_status_fields,
)
from .runtime_forecast import (
    dynamic_remaining_seconds,
    estimate_coupled_runtime,
)


MESH_STATE = "mesh_state.json"
MESH_PREVIEW = "mesh_preview.png"
CLOUD_IMAGE = "cloud_Umag.png"
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _keep_system_awake(enabled: bool) -> None:
    """Prevent Windows idle sleep while a long solver job owns this process."""
    if os.name != "nt":
        return
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if enabled else 0)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except (AttributeError, OSError):
        pass


def _supervision_attempt() -> int:
    try:
        return max(0, int(os.environ.get("FWF_RECOVERY_ATTEMPT", "0")))
    except ValueError:
        return 0


def write_status(
    case: Path,
    payload: dict[str, Any] | None = None,
    **fields: Any,
) -> None:
    """Atomically merge a result dict with explicit status fields.

    Passing the result as a dict (instead of ``**result``) keeps a key such
    as ``state`` from being supplied twice at the call site; explicit fields
    deliberately win over the dict.
    """
    target = case / "job_status.json"
    with locked_file(target):
        data: dict[str, Any] = {}
        previous: dict[str, Any] = {}
        if target.exists():
            try:
                loaded = json.loads(target.read_text(encoding="utf-8"))
                previous = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                previous = {}
            try:
                cancelled_here = (
                    previous.get("state") == "cancelled"
                    and int(previous.get("pid", 0) or 0) == os.getpid()
                    and fields.get("state") == "running"
                )
            except (TypeError, ValueError):
                cancelled_here = False
            if cancelled_here:
                return
            try:
                same_process = (
                    previous.get("state") == "running"
                    and int(previous.get("pid", 0) or 0) == os.getpid()
                )
            except (TypeError, ValueError):
                same_process = False
            if same_process:
                data.update(previous)
            elif previous.get("job_id"):
                # The UI writes a job-generation id before launching the
                # supervisor. The worker's first status update has no process
                # state yet, so preserve that id explicitly while discarding
                # unrelated stale status fields.
                data["job_id"] = previous["job_id"]
        data.update(payload or {})
        data.update(fields)
        data["updated_at_epoch"] = time.time()
        supervisor_pid = os.environ.get("FWF_SUPERVISOR_PID", "")
        if supervisor_pid:
            try:
                data["supervisor_pid"] = int(supervisor_pid)
            except ValueError:
                pass
            data["recovery_attempt"] = _supervision_attempt()
            data["supervised"] = True
            for environment_key, status_key in (
                ("FWF_SUPERVISOR_LOG", "supervisor_log"),
                ("FWF_WORKER_LOG", "worker_log"),
                ("FWF_OVERNIGHT_STATE", "overnight_state"),
            ):
                value = os.environ.get(environment_key)
                if value:
                    data[status_key] = value
        data.setdefault("pid", os.getpid())
        write_json_atomic(target, data, lock=False)


def _end_time(case: Path, fallback: int = 600) -> int:
    try:
        text = (case / "system" / "controlDict").read_text(encoding="utf-8")
    except OSError:
        return fallback
    match = re.search(r"^endTime\s+(\d+)", text, flags=re.MULTILINE)
    return int(match.group(1)) if match else fallback


def _latest_solution_time(
    case: Path,
    *,
    fields: tuple[str, ...] = ("U", "p", "k", "omega"),
) -> int:
    latest = 0
    for child in case.iterdir():
        if not child.is_dir():
            continue
        if not all((child / field).is_file() for field in fields):
            continue
        try:
            latest = max(latest, int(float(child.name)))
        except ValueError:
            continue
    return latest


def set_resume_window(case: Path, start_time: int, end_time: int) -> None:
    """Resume from the newest time and extend the finite solver end time."""
    path = case / "system" / "controlDict"
    text = path.read_text(encoding="utf-8")
    text, start_count = re.subn(
        r"^startFrom\s+\w+;",
        "startFrom startTime;",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text, start_time_count = re.subn(
        r"^startTime\s+\d+;",
        f"startTime {start_time};",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text, end_count = re.subn(
        r"^endTime\s+\d+;",
        f"endTime {end_time};",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if start_count != 1 or start_time_count != 1 or end_count != 1:
        raise RuntimeError("controlDict does not expose one resume window")
    path.write_text(text, encoding="utf-8")


def resume_vof_from_latest(case: Path, end_time: float) -> float:
    """Reconstruct the newest parallel time and resume the serial VOF case."""
    if any(case.glob("processor*")):
        run_openfoam_command(
            case,
            ["reconstructPar", "-latestTime"],
            timeout=None,
        )
    latest = 0.0
    from .vof_case import latest_complete_time

    value = latest_complete_time(case)
    try:
        latest = float(value) if value is not None else 0.0
    except ValueError:
        latest = 0.0
    if latest <= 0.0:
        return 0.0
    path = case / "system" / "controlDict"
    text = path.read_text(encoding="utf-8")
    text, start_count = re.subn(
        r"^startFrom\s+\w+;",
        "startFrom latestTime;",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text, end_count = re.subn(
        r"^endTime\s+[0-9.eE+-]+;",
        f"endTime {float(end_time):g};",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if start_count != 1 or end_count != 1:
        raise RuntimeError(
            "controlDict cannot be switched to latest-time VOF recovery"
        )
    path.write_text(text, encoding="utf-8")
    return latest


def solver_converged(log: str) -> bool:
    """A solution is complete only when OpenFOAM reports its criteria met."""
    return "SIMPLE solution converged" in log


def _foam_run_with_progress(
    case: Path,
    base: float,
    span: float,
    label: str,
    timeout: int | None = None,
) -> dict[str, Any]:
    end_time = _end_time(case)

    def on_line(line: str) -> None:
        match = re.match(r"^\s*Time\s*=\s*(\d+)", line)
        if not match:
            return
        step = int(match.group(1))
        fraction = min(
            0.9,
            base + span * (1.0 - math.exp(-step / 600.0)),
        )
        write_status(
            case,
            state="running",
            stage=f"{label} {step}/{end_time}",
            progress=round(fraction, 4),
        )

    return run_openfoam_command_streaming(
        case,
        ["foamRun", "-solver", "incompressibleFluid"],
        on_line,
        timeout=timeout,
    )


def _steady_until_converged(
    case: Path,
    *,
    base: float,
    span: float,
    label: str,
    solution_fields: tuple[str, ...] = ("U", "p", "k", "omega"),
) -> tuple[dict[str, Any], str]:
    """Continue a steady solve until OpenFOAM reports convergence.

    A finite ``endTime`` is only a checkpoint window for SIMPLE, not a
    completion criterion. Each continuation starts from the newest complete
    field directory and opens a new window with no automatic time limit.
    """
    parts: list[str] = []
    while True:
        run = _foam_run_with_progress(
            case,
            base,
            span,
            label,
            timeout=None,
        )
        chunk = run.get("stdout_full") or run.get("stdout_tail") or ""
        parts.append(chunk)
        if run.get("returncode") != 0:
            from .vof_case import fatal_message

            tail = chunk + "\n" + (run.get("stderr_tail") or "")
            raise RuntimeError(f"{label}求解失败：{fatal_message(tail)}")
        if pause_requested(case):
            raise SolverPaused(f"{label} paused at a safe checkpoint")
        if solver_converged(chunk):
            return run, "".join(parts)
        latest = _latest_solution_time(case, fields=solution_fields)
        if latest <= 0:
            raise RuntimeError(
                f"{label}退出但未产生完整时间步，不能判定为完成"
            )
        set_resume_window(case, latest, latest + 1000)
        write_status(
            case,
            state="running",
            stage=f"未达到收敛判据，从 t={latest} 自动续算到 t={latest + 1000}",
            progress=0.92,
        )


def _mesh_inputs(case: Path) -> tuple[str, ...]:
    """Files whose bytes define the volume mesh and any required cell zones."""
    surfaces = tuple(
        f"constant/triSurface/{path.name}"
        for path in sorted((case / "constant" / "triSurface").glob("*.stl"))
    )
    dictionaries = (
        "system/blockMeshDict",
        "system/snappyHexMeshDict",
        "system/topoSetDict",
    )
    return dictionaries + surfaces


def _digest(case: Path) -> str:
    """Identify a mesh by the dictionaries and surfaces that define it."""
    hasher = hashlib.sha1()
    for relative in _mesh_inputs(case):
        path = case / relative
        hasher.update(relative.encode("utf-8"))
        if path.exists():
            hasher.update(path.read_bytes())
        else:
            hasher.update(b"missing")
    return hasher.hexdigest()[:16]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _materialize_flow_case(case: Path) -> None:
    """Build a single-phase case from the immutable UI parameter snapshot."""
    payload = _read_json(case / "cfd_input.json")
    if not payload:
        return
    from .config import load_config
    from .geometry import build_model
    from .openfoam_adapter import PROJECT_ROOT
    from .openfoam_case import export_flow_case

    cfg = load_config(PROJECT_ROOT / "configs" / "oc3_hywind.json")
    model = build_model(
        str(payload.get("shape", "spar")),
        float(payload.get("diameter", 9.4)),
        float(payload.get("draft", 120.0)),
        int(payload.get("mesh_level", 2)),
        cfg["platform"],
        cfg["environment"]["rho_water"],
        float(payload.get("rotor_radius", 63.0)),
        float(payload.get("hub_height", 90.0)),
        blade_chord_scale=float(payload.get("blade_chord_scale", 1.0)),
        blade_thickness_scale=float(
            payload.get("blade_thickness_scale", 1.0)
        ),
        tower_diameter_scale=float(
            payload.get("tower_diameter_scale", 1.0)
        ),
        hub_radius=float(payload.get("hub_radius", 1.8)),
    )
    export_flow_case(
        model,
        case,
        float(payload.get("wind", 11.4)),
        mesh_options=payload.get("mesh_options", {}),
        turbulence=bool(payload.get("turbulence", False)),
    )


def _mesh_budget_fields(case: Path) -> dict[str, Any]:
    state = _read_json(case / MESH_STATE)
    return {
        key: state[key]
        for key in (
            "target_cells",
            "actual_cells",
            "cell_budget_error_pct",
            "cell_budget_tolerance_pct",
            "cell_budget_ok",
        )
        if key in state
    }


def _record_mesh_artifact(
    case: Path,
    *,
    mode: str,
    image: Path,
    run_key: str,
) -> None:
    """Bind the exact mesh preview bytes to this run and mesh generation."""
    if not image.is_file():
        return
    state = _read_json(case / MESH_STATE)
    contract = (
        _read_json(case / "cfd_input.json")
        or _read_json(case / "ogrid_input.json")
        or _read_json(case / "vof_input.json")
    )
    shape = str(contract.get("shape", "") or "")
    image_sha256 = native().sha256_file_content(image)
    mesh_inputs_sha256 = _digest(case)
    created_at_epoch = time.time()
    payload = {
        "schema": 1,
        "case": str(case.resolve()),
        "mode": str(mode),
        "shape": shape,
        "run_key": str(run_key),
        "image": str(image.resolve()),
        "image_sha256": image_sha256,
        "mesh_inputs_sha256": mesh_inputs_sha256,
        "cells": int(state.get("cells", 0) or 0),
        "target_cells": int(state.get("target_cells", 0) or 0),
        "actual_cells": int(state.get("actual_cells", 0) or 0),
        "cell_budget_ok": state.get("cell_budget_ok") is True,
        "standard_checkmesh_ok": state.get("standard_checkmesh_ok") is True,
        "created_at_epoch": created_at_epoch,
    }
    try:
        native().mesh_artifact_publish(
            case,
            run_key=str(run_key),
            shape=shape,
            mode=str(mode),
            stage="mesh_gate_passed",
            image_path=image.resolve(),
            image_sha256=image_sha256,
            mesh_inputs_sha256=mesh_inputs_sha256,
            cells=int(payload["cells"]),
            target_cells=int(payload["target_cells"]),
            actual_cells=int(payload["actual_cells"]),
            created_at_epoch=created_at_epoch,
            cell_budget_ok=bool(payload["cell_budget_ok"]),
            standard_checkmesh_ok=bool(
                payload["standard_checkmesh_ok"]
            ),
            solve_completed=bool(state.get("solve_completed") is True),
        )
    except (NativeCoreError, OSError, ValueError):
        # The JSON snapshot remains a compatibility path for older libraries.
        pass
    path = case / "mesh_artifact.json"
    temp = case / "mesh_artifact.tmp"
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def _ensure_running_mesh_preview(
    case: Path,
    *,
    mode: str,
    image: Path,
    run_key: str,
) -> None:
    """Materialize a mesh image immediately after the mesh gate passes."""
    manifest_path = case / "mesh_artifact.json"
    try:
        manifest = native().mesh_artifact_load(case) or _read_json(
            manifest_path
        )
    except (NativeCoreError, OSError, ValueError):
        manifest = _read_json(manifest_path)
    mesh_digest = _digest(case)
    if (
        image.is_file()
        and manifest.get("run_key") == run_key
        and manifest.get("mesh_inputs_sha256") == mesh_digest
        and manifest.get("image") == str(image.resolve())
    ):
        return
    render_case_images(case, mesh_png=image)
    _record_mesh_artifact(
        case,
        mode=mode,
        image=image,
        run_key=run_key,
    )


def _mesh_cells_and_quality(log: str) -> tuple[int, str]:
    cells = 0
    non_ortho = None
    skewness = None
    notes = 0
    for line in log.splitlines():
        text = line.strip()
        if "cells:" in text and not cells:
            try:
                cells = int(text.split("cells:")[1].split()[0])
            except (ValueError, IndexError):
                pass
        if text.startswith("Mesh non-orthogonality Max:"):
            try:
                non_ortho = float(text.split("Max:")[1].split()[0])
            except (ValueError, IndexError):
                pass
        if text.startswith("Max skewness"):
            try:
                skewness = float(text.split("=")[1].split(",")[0])
            except (ValueError, IndexError):
                pass
        if text.startswith("***"):
            notes += 1
    parts = []
    if non_ortho is not None:
        parts.append(f"最大非正交 {non_ortho:.1f}°")
    if skewness is not None:
        parts.append(f"最大偏斜 {skewness:.2f}")
    if notes:
        parts.append(f"{notes} 项质量提示")
    return cells, " · ".join(parts)


def clear_solution_times(case: Path) -> list[str]:
    """Remove solved-time directories after the volume mesh is rebuilt."""
    removed: list[str] = []
    for child in case.iterdir():
        if not child.is_dir():
            continue
        try:
            value = float(child.name)
        except ValueError:
            continue
        if value <= 0.0:
            continue
        shutil.rmtree(child)
        removed.append(child.name)
    return sorted(removed, key=float)


def clear_blade_wall_diagnostics(case: Path) -> None:
    """Remove last-run diagnostics while retaining the accepted volume mesh."""
    for name in ("postProcessing", "blade_audit", "VTK"):
        shutil.rmtree(case / name, ignore_errors=True)
    for name in ("blade_wall_mesh.png", "blade_wall_pressure.png"):
        try:
            (case / name).unlink()
        except FileNotFoundError:
            pass


def clear_vof_diagnostics(case: Path) -> None:
    """Remove prior contours while retaining the validated volume mesh."""
    for name in ("postProcessing", "VTK"):
        shutil.rmtree(case / name, ignore_errors=True)
    for name in (
        "vof_wake.png",
        "vof_surface.png",
        "vof_overview.png",
        "vof_pressure.png",
        "vof_near.png",
        "vof_mesh.png",
        "vof_mesh_initial.png",
    ):
        try:
            (case / name).unlink()
        except FileNotFoundError:
            pass


def audit_mesh_quality(case: Path) -> dict[str, Any]:
    """Run OpenFOAM's complete topology and geometry audit for a blade mesh.

    The regular mesh gate stays permissive so a numerically usable snappy mesh
    can still reach the solver. This audit records strict failures instead of
    treating a standard ``Mesh OK`` as if every optional check had passed.
    """
    result = run_openfoam_command(
        case,
        ["checkMesh", "-allGeometry", "-allTopology"],
        timeout=None,
    )
    log = "\n".join(
        part
        for part in (
            result.get("stdout_full") or result.get("stdout_tail") or "",
            result.get("stderr_tail") or "",
        )
        if part
    )
    (case / "log.checkMesh.all").write_text(log, encoding="utf-8")
    concave_match = re.search(
        r"Concave cells \(using face planes\) found, number of cells:\s*(\d+)",
        log,
    )
    tet_match = re.search(r"Error in face tets:\s*(\d+) faces", log)
    return {
        "strict_topology_ok": (
            "Mesh OK." in log or "Failed 0 mesh checks" in log
        ),
        "concave_cells": int(concave_match.group(1)) if concave_match else 0,
        "low_quality_face_tets": int(tet_match.group(1)) if tet_match else 0,
    }


def _ensure_generic_mesh(
    case: Path,
    timings: dict[str, float],
) -> tuple[int, str, bool]:
    """Build the volume mesh unless the cached one still matches this case."""
    signature = _digest(case)
    state = _read_json(case / MESH_STATE)
    params = _read_json(case / "mesh_params.json")
    try:
        target_cells = int(params.get("target_cells", 0) or 0)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "mesh_params.json 的 target_cells 不是有效整数"
        ) from error
    if target_cells <= 0:
        raise RuntimeError(
            "mesh_params.json 缺少初始化时选择的 target_cells，"
            "拒绝复用或生成无法验收的网格"
        )
    mesh_exists = (case / "constant" / "polyMesh" / "points").exists()
    if mesh_exists and state.get("signature") == signature:
        try:
            cells = int(state.get("cells", 0) or 0)
            cached_actual = int(state.get("actual_cells", 0) or 0)
            cached_target = int(state.get("target_cells", 0) or 0)
        except (TypeError, ValueError):
            cells = cached_actual = cached_target = 0
        cached_budget = cell_budget_metrics(target_cells, cells)
        if (
            cached_target == target_cells
            and cached_actual == cells
            and state.get("cell_budget_ok") is True
            and cached_budget["cell_budget_ok"]
        ):
            state.update(cached_budget)
            (case / MESH_STATE).write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return (
                cells,
                str(state.get("quality", "")),
                True,
            )

    steps: list[tuple[list[str], str]] = [
        (["blockMesh"], "生成背景网格"),
        (["snappyHexMesh", "-overwrite"], "贴体加密与边界层"),
    ]
    # A blade-resolved MRF case has a cell set stored separately from the
    # polyMesh dictionaries. snappyHexMesh rebuilds polyMesh and drops that
    # set, so it must be recreated before foamRun reads MRFProperties.
    if (case / "system" / "topoSetDict").exists():
        steps.append((["topoSet"], "创建 MRF 旋转区"))
    steps.append((["checkMesh"], "检查网格质量"))
    log = ""
    started = time.perf_counter()
    for args, label in steps:
        write_status(case, state="running", stage=label)
        step_started = time.perf_counter()
        result = run_openfoam_command(case, args, timeout=None)
        timings[args[0]] = round(time.perf_counter() - step_started, 2)
        if result.get("returncode") != 0:
            raise RuntimeError(
                f"{' '.join(args)} failed:\n"
                + (result.get("stdout_tail") or "")
                + "\n"
                + (result.get("stderr_tail") or "")
            )
        if args[0] == "checkMesh":
            log = "\n".join(
                part
                for part in (
                    result.get("stdout_full") or result.get("stdout_tail") or "",
                    result.get("stderr_tail") or "",
                )
                if part
            )
            (case / "log.checkMesh").write_text(log, encoding="utf-8")
            if (
                "Mesh OK." not in log
                and "Failed 0 mesh checks" not in log
            ):
                raise RuntimeError(
                    "checkMesh 未通过：\n" + log[-3000:]
                )
    cells, quality = _mesh_cells_and_quality(log)
    budget = cell_budget_metrics(target_cells, cells)
    if not budget["cell_budget_ok"]:
        raise RuntimeError(
            "网格单元数偏离用户目标："
            f"目标 {target_cells:,}，实际 {cells:,}，"
            f"误差 {budget['cell_budget_error_pct']:.1f}%，"
            f"允许 ±{budget['cell_budget_tolerance_pct']:.1f}%"
        )
    quality += (
        f" · 目标 {target_cells:,} / 实际 {cells:,}"
        f"（{budget['cell_budget_error_pct']:+.1f}%）"
    )
    timings["mesh_total"] = round(time.perf_counter() - started, 2)
    (case / MESH_STATE).write_text(
        json.dumps(
            {
                "signature": signature,
                "cells": cells,
                "quality": quality,
                "seconds": timings["mesh_total"],
                **budget,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return cells, quality, False


def read_forces(case: Path, window: int = 100) -> dict[str, float]:
    """Average the last ``window`` samples instead of reporting one snapshot.

    The steady solve ends in a low-amplitude oscillation, so a single sample
    can sit ~2 % off the running mean. The mean over the tail is the more
    defensible estimate of the force.
    """
    candidates = sorted(
        (case / "postProcessing" / "forces").glob("*/forces.dat"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return {}
    samples: list[tuple[float, float, float, float, float]] = []
    # A post-processing continuation can create a newer function-object
    # directory containing only the final one or two samples. Prefer the
    # directory with the longest history so the tail mean stays meaningful.
    for candidate in candidates:
        current: list[tuple[float, float, float, float, float]] = []
        for line in candidate.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            tokens = line.replace("(", " ").replace(")", " ").split()
            try:
                values = [float(token) for token in tokens]
            except ValueError:
                continue
            if len(values) >= 12:
                current.append(
                    (
                        values[1] + values[4],
                        values[2] + values[5],
                        values[3] + values[6],
                        values[7] + values[10],
                        values[8] + values[11],
                    )
                )
            elif len(values) >= 4:
                current.append((values[1], values[2], values[3], 0.0, 0.0))
        if len(current) > len(samples):
            samples = current
    if not samples:
        return {}
    tail = samples[-max(1, min(window, len(samples))):]
    count = len(tail)
    fx = sum(sample[0] for sample in tail) / count
    fy = sum(sample[1] for sample in tail) / count
    fz = sum(sample[2] for sample in tail) / count
    mx = sum(sample[3] for sample in tail) / count
    my = sum(sample[4] for sample in tail) / count
    return {
        "drag_N": abs(fx),
        "side_N": fy,
        "lift_N": fz,
        "moment_x_Nm": mx,
        "moment_y_Nm": my,
        "force_samples": count,
    }


def _solver_iterations(case: Path) -> int:
    log = case / "log.foamRun"
    if not log.exists():
        return 0
    text = log.read_text(encoding="utf-8", errors="ignore")
    return len(re.findall(r"^Time = ", text, flags=re.MULTILINE))


def read_yplus(
    case: Path,
    patch: str = "floating",
    object_name: str = "yPlus",
) -> dict[str, float]:
    """Read the last y+ sample reported for the wetted wall patch."""
    files = sorted(
        (case / "postProcessing" / object_name).glob("*/yPlus.dat"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not files:
        return {}
    rows = [
        line.split()
        for line in files[0].read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    rows = [row for row in rows if len(row) >= 5 and row[1] == patch]
    if not rows:
        return {}
    newest = rows[-1]
    return {
        "yplus_min": float(newest[2]),
        "yplus_max": float(newest[3]),
        "yplus_avg": float(newest[4]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument(
        "--mode",
        choices=(
            "mesh",
            "cloud",
            "rans2d",
            "rans3d",
            "ogrid3d",
            "vof",
            "blade",
            "blade_wall",
            "vertical_teaching",
            "vertical_real",
            "vertical_alm",
        ),
        required=True
    )
    parser.add_argument("--slice-z", type=float, default=None)
    args = parser.parse_args()
    case = Path(args.case).resolve()
    timings: dict[str, float] = {}
    started = time.perf_counter()
    job_started_epoch = time.time()
    recovery_attempt = _supervision_attempt()
    recovering = (
        recovery_attempt > 0
        or os.environ.get("FWF_MANUAL_RESUME") == "1"
    )
    _keep_system_awake(True)
    try:
        try:
            run_key = (case / "run_key.txt").read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            run_key = ""
        write_status(
            case,
            state="running",
            stage="初始化算例",
            progress=0.0,
            mode=args.mode,
            run_key=run_key,
            started_at_epoch=job_started_epoch,
            elapsed_seconds=0.0,
        )
        if args.mode in {"mesh", "cloud", "rans3d"}:
            _materialize_flow_case(case)
        if args.mode == "vertical_teaching":
            from .vawt_case import run_vawt_case

            run_vawt_case(case)
            return
        if args.mode == "vertical_real":
            from .vawt_coupled_case import run_vawt_coupled_case

            run_vawt_coupled_case(case)
            return
        if args.mode == "vertical_alm":
            from .vawt_alm_case import run_vawt_alm_case

            run_vawt_alm_case(case)
            return
        if args.mode == "rans2d":
            from .rans2d import run as run_rans2d

            payload = json.loads(
                (case / "rans_input.json").read_text(encoding="utf-8")
            )
            write_status(case, state="running", stage="二维 O 型网格 + k-ω SST")
            result = run_rans2d(
                case,
                float(payload["diameter"]),
                float(payload["draft"]),
                float(payload["wind_speed"]),
            )
            write_status(
                case,
                result,
                image="",
                seconds=round(time.perf_counter() - started, 2),
            )
            return

        if args.mode == "ogrid3d":
            from .ogrid3d import run as run_ogrid3d

            payload = json.loads(
                (case / "ogrid_input.json").read_text(encoding="utf-8")
            )
            write_status(
                case,
                state="running",
                stage="三维 O 型网格 + k-ω SST",
                progress=0.01,
            )

            def report(fraction: float, stage: str) -> None:
                write_status(
                    case,
                    state="running",
                    stage=stage,
                    progress=round(float(fraction), 4),
                )

            result = run_ogrid3d(
                case,
                float(payload["diameter"]),
                float(payload["draft"]),
                float(payload["wind_speed"]),
                on_progress=report,
                target_cells=int(
                    payload.get(
                        "target_cells",
                        103_680,
                    )
                ),
                resume=recovering,
                on_mesh_ready=lambda: _ensure_running_mesh_preview(
                    case,
                    mode="ogrid3d",
                    image=case / MESH_PREVIEW,
                    run_key=run_key,
                ),
            )
            write_status(
                case,
                state="running",
                stage="生成三维网格与云图",
                progress=0.96,
            )
            mesh_image = case / MESH_PREVIEW
            cloud_image = case / CLOUD_IMAGE
            render_case_images(
                case,
                mesh_png=mesh_image,
                cloud_png=cloud_image,
                field="U",
                slice_z=args.slice_z,
            )
            _record_mesh_artifact(
                case,
                mode="rans3d",
                image=mesh_image,
                run_key=run_key,
            )
            _record_mesh_artifact(
                case,
                mode="ogrid3d",
                image=mesh_image,
                run_key=run_key,
            )
            write_status(
                case,
                result,
                state="succeeded",
                stage="三维网格与云图完成",
                progress=1.0,
                image=str(cloud_image),
                mesh_image=str(mesh_image),
                slice_z_m=args.slice_z,
                seconds=round(time.perf_counter() - started, 2),
            )
            return

        if args.mode == "vof":
            from .vof_case import (
                DEFAULT_CORES,
                DEFAULT_MESH_TARGET,
                ensure_mesh,
                geometry_signature,
                initialize_fields,
                latest_complete_time,
                prepare_case,
                preflight_case,
                refresh_physics_case,
                rigid_body_metrics,
                rotor_metrics,
                solve,
            )
            from .vof_render import render as render_vof
            from .run_contract import build_vof_run_key
            from .blade_case import case_revision
            from .blade_yplus_audit import audit_completed_case
            from .openfoam_case import generator_revision
            from .vof_physics import VofPhysicsSettings

            payload = json.loads(
                (case / "vof_input.json").read_text(encoding="utf-8")
            )
            physics = VofPhysicsSettings.from_worker_payload(payload)
            wind = physics.wind_ms
            end_time = physics.end_time_s
            rpm = physics.rpm
            cores = int(payload.get("cores", 0) or DEFAULT_CORES)
            shape = str(payload.get("shape", "spar"))
            diameter = float(payload.get("diameter", 9.4))
            draft = float(payload.get("draft", 120.0))
            mesh_level = int(payload.get("mesh_level", 2))
            mesh_target = int(payload.get("target_cells", DEFAULT_MESH_TARGET))
            rotor_radius = float(payload.get("rotor_radius", 63.0))
            hub_height = float(payload.get("hub_height", 90.0))
            hub_radius = float(payload.get("hub_radius", 1.8))
            blade_chord_scale = float(payload.get("blade_chord_scale", 1.0))
            blade_thickness_scale = float(
                payload.get("blade_thickness_scale", 1.0)
            )
            tower_diameter_scale = float(
                payload.get("tower_diameter_scale", 1.0)
            )
            turbine_revision = str(
                payload.get("turbine_signature")
                or hashlib.sha256(
                    json.dumps(
                        {
                            "rotor_radius": rotor_radius,
                            "hub_height": hub_height,
                            "hub_radius": hub_radius,
                            "blade_chord_scale": blade_chord_scale,
                            "blade_thickness_scale": blade_thickness_scale,
                            "tower_diameter_scale": tower_diameter_scale,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()[:16]
            )
            motion = bool(payload.get("motion", True))
            local_inflow = bool(payload.get("local_inflow", True))
            abl = bool(payload.get("abl", True))
            # None asks vof_case for the Charnock open-sea roughness implied by
            # the wind speed instead of a land/canopy value.
            raw_z0 = payload.get("z0")
            z0 = None if raw_z0 in (None, "", 0) else float(raw_z0)
            wave_height = physics.wave_height_m
            wave_period = physics.wave_period_s
            water_depth = physics.water_depth_m
            initial_delta_t = physics.initial_delta_t_s
            rho_water = physics.rho_water_kg_m3
            rho_air = physics.rho_air_kg_m3
            gravity = physics.gravity_m_s2
            max_co = physics.max_co
            max_alpha_co = physics.max_alpha_co
            current = float(payload.get("current", 0.0) or 0.0)
            try:
                run_key = (case / "run_key.txt").read_text(
                    encoding="utf-8"
                ).strip()
            except OSError:
                run_key = ""
            if not run_key:
                run_key = build_vof_run_key(
                    wind=wind,
                    rpm=rpm,
                    end_time=end_time,
                    shape=shape,
                    diameter=diameter,
                    draft=draft,
                    mesh_level=mesh_level,
                    target_cells=mesh_target,
                    case_revision=case_revision(),
                    generator_revision=generator_revision(),
                    turbine_revision=turbine_revision,
                    motion=motion,
                    local_inflow=local_inflow,
                    abl=abl,
                    current=current,
                    wave_height=wave_height,
                    wave_period=wave_period,
                    initial_delta_t=initial_delta_t,
                )
                (case / "run_key.txt").write_text(run_key, encoding="utf-8")

            if not recovering:
                clear_vof_diagnostics(case)

            forecast = estimate_coupled_runtime(
                cells=mesh_target,
                end_time_s=end_time,
                ranks=cores,
            )

            from .config import load_config
            from .geometry import build_model
            from .openfoam_adapter import PROJECT_ROOT
            from .blade_wall_mesh import plan_blade_wall_mesh

            cfg = load_config(PROJECT_ROOT / "configs" / "oc3_hywind.json")
            wall_plan = plan_blade_wall_mesh(
                wind_ms=wind,
                rpm=rpm,
                rotor_radius_m=rotor_radius,
                requested_rotor_level={1: 4, 2: 5, 3: 6}[mesh_level],
                target_cells=mesh_target,
            )
            geometry_id = geometry_signature(
                shape,
                diameter,
                draft,
                mesh_level,
                rotor_radius,
                hub_height,
                mesh_target,
                {
                    "rotor_radius": rotor_radius,
                    "hub_height": hub_height,
                    "hub_radius": hub_radius,
                    "blade_chord_scale": blade_chord_scale,
                    "blade_thickness_scale": blade_thickness_scale,
                    "tower_diameter_scale": tower_diameter_scale,
                },
                wall_plan.mesh_identity(),
            )
            previous_id = ""
            try:
                previous_id = (
                    case / "geometry_signature.txt"
                ).read_text(encoding="utf-8").strip()
            except OSError:
                pass
            # The desktop only drops vof_input.json here; the case itself is
            # materialised inside the job so the UI thread never copies meshes
            # or writes OpenFOAM dictionaries. A geometry change requires a
            # fresh hull/blade surface and volume mesh even when the folder
            # name is reused.
            needs_prepare = (
                not (case / "system" / "blockMeshDict").exists()
                or previous_id != geometry_id
            )
            model = build_model(
                shape,
                diameter,
                draft,
                mesh_level,
                cfg["platform"],
                cfg["environment"]["rho_water"],
                rotor_radius,
                hub_height,
                blade_chord_scale=blade_chord_scale,
                blade_thickness_scale=blade_thickness_scale,
                tower_diameter_scale=tower_diameter_scale,
                hub_radius=hub_radius,
            )
            if needs_prepare:
                write_status(case, state="running", stage="准备算例模板", progress=0.01)
                prepare_case(
                    case,
                    wind=wind,
                    rpm=rpm,
                    end_time=end_time,
                    model=model,
                    rotor_radius=rotor_radius,
                    hub_height=hub_height,
                    motion=motion,
                    local_inflow=local_inflow,
                    abl=abl,
                    z0=z0,
                    wave_height=wave_height,
                    wave_period=wave_period,
                    water_depth=water_depth,
                    initial_delta_t=initial_delta_t,
                    rho_water=rho_water,
                    rho_air=rho_air,
                    gravity=gravity,
                    max_co=max_co,
                    max_alpha_co=max_alpha_co,
                    current=current,
                    target_cells=mesh_target,
                )
            else:
                write_status(
                    case,
                    state="running",
                    stage="刷新物理条件（保留网格）",
                    progress=0.02,
                )
                refresh_physics_case(
                    case,
                    wind=wind,
                    rpm=rpm,
                    end_time=end_time,
                    model=model,
                    rotor_radius=rotor_radius,
                    hub_height=hub_height,
                    motion=motion,
                    local_inflow=local_inflow,
                    abl=abl,
                    z0=z0,
                    wave_height=wave_height,
                    wave_period=wave_period,
                    water_depth=water_depth,
                    initial_delta_t=initial_delta_t,
                    rho_water=rho_water,
                    rho_air=rho_air,
                    gravity=gravity,
                    max_co=max_co,
                    max_alpha_co=max_alpha_co,
                    current=current,
                    target_cells=mesh_target,
                )

            preflight_case(case)

            def report(fraction: float, stage: str) -> None:
                write_status(
                    case,
                    state="running",
                    stage=stage,
                    progress=round(float(fraction), 4),
                )

            cells, quality, mesh_reused = ensure_mesh(
                case,
                report,
                cache_root=PROJECT_ROOT / "work" / "mesh_cache",
            )
            mesh_report = _read_json(case / "mesh_report.json")
            _ensure_running_mesh_preview(
                case,
                mode="vof",
                image=case / "vof_mesh_initial.png",
                run_key=run_key,
            )
            forecast = estimate_coupled_runtime(
                cells=cells,
                end_time_s=end_time,
                ranks=cores,
                mesh_reused=mesh_reused,
            )
            resumed_from = (
                resume_vof_from_latest(case, end_time)
                if recovering
                else 0.0
            )
            if resumed_from <= 0.0:
                initialize_fields(case, report, wind=wind, abl=abl, z0=z0)
            else:
                report(
                    0.48,
                    f"检测到中断，从 t={resumed_from:g}s 自动续算",
                )
            # Function-object files are not part of the mesh cache. Without
            # clearing them, a new run can report loads or y+ from the previous
            # operating point before the new solver has written its first row.
            if not recovering:
                shutil.rmtree(case / "postProcessing", ignore_errors=True)
            try:
                meta_path = (
                    case / "vof_metadata.json"
                    if (case / "vof_metadata.json").exists()
                    else case / "vof_input.json"
                )
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            write_status(
                case,
                state="running",
                stage=f"VOF 求解 0/{end_time:g} s",
                progress=0.46,
                cells=cells,
                quality=quality,
                mesh_reused=mesh_reused,
                forecast_expected_seconds=round(forecast.expected_seconds, 1),
                forecast_lower_seconds=round(forecast.lower_seconds, 1),
                forecast_upper_seconds=round(forecast.upper_seconds, 1),
                forecast_basis=forecast.basis,
                blade_wall_mesh=mesh_report.get("blade_wall"),
                blade_layer_acceptance=mesh_report.get(
                    "blade_layer_acceptance"
                ),
            )

            solver_started_wall = time.time()

            def on_time(value: float) -> None:
                fraction = 0.46 + 0.46 * min(1.0, value / max(end_time, 1e-9))
                solver_elapsed = max(0.0, time.time() - solver_started_wall)
                remaining = dynamic_remaining_seconds(
                    solver_elapsed_s=solver_elapsed,
                    physical_time_s=value,
                    end_time_s=end_time,
                )
                write_status(
                    case,
                    state="running",
                    stage=f"VOF 求解 {value:.2f}/{end_time:g} s",
                    progress=round(fraction, 4),
                    elapsed_seconds=round(
                        time.time() - job_started_epoch,
                        1,
                    ),
                    estimated_remaining_seconds=(
                        None
                        if remaining is None
                        else round(remaining, 1)
                    ),
                    eta_epoch=(
                        None
                        if remaining is None
                        else round(time.time() + remaining, 1)
                    ),
                )

            solve(case, end_time, on_time, cores=cores)
            if pause_requested(case):
                raise SolverPaused("VOF paused at a safe checkpoint")
            solved_time = latest_complete_time(case)
            try:
                solved_value = float(solved_time) if solved_time else 0.0
            except ValueError:
                solved_value = 0.0
            if solved_value + 1e-6 < end_time:
                raise RuntimeError(
                    f"VOF 求解在 {solved_value:g}/{end_time:g} s 提前结束，"
                    "未达到用户设置的终止时间"
                )
            write_status(
                case,
                state="running",
                stage="生成尾流与液面图",
                progress=0.94,
                solve_completed=True,
                postprocess_state="running",
            )
            rendered_time = solved_time
            postprocess_errors: list[str] = []
            audit_errors: list[str] = []
            render_error = ""
            try:
                images = render_vof(case, rendered_time, case)
                mesh_image = Path(str(images.get("mesh_image", "")))
                if mesh_image.is_file():
                    shutil.copy2(
                        mesh_image,
                        case / "vof_mesh_initial.png",
                    )
                    _record_mesh_artifact(
                        case,
                        mode="vof",
                        image=mesh_image,
                        run_key=run_key,
                    )
            except Exception as error:  # noqa: BLE001
                images = {}
                render_error = f"{type(error).__name__}: {error}"
                postprocess_errors.append(f"render: {render_error}")
            try:
                metrics = rotor_metrics(case)
            except Exception as error:  # noqa: BLE001
                metrics = {}
                postprocess_errors.append(
                    f"rotor metrics: {type(error).__name__}: {error}"
                )
            try:
                motion_values = rigid_body_metrics(case)
            except Exception as error:  # noqa: BLE001
                motion_values = {}
                postprocess_errors.append(
                    f"rigid-body metrics: {type(error).__name__}: {error}"
                )
            try:
                rotor_yplus = read_yplus(
                    case,
                    patch="blades",
                    object_name="rotorYPlus",
                )
            except Exception as error:  # noqa: BLE001
                rotor_yplus = {}
                postprocess_errors.append(
                    f"y+ metrics: {type(error).__name__}: {error}"
                )
            write_status(
                case,
                state="running",
                stage="叶片 y+ 近壁审查",
                progress=0.97,
                solve_completed=True,
                postprocess_state="running",
            )
            try:
                blade_audit = audit_completed_case(
                    case,
                    time_s=float(solved_value),
                    run_key=run_key,
                    wind_ms=wind,
                    rpm=rpm,
                    rotor_radius_m=float(meta.get("rotor_radius", rotor_radius)),
                    root_radius_m=float(meta.get("hub_radius", 1.8)),
                    hub_x_m=float(meta.get("rotor_x", -0.13 * rotor_radius)),
                    hub_z_m=float(meta.get("hub_height", hub_height)),
                )
            except Exception as error:  # noqa: BLE001
                blade_audit = {
                    "yplus_audit_state": "failed",
                    "yplus_audit_verdict": "UNAVAILABLE",
                    "yplus_median": None,
                    "yplus_p95": None,
                    "yplus_area_fraction_valid": None,
                    "yplus_root_median": None,
                    "yplus_mid_median": None,
                    "yplus_tip_median": None,
                    "yplus_audit_error": f"{type(error).__name__}: {error}",
                    "yplus_audit_report": None,
                    "yplus_audit_manifest": None,
                    "yplus_histogram_image": None,
                    "yplus_span_image": None,
                }
                audit_errors.append(blade_audit["yplus_audit_error"])
            omega = rpm * 2.0 * math.pi / 60.0
            write_status(
                case,
                {
                    **images,
                    **metrics,
                    **motion_values,
                    **rotor_yplus,
                    **blade_audit,
                },
                state="succeeded",
                stage=(
                    "求解完成（后处理异常，可重试）"
                    if postprocess_errors
                    else "完整耦合完成（y+审查失败）"
                    if audit_errors
                    else "完整耦合完成"
                ),
                progress=1.0,
                mode="vof",
                rotor_mode="blade_mrf",
                motion=motion_values,
                solve_completed=True,
                postprocess_state=(
                    "failed" if postprocess_errors else "complete"
                ),
                postprocess_error="\n".join(postprocess_errors),
                yplus_audit_error="\n".join(audit_errors),
                render_error=render_error,
                run_key=run_key,
                cells=cells,
                quality=quality,
                mesh_reused=mesh_reused,
                shape=shape,
                end_time_s=end_time,
                solved_time_s=solved_value,
                wind_ms=wind,
                rpm=rpm,
                tip_speed_ratio=omega * float(meta.get("rotor_radius", 63.0)) / max(wind, 1e-9),
                cores=cores,
                wave_hs_m=meta.get("wave_height"),
                wave_period_s=meta.get("wave_period"),
                wave_length_m=meta.get("wave_length"),
                initial_delta_t_s=meta.get("initial_delta_t"),
                sea_z0_m=meta.get("z0"),
                friction_velocity_ms=meta.get("friction_velocity"),
                seconds=round(time.perf_counter() - started, 2),
                elapsed_seconds=round(time.time() - job_started_epoch, 1),
                estimated_remaining_seconds=0.0,
                eta_epoch=time.time(),
                **_mesh_budget_fields(case),
            )
            return

        if args.mode == "blade_wall":
            from .blade_boundary_layer_case import (
                BladeBoundaryLayerConfig,
                solve_and_audit,
            )

            payload = _read_json(case / "blade_wall_input.json")
            if not payload:
                raise RuntimeError("blade_wall_input.json is missing")
            manifest_path = case / "boundary_layer_manifest.json"
            if not manifest_path.is_file():
                raise RuntimeError(
                    "六层近壁网格尚未组装；请先运行近壁校核准备流程"
                )
            config = BladeBoundaryLayerConfig(
                wind_ms=float(payload.get("wind", 11.4)),
                rpm=float(payload.get("rpm", 12.0)),
                rotor_radius_m=float(payload.get("rotor_radius", 63.0)),
                root_radius_m=float(payload.get("root_radius", 1.5)),
                hub_z_m=float(payload.get("hub_z", 90.0)),
                rotor_x_m=float(payload.get("rotor_x", -8.19)),
                end_time_s=float(payload.get("end_time", 20.0)),
            )
            try:
                run_key = (case / "run_key.txt").read_text(
                    encoding="utf-8"
                ).strip()
            except OSError:
                run_key = ""
            recovering = bool(payload.get("resume", False))
            resume_from = _latest_solution_time(case) if recovering else 0
            if not recovering:
                # The accepted mesh is reusable, but forces, y+ and rendered
                # contours belong to the previous operating point. Removing
                # them before the solver starts prevents stale artifacts from
                # appearing as this run's result if post-processing fails.
                clear_blade_wall_diagnostics(case)
                clear_solution_times(case)
            elif resume_from > 0:
                set_resume_window(case, resume_from, resume_from + 20)
                config = BladeBoundaryLayerConfig(
                    wind_ms=config.wind_ms,
                    rpm=config.rpm,
                    rotor_radius_m=config.rotor_radius_m,
                    root_radius_m=config.root_radius_m,
                    hub_z_m=config.hub_z_m,
                    rotor_x_m=config.rotor_x_m,
                    end_time_s=resume_from + 20,
                )
            write_status(
                case,
                state="running",
                stage="六层近壁叶片求解准备",
                progress=0.38,
                mode="blade_wall",
                run_key=run_key,
                cells=_read_json(manifest_path).get("cells"),
                mesh_image=_read_json(manifest_path).get("mesh_image", ""),
                quality="Mesh OK · 六层近壁 · MMG 优化外场",
            )
            solve_started = time.perf_counter()
            summary = solve_and_audit(
                case,
                config=config,
                resume_from=resume_from,
                run_key=run_key,
            )
            write_status(
                case,
                seconds=round(time.perf_counter() - solve_started, 2),
                timings={"solve": round(time.perf_counter() - solve_started, 2)},
                **summary,
            )
            return

        if args.mode == "blade":
            from .blade_case import write_case
            from .blade_postprocess import render_blade_images
            from .blade_wall_mesh import plan_blade_wall_mesh

            payload = _read_json(case / "blade_input.json")
            try:
                run_key = (case / "run_key.txt").read_text(encoding="utf-8")
            except OSError:
                run_key = ""
            wind = float(payload.get("wind", 11.4))
            rpm = float(payload.get("rpm", 12.0))
            rotor_radius = float(payload.get("rotor_radius", 63.0))
            hub_z = float(payload.get("hub_z", 90.0))
            rotor_x = float(payload.get("rotor_x", -8.0))
            surface_level = int(payload.get("surface_level", 5))
            wall_plan = plan_blade_wall_mesh(
                wind_ms=wind,
                rpm=rpm,
                rotor_radius_m=rotor_radius,
                requested_rotor_level=surface_level,
                target_cells=int(payload.get("target_cells", 900_000)),
            )
            surface_layer_count = int(
                payload.get("surface_layer_count", wall_plan.n_layers)
            )
            first_layer_m = float(
                payload.get("first_layer_m", wall_plan.first_layer_m)
            )
            resume = bool(payload.get("resume", False))
            resume_from = _latest_solution_time(case)
            # Refresh dictionaries and the 0/ fields on every run. The
            # geometry, inlet speed and MRF omega are runtime inputs; reusing
            # an old mesh is fine, reusing an old U field is not.
            write_status(
                case,
                state="running",
                stage="刷新 NREL 5 MW 叶片算例",
                run_key=run_key,
            )
            write_case(
                case,
                wind=wind,
                rpm=rpm,
                rotor_radius=rotor_radius,
                hub_z=hub_z,
                rotor_x=rotor_x,
                surface_level=surface_level,
                surface_layer_count=surface_layer_count,
                first_layer_m=first_layer_m,
                end_time=max(1000, resume_from + 1000),
            )
            if resume and resume_from > 0:
                set_resume_window(case, resume_from, resume_from + 1000)

            cells, quality, reused = _ensure_generic_mesh(case, timings)
            if reused:
                cleared_times: list[str] = []
            else:
                cleared_times = clear_solution_times(case)
            quality_audit = audit_mesh_quality(case)
            write_status(
                case,
                state="running",
                stage=f"叶片 RANS 求解（{cells:,} 单元）",
                progress=0.32,
                cells=cells,
                quality=quality,
                blade_wall_mesh=wall_plan.as_dict(),
                cleared_times=cleared_times,
                **quality_audit,
            )
            solve_started = time.perf_counter()
            shutil.rmtree(case / "postProcessing", ignore_errors=True)
            log_parts: list[str] = []
            while True:
                run = _foam_run_with_progress(
                    case,
                    0.32,
                    0.58,
                    "叶片 RANS 迭代",
                    timeout=None,
                )
                chunk_log = (
                    run.get("stdout_full") or run.get("stdout_tail") or ""
                )
                log_parts.append(chunk_log)
                log_text = "".join(log_parts)
                (case / "log.foamRun").write_text(log_text, encoding="utf-8")
                if run.get("returncode") != 0:
                    from .vof_case import fatal_message

                    tail = (run.get("stdout_tail") or "") + "\n" + (
                        run.get("stderr_tail") or ""
                    )
                    raise RuntimeError(
                        f"叶片 RANS 求解失败：{fatal_message(tail)}"
                    )
                if pause_requested(case):
                    raise SolverPaused(
                        "叶片 RANS paused at a safe checkpoint"
                    )
                if solver_converged(chunk_log):
                    break
                latest = _latest_solution_time(case)
                if latest <= 0:
                    raise RuntimeError(
                        "叶片 RANS 退出但未产生时间步，不能判定为完成"
                    )
                set_resume_window(case, latest, latest + 1000)
                write_status(
                    case,
                    state="running",
                    stage=(
                        f"未达到收敛判据，从 t={latest} 自动续算到 "
                        f"t={latest + 1000}"
                    ),
                    progress=0.9,
                )
            timings["solve"] = round(time.perf_counter() - solve_started, 2)

            write_status(case, state="running", stage="生成叶片网格与流场图", progress=0.92)
            render_started = time.perf_counter()
            image_paths = {
                "surface_image": case / "blade_mesh.png",
                "mesh_image": case / "blade_mesh_volume.png",
                "flow_image": case / "blade_flow.png",
                "image": case / "blade_overview.png",
            }
            render_error = ""
            try:
                images = render_blade_images(
                    case,
                    mesh_png=image_paths["surface_image"],
                    volume_mesh_png=image_paths["mesh_image"],
                    flow_png=image_paths["flow_image"],
                    overview_png=image_paths["image"],
                    hub_x=rotor_x,
                    hub_z=hub_z,
                    rotor_radius=rotor_radius,
                )
            except Exception as error:  # noqa: BLE001
                # A converged solve remains a completed solve even if the
                # optional visualization backend fails. Keep its state honest
                # and expose the rendering error separately.
                render_error = str(error)
                images = {
                    key: str(path)
                    for key, path in image_paths.items()
                    if path.exists()
                }
            if image_paths["mesh_image"].is_file():
                _record_mesh_artifact(
                    case,
                    mode="blade",
                    image=image_paths["mesh_image"],
                    run_key=run_key,
                )
            timings["render"] = round(time.perf_counter() - render_started, 2)

            forces = read_forces(case)
            yplus = read_yplus(case, patch="blades")
            omega = rpm * 2.0 * math.pi / 60.0
            torque = abs(float(forces.get("moment_x_Nm", 0.0)))
            write_status(
                case,
                state="succeeded",
                stage="叶片 RANS 收敛",
                progress=1.0,
                mode="blade",
                solver="kOmegaSST",
                model="NREL 5 MW / MRF",
                run_key=run_key,
                cells=cells,
                quality=quality,
                mesh_reused=reused,
                cleared_times=cleared_times,
                **quality_audit,
                iterations=_solver_iterations(case),
                converged=True,
                rpm=rpm,
                tip_speed_ratio=omega * rotor_radius / max(wind, 1e-9),
                rotor_radius_m=rotor_radius,
                hub_z_m=hub_z,
                rotor_x_m=rotor_x,
                thrust_N=float(forces.get("drag_N", 0.0)),
                torque_Nm=torque,
                rotor_power_W=torque * omega,
                render_error=render_error,
                **images,
                **yplus,
                seconds=round(time.perf_counter() - started, 2),
                timings=timings,
            )
            return

        cells, quality, reused = _ensure_generic_mesh(case, timings)
        if args.mode in {"cloud", "rans3d"} and not recovering:
            clear_solution_times(case)
        if args.mode in {"cloud", "rans3d"}:
            _ensure_running_mesh_preview(
                case,
                mode=args.mode,
                image=case / MESH_PREVIEW,
                run_key=run_key,
            )
        if args.mode == "mesh":
            image = case / MESH_PREVIEW
            write_status(case, state="running", stage="生成网格预览")
            render_started = time.perf_counter()
            render_case_images(case, mesh_png=image)
            _record_mesh_artifact(
                case,
                mode="mesh",
                image=image,
                run_key=run_key,
            )
            timings["render_mesh"] = round(time.perf_counter() - render_started, 2)
            write_status(
                case,
                state="succeeded",
                stage="网格完成",
                progress=1.0,
                mode="mesh",
                image=str(image),
                cells=cells,
                quality=quality,
                mesh_reused=reused,
                **_mesh_budget_fields(case),
                seconds=round(time.perf_counter() - started, 2),
                timings=timings,
            )
            return

        if args.mode == "rans3d":
            resume_from = _latest_solution_time(case) if recovering else 0
            if resume_from > 0:
                set_resume_window(case, resume_from, resume_from + 1000)
            write_status(
                case,
                state="running",
                stage=(
                    f"三维 RANS 从 t={resume_from} 自动续算"
                    if resume_from > 0
                    else "三维 RANS 求解（k-ω SST）"
                ),
            )
            solve_started = time.perf_counter()
            if resume_from <= 0:
                shutil.rmtree(case / "postProcessing", ignore_errors=True)
            run, log_text = _steady_until_converged(
                case,
                base=0.15,
                span=0.8,
                label="三维 RANS 迭代",
            )
            timings["solve"] = round(time.perf_counter() - solve_started, 2)
            (case / "log.foamRun").write_text(log_text, encoding="utf-8")

            mesh_image = case / MESH_PREVIEW
            cloud_image = case / CLOUD_IMAGE
            write_status(case, state="running", stage="生成三维速度云图")
            render_started = time.perf_counter()
            render_case_images(
                case,
                mesh_png=mesh_image,
                cloud_png=cloud_image,
                field="U",
                slice_z=args.slice_z,
            )
            timings["render"] = round(time.perf_counter() - render_started, 2)

            forces = read_forces(case)
            yplus = read_yplus(case)
            avg_yplus = float(yplus.get("yplus_avg", 0.0))
            yplus_gate = (
                30.0 <= avg_yplus <= 300.0
                and float(yplus.get("yplus_min", 0.0)) >= 30.0
            )
            write_status(
                case,
                state="succeeded",
                stage="三维 RANS 收敛",
                progress=1.0,
                mode="rans3d",
                solver="kOmegaSST",
                image=str(cloud_image),
                mesh_image=str(mesh_image),
                cells=cells,
                quality=quality,
                mesh_reused=reused,
                iterations=_solver_iterations(case),
                slice_z_m=args.slice_z,
                converged=True,
                yplus_gate_passed=yplus_gate,
                yplus_limits=[30.0, 300.0],
                seconds=round(time.perf_counter() - started, 2),
                timings=timings,
                **_mesh_budget_fields(case),
                **forces,
                **yplus,
            )
            return

        resume_from = (
            _latest_solution_time(case, fields=("U", "p"))
            if recovering
            else 0
        )
        if resume_from > 0:
            set_resume_window(case, resume_from, resume_from + 1000)
        write_status(
            case,
            state="running",
            stage=(
                f"稳态 SIMPLE 从 t={resume_from} 自动续算"
                if resume_from > 0
                else "求解流场（稳态 SIMPLE）"
            ),
        )
        solve_started = time.perf_counter()
        # A previous run leaves postProcessing/forces and yPlus behind; reading
        # them back would report the old run's numbers (measured: three
        # different meshes returned byte-identical y+ output).
        if resume_from <= 0:
            shutil.rmtree(case / "postProcessing", ignore_errors=True)
        run, log_text = _steady_until_converged(
            case,
            base=0.15,
            span=0.8,
            label="稳态 SIMPLE 迭代",
            solution_fields=("U", "p"),
        )
        timings["solve"] = round(time.perf_counter() - solve_started, 2)
        (case / "log.foamRun").write_text(log_text, encoding="utf-8")

        mesh_image = case / MESH_PREVIEW
        cloud_image = case / CLOUD_IMAGE
        mesh_points = case / "constant" / "polyMesh" / "points"
        # A mesh preview that is still newer than the mesh itself is already
        # the picture of this exact mesh; rebuilding it would be paid time for
        # an identical file.
        keep_mesh_image = (
            reused
            and mesh_image.exists()
            and mesh_points.exists()
            and mesh_image.stat().st_mtime >= mesh_points.stat().st_mtime
        )
        write_status(case, state="running", stage="生成速度云图")
        render_started = time.perf_counter()
        render_case_images(
            case,
            mesh_png=None if keep_mesh_image else mesh_image,
            cloud_png=cloud_image,
            field="U",
            slice_z=args.slice_z,
        )
        _record_mesh_artifact(
            case,
            mode="cloud",
            image=mesh_image,
            run_key=run_key,
        )
        timings["render"] = round(time.perf_counter() - render_started, 2)
        forces = read_forces(case)
        write_status(
            case,
            state="succeeded",
            stage="稳态 SIMPLE 收敛",
            progress=1.0,
            mode="cloud",
            image=str(cloud_image),
            mesh_image=str(mesh_image),
            cells=cells,
            quality=quality,
            mesh_reused=reused,
            iterations=_solver_iterations(case),
            converged=True,
            slice_z_m=args.slice_z,
            seconds=round(time.perf_counter() - started, 2),
            timings=timings,
            **_mesh_budget_fields(case),
            **forces,
        )
    except SolverPaused:
        try:
            if args.mode == "vof":
                from .vof_case import latest_complete_time

                paused_time = latest_complete_time(case)
            elif args.mode == "cloud":
                paused_time = _latest_solution_time(
                    case,
                    fields=("U", "p"),
                )
            else:
                paused_time = _latest_solution_time(case)
        except Exception:  # noqa: BLE001
            paused_time = 0
        previous = _read_json(case / "job_status.json")
        write_status(
            case,
            state="paused",
            mode=args.mode,
            stage="已安全暂停，完成当前时间步并写入磁盘",
            paused_time=paused_time,
            progress=previous.get("progress", 0.0),
            **paused_status_fields(case),
            seconds=round(time.perf_counter() - started, 2),
            timings=timings,
        )
        sys.exit(0)
    except Exception as error:  # noqa: BLE001
        detail = traceback.format_exc()
        (case / "job.log").write_text(detail, encoding="utf-8")
        write_status(
            case,
            state=(
                "interrupted"
                if os.environ.get("FWF_SUPERVISED") == "1"
                else "failed"
            ),
            mode=args.mode,
            error=str(error),
            recoverable=os.environ.get("FWF_SUPERVISED") == "1",
            interrupted_at_stage=(
                _read_json(case / "job_status.json").get("stage", "")
            ),
            log=str(case / "job.log"),
            seconds=round(time.perf_counter() - started, 2),
            timings=timings,
        )
        sys.exit(1)
    finally:
        _keep_system_awake(False)


if __name__ == "__main__":
    main()
