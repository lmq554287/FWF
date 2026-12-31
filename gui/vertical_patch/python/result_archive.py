"""Create small, deletable history snapshots without touching live cases."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


COPY_NAMES = (
    "job_status.json",
    "run_key.txt",
    "vof_input.json",
    "vof_metadata.json",
    "blade_input.json",
    "blade_wall_input.json",
    "vawt_input.json",
    "vawt_results.json",
    "vawt_azimuth.csv",
    "boundary_layer_manifest.json",
    "mesh_state.json",
    "mesh_report.json",
    "mesh_artifact.json",
    "vof_mesh.png",
    "vof_wake.png",
    "vof_surface.png",
    "vof_overview.png",
    "vof_pressure.png",
    "vof_near.png",
    "mesh_preview.png",
    "cloud_Umag.png",
    "blade_mesh.png",
    "blade_mesh_volume.png",
    "blade_flow.png",
    "blade_overview.png",
    "blade_wall_mesh.png",
    "blade_wall_pressure.png",
    "vawt_mesh.png",
    "vawt_wake.png",
    "vawt_torque.png",
    "log.surfaceCheck.blades",
    "log.surfaceCheck.hub",
    "log.surfaceCheck.floating",
    "log.surfaceCheck.tower",
    "log.surfaceCheck.nacelle",
    "log.checkMesh.all",
    "log.foamRun",
    "log.streaming",
    "log.checkMesh",
    "log.gmshToFoam",
    "job.log",
)
COPY_DIRS = ("blade_audit",)
STATUS_ARTIFACT_KEYS = (
    "image",
    "mesh_image",
    "wake_image",
    "surface_image",
    "flow_image",
    "pressure_image",
    "cp_image",
    "yplus_histogram_image",
    "yplus_span_image",
    "yplus_audit_report",
    "yplus_audit_manifest",
    "torque_image",
)


def _archive_key(case: Path, status: dict[str, Any]) -> str:
    source = str(status.get("run_key") or "")
    job_id = str(status.get("job_id") or "")
    if source and job_id:
        source = f"{source}|job:{job_id}"
    if not source:
        source = (
            f"{case.resolve()}|{status.get('mode', '')}|"
            f"{status.get('seconds', '')}|{status.get('stage', '')}"
        )
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def _repair_archive_paths(
    target: Path,
    status: dict[str, Any],
    *,
    reported_target: Path | None = None,
) -> None:
    """Bind status and audit-manifest paths to files inside the archive."""
    reported = reported_target or target
    archived_audit_manifest = target / "blade_audit" / "manifest.json"
    if archived_audit_manifest.is_file():
        try:
            audit_manifest = json.loads(
                archived_audit_manifest.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            audit_manifest = None
        if isinstance(audit_manifest, dict):
            artifacts = audit_manifest.get("artifacts")
            if isinstance(artifacts, dict):
                for name, record in artifacts.items():
                    if not isinstance(record, dict):
                        continue
                    archived_path = target / "blade_audit" / Path(str(name)).name
                    if archived_path.is_file():
                        record["path"] = str(
                            (
                                reported
                                / "blade_audit"
                                / archived_path.name
                            ).resolve()
                        )
                archived_audit_manifest.write_text(
                    json.dumps(audit_manifest, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    archived_status = dict(status)
    for image_key in STATUS_ARTIFACT_KEYS:
        name = Path(str(archived_status.get(image_key, ""))).name
        for candidate in (target / name, target / "blade_audit" / name):
            if name and candidate.is_file():
                relative = candidate.relative_to(target)
                archived_status[image_key] = str((reported / relative).resolve())
                break
    for key in (
        "yplus_audit_report",
        "yplus_audit_manifest",
        "yplus_histogram_image",
        "yplus_span_image",
        "cp_image",
    ):
        name = Path(str(archived_status.get(key, ""))).name
        candidate = target / "blade_audit" / name
        if name and candidate.is_file():
            archived_status[key] = str(
                (reported / "blade_audit" / name).resolve()
            )
    (target / "job_status.json").write_text(
        json.dumps(archived_status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def archive_completed_case(
    case: str | Path,
    archive_root: str | Path,
    status: dict[str, Any] | None = None,
) -> Path | None:
    """Copy compact result artifacts for one completed case.

    The live case is never moved or modified. Failed/running jobs are not
    archived.
    """
    case = Path(case).resolve()
    if status is None:
        try:
            status = json.loads(
                (case / "job_status.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
    assert status is not None
    if status.get("state") != "succeeded":
        return None
    status = dict(status)
    if not status.get("run_key"):
        try:
            status["run_key"] = (case / "run_key.txt").read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            pass
    root = Path(archive_root)
    root.mkdir(parents=True, exist_ok=True)
    archive_key = _archive_key(case, status)
    for manifest in root.glob("*/archive.json"):
        try:
            existing = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if existing.get("archive_key") == archive_key:
            _repair_archive_paths(manifest.parent, status)
            return manifest.parent

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = str(status.get("mode", "result"))
    target = root / f"{stamp}_{case.name}_{mode}_{archive_key}"
    staging = root / f".{target.name}.{os.getpid()}.{datetime.now().microsecond}.tmp"
    staging.mkdir(parents=True, exist_ok=False)
    copied: list[str] = []
    for name in COPY_NAMES:
        source = case / name
        if source.is_file():
            shutil.copy2(source, staging / name)
            copied.append(name)
    for name in COPY_DIRS:
        source = case / name
        if name == "blade_audit" and status.get("yplus_audit_state") != "complete":
            continue
        if name == "blade_audit":
            try:
                audit_identity = json.loads(
                    (source / "manifest.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            if (
                not isinstance(audit_identity, dict)
                or audit_identity.get("run_key") != status.get("run_key")
            ):
                continue
        if source.is_dir():
            shutil.copytree(source, staging / name)
            copied.extend(
                str(path.relative_to(staging))
                for path in (staging / name).rglob("*")
                if path.is_file()
            )
    _repair_archive_paths(staging, status, reported_target=target)
    manifest = {
        "archive_key": archive_key,
        "source_case": str(case),
        "archived_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "run_key": status.get("run_key", ""),
        "job_id": status.get("job_id", ""),
        "files": copied,
    }
    try:
        (staging / "archive.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        staging.replace(target)
    except FileExistsError:
        shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def archive_existing_results(
    cases_root: str | Path,
    archive_root: str | Path,
) -> list[Path]:
    """Archive any already-succeeded live cases without modifying them."""
    archived: list[Path] = []
    root = Path(cases_root)
    if not root.is_dir():
        return archived
    for case in root.iterdir():
        if not case.is_dir():
            continue
        result = archive_completed_case(case, archive_root)
        if result is not None:
            archived.append(result)
    return archived
