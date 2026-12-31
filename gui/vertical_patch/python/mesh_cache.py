"""Cross-case content-addressed cache for validated OpenFOAM meshes."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .mesh_budget import cell_budget_metrics


MESH_CACHE_VERSION = 2


class MeshCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        lock_path = self.root / f"{key}.lock"
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                # LK_LOCK gives up after roughly ten seconds, but a real blade
                # mesh can take much longer. Wait until the owner closes the
                # descriptor; the OS releases it if that process dies.
                while True:
                    try:
                        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def entry(self, key: str) -> Path:
        return self.root / key

    def has(self, key: str) -> bool:
        entry = self.entry(key)
        try:
            state = json.loads(
                (entry / "mesh_state.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return False
        if not isinstance(state, dict):
            return False
        try:
            cells = int(state.get("cells", 0))
            target = int(state.get("target_cells", 0))
            actual = int(state.get("actual_cells", 0))
        except (TypeError, ValueError):
            return False
        budget = cell_budget_metrics(target, cells) if target > 0 else {}
        poly = entry / "polyMesh"
        try:
            rotor_zone_present = "rotorZone" in (
                poly / "cellZones"
            ).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            rotor_zone_present = False
        return (
            state.get("cache_version") == MESH_CACHE_VERSION
            and state.get("mesh_key") == key
            and state.get("standard_checkmesh_ok") is True
            and cells > 0
            and target > 0
            and actual == cells
            and state.get("cell_budget_ok") is True
            and bool(budget.get("cell_budget_ok"))
            and all(
                (poly / name).is_file()
                for name in (
                    "points",
                    "faces",
                    "owner",
                    "neighbour",
                    "boundary",
                    "cellZones",
                )
            )
            and rotor_zone_present
            and all(
                (poly / "sets" / name).is_file()
                for name in ("bladeFaces", "towerFaces")
            )
        )

    def load(self, case: str | Path, key: str) -> dict | None:
        if not self.has(key):
            return None
        case = Path(case).resolve()
        entry = self.entry(key)
        destination = case / "constant" / "polyMesh"
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=".mesh-load-",
                dir=str(destination.parent),
            )
        )
        try:
            shutil.copytree(entry / "polyMesh", staging / "polyMesh")
            if destination.exists():
                backup = destination.with_name(
                    f".polyMesh-old-{os.getpid()}"
                )
                if backup.exists():
                    shutil.rmtree(backup)
                destination.replace(backup)
                try:
                    (staging / "polyMesh").replace(destination)
                except Exception:
                    backup.replace(destination)
                    raise
                finally:
                    shutil.rmtree(backup, ignore_errors=True)
            else:
                (staging / "polyMesh").replace(destination)
            state = json.loads(
                (entry / "mesh_state.json").read_text(encoding="utf-8")
            )
            (case / "mesh_state.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return state
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def store(self, case: str | Path, key: str) -> Path | None:
        case = Path(case).resolve()
        source = case / "constant" / "polyMesh"
        state_path = case / "mesh_state.json"
        if not source.is_dir() or not state_path.is_file():
            return None
        destination = self.entry(key)
        if self.has(key):
            return destination
        staging = Path(
            tempfile.mkdtemp(prefix=f".{key}-", dir=str(self.root))
        )
        try:
            shutil.copytree(source, staging / "polyMesh")
            shutil.copy2(state_path, staging / "mesh_state.json")
            try:
                if destination.exists() and not self.has(key):
                    shutil.rmtree(destination)
                staging.replace(destination)
            except OSError:
                # Another worker published the identical key while this worker
                # was copying. Its atomic entry wins.
                if not self.has(key):
                    raise
            return destination
        finally:
            shutil.rmtree(staging, ignore_errors=True)
