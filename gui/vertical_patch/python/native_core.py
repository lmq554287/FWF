"""ctypes binding for the small, stable C++ native core."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT / "c_core" / (
    "fwt_native.dll" if os.name == "nt" else "libfwt_native.so"
)


class NativeCoreError(RuntimeError):
    pass


class VofKeyParams(ctypes.Structure):
    _fields_ = [
        ("wind", ctypes.c_double),
        ("rpm", ctypes.c_double),
        ("end_time", ctypes.c_double),
        ("diameter", ctypes.c_double),
        ("draft", ctypes.c_double),
        ("mesh_level", ctypes.c_int),
        ("target_cells", ctypes.c_int),
        ("shape", ctypes.c_char_p),
        ("case_revision", ctypes.c_char_p),
        ("generator_revision", ctypes.c_char_p),
        ("motion", ctypes.c_int),
        ("local_inflow", ctypes.c_int),
        ("abl", ctypes.c_int),
        ("current", ctypes.c_double),
        ("wave_height", ctypes.c_double),
        ("wave_period", ctypes.c_double),
    ]


class ComputePlan(ctypes.Structure):
    _fields_ = [
        ("ranks_per_case", ctypes.c_int),
        ("concurrent_cases", ctypes.c_int),
        ("cores_reserved", ctypes.c_int),
        ("memory_reserved_gb", ctypes.c_double),
    ]


class SystemCapacity(ctypes.Structure):
    _fields_ = [
        ("physical_cores", ctypes.c_int),
        ("logical_processors", ctypes.c_int),
        ("total_memory_gb", ctypes.c_double),
        ("available_memory_gb", ctypes.c_double),
    ]


class DiskCapacity(ctypes.Structure):
    _fields_ = [
        ("available_bytes", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
    ]


class ProcessCompletion(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_char * 128),
        ("returncode", ctypes.c_int),
        ("seconds", ctypes.c_double),
    ]


class MeshArtifact(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("run_key", ctypes.c_char * 128),
        ("shape", ctypes.c_char * 32),
        ("mode", ctypes.c_char * 32),
        ("stage", ctypes.c_char * 128),
        ("image_path", ctypes.c_char * 1024),
        ("image_sha256", ctypes.c_char * 65),
        ("mesh_inputs_sha256", ctypes.c_char * 65),
        ("cells", ctypes.c_uint64),
        ("target_cells", ctypes.c_uint64),
        ("actual_cells", ctypes.c_uint64),
        ("created_at_epoch", ctypes.c_double),
        ("cell_budget_ok", ctypes.c_int),
        ("standard_checkmesh_ok", ctypes.c_int),
        ("solve_completed", ctypes.c_int),
        ("reserved", ctypes.c_int),
    ]


class NativeCore:
    def __init__(self, library: str | Path | None = None) -> None:
        path = Path(
            library
            or os.environ.get("FWF_NATIVE_CORE")
            or DEFAULT_LIBRARY
        )
        if not path.is_file():
            script = ROOT / (
                "build_native.bat" if os.name == "nt" else "build_native.sh"
            )
            if path == DEFAULT_LIBRARY and script.is_file():
                command = (
                    ["cmd", "/c", str(script)]
                    if os.name == "nt"
                    else ["bash", str(script)]
                )
                subprocess.run(
                    command,
                    cwd=ROOT,
                    check=True,
                    capture_output=True,
                )
            if not path.is_file():
                raise NativeCoreError(
                    f"native core not built: {path}; run {script.name}"
                )
        self.library_path = path
        self.lib = ctypes.CDLL(str(path))
        self._bind()

    def _bind(self) -> None:
        self.lib.fwt_vof_run_key.argtypes = [
            ctypes.POINTER(VofKeyParams),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.fwt_vof_run_key.restype = ctypes.c_int
        self.lib.fwt_sha256_files.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.fwt_sha256_files.restype = ctypes.c_int
        self.lib.fwt_sha256_file_content.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.fwt_sha256_file_content.restype = ctypes.c_int
        self.lib.fwt_mesh_cache_key.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.fwt_mesh_cache_key.restype = ctypes.c_int
        self.lib.fwt_plan_compute.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.POINTER(ComputePlan),
        ]
        self.lib.fwt_plan_compute.restype = ctypes.c_int
        self.lib.fwt_cartesian_size.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.fwt_cartesian_size.restype = ctypes.c_int
        self.lib.fwt_cartesian_fill.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.fwt_cartesian_fill.restype = ctypes.c_int
        self.lib.fwt_partition_work.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
        ]
        self.lib.fwt_partition_work.restype = ctypes.c_int
        self.lib.fwt_system_capacity.argtypes = [
            ctypes.POINTER(SystemCapacity),
        ]
        self.lib.fwt_system_capacity.restype = ctypes.c_int
        self.lib.fwt_disk_capacity.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(DiskCapacity),
        ]
        self.lib.fwt_disk_capacity.restype = ctypes.c_int
        self.lib.fwt_mesh_artifact_publish.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(MeshArtifact),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.fwt_mesh_artifact_publish.restype = ctypes.c_int
        self.lib.fwt_mesh_artifact_load.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(MeshArtifact),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.fwt_mesh_artifact_load.restype = ctypes.c_int
        self.lib.fwt_supervisor_create.argtypes = [ctypes.c_size_t]
        self.lib.fwt_supervisor_create.restype = ctypes.c_void_p
        self.lib.fwt_supervisor_destroy.argtypes = [ctypes.c_void_p]
        self.lib.fwt_supervisor_destroy.restype = None
        self.lib.fwt_supervisor_submit.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
            ctypes.c_char_p,
        ]
        self.lib.fwt_supervisor_submit.restype = ctypes.c_int
        self.lib.fwt_supervisor_poll.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessCompletion),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.fwt_supervisor_poll.restype = ctypes.c_int
        self.lib.fwt_supervisor_cancel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.fwt_supervisor_cancel.restype = ctypes.c_int
        self.lib.fwt_supervisor_active.argtypes = [ctypes.c_void_p]
        self.lib.fwt_supervisor_active.restype = ctypes.c_size_t

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code != 0:
            raise NativeCoreError(f"{operation} failed with code {code}")

    def vof_run_key(
        self,
        *,
        wind: float,
        rpm: float,
        end_time: float,
        shape: str,
        diameter: float,
        draft: float,
        mesh_level: int,
        target_cells: int,
        case_revision: str,
        generator_revision: str,
        motion: bool = True,
        local_inflow: bool = True,
        abl: bool = True,
        current: float = 0.0,
        wave_height: float | None = None,
        wave_period: float | None = None,
    ) -> str:
        params = VofKeyParams(
            wind,
            rpm,
            end_time,
            diameter,
            draft,
            int(mesh_level),
            int(target_cells),
            shape.encode("utf-8"),
            case_revision.encode("ascii"),
            generator_revision.encode("ascii"),
            int(bool(motion)),
            int(bool(local_inflow)),
            int(bool(abl)),
            float(current),
            -1.0 if wave_height is None else float(wave_height),
            -1.0 if wave_period is None else float(wave_period),
        )
        output = ctypes.create_string_buffer(512)
        self._check(
            self.lib.fwt_vof_run_key(
                ctypes.byref(params),
                output,
                len(output),
            ),
            "fwt_vof_run_key",
        )
        return output.value.decode("utf-8")

    @staticmethod
    def _path_array(paths: Sequence[str | Path]) -> tuple[Any, ...]:
        values = [os.fsencode(str(Path(path))) for path in paths]
        array_type = ctypes.c_char_p * len(values)
        return values, array_type(*values)

    def sha256_files(self, paths: Sequence[str | Path]) -> str:
        if not paths:
            raise NativeCoreError("sha256_files requires at least one path")
        _values, array = self._path_array(paths)
        output = ctypes.create_string_buffer(65)
        self._check(
            self.lib.fwt_sha256_files(
                array,
                len(paths),
                output,
                len(output),
            ),
            "fwt_sha256_files",
        )
        return output.value.decode("ascii")

    def sha256_file_content(self, path: str | Path) -> str:
        output = ctypes.create_string_buffer(65)
        self._check(
            self.lib.fwt_sha256_file_content(
                os.fsencode(str(Path(path))),
                output,
                len(output),
            ),
            "fwt_sha256_file_content",
        )
        return output.value.decode("ascii")

    def mesh_cache_key(
        self,
        geometry_signature: str,
        paths: Sequence[str | Path],
    ) -> str:
        if not paths:
            raise NativeCoreError("mesh_cache_key requires at least one path")
        _values, array = self._path_array(paths)
        output = ctypes.create_string_buffer(65)
        self._check(
            self.lib.fwt_mesh_cache_key(
                geometry_signature.encode("ascii"),
                array,
                len(paths),
                output,
                len(output),
            ),
            "fwt_mesh_cache_key",
        )
        return output.value.decode("ascii")

    def plan_compute(
        self,
        *,
        physical_cores: int,
        memory_gb: float,
        requested_ranks: int,
        memory_per_case_gb: float,
        max_ranks_per_case: int = 32,
        reserve_cores: int = 1,
        reserve_memory_gb: float = 3.0,
    ) -> dict[str, int | float]:
        result = ComputePlan()
        self._check(
            self.lib.fwt_plan_compute(
                int(physical_cores),
                float(memory_gb),
                int(requested_ranks),
                float(memory_per_case_gb),
                int(max_ranks_per_case),
                int(reserve_cores),
                float(reserve_memory_gb),
                ctypes.byref(result),
            ),
            "fwt_plan_compute",
        )
        return {
            "ranks_per_case": result.ranks_per_case,
            "concurrent_cases": result.concurrent_cases,
            "cores_reserved": result.cores_reserved,
            "memory_reserved_gb": result.memory_reserved_gb,
        }

    def cartesian_grid(
        self,
        dimensions: Sequence[Sequence[float]],
    ) -> list[tuple[float, ...]]:
        if not dimensions or any(not values for values in dimensions):
            raise NativeCoreError("cartesian_grid requires non-empty dimensions")
        counts_values = [len(values) for values in dimensions]
        counts = (ctypes.c_size_t * len(counts_values))(*counts_values)
        total = ctypes.c_size_t()
        self._check(
            self.lib.fwt_cartesian_size(
                counts,
                len(counts_values),
                ctypes.byref(total),
            ),
            "fwt_cartesian_size",
        )
        flat_axes = [float(value) for values in dimensions for value in values]
        axes = (ctypes.c_double * len(flat_axes))(*flat_axes)
        output = (ctypes.c_double * (total.value * len(dimensions)))()
        self._check(
            self.lib.fwt_cartesian_fill(
                axes,
                counts,
                len(dimensions),
                0,
                total.value,
                output,
            ),
            "fwt_cartesian_fill",
        )
        width = len(dimensions)
        return [
            tuple(float(output[row * width + dim]) for dim in range(width))
            for row in range(total.value)
        ]

    def partition_work(
        self,
        total: int,
        workers: int,
    ) -> list[tuple[int, int]]:
        if total < 0 or workers <= 0:
            raise NativeCoreError("invalid work partition")
        begins = (ctypes.c_size_t * workers)()
        ends = (ctypes.c_size_t * workers)()
        self._check(
            self.lib.fwt_partition_work(
                int(total),
                int(workers),
                begins,
                ends,
                workers,
            ),
            "fwt_partition_work",
        )
        return [(int(begins[index]), int(ends[index])) for index in range(workers)]

    def system_capacity(self) -> dict[str, int | float]:
        capacity = SystemCapacity()
        self._check(
            self.lib.fwt_system_capacity(ctypes.byref(capacity)),
            "fwt_system_capacity",
        )
        return {
            "physical_cores": capacity.physical_cores,
            "logical_processors": capacity.logical_processors,
            "total_memory_gb": capacity.total_memory_gb,
            "available_memory_gb": capacity.available_memory_gb,
        }

    def disk_capacity(self, path: str | Path) -> dict[str, int]:
        capacity = DiskCapacity()
        self._check(
            self.lib.fwt_disk_capacity(
                os.fsencode(str(Path(path))),
                ctypes.byref(capacity),
            ),
            "fwt_disk_capacity",
        )
        return {
            "available_bytes": int(capacity.available_bytes),
            "total_bytes": int(capacity.total_bytes),
        }

    @staticmethod
    def _fixed_text(
        artifact: MeshArtifact,
        field_name: str,
        value: str,
        name: str,
        capacity: int,
    ) -> None:
        encoded = str(value).encode("utf-8")
        if len(encoded) >= int(capacity):
            raise NativeCoreError(f"{name} exceeds native field size")
        setattr(artifact, field_name, encoded)

    def mesh_artifact_publish(
        self,
        case_dir: str | Path,
        *,
        run_key: str,
        shape: str,
        mode: str,
        stage: str,
        image_path: str | Path,
        image_sha256: str,
        mesh_inputs_sha256: str,
        cells: int,
        target_cells: int,
        actual_cells: int,
        created_at_epoch: float,
        cell_budget_ok: bool,
        standard_checkmesh_ok: bool,
        solve_completed: bool,
    ) -> None:
        artifact = MeshArtifact()
        artifact.magic = 0x4657544D
        artifact.version = 1
        self._fixed_text(artifact, "run_key", run_key, "run_key", 128)
        self._fixed_text(artifact, "shape", shape, "shape", 32)
        self._fixed_text(artifact, "mode", mode, "mode", 32)
        self._fixed_text(artifact, "stage", stage, "stage", 128)
        self._fixed_text(
            artifact,
            "image_path",
            str(image_path),
            "image_path",
            1024,
        )
        self._fixed_text(
            artifact,
            "image_sha256",
            image_sha256,
            "image_sha256",
            65,
        )
        self._fixed_text(
            artifact,
            "mesh_inputs_sha256",
            mesh_inputs_sha256,
            "mesh_inputs_sha256",
            65,
        )
        artifact.cells = int(cells)
        artifact.target_cells = int(target_cells)
        artifact.actual_cells = int(actual_cells)
        artifact.created_at_epoch = float(created_at_epoch)
        artifact.cell_budget_ok = int(bool(cell_budget_ok))
        artifact.standard_checkmesh_ok = int(bool(standard_checkmesh_ok))
        artifact.solve_completed = int(bool(solve_completed))
        error = ctypes.create_string_buffer(1024)
        code = self.lib.fwt_mesh_artifact_publish(
            os.fsencode(str(Path(case_dir))),
            ctypes.byref(artifact),
            error,
            len(error),
        )
        if code != 0:
            message = error.value.decode("utf-8", errors="replace")
            raise NativeCoreError(
                f"fwt_mesh_artifact_publish failed: {message}"
            )

    def mesh_artifact_load(
        self,
        case_dir: str | Path,
    ) -> dict[str, Any] | None:
        artifact = MeshArtifact()
        error = ctypes.create_string_buffer(1024)
        code = self.lib.fwt_mesh_artifact_load(
            os.fsencode(str(Path(case_dir))),
            ctypes.byref(artifact),
            error,
            len(error),
        )
        if code == 3:
            return None
        if code != 0:
            message = error.value.decode("utf-8", errors="replace")
            raise NativeCoreError(f"fwt_mesh_artifact_load failed: {message}")
        return {
            "schema": 2,
            "run_key": artifact.run_key.decode("utf-8"),
            "shape": artifact.shape.decode("utf-8"),
            "mode": artifact.mode.decode("utf-8"),
            "stage": artifact.stage.decode("utf-8"),
            "image": artifact.image_path.decode("utf-8"),
            "image_sha256": artifact.image_sha256.decode("ascii"),
            "mesh_inputs_sha256": artifact.mesh_inputs_sha256.decode("ascii"),
            "cells": int(artifact.cells),
            "target_cells": int(artifact.target_cells),
            "actual_cells": int(artifact.actual_cells),
            "created_at_epoch": float(artifact.created_at_epoch),
            "cell_budget_ok": bool(artifact.cell_budget_ok),
            "standard_checkmesh_ok": bool(artifact.standard_checkmesh_ok),
            "solve_completed": bool(artifact.solve_completed),
        }

    def supervisor(self, max_workers: int) -> "NativeSupervisor":
        return NativeSupervisor(self.lib, max_workers)


class NativeSupervisor:
    def __init__(self, library: ctypes.CDLL, max_workers: int) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be positive")
        self.lib = library
        self.max_workers = int(max_workers)
        self._handle = self.lib.fwt_supervisor_create(self.max_workers)
        if not self._handle:
            raise NativeCoreError("fwt_supervisor_create failed")

    def submit(
        self,
        key: str,
        command: Sequence[str],
        cwd: str | Path,
    ) -> None:
        if not command:
            raise ValueError("command must not be empty")
        encoded_key = key.encode("utf-8")
        encoded = [str(part).encode("utf-8") for part in command]
        array_type = ctypes.c_char_p * len(encoded)
        argv = array_type(*encoded)
        code = self.lib.fwt_supervisor_submit(
            self._handle,
            encoded_key,
            argv,
            len(encoded),
            os.fsencode(str(Path(cwd))),
        )
        if code != 0:
            raise NativeCoreError(f"fwt_supervisor_submit failed with code {code}")

    def poll(self) -> list[dict[str, str | int | float]]:
        output = (ProcessCompletion * self.max_workers)()
        count = ctypes.c_size_t()
        code = self.lib.fwt_supervisor_poll(
            self._handle,
            output,
            self.max_workers,
            ctypes.byref(count),
        )
        if code != 0:
            raise NativeCoreError(f"fwt_supervisor_poll failed with code {code}")
        return [
            {
                "key": output[index].key.decode("utf-8"),
                "returncode": int(output[index].returncode),
                "seconds": float(output[index].seconds),
            }
            for index in range(count.value)
        ]

    def cancel(self, key: str) -> None:
        code = self.lib.fwt_supervisor_cancel(
            self._handle,
            key.encode("utf-8"),
        )
        if code != 0:
            raise NativeCoreError(f"fwt_supervisor_cancel failed with code {code}")

    @property
    def active_count(self) -> int:
        return int(self.lib.fwt_supervisor_active(self._handle))

    def close(self) -> None:
        if self._handle:
            self.lib.fwt_supervisor_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


_NATIVE: NativeCore | None = None


def native() -> NativeCore:
    global _NATIVE
    if _NATIVE is None:
        _NATIVE = NativeCore()
    return _NATIVE
