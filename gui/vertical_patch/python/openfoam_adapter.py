from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = PROJECT_ROOT / "openfoam" / "template"
PROJECT_RUNTIME = PROJECT_ROOT / "runtime" / "blueCFD"


def hidden_process_options() -> tuple[int, subprocess.STARTUPINFO | None]:
    if os.name != "nt":
        return 0, None
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return getattr(subprocess, "CREATE_NO_WINDOW", 0), startupinfo


def _candidate_roots() -> list[Path]:
    roots = [
        PROJECT_RUNTIME / "2024",
        PROJECT_RUNTIME,
    ]
    for key in ("BLUECFD_HOME", "WM_PROJECT_DIR", "FOAM_RUN"):
        value = os.environ.get(key)
        if value:
            roots.append(Path(value))
    return [root for root in roots if str(root) and root.exists()]


def _find_tool(root: Path, names: tuple[str, ...]) -> str | None:
    direct = [
        root / "OpenFOAM-12" / "platforms" / "mingw_w64Gcc" / "bin",
        root / "OpenFOAM-12" / "bin",
        root / "msys64" / "usr" / "bin",
        root / "ParaView" / "bin",
        root / "paraview" / "bin",
        root / "AddOns" / "ParaView" / "bin",
        root / "AddOns" / "paraview" / "bin",
    ]
    platforms = root / "OpenFOAM-12" / "platforms"
    if platforms.is_dir():
        direct.extend(
            folder / "bin"
            for folder in platforms.iterdir()
            if folder.is_dir()
        )
    for folder in direct:
        for name in names:
            candidate = folder / name
            if candidate.exists():
                return str(candidate)
    return None


def detect_openfoam() -> dict[str, Any]:
    solver = next(
        (shutil.which(name) for name in ("foamRun", "simpleFoam", "interFoam") if shutil.which(name)),
        None,
    )
    block_mesh = shutil.which("blockMesh")
    roots = _candidate_roots()
    root = roots[0] if roots else None
    bash = shutil.which("bash") or (
        _find_tool(root, ("bash.exe",)) if root else None
    )
    snappy = shutil.which("snappyHexMesh") or (
        _find_tool(root, ("snappyHexMesh.exe",)) if root else None
    )
    foam_vtk = shutil.which("foamToVTK") or (
        _find_tool(root, ("foamToVTK.exe",)) if root else None
    )
    paraview = shutil.which("paraview") or (
        _find_tool(root, ("paraview.exe",)) if root else None
    )
    pvpython = shutil.which("pvpython") or (
        _find_tool(root, ("pvpython.exe",)) if root else None
    )
    if solver is None and root is not None:
        solver = _find_tool(root, ("foamRun.exe", "simpleFoam.exe", "interFoam.exe"))
    if block_mesh is None and root is not None:
        block_mesh = _find_tool(root, ("blockMesh.exe",))
    available = (
        solver is not None
        or block_mesh is not None
        or (root is not None and (root / "OpenFOAM-12").exists())
    )
    return {
        "available": available,
        "solver": solver,
        "blockMesh": block_mesh,
        "root": str(root) if root else None,
        "wrapper": str(PROJECT_ROOT / "runtime" / "run_openfoam.bat")
        if (PROJECT_ROOT / "runtime" / "run_openfoam.bat").exists()
        else None,
        "bash": bash,
        "snappyHexMesh": snappy,
        "foamToVTK": foam_vtk,
        "paraview": paraview,
        "pvpython": pvpython,
        "message": (
            "OpenFOAM 已检测到，可运行模板案例"
            if available
            else "未检测到 OpenFOAM；适配器和模板已就绪，安装 blueCFD/OpenFOAM 后即可接入"
        ),
    }


def run_openfoam_command(
    case_dir: str | Path,
    args: list[str],
    timeout: int | None = None,
) -> dict[str, Any]:
    case = Path(case_dir).resolve()
    wrapper = PROJECT_ROOT / "runtime" / "run_openfoam.bat"
    if wrapper.exists():
        command = ["cmd", "/c", str(wrapper), str(case), *args]
    else:
        status = detect_openfoam()
        known_tools = {
            "blockMesh": status.get("blockMesh"),
            "snappyHexMesh": status.get("snappyHexMesh"),
            "foamRun": status.get("solver"),
            "foamToVTK": status.get("foamToVTK"),
        }
        root = Path(status["root"]) if status.get("root") else None
        executable = known_tools.get(args[0]) or shutil.which(args[0])
        if executable is None and root is not None:
            executable = _find_tool(root, (args[0], f"{args[0]}.exe"))
        if not executable:
            return {
                "status": "BLOCKED",
                "reason": f"{args[0]} is not available",
                "case": str(case),
            }
        command = [executable, *args[1:]]
    creationflags, startupinfo = hidden_process_options()
    completed = subprocess.run(
        command,
        cwd=case,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=creationflags,
        startupinfo=startupinfo,
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout_full": completed.stdout,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-2000:],
    }


def run_openfoam_command_streaming(
    case_dir: str | Path,
    args: list[str],
    on_line,
    timeout: int | None = None,
) -> dict[str, Any]:
    """Run a tool and hand each output line to ``on_line`` as it arrives.

    The solver writes ``Time = N`` per outer iteration; streaming that line is
    what makes the UI progress bar reflect real work instead of a timer.
    """
    case = Path(case_dir).resolve()
    wrapper = PROJECT_ROOT / "runtime" / "run_openfoam.bat"
    if wrapper.exists():
        command = ["cmd", "/c", str(wrapper), str(case), *args]
    else:
        status = detect_openfoam()
        known_tools = {
            "blockMesh": status.get("blockMesh"),
            "snappyHexMesh": status.get("snappyHexMesh"),
            "foamRun": status.get("solver"),
        }
        root = Path(status["root"]) if status.get("root") else None
        executable = known_tools.get(args[0]) or shutil.which(args[0])
        if executable is None and root is not None:
            executable = _find_tool(root, (args[0], f"{args[0]}.exe"))
        if not executable:
            return {
                "status": "BLOCKED",
                "reason": f"{args[0]} is not available",
                "case": str(case),
            }
        command = [executable, *args[1:]]
    creationflags, startupinfo = hidden_process_options()
    log_path = case / "log.streaming"
    started = time.perf_counter()
    lines: list[str] = []
    offset = 0
    carry = ""
    with log_path.open("wb") as stream_log:
        process = subprocess.Popen(
            command,
            cwd=case,
            stdin=subprocess.DEVNULL,
            stdout=stream_log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            startupinfo=startupinfo,
        )

        def drain() -> None:
            nonlocal offset, carry
            with log_path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
                offset = handle.tell()
            if not chunk:
                return
            text = carry + chunk.decode("utf-8", errors="replace")
            parts = text.splitlines(keepends=True)
            carry = parts.pop() if parts and not parts[-1].endswith(("\n", "\r")) else ""
            for line in parts:
                lines.append(line)
                try:
                    on_line(line.rstrip())
                except Exception:  # noqa: BLE001
                    pass

        # Windows console applications can fully buffer a stdout pipe. Tailing
        # the redirect file preserves live "Time = N" progress while avoiding
        # the stale UI state produced by iterating an unflushed pipe.
        while process.poll() is None:
            drain()
            if timeout is not None and time.perf_counter() - started > timeout:
                process.kill()
                lines.append("*** timeout ***\n")
                break
            time.sleep(0.25)
        drain()
        if carry:
            lines.append(carry)
            try:
                on_line(carry.rstrip())
            except Exception:  # noqa: BLE001
                pass
        returncode = process.wait()
    stdout = "".join(lines)
    return {
        "command": command,
        "returncode": returncode,
        "stdout_full": stdout,
        "stdout_tail": stdout[-4000:],
        "stderr_tail": "",
    }


def prepare_case(case_dir: str | Path, wind_speed: float = 10.0) -> dict[str, Any]:
    case = Path(case_dir).resolve()
    if not TEMPLATE_DIR.exists():
        return {"status": "FAILED", "reason": f"template missing: {TEMPLATE_DIR}"}
    case.mkdir(parents=True, exist_ok=True)
    shutil.copytree(TEMPLATE_DIR, case, dirs_exist_ok=True)
    u_file = case / "0" / "U"
    text = u_file.read_text(encoding="utf-8")
    text = text.replace("uniform (10 0 0)", f"uniform ({wind_speed:g} 0 0)")
    u_file.write_text(text, encoding="utf-8")
    return {
        "status": "READY",
        "case": str(case),
        "wind_speed": wind_speed,
        "openfoam": detect_openfoam(),
    }


def run_case(case_dir: str | Path, timeout: int = 1200) -> dict[str, Any]:
    status = detect_openfoam()
    if not status["available"]:
        return {
            "status": "BLOCKED",
            "reason": status["message"],
            "case": str(Path(case_dir).resolve()),
        }
    case = Path(case_dir).resolve()
    results = []
    for args in (["blockMesh"], ["snappyHexMesh", "-overwrite"]):
        result = run_openfoam_command(case, args, timeout)
        results.append(result)
        if result.get("returncode") != 0:
            return {"status": "FAILED", "case": str(case), "runs": results}
    return {"status": "SUCCEEDED", "case": str(case), "runs": results}
