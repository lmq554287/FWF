from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .openfoam_adapter import detect_openfoam, hidden_process_options


def _run_pvpython(case: Path, script_text: str, timeout: int = 300) -> dict[str, Any]:
    status = detect_openfoam()
    pvpython = status.get("pvpython")
    if not pvpython:
        raise RuntimeError("ParaView pvpython was not detected")
    script = case / "postprocess_generated.py"
    script.write_text(script_text, encoding="utf-8")
    creationflags, startupinfo = hidden_process_options()
    command = [pvpython]
    if os.name != "nt":
        command.append("--force-offscreen-rendering")
    command.append(str(script))
    completed = subprocess.run(
        command,
        cwd=case,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=creationflags,
        startupinfo=startupinfo,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "ParaView post-processing failed:\n"
            + (completed.stderr or completed.stdout)[-4000:]
        )
    return {
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-1000:],
    }


def _default_slice_z(case: Path) -> float:
    metadata = case / "mesh_params.json"
    draft = 100.0
    if metadata.exists():
        try:
            draft = float(
                json.loads(metadata.read_text(encoding="utf-8")).get(
                    "draft_m", draft
                )
            )
        except (OSError, ValueError, TypeError):
            pass
    return -0.42 * draft


def _foam_marker(case: Path) -> Path:
    marker = case / f"{case.name}.foam"
    marker.touch()
    return marker


_VIEW_SETUP = """
from paraview.simple import *

MARKER = {marker!r}
MESH_OUT = {mesh_out!r}
CLOUD_OUT = {cloud_out!r}
SLICE_Z = {slice_z!r}
FIELD = {field!r}
WANT_MESH = {want_mesh!r}
WANT_CLOUD = {want_cloud!r}
TIME = {time!r}
MESH_REGIONS = {mesh_regions!r}

GetTimeKeeper().Time = TIME

view = GetActiveViewOrCreate("RenderView")
view.BackgroundColorMode = "Single Color"
view.UseColorPaletteForBackground = 0
view.Background = [0.025, 0.035, 0.055]
view.OrientationAxesVisibility = 0


def open_case(regions):
    reader = OpenFOAMReader(registrationName="case_" + str(len(regions)), FileName=MARKER)
    reader.MeshRegions = regions
    reader.CellArrays = ["U", "p"]
    # With many time directories (the O-grid writes one every step) the
    # default update lands on an early time and exposes no volume fields.
    # Ask for the latest time explicitly before listing/colouring arrays.
    reader.UpdatePipelineInformation()
    times = reader.TimestepValues
    if times:
        reader.UpdatePipeline(max(times))
    else:
        reader.UpdatePipeline()
    return reader


if WANT_MESH:
    reader = open_case(MESH_REGIONS)
    source = reader
    if reader.GetDataInformation().GetNumberOfCells() == 0:
        reader = open_case(["internalMesh"])
        source = ExtractSurface(Input=reader)
        source.UpdatePipeline()
    view.ViewSize = [1100, 800]
    display = Show(source, view)
    display.Representation = "Surface With Edges"
    display.ColorArrayName = ["POINTS", ""]
    display.AmbientColor = [0.16, 0.24, 0.34]
    display.DiffuseColor = [0.16, 0.24, 0.34]
    display.EdgeColor = [0.55, 0.76, 1.0]
    display.LineWidth = 1.0
    display.Ambient = 0.6
    display.Diffuse = 0.7
    bounds = source.GetDataInformation().GetBounds()
    centre = [
        (bounds[0] + bounds[1]) / 2.0,
        (bounds[2] + bounds[3]) / 2.0,
        (bounds[4] + bounds[5]) / 2.0,
    ]
    span = max(
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4],
    )
    camera = view.GetActiveCamera()
    camera.SetFocalPoint(centre[0], centre[1], centre[2])
    camera.SetPosition(
        centre[0] + 1.7 * span,
        centre[1] - 2.3 * span,
        centre[2] + 0.85 * span,
    )
    camera.SetViewUp(0.0, 0.0, 1.0)
    camera.SetParallelProjection(1)
    view.ResetCamera()
    camera.Zoom(1.15)
    view.BackgroundColorMode = "Single Color"
    view.Background = [0.025, 0.035, 0.055]
    Render()
    SaveScreenshot(MESH_OUT, view, ImageResolution=[1100, 800])
    Hide(display, view)
    Delete(display)

if WANT_CLOUD:
    reader = open_case(["internalMesh"])
    slice_filter = Slice(Input=reader)
    slice_filter.SliceType = "Plane"
    slice_filter.SliceType.Origin = [0.0, 0.0, SLICE_Z]
    slice_filter.SliceType.Normal = [0.0, 0.0, 1.0]
    colored = slice_filter
    color_array = "U" if FIELD == "Umag" else "p"
    view.ViewSize = [1000, 1000]
    display = Show(colored, view)
    association = "CELLS" if color_array in colored.CellData.keys() else "POINTS"
    ColorBy(display, (association, color_array))
    display.Representation = "Surface"
    display.RescaleTransferFunctionToDataRange(True, False)
    # Smooth the scalar ramp across cell facets; this changes only the
    # picture, never the sampled field values.
    display.InterpolateScalarsBeforeMapping = 1
    display.Specular = 0.0
    display.SetScalarBarVisibility(view, True)
    view.ResetCamera()
    camera = view.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 300.0)
    camera.SetFocalPoint(0.0, 0.0, SLICE_Z)
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.SetParallelProjection(1)
    camera.SetParallelScale(62.0)
    view.BackgroundColorMode = "Single Color"
    view.Background = [0.025, 0.035, 0.055]
    Render()
    SaveScreenshot(CLOUD_OUT, view, ImageResolution=[1000, 1000])
"""


def render_case_images(
    case_dir: str | Path,
    mesh_png: str | Path | None = None,
    cloud_png: str | Path | None = None,
    field: str = "U",
    slice_z: float | None = None,
    mesh_regions: list[str] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Render the platform surface mesh and the velocity contour in one ParaView run.

    A single pvpython start-up costs several seconds, so both images are produced
    from the same session whenever they are requested together.
    """
    case = Path(case_dir).resolve()
    marker = _foam_marker(case)
    if slice_z is None:
        slice_z = _default_slice_z(case)
    field_name = "Umag" if field == "U" else "p"
    latest_time = 0.0
    for child in case.iterdir():
        try:
            latest_time = max(latest_time, float(child.name))
        except ValueError:
            continue
    mesh_output = Path(mesh_png).resolve() if mesh_png else None
    cloud_output = Path(cloud_png).resolve() if cloud_png else None
    if mesh_regions is None:
        boundary = case / "constant" / "polyMesh" / "boundary"
        try:
            text = boundary.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        wall_names = {
            "floating",
            "blades",
            "hub",
            "tower",
            "nacelle",
            "strakes",
        }
        present = {
            match.group(1)
            for match in re.finditer(r"^\s{4}([A-Za-z][A-Za-z0-9_]*)\s*$", text, re.M)
        }
        mesh_regions = [
            f"patch/{name}"
            for name in ("floating", "blades", "hub", "tower", "nacelle", "strakes")
            if name in wall_names and name in present
        ] or ["internalMesh"]
    script = _VIEW_SETUP.format(
        marker=str(marker),
        mesh_out=str(mesh_output or ""),
        cloud_out=str(cloud_output or ""),
        slice_z=float(slice_z),
        field=field_name,
        want_mesh=bool(mesh_output),
        want_cloud=bool(cloud_output),
        time=latest_time,
        mesh_regions=mesh_regions,
    )
    run = _run_pvpython(case, script, timeout=timeout)
    if mesh_output is not None and not mesh_output.exists():
        raise RuntimeError(f"mesh preview was not created: {mesh_output}")
    if cloud_output is not None and not cloud_output.exists():
        raise RuntimeError(f"cloud map was not created: {cloud_output}")
    return {
        "status": "READY",
        "mesh_image": str(mesh_output) if mesh_output else None,
        "image": str(cloud_output) if cloud_output else str(mesh_output or ""),
        "field": field_name,
        "slice_z_m": float(slice_z),
        "array": "U" if field == "U" else "p",
        **run,
    }


def render_mesh_preview(
    case_dir: str | Path,
    output_png: str | Path,
) -> dict[str, Any]:
    """Render the snapped platform surface mesh only."""
    return render_case_images(case_dir, mesh_png=output_png)


def render_cloud_map(
    case_dir: str | Path,
    output_png: str | Path,
    field: str = "U",
    slice_z: float | None = None,
) -> dict[str, Any]:
    """Render a horizontal contour of a solved case."""
    return render_case_images(
        case_dir,
        cloud_png=output_png,
        field=field,
        slice_z=slice_z,
    )
