"""ParaView snapshots for the blade-resolved MRF rotor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .postprocess import _run_pvpython


_BLADE_VIEW_SETUP = """
from paraview.simple import *

MARKER = {marker!r}
MESH_OUT = {mesh_out!r}
VOLUME_MESH_OUT = {volume_mesh_out!r}
FLOW_OUT = {flow_out!r}
OVERVIEW_OUT = {overview_out!r}
TIME = {time!r}
HUB = [{hub_x!r}, 0.0, {hub_z!r}]
RADIUS = {radius!r}

view = GetActiveViewOrCreate("RenderView")
view.BackgroundColorMode = "Single Color"
view.UseColorPaletteForBackground = 0
view.Background = [0.018, 0.028, 0.045]
view.OrientationAxesVisibility = 0
view.ViewSize = [1400, 1000]


def open_case(regions):
    reader = OpenFOAMReader(
        registrationName="blade_case_" + "_".join(regions).replace("/", "_"),
        FileName=MARKER,
    )
    reader.MeshRegions = regions
    reader.CellArrays = ["U", "p"]
    reader.UpdatePipelineInformation()
    reader.UpdatePipeline(TIME)
    return reader


def camera(position, focal=None, view_up=(0.0, 0.0, 1.0), parallel=True):
    camera_state = view.GetActiveCamera()
    target = focal or HUB
    camera_state.SetFocalPoint(target[0], target[1], target[2])
    camera_state.SetPosition(position[0], position[1], position[2])
    camera_state.SetViewUp(view_up[0], view_up[1], view_up[2])
    camera_state.SetParallelProjection(1 if parallel else 0)
    view.ResetCamera()
    if parallel:
        camera_state.SetParallelScale(1.25 * RADIUS)
    else:
        camera_state.Zoom(1.2)


internal = open_case(["internalMesh"])
rotor = open_case(["patch/blades", "patch/hub"])

# Front view: blade surface, resolved cell edges and pressure.
mesh_display = Show(rotor, view)
mesh_display.Representation = "Surface With Edges"
mesh_display.EdgeColor = [0.60, 0.82, 1.0]
mesh_display.LineWidth = 0.55
mesh_display.Ambient = 0.55
mesh_display.Diffuse = 0.8
mesh_display.ColorArrayName = ["POINTS", ""]
mesh_display.DiffuseColor = [0.20, 0.42, 0.62]
view.ResetCamera()
camera(
    [HUB[0] + 2.55 * RADIUS, -0.18 * RADIUS, HUB[2] + 0.20 * RADIUS],
    HUB,
    (0.0, 0.0, 1.0),
)
Render()
SaveScreenshot(MESH_OUT, view, ImageResolution=[1400, 1000])
Hide(mesh_display, view)
Delete(mesh_display)

# Cut the volume grid at the rotor plane so cell refinement can be reviewed
# separately from the shaded blade surface.
mesh_slice = Slice(Input=internal)
mesh_slice.SliceType = "Plane"
mesh_slice.SliceType.Origin = HUB
mesh_slice.SliceType.Normal = [1.0, 0.0, 0.0]
mesh_slice.UpdatePipeline()
volume_display = Show(mesh_slice, view)
volume_display.ColorArrayName = ["POINTS", ""]
volume_display.Representation = "Surface With Edges"
volume_display.DiffuseColor = [0.10, 0.22, 0.34]
volume_display.EdgeColor = [0.42, 0.72, 1.0]
volume_display.LineWidth = 0.45
camera(
    [HUB[0] + 3.0 * RADIUS, HUB[1], HUB[2]],
    HUB,
    (0.0, 0.0, 1.0),
)
Render()
SaveScreenshot(VOLUME_MESH_OUT, view, ImageResolution=[1400, 1000])
Hide(volume_display, view)
Delete(volume_display)
"""


_FLOW_VIEW_SETUP = """
from paraview.simple import *

MARKER = {marker!r}
FLOW_OUT = {flow_out!r}
OVERVIEW_OUT = {overview_out!r}
TIME = {time!r}
HUB = [{hub_x!r}, 0.0, {hub_z!r}]
RADIUS = {radius!r}

view = GetActiveViewOrCreate("RenderView")
view.BackgroundColorMode = "Single Color"
view.UseColorPaletteForBackground = 0
view.Background = [0.018, 0.028, 0.045]
view.OrientationAxesVisibility = 0
view.ViewSize = [1400, 1000]


def open_case(regions, name):
    reader = OpenFOAMReader(registrationName=name, FileName=MARKER)
    reader.MeshRegions = regions
    reader.CellArrays = ["U", "p", "k"]
    reader.UpdatePipelineInformation()
    reader.UpdatePipeline(TIME)
    return reader


def camera(position, focal, scale):
    state = view.GetActiveCamera()
    state.SetFocalPoint(focal[0], focal[1], focal[2])
    state.SetPosition(position[0], position[1], position[2])
    state.SetViewUp(0.0, 0.0, 1.0)
    state.SetParallelProjection(1)
    view.ResetCamera()
    state.SetParallelScale(scale)


internal = open_case(["internalMesh"], "blade_flow_internal")
slice_filter = Slice(Input=internal)
slice_filter.SliceType = "Plane"
slice_filter.SliceType.Origin = HUB
slice_filter.SliceType.Normal = [0.0, 1.0, 0.0]
slice_filter.UpdatePipeline()
flow_display = Show(slice_filter, view)
ColorBy(flow_display, ("POINTS", "U"))
flow_display.Representation = "Surface"
flow_display.InterpolateScalarsBeforeMapping = 1
color_map = GetColorTransferFunction("U")
color_map.ApplyPreset("Cool to Warm", True)
color_map.RescaleTransferFunction(8.0, 13.0)
flow_display.SetScalarBarVisibility(view, True)

camera(
    [0.65 * RADIUS, -3.45 * RADIUS, HUB[2] + 0.20 * RADIUS],
    [0.60 * RADIUS, 0.0, HUB[2]],
    1.45 * RADIUS,
)
Render()
SaveScreenshot(FLOW_OUT, view, ImageResolution=[1400, 1000])

rotor = open_case(
    ["patch/blades", "patch/hub"],
    "blade_flow_rotor",
)
blade_overlay = Show(rotor, view)
blade_overlay.Representation = "Surface With Edges"
blade_overlay.ColorArrayName = ["POINTS", ""]
blade_overlay.DiffuseColor = [0.55, 0.72, 0.86]
blade_overlay.EdgeColor = [0.92, 0.97, 1.0]
blade_overlay.Opacity = 0.82
blade_overlay.LineWidth = 0.35

camera(
    [1.55 * RADIUS, -2.30 * RADIUS, HUB[2] + 1.30 * RADIUS],
    [0.25 * RADIUS, 0.0, HUB[2] - 0.05 * RADIUS],
    1.65 * RADIUS,
)
Render()
SaveScreenshot(OVERVIEW_OUT, view, ImageResolution=[1400, 1000])
"""


def latest_time(case: Path) -> float:
    """Return the newest numeric OpenFOAM time directory."""
    latest = 0.0
    for child in case.iterdir():
        try:
            latest = max(latest, float(child.name))
        except ValueError:
            continue
    return latest


def render_blade_images(
    case_dir: str | Path,
    *,
    mesh_png: str | Path,
    volume_mesh_png: str | Path,
    flow_png: str | Path,
    overview_png: str | Path,
    hub_x: float = -8.0,
    hub_z: float = 90.0,
    rotor_radius: float = 63.0,
    timeout: int = 360,
) -> dict[str, Any]:
    """Render blade surface, axial slice and isometric rotor overview."""
    case = Path(case_dir).resolve()
    marker = case / f"{case.name}.foam"
    marker.touch()
    outputs = {
        "surface_image": Path(mesh_png).resolve(),
        "mesh_image": Path(volume_mesh_png).resolve(),
        "flow_image": Path(flow_png).resolve(),
        "image": Path(overview_png).resolve(),
    }
    for output in outputs.values():
        output.parent.mkdir(parents=True, exist_ok=True)
    common = dict(
        marker=str(marker),
        time=latest_time(case),
        hub_x=float(hub_x),
        hub_z=float(hub_z),
        radius=float(rotor_radius),
    )
    mesh_script = _BLADE_VIEW_SETUP.format(
        **common,
        mesh_out=str(outputs["surface_image"]),
        volume_mesh_out=str(outputs["mesh_image"]),
        flow_out=str(outputs["flow_image"]),
        overview_out=str(outputs["image"]),
    )
    mesh_run = _run_pvpython(case, mesh_script, timeout=timeout)
    flow_script = _FLOW_VIEW_SETUP.format(
        **common,
        flow_out=str(outputs["flow_image"]),
        overview_out=str(outputs["image"]),
    )
    flow_run = _run_pvpython(case, flow_script, timeout=timeout)
    run = {
        "returncode": flow_run["returncode"],
        "stdout_tail": (mesh_run.get("stdout_tail") or "")
        + (flow_run.get("stdout_tail") or ""),
        "stderr_tail": (mesh_run.get("stderr_tail") or "")
        + (flow_run.get("stderr_tail") or ""),
    }
    missing = [str(path) for path in outputs.values() if not path.exists()]
    if missing:
        raise RuntimeError("blade post-processing did not create: " + ", ".join(missing))
    return {
        **{key: str(path) for key, path in outputs.items()},
        "field": "U",
        "slice": "y=0 through rotor axis",
        "time_s": latest_time(case),
        **run,
    }
