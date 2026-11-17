"""Render matched intensity and mask volumes at physical voxel proportions."""

from __future__ import annotations

import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, hsv_to_rgb, to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import map_coordinates

from bfs_figures.library.provenance import record_read


def _frame(shape, spacing, camera, pixels):
    """Shared orthographic world-to-image mapping and saved-volume wireframe."""
    gc.collect()
    fig = plt.figure(figsize=(8, 7), dpi=pixels / 8, facecolor="black")
    ax = fig.add_axes((0, 0, 1, 1), projection="3d", facecolor="black")
    lower = -spacing / 2
    upper = (shape - 0.5) * spacing
    frame_edges = []
    roi_edges = []
    for dimension in range(3):
        others = [i for i in range(3) if i != dimension]
        for a in (0, 1):
            for b in (0, 1):
                start, end = lower.copy(), lower.copy()
                start[others[0]] = end[others[0]] = (lower, upper)[a][others[0]]
                start[others[1]] = end[others[1]] = (lower, upper)[b][others[1]]
                end[dimension] = upper[dimension]
                frame_edges.extend(
                    ax.plot(*np.stack((start, end)).T, color="#64748B", lw=0.5, alpha=0.75)
                )
    if "roi_bounds_zyx" in camera:
        roi = np.asarray(camera["roi_bounds_zyx"]).reshape(3, 2)[::-1]
        roi = (roi - 0.5) * spacing[:, None]
        for dimension in range(3):
            others = [i for i in range(3) if i != dimension]
            for a in (0, 1):
                for b in (0, 1):
                    start, end = roi[:, 0].copy(), roi[:, 0].copy()
                    start[others[0]] = end[others[0]] = roi[others[0], a]
                    start[others[1]] = end[others[1]] = roi[others[1], b]
                    end[dimension] = roi[dimension, 1]
                    roi_edges.extend(
                        ax.plot(*np.stack((start, end)).T, color="#70DDE0", lw=3.0, zorder=20)
                    )
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])
    ax.set_box_aspect(upper - lower, zoom=0.82)
    ax.view_init(
        elev=camera["elevation_deg"],
        azim=camera["azimuth_deg"],
        roll=camera.get("roll_deg", 0),
    )
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    bar_length = camera.get("scale_bar_um", 10)
    bx, by, bz = camera.get("scale_bar_start_xyz_um", [15, -7, -2])
    tx, ty, tz = camera.get("scale_text_offset_xyz_um", [0, -4, -6])
    scale_line = ax.plot([bx, bx + bar_length], [by, by], [bz, bz], color="white", lw=2.5)[0]
    scale_text = ax.text(
        bx + bar_length / 2 + tx,
        by + ty,
        bz + tz,
        f"{bar_length:g} µm",
        color="white",
        ha="center",
        va="top",
        fontsize=camera.get("scale_fontsize_pt", 28),
    )
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba()).copy()
    yy, xx = np.where(np.any(frame[:, :, :3] > 0, axis=2))
    pad = 8
    region = (
        slice(max(0, yy.min() - pad), min(frame.shape[0], yy.max() + pad + 1)),
        slice(max(0, xx.min() - pad), min(frame.shape[1], xx.max() + pad + 1)),
    )
    if not camera.get("show_frame", True):
        for edge in frame_edges:
            edge.set_visible(False)
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba()).copy()
    if camera.get("vector_annotations", False):
        from mpl_toolkits.mplot3d import proj3d

        def project(points):
            projected = proj3d.proj_transform(*np.asarray(points).T, ax.get_proj())
            pixels_xy = ax.transData.transform(np.column_stack(projected[:2]))
            pixels_xy[:, 0] -= region[1].start + 0.5
            pixels_xy[:, 1] = frame.shape[0] - pixels_xy[:, 1] - region[0].start - 0.5
            return pixels_xy

        annotation_lines = []
        for line in [*frame_edges, *roi_edges, scale_line]:
            if line.get_visible():
                points = project(np.column_stack(line.get_data_3d()))
                annotation_lines.append(
                    {
                        "points": points,
                        "color": line.get_color(),
                        "alpha": line.get_alpha(),
                        "width": 0.8 if line is scale_line else 0.5,
                        "is_scale": line is scale_line,
                    }
                )
            line.set_visible(False)
        scale_text.set_visible(False)
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba()).copy()
        fig._bfs_annotations = {
            "lines": annotation_lines,
            "label": f"{bar_length:g} µm",
            "label_xy": project([[bx + bar_length / 2, by, bz]])[0],
        }
    return fig, ax, frame, region


def render_instance_volume(
    path: Path,
    camera: dict,
    *,
    pixels: int = 1400,
    semantic_colour: str | None = None,
    label_colours: dict | None = None,
) -> np.ndarray:
    """Return every native mask surface, shaded and coloured by label or class."""
    record_read(path)
    with np.load(path) as data:
        vertices, faces = data["vertices_xyz_um"], data["faces"]
        ids = data["face_label_ids"].astype(float)
        spacing, shape = data["spacing_zyx_um"][::-1], data["shape_zyx"][::-1]
    if label_colours is not None:
        lut = np.zeros((int(ids.max()) + 1, 3))
        for label in np.unique(ids).astype(int):
            lut[label] = to_rgb(label_colours[label])
        rgb = lut[ids.astype(int)]
    elif semantic_colour:
        rgb = np.tile(to_rgb(semantic_colour), (ids.size, 1))
    else:
        rgb = hsv_to_rgb(
            np.column_stack(
                (
                    0.075 + 0.795 * ((ids * 0.618033988749895) % 1),
                    np.full(ids.size, 0.65),
                    np.full(ids.size, 0.95),
                )
            )
        )
    fig, ax, _, region = _frame(shape, spacing, camera, pixels)
    surfaces = Poly3DCollection(
        vertices[faces],
        facecolors=rgb,
        linewidths=0,
        antialiased=False,
        shade=True,
        lightsource=LightSource(azdeg=315, altdeg=45),
        rasterized=True,
    )
    ax.add_collection3d(surfaces)
    fig.canvas.draw()
    result = np.asarray(fig.canvas.buffer_rgba())[region].copy()
    annotations = getattr(fig, "_bfs_annotations", None)
    plt.close(fig)
    fig.clear()
    return (result, annotations) if annotations is not None else result


def render_intensity_volume(path: Path, example: dict, *, pixels: int = 1400) -> np.ndarray:
    """Render measured intensities with the recorded volume aggregation method.

    Rays use the exact surface-render camera inverse, physical units and the
    complete source volume. The transfer function affects display only.
    """
    gamma = float(example.get("display_gamma", 1.0))
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("display_gamma must be finite and positive")
    record_read(path)
    with np.load(path) as data:
        volume = data["image"]
        spacing = data["spacing_zyx_um"][::-1]
    shape = np.asarray(volume.shape[::-1])
    fig, ax, frame, region = _frame(shape, spacing, example["camera"], pixels)
    height, width = frame.shape[:2]
    ys, xs = np.mgrid[:height, :width]
    screen = np.column_stack((xs.ravel() + 0.5, height - ys.ravel() - 0.5))
    xy = ax.transData.inverted().transform(screen)
    inv = np.linalg.inv(ax.get_proj())
    origins = np.column_stack((xy, np.zeros(len(xy)), np.ones(len(xy)))) @ inv.T
    origins = origins[:, :3] / origins[:, 3:]
    # Physical viewing direction matches the orthographic surface camera. Equal
    # physical aspect ratios in _frame make the Cartesian basis isotropic.
    el, az = np.deg2rad([example["camera"]["elevation_deg"], example["camera"]["azimuth_deg"]])
    direction = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    lower, upper = -spacing / 2, (shape - 0.5) * spacing
    t0, t1 = (lower - origins) / direction, (upper - origins) / direction
    entry, leave = (
        np.min(np.stack((t0, t1)), axis=0).max(axis=1),
        np.max(np.stack((t0, t1)), axis=0).min(axis=1),
    )
    valid = np.flatnonzero(leave > entry)
    origins, entry, leave = origins[valid], entry[valid], leave[valid]
    transfer = example["transfer_function"]
    step = transfer["step_um"]
    maximum = transfer.get("aggregation") == "maximum"
    travelled = entry + step / 2
    transmittance = np.ones(len(valid), dtype=np.float32)
    light = np.zeros(len(valid), dtype=np.float32)
    low, high = example["display_limits"]
    while True:
        active = np.flatnonzero((travelled < leave) & (transmittance > 1e-4))
        if not len(active):
            break
        xyz = origins[active] + travelled[active, None] * direction
        values = map_coordinates(
            volume,
            (xyz / spacing).T[::-1],
            order=transfer.get("interpolation_order", 1),
            prefilter=False,
            mode="constant",
            cval=0,
            output=np.float32,
        )
        signal = np.clip((values - low) / (high - low), 0, 1)
        if maximum:
            light[active] = np.maximum(light[active], signal)
        else:
            alpha = -np.expm1(
                -transfer["density_per_um"] * signal ** transfer["opacity_exponent"] * step
            )
            light[active] += transmittance[active] * alpha * signal ** transfer["colour_exponent"]
            transmittance[active] *= 1 - alpha
        travelled[active] += step
    gray = np.zeros(height * width, dtype=np.uint8)
    # Apply one display curve after projection and before adding annotations.
    gray[valid] = np.round(np.clip(light, 0, 1) ** gamma * 255).astype(np.uint8)
    result = np.repeat(gray.reshape(height, width, 1), 4, axis=2)
    result[:, :, 3] = 255
    paint = np.any(frame[:, :, :3] > 0, axis=2)
    result[paint] = np.maximum(result[paint], frame[paint]) if maximum else frame[paint]
    result = result[region].copy()
    annotations = getattr(fig, "_bfs_annotations", None)
    plt.close(fig)
    fig.clear()
    return (result, annotations) if annotations is not None else result


def draw_volume_view(ax, rendered, *, square=False, scale_location=None):
    """Keep 3D imagery raster, but draw calibrated annotations at final print size.

    Projection and crop are identical to the image renderer. Only display
    annotations are moved to vector artists; scientific pixels are unchanged.
    """
    from bfs_figures.settings import figures as spec

    view, annotations = rendered
    shift = np.zeros(2)
    if square:
        h, w = view.shape[:2]
        side = max(h, w)
        shift = np.array([(side - w) // 2, (side - h) // 2])
        padded = np.zeros((side, side, 4), dtype=np.uint8)
        padded[:, :, 3] = 255
        x, y = shift
        padded[y : y + h, x : x + w] = view
        view = padded
    ax.imshow(view, interpolation="nearest")
    scale_shift = np.zeros(2)
    if scale_location == "lower right":
        bar = next(item for item in annotations["lines"] if item.get("is_scale"))
        # Translation retains the physical projected scale and its orientation.
        points = bar["points"] + shift
        scale_shift = np.array([view.shape[1] * 0.94, view.shape[0] * 0.92]) - points.max(axis=0)
    for item in annotations["lines"]:
        points = item["points"] + shift
        if item.get("is_scale"):
            points = points + scale_shift
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=item["color"],
            alpha=item["alpha"],
            linewidth=item["width"],
            solid_capstyle="butt",
        )
    ax.annotate(
        annotations["label"],
        annotations["label_xy"] + shift + scale_shift,
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color="white",
        fontsize=spec.FONTSIZE_MIN,
    )
    ax.set_xlim(-0.5, view.shape[1] - 0.5)
    ax.set_ylim(view.shape[0] - 0.5, -0.5)
