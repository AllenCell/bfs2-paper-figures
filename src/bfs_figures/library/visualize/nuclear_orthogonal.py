"""Native orthogonal image panels for the approved matched Figure 2.

Rendering is independent of the acquisition workstation. Committed lossless
sections retain native intensities and labels, with hashes linking their full
source volumes in the accompanying metadata.
"""

from __future__ import annotations

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from skimage.segmentation import find_boundaries

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.native_contours import draw_overlay
from bfs_figures.library.visualize.segmentation_labels import (
    caption_lines,
    irradiance_title,
    save_caption,
)

GUIDE = "#24c9ed"


def load_views(power):
    directory = DATA_DIR / "figure2_matched"
    meta_path = directory / "metadata.json"
    record_read(meta_path)
    saved = json.loads(meta_path.read_text())["powers"][power]
    path = directory / saved["asset"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != saved["asset_sha256"]:
        raise ValueError(f"Figure 2 render asset checksum mismatch: {path.name}")
    record_read(path)
    with np.load(path, allow_pickle=False) as archive:
        views = {
            source: [
                {view: archive[f"{source}_{i}_{view}"] for view in ["xy", "xz", "yz"]}
                for i in range(2)
            ]
            for source in ["raw", "restored", "comparison", "raw_pred", "restored_pred"]
        }
    return views, saved["metadata"] | {"power": power}


def overlay(image, comparison, prediction, limits):
    lo, hi = limits
    gray = np.clip((image.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    a = find_boundaries(comparison, mode="inner")
    b = find_boundaries(prediction, mode="inner")
    rgb[a] = (1, 0, 1)
    rgb[b] = (1, 0.9, 0)
    rgb[a & b] = (1, 1, 1)
    return rgb


def extent(a0, a1, b0, b1, sa, sb):
    """Place sample centers at integer-index physical coordinates."""
    return [(a0 - 0.5) * sa, (a1 - 0.5) * sa, (b1 - 0.5) * sb, (b0 - 0.5) * sb]


def compact_panel(views, info, out, name, *, display_scale=1):
    """Fit native orthogonal details beside XY at the main figure's print size."""
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.panels import save_panel

    height, width = 64, 84
    dz, dy, dx = info["spacing_zyx_um"]
    shape = info["shape_zyx"]
    fig = plt.figure(
        figsize=(spec.mm_to_in(width * display_scale), spec.mm_to_in(height * display_scale))
    )

    def axis_mm(x, y, w, h):
        return fig.add_axes([x / width, (height - y - h) / height, w / width, h / height])

    def small_bar(ax, bounds, length):
        left, right, bottom, top = bounds
        x, y = right - (right - left) * 0.07, bottom - (bottom - top) * 0.07
        ax.plot([x - length, x], [y, y], color="white", lw=0.8, solid_capstyle="butt")

    fig.text(
        0.52,
        0.995,
        irradiance_title(info["power"], info["irradiance_mW_cm2"], 640),
        ha="center",
        va="top",
        fontsize=spec.FONTSIZE_TITLE,
        fontweight="bold",
    )
    for col, s in enumerate(info["sections"]):
        x = 4 + col * 42
        fig.text(
            (x + 12.75) / width,
            1 - 6.3 / height,
            f"XY: z = {s['z'] * dz:g} µm",
            ha="center",
            va="center",
            fontsize=spec.FONTSIZE_MIN,
        )
        for row, condition in enumerate(["raw", "restored"]):
            y = 10 + row * 27
            image, comparison = views[condition][col], views["comparison"][col]
            prediction = views[condition + "_pred"][col]
            limits = info["image_limits"][condition]
            xyext = extent(0, shape[2], 0, shape[1], dx, dy)
            ax = axis_mm(x, y, 25.5, 25.5)
            draw_overlay(ax, image["xy"], comparison["xy"], prediction["xy"], limits, xyext)
            ax.set_axis_off()
            z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
            bounds = extent(x0, x1, y0, y1, dx, dy)
            ax.add_patch(
                Rectangle(
                    (bounds[0], bounds[3]),
                    bounds[1] - bounds[0],
                    bounds[2] - bounds[3],
                    fill=False,
                    edgecolor=GUIDE,
                    linewidth=0.5,
                    linestyle=(0, (3, 3)),
                )
            )
            ax.plot([bounds[0], bounds[1]], [s["y"] * dy] * 2, color=GUIDE, lw=0.5, ls=(0, (3, 3)))
            ax.plot([s["x"] * dx] * 2, [bounds[3], bounds[2]], color=GUIDE, lw=0.5, ls=(0, (3, 3)))
            small_bar(ax, xyext, 20)
            if col == 0:
                fig.text(
                    1.6 / width,
                    1 - (y + 12.75) / height,
                    "Raw" if row == 0 else "Restored",
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=spec.FONTSIZE_MIN,
                )
            for offset, view, title, ex, center in [
                (0, "xz", "XZ", extent(x0, x1, z0, z1, dx, dz), s["x"] * dx),
                (13.5, "yz", "YZ", extent(y0, y1, z0, z1, dy, dz), s["y"] * dy),
            ]:
                ortho = axis_mm(x + 27, y + offset, 10.5, 10.5)
                draw_overlay(ortho, image[view], comparison[view], prediction[view], limits, ex)
                ortho.set_axis_off()
                ortho.axhline(s["z"] * dz, color=GUIDE, lw=0.5, ls=(0, (3, 3)))
                ortho.axvline(center, color=GUIDE, lw=0.5, ls=(0, (3, 3)))
                ortho.set_title(title, fontsize=spec.FONTSIZE_MIN, pad=0.6)
                small_bar(ortho, ex, 10)
    path = save_panel(fig, out, name, dpi=max(300, round(600 / display_scale)))
    plt.close(fig)
    info["compact_panel_mm"] = [width, height]
    info["scale_bars_um"] = {"xy": 20, "xz_yz": 10}
    return path, info


def shared_caption(out):
    """State nuclear-specific parameters with the same wording as Figure 3."""
    lines = caption_lines(
        comparison="fine-tuned cpdino (restored, CP 0)",
        prediction_cp="0",
        xy_bar=20,
        processing="no cell-guided harmonization",
        plot_reference="separate CPSAM reference",
    )
    return save_caption(out, lines, name="shared_image_caption")
