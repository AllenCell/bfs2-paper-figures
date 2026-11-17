"""Native membrane sections for matched Figure 3 layout reviews."""

from __future__ import annotations

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.native_contours import draw_overlay
from bfs_figures.library.visualize.nuclear_orthogonal import GUIDE, extent
from bfs_figures.library.visualize.segmentation_labels import (
    caption_lines,
    irradiance_title,
    save_caption,
)
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import save_panel


def load_views(power):
    directory = DATA_DIR / "figure3_matched_review"
    meta = directory / "metadata.json"
    record_read(meta)
    saved = json.loads(meta.read_text())["powers"][power]
    path = directory / saved["asset"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == saved["asset_sha256"]
    record_read(path)
    with np.load(path) as archive:
        views = {
            key: [
                {view: archive[f"{key}_{i}_{view}"] for view in ("xy", "xz", "yz")}
                for i in range(4)
            ]
            for key in ("raw", "restored", "comparison", "raw_pred", "restored_pred", "new_cpdino")
        }
    return views, saved["metadata"] | {"power": power}


def image_panel(views, info, out, name, *, enlarged=False, all_depths=False):
    width, height = (250, 100) if enlarged else (84, 64)
    selected = range(4) if enlarged else (0, 3)
    xy_size, ortho_size, stride = (39, 16, 61) if enlarged else (25.5, 10.5, 42)
    if all_depths:
        width, selected = 168, range(4)
    dz, dy, dx = info["spacing_zyx_um"]
    cy0, cy1, cx0, cx1 = info["xy_crop_y0_y1_x0_x1"]
    fig = plt.figure(figsize=(spec.mm_to_in(width), spec.mm_to_in(height)))

    def axis(x, y, w, h):
        return fig.add_axes([x / width, (height - y - h) / height, w / width, h / height])

    def bar(ax, ext, length):
        left, right, bottom, top = ext
        x, y = right - 0.07 * (right - left), bottom - 0.07 * (bottom - top)
        ax.plot([x - length, x], [y, y], color="white", lw=0.8, solid_capstyle="butt")

    fig.text(
        0.52,
        0.995,
        irradiance_title(info["power"], info["irradiance_mW_cm2"], 488),
        ha="center",
        va="top",
        fontsize=spec.FONTSIZE_TITLE,
        fontweight="bold",
    )
    for col, index in enumerate(selected):
        s = info["sections"][index]
        x = 4 + col * stride
        fig.text(
            (x + xy_size / 2) / width,
            1 - 6.3 / height,
            f"XY: z = {s['z'] * dz:g} µm",
            ha="center",
            va="center",
            fontsize=spec.FONTSIZE_MIN,
        )
        for row, condition in enumerate(("raw", "restored")):
            y = 10 + row * (44 if enlarged else 27)
            img, ref, pred = (
                views[condition][index],
                views["comparison"][index],
                views[condition + "_pred"][index],
            )
            limits = info["image_limits"][condition]
            xyext = extent(cx0, cx1, cy0, cy1, dx, dy)
            a = axis(x, y, xy_size, xy_size)
            draw_overlay(
                a,
                img["xy"][cy0:cy1, cx0:cx1],
                ref["xy"][cy0:cy1, cx0:cx1],
                pred["xy"][cy0:cy1, cx0:cx1],
                limits,
                xyext,
            )
            a.set_axis_off()
            z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
            bounds = extent(x0, x1, y0, y1, dx, dy)
            a.add_patch(
                Rectangle(
                    (bounds[0], bounds[3]),
                    bounds[1] - bounds[0],
                    bounds[2] - bounds[3],
                    fill=False,
                    edgecolor=GUIDE,
                    lw=0.5,
                    linestyle=(0, (3, 3)),
                )
            )
            a.plot([bounds[0], bounds[1]], [s["y"] * dy] * 2, color=GUIDE, lw=0.5, ls=(0, (3, 3)))
            a.plot([s["x"] * dx] * 2, [bounds[3], bounds[2]], color=GUIDE, lw=0.5, ls=(0, (3, 3)))
            bar(a, xyext, 40)
            if col == 0:
                fig.text(
                    1.6 / width,
                    1 - (y + xy_size / 2) / height,
                    condition.title(),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=spec.FONTSIZE_MIN,
                )
            for offset, view, ext, center in [
                (0, "xz", extent(x0, x1, z0, z1, dx, dz), s["x"] * dx),
                (ortho_size + 3, "yz", extent(y0, y1, z0, z1, dy, dz), s["y"] * dy),
            ]:
                ax = axis(x + xy_size + 1.5, y + offset, ortho_size, ortho_size)
                draw_overlay(ax, img[view], ref[view], pred[view], limits, ext)
                ax.set_axis_off()
                ax.axhline(s["z"] * dz, color=GUIDE, lw=0.5, ls=(0, (3, 3)))
                ax.axvline(center, color=GUIDE, lw=0.5, ls=(0, (3, 3)))
                ax.set_title(view.upper(), fontsize=spec.FONTSIZE_MIN, pad=0.6)
                bar(ax, ext, 10)
    path = save_panel(fig, out, name, dpi=300 if all_depths else 600)
    plt.close(fig)
    return path


def shared_caption(
    out,
    *,
    width_mm=168,
    font_size=spec.FONTSIZE_MIN,
    name="shared_caption",
    reference="historical",
    historical_cp=None,
):
    comparison = "historical fine-tuned cpdino (restored, CP unrecorded)"
    if reference == "historical" and historical_cp is not None:
        comparison = f"historical fine-tuned cpdino (restored, CP {historical_cp:g} reconstructed)"
    elif reference == "matched_cpdino":
        comparison = "fine-tuned cpdino (restored, CP −6)"
    lines = caption_lines(
        comparison=comparison,
        prediction_cp="−6",
        xy_bar=40,
        processing="cells by nuclei + boundary expansion",
        plot_reference="magenta reference",
    )
    return save_caption(out, lines, width_mm=width_mm, font_size=font_size, name=name)
