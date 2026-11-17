"""Portable native-plane overlays for the four cumulative preprocessing stages."""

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
from bfs_figures.library.visualize.segmentation_labels import add_contour_key, irradiance_title
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import save_panel

STAGES = ("raw", "br", "br_atten", "restored")
LABELS = ("Raw", "+ Black reference", "+ Z attenuation", "+ Denoising")


def load_example(figure, power, scores):
    directory = DATA_DIR / "figure4_overlays"
    path = directory / "metadata.json"
    record_read(path)
    metadata = json.loads(path.read_text())
    table = DATA_DIR / "figure4_ablation_2026-09-23/stack_scores.csv"
    assert hashlib.sha256(table.read_bytes()).hexdigest() == metadata["scores_sha256"]
    entries = [
        e
        for e in metadata["examples"].values()
        if e["metadata"]["figure"] == figure and e["metadata"]["power"] == power
    ]
    assert len(entries) == 1
    entry = entries[0]
    info = entry["metadata"]
    rows = scores[(scores["stack"] == info["scene"]) & (scores.model == "cpsam")]
    assert len(rows) == 4
    assert rows.reference_sha256.eq(info["sources"]["reference"]["sha256"]).all()
    for stage in STAGES:
        row = rows[rows.input == stage].iloc[0]
        assert row.prediction_sha256 == info["sources"][stage + "_pred"]["sha256"]
        assert row.n_reference == len(info["sources"]["reference"]["eligible_labels"])
        assert row.n_prediction_scored == len(info["sources"][stage + "_pred"]["eligible_labels"])
    asset = directory / entry["asset"]
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == entry["asset_sha256"]
    record_read(asset)
    with np.load(asset, allow_pickle=False) as source:
        views = {
            key: [
                {v: source[f"{key}_{i}_{v}"] for v in ("xy", "xz", "yz")}
                for i in range(len(info["sections"]))
            ]
            for key in ("reference", *STAGES, *(s + "_pred" for s in STAGES))
        }
    return views, info


def stage_panel(out, views, info, name, *, enlarged=False, dense=False, main_panel_label=True):
    width, height = (250, 54) if enlarged else ((168, 34) if dense else (168, 39))
    stride = width / 4
    xy, ortho = (39, 16) if enlarged else ((22, 9) if dense else (25.5, 10.5))
    offset = 2 if enlarged else 0.3
    image_y = 12 if enlarged else 11
    depth = len(info["sections"]) - 1
    section = info["sections"][depth]
    dz, dy, dx = info["spacing_zyx_um"]
    cy0, cy1, cx0, cx1 = info["xy_crop_y0_y1_x0_x1"]
    z0, z1, y0, y1, x0, x1 = section["crop_zyx"]
    fig = plt.figure(figsize=(spec.mm_to_in(width), spec.mm_to_in(height)))
    label = "H2B nuclei" if info["figure"] == 2 else "CAAX cells"
    if not enlarged and main_panel_label:
        label += " (B)" if info["figure"] == 2 else " (D)"
    cp = "0" if info["figure"] == 2 else "−6"
    title = (
        f"{label} · {irradiance_title(info['power'], info['irradiance_mW_cm2'])}"
        f" · z = {section['z'] * dz:g} µm · CP {cp}"
    )
    fig.text(
        0.5, 0.985, title, ha="center", va="top", fontsize=spec.FONTSIZE_TITLE, fontweight="bold"
    )

    def axis(x, y, w, h):
        return fig.add_axes([x / width, (height - y - h) / height, w / width, h / height])

    def bar(ax, ext, length):
        left, right, bottom, top = ext
        x, y = right - 0.07 * (right - left), bottom - 0.07 * (bottom - top)
        ax.plot([x - length, x], [y, y], color="white", lw=0.8, solid_capstyle="butt")

    for column, stage in enumerate(STAGES):
        x = column * stride + offset
        fig.text(
            (x + xy / 2) / width,
            1 - 7.8 / height,
            LABELS[column],
            ha="center",
            va="center",
            fontsize=spec.FONTSIZE_MIN,
        )
        img, ref, pred = (
            views[stage][depth],
            views["reference"][depth],
            views[stage + "_pred"][depth],
        )
        limits = info["image_limits"][stage]
        ext = extent(cx0, cx1, cy0, cy1, dx, dy)
        ax = axis(x, image_y, xy, xy)
        crop = (slice(cy0, cy1), slice(cx0, cx1))
        draw_overlay(ax, img["xy"][crop], ref["xy"][crop], pred["xy"][crop], limits, ext)
        ax.set_axis_off()
        bounds = extent(x0, x1, y0, y1, dx, dy)
        ax.add_patch(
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
        ax.plot(
            [bounds[0], bounds[1]], [section["y"] * dy] * 2, color=GUIDE, lw=0.5, ls=(0, (3, 3))
        )
        ax.plot(
            [section["x"] * dx] * 2, [bounds[3], bounds[2]], color=GUIDE, lw=0.5, ls=(0, (3, 3))
        )
        bar(ax, ext, 20 if info["figure"] == 2 else 40)
        for index, view in enumerate(("xz", "yz")):
            oy = image_y + index * (ortho + 4)
            ox = x + xy + 2
            fig.text(
                (ox + ortho / 2) / width,
                1 - (oy - 1.1) / height,
                view.upper(),
                ha="center",
                va="bottom",
                fontsize=spec.FONTSIZE_MIN,
            )
            ext = extent(x0, x1, z0, z1, dx, dz) if view == "xz" else extent(y0, y1, z0, z1, dy, dz)
            ax = axis(ox, oy, ortho, ortho)
            draw_overlay(ax, img[view], ref[view], pred[view], limits, ext)
            ax.set_axis_off()
            bar(ax, ext, 10)
    result = save_panel(fig, out, name)
    plt.close(fig)
    return result


def caption(out, *, width=168, name="overlay_caption", object_examples=False):
    fig = plt.figure(figsize=(spec.mm_to_in(width), spec.mm_to_in(8)))
    lines = [
        "Magenta: restored fine-tuned cpdino reference; "
        "yellow: fine-tuned CPSAM at each stage; white: overlap.",
        "Cyan: section guides; single planes. Bars: H2B XY 20 µm, CAAX XY 40 µm; XZ/YZ 10 µm.",
    ]
    if object_examples:
        lines[1] = (
            "Cyan: section/target. Bars G/H: XY 20/40 µm, XZ/YZ 10 µm; I/J: 5 µm. "
            "Native single planes."
        )
    add_contour_key(fig, lines[0], y=0.75)
    fig.text(0.5, 0.25, lines[1], ha="center", va="center", fontsize=spec.FONTSIZE_MIN)
    path = save_panel(fig, out, name)
    plt.close(fig)
    return path
