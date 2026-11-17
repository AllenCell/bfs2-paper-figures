"""Paired measured image planes; display transforms are recorded in the legend."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import figure_panel, save_panel, scale_bar


def _load(name):
    path = DATA_DIR / "review_views" / name
    record_read(path)
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    metadata = path.with_name("metadata.json")
    record_read(metadata)
    return arrays, json.loads(metadata.read_text())


def _stretch(array, lo, hi):
    return np.clip((array.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1)


@figure_panel("Paired nuclear images and segmentation outlines at the stated irradiance")
def nuclear_planes(
    output_path: Path,
    *,
    figure_size,
    name="nuclear_planes",
    power="low",
    view_data=None,
    model_label="cpsam",
    annotation_lines=(),
):
    data, metadata = (
        view_data
        if view_data is not None
        else _load("h2b_high_planes.npz" if power == "high" else "h2b_planes.npz")
    )
    meta = metadata["nuclear_high" if power == "high" else "nuclear"]
    y0, y1, x0, x1 = meta["xy_crop_y0_y1_x0_x1"]
    fig, axes = plt.subplots(2, 2, figsize=figure_size)
    for r, condition in enumerate(["raw", "preprocessed"]):
        lo, hi = np.percentile(data[condition], [1, 99.5])
        for c, depth in enumerate(meta["z_um"]):
            ax = axes[r, c]
            gray = _stretch(data[condition][c, y0:y1, x0:x1], lo, hi)
            rgb = np.repeat(gray[..., None], 3, axis=-1)
            ref = find_boundaries(data["reference"][c, y0:y1, x0:x1], mode="inner")
            pred = find_boundaries(data[condition + "_prediction"][c, y0:y1, x0:x1], mode="inner")
            rgb[ref] = (1, 0, 1)
            rgb[pred] = (1, 0.9, 0)
            rgb[ref & pred] = (1, 1, 1)
            ax.imshow(rgb, interpolation="nearest")
            ax.set_axis_off()
            scale_bar(ax, 20, meta["xy_um"], pad_px=25)
            if r == 0:
                ax.set_title(f"{depth} µm depth")
            if c == 0:
                ax.text(
                    -0.04,
                    0.5,
                    "Raw" if r == 0 else "Restored",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                )
    fig.suptitle(
        f"{meta['irradiance_mW_cm2']} mW/cm², {model_label} predictions",
        fontsize=spec.FONTSIZE_TITLE,
        y=0.99,
    )
    fig.text(
        0.52,
        0.01,
        "\n".join([*annotation_lines, "CP: cell probability | White: overlap"])
        if annotation_lines
        else "Reference: magenta; prediction: yellow",
        ha="center",
        fontsize=spec.FONTSIZE_MIN,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.995,
        bottom=(0.17 if len(annotation_lines) > 2 else 0.13) if annotation_lines else 0.06,
        top=0.86,
        hspace=0.10,
        wspace=0.07,
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Paired raw and restored CAAX planes at two irradiances")
def membrane_planes(output_path: Path, *, figure_size, name="membrane_planes"):
    data, meta = _load("caax_planes.npz")
    fig, axes = plt.subplots(1, 4, figsize=figure_size)
    ranges = {
        c: np.percentile(
            np.concatenate([data[p + "_" + c].ravel() for p in ["high", "low"]]), [1, 99.7]
        )
        for c in ["raw", "preprocessed"]
    }
    for ax, (power, condition) in zip(
        axes,
        [("high", "raw"), ("high", "preprocessed"), ("low", "raw"), ("low", "preprocessed")],
        strict=True,
    ):
        gray = _stretch(data[power + "_" + condition], *ranges[condition])
        ax.imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_axis_off()
        xy = next(m["xy_um"] for m in meta["membrane"] if m["power"] == power)
        scale_bar(ax, 20, xy, pad_px=25)
        label = "1120" if power == "high" else "140"
        ax.set_title(label + " mW/cm²\n" + ("Raw" if condition == "raw" else "Restored"))
    fig.text(
        0.5,
        0.02,
        "CAAX, 35 µm depth; different specimens between irradiances",
        ha="center",
        fontsize=spec.FONTSIZE_MIN,
    )
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.08, top=0.81, wspace=0.06)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
