"""Full-field measured membrane images with matched reference/prediction contours."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.segmentation import find_boundaries

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.review_micrographs import _stretch
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import figure_panel, save_panel, scale_bar


def load_colonies():
    directory = DATA_DIR / "figure3_colonies"
    arrays = {}
    for power in ("high", "low"):
        path = directory / f"{power}_planes.npz"
        record_read(path)
        with np.load(path) as archive:
            arrays[power] = {k: archive[k] for k in archive.files}
    for file in ["metadata.json", "visible_reference_summary.csv", "visible_reference_scores.csv"]:
        record_read(directory / file)
    meta = json.loads((directory / "metadata.json").read_text())
    summary = pd.read_csv(directory / "visible_reference_summary.csv")
    scores = pd.read_csv(directory / "visible_reference_scores.csv")
    return arrays, meta, summary, scores


def example_ids(scores, power, depth, count=3):
    """Largest visible raw misses recovered after restoration, deterministic tie break."""
    selected = scores[(scores.power == power) & (scores.z_um == depth)]
    raw = selected[selected.condition == "raw"]
    restored = selected[selected.condition == "preprocessed"]
    joined = raw.merge(
        restored, on="gt_label", suffixes=("_raw", "_restored"), validate="one_to_one"
    )
    recovered = joined[(~joined.matched_raw) & joined.matched_restored]
    return (
        recovered.sort_values(["plane_area_pixels_raw", "gt_label"], ascending=[False, True])
        .gt_label.head(count)
        .tolist()
    )


@figure_panel("Whole-colony raw/restored CAAX views at four depths and both irradiances")
def membrane_colonies(
    output_path: Path,
    *,
    figure_size,
    name="membrane_colonies",
    enlarged=False,
    view_data=None,
    model_label="cpsam",
    annotation_lines=(),
):
    arrays, metadata, summary, scores = view_data if view_data is not None else load_colonies()
    ranges = {
        condition: np.percentile(
            np.concatenate([arrays[power][condition].ravel() for power in ["high", "low"]]),
            [1, 99.7],
        )
        for condition in ["raw", "preprocessed"]
    }
    fig, axes = plt.subplots(4, 4, figsize=figure_size)
    for row, (power, condition) in enumerate(
        [
            ("high", "raw"),
            ("high", "preprocessed"),
            ("low", "raw"),
            ("low", "preprocessed"),
        ]
    ):
        meta = next(m for m in metadata["powers"] if m["power"] == power)
        y0, y1, x0, x1 = meta["xy_crop_y0_y1_x0_x1"]
        for col, depth in enumerate(meta["z_um"]):
            ax = axes[row, col]
            ref = arrays[power]["reference"][col, y0:y1, x0:x1]
            prediction = arrays[power][condition + "_prediction"][col, y0:y1, x0:x1]
            gray = _stretch(arrays[power][condition][col, y0:y1, x0:x1], *ranges[condition])
            rgb = np.repeat(gray[..., None], 3, axis=-1)
            rb = find_boundaries(ref, mode="inner")
            pb = find_boundaries(prediction, mode="inner")
            # A fixed 2-pixel contour dilation keeps full-field boundaries visible.
            rb = ndimage.binary_dilation(rb, iterations=1)
            pb = ndimage.binary_dilation(pb, iterations=1)
            rgb[rb] = (1, 0, 1)
            rgb[pb] = (1, 0.9, 0)
            rgb[rb & pb] = (1, 1, 1)
            ax.imshow(rgb, interpolation="nearest")
            ax.set_axis_off()
            scale_bar(ax, 40, meta["xy_um"], pad_px=45)
            s = summary[
                (summary.power == power)
                & (summary.condition == condition)
                & (summary.z_um == depth)
            ].iloc[0]
            ax.text(
                0.03,
                0.97,
                f"miss {s.n_missed}/{s.n_visible}",
                transform=ax.transAxes,
                color="white",
                va="top",
                fontsize=spec.FONTSIZE_MIN,
                bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none", "pad": 1},
            )
            if row == 0:
                band = meta["depth_bands_um"][col].replace("-", "–")
                ax.set_title(f"{band} µm\nz = {depth} µm", fontsize=spec.FONTSIZE_MIN)
            if col == 0:
                label = f"{meta['irradiance_mW_cm2']} mW/cm²\n" + (
                    "Raw" if condition == "raw" else "Restored"
                )
                ax.text(
                    -0.08,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=spec.FONTSIZE_MIN,
                )
            # Mark measured examples of dropout and recovery on the same plane/pair.
            if depth == 75:
                for label in example_ids(scores, power, depth):
                    y, x = ndimage.center_of_mass(ref == label)
                    ax.plot(
                        x,
                        y,
                        marker="v",
                        markersize=3 if not enlarged else 4,
                        markerfacecolor="white",
                        markeredgecolor="black",
                        markeredgewidth=0.4,
                    )
    fig.text(
        0.57,
        0.012,
        (
            "\n".join(annotation_lines)
            + "\nCP: cell probability | White: overlap / dropout markers | Bars: 40 µm"
        )
        if annotation_lines
        else (
            f"Magenta: reference   Yellow: {model_label}   "
            "White: overlap / dropout markers   Bars: 40 µm"
        ),
        ha="center",
        fontsize=spec.FONTSIZE_MIN,
    )
    fig.subplots_adjust(
        left=0.15,
        right=0.995,
        bottom=(0.09 if enlarged else 0.13) if annotation_lines else 0.045,
        top=0.92 if enlarged else 0.89,
        hspace=0.08,
        wspace=0.05,
    )
    path = save_panel(fig, output_path, name, dpi=600)
    plt.close(fig)
    return path
