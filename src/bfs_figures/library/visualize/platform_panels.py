"""BFS workflow schematic, native segmentation examples and timing benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.multiscale_panels import _label_cmap
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import (
    GRID,
    INK,
    MODEL_COLORS,
    MUTED,
)
from bfs_figures.settings.panels import figure_panel, save_panel, scale_bar

ACCENT = MODEL_COLORS["cpsam"]
ACCENT_TINT = "#E8F0F8"
LEVER = MODEL_COLORS["cpsam_v2"]
LEVER_TINT = "#FBF0DC"

# Canonical BFS order: config/stages.py; Read is the acquisition entry point.
# Repair/harmonization is part of segmentation, not a separate pipeline stage.
STAGES: tuple[tuple[str, str, str], ...] = (
    ("01", "Read", "ND2 · CZI\nTIFF · OME-Zarr"),
    ("02", "Restore", "Black reference\nz & t correction\nDenoising"),
    ("03", "Segment", "Nuclei · cells\nHarmonization\nStructure masks"),
    ("04", "Measure", "GPU\nmeasurements"),
    ("05", "Classify", "Multiclass\nphenotypic\nclassifiers"),
    ("06", "Track", "Trajectories\n+ lineages"),
    ("07", "Plugins", "Custom\nanalyses"),
    ("08", "Export", "OME-Zarr images\n+ measurements"),
)
STAGE_TITLES = {
    "Read": "Image input",
    "Restore": "Preprocessing",
    "Segment": "Segmentation",
    "Measure": "Feature\nextraction",
    "Classify": "Classification",
    "Track": "Tracking",
    "Plugins": "Plugins",
    "Export": "Postprocessing",
}
INTERFACES = "GUI processing  →  Headless processing  →  GPU cluster processing (Docker)"

# (label, detail, raises_cnr)
RESTORE_STEPS: tuple[tuple[str, str, bool], ...] = (
    ("Black-reference subtraction", "removes a measured camera pedestal", False),
    ("Z-attenuation correction", "I·exp(µz); restores the trained-on range", False),
    ("Photobleaching compensation", "percentile decay fit across time", False),
    ("Cellpose 3 denoising", "lowers the noise floor", True),
)


@figure_panel(
    "End-to-end pipeline, the engines behind each stage, and the interfaces that drive them"
)
def pipeline_overview(
    output_path: Path,
    *,
    figure_size: tuple[float, float],
    name: str = "pipeline_overview",
) -> Path:
    """An illustrated workflow with native vector symbols and a clear letter gutter."""
    from bfs_figures.library.visualize.workflow_glyphs import stage_glyph

    fig = plt.figure(figsize=figure_size, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 170), ylim=(0, 32))
    ax.set_axis_off()
    # Short labels fit equally spaced stages at the journal's 7 pt minimum.
    # The figure legend carries the complete operation and output descriptions.
    centers = np.linspace(18.0, 160.0, len(STAGES))
    for i, ((_, title, detail), center) in enumerate(zip(STAGES, centers, strict=True)):
        ax.text(
            center,
            30.8,
            STAGE_TITLES[title],
            fontsize=spec.FONTSIZE_BASE,
            weight="bold",
            ha="center",
            va="top",
            color=INK,
        )
        stage_glyph(ax, title, center, 21.7, size=4.0)
        ax.text(
            center,
            16.3,
            detail,
            fontsize=spec.FONTSIZE_BASE,
            linespacing=1.10,
            ha="center",
            va="top",
            color=MUTED,
        )
        if title == "Restore":
            ax.plot([center - 4.6, center + 4.6], [27.3, 27.3], color=ACCENT, lw=1.4)
        if i < len(STAGES) - 1:
            ax.annotate(
                "",
                xy=(centers[i + 1] - 6.2, 21.7),
                xytext=(center + 6.2, 21.7),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#A8BCC7",
                    lw=0.8,
                    mutation_scale=5,
                    shrinkA=0,
                    shrinkB=0,
                ),
            )
    ax.plot([9, 168], [6.25, 6.25], color=GRID, lw=0.5)
    ax.text(
        88.5,
        4.55,
        "Shared settings  ·  Base / fine-tuned model checkpoints  ·  Recorded workflow provenance",
        fontsize=spec.FONTSIZE_BASE,
        weight="bold",
        ha="center",
        va="center",
        color=INK,
    )
    ax.text(
        88.5,
        1.65,
        INTERFACES,
        fontsize=spec.FONTSIZE_BASE,
        ha="center",
        va="center",
        color=MUTED,
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def _square_rgba(view):
    """Pad to a square tile without stretching or clipping the physical view."""
    height, width = view.shape[:2]
    side = max(height, width)
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    canvas[:, :, 3] = 255
    y0, x0 = (side - height) // 2, (side - width) // 2
    canvas[y0 : y0 + height, x0 : x0 + width] = view
    return canvas


@figure_panel("Matched low-power volumes through the saved restoration stages")
def restoration_detail(
    output_path: Path,
    *,
    figure_size: tuple[float, float],
    name: str = "restoration_detail",
) -> Path:
    """Render both co-acquired channels using committed lossless display volumes."""
    root = DATA_DIR / "platform_examples"
    metadata = root / "metadata.json"
    record_read(metadata)
    examples = {e["id"]: e for e in json.loads(metadata.read_text())["examples"]}
    records = []
    for channel, wavelength, prefix in (
        ("H2B", 640, "restoration_"),
        ("CAAX", 488, "restoration_caax_"),
    ):
        records.append(
            dict(
                name=channel,
                wavelength_nm=wavelength,
                records=[
                    examples[prefix + key] for key in ("raw", "blackref", "depth", "denoised")
                ],
            )
        )
    return render_restoration_grid(records, root, output_path, figure_size=figure_size, name=name)


def render_restoration_grid(
    records, asset_root, output_path, *, figure_size, name="panel_b", preview=False
):
    """Eight 28 mm tiles in two rows with shared stage descriptions."""
    from bfs_figures.library.visualize.instance_volume import (
        draw_volume_view,
        render_intensity_volume,
    )

    fig = plt.figure(figsize=figure_size, facecolor="white")
    centers = (28, 69, 110, 151)
    titles = ("Raw input", "Black-reference\nsubtraction", "Z-attenuation\ncorrection", "Denoising")
    for center, title in zip(centers, titles, strict=True):
        fig.text(center / 170, 70.5 / 72, title, ha="center", va="top", fontsize=6.5, weight="bold")
    for channel_index, record in enumerate(records):
        bottom = (36, 7)[channel_index]
        fig.text(
            7 / 170,
            (bottom + 14) / 72,
            f"{record['name']} · {record['wavelength_nm']} nm",
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.5,
            weight="bold",
        )
        for center, row in zip(centers, record["records"], strict=True):
            example = {**row, "camera": {**row["camera"], "vector_annotations": True}}
            view = render_intensity_volume(asset_root / row["asset"], example, pixels=850)
            ax = fig.add_axes(((center - 14) / 170, bottom / 72, 28 / 170, 28 / 72))
            draw_volume_view(ax, view, square=True)
            ax.set_axis_off()
    descriptions = (
        "Camera fixed pattern\n+ random noise",
        "Removes camera\nfixed pattern noise",
        "Compensates exponential\nsignal rolloff with depth",
        "Suppresses random noise;\nreveals cell structure",
    )
    for center, desc in zip(centers, descriptions, strict=True):
        fig.text(center / 170, 5.6 / 72, desc, ha="center", va="top", fontsize=6)
    path = save_panel(fig, output_path, name, dpi=600)
    if preview:
        fig.savefig(path.with_suffix(".png"), dpi=400, facecolor="white")
    plt.close(fig)
    return path


@figure_panel("Fluorescence, label-free and structure segmentation in three columns")
def multiscale_detail(
    output_path: Path,
    *,
    figure_size: tuple[float, float],
    name: str = "multiscale_detail",
    tile_size_mm: float | None = None,
    row_gap_mm: float = 4.0,
    title_pad_pt: float = 4.0,
    header_offset_mm: float = 3.0,
    modalities: str = "all",
) -> Path:
    """Stack nuclei/cells and matched structure volumes by image modality."""
    from bfs_figures.library.visualize.instance_volume import (
        draw_volume_view,
        render_instance_volume,
        render_intensity_volume,
    )

    root = DATA_DIR / "platform_examples"
    metadata = root / "metadata.json"
    record_read(metadata)
    examples = {e["id"]: e for e in json.loads(metadata.read_text())["examples"]}
    fig = plt.figure(figsize=figure_size)
    width_mm = 170.0
    height_mm = round(figure_size[1] * 25.4, 6)
    tile_mm = tile_size_mm if tile_size_mm is not None else (height_mm - 18.0) / 3.0
    row_tops = (3 * tile_mm + 2 * row_gap_mm, 2 * tile_mm + row_gap_mm, tile_mm)
    centers = (28.0, 85.0, 142.0) if modalities == "all" else (0.0, 46.0, 124.0)
    for center, title in zip(
        centers, ("Fluorescence", "Label-free", "Structures (TOM20)"), strict=True
    ):
        if modalities != "all" and title == "Fluorescence":
            continue
        fig.text(
            center / width_mm,
            (height_mm - header_offset_mm) / height_mm,
            title,
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
            color=INK,
        )

    def native_view(key, *, center, top, width, title, show_labels):
        example = examples[key]
        ax = fig.add_axes(
            (
                (center - width / 2) / width_mm,
                (top - tile_mm) / height_mm,
                width / width_mm,
                tile_mm / height_mm,
            )
        )
        path = root / example["asset"]
        record_read(path)
        y0, y1, x0, x1 = example["display_crop_yx"]
        region = (slice(y0, y1), slice(x0, x1))
        with np.load(path) as data:
            if example["kind"] == "multichannel":
                normalized = []
                for channel in ("h2b", "caax"):
                    raw = data[channel]
                    low, high = np.percentile(raw, (1, 99.5))
                    normalized.append(
                        np.clip((raw[region].astype(float) - low) / max(high - low, 1), 0, 1)
                    )
                h2b, caax = normalized
                intensity = np.stack((h2b, caax, np.clip(h2b + caax, 0, 1)), axis=-1)
                ax.imshow(intensity, interpolation="nearest")
            else:
                raw = data["image"]
                low, high = np.percentile(raw, (1, 99.5))
                intensity = raw[region]
                ax.imshow(
                    intensity,
                    cmap="gray",
                    vmin=low,
                    vmax=max(high, low + 1),
                    interpolation="nearest",
                )
            if show_labels:
                labels = data["labels"][region]
                ax.imshow(
                    labels,
                    cmap=_label_cmap(int(data["labels"].max())),
                    vmin=-0.5,
                    vmax=float(data["labels"].max()) + 0.5,
                    interpolation="nearest",
                )
        h, w = intensity.shape[:2]
        side = max(h, w)
        ax.set_xlim((w - side) / 2 - 0.5, (w + side) / 2 - 0.5)
        ax.set_ylim((h + side) / 2 - 0.5, (h - side) / 2 - 0.5)
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_anchor("N")
        ax.set_title(title, fontsize=6.5, fontweight="bold", pad=title_pad_pt, color=INK)
        scale_bar(
            ax,
            example["scale_bar_um"],
            example["xy_um"],
            label=True,
            pad_px=max(12, intensity.shape[1] * (0.09 if width < 30 else 0.05)),
        )
        if width < 30:
            ax.texts[-1].set_fontsize(6.0)

    if modalities == "all":
        native_view(
            "fluorescence_channels",
            center=centers[0],
            top=row_tops[0],
            width=tile_mm,
            title="H2B (magenta) + CAAX (cyan)",
            show_labels=False,
        )
    native_view(
        "label_free_brightfield",
        center=centers[1],
        top=row_tops[0],
        width=tile_mm,
        title="Brightfield input",
        show_labels=False,
    )
    for column, keys in enumerate((("nuclei", "cells"), ("label_free_nuclei", "label_free_cells"))):
        if modalities != "all" and column == 0:
            continue
        for row, key in enumerate(keys):
            title = (
                ("Nuclei", "Cells")[row]
                if column == 0
                else ("Label-free nuclei + masks", "Label-free cells + masks")[row]
            )
            native_view(
                key,
                center=centers[column],
                top=row_tops[row + 1],
                width=tile_mm,
                title=title,
                show_labels=True,
            )
    for row, key in enumerate(("tom20_denoised", "megaseg", "nellie")):
        example = examples[key]
        top = row_tops[row]
        ax = fig.add_axes(
            (
                (centers[2] - tile_mm / 2) / width_mm,
                (top - tile_mm) / height_mm,
                tile_mm / width_mm,
                tile_mm / height_mm,
            )
        )
        ax.imshow(np.zeros((44, 44, 3)), interpolation="nearest")
        ax.set_axis_off()
        # The upper view and enlarged inset retain a common physical camera.
        # Original IDs, rather than crop-local renumbering, preserve label colours.
        for region, bounds in (
            ("overview", (0.0, 0.46, 1.0, 0.54)),
            ("detail", (0.36, 0.01, 0.63, 0.44)),
        ):
            sub = {**example, **example[region]}
            sub["camera"] = {**sub["camera"], "vector_annotations": True}
            if key == "tom20_denoised":
                view = render_intensity_volume(root / sub["asset"], sub, pixels=1100)
            else:
                view = render_instance_volume(
                    root / sub["surface_asset"],
                    sub["camera"],
                    pixels=1100,
                    semantic_colour=LEVER if key == "megaseg" else None,
                )
            child = ax.inset_axes(bounds)
            child.set_facecolor("black")
            draw_volume_view(child, view)
            child.set_xticks([])
            child.set_yticks([])
            for spine in child.spines.values():
                spine.set_visible(region == "detail")
                spine.set_color("#70DDE0")
                spine.set_linewidth(0.6)
        ax.text(
            0.04,
            0.24,
            "3D detail\n(cyan box)",
            transform=ax.transAxes,
            fontsize=6,
            color="#70DDE0",
            va="center",
        )
        ax.set_title(
            ("Denoised signal", "MegaSeg semantic masks", "Nellie instance mitochondria masks")[
                row
            ],
            fontsize=6.5,
            fontweight="bold",
            pad=title_pad_pt,
            color=INK,
        )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


CONTEXT_FILL = "#B5BDC6"
BACKEND_COMPARISON = "backend: TensorRT fp16 vs PyTorch fp32, ROI + ds2"


def _axes_mm(fig, left: float, top: float, width: float, height: float):
    """Axes placed in millimetres from the figure's top-left corner."""
    fig_w, fig_h = (v * spec.MM_PER_INCH for v in fig.get_size_inches())
    return fig.add_axes((left / fig_w, 1 - (top + height) / fig_h, width / fig_w, height / fig_h))


def _bare_bars(ax) -> None:
    """Directly labelled horizontal bars: no value axis to read against."""
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)


@figure_panel("Like-for-like TensorRT speedup beside the chained 28.4-fold inference gain")
def throughput_comparison(
    output_path: Path,
    frame: pd.DataFrame,
    comparisons: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "throughput_comparison",
) -> Path:
    """The backend comparison that keeps the objects, beside the settings that do not.

    Left, the claim the text makes: PyTorch against TensorRT with ROI cropping and 2x
    downsampling fixed (configurations E and F of ``performance/results.csv``), for
    inference and for total wall time, with the matched-object counts of the same pair from
    ``comparisons.csv``. Right, the overall gain: inference time as ROI cropping, 2x
    downsampling and TensorRT are chained, with each bar's fold change against
    full-resolution PyTorch (28.4-fold for all three). Cropping and downsampling give the
    network fewer voxels, and the footer states the object counts before and after. Every
    number printed is computed here from the two tables.
    """
    from bfs_figures.library.provenance import record_data_producer

    record_data_producer(
        commit="2f8bea617d60d9cad425818932c9198cdb52d9f1",
        ref="throughput control 2026-10-22",
        panel=name,
    )
    segment = frame[frame["stage"] == "segment"].set_index("variant")
    pytorch, tensorrt = segment.loc["E"], segment.loc["F"]
    for column in ("roi_crop", "downsample", "dims_processed"):
        if pytorch[column] != tensorrt[column]:
            raise ValueError(f"E and F differ in {column}; the comparison is not like-for-like")
    matched = comparisons[comparisons["kind"] == BACKEND_COMPARISON].set_index("compartment")
    kept = {}
    for compartment in ("nuclei", "cell"):
        row = matched.loc[compartment]
        # n_a is the PyTorch (E) mask and n_b the TensorRT (F) mask; each is checked
        # against its own run, and the panel reports matched counts only when they agree.
        if not (
            row["n_a"] == pytorch_count(pytorch, compartment)
            and row["n_b"] == pytorch_count(tensorrt, compartment)
            and row["n_a"] == row["n_b"]
        ):
            raise ValueError(f"{compartment}: comparisons.csv and results.csv counts disagree")
        kept[compartment] = (int(row["tp_0_5"]), int(row["n_a"]))

    fig = plt.figure(figsize=figure_size)
    fig_w, fig_h = (v * spec.MM_PER_INCH for v in figure_size)

    def text(left, top, content, **kwargs):
        kwargs.setdefault("color", INK)
        return fig.text(left / fig_w, 1 - top / fig_h, content, va="top", **kwargs)

    # --- like-for-like: the headline ------------------------------------------------
    inference_fold = pytorch["inference_total_s"] / tensorrt["inference_total_s"]
    wall_fold = pytorch["wall_s"] / tensorrt["wall_s"]
    text(
        7,
        0.6,
        f"Same settings, TensorRT vs PyTorch: {inference_fold:.2f}× faster inference",
        fontsize=spec.FONTSIZE_TITLE,
        fontweight="bold",
    )
    ax = _axes_mm(fig, 27, 5.2, 34, 17.5)
    rows = (
        (0.0, pytorch["inference_total_s"], ACCENT, "PyTorch", None),
        (1.0, tensorrt["inference_total_s"], LEVER, "TensorRT", inference_fold),
        (2.5, pytorch["wall_s"], ACCENT, "PyTorch", None),
        (3.5, tensorrt["wall_s"], LEVER, "TensorRT", wall_fold),
    )
    for y, seconds, color, backend, fold in rows:
        ax.barh(y, seconds, 0.82, color=color)
        label = f" {backend} {seconds:.1f} s"
        ax.text(seconds, y, label + (f" · {fold:.2f}× faster" if fold else ""), va="center")
    ax.set_yticks([0.5, 3.0], ["Inference", "Total\nwall time"])
    ax.set(ylim=(4.1, -0.6), xlim=(0, pytorch["wall_s"]))
    _bare_bars(ax)
    text(
        7,
        24.6,
        f"ROI crop and 2× downsampling in both;\n{kept['nuclei'][0]}/{kept['nuclei'][1]} nuclei and "
        f"{kept['cell'][0]}/{kept['cell'][1]} cells matched at IoU 0.5",
    )

    # --- all optimisations chained: the overall gain ---------------------------------
    full = segment.loc["A"]
    chained_fold = full["inference_total_s"] / tensorrt["inference_total_s"]
    text(
        93,
        0.6,
        f"All optimisations chained: {chained_fold:.1f}× faster inference",
        fontsize=spec.FONTSIZE_TITLE,
        fontweight="bold",
    )
    ax = _axes_mm(fig, 116, 5.2, 9, 17.5)
    chain = (
        ("A", "Full resolution", "PyTorch"),
        ("C", "ROI crop", "PyTorch"),
        ("D", "2× downsampling", "PyTorch"),
        ("E", "ROI crop + 2×", "PyTorch"),
        ("F", "+ TensorRT", "TensorRT"),
    )
    for y, (variant, _, backend) in enumerate(chain):
        row = segment.loc[variant]
        if row["backend"] != backend or (backend == "PyTorch" and row["precision"] != "fp32"):
            raise ValueError(f"chain configuration {variant} is not the expected {backend} run")
        fold = full["inference_total_s"] / row["inference_total_s"]
        last = variant == "F"
        ax.barh(y, row["inference_total_s"], 0.82, color=LEVER if last else CONTEXT_FILL)
        ax.text(
            row["inference_total_s"],
            y,
            f" {row['inference_total_s']:,.1f} s"
            + ("" if variant == "A" else f" · {fold:.1f}×" + (" faster" if last else "")),
            va="center",
            fontweight="bold" if last else "normal",
        )
    ax.set_yticks(range(len(chain)), [label for _, label, _ in chain])
    ax.set(ylim=(len(chain) - 0.4, -0.6), xlim=(0, full["inference_total_s"]))
    _bare_bars(ax)
    both = segment.loc["E"]
    text(
        93,
        24.6,
        "Fold change against full-resolution PyTorch inference.\n"
        f"ROI crop + 2×: {int(full['nuclei_objects'])} to {int(both['nuclei_objects'])} nuclei, "
        f"{int(full['cyto_objects'])} to {int(both['cyto_objects'])} cells",
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def pytorch_count(row: pd.Series, compartment: str) -> int:
    """Saved object count of a results.csv row for a comparisons.csv compartment."""
    return int(row["nuclei_objects" if compartment == "nuclei" else "cyto_objects"])
