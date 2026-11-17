"""Linear-axis scaling panels and inspectable review exports."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from bfs_figures.library.pdf_spec import require_pdf_spec
from bfs_figures.library.performance_scaling import (
    SEGMENTATION_SERIES,
    SEGMENTATION_SNAPSHOT,
    TRACKING_SERIES,
    coverage_table,
    exactness_summary,
    fitted_slopes,
    segmentation_points,
    snapshot_csv,
    tracking_points,
)
from bfs_figures.library.provenance import reset_reads, write_record
from bfs_figures.settings.export import prepare_figure
from bfs_figures.settings.panels import get_output_path
from bfs_figures.settings.style import use_crm_style

TRACKERS = {"BFS": ("#146a96", "o"), "HOCT": ("#ca732c", "s")}
VARIANTS = {
    "C0": ("#68737d", "o"),
    "OOC": ("#146a96", "D"),
    "OOC_WIN": ("#c64164", "P"),
    "OOC_BEAKER": ("#6a3d9a", "*"),
}
TRACKING_TITLES = {"ce10": "CE · 10 frames", "ce40": "CE · 40 frames", "trif20": "TRIF · 20 frames"}
SEGMENTATION_TITLES = {
    "s1_ds2": "Lattice nuclei · 2× downsampling",
    "s1_ds1": "Lattice nuclei · full resolution",
    "s3": "Nuclei + cells · 2× downsampling",
}
VARIANT_LABELS = {
    "C0": "Baseline (C0)",
    "F3": "Block dynamics (F3)",
    "F5": "Band streaming (F5)",
    "OOC": "Out-of-core (WSL)",
    "OOC_WIN": "Out-of-core (Windows)",
    "OOC_BEAKER": "Out-of-core (H200, ROI off)",
}


def _canvas(title, columns, footer, *, height=224, snapshot_date="5 October 2026"):
    fig, axes = plt.subplots(3, columns, figsize=(174 / 25.4, height / 25.4))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.14, top=0.82, hspace=0.57, wspace=0.44)
    fig.text(0.04, 0.975, title, fontsize=10, weight="bold", va="top")
    fig.text(
        0.04,
        0.955,
        f"Snapshot: {snapshot_date} · linear axes · one inference/tracking job per GPU",
        fontsize=7,
        va="top",
    )
    fig.text(0.04, 0.035, footer, fontsize=7, va="bottom", linespacing=1.4)
    return fig, np.asarray(axes)


def _legend(fig, palette, labels=None):
    handles = [
        Line2D(
            [],
            [],
            color=color,
            marker=marker,
            ms=7 if marker == "*" else 4,
            lw=0.8,
            ls="--" if key == "OOC_WIN" else "-",
            label=(labels or {}).get(key, key),
        )
        for key, (color, marker) in palette.items()
    ]
    handles += (
        [
            Line2D(
                [],
                [],
                color="#555555",
                marker="o",
                mfc="none",
                ls="none",
                ms=5,
                label="Timeout incumbent",
            ),
            Line2D(
                [], [], color="#555555", marker="x", ls="none", ms=5, label="Resource/solver limit"
            ),
        ]
        if palette is TRACKERS
        else [Line2D([], [], color="#555555", marker="x", ls="none", ms=5, label="Limit attempt")]
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.025, 0.927),
        ncol=3,
        frameon=False,
        fontsize=7,
        columnspacing=1.4,
    )


def _plot(ax, frame, x, y, group_column, palette, *, scale_y=1, connect=True):
    for key, (color, marker) in palette.items():
        sub = frame[frame[group_column] == key].sort_values(x)
        complete = sub[sub.completion == "complete"].dropna(subset=[x, y])
        ax.plot(
            complete[x],
            complete[y] * scale_y,
            color=color,
            marker=marker,
            ms=8 if marker == "*" else 4,
            lw=0.8,
            ls="--" if connect and key == "OOC_WIN" else "-" if connect else "none",
        )
        incumbent = sub[sub.completion == "incumbent"].dropna(subset=[x, y])
        ax.scatter(
            incumbent[x],
            incumbent[y] * scale_y,
            edgecolors=color,
            facecolors="none",
            marker="o",
            s=28,
            linewidths=0.9,
            zorder=4,
        )
        limits = sub[sub.completion == "limit"].dropna(subset=[x, y])
        ax.scatter(
            limits[x], limits[y] * scale_y, color=color, marker="x", s=28, linewidths=1, zorder=5
        )
    maximum_x = frame[x].max()
    ax.set_xlim(0, maximum_x * 1.05 if maximum_x > 0 else 1)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
    ax.grid(visible=True, color="#dce1e5", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)


def _low_volume_detail(ax, frame, x, y, group_column, palette, *, scale_y=1):
    """Enlarge the first three measured volumes without moving any data point."""
    volumes = np.sort(frame[x].dropna().unique())
    if len(volumes) < 4 or volumes[-1] < volumes[2] * 4:
        return
    xmax = volumes[2] * 1.08
    low = frame[(frame[x] <= xmax) & frame[y].notna()]
    if low.empty or low[y].max() <= 0:
        return
    # Choose unused space using the actual marks and connected curves. A detail
    # view must not conceal a measured large-volume point or a limit marker.
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    marks = frame[[x, y]].dropna().to_numpy(copy=True)
    marks[:, 1] *= scale_y
    marks = (marks - [xlo, ylo]) / [xhi - xlo, yhi - ylo]
    curves = []
    for line in ax.lines:
        xy = line.get_xydata()
        for start, end in pairwise(xy):
            curves.extend(np.linspace(start, end, 80))
    curves = np.asarray(curves).reshape(-1, 2)
    curves = (curves - [xlo, ylo]) / [xhi - xlo, yhi - ylo]

    def covered(points, left, bottom):
        return np.sum(
            (points[:, 0] >= left - 0.08)
            & (points[:, 0] <= left + 0.47)
            & (points[:, 1] >= bottom - 0.08)
            & (points[:, 1] <= bottom + 0.43)
        )

    positions = ((0.07, 0.55), (0.52, 0.55), (0.07, 0.18), (0.52, 0.18))
    left, bottom = min(
        positions, key=lambda pos: 1000 * covered(marks, *pos) + covered(curves, *pos)
    )
    if covered(marks, left, bottom):
        return
    detail = ax.inset_axes([left, bottom, 0.43, 0.35], zorder=10)
    _plot(detail, low, x, y, group_column, palette, scale_y=scale_y)
    detail.set_xlim(0, xmax)
    detail.set_ylim(0, low[y].max() * scale_y * 1.15)
    detail.xaxis.set_major_locator(MaxNLocator(2, steps=[1, 2, 2.5, 5, 10]))
    detail.yaxis.set_major_locator(MaxNLocator(2, steps=[1, 2, 2.5, 5, 10]))
    detail.tick_params(labelsize=7, pad=1, length=2)
    detail.set_title("Low volume", fontsize=7, pad=2)
    detail.spines[["top", "right"]].set_visible(True)
    for spine in detail.spines.values():
        spine.set_linewidth(0.5)


def _count_values(frame, x, field):
    source = frame if field.startswith("objects") else frame[frame.completion == "complete"]
    if "count_comparable" in source:
        source = source[source.count_comparable]
    values = source[[x, field]].dropna()
    if (values.groupby(x)[field].nunique() > 1).any():
        raise ValueError(f"Counts disagree for the same volume: {field}")
    return values.groupby(x, as_index=False)[field].first().sort_values(x)


def _count_scale(ax, frame, x, field, label):
    """Place observed counts over their input volumes, independently of runtime/memory."""
    values = _count_values(frame, x, field)
    volumes = np.r_[0.0, values[x].to_numpy()]
    counts = np.r_[0.0, values[field].to_numpy() / 1000]
    if len(values) < 2 or np.any(np.diff(counts) <= 0):
        raise ValueError(f"Count scale requires increasing measured counts: {field}")

    def interpolate(query, observed, mapped):
        query = np.asarray(query)
        result = np.interp(query, observed, mapped)
        slope = (mapped[-1] - mapped[-2]) / (observed[-1] - observed[-2])
        return np.where(query > observed[-1], mapped[-1] + (query - observed[-1]) * slope, result)

    count_ax = ax.secondary_xaxis(
        "top",
        functions=(
            lambda volume: interpolate(volume, volumes, counts),
            lambda count: interpolate(count, counts, volumes),
        ),
    )
    count_ax.set_xlabel(label, fontsize=7, labelpad=4)
    bins = 5 if "plot_variant" in frame and frame.plot_variant.eq("OOC_WIN").any() else 4
    # Counts can stop well short of the axis when a point beyond them has no comparable
    # count, so spend ticks only on the span they cover or their labels collide.
    bins = max(2, round(bins * values[x].max() / frame[x].max()))
    locator = MaxNLocator(bins, steps=[1, 2, 2.5, 5, 10], min_n_ticks=min(4, bins + 1))
    ticks = locator.tick_values(0, counts[-1])
    # A limit attempt may have no output labels: never label an extrapolated count.
    count_ax.set_xticks(ticks[(ticks >= 0) & (ticks <= counts[-1])])
    count_ax.tick_params(axis="x", labelsize=7, pad=2)
    return count_ax


def _count_panel(ax, frame, x, fields, ylabel):
    for field in fields:
        values = _count_values(frame, x, field)
        cells = field == "n_cells"
        ax.plot(
            values[x],
            values[field] / 1000,
            color="#239475" if cells else "#146a96",
            marker="s" if cells else "o",
            ms=4,
            lw=0.8,
            label="Cells" if cells else "Nuclei" if field == "n_nuclei" else "Input detections",
        )
    ax.set_xlim(0, frame[x].max() * 1.05)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
    ax.grid(color="#dce1e5", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    if len(fields) > 1:
        ax.legend(fontsize=7, loc="upper left", frameon=False, handlelength=1.2)


def _row_heading(fig, axes, title, note=""):
    position = axes[0].get_position()
    fig.text(0.105, position.y1 + 0.044, title, fontsize=8, weight="bold")
    if note:
        fig.text(0.97, position.y1 + 0.044, note, fontsize=7, ha="right")


def _export(fig, directory: Path, name: str) -> dict:
    prepare_figure(fig)
    outputs = {}
    for extension in ("pdf", "svg"):
        path = directory / f"{name}.{extension}"
        # Build timestamps belong in provenance, not in otherwise identical artwork.
        metadata = (
            {"Creator": "bfs2-paper-figures", "CreationDate": None, "ModDate": None}
            if extension == "pdf"
            else {"Creator": "bfs2-paper-figures", "Date": None}
        )
        fig.savefig(path, dpi=300, metadata=metadata)
        if extension == "svg":
            text = path.read_text(encoding="utf-8")
            path.write_text(
                "\n".join(line.rstrip() for line in text.splitlines()) + "\n", encoding="utf-8"
            )
        outputs[extension] = path
    # Use the checked PDF for the README preview as well, keeping glyphs and
    # inset clipping identical to the publication export across backends.
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(outputs["pdf"])
    try:
        page = document[0]
        bitmap = page.render(scale=300 / 72)
        preview = directory / f"{name}.png"
        bitmap.to_pil().save(preview)
        outputs["png"] = preview
        bitmap.close()
        page.close()
    finally:
        document.close()
    check = require_pdf_spec(outputs["pdf"])
    (directory / f"{name}_artwork_check.json").write_text(json.dumps(check, indent=2) + "\n")
    record_dir = directory / (name + "_provenance")
    record_dir.mkdir(exist_ok=True)
    write_record(name, record_dir, outputs)
    plt.close(fig)
    return outputs


def tracking_scaling(workflow_file: str) -> str:
    reset_reads()
    use_crm_style(strict=True)
    directory = get_output_path(workflow_file)
    all_points = tracking_points()
    all_points.to_csv(directory / "tracking_points_audited.csv", index=False)
    coverage_table(all_points, ["series", "tracker"]).to_csv(
        directory / "tracking_coverage.csv", index=False
    )
    all_points[~all_points.plot_eligible].to_csv(directory / "tracking_exclusions.csv", index=False)
    points = all_points[all_points.plot_eligible].copy()
    snapshot_csv("raw/tracking/scaling_fits.csv").to_csv(directory / "source_fits.csv", index=False)
    per_tile = snapshot_csv("raw/tracking/per_tile.csv")
    per_tile = per_tile[per_tile.arm.isin(points.arm)]
    per_tile.to_csv(directory / "tile_invariance.csv", index=False)
    exponents = pd.concat(
        [
            fitted_slopes(points, "input_gvox_frame", y, ["tracker", "series"])
            for y in ("wall_s", "ram_gib", "gpu_allocated_gib")
        ],
        ignore_index=True,
    )
    exponents.to_csv(directory / "completed_point_exponents.csv", index=False)
    max_points = (
        points[points.completion == "complete"]
        .sort_values("input_gvox_frame")
        .groupby(["tracker", "series"])
        .tail(1)
    )
    max_points.to_csv(directory / "largest_completed_points.csv", index=False)
    footer = (
        "Filled: completed. Open: timeout incumbent. Crosses: resource/solver limit.\n"
        "Lines join completed runs; limit times are attempt durations. HOCT uses SCIP.\n"
        "Gvox = 10⁹ voxels; GiB = 1024³ bytes. Insets: same units, low-volume detail.\n"
        "Top axes: input objects/frame (k = 1,000), mapped from observed count/volume pairs."
    )
    fig, axes = _canvas("Tracking scaling: matched crop/tile ladders", 3, footer)
    _legend(fig, TRACKERS)
    metrics = [
        ("wall_s", "Wall time (min)", 1 / 60),
        ("ram_gib", "Peak tree RSS (GiB)", 1),
        ("gpu_allocated_gib", "GPU allocated (GiB)", 1),
    ]
    for row, series in enumerate(TRACKING_SERIES):
        sub = points[points.series == series]
        for column, (metric, ylabel, factor) in enumerate(metrics):
            ax = axes[row, column]
            _plot(ax, sub, "input_gvox_frame", metric, "tracker", TRACKERS, scale_y=factor)
            _low_volume_detail(
                ax, sub, "input_gvox_frame", metric, "tracker", TRACKERS, scale_y=factor
            )
            _count_scale(ax, sub, "input_gvox_frame", "objects_frame", "Objects/frame (k)")
            ax.set_xlabel("Input per frame (Gvox)", fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            ax.text(
                -0.19,
                1.08,
                chr(65 + row * 3 + column),
                transform=ax.transAxes,
                weight="bold",
                fontsize=8,
            )
        largest = (
            sub[(sub.completion == "complete") & (sub.tracker == "BFS")]
            .sort_values("input_gvox_frame")
            .iloc[-1]
        )
        _row_heading(
            fig,
            axes[row],
            TRACKING_TITLES[series],
            f"Largest completed in this protocol: {largest.input_gvox_frame:.2f} Gvox/frame · "
            f"{largest.objects_frame:,.0f} objects/frame",
        )
    _export(fig, directory, "tracking_scaling")
    footer2 = (
        "Left column: total input detections versus total movie volume; these are input counts.\n"
        "Right: solid GPU allocated, dashed reserved; top axis gives input objects/frame.\n"
        "Gvox = 10⁹ voxels; GiB = 1024³ bytes; k = 1,000 objects. Movie = input/frame × frames."
    )
    fig, axes = _canvas("Tracking companion: object density and GPU reservations", 2, footer2)
    _legend(fig, TRACKERS)
    for row, series in enumerate(TRACKING_SERIES):
        sub = points[points.series == series]
        ax = axes[row, 0]
        _count_panel(ax, sub, "movie_gvox", ("objects_total",), "Input detections (k)")
        ax.set_xlim(0, sub.movie_gvox.max() * 1.05)
        ax.set_xlabel("Total movie input (Gvox)", fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
        ax.grid(color="#dce1e5", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.13, 1.08, chr(65 + row * 2), transform=ax.transAxes, weight="bold", fontsize=8)
        ax = axes[row, 1]
        _plot(ax, sub, "input_gvox_frame", "gpu_allocated_gib", "tracker", TRACKERS)
        for key, (color, _) in TRACKERS.items():
            complete = sub[(sub.tracker == key) & (sub.completion == "complete")]
            complete = complete.sort_values("input_gvox_frame")
            ax.plot(
                complete.input_gvox_frame,
                complete.gpu_reserved_gib,
                color=color,
                lw=0.8,
                ls="--",
            )
        ax.set_ylim(0, sub[["gpu_allocated_gib", "gpu_reserved_gib"]].max().max() * 1.08)
        _count_scale(ax, sub, "input_gvox_frame", "objects_frame", "Objects/frame (k)")
        ax.set_xlabel("Input per frame (Gvox)", fontsize=7)
        ax.set_ylabel("GPU allocated/reserved (GiB)", fontsize=7)
        ax.text(-0.13, 1.08, chr(66 + row * 2), transform=ax.transAxes, weight="bold", fontsize=8)
        _row_heading(fig, axes[row], TRACKING_TITLES[series])
    _export(fig, directory, "tracking_scaling_companion")
    return f"Tracking scaling figures and audited tables written to {directory}"


def segmentation_scaling(workflow_file: str) -> str:
    reset_reads()
    use_crm_style(strict=True)
    directory = get_output_path(workflow_file)
    all_points = segmentation_points()
    all_points.to_csv(directory / "segmentation_points_audited.csv", index=False)
    coverage_table(all_points, ["series", "variant", "platform"]).to_csv(
        directory / "segmentation_coverage.csv", index=False
    )
    all_points[~all_points.plot_eligible].to_csv(
        directory / "segmentation_exclusions.csv", index=False
    )
    points = all_points[all_points.plot_eligible & all_points.plot_variant.isin(VARIANTS)]
    native = all_points[all_points.plot_variant.eq("OOC_WIN")]
    native.to_csv(directory / "native_windows_points.csv", index=False)
    for source, output in (
        ("fits.csv", "segmentation_source_fits.csv"),
        ("stages.csv", "segmentation_source_stages.csv"),
    ):
        snapshot_csv(f"raw/segmentation/{source}", snapshot=SEGMENTATION_SNAPSHOT).to_csv(
            directory / output, index=False
        )
    summary = exactness_summary()
    (directory / "exactness_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.concat(
        [
            fitted_slopes(points, "input_gvox", y, ["series", "variant", "platform"])
            for y in ("wall_s", "ram_tree_gb", "ram_gb", "gpu_gb")
        ],
        ignore_index=True,
    ).to_csv(directory / "completed_point_exponents.csv", index=False)
    footer = (
        "Filled: completed within protocol. Crosses: limit attempt, including CPU fallback/spill.\n"
        "Windows: dashed pink series, separately measured; earlier unverified runs excluded.\n"
        "Star: one H200 (Beaker) teravoxel run with ROI off; its nuclear count differs in kind.\n"
        "Memory: WSL tree RSS / Windows working set / H200 RSS with mapped scratch. "
        "Gvox = 10⁹ voxels.\n"
        "Top axes: output nuclei (k = 1,000). Insets: low-volume detail, same units."
    )
    fig, axes = _canvas(
        "Segmentation scaling: tiled inputs and exact optimizations",
        3,
        footer,
        snapshot_date="29 October 2026",
    )
    _legend(fig, VARIANTS, VARIANT_LABELS)
    for row, series in enumerate(SEGMENTATION_SERIES):
        sub = points[points.series == series]
        for column, (metric, ylabel, factor) in enumerate(
            [
                ("wall_s", "Wall time (min)", 1 / 60),
                ("ram_tree_gb", "Peak RSS / working set (GiB)", 1),
                ("gpu_gb", "Whole-device GPU (GiB)", 1),
            ]
        ):
            ax = axes[row, column]
            _plot(ax, sub, "input_gvox", metric, "plot_variant", VARIANTS, scale_y=factor)
            _low_volume_detail(
                ax, sub, "input_gvox", metric, "plot_variant", VARIANTS, scale_y=factor
            )
            _count_scale(ax, sub, "input_gvox", "n_nuclei", "Output nuclei (k)")
            ax.set_xlabel("Full input (Gvox)", fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            ax.text(
                -0.19,
                1.08,
                chr(65 + row * 3 + column),
                transform=ax.transAxes,
                weight="bold",
                fontsize=8,
            )
        _row_heading(fig, axes[row], SEGMENTATION_TITLES[series])
    _export(fig, directory, "segmentation_scaling")
    fig, axes = _canvas(
        "Segmentation scaling: mapped storage and retained objects",
        3,
        "RAM: WSL and H200 anonymous RSS / Windows private bytes; separate quantities. "
        "Scratch = disk.\n"
        f"WSL exactness: {summary['byte_identical']}/{summary['comparisons']} checks identical; "
        f"{summary['distinct_output_files']} distinct outputs.\n"
        "Windows and H200 large-volume exactness untested. Insets: same units. Gvox = 10⁹ voxels.",
        snapshot_date="29 October 2026",
    )
    _legend(fig, VARIANTS, VARIANT_LABELS)
    for row, series in enumerate(SEGMENTATION_SERIES):
        sub = points[points.series == series]
        for column, (metric, ylabel) in enumerate(
            [
                ("ram_gb", "Anonymous RSS / private (GiB)"),
                ("scratch_gb", "Peak scratch disk (GiB)"),
                ("n_nuclei", "Output nuclei"),
            ]
        ):
            ax = axes[row, column]
            fields = ("n_nuclei", "n_cells") if series == "s3" else ("n_nuclei",)
            if column == 2:
                _count_panel(ax, sub, "input_gvox", fields, "Output objects (k)")
                ax.set_xlim(0, sub.input_gvox.max() * 1.05)
                ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(color="#dce1e5", linewidth=0.5)
                ylabel = "Output objects (k)"
            else:
                _plot(ax, sub, "input_gvox", metric, "plot_variant", VARIANTS)
                _low_volume_detail(ax, sub, "input_gvox", metric, "plot_variant", VARIANTS)
                _count_scale(ax, sub, "input_gvox", "n_nuclei", "Output nuclei (k)")
            ax.set_xlabel("Full input (Gvox)", fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            ax.text(
                -0.19,
                1.08,
                chr(65 + row * 3 + column),
                transform=ax.transAxes,
                weight="bold",
                fontsize=8,
            )
        _row_heading(fig, axes[row], SEGMENTATION_TITLES[series])
    _export(fig, directory, "segmentation_scaling_companion")
    return f"Segmentation scaling figures and audited tables written to {directory}"
