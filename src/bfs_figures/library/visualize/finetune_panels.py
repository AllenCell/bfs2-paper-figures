"""Panels shared by the two fine-tuning figures, H2B nuclei and CAAX membrane.

Both figures answer the same question of different data, so they are drawn by the
same functions with different tables passed in. One convention throughout, and it
is worth stating once: **colour encodes the base model, line style encodes the
imaging condition**, solid for preprocessed, dashed for raw. A reader who learns
it in one figure carries it into the next.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import (
    CONDITION_LINESTYLES,
    GRID,
    INK,
    MODEL_COLORS,
    MUTED,
)
from bfs_figures.settings.panels import figure_panel, panel_label, save_panel

MODEL_ORDER = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
MODEL_MARKERS = dict(zip(MODEL_ORDER, ["o", "s", "^", "D"], strict=True))
CONDITIONS = ("preprocessed", "raw")
# The table key stays "preprocessed"; the manuscript calls this input "restored".
CONDITION_LABELS = {"preprocessed": "Restored", "raw": "Raw"}

INTER_ANNOTATOR_AP = 0.743
"""Reported inter-annotator AP@0.5 from the separate 2D Cellpose-SAM benchmark.

This is one contextual value at IoU 0.5, not a matched 3D human benchmark or a
human performance curve at the other IoU thresholds on the plotted x axis.
"""


# default look of a labelled reference line (e.g. a diffraction limit) on a metric axis
REFERENCE_STYLE = {"color": GRID, "linewidth": 0.8, "linestyle": (0, (2, 2)), "zorder": 0}


def _tidy(ax) -> None:
    """Despine, and hold every tick label at or above the size floor.

    Log and symlog axes label their minor ticks at a smaller size than their
    major ones, which is how 4.6 pt text reached two figures whose own calls were
    all compliant. Setting both explicitly closes that route.
    """
    ax.tick_params(which="major", length=2.0, labelsize=spec.FONTSIZE_TICK)
    # Matplotlib draws minor log-axis labels at a reduced size that ignores
    # labelsize, which is how 4.6 pt text reached two otherwise compliant
    # figures. At this scale they are clutter, so they are turned off rather
    # than resized.
    ax.tick_params(
        which="minor",
        length=1.2,
        labelsize=spec.FONTSIZE_TICK,
        labelbottom=False,
        labelleft=False,
    )
    # Light dashed gridlines on both axes. They sit behind the data and make a
    # value readable off the axis without tracing across the panel by eye, which
    # matters most in the multi-panel figures where a reader compares heights
    # across columns.
    ax.set_axisbelow(True)
    ax.grid(
        True,
        which="major",
        axis="both",
        color=GRID,
        linewidth=0.5,
        linestyle=(0, (2, 2)),
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def unit_score_axis(ax, *, grid_step=0.2):
    """Keep readable 0.2 labels; optionally add intervening 0.1 score gridlines."""
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    if grid_step == 0.1:
        ax.set_yticks(np.arange(0.1, 1, 0.2), minor=True)
    _tidy(ax)
    if grid_step == 0.1:
        ax.grid(True, which="minor", axis="y", color=GRID, linewidth=0.5, linestyle=(0, (2, 2)))


def _model_legend(
    ax, *, conditions: bool = True, models=None, model_markers=None, **kwargs
) -> None:
    """Colour = model, line style = condition, in one two-part legend.

    ``models`` defaults to all four checkpoints; the CAAX figures pass their own
    three, because listing a model that contributed no line would imply its
    absence from the plot was a result rather than a design choice.
    """
    handles = [
        Line2D(
            [],
            [],
            color=MODEL_COLORS[m],
            linewidth=1.0,
            label=m,
            marker=model_markers[m] if model_markers else None,
            markersize=2.8,
            markerfacecolor="white",
            markeredgewidth=0.7,
        )
        for m in (models or MODEL_ORDER)
    ]
    if conditions:
        handles += [
            Line2D(
                [],
                [],
                color=MUTED,
                linewidth=1.0,
                linestyle=CONDITION_LINESTYLES[c],
                label=CONDITION_LABELS[c],
            )
            for c in CONDITIONS
        ]
    if conditions and kwargs.get("ncols") == 2:
        # Matplotlib fills columns first: pad the condition column to model height.
        count = len(models or MODEL_ORDER)
        handles += [
            Line2D([], [], linestyle="none", label=" ") for _ in range(count - len(CONDITIONS))
        ]
    ax.legend(handles=handles, fontsize=spec.FONTSIZE_LEGEND, **kwargs)


@figure_panel("Average precision against IoU threshold, by base model and condition")
def ap_vs_iou(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    letter: str | None = "A",
    name: str = "ap_vs_iou",
    title: str | None = None,
    show_reference: bool = True,
    show_legend: bool = True,
    raw_markers: bool = False,
    score_grid_step: float = 0.2,
    models=None,
) -> Path:
    """AP(τ) for every base model under both conditions.

    The curve's height is detection quality and its steepness is boundary
    quality, so the vertical gap between a model's solid and dashed curve is the
    accuracy lost by working from raw data.
    """
    fig, ax = plt.subplots(figsize=figure_size)
    for model in models or MODEL_ORDER:
        for condition in CONDITIONS:
            subset = frame[
                (frame["model"] == model) & (frame["condition"] == condition)
            ].sort_values("iou_threshold")
            if subset.empty:
                continue
            marker_style = {}
            if raw_markers and condition == "raw":
                marker_style = dict(
                    marker=MODEL_MARKERS[model],
                    markersize=2.8,
                    markerfacecolor="white",
                    markeredgewidth=0.7,
                    markevery=(1 if model == "cpdino" else 0, 2),
                    clip_on=False,
                )
            ax.plot(
                subset["iou_threshold"],
                subset["average_precision"],
                color=MODEL_COLORS[model],
                linestyle=CONDITION_LINESTYLES[condition],
                linewidth=1.0,
                **marker_style,
            )
    if show_reference:
        ax.axhline(INTER_ANNOTATOR_AP, color="0.5", linewidth=0.5, linestyle=(0, (1, 2)), zorder=0)
        ax.text(
            0.955,
            INTER_ANNOTATOR_AP + 0.012,
            "Inter-annotator AP@0.5†",
            fontsize=6.0,
            color=MUTED,
            ha="right",
        )
    ax.set_xlabel("IoU matching threshold")
    ax.set_ylabel("AP")
    ax.set_xlim(0.48, 0.97)
    ax.set_ylim(0, 1.0)
    if title:
        ax.set_title(title, color=INK)
    if show_legend:
        _model_legend(
            ax,
            loc="lower left",
            models=models,
            ncols=2,
            columnspacing=0.8,
            handlelength=1.4,
            model_markers=MODEL_MARKERS if raw_markers else None,
        )
    unit_score_axis(ax, grid_step=score_grid_step)
    if letter:
        panel_label(ax, letter)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("AP at IoU 0.5 for each base model, raw versus preprocessed")
def ap50_bars(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    letter: str | None = "B",
    name: str = "ap50_bars",
) -> Path:
    """AP@0.5 as paired bars, annotated with the between-checkpoint spread.

    The spread is the point of the panel: if input quality dominates architecture
    choice, preprocessing should not merely raise every bar but pull them
    together.
    """
    at50 = frame[frame["iou_threshold"] == 0.5]
    pivot = at50.pivot(index="model", columns="condition", values="average_precision")
    pivot = pivot.reindex(MODEL_ORDER)

    fig, ax = plt.subplots(figsize=figure_size)
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    for offset, condition, alpha in ((-width / 2, "raw", 0.45), (width / 2, "preprocessed", 1.0)):
        values = pivot[condition].to_numpy()
        ax.bar(
            x + offset,
            values,
            width * 0.92,
            color=[MODEL_COLORS[m] for m in MODEL_ORDER],
            alpha=alpha,
            edgecolor="white",
            linewidth=0.5,
            label=CONDITION_LABELS[condition],
        )
        for xi, value in zip(x + offset, values, strict=True):
            ax.text(
                xi, value + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=6.0, color=INK
            )

    ax.axhline(INTER_ANNOTATOR_AP, color="0.5", linewidth=0.5, linestyle=(0, (1, 2)), zorder=0)
    spreads = {c: pivot[c].max() - pivot[c].min() for c in CONDITIONS}
    ax.set_title(
        f"between-checkpoint spread {spreads['raw']:.3f} → {spreads['preprocessed']:.3f}",
        color=INK,
        fontsize=spec.FONTSIZE_BASE,
        fontweight="normal",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, rotation=18, ha="right")
    ax.set_xlabel("Fine-tuned checkpoint")
    ax.set_ylabel("AP at IoU ≥ 0.5")
    ax.set_ylim(0, 1.10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncols=2, fontsize=spec.FONTSIZE_LEGEND)
    _tidy(ax)
    if letter:
        panel_label(ax, letter)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Detection accuracy and boundary agreement against object depth")
def metric_vs_x(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    rows: tuple[str, ...],
    row_labels: dict[str, str],
    x_label: str,
    letter: str | None = "C",
    name: str = "metric_vs_x",
    y_limits: tuple[float, float] = (0.0, 1.02),
    legend_on: int = 0,
    show_legend: bool = True,
    x_limits: tuple[float, float] | None = None,
) -> Path:
    """One subplot per metric, drawn from the long-format `row/x/y` tables.

    Detection fraction counts references whose best overlap reaches the threshold.
    Mean best-overlap IoU includes every reference retained by the stated filters,
    including misses. These tables do not condition their mean IoU on detection.
    """
    fig, axes = plt.subplots(1, len(rows), figsize=figure_size, sharex=True)
    axes = np.atleast_1d(axes)

    for ax, row in zip(axes, rows, strict=True):
        subset = frame[frame["row"] == row]
        for model in MODEL_ORDER:
            for condition in CONDITIONS:
                series = subset[
                    (subset["model"] == model) & (subset["condition"] == condition)
                ].sort_values("x")
                if series.empty:
                    continue
                ax.plot(
                    series["x"],
                    series["y"],
                    color=MODEL_COLORS[model],
                    linestyle=CONDITION_LINESTYLES[condition],
                    linewidth=0.9,
                )
        ax.set_ylabel(row_labels[row])
        ax.set_xlabel(x_label)
        ax.set_ylim(*y_limits)
        if x_limits is not None:
            ax.set_xlim(*x_limits)
        _tidy(ax)
        if y_limits == (0.0, 1.0):
            unit_score_axis(ax)

    if show_legend:
        _model_legend(
            axes[legend_on], loc="lower left", ncols=2, columnspacing=0.8, handlelength=1.4
        )
    if letter:
        panel_label(axes[0], letter)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def margin_label(ax, level, label, color):
    """A reference line's label in the right margin, level with the line, off the data."""
    ax.text(
        1.02,
        level,
        label,
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        color=color,
        fontsize=spec.FONTSIZE_MIN,
        clip_on=False,
    )


@figure_panel("Depth or CNR metrics with high and low irradiance in separate columns")
def metric_vs_x_by_power(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size,
    rows,
    row_labels,
    x_label,
    name,
    x_limits,
    show_legend=False,
    score_grid_step=0.2,
    power_titles=None,
    x_tick_step=None,
    y_axes=None,
    bands=False,
    reference_style=None,
    ceiling_style=None,
    style_key=None,
):
    """Separate cohorts; share x within each column and score axes across cohorts.

    ``y_axes`` maps a row to ``(low, high, tick_step, reference_line_or_None)`` for
    metrics that are not 0-1 scores; rows it omits keep the unit score axis.
    ``bands`` draws each series' ``y_lo``-``y_hi`` spread (filled for preprocessed,
    dotted edges for raw) behind its line: True for every row, or a set of rows.
    ``ceiling_style`` draws the ``model == "perfect_mask"`` series of a row (a
    ceiling, not a model) with that style and its interquartile band, labelled in the
    right margin. ``style_key`` is a
    list of legend handles drawn in one row under the panel (what each line style
    means).
    """
    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=figure_size,
        sharex="col",
        sharey="row" if y_axes else True,
        squeeze=False,
    )
    titles = power_titles or {
        "high": "High irradiance: 1820 mW/cm²",
        "low": "Low irradiance: 224 mW/cm²",
    }
    for col, (power, title) in enumerate(titles.items()):
        for ri, row in enumerate(rows):
            ax = axes[ri, col]
            subset = frame[(frame.power == power) & (frame.row == row)]
            for model in MODEL_ORDER:
                for condition in CONDITIONS:
                    series = subset[
                        (subset.model == model) & (subset.condition == condition)
                    ].sort_values("x")
                    banded = bands is True or (bool(bands) and row in bands)
                    if not series.empty and banded:
                        if condition == "raw":
                            for edge in ("y_lo", "y_hi"):
                                ax.plot(
                                    series.x,
                                    series[edge],
                                    color=MODEL_COLORS[model],
                                    linestyle=(0, (1, 1.5)),
                                    linewidth=0.4,
                                    alpha=0.6,
                                )
                        else:
                            ax.fill_between(
                                series.x,
                                series.y_lo,
                                series.y_hi,
                                color=MODEL_COLORS[model],
                                alpha=0.10,
                                linewidth=0,
                            )
                    if not series.empty:
                        ax.plot(
                            series.x,
                            series.y,
                            color=MODEL_COLORS[model],
                            linestyle=CONDITION_LINESTYLES[condition],
                            linewidth=0.9,
                        )
            ceiling = subset[subset.model == "perfect_mask"].sort_values("x")
            if ceiling_style and not ceiling.empty:
                style = {k: v for k, v in ceiling_style.items() if k != "label"}
                ax.fill_between(
                    ceiling.x,
                    ceiling.y_lo,
                    ceiling.y_hi,
                    color=style.get("color", MUTED),
                    alpha=0.18,
                    linewidth=0,
                    zorder=style.get("zorder", 1) - 0.1,
                )
                ax.plot(ceiling.x, ceiling.y, **style)
                if ceiling_style.get("label") and col == len(titles) - 1:
                    margin_label(
                        ax, ceiling.y.iloc[-1], ceiling_style["label"], style.get("color", MUTED)
                    )
            if y_axes and row in y_axes:
                low, high, step, reference = y_axes[row]
                ax.set_ylim(low, high)
                ax.set_yticks(np.arange(low, high + 1e-9, step))
                # a number draws a plain reference line; a list of (y, label) draws
                # labelled lines (e.g. diffraction limits), label at the right end
                references = (
                    reference
                    if isinstance(reference, list | tuple)
                    else []
                    if reference is None
                    else [(reference, None)]
                )
                for level, label in references:
                    ax.axhline(level, **(reference_style or REFERENCE_STYLE))
                    if label and reference_style:  # outside the data: right margin, last column
                        if col == len(titles) - 1:
                            margin_label(ax, level, label, reference_style.get("color", MUTED))
                    elif label:
                        ax.text(
                            0.99,
                            level,
                            label,
                            transform=ax.get_yaxis_transform(),
                            ha="right",
                            va="bottom",
                            color=MUTED,
                            fontsize=spec.FONTSIZE_MIN,
                        )
                _tidy(ax)
            else:
                unit_score_axis(ax, grid_step=score_grid_step)
            limits = x_limits[power] if isinstance(x_limits, dict) else x_limits
            ax.set_xlim(*limits)
            if x_tick_step is not None:
                ax.set_xticks(
                    np.arange(
                        np.ceil(limits[0] / x_tick_step) * x_tick_step,
                        limits[1] + 1e-9,
                        x_tick_step,
                    )
                )
            if col == 0:
                ax.set_ylabel(
                    row_labels[row]
                    .replace(" at IoU ≥ 0.5", "\nat IoU ≥ 0.5")
                    .replace("Mean best-overlap IoU", "Mean best-\noverlap IoU")
                )
            if ri == 0:
                ax.set_title(title)
            if ri == len(rows) - 1:
                ax.set_xlabel(x_label)
    if show_legend:
        _model_legend(axes[0, 0], loc="lower left", ncols=2, columnspacing=0.8, handlelength=1.4)
    if style_key:
        fig.legend(
            handles=style_key,
            loc="lower center",
            ncols=3,
            frameon=False,
            fontsize=spec.FONTSIZE_MIN,
            handlelength=2.2,
            columnspacing=1.2,
            borderaxespad=0.1,
        )
        fig.tight_layout(pad=0.3, h_pad=0.35, w_pad=0.8, rect=(0, 0.11, 1, 1))
    else:
        fig.tight_layout(pad=0.3, h_pad=0.35, w_pad=0.8)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
