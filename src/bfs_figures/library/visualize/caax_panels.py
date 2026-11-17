"""Panels for the CAAX membrane figures.

The CAAX evaluation compares 25 stacks per irradiance from different wells.
Power is given its own facet so specimen and illumination groups remain visible.

Colour still encodes base model and line style still encodes condition, exactly
as in the H2B figure. The released benchmark excludes `cpdino`, which produced
its reference masks. Matched-parameter reviews may explicitly include new cpdino
predictions; that agreement is not independent validation of the reference model.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bfs_figures.library.visualize.finetune_panels import (
    CONDITION_LABELS,
    CONDITIONS,
    _model_legend,
    _tidy,
    unit_score_axis,
)
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import (
    CONDITION_COLORS,
    CONDITION_LINESTYLES,
    INK,
    MODEL_COLORS,
    MUTED,
)
from bfs_figures.settings.panels import figure_panel, save_panel

CAAX_MODELS = ("cpsam", "cpsam_v2", "cpdino-vitb")
POWERS = ("high", "low")
POWER_LABELS = {
    "high": "High irradiance (1120 mW/cm²)",
    "low": "Low irradiance (140 mW/cm²)",
}


def _power_facets(
    frame: pd.DataFrame,
    figure_size: tuple[float, float],
    *,
    x_column: str,
    y_column: str,
    x_label: str,
    y_label: str,
    legend_on: int | None = 0,
    models=CAAX_MODELS,
) -> tuple[plt.Figure, np.ndarray]:
    """Draw one subplot per laser power, sharing a y-axis so heights compare."""
    fig, axes = plt.subplots(1, len(POWERS), figsize=figure_size, sharey=True)
    for ax, power in zip(axes, POWERS, strict=True):
        for model in models:
            for condition in CONDITIONS:
                series = frame[
                    (frame["power"] == power)
                    & (frame["model"] == model)
                    & (frame["condition"] == condition)
                ].sort_values(x_column)
                if series.empty:
                    continue
                ax.plot(
                    series[x_column],
                    series[y_column],
                    color=MODEL_COLORS[model],
                    linestyle=CONDITION_LINESTYLES[condition],
                    linewidth=1.0,
                )
        ax.set_title(POWER_LABELS[power], color=INK)
        ax.set_xlabel(x_label)
        unit_score_axis(ax)
    axes[0].set_ylabel(y_label)
    if legend_on is not None:
        _model_legend(
            axes[legend_on],
            models=models,
            loc="lower left",
            ncols=2,
            columnspacing=0.8,
            handlelength=1.4,
        )
    fig.tight_layout(pad=0.3)
    return fig, axes


@figure_panel("Average precision against IoU threshold at both laser powers")
def ap_by_power(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "ap_by_power",
    models=CAAX_MODELS,
    annotate_gap=True,
) -> Path:
    """AP per power, optionally annotated with the measured AP@0.5 difference.

    Interim reviews disable the between-power annotation until the cohorts finish.
    """
    fig, axes = _power_facets(
        frame,
        figure_size,
        models=models,
        x_column="x",
        y_column="y",
        x_label="IoU matching threshold",
        y_label="AP",
    )
    at50 = frame[frame["x"] == 0.5]
    for condition in CONDITIONS if annotate_gap else ():
        by_power = at50[at50["condition"] == condition].groupby("power")["y"]
        means = by_power.mean()
        if not {"high", "low"}.issubset(means.index):
            continue
        gap = abs(means["high"] - means["low"])
        axes[1].text(
            0.97,
            0.94 if condition == "preprocessed" else 0.86,
            f"{CONDITION_LABELS[condition]}: Δ{gap:.2f} AP between powers",
            transform=axes[1].transAxes,
            ha="right",
            va="top",
            fontsize=6.0,
            color=CONDITION_COLORS[condition],
        )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Detection accuracy against object depth at both laser powers")
def accuracy_by_power(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "accuracy_by_power",
    models=CAAX_MODELS,
) -> Path:
    """Reference recall against depth, with the corresponding image-panel pointer."""
    fig, axes = _power_facets(
        frame,
        figure_size,
        models=models,
        x_column="x",
        y_column="y",
        x_label="Object z-centroid (µm)",
        y_label="Recall",
    )
    for index, ax in enumerate(axes):
        ax.text(
            0.98 if index == 0 else 0.02,
            0.18,
            "Dropout examples: E, 75 µm",
            transform=ax.transAxes,
            ha="right" if index == 0 else "left",
            fontsize=spec.FONTSIZE_MIN,
            color=MUTED,
        )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Mean best-overlap IoU against depth at both laser powers")
def mean_iou_by_power(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "mean_iou_by_power",
    models=CAAX_MODELS,
) -> Path:
    """Mean IoU against depth, read next to accuracy, never alone.

    Mean best-overlap IoU includes every reference object, including misses.
    This denominator was verified against all 12 per-object evaluation tables.
    """
    fig, _ = _power_facets(
        frame,
        figure_size,
        models=models,
        x_column="x",
        y_column="y",
        x_label="Object z-centroid (µm)",
        y_label="Mean best-\noverlap IoU",
        legend_on=None,
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Detection accuracy against intrinsic CNR, stratified by depth band")
def accuracy_vs_cnr_depth_matched(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "accuracy_vs_cnr_depth_matched",
    min_n: int = 30,
    x_label: str = "Local intrinsic CNR",
) -> Path:
    """Pool model/power rows within each depth band for the S5 diagnostic.

    This display does not retain a separate between-power comparison. Main
    Figure 3 uses accuracy_vs_cnr_by_power to preserve both irradiation arms.
    """
    bands = sorted(frame["depth_band_um"].unique(), key=lambda b: int(b.split("-")[0]))
    fig, axes = plt.subplots(1, len(bands), figsize=figure_size, sharey=True)

    for ax, band in zip(axes, bands, strict=True):
        for condition in CONDITIONS:
            pooled = (
                frame[(frame["depth_band_um"] == band) & (frame["condition"] == condition)]
                .groupby("bin_center")
                .apply(
                    lambda g: pd.Series(
                        {"accuracy": np.average(g["accuracy"], weights=g["n"]), "n": g["n"].sum()}
                    ),
                    include_groups=False,
                )
                .reset_index()
            )
            pooled = pooled[pooled["n"] >= min_n]
            ax.plot(
                pooled["bin_center"],
                pooled["accuracy"],
                color=CONDITION_COLORS[condition],
                linestyle=CONDITION_LINESTYLES[condition],
                linewidth=1.1,
                label=CONDITION_LABELS[condition],
            )
        ax.set_title(f"{band} µm", color=INK)
        ax.set_xlabel(x_label)
        ax.set_ylim(0, 1.02)
        _tidy(ax)

    axes[0].set_ylabel("Recall at IoU ≥ 0.5")
    axes[0].legend(loc="lower right", fontsize=spec.FONTSIZE_LEGEND)
    axes[-1].text(
        0.97,
        0.06,
        f"bins with n < {min_n} omitted",
        transform=axes[-1].transAxes,
        ha="right",
        fontsize=6.0,
        color=MUTED,
    )
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Local raw-image CNR in four depth bands, separated by irradiance")
def accuracy_vs_cnr_by_power(
    output_path,
    frame,
    *,
    figure_size,
    name="cnr_by_power",
    models=CAAX_MODELS,
    x_limits_by_band=None,
    x_limits_by_power=None,
    score_grid_step=0.2,
    power_labels=None,
    power_columns=False,
    x_tick_step=None,
):
    """Keep all eight cohorts; optionally align powers in two full-height columns."""
    bands = ["0-30", "30-60", "60-90", "90-130"]
    shape = (4, 2) if power_columns else (2, 4)
    fig, axes = plt.subplots(*shape, figsize=figure_size, sharex="col", sharey=True)
    cells = (
        [(r, c, power, band) for r, band in enumerate(bands) for c, power in enumerate(POWERS)]
        if power_columns
        else [(r, c, power, band) for r, power in enumerate(POWERS) for c, band in enumerate(bands)]
    )
    labels = power_labels or {"high": "1120 mW/cm²", "low": "140 mW/cm²"}
    for r, c, power, band in cells:
        ax = axes[r, c]
        for model in models:
            for condition in CONDITIONS:
                selected = frame[
                    (frame.power == power)
                    & (frame.depth_band_um == band)
                    & (frame.model == model)
                    & (frame.condition == condition)
                    & (frame.n >= 30)
                ].sort_values("bin_center")
                ax.plot(
                    selected.bin_center,
                    selected.accuracy,
                    color=MODEL_COLORS[model],
                    linestyle=CONDITION_LINESTYLES[condition],
                    linewidth=0.8,
                )
        if power_columns:
            title = band.replace("-", "–") + " µm"
            if r == 0:
                title = labels[power] + "\n" + title
            ax.set_title(title, fontsize=spec.FONTSIZE_BASE, pad=2)
            if c == 0:
                ax.set_ylabel("Recall", fontsize=spec.FONTSIZE_MIN)
            if r == len(bands) - 1:
                ax.set_xlabel("Local intrinsic CNR (raw image)", fontsize=spec.FONTSIZE_MIN)
            ax.tick_params(axis="x", labelbottom=True)
        elif r == 0:
            ax.set_title(band.replace("-", "–") + " µm", fontsize=spec.FONTSIZE_BASE)
        else:
            ax.set_xlabel("Local raw CNR", fontsize=spec.FONTSIZE_MIN)
        domain = frame[frame.depth_band_um == band].bin_center
        limits = (
            x_limits_by_band[band]
            if x_limits_by_band is not None
            else (0, max(domain.max() if len(domain) else 1, 1) + 0.25)
        )
        if x_limits_by_power is not None:
            limits = x_limits_by_power[power]
        ax.set_xlim(*limits)
        if not len(domain):
            ax.text(
                0.5,
                0.5,
                "No bins with\n≥30 references",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=spec.FONTSIZE_MIN,
                color=MUTED,
            )
        unit_score_axis(ax, grid_step=score_grid_step)
        if x_tick_step is None:
            ax.locator_params(axis="x", nbins=3)
        else:
            ax.set_xticks(
                np.arange(
                    np.ceil(limits[0] / x_tick_step) * x_tick_step, limits[1] + 1e-9, x_tick_step
                )
            )
    if power_columns:
        fig.subplots_adjust(
            left=0.085, right=0.995, top=0.915, bottom=0.075, hspace=0.34, wspace=0.16
        )
    else:
        for r, power in enumerate(POWERS):
            axes[r, 0].set_ylabel("Recall", fontsize=spec.FONTSIZE_MIN)
            fig.text(
                0.018,
                0.72 if r == 0 else 0.29,
                labels[power],
                rotation=90,
                ha="center",
                va="center",
                fontsize=spec.FONTSIZE_LEGEND,
                weight="bold",
            )
        fig.subplots_adjust(
            left=0.105, right=0.995, top=0.88, bottom=0.14, hspace=0.43, wspace=0.20
        )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
