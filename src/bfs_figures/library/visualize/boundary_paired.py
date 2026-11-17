"""Paired CAAX boundary changes, with stacks retained as the replicate unit."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from bfs_figures.library.data import read_csv
from bfs_figures.library.visualize.finetune_panels import MODEL_ORDER
from bfs_figures.settings.colors import MODEL_COLORS
from bfs_figures.settings.panels import figure_panel, save_panel

BASE = "boundary_alignment_2026-10-15/figure3"
METRICS = {
    "no_ridge_fraction_median": ("Edge alignment change", 1, "higher = closer to ridge"),
    "no_abs_offset_shared_median_um": (
        "Shared-wall offset change (nm)",
        1000,
        "lower = closer to ridge",
    ),
    "roughness": ("Surface roughness change", 1, "lower = smoother"),
}
# Drawn in S5 D. Alignment and shared-wall changes stay in the released tables but are
# not drawn: both come from the nearest-peak edge selector, which compresses
# raw-versus-restored differences (about 20 nm here against 190-280 nm in the human
# perimeter review on page 3). Roughness uses only mask geometry.
DISPLAYED = ("roughness",)
KEYS = ["stack", "power", "model", "gt_label"]


def paired_changes(table):
    data = table.loc[table.scoring.eq("restored_image") & table.paired]
    columns = list(METRICS)
    raw = data.loc[data.input.eq("raw"), KEYS + columns].set_index(KEYS)
    restored = data.loc[data.input.eq("restored"), KEYS + columns].set_index(KEYS)
    if not raw.index.is_unique or not restored.index.is_unique:
        raise ValueError("A reference object must occur once per model, stack and input")
    if set(raw.index) != set(restored.index):
        raise ValueError("Paired flag must identify the same reference objects in both inputs")
    pairs = raw.join(restored, lsuffix="_raw", rsuffix="_restored", validate="one_to_one")
    rows = []
    for metric in columns:
        valid = pairs[[metric + "_raw", metric + "_restored"]].dropna().copy()
        valid.columns = ["raw", "restored"]
        valid["delta"] = valid.restored - valid.raw
        valid["metric"] = metric
        rows.append(valid.reset_index())
    return pd.concat(rows, ignore_index=True)


def stack_summary(pairs):
    return pairs.groupby(["metric", "power", "model", "stack"], as_index=False).agg(
        n_pairs=("delta", "size"),
        raw_median=("raw", "median"),
        restored_median=("restored", "median"),
        delta_median=("delta", "median"),
        delta_q25=("delta", lambda x: x.quantile(0.25)),
        delta_q75=("delta", lambda x: x.quantile(0.75)),
    )


@figure_panel("Within-cell changes across the four stacks at each irradiance")
def paired_panel(output_path, *, figure_size, name, titles):
    stats = read_csv("boundary_paired_2026-10-22/stack_summary.csv")
    fig, axes = plt.subplots(len(DISPLAYED), 2, figsize=figure_size, squeeze=False)
    for row, metric in enumerate(DISPLAYED):
        label, scale, direction = METRICS[metric]
        selected = stats[stats.metric.eq(metric)]
        span = max(abs(selected.delta_median * scale).max() * 1.2, 0.001)
        for col, power in enumerate(("high", "low")):
            ax = axes[row, col]
            ax.axvline(0, color="#777777", lw=0.6)
            for i, model in enumerate(MODEL_ORDER):
                points = selected[
                    (selected.power == power) & (selected.model == model)
                ].sort_values("stack")
                if len(points) != 4:
                    raise ValueError("Expected four stack medians for every model/irradiance")
                x = points.delta_median.to_numpy() * scale
                ax.scatter(
                    x,
                    i + np.linspace(-0.16, 0.16, len(x)),
                    s=14,
                    edgecolors=MODEL_COLORS[model],
                    facecolors="white",
                    linewidths=0.7,
                    zorder=3,
                )
                ax.scatter(np.median(x), i, marker="D", s=22, color=MODEL_COLORS[model], zorder=4)
            ax.set(
                yticks=range(len(MODEL_ORDER)),
                yticklabels=MODEL_ORDER,
                ylim=(3.5, -0.5),
                xlim=(-span, span),
                xlabel=label,
            )
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="x", color="#E0E4E8", lw=0.5)
            if row == 0:
                ax.set_title(titles[power], fontsize=7)
            ax.text(0.98, 0.03, direction, transform=ax.transAxes, ha="right", fontsize=7)
    fig.tight_layout(pad=0.5, h_pad=1.3, w_pad=2, rect=(0, 0.05, 1, 1))
    fig.text(
        0.5,
        0.01,
        "Change = restored − raw. Circles: four stack medians; diamonds: their median.",
        ha="center",
        fontsize=7,
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
