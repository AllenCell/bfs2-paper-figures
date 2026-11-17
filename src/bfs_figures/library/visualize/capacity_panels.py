"""Two lane charts: how much each configuration finished, and where it stopped."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from bfs_figures.library.capacity_summary import duration, largest_completed
from bfs_figures.settings.colors import GRID, INK, MUTED, assert_crm_safe
from bfs_figures.settings.panels import figure_panel, save_panel

BASELINE, BFS, HOCT = "#68737d", "#146a96", "#ca732c"
"""The baseline grey, BFS blue and HOCT orange of Figures S8 and S9."""

assert_crm_safe([BASELINE, BFS, HOCT], "capacity colours")

SEGMENTATION_LANES = {
    "baseline": ("In-memory\nbaseline", BASELINE, "o"),
    "streamed": ("BFS2 streamed,\nsame workstation", BFS, "D"),
    "h200": ("BFS2 streamed,\none H200 GPU", BFS, "*"),
}
TRACKING_LANES = {"hoct": ("HOCT", HOCT, "s"), "bfs": ("BFS2", BFS, "o")}
HEADLINE_OFFSET, DETAIL_OFFSET = 0.30, -0.34
BACKING = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
"""Annotations cross the vertical grid, so each carries its own paper-white backing."""


def _lanes(ax, frame, lanes, x):
    """Completed runs as filled markers on a line, limits as crosses, one lane each."""
    for level, (lane, (_, colour, marker)) in enumerate(reversed(list(lanes.items()))):
        rows = frame[frame.lane == lane]
        done = rows[rows.completion == "complete"].sort_values(x)
        size = 9 if marker == "*" else 5
        ax.plot(done[x], [level] * len(done), color=colour, lw=1.2, zorder=2)
        ax.plot(
            done[x],
            [level] * len(done),
            ls="none",
            marker=marker,
            ms=size,
            mfc=colour,
            mec="white",
            mew=0.6,
            zorder=3,
        )
        stopped = rows[rows.completion == "limit"]
        ax.plot(
            stopped[x],
            [level] * len(stopped),
            ls="none",
            marker="x",
            ms=6,
            mec=colour,
            mew=1.4,
            zorder=3,
        )
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([label for label, _, _ in reversed(list(lanes.values()))])
    ax.set_ylim(-0.62, len(lanes) - 0.38)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    return {lane: level for level, lane in enumerate(reversed(list(lanes)))}


def _plain_log_x(ax, ticks, limits, names=None) -> None:
    """Plain numerals at stated ticks; ``names`` adds a second line under a tick."""
    names = names or {}

    def label(value, _):
        text = f"{value:,.0f}"
        return f"{text}\n({names[value]})" if value in names else text

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(label))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*limits)


def _key(fig, anchor) -> None:
    fig.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=5, mfc=INK, mec="white", label="Completed"),
            Line2D([], [], ls="none", marker="x", ms=6, mec=INK, mew=1.4, label="Limit reached"),
        ],
        loc="upper right",
        bbox_to_anchor=anchor,
        ncol=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.2,
    )


def _note(ax, x, level, headline, detail, *, ha="right"):
    ax.text(
        x,
        level + HEADLINE_OFFSET,
        headline,
        ha=ha,
        va="center",
        color=INK,
        weight="bold",
        bbox=BACKING,
    )
    ax.text(x, level + DETAIL_OFFSET, detail, ha=ha, va="center", color=MUTED, bbox=BACKING)


@figure_panel("Segmentation input volume completed, by execution mode")
def segmentation_panel(output_path, frame, *, figure_size, name):
    fig = plt.figure(figsize=figure_size)
    ax = fig.add_axes((0.185, 0.23, 0.795, 0.63))
    levels = _lanes(ax, frame, SEGMENTATION_LANES, "input_gvox")
    _plain_log_x(ax, (1, 10, 100, 1000), (0.45, 2600), {1000: "1 teravoxel"})
    ax.set_xlabel("Input volume (gigavoxels, log scale)")
    fig.text(0.04, 0.95, "Segmentation: input volume completed", weight="bold", va="center")
    _key(fig, (0.985, 1.0))
    baseline = largest_completed(frame, "baseline")
    limits = frame[(frame.lane == "baseline") & (frame.completion == "limit")]
    limits = limits.sort_values("input_gvox")
    left = ax.get_xlim()[0] * 1.12
    _note(
        ax,
        left,
        levels["baseline"],
        f"{baseline.input_gvox:.1f} Gvox completed",
        f"{baseline.n_nuclei:,.0f} nuclei · {duration(baseline.wall_s)} · "
        f"peak GPU {baseline.gpu_gib:.2f} GiB",
        ha="left",
    )
    ax.text(
        limits.input_gvox.max() * 1.35,
        levels["baseline"],
        "Limits: "
        + ", ".join(f"{row.limit} at {row.input_gvox:.1f}" for row in limits.itertuples())
        + " Gvox",
        ha="left",
        va="center",
        color=INK,
        bbox=BACKING,
    )
    streamed = largest_completed(frame, "streamed")
    _note(
        ax,
        streamed.input_gvox * 1.12,
        levels["streamed"],
        f"{streamed.input_gvox:.1f} Gvox completed",
        f"{streamed.n_nuclei:,.0f} nuclei · {duration(streamed.wall_s)} · "
        f"peak GPU {streamed.gpu_gib:.2f} GiB",
    )
    h200 = largest_completed(frame, "h200")
    _note(
        ax,
        h200.input_gvox * 1.15,
        levels["h200"],
        f"{h200.input_gvox:,.1f} Gvox completed ({h200.input_gvox / 1000:.2f} teravoxels)",
        f"{h200.n_nuclei:,.0f} nuclei · {duration(h200.wall_s)} · "
        f"peak GPU {h200.gpu_gib:.2f} GiB · ROI detection off",
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Tracked nuclei per frame completed, BFS2 against HOCT")
def tracking_panel(output_path, frame, *, figure_size, name):
    fig = plt.figure(figsize=figure_size)
    ax = fig.add_axes((0.185, 0.24, 0.795, 0.56))
    levels = _lanes(ax, frame, TRACKING_LANES, "objects_max")
    _plain_log_x(ax, (50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000), (36_000, 2_300_000))
    ax.set_xlabel("Nuclei per frame at the largest frame of each series (log scale)")
    fig.text(0.04, 0.94, "Tracking: nuclei per frame completed", weight="bold", va="center")
    _key(fig, (0.985, 1.0))
    stopped = frame[(frame.lane == "hoct") & (frame.completion == "limit")]
    if len(stopped) != 1 or (frame.lane.eq("hoct") & frame.completion.eq("complete")).any():
        raise ValueError("The HOCT lane is drawn as one limit and no completed run")
    stopped = stopped.iloc[0]
    ax.text(
        stopped.objects_max * 1.12,
        levels["hoct"],
        f"GPU memory limit in the {stopped.series_start:,.0f}-nucleus series "
        f"(peak GPU {stopped.gpu_gib:.1f} GiB); no run completed",
        ha="left",
        va="center",
        color=INK,
        bbox=BACKING,
    )
    bfs = largest_completed(frame, "bfs")
    _note(
        ax,
        bfs.objects_max * 1.12,
        levels["bfs"],
        f"{bfs.objects_max:,.0f} nuclei per frame completed",
        f"{bfs.frames:.0f} frames · {bfs.s_per_frame:,.0f} s per frame · "
        f"peak GPU {bfs.gpu_gib:.2f} GiB · TRA {bfs.tra:.3f}",
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
