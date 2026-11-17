"""Figure 6 panels: preprocessing, division calling and lineage reconstruction in an organoid.

Every panel is drawn from the scored tables frozen in ``data/liberali_organoid_draft/``
(the v9_main_lag1 analysis; its receipt carries each file's SHA-256). Nothing is rescored
here: the functions below only lay the released numbers out on a journal page.

The drawing follows the analysis project's own ``lib/plotting_revision.py`` (kept in
``analysis_source.zip``), with three changes the journal specification requires: type at
7 pt and strokes at 0.5 pt or more, a 174 mm page, and palettes without the red-and-green
pair. Positions are given in millimetres from the panel's top-left corner.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter

from bfs_figures.library.data import read_csv
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import GRID, INK, MUTED
from bfs_figures.settings.panels import figure_panel, save_panel

DATASET = "liberali_organoid_draft"
ARMS = ("bfs_dn", "bfs_raw", "hoct_dn", "hoct_raw")
# BFS blue and HOCT orange as in Figure 5; the raw-input arm is the lighter shade and dashed.
ARM_COLORS = {
    "bfs_dn": "#176B9D",
    "bfs_raw": "#8DC0D8",
    "hoct_dn": "#D47E35",
    "hoct_raw": "#E5B77A",
}
ARM_LABELS = {
    "bfs_dn": "BFS denoised",
    "bfs_raw": "BFS raw",
    "hoct_dn": "HOCT denoised",
    "hoct_raw": "HOCT raw",
}
ROW_LABELS = {
    "bfs_dn": "BFS DN",
    "bfs_raw": "BFS raw",
    "hoct_dn": "HOCT DN",
    "hoct_raw": "HOCT raw",
}
# The four T7 founders. No green, so the red false-call marks stay legal beside them.
FOUNDER_COLORS = {0: "#222222", 1: "#1F6FB4", 2: "#0E7C7B", 3: "#7356A6", 4: "#E69F00"}
UNASSIGNED = "#888888"
FALSE_CALL = "#C0392B"
# Mask outlines in panel B: distinct on a grey image, and neither red nor green.
OUTLINE_COLORS = ("#56B4E9", "#E69F00", "#CC79A7", "#F0E442", "#9A7BD1", "#00B7C7")
# One hue from paper to ink: a score reads as darker = higher without a red-green ramp.
SCORE_CMAP = LinearSegmentedColormap.from_list("score", ["#FFFFFF", "#9CC3DD", "#12456E"])
PALETTES = {
    "arms": ARM_COLORS,
    "founders and division marks": [*FOUNDER_COLORS.values(), UNASSIGNED, FALSE_CALL],
    "mask outlines": list(OUTLINE_COLORS),
    "score heatmap": ["#FFFFFF", "#9CC3DD", "#12456E"],
}

GOLD_MASK_FRAMES = (12, 262)
GOLD_DIVISION_WINDOWS = ((13, 100), (101, 200), (201, 272), (273, 400))
HELD_OUT = (273, 400)
GOLD_FOUNDER_FRAMES = (100, 200, 262)
FIRST_TRACKED, LAST_FRAME = 7, 600
EARLY_FRACTION = 0.12  # T1-T7 share of the lineage time axis (shared display context)
DETECTION_FLOOR = 0.9


def table(name: str, **kwargs) -> pd.DataFrame:
    """One frozen Figure 6 table, read through the recording loader."""
    return read_csv(f"{DATASET}/{name}", **kwargs)


def _arm_style(arm: str) -> dict:
    return {"color": ARM_COLORS[arm], "linestyle": "--" if arm.endswith("raw") else "-"}


def _axes_mm(fig, left: float, top: float, width: float, height: float):
    """Axes placed in millimetres from the figure's top-left corner."""
    fig_w, fig_h = (v * spec.MM_PER_INCH for v in fig.get_size_inches())
    return fig.add_axes((left / fig_w, 1 - (top + height) / fig_h, width / fig_w, height / fig_h))


def _text_mm(fig, left: float, top: float, text: str, **kwargs):
    fig_w, fig_h = (v * spec.MM_PER_INCH for v in fig.get_size_inches())
    kwargs.setdefault("va", "top")
    kwargs.setdefault("color", INK)
    return fig.text(left / fig_w, 1 - top / fig_h, text, **kwargs)


def _percent(ax, step: float) -> None:
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def _score_grid(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.5)


def _cell_text_color(value: float) -> str:
    """Ink on light cells, white on dark ones (WCAG relative luminance)."""
    channels = np.array(SCORE_CMAP(float(value))[:3])
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    return INK if float(linear @ np.array([0.2126, 0.7152, 0.0722])) > 0.179 else "white"


def _heatmap(ax, values: np.ndarray, fmt: str) -> None:
    cmap = SCORE_CMAP.copy()
    cmap.set_bad("white")
    ax.imshow(
        np.ma.masked_invalid(values),
        vmin=0,
        vmax=1,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
    )
    for i, j in np.argwhere(np.isfinite(values)):
        ax.text(
            j, i, fmt.format(100 * values[i, j]), ha="center", va="center",
            color=_cell_text_color(values[i, j]),
        )  # fmt: skip
    ax.set_yticks(range(len(ARMS)), [ROW_LABELS[a] for a in ARMS])
    ax.tick_params(length=0, pad=3)
    ax.spines[["left", "bottom"]].set_visible(False)


def _arm_handles() -> list:
    return [plt.Line2D([], [], label=ARM_LABELS[a], **_arm_style(a)) for a in ARMS]


def _finish(fig, output_path: Path, name: str) -> Path:
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# A: the 2 x 2 design
# --------------------------------------------------------------------------


@figure_panel("The 2 × 2 preprocessing-by-tracker comparison")
def design(output_path: Path, *, figure_size: tuple[float, float], name: str) -> Path:
    fig = plt.figure(figsize=figure_size)
    width, height = (v * spec.MM_PER_INCH for v in figure_size)
    ax = _axes_mm(fig, 0, 0, width, height)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    _text_mm(
        fig, 7, 0.8,
        "One single-cell-derived mouse organoid · 2 × 2 preprocessing-by-tracker comparison",
    )  # fmt: skip
    top, low, mid = 6.6, 12.2, 9.4

    def box(x, y, w, h, label, color, linewidth=0.8):
        ax.add_patch(
            Rectangle((x, y - h / 2), w, h, edgecolor=color, facecolor="white", linewidth=linewidth)
        )
        ax.text(x + w / 2, y, label, ha="center", va="center", color=INK)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "linewidth": 0.6, "color": INK})

    for y, label, arm in ((top, "Raw C0, C1", "bfs_raw"), (low, "Denoised C0, C1", "bfs_dn")):
        box(9, y, 30, 4.6, label, ARM_COLORS[arm], 1.0)
        arrow((39, y), (50, y))
    box(50, mid, 58, 10.4, "Fine-tuned CPSAM + mitotic correction\nsame model and settings", MUTED)
    for y, label, arm in ((top, "BFS", "bfs_dn"), (low, "HOCT", "hoct_dn")):
        arrow((108, mid), (119, y))
        box(119, y, 18, 4.6, label, ARM_COLORS[arm])
        arrow((137, y), (145.5, mid))
    ax.text(157.5, mid, "Gold standard\n(hand-annotated)", ha="center", va="center", color=INK)
    return _finish(fig, output_path, name)


# --------------------------------------------------------------------------
# B: paired segmentation examples
# --------------------------------------------------------------------------


def _print_pixels(image: np.ndarray, side_mm: float) -> np.ndarray:
    """Repeat source pixels whole so the embedded image meets the print resolution.

    The crops are embedded as acquired rather than resampled. An XZ reslice has 2 µm planes,
    far fewer rows than the 300 ppi the journal asks for, so each plane is repeated an
    integer number of times: the same blocks, no interpolation.
    """
    needed = spec.DPI_COLOR * side_mm / spec.MM_PER_INCH
    for axis in (0, 1):
        image = np.repeat(image, int(np.ceil(needed / image.shape[axis])), axis=axis)
    return image


@figure_panel("Paired XY/XZ segmentation examples, raw and denoised")
def examples(output_path: Path, *, figure_size: tuple[float, float], name: str) -> Path:
    manifest = table("example_manifest.csv")
    outlines = table("example_outlines.csv")
    contrast = table("example_contrast.csv")
    frames = list(manifest.t.unique())
    fig = plt.figure(figsize=figure_size)
    width, height = (v * spec.MM_PER_INCH for v in figure_size)
    _text_mm(
        fig, 7, 0.8,
        "Mitosis (T12–14) and late (T416) segmentation examples · XY slices with XZ reslices",
    )  # fmt: skip
    gutter, pair_gap, group_gap, title_band = 8.0, 1.0, 3.2, 8.6
    side = (width - gutter - len(frames) * pair_gap - (len(frames) - 1) * group_gap - 0.5) / (
        2 * len(frames)
    )
    side = min(side, (height - title_band - 1.0 - 0.5) / 2)
    for col, frame in enumerate(frames):
        for row, (source, row_label) in enumerate((("raw", "Raw"), ("dn", "Denoised"))):
            for k, plane in enumerate(("xy", "xz")):
                left = gutter + col * (2 * side + pair_gap + group_gap) + k * (side + pair_gap)
                ax = _axes_mm(fig, left, title_band + row * (side + 1.0), side, side)
                entry = manifest[
                    (manifest.input == source) & (manifest.t == frame) & (manifest.plane == plane)
                ].iloc[0]
                window = contrast[(contrast.input == source) & (contrast.t == frame)].iloc[0]
                ax.imshow(
                    _print_pixels(table(entry.csv, header=None).to_numpy(), side),
                    cmap="gray",
                    vmin=window.vmin,
                    vmax=window.vmax,
                    extent=(entry.x0, entry.x1, entry.y1, entry.y0),
                    aspect="equal",
                    interpolation="none",
                )
                drawn = outlines[
                    (outlines.input == source) & (outlines.t == frame) & (outlines.plane == plane)
                ]
                for (label, _), points in drawn.groupby(["label", "contour"]):
                    ax.plot(
                        points.x,
                        points.y,
                        linewidth=0.6,
                        color=OUTLINE_COLORS[int(label) % len(OUTLINE_COLORS)],
                    )
                ax.set(xticks=[], yticks=[], xlim=(entry.x0, entry.x1), ylim=(entry.y1, entry.y0))
                ax.set_anchor("N")  # a shorter reslice keeps its top edge and title in line
                ax.spines[:].set_visible(False)
                if row == 0:
                    ax.set_title(f"T{frame} · {plane.upper()}", fontweight="normal", color=INK)
                if plane == "xy" and col == 0:
                    ax.set_ylabel(row_label, labelpad=3)
                if plane == "xy" and col == len(frames) - 1 and row == 1:
                    ax.plot(
                        [entry.x1 - 14, entry.x1 - 4],
                        [entry.y1 - 4] * 2,
                        color=spec.SCALE_BAR_COLOR,
                        linewidth=spec.SCALE_BAR_LINEWIDTH_PT,
                        solid_capstyle="butt",
                    )
    return _finish(fig, output_path, name)


# --------------------------------------------------------------------------
# C: detection and CTC scores against the gold annotation
# --------------------------------------------------------------------------


@figure_panel("Detection F1 per frame; CTC metrics and detection scores against gold")
def detection_and_ctc(output_path: Path, *, figure_size: tuple[float, float], name: str) -> Path:
    per_frame = table("goldmask_per_frame.csv")
    ctc = table("gold_ctc.csv").set_index("arm")
    summary = table("goldmask_summary.csv").set_index("arm")
    first, last = GOLD_MASK_FRAMES
    fig = plt.figure(figsize=figure_size)
    _text_mm(
        fig, 7, 0.8,
        f"Detection and tracking against the gold annotation, T{first}–{last} · "
        "heatmap scores in %, darker = higher",
    )  # fmt: skip
    ax = _axes_mm(fig, 13, 9.5, 52, 17)
    below = []
    for arm in ARMS:
        frame = per_frame[per_frame.arm == arm].sort_values("t")
        mean = frame.f1.rolling(10, min_periods=1).mean()
        ax.plot(frame.t, mean, **_arm_style(arm))
        below += [(v, int(t)) for t, v in zip(frame.t, mean, strict=True) if v < DETECTION_FLOOR]
    ax.set(
        xlim=(first, last),
        ylim=(DETECTION_FLOOR, 1),
        xticks=[first, 50, 100, 150, 200, last],
        xlabel="Frame",
        ylabel="Detection F1",
    )
    _percent(ax, 0.05)
    _score_grid(ax)
    if below:
        value, frame = min(below)
        frames = [t for _, t in below]
        note = (
            f"T{frame} below 90% ({value:.0%})"
            if min(frames) == max(frames)
            else f"T{min(frames)}–{max(frames)} below 90%; lowest {value:.0%}"
        )
        ax.annotate(
            note,
            xy=(frame, DETECTION_FLOOR),
            xytext=(frame + 14, DETECTION_FLOOR + 0.008),
            ha="left",
            va="bottom",
            color=INK,
            arrowprops={"arrowstyle": "->", "linewidth": 0.5, "color": MUTED},
        )
    ax.set_title("Gold masks · 10-frame mean", loc="left", fontweight="normal", color=INK)

    ctc_columns = ["DET", "TRA", "LNK", "CT", "TF", "BC2", "CCA"]
    detection_columns = ["precision", "recall", "f1"]
    values = np.hstack(
        [
            ctc.loc[list(ARMS), ctc_columns].to_numpy(float),
            np.full((len(ARMS), 1), np.nan),
            summary.loc[list(ARMS), detection_columns].to_numpy(float),
        ]
    )
    ax = _axes_mm(fig, 88, 9.5, 81, 17)
    _heatmap(ax, values, "{:.1f}")
    labels = ["DET", "TRA", "LNK", "CT", "TF", "BC(2)", "CCA", "", "Prec.", "Recall", "F1"]
    ax.set_xticks(range(len(labels)), labels)
    ax.text(
        (len(ctc_columns) - 1) / 2, -0.62, "CTC metrics · gold lineage",
        ha="center", va="bottom", color=INK,
    )  # fmt: skip
    ax.text(
        values.shape[1] - 0.5, -0.62, "Detection · gold masks",
        ha="right", va="bottom", color=INK,
    )  # fmt: skip
    fig.legend(
        handles=_arm_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(ARMS),
        frameon=False,
        handlelength=2.6,
    )
    return _finish(fig, output_path, name)


# --------------------------------------------------------------------------
# D: divisions and founders
# --------------------------------------------------------------------------


def time_x(frame: float, end: int = LAST_FRAME) -> float:
    """Axis position of a frame: T1-T7 compressed into the first 12%, then linear."""
    if frame <= FIRST_TRACKED:
        return (float(frame) - 1) / (FIRST_TRACKED - 1) * EARLY_FRACTION
    return EARLY_FRACTION + (float(frame) - FIRST_TRACKED) / (end - FIRST_TRACKED) * (
        1 - EARLY_FRACTION
    )


def _time_axis(ax, end: int, labelled: tuple[int, ...]) -> None:
    hundreds = range(100, end + 1, 100)
    ax.set(xlim=(0, 1), xlabel="Frame")
    ax.set_xticks([time_x(t, end) for t in labelled], [str(t) for t in labelled])
    for frame in hundreds:
        ax.axvline(time_x(frame, end), color=GRID, linewidth=0.5, linestyle=":", zorder=-3)
    ax.axvspan(0, EARLY_FRACTION, color="#EEEEEE", linewidth=0, zorder=-2)


def _stacked(values, gap: float) -> np.ndarray:
    """Label heights at least ``gap`` apart, in the order of the values, kept below 1.05."""
    order = np.argsort(values)
    heights = np.array(values, float)[order]
    for k in range(1, len(heights)):
        heights[k] = max(heights[k], heights[k - 1] + gap)
    heights -= max(0, heights[-1] - 1.05)
    out = np.empty(len(heights))
    out[order] = heights
    return out


@figure_panel("Division F1 per window with false calls; founder accuracy")
def divisions_and_founders(
    output_path: Path, *, figure_size: tuple[float, float], name: str
) -> Path:
    windows = table("gold_division_windows.csv")
    end = GOLD_DIVISION_WINDOWS[-1][1]
    fig = plt.figure(figsize=figure_size)
    _text_mm(
        fig, 7, 0.8,
        "Division calling against the gold divisions; founder ancestry against the gold "
        "lineage and the reviewed T300 founders",
    )  # fmt: skip
    ax = _axes_mm(fig, 13, 10.5, 70, 19.5)
    ax.axvspan(
        time_x(HELD_OUT[0], end),
        time_x(HELD_OUT[1], end),
        color="#F3F4F6",
        linewidth=0,
        zorder=-2.5,
    )
    ax.text(
        time_x(HELD_OUT[1], end) - 0.01, 1.2, "held out from\nfine-tuning",
        ha="right", va="top", linespacing=0.95, color=INK,
    )  # fmt: skip
    for arm in ARMS:
        rows = windows[windows.arm == arm].sort_values("first")
        ax.plot(
            [time_x((r["first"] + r["last"]) / 2, end) for _, r in rows.iterrows()],
            rows.f1,
            marker="o",
            markersize=3,
            **_arm_style(arm),
        )
    for first, last in GOLD_DIVISION_WINDOWS:
        rows = windows[(windows["first"] == first) & (windows["last"] == last)]
        rows = rows.set_index("arm").loc[list(ARMS)]
        x = time_x((first + last) / 2, end)
        for arm, y in zip(ARMS, _stacked(rows.f1.to_numpy(), 0.16), strict=True):
            ax.plot([x, x + 0.028], [rows.loc[arm, "f1"], y], color=ARM_COLORS[arm], linewidth=0.5)
            ax.text(
                x + 0.033, y, f"{int(rows.loc[arm, 'fp'])}",
                color=ARM_COLORS[arm], ha="left", va="center", fontweight="bold",
                # a paper backing, so a count stays readable where a curve runs through it
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            )  # fmt: skip
    ax.set(ylim=(0, 1.22), ylabel="Division F1 (gold)")
    _time_axis(ax, end, (1, 7, 100, 200, 300, 400))
    _percent(ax, 0.25)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    _score_grid(ax)
    ax.set_title(
        "Window midpoints · numbers: false calls", loc="left", fontweight="normal", color=INK
    )

    gold = table("gold_founders.csv")
    reviewed = table("founder_reviewed.csv")
    reviewed = reviewed[reviewed.reference == "reviewed"].set_index("arm")
    values = np.array(
        [
            [
                *(
                    gold[(gold.arm == arm) & (gold.t == t)].fraction.iloc[0]
                    for t in GOLD_FOUNDER_FRAMES
                ),
                np.nan,
                reviewed.loc[arm, "fraction"],
            ]
            for arm in ARMS
        ]
    )
    ax = _axes_mm(fig, 108, 10.5, 61, 19.5)
    _heatmap(ax, values, "{:.1f}%")
    n_gold = gold[gold.arm == ARMS[0]].set_index("t").n_gold
    n_reviewed = int(reviewed.n_truth.iloc[0])
    labels = [f"T{t}\n{int(n_gold[t])}" for t in GOLD_FOUNDER_FRAMES]
    ax.set_xticks(range(values.shape[1]), [*labels, "", f"T300\n{n_reviewed}"])
    ax.set_xlabel("Frame · reference nuclei")
    for x0, x1, text in (
        (-0.5, len(GOLD_FOUNDER_FRAMES) - 0.5, "Founder accuracy · gold lineage"),
        (len(GOLD_FOUNDER_FRAMES) + 0.5, len(GOLD_FOUNDER_FRAMES) + 1.5, "Reviewed"),
    ):
        ax.text((x0 + x1) / 2, -0.62, text, ha="center", va="bottom", color=INK)
    return _finish(fig, output_path, name)


# --------------------------------------------------------------------------
# E: lineage trees
# --------------------------------------------------------------------------


@cache
def _tree_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    trees = pd.concat([table("trees.csv"), table("gold_trees_display.csv")], ignore_index=True)
    anchors = pd.concat(
        [table("founder_anchors.csv"), table("gold_founder_anchors.csv")], ignore_index=True
    )
    return trees, anchors


def _children(frame: pd.DataFrame) -> dict[int, list[int]]:
    kids: dict[int, list[int]] = {}
    for track, row in frame.iterrows():
        kids.setdefault(int(row.parent), []).append(int(track))
    return kids


@cache
def founder_order() -> tuple[int, ...]:
    """Founders in the order the curated T1-T7 topology places them."""
    trees, anchors = _tree_tables()
    truth = trees[trees.arm == "truth"].set_index("track")
    rows = anchors[anchors.arm == "truth"]
    founder_of = dict(zip(rows.arm_track.astype(int), rows.founder.astype(int), strict=True))
    kids = _children(truth)

    def descendants(track):
        if track in founder_of:
            return [founder_of[track]]
        groups = [g for g in (descendants(c) for c in kids.get(track, [])) if g]
        return [f for g in sorted(groups, key=min) for f in g]

    return tuple(descendants(int(table("progenitor_roots.csv").iloc[0].root)))


@cache
def family_bands() -> tuple[dict[int, tuple[float, float]], float]:
    """A common vertical band per founder family, sized by its largest tree in any arm."""
    trees, anchors = _tree_tables()
    sizes = dict.fromkeys(founder_order(), 1)
    for arm in ("gold", *ARMS):
        kids = _children(trees[trees.arm == arm].set_index("track"))

        def leaves(track, kids=kids):
            below = kids.get(track)
            return sum(leaves(c) for c in below) if below else 1

        for root in anchors[(anchors.arm == arm) & anchors.matched].itertuples():
            sizes[root.founder] = max(sizes[root.founder], leaves(int(root.arm_track)))
    bands, start = {}, 0.0
    for founder in founder_order():
        height = sizes[founder] + 6
        bands[founder] = (start, height)
        start += height + 5
    return bands, start


def lineage_tree(ax, arm: str, calls: pd.DataFrame | None = None, end: int = LAST_FRAME) -> None:
    """One arm's lineage from the T7 founders, on the shared time axis and family bands."""
    trees, anchors = _tree_tables()
    tracks = trees[(trees.arm == arm) & (trees["first"] <= end)].set_index("track")
    truth = trees[trees.arm == "truth"].set_index("track")
    matched = anchors[(anchors.arm == arm) & anchors.matched]
    roots = dict(zip(matched.founder.astype(int), matched.arm_track.astype(int), strict=True))
    bands, total = family_bands()
    positions = {f: bands[f][0] + bands[f][1] / 2 for f in founder_order()}
    kids: dict[int, list[int]] = {}
    for track, row in tracks.iterrows():
        if row.parent in tracks.index and track not in roots.values():
            kids.setdefault(int(row.parent), []).append(int(track))
    y: dict[int, float] = {}
    for founder in founder_order():
        if founder not in roots:
            continue
        local: dict[int, float] = {}
        leaves: list[int] = []

        def place(track, local=local, leaves=leaves):
            below = sorted(kids.get(track, []), key=lambda c: (tracks.loc[c, "first"], c))
            if below:
                local[track] = float(np.mean([place(c) for c in below]))
            else:
                local[track] = len(leaves)
                leaves.append(track)
            return local[track]

        place(roots[founder])
        start, height = bands[founder]
        for track, value in local.items():
            y[track] = start + 3 + (value + 0.5) / max(len(leaves), 1) * (height - 6)
        positions[founder] = y[roots[founder]]

    def tx(frame):
        return time_x(frame, end)

    for track, value in y.items():
        row = tracks.loc[track]
        stop, birth = min(end, int(row["last"])), max(FIRST_TRACKED, int(row["first"]))
        color = FOUNDER_COLORS.get(int(row.founder), UNASSIGNED)
        if stop < FIRST_TRACKED:
            continue
        ax.plot([tx(birth), tx(stop)], [value, value], color=color, linewidth=0.5)
        below = kids.get(track, [])
        if below:
            ax.plot(
                [tx(stop)] * 2,
                [min(y[c] for c in below), max(y[c] for c in below)],
                color=color,
                linewidth=0.5,
            )
            for child in below:
                ax.plot(
                    [tx(stop), tx(tracks.loc[child, "first"])],
                    [y[child]] * 2,
                    color=color,
                    linewidth=0.5,
                )
    # The curated T1-T7 topology, shared by every tree for alignment and never scored.
    truth_rows = anchors[anchors.arm == "truth"]
    founder_of = dict(
        zip(truth_rows.arm_track.astype(int), truth_rows.founder.astype(int), strict=True)
    )
    scaffold_kids: dict[int, set[int]] = {}
    scaffold_y = {track: positions[founder] for track, founder in founder_of.items()}
    for track in founder_of:
        while int(truth.loc[track, "parent"]) in truth.index:
            parent = int(truth.loc[track, "parent"])
            scaffold_kids.setdefault(parent, set()).add(track)
            track = parent

    def scaffold(track):
        if track not in scaffold_y:
            scaffold_y[track] = float(np.mean([scaffold(c) for c in scaffold_kids[track]]))
        return scaffold_y[track]

    root = int(table("progenitor_roots.csv").iloc[0].root)
    scaffold(root)
    ax.axvline(EARLY_FRACTION, color=MUTED, linewidth=0.5, linestyle=":")
    for track, value in scaffold_y.items():
        row = truth.loc[track]
        stop = min(FIRST_TRACKED, int(row["last"]))
        color = FOUNDER_COLORS.get(founder_of.get(track, 0), INK)
        ax.plot([tx(row["first"]), tx(stop)], [value, value], color=color, linewidth=0.8)
        below = list(scaffold_kids.get(track, []))
        if below:
            ax.plot(
                [tx(stop)] * 2,
                [min(scaffold_y[c] for c in below), max(scaffold_y[c] for c in below)],
                color=color,
                linewidth=0.7,
            )
            for child in below:
                ax.plot(
                    [tx(stop), tx(truth.loc[child, "first"])],
                    [scaffold_y[child]] * 2,
                    color=FOUNDER_COLORS.get(founder_of.get(child, 0), INK),
                    linewidth=0.7,
                )
    ax.plot(0, scaffold_y[root], "o", color=INK, markersize=2.4, clip_on=False)
    if calls is not None:
        for call in calls.itertuples():
            if call.mother not in y or call.mother not in tracks.index:
                continue
            x = tx(min(end, int(tracks.loc[call.mother, "last"])))
            if call.kind == "missed":
                ax.plot(
                    tx(min(end, int(call.birth))), y[call.mother], "x",
                    markersize=3, color=FALSE_CALL, markeredgewidth=0.7, zorder=6,
                )  # fmt: skip
            elif call.kind == "matched":
                ax.plot(
                    x, y[call.mother], "o",
                    markersize=2.6, markerfacecolor=INK, markeredgecolor=INK, zorder=5,
                )  # fmt: skip
            else:
                ax.plot(
                    x, y[call.mother], "o",
                    markersize=2.8, markerfacecolor="white", markeredgecolor=FALSE_CALL,
                    markeredgewidth=0.6, zorder=5,
                )  # fmt: skip
    ax.set(ylim=(total, -3), yticks=[])
    _time_axis(ax, end, (1, 7, 200, 400, 600))
    ax.spines["left"].set_visible(False)
    ax.set_title(
        "Gold lineage" if arm == "gold" else ARM_LABELS[arm],
        loc="left",
        fontweight="normal",
        color=INK,
    )
    if arm == "gold":
        ax.axvspan(time_x(GOLD_MASK_FRAMES[1], end), 1, color="#E6E6E6", linewidth=0, zorder=-2.5)


@figure_panel("Lineage trees: the gold lineage and each arm's own tracking")
def lineages(output_path: Path, *, figure_size: tuple[float, float], name: str) -> Path:
    calls = table("gold_division_calls.csv")
    fig = plt.figure(figsize=figure_size)
    width, height = (v * spec.MM_PER_INCH for v in figure_size)
    _text_mm(
        fig, 7, 0.8,
        "Full lineages · the gold lineage and each arm's own tracking · "
        "shared time axis and founder-family bands",
    )  # fmt: skip
    _text_mm(
        fig, 7, 4.3,
        "Grey: T1–7 context shared for display only; tracking links from T7, gold links "
        "from T12. Band height follows family size.",
    )  # fmt: skip
    arms = ("gold", *ARMS)
    left, right, gap, top, bottom = 3.0, 3.5, 5.5, 12.5, 16.5
    tree_width = (width - left - right - gap * (len(arms) - 1)) / len(arms)
    for index, arm in enumerate(arms):
        ax = _axes_mm(
            fig, left + index * (tree_width + gap), top, tree_width, height - top - bottom
        )
        lineage_tree(ax, arm, None if arm == "gold" else calls[calls.arm == arm])
    key = _axes_mm(fig, 0, height - 8.2, width, 8.2)
    key.set(xlim=(0, width), ylim=(8.2, 0))
    key.axis("off")
    key.plot([4.5], [2.0], "o", markersize=3, markerfacecolor=INK, markeredgecolor=INK)
    key.text(6.5, 2.0, "Division matching a gold division", va="center", color=INK)
    key.plot(
        [50], [2.0], "o",
        markersize=3.2, markerfacecolor="white", markeredgecolor=FALSE_CALL, markeredgewidth=0.6,
    )  # fmt: skip
    key.text(52, 2.0, "False division (no gold division)", va="center", color=INK)
    key.plot([95.5], [2.0], "x", markersize=3.4, color=FALSE_CALL, markeredgewidth=0.7)
    key.text(97.5, 2.0, "Gold division missed", va="center", color=INK)
    key.text(126, 2.0, "Scored T13–400 · colour: founder at T7", va="center", color=INK)
    key.add_patch(Rectangle((3.2, 4.7), 2.6, 2.4, color="#E6E6E6", linewidth=0))
    key.text(
        6.5, 5.9,
        f"Gold lineage after T{GOLD_MASK_FRAMES[1]}: BFS denoised tracking of the matched gold "
        "nuclei; not hand-corrected, a visual reference, not scored",
        va="center", color=INK,
    )  # fmt: skip
    return _finish(fig, output_path, name)


# --------------------------------------------------------------------------
# F: fragmentation, and G: resources
# --------------------------------------------------------------------------


@figure_panel("Cumulative orphan starts and short tracks by start window")
def fragmentation(output_path: Path, *, figure_size: tuple[float, float], name: str) -> Path:
    per_frame = table("stability.csv")
    short = table("stability_short_windows.csv")
    fig = plt.figure(figsize=figure_size)
    _text_mm(fig, 7, 0.8, f"Track fragmentation · T{FIRST_TRACKED}–{LAST_FRAME}")
    orphans = _axes_mm(fig, 13, 6.5, 33, 15.5)
    fraction = _axes_mm(fig, 61, 6.5, 33, 15.5)
    for arm in ARMS:
        frame = per_frame[per_frame.arm == arm]
        orphans.plot(frame.t, frame.cumulative_orphans, **_arm_style(arm))
        rows = short[short.arm == arm].sort_values("first")
        fraction.plot(
            (rows["first"] + rows["last"]) / 2,
            rows.short_fraction,
            marker="o",
            markersize=3,
            **_arm_style(arm),
        )
    ticks = [FIRST_TRACKED, 200, 400, LAST_FRAME]
    orphans.set(
        xlim=(FIRST_TRACKED, LAST_FRAME),
        xticks=ticks,
        ylim=(0, None),
        xlabel="Frame",
        ylabel="Cumulative\norphan starts",
    )
    orphans.yaxis.set_major_locator(MultipleLocator(50))
    _score_grid(orphans)
    fraction.set(
        xlim=(FIRST_TRACKED, LAST_FRAME),
        xticks=ticks,
        ylim=(0, 0.6),
        xlabel="Start frame (100-frame windows)",
        ylabel="Tracks lasting\n≤10 frames",
    )
    _percent(fraction, 0.2)
    _score_grid(fraction)
    return _finish(fig, output_path, name)


@figure_panel("Tracking time, peak RAM and GPU memory above idle")
def resources(output_path: Path, *, figure_size: tuple[float, float], name: str) -> Path:
    cost = table("cost.csv")
    cost = cost[cost.stage == "tracking"].set_index("arm")
    fig = plt.figure(figsize=figure_size)
    _text_mm(fig, 7, 0.8, "Tracking resources · full 600-frame timelapse")
    positions = np.arange(len(ARMS))
    for index, (column, scale, label) in enumerate(
        (
            ("wall_s", 60, "Tracking\ntime (min)"),
            ("peak_ram_gb", 1, "Peak RAM\n(GiB)"),
            ("gpu_gb", 1, "GPU memory\nabove idle (GiB)"),
        )
    ):
        ax = _axes_mm(fig, 17 + index * 19.5, 6.5, 14.5, 15.5)
        values = [cost.loc[arm, column] / scale for arm in ARMS]
        ax.barh(positions, values, height=0.72, color=[ARM_COLORS[arm] for arm in ARMS])
        for position, value in zip(positions, values, strict=True):
            ax.text(value, position, f" {value:.1f}", ha="left", va="center", color=INK)
        ax.set(ylim=(len(ARMS) - 0.5, -0.5), xlim=(0, max(values) * 1.75), xlabel=label)
        ax.set_yticks(positions, [ROW_LABELS[arm] for arm in ARMS] if index == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(2, integer=True))
    return _finish(fig, output_path, name)
