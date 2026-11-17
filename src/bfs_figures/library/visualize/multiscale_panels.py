"""Panels for the multi-scale figure.

Everything here comes from one specimen and one timepoint of the lattice
acquisition, which is the point: the same restored volume feeds instance
segmentation at the nuclear scale and semantic segmentation at the subcellular
scale, and both feed the same measurement layer that then runs over 300
timepoints. Showing three different specimens would make the same claim far less
well.

The image panels display maximum-intensity projections. Volume renderings look
better and say less; a projection can be checked against the mask drawn on top of
it, which is what a reader needs to judge a segmentation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.finetune_panels import _tidy
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import CHANNEL_COLORS, INK, MODEL_COLORS, MUTED, assert_crm_safe
from bfs_figures.settings.panels import figure_panel, save_panel, scale_bar

VOXEL_XY_UM = 0.1625
"""Lateral voxel size, from the acquisition's own processing_parameters.csv.

Read from the February lattice run's `configs/processing_parameters.csv`
(`voxel_xy_um`), not assumed. The z step is 0.5 um, giving an anisotropy ratio of
3.077 recorded in the same file. A guessed value here silently mis-scales every
scale bar in the figure, which is exactly what happened before this was checked.
"""

DISPLAY_UM_PER_PX = VOXEL_XY_UM * 2

# Order matters: this is the cell cycle, and a stacked plot that scrambles it
# is unreadable. "uncertain" is kept rather than dropped.
PHASE_ORDER = (
    "interphase",
    "prophase",
    "prometaphase",
    "metaphase",
    "anaphase",
    "telophase",
    "uncertain",
)
PHASE_COLORS = {
    "interphase": "#C7D6E5",
    "prophase": "#8AB0D0",
    "prometaphase": "#4A87BA",
    "metaphase": "#1F6FB4",
    "anaphase": "#12456E",
    "telophase": "#E69F00",
    "uncertain": "#DCE0E5",
}


def _load_views(name: str) -> dict[str, np.ndarray]:
    path = DATA_DIR / "multiscale" / f"{name}.npz"
    if not path.exists():
        raise SystemExit(
            f"{path.name} is missing. Regenerate it with `bfs-figures extract-multiscale`."
        )
    record_read(path)
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def _label_cmap(n_labels: int, seed: int = 7) -> ListedColormap:
    """A randomised colour table for instance labels, with 0 transparent.

    Instance labels are arbitrary integers, so a sequential colormap would imply
    an ordering that does not exist. Randomising makes neighbouring objects
    distinguishable, which is the only thing the colour has to do.
    """
    rng = np.random.default_rng(seed)
    palette = ["#1F6FB4", "#E69F00", "#7356A6", "#0E7C7B", "#C86A22", "#A5A7B5"]
    assert_crm_safe(palette)
    rgba = np.array([plt.matplotlib.colors.to_rgba(c) for c in palette])
    colors = rgba[rng.integers(0, len(rgba), size=n_labels + 1)].copy()
    colors[:, 3] = 0.62
    colors[0] = (0, 0, 0, 0)
    return ListedColormap(colors)


def _show_projection(ax, intensity: np.ndarray) -> None:
    ax.imshow(intensity, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()


@figure_panel("Nuclear instance segmentation on the restored volume")
def nuclei_instances(
    output_path: Path,
    *,
    figure_size: tuple[float, float],
    name: str = "nuclei_instances",
) -> Path:
    """Cellpose 4 instance masks over the intensity projection."""
    intensity = _load_views("intensity_views")["xy"]
    labels = _load_views("nuclei_views")["xy"]
    metadata = read_csv("multiscale/view_metadata.csv").iloc[0]

    fig, ax = plt.subplots(figsize=figure_size)
    _show_projection(ax, intensity)
    ax.imshow(labels, cmap=_label_cmap(int(labels.max())), interpolation="nearest")
    scale_bar(ax, 20.0, DISPLAY_UM_PER_PX, label=True)
    ax.set_title(
        f"Nuclei, Cellpose 4 instances  (n = {int(metadata['n_nuclei'])})",
        color=INK,
        fontsize=spec.FONTSIZE_BASE,
    )
    fig.tight_layout(pad=0.2)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Semantic subcellular structure segmentation on the same volume")
def structure_semantic(
    output_path: Path,
    *,
    figure_size: tuple[float, float],
    name: str = "structure_semantic",
) -> Path:
    """MegaSeg semantic mask over the same projection, same timepoint."""
    intensity = _load_views("intensity_views")["xy"]
    structure = _load_views("structure_views")["xy"]
    metadata = read_csv("multiscale/view_metadata.csv").iloc[0]

    overlay = np.zeros((*structure.shape, 4), dtype=float)
    rgba = plt.matplotlib.colors.to_rgba(CHANNEL_COLORS["C0"])
    overlay[structure > 0] = (*rgba[:3], 0.48)

    fig, ax = plt.subplots(figsize=figure_size)
    _show_projection(ax, intensity)
    ax.imshow(overlay, interpolation="nearest")
    scale_bar(ax, 20.0, DISPLAY_UM_PER_PX, label=True)
    ax.set_title(
        f"Structure, MegaSeg semantic mask  "
        f"({metadata['structure_volume_fraction']:.1%} of volume)",
        color=INK,
        fontsize=spec.FONTSIZE_BASE,
    )
    fig.tight_layout(pad=0.2)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Colony census across the full 25-hour acquisition")
def colony_census(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "colony_census",
) -> Path:
    """Object count and per-frame churn over 300 timepoints.

    The count is the measurement; the churn beneath it is the honesty check. A
    count that triples while objects appear and disappear at a steady low rate is
    growth, whereas a count that rises alongside rising churn would mean the
    segmentation was fragmenting rather than the colony dividing.
    """
    fig, (ax, ax_churn) = plt.subplots(
        2,
        1,
        figsize=figure_size,
        sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.12},
    )

    ax.plot(frame["hours"], frame["total_objects"], color=MODEL_COLORS["cpsam"], linewidth=1.1)
    ax.set_ylabel("Detected nuclei (count)")
    ax.set_ylim(0, None)
    first, last = int(frame["total_objects"].iloc[0]), int(frame["total_objects"].iloc[-1])
    ax.set_title(
        f"{first} → {last} nuclei over {frame['hours'].max():.0f} h  "
        f"({last / first:.1f}×, 5 min interval)",
        color=INK,
        fontsize=spec.FONTSIZE_BASE,
    )
    _tidy(ax)

    # The first frame "gains" every object in the colony, which is an artefact of
    # the census starting rather than a tracking event; including it compresses
    # the rest of the series into the axis floor.
    churn = frame.iloc[1:]
    for column, label, color in (
        ("new_object_count", "gained", MODEL_COLORS["cpdino"]),
        ("lost_object_count", "lost", MODEL_COLORS["cpsam_v2"]),
    ):
        ax_churn.plot(churn["hours"], churn[column], color=color, linewidth=0.6, label=label)
    ax_churn.set_ylabel("Objects / frame")
    ax_churn.set_xlabel("Time (h)")
    ax_churn.set_ylim(0, None)
    ax_churn.legend(loc="upper left", fontsize=spec.FONTSIZE_LEGEND, ncols=2)
    _tidy(ax_churn)

    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Predicted cell-cycle phase composition over the acquisition")
def phenotype_composition(
    output_path: Path,
    frame: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str = "phenotype_composition",
    smooth_frames: int = 9,
) -> Path:
    """Mitotic share over time, with interphase and unassigned separated out.

    Interphase is ~91% of objects at every timepoint, so plotting all phases on
    one axis would compress the mitotic ones into the baseline. The mitotic
    phases are therefore drawn on their own axis, and the interphase and
    unassigned shares are reported as a band above them.
    """
    wide = (
        frame.pivot_table(index="hours", columns="predicted_class", values="share", fill_value=0.0)
        .reindex(columns=[p for p in PHASE_ORDER if p in frame["predicted_class"].values])
        .sort_index()
    )
    mitotic = [c for c in wide.columns if c not in ("interphase", "uncertain")]
    smoothed = wide.rolling(smooth_frames, center=True, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=figure_size)
    ax.stackplot(
        smoothed.index,
        *[smoothed[c] for c in mitotic],
        labels=mitotic,
        colors=[PHASE_COLORS[c] for c in mitotic],
        linewidth=0,
    )
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Predicted fraction of nuclei")
    ax.set_ylim(0, float(smoothed[mitotic].sum(axis=1).max()) * 1.35)
    ax.legend(
        loc="upper left",
        fontsize=spec.FONTSIZE_LEGEND,
        ncols=3,
        columnspacing=0.8,
        handlelength=1.0,
    )
    interphase = wide["interphase"].mean() if "interphase" in wide else float("nan")
    uncertain = wide["uncertain"].mean() if "uncertain" in wide else 0.0
    ax.set_title(
        f"Mitotic phases  (interphase {interphase:.0%}, unassigned {uncertain:.0%}, not shown)",
        color=INK,
        fontsize=spec.FONTSIZE_BASE,
    )
    ax.text(
        0.99,
        0.80,
        f"{smooth_frames}-frame rolling mean",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.0,
        color=MUTED,
    )
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
