"""Render the matched four-stage Figure 4 with high irradiance on the left."""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from bfs_figures.library.visualize.ablation_overlays import caption, load_example, stage_panel
from bfs_figures.library.visualize.finetune_panels import unit_score_axis
from bfs_figures.library.visualize.segmentation_labels import irradiance_title
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import MODEL_COLORS
from bfs_figures.settings.panels import (
    FigurePanel,
    build_empty_panel,
    build_figure_from_panels,
    save_panel,
)
from bfs_figures.settings.style import use_crm_style

MODELS = ("cpsam", "cpdino")
STAGES = {
    "raw": ("Raw", "--"),
    "br": ("+ Black reference", ":"),
    "br_atten": ("+ Z attenuation", "-."),
    "restored": ("+ Denoising", "-"),
}
POWERS = {2: (1820, 224), 3: (1120, 140)}
# Empty predictions that were diagnosed and are scored as AP 0 (an empty mask matches no
# reference nucleus). Every empty prediction must be listed here, and a listed case that is
# present in the data must be empty.
DIAGNOSED_EMPTY_PREDICTIONS = {
    (2, "F2-L-S01", "cpsam", "raw"): (
        "Fine-tuned CPSAM finds no nuclei in this low-irradiance raw stack: PyTorch FP32 "
        "and the BFS #864 TensorRT engine both return 0 objects from the published network "
        "input. The 24 objects in the originally published mask came from an FP16 overflow "
        "in the TensorRT 10 engine."
    ),
}


def check_coverage(summary, allow_incomplete=False):
    assert not summary.duplicated(["figure", "stack", "model", "input"]).any()
    counts = summary.groupby(["figure", "power", "model", "input"]).size()
    expected = set(itertools.product([2, 3], ["high", "low"], MODELS, STAGES))
    complete = len(summary) == 800 and set(counts.index) == expected and counts.eq(25).all()
    for _, cohort in summary.groupby(["figure", "power"]):
        scene_sets = [set(group["stack"]) for _, group in cohort.groupby(["model", "input"])]
        if scene_sets and any(value != scene_sets[0] for value in scene_sets):
            complete = False
    if not allow_incomplete:
        assert complete, "Figure 4 requires all 800 cases and 25 scenes per comparison"
        keys = {(int(r.figure), r.stack, r.model, r.input) for r in summary.itertuples()}
        empty = {
            (int(r.figure), r.stack, r.model, r.input)
            for r in summary[summary.n_prediction_scored.eq(0)].itertuples()
        }
        undiagnosed = empty - set(DIAGNOSED_EMPTY_PREDICTIONS)
        assert not undiagnosed, f"Empty masks require diagnosis: {sorted(undiagnosed)}"
        stale = (set(DIAGNOSED_EMPTY_PREDICTIONS) & keys) - empty
        assert not stale, f"Diagnosed empty predictions are no longer empty: {sorted(stale)}"
    return bool(complete)


def ap_panel(out, data, figure, power, *, height=42):
    mm = spec.mm_to_in
    fig, ax = plt.subplots(figsize=(mm(84), mm(height)))
    d = data[(data.figure == figure) & (data.power == power)]
    for model in MODELS:
        for stage, (_, style) in STAGES.items():
            g = (
                d[(d.model == model) & (d.input == stage)]
                .groupby("iou_threshold")
                .ap.agg(["mean", "sem"])
            )
            ax.plot(g.index, g["mean"], color=MODEL_COLORS[model], linestyle=style, lw=1)
            ax.fill_between(
                g.index,
                (g["mean"] - g["sem"]).clip(0, 1),
                (g["mean"] + g["sem"]).clip(0, 1),
                color=MODEL_COLORS[model],
                alpha=0.07,
                linewidth=0,
            )
    unit_score_axis(ax, grid_step=0.1)
    ax.set_xlim(0.5, 0.95)
    ax.set_xticks(np.arange(0.5, 1, 0.1))
    ax.axhline(0.743, color=".6", ls=":", lw=0.65, zorder=0)
    ax.set_xlabel("IoU threshold")
    ax.set_ylabel("AP" if power == "high" else "")
    label = "H2B nuclei" if figure == 2 else "CAAX cells"
    value = POWERS[figure][power == "low"]
    ax.set_title(label + " · " + irradiance_title(power, value), fontsize=7)
    fig.tight_layout(pad=0.6)
    path = save_panel(fig, out, f"ap_{figure}_{power}")
    plt.close(fig)
    return path


def depth_panel(out, data, metric, *, height=74):
    mm = spec.mm_to_in
    fig, axes = plt.subplots(2, 2, figsize=(mm(84), mm(height)))
    volume = metric == "volume_ratio_mean_pct"
    selected = data[data.n_detected >= 30] if volume else data[data.n_reference >= 30]
    top = max(120, 10 * np.ceil(selected[metric].max() / 10)) if volume else 100
    for row, figure in enumerate([2, 3]):
        full = selected[selected.figure == figure]
        xmax = max(10, 10 * np.ceil(full.z_bin_um.max() / 10))
        for col, power in enumerate(["high", "low"]):
            ax = axes[row, col]
            for model in MODELS:
                for stage, (_, style) in STAGES.items():
                    d = full[
                        (full.power == power) & (full.model == model) & (full.input == stage)
                    ].sort_values("z_bin_um")
                    ax.plot(d.z_bin_um, d[metric], color=MODEL_COLORS[model], ls=style, lw=0.85)
            label = "Nuclei" if figure == 2 else "Cells"
            ax.set_title(
                irradiance_title(power, POWERS[figure][col]).replace(": ", "\n"),
                fontsize=spec.FONTSIZE_MIN,
            )
            ax.set_xlim(0, xmax)
            ax.set_xticks(np.arange(0, xmax + 1, 20))
            ax.set_ylim(0, top)
            ax.set_yticks(np.arange(0, top + 1, 20))
            ax.set_yticks(np.arange(0, top + 1, 10), minor=True)
            ax.grid(axis="y", which="both", ls="--", lw=0.5, color=".85")
            ax.spines[["top", "right"]].set_visible(False)
            if volume:
                ax.axhline(100, color=".45", ls=":", lw=0.6)
            if col == 0:
                ax.set_ylabel(label + ("\nPred./ref. volume (%)" if volume else "\nMissed (%)"))
            if row == 1:
                ax.set_xlabel("Depth (µm)")
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.35)
    path = save_panel(fig, out, metric)
    plt.close(fig)
    return path


def strip(out, name, lines, height=8):
    fig = plt.figure(figsize=(spec.mm_to_in(168), spec.mm_to_in(height)))
    for y, line in zip(np.linspace(0.75, 0.25, len(lines)), lines, strict=True):
        fig.text(0.5, y, line, ha="center", va="center", fontsize=spec.FONTSIZE_MIN)
    result = save_panel(fig, out, name)
    plt.close(fig)
    return result


def render_tables(
    summary,
    ap,
    depth,
    out,
    *,
    flags=None,
    allow_incomplete=False,
    stem="figure_4",
    object_examples=False,
):
    use_crm_style()
    complete = check_coverage(summary, allow_incomplete)
    out.mkdir(parents=True, exist_ok=True)
    panels = out / "panels"
    paths = {}
    for letter, figure, power in [
        ("A", 2, "high"),
        ("B", 2, "low"),
        ("C", 3, "high"),
        ("D", 3, "low"),
    ]:
        paths[letter] = ap_panel(panels, ap, figure, power, height=34 if object_examples else 42)
    paths["E"] = depth_panel(
        panels, depth, "reference_missed_pct", height=60 if object_examples else 74
    )
    paths["F"] = depth_panel(
        panels, depth, "volume_ratio_mean_pct", height=60 if object_examples else 74
    )
    header = strip(
        panels,
        "header",
        [
            (
                "Fixed restored fine-tuned cpdino reference; fine-tuned CPSAM and "
                "cpdino evaluated at every stage."
            ),
            "25 scenes per model, stage and irradiance; shaded bands: SEM."
            if complete
            else (
                f"INCOMPLETE REVIEW: {len(summary) - 400}/400 intermediate cases "
                "scored; 400 endpoints reused."
            ),
        ],
    )
    fig = plt.figure(figsize=(spec.mm_to_in(168), spec.mm_to_in(11)))
    handles = [Line2D([], [], color=MODEL_COLORS[m], lw=1.4, label=m) for m in MODELS]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.05),
    )
    handles = [
        Line2D([], [], color=".2", ls=style, lw=1.2, label=label)
        for label, style in STAGES.values()
    ]
    # A dash-dot period is longer than the default handle, which then shows one dash and
    # reads as the solid line beside it; this length holds two full periods.
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        handlelength=4.2,
        bbox_to_anchor=(0.5, -0.05),
    )
    shared = save_panel(fig, panels, "shared_legend")
    plt.close(fig)
    for letter, figure in [("G", 2), ("H", 3)]:
        if not complete or (flags and flags[letter]["placeholder"]):
            paths[letter] = build_empty_panel(
                panels,
                "placeholder_" + letter,
                "Four-stage native overlays",
                (spec.mm_to_in(168), spec.mm_to_in(39)),
            )
        else:
            views, info = load_example(figure, "low", summary)
            paths[letter] = stage_panel(
                panels, views, info, "panel_" + letter.lower(), dense=object_examples
            )
    footer = caption(panels, object_examples=object_examples)
    if flags:
        for letter, flag in flags.items():
            if flag["placeholder"]:
                w, h = (84, 42) if letter in "ABCD" else ((84, 74) if letter in "EF" else (168, 39))
                paths[letter] = build_empty_panel(
                    panels,
                    "placeholder_" + letter,
                    "Panel " + letter,
                    (spec.mm_to_in(w), spec.mm_to_in(h)),
                )
    if object_examples:
        from bfs_figures.library.visualize.ablation_object_examples import load_cases, panel

        cases = load_cases()
        for letter, key in [("I", "nuclear_recovery"), ("J", "cell_excess")]:
            arrays, info = cases[key]
            paths[letter] = panel(panels, arrays, info, compact=True)
    files = build_figure_from_panels(
        [
            FigurePanel(None, header, 2, 0),
            FigurePanel("A", paths["A"], 2, 8),
            FigurePanel("B", paths["B"], 88, 8),
            FigurePanel("C", paths["C"], 2, 44 if object_examples else 52),
            FigurePanel("D", paths["D"], 88, 44 if object_examples else 52),
            FigurePanel(None, shared, 2, 80 if object_examples else 96),
            FigurePanel("E", paths["E"], 2, 94 if object_examples else 110),
            FigurePanel("F", paths["F"], 88, 94 if object_examples else 110),
            FigurePanel("G", paths["G"], 2, 157 if object_examples else 187),
            FigurePanel("H", paths["H"], 2, 193 if object_examples else 228),
            *(
                [FigurePanel("I", paths["I"], 2, 229), FigurePanel("J", paths["J"], 88, 229)]
                if object_examples
                else []
            ),
            FigurePanel(None, footer, 2, 269),
        ],
        out / stem,
        width="full",
        height_mm=279,
    )
    return files
