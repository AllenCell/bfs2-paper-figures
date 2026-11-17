"""Panels for per-stage mitotic classifiers trained on gold annotations (plate 8816).

Every stage is measured through masks from the denoised segmentation, so mask-derived features
(size, shape, position, edge intensity) leak denoised information into the raw stages. The
panels contrast all features with intensity and texture only, and plot the mitotic miss rate
against z depth, which a pooled AUROC hides.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import INK, MUTED, STAGE_COLORS
from bfs_figures.settings.panels import figure_panel, save_panel

VARIANTS = ("Raw", "+ BR", "+ Z-atten.", "+ Denoise")
COLOR = dict(zip(VARIANTS, STAGE_COLORS.values(), strict=True))
FAMILY_COLOR = {"mask": "#B5B5B5", "intensity": "#E69F00", "texture": "#12456E"}


def _fmt_p(p: float) -> str:
    """p value with at least two significant figures, scientific below 1e-4."""
    return f"{p:.1e}" if p < 1e-4 else f"{p:#.2g}"


def _stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _tidy(ax) -> None:
    ax.tick_params(length=2.0, labelsize=spec.FONTSIZE_TICK)
    ax.spines[["top", "right"]].set_visible(False)


def _bin_centre(label: str) -> float:
    lo, hi = label.split("-")
    return (float(lo) + float(hi)) / 2


@figure_panel("AUROC by stage, all features versus intensity and texture only")
def auroc_by_stage(
    output_path: Path, scores: pd.DataFrame, *, figure_size: tuple[float, float], name: str
) -> Path:
    s = scores[scores["metric"] == "auroc"].set_index(["variant", "feature_set"])
    fig, ax = plt.subplots(figsize=figure_size)
    x = np.arange(len(VARIANTS))
    for fs, dodge, fill in (("all", -0.15, True), ("filtered", 0.15, False)):
        r = s.xs(fs, level="feature_set").loc[list(VARIANTS)]
        for xi, (v, row) in zip(x + dodge, r.iterrows(), strict=True):
            ax.errorbar(
                xi,
                row["value"],
                yerr=[[row["value"] - row["ci_low"]], [row["ci_high"] - row["value"]]],
                fmt="o",
                ms=4.5,
                lw=0.8,
                color=COLOR[v],
                mfc=COLOR[v] if fill else "white",
            )
    ax.plot([], [], "o", color=INK, label="All features")
    ax.plot([], [], "o", color=INK, mfc="white", label="Intensity + texture")
    ax.set_xticks(x)
    ax.set_xticklabels(VARIANTS, rotation=30, ha="right")
    ax.set_ylabel("Mitotic AUROC")
    ax.set_title("Shape features mask the gap", color=INK)
    ax.legend(
        frameon=False, fontsize=spec.FONTSIZE_LEGEND, loc="center left", bbox_to_anchor=(0.0, 0.55)
    )
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Mitotic miss rate versus z depth")
def miss_rate_vs_z(
    output_path: Path,
    depth: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str,
    metric: str = "fnr",
) -> Path:
    fig, ax = plt.subplots(figsize=figure_size)
    for v in VARIANTS:
        r = depth[depth["variant"] == v].sort_values("z_median_um")
        key = v in ("Raw", "+ Denoise")
        color = "#E69F00" if v == "Raw" else COLOR[v]
        ax.plot(
            r["z_median_um"],
            r[metric],
            "-o",
            ms=4 if key else 2.5,
            lw=2.2 if key else 0.8,
            color=color,
            alpha=1 if key else 0.45,
            label=v,
            zorder=3 if key else 2,
        )
        if metric == "fnr" and key:
            ax.fill_between(
                r["z_median_um"], r["fnr_lo"], r["fnr_hi"], color=color, alpha=0.15, lw=0
            )
        if metric in ("auroc", "pauc") and key:
            ax.fill_between(
                r["z_median_um"],
                r[f"{metric}_lo"],
                r[f"{metric}_hi"],
                color=color,
                alpha=0.15,
                lw=0,
            )
        if metric == "fpr" and key:
            bounds = [
                _wilson(k, n) for k, n in zip(r["n_false_pos"], r["n_nonmitotic"], strict=True)
            ]
            ax.fill_between(
                r["z_median_um"],
                [b[0] for b in bounds],
                [b[1] for b in bounds],
                color=color,
                alpha=0.15,
                lw=0,
            )
    ax.set_xlabel("z centroid (µm; last bin pools ≥80 µm)")
    ax.set_xticks(np.arange(10, 100, 10))
    ax.set_xlim(8, 92)
    if metric == "auroc":
        ax.set_ylabel("Mitotic AUROC within depth bin")
        ax.set_title("Separation holds with depth", color=INK)
    elif metric == "pauc":
        ax.set_ylabel("Partial AUROC, FPR ≤ 2%")
        bottom = np.floor(min(depth["pauc"].min(), depth["pauc_lo"].min(), 0.5) * 10) / 10
        ax.set_ylim(bottom, 1.02)
        ax.axhline(0.5, color=MUTED, lw=0.5, ls=":")
        ax.set_title("Low-false-positive separation by depth", color=INK)
    elif metric == "fnr":
        # the full wording of panel E runs into the panel letter on this shorter axis
        ax.set_ylabel("Mitotic missed at 2% FP")
        top = np.ceil(max(depth["fnr"].max(), depth["fnr_hi"].max()) * 10) / 10
        ax.set_ylim(0, top)
        ax.set_yticks(np.round(np.arange(0, top + 1e-9, 0.1), 1))
        ax.set_title("Misses by depth", color=INK)
        ax.legend(
            frameon=False,
            fontsize=spec.FONTSIZE_LEGEND,
            loc="upper center",
            ncols=4,
            bbox_to_anchor=(0.45, -0.3),
            handlelength=1.0,
            columnspacing=0.6,
            handletextpad=0.3,
        )
    else:
        ax.set_ylabel("Non-mitotic called mitotic")
        ax.set_ylim(bottom=0)
        ax.set_title("False calls fall with denoising", color=INK)
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Feature-family importance by stage")
def family_importance(
    output_path: Path, importance: pd.DataFrame, *, figure_size: tuple[float, float], name: str
) -> Path:
    """Share of random-forest importance per feature family, 95% interval over bootstrap refits."""
    imp = importance[importance["feature_set"] == "all"]
    fig, ax = plt.subplots(figsize=figure_size)
    y = np.arange(len(VARIANTS))[::-1].astype(float)
    for fam, color in FAMILY_COLOR.items():
        yy, val, lo, hi = [], [], [], []
        for yi, v in zip(y, VARIANTS, strict=True):
            r = imp[
                (imp["variant"] == v) & (imp["family"].replace({"mask-derived": "mask"}) == fam)
            ]
            if r.empty:
                continue
            yy.append(yi)
            val.append(r["importance"].iloc[0])
            lo.append(r["importance"].iloc[0] - r["ci_low"].iloc[0])
            hi.append(r["ci_high"].iloc[0] - r["importance"].iloc[0])
        ax.errorbar(val, yy, xerr=[lo, hi], fmt="o", ms=4, lw=0.9, color=color, label=fam)
    ax.set_yticks(y)
    ax.set_yticklabels(VARIANTS)
    ax.set_xlim(0, 0.9)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xticklabels(["0", "25", "50", "75"])
    ax.set_xlabel("Share of importance (%)")
    ax.set_title("All-feature model", color=INK)
    ax.legend(
        frameon=False,
        fontsize=spec.FONTSIZE_LEGEND,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.3),
        handletextpad=0.2,
        columnspacing=0.6,
    )
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Pooled miss rate hides the depth effect")
def pooled_versus_depth(
    output_path: Path,
    depth: pd.DataFrame,
    tests: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str,
    y_max: float = 0.4,
) -> Path:
    """Miss rate pooled and in 20 um depth bands, Wilson 95% intervals, paired tests vs + Denoise.

    Bars, intervals and p values all come from ``tests`` (test_mitotic_miss_rate.py), so they
    describe the same objects at the same matched false-positive threshold. ``depth`` is unused
    and kept for a uniform panel signature.
    """
    strata = list(dict.fromkeys(tests["stratum"]))
    fig, ax = plt.subplots(figsize=figure_size)
    width = 0.2
    xpos, top = {}, 0.0
    for g, stratum in enumerate(strata):
        t = tests[tests["stratum"] == stratum].set_index("variant")
        n = int(t["n_mitotic"].iloc[0])
        rates = {v: t.loc[v, "miss_rate"] for v in VARIANTS if v in t.index}
        rates["+ Denoise"] = t["denoise_miss_rate"].iloc[0]
        for k, v in enumerate(VARIANTS):
            rate = rates[v]
            lo, hi = _wilson(round(rate * n), n)
            x = g + (k - 1.5) * width
            xpos[(g, v)] = x
            top = max(top, hi)
            ax.bar(x, rate, width, color=COLOR[v], label=v if g == 0 else None)
            ax.errorbar(
                x,
                rate,
                yerr=[[rate - lo], [hi - rate]],
                color=INK,
                lw=0.6,
                capsize=1.2,
                capthick=0.6,
            )
    # The axis tops out at y_max unless an interval would be cut off; brackets sit above it.
    data_top = max(y_max, np.ceil(top * 10) / 10)
    ax.set_xticks(np.arange(len(strata)))
    n_by = {st: int(tests[tests["stratum"] == st]["n_mitotic"].iloc[0]) for st in strata}
    ax.set_xticklabels([f"{st.replace(' um', ' µm')}\nn={n_by[st]}" for st in strata])
    ax.set_ylabel("Mitotic missed at 2% false positives")
    ax.set_ylim(0, data_top)
    ax.set_yticks(np.round(np.arange(0, data_top + 1e-9, 0.1), 1))
    ax.set_title("Misses by depth band", color=INK)
    ax.legend(
        frameon=False,
        fontsize=spec.FONTSIZE_LEGEND,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
    )
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    # Each label has to clear the bracket above it, so the bracket pitch is set in points from the
    # label's height and converted to data units on the axis as laid out. A fraction of the data
    # range left the labels taller than the pitch, each one running into the next bracket up.
    axes_pt = ax.get_position().height * fig.get_figheight() * 72
    pitch_pt = 1.8 * spec.FONTSIZE_MIN
    headroom = 3.3  # in pitches: first bracket at 0.4, two more above it, then the top label
    step = data_top * pitch_pt / (axes_pt - headroom * pitch_pt)
    for g, stratum in enumerate(strata):
        t = tests[tests["stratum"] == stratum].set_index("variant")
        for level, v in enumerate(("+ Z-atten.", "+ BR", "Raw")):
            y = data_top + step * (0.4 + level)
            x0, x1 = xpos[(g, v)], xpos[(g, "+ Denoise")]
            ax.plot([x0, x0, x1, x1], [y - 0.15 * step, y, y, y - 0.15 * step], color=INK, lw=0.5)
            ph = t.loc[v, "p_holm"]
            ax.text(
                (x0 + x1) / 2,
                y + 0.05 * step,
                f"{_stars(ph)} p={_fmt_p(ph)}",
                ha="center",
                va="bottom",
                fontsize=spec.FONTSIZE_MIN,
                color=INK,
            )
    ax.set_ylim(0, data_top + step * headroom)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Learning curve on held-out scenes")
def learning_curve(
    output_path: Path,
    curve: pd.DataFrame,
    *,
    figure_size: tuple[float, float],
    name: str,
    metric: str = "auroc",
) -> Path:
    """Held-out score against training-set size, Raw and + Denoise, default and constrained."""
    col, se = ("auroc_test", "auroc_test_se") if metric == "auroc" else ("tpr_test", "tpr_test_se")
    fig, ax = plt.subplots(figsize=figure_size)
    colors = {"Raw": "#E69F00", "+ Denoise": COLOR["+ Denoise"]}
    for v, color in colors.items():
        for model, ls in (("default", "-"), ("constrained", "--")):
            r = curve[(curve["variant"] == v) & (curve["model"] == model) & ~curve["shuffled"]]
            r = r.sort_values("n_mitotic_train")
            ax.plot(
                r["n_mitotic_train"],
                r[col],
                ls,
                marker="o",
                ms=3,
                lw=1.5,
                color=color,
                label=f"{v}, {model}",
            )
            if model == "default":
                half = 1.96 * r[se]
                ax.fill_between(
                    r["n_mitotic_train"],
                    r[col] - half,
                    r[col] + half,
                    color=color,
                    alpha=0.15,
                    lw=0,
                )
    ax.set_xlabel("Mitotic training objects")
    if metric == "auroc":
        ax.set_ylabel("Held-out mitotic AUROC")
        shown = curve[~curve["shuffled"]]
        low = (shown["auroc_test"] - 1.96 * shown["auroc_test_se"]).min()
        ax.set_ylim(np.floor(low * 100) / 100, 1.0)
        sh = curve[curve["shuffled"]].set_index("variant")["auroc_test"]
        ax.text(
            0.97,
            0.06,
            f"Shuffled labels: Raw {sh['Raw']:.2f}, + Denoise {sh['+ Denoise']:.2f}",
            transform=ax.transAxes,
            ha="right",
            fontsize=spec.FONTSIZE_MIN,
            color=MUTED,
        )
        ax.set_title("Held-out AUROC still rising", color=INK)
    else:
        ax.set_ylabel("Held-out mitotic recall at 2% FP")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Recall at matched false positives", color=INK)
        ax.legend(frameon=False, fontsize=spec.FONTSIZE_LEGEND, loc="lower right")
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Per-phase recall in the shallow and deep halves")
def phase_recall_by_depth(
    output_path: Path, tests: pd.DataFrame, *, figure_size: tuple[float, float], name: str
) -> Path:
    """Exact-phase recall per phase and depth half, Wilson 95%, paired tests Raw vs Denoise."""
    phases = list(dict.fromkeys(tests["phase"]))
    halves = list(dict.fromkeys(tests["half"]))
    colors = {"raw": "#E69F00", "denoise": COLOR["+ Denoise"]}
    names = {"raw": "Raw", "denoise": "+ Denoise"}
    fig, ax = plt.subplots(figsize=figure_size)
    for i, ph in enumerate(phases):
        for j, half in enumerate(halves):
            r = tests[(tests["phase"] == ph) & (tests["half"] == half)].iloc[0]
            xs = {}
            for k, stage in enumerate(("raw", "denoise")):
                x = i + (j - 0.5) * 0.42 + (k - 0.5) * 0.15
                xs[stage] = x
                if r["n"] == 0:
                    continue
                v, lo, hi = r[f"{stage}_recall"], r[f"{stage}_lo"], r[f"{stage}_hi"]
                ax.errorbar(
                    x,
                    v,
                    yerr=[[v - lo], [hi - v]],
                    fmt="o" if j == 0 else "s",
                    ms=4,
                    lw=0.8,
                    capsize=1.5,
                    color=colors[stage],
                    mfc=colors[stage] if j == 0 else "white",
                    label=f"{names[stage]}, {half}" if i == 0 else None,
                )
            if r["n"]:
                y = 1.06
                ax.plot(
                    [xs["raw"], xs["raw"], xs["denoise"], xs["denoise"]],
                    [y - 0.02, y, y, y - 0.02],
                    color=INK,
                    lw=0.5,
                )
                ax.text(
                    (xs["raw"] + xs["denoise"]) / 2,
                    y + 0.01,
                    f"{_stars(r['p_holm'])}\np={_fmt_p(r['p_holm'])}",
                    ha="center",
                    va="bottom",
                    fontsize=spec.FONTSIZE_MIN,
                    color=INK,
                )
    labels = []
    for ph in phases:
        ns = [
            int(tests[(tests["phase"] == ph) & (tests["half"] == h)]["n"].iloc[0]) for h in halves
        ]
        labels.append(f"{ph}\n{halves[0]} n={ns[0]}\n{halves[1]} n={ns[1]}")
    ax.set_xticks(range(len(phases)))
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.05, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel("Phase-group recall" if any("/" in p for p in phases) else "Exact-phase recall")
    ax.set_title("Per-phase recall by depth", color=INK)
    ax.legend(
        frameon=False,
        fontsize=spec.FONTSIZE_LEGEND,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.36),
    )
    _tidy(ax)
    fig.tight_layout(pad=0.3)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
