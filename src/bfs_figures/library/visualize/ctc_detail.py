"""Per-sequence CTC linking scores and all nine metrics with separate published context."""

import json

import matplotlib.pyplot as plt
import numpy as np

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import record_data_producer, record_read
from bfs_figures.settings.panels import FigurePanel, build_figure_from_panels, save_panel

CURRENT_CTC = "ctc_review_2026-11-11_main"
"""The S7 dataset: read here, and staged into by ``scripts/stage_s7_from_run.py``."""

COLORS = {"BFS": "#176B9D", "HOCT": "#D47E35", "Trackastra": "#7656A5", "ByoTrack": "#0E7C7B"}


def short_name(name):
    return (
        name.replace("Fluo-", "")
        .replace("PhC-", "")
        .replace("C3DH-", "")
        .replace("N3DH-", "")
        .replace("N3DL-", "")
        .replace("C2DL-", "")
        .replace("N2DL-", "")
        .replace("N2DH-", "")
        .replace("C3DL-", "")
        .replace("N3D-", "")
        .replace("N2D-", "")
    )


def settings_accepted(validation):
    """The run's settings equal the previous run's, or differ in a way that was accepted.

    Accepted: a change every sequence shares (``audit_ctc_validation.py
    --accept-settings-change``), or equal tracking settings with any setting added since at
    BFS's default (``stage_s7_from_run.py``).
    """
    return bool(
        validation["settings_match_previous"]
        or validation.get("settings_change", {}).get("accepted")
        or validation.get("tracking_settings_match_previous")
    )


def render(out, stem):
    pairs = read_csv(f"{CURRENT_CTC}/paired_scores.csv")
    summary = read_csv(f"{CURRENT_CTC}/metric_summary.csv")
    published = read_csv("related_supplements/published_panel_scores.csv")
    audit = DATA_DIR / CURRENT_CTC / "source_audit.json"
    record_read(audit)
    audit_info = json.loads(audit.read_text())
    code = audit_info["bfs_code_commit"][:9]
    validation = audit_info["validation"]
    if not (
        validation["success"]
        and validation["completed_sequences"] == 38
        and settings_accepted(validation)
    ):
        raise ValueError("Current CTC figure requires a complete verified 38-sequence run")
    record_data_producer(
        commit=audit_info["bfs_code_commit"],
        ref=f"CTC validation on BFS {audit_info['bfs_code_commit'][:9]}",
    )
    panels = []
    for col, dimension in enumerate(("3D", "2D")):
        data = pairs[pairs.dim.eq(dimension)].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(83 / 25.4, 108 / 25.4))
        y = np.arange(len(data))
        ax.hlines(y, data["OP_CLB(0)_BFS"], data["OP_CLB(0)_HOCT"], color="#A5A7B5", lw=0.6)
        for method, marker in [("BFS", "o"), ("HOCT", "s")]:
            ax.plot(
                data["OP_CLB(0)_" + method],
                y,
                marker,
                color=COLORS[method],
                ms=4.5 if method == "BFS" else 3,
                markerfacecolor="white" if method == "BFS" else COLORS[method],
                label=method,
            )
        labels = [
            short_name(row.dataset)
            + "-"
            + str(row.sequence)
            + ("†" if row.hoct_training_dataset else "")
            for row in data.itertuples()
        ]
        ax.set(
            yticks=y,
            yticklabels=labels,
            xlim=(0.5, 1.01),
            xticks=np.arange(0.5, 1.01, 0.1),
            xlabel="CLB score",
            title=f"{dimension}: local CTC sequences",
        )
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#E0E4E8", lw=0.5)
        if col == 0:
            ax.legend(loc="lower left", frameon=False, fontsize=7)
        fig.tight_layout(pad=0.5)
        panels.append(
            FigurePanel(chr(65 + col), save_panel(fig, out, f"local_{dimension}"), 2 + col * 86, 2)
        )
        plt.close(fig)
        data = published[published.dimension.eq(dimension)]
        datasets = sorted(data.dataset.unique())
        fig, ax = plt.subplots(figsize=(83 / 25.4, 73 / 25.4))
        for j, method in enumerate(("HOCT", "Trackastra", "ByoTrack")):
            selected = data[data.method.eq(method)].set_index("dataset")
            yy = [i + (j - 1) * 0.18 for i, d in enumerate(datasets) if d in selected.index]
            xx = [selected.loc[d, "CLB"] for d in datasets if d in selected.index]
            ax.plot(xx, yy, ("s", "^", "D")[j], color=COLORS[method], ms=3, label=method)
        ax.set(
            yticks=np.arange(len(datasets)),
            yticklabels=[short_name(d) for d in datasets],
            xlim=(0, 1.01),
            xticks=np.arange(0, 1.01, 0.2),
            xlabel="Published hidden-test CLB",
            title=f"{dimension}: separate hidden-test movies",
        )
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#E0E4E8", lw=0.5)
        if col == 0:
            ax.legend(loc="lower left", frameon=False, fontsize=7)
        fig.tight_layout(pad=0.5)
        panels.append(
            FigurePanel(
                chr(67 + col), save_panel(fig, out, f"published_{dimension}"), 2 + col * 86, 114
            )
        )
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(168 / 25.4, 65 / 25.4))
    ax.axis("off")
    columns = ["Metric", "n", "BFS", "HOCT", "n", "BFS", "HOCT", "n", "BFS", "HOCT"]
    rows = []
    for metric in summary.metric.unique():
        row = [metric]
        for group in ("All", "3D", "2D"):
            r = summary[(summary.group == group) & (summary.metric == metric)].iloc[0]
            row.extend([str(int(r.n)), f"{r.BFS_mean:.4f}", f"{r.HOCT_mean:.4f}"])
        rows.append(row)
    table = ax.table(
        cellText=rows, colLabels=columns, loc="center", cellLoc="center", bbox=(0, 0.04, 1, 0.82)
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (i, _j), cell in table.get_celld().items():
        cell.set_edgecolor("#D8DDE2")
        cell.set_linewidth(0.5)
        if i == 0:
            cell.set_facecolor("#EAF0F4")
            cell.set_text_props(weight="bold")
    for i, metric in enumerate(summary.metric.unique(), start=1):
        for group_index, group in enumerate(("All", "3D", "2D")):
            r = summary[(summary.group == group) & (summary.metric == metric)].iloc[0]
            for tracker, offset in [("BFS", 2), ("HOCT", 3)]:
                value = round(r[tracker + "_mean"], 4)
                if value == max(round(r.BFS_mean, 4), round(r.HOCT_mean, 4)):
                    table[i, group_index * 3 + offset].set_text_props(
                        weight="bold", color=COLORS[tracker]
                    )
    for x, label in (
        (0.25, "All 38 sequences"),
        (0.55, "18 three-dimensional"),
        (0.85, "20 two-dimensional"),
    ):
        ax.text(x, 0.94, label, ha="center", fontsize=7, fontweight="bold")
    panels.append(FigurePanel("E", save_panel(fig, out, "all_metrics"), 2, 192))
    plt.close(fig)
    fig = plt.figure(figsize=(168 / 25.4, 14 / 25.4))
    for y, text in [
        (0.78, f"Local BFS code: {code}; HOCT uses the same detections. † HOCT training dataset."),
        (
            0.47,
            "A/B/E: public training sequences used in development. "
            "C/D: different hidden-test movies; no BFS submission.",
        ),
        (
            0.16,
            "E: paired means, undefined pairs omitted; n varies by metric. "
            "Bold: higher displayed mean (four decimals).",
        ),
    ]:
        fig.text(0.5, y, text, ha="center", fontsize=7)
    panels.append(FigurePanel("", save_panel(fig, out, "scope"), 2, 258))
    plt.close(fig)
    return build_figure_from_panels(panels, out / stem, width="full", height_mm=274)
