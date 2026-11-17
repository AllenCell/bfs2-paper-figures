"""Current lattice tracking: census, reviewed checks and conditional lineage accounting."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from bfs_figures.settings.panels import figure_panel, save_panel

COLORS = {"BFS": "#176B9D", "HOCT": "#D47E35"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.set_axisbelow(True)


@figure_panel("Cumulative track IDs created versus initial cells plus BFS daughter tracks")
def census_panel(output_path, frame, *, figure_size, name="panel_a"):
    fig, ax = plt.subplots(figsize=figure_size)
    ax.step(
        frame.elapsed_hours,
        frame.division_only_track_id_budget,
        where="post",
        color="#202020",
        linewidth=1,
        linestyle="--",
        label="Expected: start + confirmed daughters",
    )
    ax.plot(
        frame.elapsed_hours,
        frame.cumulative_track_ids,
        color=COLORS["BFS"],
        linewidth=1,
        label="BFS review-filtered IDs",
    )
    ax.plot(
        frame.elapsed_hours,
        frame.hoct_cumulative_track_ids,
        color=COLORS["HOCT"],
        linewidth=0.75,
        label="HOCT review-filtered IDs",
    )
    budget = int(frame.division_only_track_id_budget.iloc[-1])
    ax.set(
        xlim=(0, 17),
        ylim=(0, 550),
        xlabel="Elapsed time in evaluated window (h)",
        ylabel="Cumulative track IDs created",
        title="Track IDs created over 200 frames",
    )
    ax.xaxis.set_major_locator(MultipleLocator(4))
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.legend(loc="upper left", frameon=False)
    final_counts = [
        ("Final", "IDs", "Cells"),
        ("Expected", budget, int(frame.division_only_cell_budget.iloc[-1])),
        ("Expected − apoptosis", budget, int(frame.viable_cell_budget.iloc[-1])),
        ("BFS", int(frame.cumulative_track_ids.iloc[-1]), int(frame.tracked_cells.iloc[-1])),
        (
            "HOCT",
            int(frame.hoct_cumulative_track_ids.iloc[-1]),
            int(frame.hoct_tracked_cells.iloc[-1]),
        ),
    ]
    for y, row in zip((0.30, 0.25, 0.20, 0.15, 0.10), final_counts, strict=True):
        for x, value in zip((0.65, 0.81, 0.97), row, strict=True):
            ax.text(
                x,
                y,
                str(value),
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=7,
            )
    _style(ax)
    fig.tight_layout(pad=0.5)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Performance on curated divisions and identity checks against their ideal outcome")
def checks_panel(output_path, frame, *, figure_size, name="panel_b"):
    fig, ax = plt.subplots(figsize=figure_size)
    categories = frame.check.drop_duplicates().tolist()
    x = np.arange(len(categories))
    width = 0.32
    for shift, tracker in ((-width / 2, "BFS"), (width / 2, "HOCT")):
        rows = frame[frame.tracker == tracker].set_index("check").loc[categories]
        ax.bar(
            x + shift,
            rows.percent,
            width,
            color=COLORS[tracker],
            label=tracker,
            edgecolor="white",
            linewidth=0.5,
        )
        for xi, (_, row) in zip(x + shift, rows.iterrows(), strict=True):
            ax.text(
                xi,
                row.percent + 2,
                f"{row.passed}/{row.total}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.axhline(100, color="#202020", linewidth=0.75)
    ax.set(
        ylim=(0, 127), ylabel="Reviewed checks passed (%)", title="Human-reviewed tracking checks"
    )
    ax.set_xticks(
        x, ["Division checks\npassed", "Tracking cases\ncorrect", "False division\ncalls avoided"]
    )
    ax.set_yticks(np.arange(0, 101, 20))
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 1.03), ncols=2, frameon=False)
    _style(ax)
    fig.tight_layout(pad=0.5)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Recorded division calls and matched confirmed division events")
def partial_panel(output_path, frame, *, call_counts, figure_size, name="panel_c"):
    fig, ax = plt.subplots(figsize=figure_size)
    rows = frame.set_index("tracker").loc[["BFS", "HOCT"]]
    calls = int(call_counts.set_index("tracker").loc["BFS", "predicted_divisions"])
    reference = int(rows.total.iloc[0])
    correct = int(rows.loc["BFS", "passed"])
    counts = [calls, correct, int(rows.loc["HOCT", "passed"])]
    bars = ax.bar(
        np.arange(3),
        counts,
        width=0.48,
        color=["#99C3DC", COLORS["BFS"], COLORS["HOCT"]],
        edgecolor="white",
        linewidth=0.5,
    )
    bars[0].set_edgecolor(COLORS["BFS"])
    labels = [f"{calls} calls\n{correct} true + {calls - correct} false"]
    labels += [
        f"{int(row.passed)}/{int(row.total)}\n{row.percent:.1f}%" for row in rows.itertuples()
    ]
    for x, count, label in zip(range(3), counts, labels, strict=True):
        ax.text(x, count + 4, label, ha="center", va="bottom", fontsize=7)
    ax.axhline(reference, color="#202020", linewidth=0.75)
    ax.set(
        xlim=(-0.65, 2.65),
        ylim=(0, 136),
        ylabel="Division events (count)",
        title=f"{reference} confirmed reference divisions",
    )
    ax.set_xticks(range(3), ["BFS\nall calls", "BFS\nmatched", "HOCT\nmatched"])
    ax.set_yticks(np.arange(0, 121, 20))
    ax.text(
        0.5,
        -0.23,
        "Calls include false events; matches use\n8 µm / 3-frame matching window",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7,
    )
    _style(ax)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.91, bottom=0.24)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Population accounting after the reviewed noncell exclusions")
def population_balance_panel(output_path, frame, *, figure_size, name="panel_f"):
    fig = plt.figure(figsize=figure_size)
    fig.text(
        0.05,
        0.96,
        "Population accounting after noncell exclusions",
        fontsize=8,
        weight="bold",
        va="top",
    )
    ax = fig.add_axes([0, 0.01, 1, 0.75])
    ax.axis("off")
    rows = frame.set_index("tracker").loc[["BFS", "HOCT"]]
    table = ax.table(
        cellText=[
            [
                tracker,
                int(row.initial_cells),
                f"+{int(row.predicted_divisions)}",
                f"+{int(row.later_starts_without_parent)}",
                f"−{int(row.ends_without_children)}",
                int(row.final_cells),
            ]
            for tracker, row in rows.iterrows()
        ],
        colLabels=[
            "Tracker",
            "Starting\ncells",
            "Predicted\ndivisions",
            "Later starts\nwithout parents",
            "Ends without\nsuccessors",
            "Final\ncells",
        ],
        colWidths=[0.12, 0.14, 0.16, 0.23, 0.23, 0.12],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, column), cell in table.get_celld().items():
        cell.set_linewidth(0.5)
        if row == 0 or column == 5:
            cell.set_text_props(weight="bold")
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Precision, recall and F1 on the joint human-reviewed event windows")
def review_f1_panel(output_path, frame, *, figure_size, name="panel_e"):
    fig = plt.figure(figsize=figure_size)
    rows = frame.set_index("tracker").loc[["BFS", "HOCT"]]
    ax = fig.add_axes([0.065, 0.24, 0.51, 0.58])
    x, width = np.arange(3), 0.32
    for shift, tracker in ((-width / 2, "BFS"), (width / 2, "HOCT")):
        values = rows.loc[tracker, ["precision", "recall", "f1"]].astype(float)
        ax.bar(
            x + shift,
            values,
            width,
            color=COLORS[tracker],
            label=tracker,
            edgecolor="white",
            linewidth=0.5,
        )
        for xi, value in zip(x + shift, values, strict=True):
            ax.text(xi, value + 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set(ylim=(0, 1.2), ylabel="Division-event score")
    ax.set_xticks(x, ["Precision", "Recall", "F1"])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.28), ncols=2, frameon=False)
    _style(ax)
    table_ax = fig.add_axes([0.65, 0.38, 0.34, 0.33])
    table_ax.axis("off")
    counts = [
        [
            tracker,
            int(r.true_positive_checks),
            int(r.false_negative_checks),
            int(r.false_positive_checks),
            int(r.true_negative_checks),
        ]
        for tracker, r in rows.iterrows()
    ]
    table = table_ax.table(
        cellText=counts,
        colLabels=["Tracker", "TP", "FN", "FP", "TN"],
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (r, _), cell in table.get_celld().items():
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(fontweight="bold")
    fig.text(
        0.65,
        0.88,
        (
            f"{int(rows.reviewed_positive_checks.iloc[0])} positive + "
            f"{int(rows.reviewed_negative_checks.iloc[0])} negative windows"
        ),
        fontsize=7,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.65,
        0.28,
        (
            "All division predictions covered:\n"
            f"BFS {int(rows.loc['BFS', 'predicted_divisions'])}; "
            f"HOCT {int(rows.loc['HOCT', 'predicted_divisions'])}."
        ),
        fontsize=7,
        va="top",
        linespacing=1.4,
    )
    fig.text(
        0.065,
        0.035,
        "All predicted divisions resolved; recall uses the jointly confirmed events.",
        fontsize=7,
        va="bottom",
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Track identifiers accounted for by initial cells, divisions and later origins")
def accounting_panel(output_path, frame, *, figure_size, name="panel_d"):
    fig, ax = plt.subplots(figsize=figure_size)
    counts = {
        tracker: frame[frame.tracker == tracker].set_index("origin").track_identifiers.to_dict()
        for tracker in ("BFS", "HOCT")
    }
    spec = [
        ("initial", "Starting-cell IDs", "#176B9D"),
        ("division_daughters", "Predicted daughter IDs", "#8DC0D8"),
        ("continuation_children", "Continuing cell: new ID", "#D47E35"),
        ("parentless_later", "New ID without parent link", "#E5B77A"),
    ]
    for column in [0, 1, 2]:
        values = counts["HOCT" if column == 2 else "BFS"]
        bottom = 0
        for origin, label, color in spec:
            count = (
                values[origin]
                if column > 0
                else int(
                    frame[
                        (frame.tracker == "BFS") & (frame.origin == origin)
                    ].baseline_track_identifiers.iloc[0]
                )
            )
            ax.bar(
                column,
                count,
                0.5,
                bottom=bottom,
                color=color,
                label=label if column == 1 else None,
                edgecolor="white",
                linewidth=0.5,
            )
            bottom += count
        ax.text(column, bottom + 7, str(bottom), ha="center", va="bottom", fontsize=7)
    ax.set(ylim=(0, 670), ylabel="Track IDs during the movie", title="Where track IDs originate")
    ax.set_xticks(
        [0, 1, 2], ["Start + confirmed\ndaughters", "BFS\nreview-filtered", "HOCT\nreview-filtered"]
    )
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.legend(loc="upper left", frameon=False)
    _style(ax)
    fig.tight_layout(pad=0.5)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
