r"""**Figure 5**. Lattice tracking: joint division review and lineage accounting

#main-figure #tracking #lattice

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Cumulative output IDs, final cell counts and confirmed-division baseline | Conservative noncell filtering applied to both trackers |
| B | Joint division, follow-up and non-division checks | 106 confirmed events, 17 follow-up cases, 89 negative windows |
| C | Recorded BFS calls and matched confirmed division events | Total predictions are distinguished from validated recall |
| D | Track identifiers by lineage origin | Fragment and identity errors remain counted |
| E | Reviewed-set precision, recall, F1 and confusion counts | All division predictions resolved |
| F | Complete endpoint population accounting | Starting cells + predicted divisions + later starts − terminal ends |

## Legend

**Figure 5. Lattice light-sheet tracking assessed by human review and lineage accounting.**
BFS and HOCT were evaluated on one H2B-labelled AICS-0061 hiPSC colony (T100 to
T299; 200 frames configured at 5-min intervals, measured mean 309.5 s). The
joint reference contains 106 confirmed divisions and 89 reviewed non-division
windows.

**(A)** Cumulative output IDs and final cell counts after confirmed noncell
exclusions: BFS retains 354 IDs and HOCT 477. IDs represent trajectory segments,
not necessarily distinct cells. The reviewed-event budgets are
$131+2\times106=343$ IDs and $131+106=237$ cells; subtracting two confirmed
apoptotic deaths gives $131+106-2=235$ viable cells.

**(B)** Passed division, identity/follow-up and non-division checks (106, 17 and
89 cases). Follow-up checks are replayed after noncell exclusions: BFS passes
17/17 and HOCT 6/17. **(C)** BFS division calls (pale blue) and matched reference
events. BFS makes 107 calls, including one false positive, and matches 106/106
events; HOCT matches 75/106. The horizontal line marks the reference total.

**(D)** IDs grouped by lineage origin; fragmentation and identity errors remain
counted. **(E)** Division-event precision, recall and F1 with confusion counts:
BFS, 0.9907/1.0000/0.9953; HOCT, 0.4777/0.7075/0.5703.

**(F)** Endpoint accounting: starting cells, predicted divisions and later
parentless starts, minus ends without successors. BFS gives $131+107+6-11=233$;
HOCT gives $131+157+32-86=234$. Terminal ends include apoptosis and tracking or
segmentation errors, so similar final counts need not imply similar lineages.

## Example usage

```bash
bfs-figures figure-5
bfs-figures publish-figures figure-5
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E", "F")


def main(include_panels: Sequence[str] | None = None) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs_figures.library.completed_hoct_review import joint_review_tables
    from bfs_figures.library.completed_lattice_review import completed_review_tables
    from bfs_figures.library.expanded_lattice_review import expanded_review_tables
    from bfs_figures.library.lattice_tracking import (
        end_counts,
        load_tables,
        population_balance,
        review_comparison_tables,
        reviewed_case_details,
    )
    from bfs_figures.library.visualize.lattice_tracking_panels import (
        accounting_panel,
        census_panel,
        checks_panel,
        partial_panel,
        population_balance_panel,
        review_f1_panel,
    )
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_figure_from_panels,
        get_output_path,
        parse_placeholder_panels,
        save_panel,
    )
    from bfs_figures.settings.style import use_crm_style

    family = use_crm_style(strict=True)
    output = get_output_path(__file__)
    flags = parse_placeholder_panels(include_panels, PANELS)
    census, checks, partial, accounting, _ = load_tables()
    comparison, event_details, review_metrics = review_comparison_tables(checks, partial)
    original_census, original_accounting = census.copy(), accounting.copy()
    census, accounting, reviewed = completed_review_tables(census, accounting)
    historical = expanded_review_tables(reviewed, checks)
    census, accounting, joint = joint_review_tables(census, accounting, reviewed, checks)
    from bfs_figures.library.lattice_rejoin_figure import current_tables

    for name, frame in joint.items():
        frame.to_csv(output / f"historical_{name}.csv", index=False)
    census, accounting, current = current_tables(census, accounting, joint)
    joint = {**joint, **current}
    updated = {
        "expanded_" + name.removeprefix("joint_"): frame
        for name, frame in joint.items()
        if name.startswith("joint_")
    }
    for name, frame in (
        ("original_census", original_census),
        ("original_track_accounting", original_accounting),
        ("original_end_cell_counts", end_counts(original_census)),
        ("original_population_balance", population_balance(original_census)),
        ("census", census),
        ("original_curated_checks", checks),
        ("curated_checks", updated["expanded_curated_checks"]),
        ("partial_ctc", partial),
        ("original_division_recall_comparison", comparison),
        ("division_recall_comparison", updated["expanded_division_recall"]),
        ("original_event_window_matches", event_details),
        ("event_window_matches", updated["expanded_event_matches"]),
        ("original_review_check_metrics", review_metrics),
        ("review_check_metrics", updated["expanded_review_metrics"]),
        ("track_accounting", accounting),
        ("end_cell_counts", end_counts(census)),
        ("population_balance", population_balance(census)),
        ("reviewed_case_details", reviewed_case_details()),
    ):
        frame.to_csv(output / f"{name}.csv", index=False)
    # Superseded review stages keep their prefix so their 105-event expanded_* tables
    # never share a name with the current tables the panels plot.
    for name, frame in {**reviewed, **historical}.items():
        frame.to_csv(output / f"historical_{name}.csv", index=False)
    for name, frame in joint.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    size = (spec.mm_to_in(84), spec.mm_to_in(64))
    panels = [
        FigurePanel(
            "A", census_panel(output, census, figure_size=size, name="panel_a", **flags["A"]), 2, 8
        ),
        FigurePanel(
            "B",
            checks_panel(
                output,
                updated["expanded_curated_checks"],
                figure_size=size,
                name="panel_b",
                **flags["B"],
            ),
            88,
            8,
        ),
        FigurePanel(
            "C",
            partial_panel(
                output,
                updated["expanded_division_recall"],
                call_counts=population_balance(census),
                figure_size=size,
                name="panel_c",
                **flags["C"],
            ),
            2,
            75,
        ),
        FigurePanel(
            "D",
            accounting_panel(output, accounting, figure_size=size, name="panel_d", **flags["D"]),
            88,
            75,
        ),
    ]
    panels.append(
        FigurePanel(
            "E",
            review_f1_panel(
                output,
                updated["expanded_review_metrics"],
                figure_size=(spec.mm_to_in(170), spec.mm_to_in(46)),
                name="panel_e",
                **flags["E"],
            ),
            2,
            143,
        )
    )
    panels.append(
        FigurePanel(
            "F",
            population_balance_panel(
                output,
                population_balance(census),
                figure_size=(spec.mm_to_in(170), spec.mm_to_in(24)),
                name="panel_f",
                **flags["F"],
            ),
            2,
            193,
        )
    )
    fig = plt.figure(figsize=(spec.mm_to_in(170), spec.mm_to_in(8)))
    fig.text(
        0.5,
        0.55,
        "AICS61 H2B · lattice light-sheet · T100–T299 · 200 frames · 5 min/frame",
        ha="center",
        va="center",
        fontsize=7,
    )
    panels.insert(0, FigurePanel("", save_panel(fig, output, "context"), 2, 0))
    plt.close(fig)
    fig = plt.figure(figsize=(spec.mm_to_in(170), spec.mm_to_in(35)))
    plt.rcParams.update(
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": family + ":italic",
            "mathtext.cal": family,
            "mathtext.fallback": None,
        }
    )
    initial = int(census.division_only_cell_budget.iloc[0])
    divisions = int(census.cumulative_confirmed_real_divisions.iloc[-1])
    track_budget = int(census.division_only_track_id_budget.iloc[-1])
    cell_budget = int(census.viable_cell_budget.iloc[-1])
    apoptosis = int(census.cumulative_confirmed_apoptosis.iloc[-1])
    fig.text(0, 0.91, "Reviewed track-ID and viable-cell budgets", fontsize=8, weight="bold")
    fig.text(
        0,
        0.73,
        rf"$N_0={initial}$ starting cells; "
        rf"$D(t_f)={divisions}$ divisions; $A(t_f)={apoptosis}$ apoptotic cells; "
        rf"$t_f=\mathrm{{T}}{int(census.timepoint.iloc[-1])}$",
        fontsize=10,
    )
    equations = [
        (
            r"$N_{\mathrm{IDs}}^{\mathrm{expected}}(t)=N_0+2D(t)$",
            r"$N_{\mathrm{IDs}}^{\mathrm{expected}}(t_f)="
            rf"{initial}+2\times{divisions}={track_budget}$",
        ),
        (
            r"$N_{\mathrm{viable}}^{\mathrm{expected}}(t)=N_0+D(t)-A(t)$",
            r"$N_{\mathrm{viable}}^{\mathrm{expected}}(t_f)="
            rf"{initial}+{divisions}-{apoptosis}={cell_budget}$",
        ),
    ]
    for y, (general, final) in zip((0.49, 0.25), equations, strict=True):
        fig.text(0, y, general, fontsize=10, va="center")
        fig.text(0.55, y, final, fontsize=10, va="center")
    excluded = current["current_exclusion_summary"].iloc[0]
    hoct_removed = int(joint["hoct_noncell_exclusion_audit"].query("applied").track_id.nunique())
    hoct_kept = int(census.hoct_cumulative_track_ids.iloc[-1])
    fig.text(
        0,
        0.02,
        f"A/D: BFS {int(excluded.raw_ids)} − {int(excluded.removed_ids)} noncell IDs = "
        f"{int(excluded.retained_ids)}; mixed-track bead observations also excluded. "
        f"HOCT {hoct_kept + hoct_removed} − {hoct_removed} = {hoct_kept}.",
        fontsize=7,
        va="bottom",
    )
    panels.append(FigurePanel("", save_panel(fig, output, "scope_note"), 2, 221))
    plt.close(fig)
    outputs = build_figure_from_panels(panels, output / "figure_5", width="full", height_mm=258)
    return (
        f"Figure 5 and verified plotting tables written to {output}; formats {', '.join(outputs)}"
    )


if __name__ == "__main__":
    print(main())
