"""Population budgets must not count beads or single-child handoffs as divisions."""

import pandas as pd

from bfs_figures.library.lattice_tracking import derive_census


def _record(timepoint, parent=None, children=()):
    return dict(timepoint=timepoint, parent_id=parent, children_ids=list(children))


def test_census_excludes_fiducials_and_uses_only_binary_divisions():
    raw = {
        "tracks": {
            "1": [_record(100, children=[2, 3])],
            "2": [_record(101, 1, children=[4])],
            "3": [_record(101, 1), _record(102, 1)],
            "4": [_record(102, 2)],
            "5": [_record(102)],
            "99": [_record(t) for t in (100, 101, 102)],
        }
    }
    census, accounting = derive_census(raw, {99}, 5)
    assert census.tracked_cells.tolist() == [1, 2, 3]
    assert census.cumulative_track_ids.tolist() == [1, 3, 5]
    assert census.division_only_track_id_budget.tolist() == [1, 3, 3]
    assert census.division_only_cell_budget.tolist() == [1, 2, 2]
    assert census.cumulative_predicted_divisions.tolist() == [0, 1, 1]
    assert census.elapsed_hours.iloc[-1] == 10 / 60
    expected = pd.Series(
        {"initial": 1, "division_daughters": 2, "continuation_children": 1, "parentless_later": 1}
    )
    pd.testing.assert_series_equal(
        accounting.set_index("origin").track_identifiers, expected, check_names=False
    )


def test_final_count_comparison_uses_one_budget_and_exact_percent():
    from bfs_figures.library.lattice_tracking import end_counts

    census = pd.DataFrame(
        dict(
            timepoint=[299],
            division_only_cell_budget=[237],
            tracked_cells=[234],
            hoct_tracked_cells=[237],
        )
    )
    result = end_counts(census).set_index("tracker")
    assert result.loc["BFS", "difference_cells"] == -3
    assert result.loc["BFS", "signed_difference_percent"] == -300 / 237
    assert result.loc["BFS", "absolute_difference_percent"] > 1
    assert result.loc["HOCT", "signed_difference_percent"] == 0
    assert result.division_budget.tolist() == [237, 237]


def test_endpoint_balance_explains_count_agreement_without_correct_lineages():
    from bfs_figures.library.lattice_tracking import population_balance

    census = pd.DataFrame(
        dict(
            tracked_cells=[131, 234],
            hoct_tracked_cells=[131, 237],
            cumulative_predicted_divisions=[0, 106],
            hoct_cumulative_predicted_divisions=[0, 157],
            cumulative_later_parentless_starts=[0, 18],
            hoct_cumulative_later_parentless_starts=[0, 71],
            cumulative_ends_without_children=[0, 21],
            hoct_cumulative_ends_without_children=[0, 122],
        )
    )
    balance = population_balance(census).set_index("tracker")
    assert balance.loc["BFS", "final_cells"] == 131 + 106 + 18 - 21
    assert balance.loc["HOCT", "final_cells"] == 131 + 157 + 71 - 122


def test_restored_figure5_scores_current_run_and_frozen_followups():
    import gzip
    import json

    from bfs_figures.library.completed_hoct_review import joint_review_tables
    from bfs_figures.library.completed_lattice_review import completed_review_tables
    from bfs_figures.library.lattice_rejoin_figure import current_tables, followup_scores
    from bfs_figures.library.lattice_rerun_review import read_table
    from bfs_figures.library.lattice_tracking import DATA, load_tables, population_balance
    from bfs_figures.settings.panels import repo_root

    c, checks, _, a, _ = load_tables()
    c, a, reviewed = completed_review_tables(c, a)
    c, a, joint = joint_review_tables(c, a, reviewed, checks)
    c, a, tables = current_tables(c, a, joint)
    assert c.cumulative_track_ids.iloc[-1] == 354
    assert c.division_only_track_id_budget.iloc[-1] == 343
    assert c.viable_cell_budget.iloc[-1] == 235
    assert a.query("tracker == 'BFS'").track_identifiers.sum() == 354
    b = population_balance(c).set_index("tracker").loc["BFS"]
    assert (
        b.initial_cells,
        b.predicted_divisions,
        b.later_starts_without_parent,
        b.ends_without_children,
        b.final_cells,
    ) == (131, 107, 6, 11, 233)
    m = tables["joint_review_metrics"].set_index("tracker")
    assert m.loc["BFS", "true_positive_checks"] == 106
    assert m.loc["BFS", "false_positive_checks"] == 1
    f = tables["current_followup_details"]
    assert f.groupby("tracker").passed.sum().to_dict() == {"BFS": 17, "HOCT": 6}
    root = repo_root() / DATA
    ref = read_table(root / "rejoin_fix_full_2026-10-22/followup_reference.csv")
    # The portable reference must reproduce the original scorer before exclusions.
    for name, expected in [("tracking_data.json.gz", 17), ("hoct_tracking_data.json.gz", 7)]:
        raw = json.loads(gzip.decompress((root / name).read_bytes()))
        assert followup_scores(raw, ref).passed.sum() == expected
