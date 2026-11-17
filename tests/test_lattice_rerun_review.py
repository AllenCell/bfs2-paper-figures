"""The amended reference must not turn link mistakes into perfect lineage claims."""

import pytest

from bfs_figures.library.completed_hoct_review import joint_review_tables
from bfs_figures.library.completed_lattice_review import completed_review_tables
from bfs_figures.library.lattice_rerun_review import corrected_comparison
from bfs_figures.library.lattice_tracking import load_tables


@pytest.fixture(scope="module")
def comparison():
    census, checks, _, accounting, _ = load_tables()
    census, accounting, reviewed = completed_review_tables(census, accounting)
    _, _, joint = joint_review_tables(census, accounting, reviewed, checks)
    return corrected_comparison(joint, reviewed)


def test_common_reference_and_complete_prediction_accounting(comparison):
    m = comparison["comparison_metrics"].set_index("tracker")
    assert set(m.reviewed_positive_checks) == {106}
    assert set(m.reviewed_negative_checks) == {89}
    assert (m.true_positive_checks + m.false_positive_checks == m.predicted_divisions).all()
    for name in ["BFS original", "BFS rerun"]:
        assert m.loc[name, "true_positive_checks"] == 105
        assert m.loc[name, "f1"] == pytest.approx(105 / 106)
    assert m.loc["HOCT", "true_positive_checks"] == 75
    w = (
        comparison["corrected_reference_windows"]
        .set_index("case_id")
        .loc["T210:parent136:children347,351"]
    )
    assert (w.earliest_birth, w.latest_birth) == (210, 212)


def test_shared_noncell_rules_preserve_mixed_nucleus(comparison):
    e = comparison["comparison_exclusions"]
    r = e[e.tracker.eq("BFS rerun")]
    whole = set(r.loc[r.scope.eq("whole_track"), "track_id"])
    assert 490 in whole and 407 not in whole and 334 not in whole
    assert set(r.loc[r.track_id.eq(334), "timepoint"]) == {202, 203, 204}
    b = comparison["comparison_population_balance"].set_index("tracker")
    assert list(b.loc[["BFS original", "BFS rerun"], "track_ids"]) == [351, 353]
    assert list(b.loc[["BFS original", "BFS rerun"], "final_cells"]) == [233, 233]
    assert (
        b.initial_cells
        + b.predicted_divisions
        + b.later_starts_without_parent
        - b.ends_without_children
        == b.final_cells
    ).all()


def test_link_error_not_erased_by_event_match(comparison):
    links = comparison["corrected_daughter_link_audit"]
    assert set(links.verdict) == {"partly_correct"}
    assert set(links.missing_rerun_ids) == {"349"}
    assert set(links.confirmed_rerun_ids) == {"334 349 350"}
