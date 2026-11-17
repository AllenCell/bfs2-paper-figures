"""Completed review must update recall/F1 without removing known errors."""

import gzip
import json

import pytest

from bfs_figures.library.completed_lattice_review import completed_review_tables
from bfs_figures.library.expanded_lattice_review import expanded_review_tables, reference_windows
from bfs_figures.library.lattice_tracking import DATA, load_tables
from bfs_figures.settings.panels import repo_root


@pytest.fixture(scope="module")
def expanded():
    census, checks, _, accounting, _ = load_tables()
    _, _, review = completed_review_tables(census, accounting)
    return expanded_review_tables(review, checks), review


def test_all_105_unique_confirmed_divisions_replace_the_stale_recall_denominator(expanded):
    tables, _ = expanded
    reference = tables["expanded_reference_windows"]
    positive = reference[reference.reference_class.eq("real_division")]
    assert len(positive) == 105 and positive.case_id.is_unique
    assert positive.latest_birth.sub(positive.earliest_birth).eq(2).all()
    assert not positive.case_id.eq("T278:parent347:children468,469").any()
    recall = tables["expanded_division_recall"].set_index("tracker")
    assert recall.loc["BFS", "passed"] == 105
    assert recall.loc["HOCT", "passed"] == 74
    assert recall.total.eq(105).all()
    matches = tables["expanded_event_matches"]
    for _, tracker in matches.groupby("tracker"):
        assigned = tracker.loc[tracker.matched, "prediction_parent"]
        assert assigned.is_unique
        assert tracker.radius_um.eq(8.0).all()
        assert tracker.loc[tracker.matched, "distance_um"].le(8.0).all()


def test_new_false_split_is_counted_in_current_f1_and_old_negatives_are_retained(expanded):
    tables, _ = expanded
    metrics = tables["expanded_review_metrics"].set_index("tracker")
    bfs, hoct = metrics.loc["BFS"], metrics.loc["HOCT"]
    assert [
        bfs[k]
        for k in (
            "true_positive_checks",
            "false_negative_checks",
            "false_positive_checks",
            "true_negative_checks",
        )
    ] == [105, 0, 1, 13]
    assert [
        hoct[k]
        for k in (
            "true_positive_checks",
            "false_negative_checks",
            "false_positive_checks",
            "true_negative_checks",
        )
    ] == [74, 31, 7, 7]
    assert bfs.precision == 105 / 106
    assert bfs.f1 == 210 / 211
    assert hoct.f1 == 148 / 186
    assert metrics.scope.str.contains("not exhaustive").all()
    assert metrics.reviewed_negative_checks.eq(14).all()
    false = tables["expanded_event_matches"]
    false = false[false.case_id.eq("T278:parent347:children468,469")]
    assert false.matched.all() and set(false.prediction_parent) == {347, 408}


def test_followup_counts_are_preserved_without_reusing_duplicate_positive_windows(expanded):
    checks = expanded[0]["expanded_curated_checks"]
    followup = checks[checks.check.eq("Tracking follow-up checks")].set_index("tracker")
    assert followup.passed.to_dict() == {"BFS": 17, "HOCT": 7}
    assert followup.total.eq(17).all()
    assert checks[checks.check.eq("Reviewed division checks")].total.eq(105).all()


def test_reference_must_correspond_to_the_archived_children_and_birth(expanded):
    folder = repo_root() / DATA
    raw = json.loads(gzip.decompress((folder / "tracking_data.json.gz").read_bytes()))
    audit = expanded[1]["bfs_division_prediction_audit"].copy()
    audit.loc[0, "case_id"] = "T155:parent999999:children1,2"
    with pytest.raises(KeyError):
        reference_windows(raw, audit, (folder / "g_score_source.txt").read_text())
