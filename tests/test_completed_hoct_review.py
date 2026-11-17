"""Completed biological review must not silently become full lineage ground truth."""

import gzip
import json
from collections import Counter

import pandas as pd
import pytest

from bfs_figures.library.completed_hoct_review import (
    REVIEW,
    joint_review_tables,
    validate_hoct_review,
)
from bfs_figures.library.completed_lattice_review import completed_review_tables
from bfs_figures.library.lattice_tracking import DATA, load_tables, population_balance
from bfs_figures.settings.panels import repo_root


@pytest.fixture(scope="module")
def joint():
    census, checks, _, accounting, _ = load_tables()
    census, accounting, bfs = completed_review_tables(census, accounting)
    return joint_review_tables(census, accounting, bfs, checks)


def test_joint_reference_adds_the_hoct_confirmed_event_without_hiding_bfs_miss(joint):
    _, _, tables = joint
    windows = tables["joint_reference_windows"]
    assert windows.case_id.is_unique
    assert windows.reference_class.value_counts().to_dict() == {
        "real_division": 106,
        "non_division": 89,
    }
    recall = tables["joint_division_recall"].set_index("tracker")
    assert recall.total.eq(106).all()
    assert recall.passed.to_dict() == {"BFS": 105, "HOCT": 75}
    matches = tables["joint_event_matches"]
    new = matches[matches.case_id.eq("HOCT:T120:parent110:children177,178")]
    assert new.set_index("tracker").matched.to_dict() == {"BFS": False, "HOCT": True}
    for _, group in matches.groupby("tracker"):
        assert group.loc[group.matched, "prediction_parent"].is_unique
        assert group.radius_um.eq(8).all()
        assert group.loc[group.matched, "distance_um"].le(8).all()


def test_f1_uses_all_completed_prediction_outcomes(joint):
    tables = joint[2]
    metrics = tables["joint_review_metrics"].set_index("tracker")
    keys = [
        "true_positive_checks",
        "false_negative_checks",
        "false_positive_checks",
        "true_negative_checks",
    ]
    assert metrics.loc["BFS", keys].tolist() == [105, 1, 1, 88]
    assert metrics.loc["HOCT", keys].tolist() == [75, 31, 82, 7]
    assert metrics.loc["BFS", "f1"] == 210 / 212
    assert metrics.loc["HOCT", "f1"] == 150 / 263
    audit = tables["hoct_division_prediction_audit"]
    assert len(audit) == 157 and audit.case_id.is_unique
    assert audit.outcome.value_counts().to_dict() == {
        "matched_confirmed_event": 74,
        "author_rejected_event": 75,
        "matched_reviewed_non_division": 7,
        "confirmed_event": 1,
    }
    assert metrics.scope.str.contains("not exhaustive").all()
    followup = tables["joint_curated_checks"].query("check == 'Tracking follow-up checks'")
    assert followup.passed.tolist() == [17, 7] and followup.total.eq(17).all()


def test_noncell_filter_preserves_descendants_mixed_histories_and_fragment_errors(joint):
    census, accounting, tables = joint
    audit = tables["hoct_noncell_exclusion_audit"]
    removed = audit[audit.applied]
    assert removed.annotation_class.value_counts().to_dict() == {"bead": 20, "apoptotic_debris": 19}
    assert set(audit.loc[~audit.applied, "track_id"]) == {196, 267, 402}
    raw = json.loads(
        gzip.decompress((repo_root() / DATA / "hoct_tracking_data.json.gz").read_bytes())
    )
    excluded = set(removed.track_id)
    counts = Counter(
        int(r["timepoint"])
        for tid, records in raw["tracks"].items()
        if int(tid) not in excluded
        for r in records
    )
    assert census.hoct_tracked_cells.tolist() == [counts[t] for t in census.timepoint]
    assert census.hoct_cumulative_track_ids.iloc[-1] == len(raw["tracks"]) - len(excluded) == 477
    assert census.hoct_tracked_cells.iloc[-1] == 234
    assert census.original_hoct_cumulative_track_ids.iloc[-1] == 516
    assert census.tracked_cells.iloc[-1] == 233
    assert census.division_only_cell_budget.iloc[-1] == 237
    assert census.division_only_track_id_budget.iloc[-1] == 343
    assert accounting.query("tracker == 'HOCT'").track_identifiers.sum() == 477
    balance = population_balance(census).set_index("tracker")
    assert balance.loc["HOCT", "final_cells"] == 131 + 157 + 32 - 86
    assert balance.loc["BFS", "final_cells"] == 131 + 106 + 2 - 6


def test_corrected_later_divisions_do_not_erase_false_early_splits(joint):
    corrections = joint[2]["hoct_author_event_corrections"]
    assert corrections.confirmed_birth.tolist() == [131, 192, 232, 257, 260]
    assert corrections.bfs_later_division_match.all()
    assert corrections.original_false_event_retained.all()
    reviewed = joint[2]["completed_hoct_review"]
    assert len(reviewed) == 132 and reviewed.case_id.is_unique
    # No biological label is invented for rejected blank-class rows.
    assert reviewed.effective_class.eq("rejected_event_with_notes").sum() == 13
    assert reviewed.effective_class.eq("mixed_object_with_notes").sum() == 1


@pytest.mark.parametrize(
    "field,value",
    [("verdict", ""), ("verdict", "unsure"), ("timepoint", "777"), ("track_ids", "777")],
)
def test_unfinished_or_changed_hoct_cases_cannot_enter_published_results(field, value):
    folder = repo_root() / DATA
    review = pd.read_csv(folder / REVIEW / "annotations.csv", dtype=str, keep_default_na=False)
    template = pd.read_csv(folder / REVIEW / "template.csv", dtype=str, keep_default_na=False)
    raw = json.loads(gzip.decompress((folder / "hoct_tracking_data.json.gz").read_bytes()))
    review.loc[0, field] = value
    with pytest.raises(ValueError):
        validate_hoct_review(review, template, raw)


def test_complete_annotation_ledger_keeps_direct_verdicts_and_transfers_separate(joint):
    tables = joint[2]
    ledger = tables["full_annotation_table"]
    assert len(ledger) == 358
    assert not ledger.duplicated(["tracker", "case_id"]).any()
    assert len(tables["full_bfs_annotation_table"]) == 130
    assert len(tables["full_hoct_annotation_table"]) == 228
    assert tables["full_hoct_annotation_table"].case_type.eq("division_candidate").sum() == 157
    assert (
        not tables["hoct_division_prediction_audit"].outcome.eq("link_outcome_not_certified").any()
    )
    assert tables["joint_review_metrics"].predicted_divisions.tolist() == [106, 157]
    # Imported biological classes are not fabricated direct human link verdicts.
    transferred = ledger[ledger.review_basis.str.contains("biological review transfer")]
    assert len(transferred) == 15 and transferred.verdict.eq("").all()
    assert not ledger.corrected_ids_applied_to_lineage.eq(True).any()


def test_apoptosis_counts_distinct_cells_and_retains_viable_track_history(joint):
    census, _, tables = joint
    audit = tables["apoptosis_event_audit"]
    assert audit.track_ids.astype(int).tolist() == [218, 219]
    assert audit.annotation_class.eq("apoptotic_debris").all()
    assert audit.effective_class.eq("apoptosis").all()
    assert audit.actual_division_timepoint.astype(int).tolist() == [161, 161]
    assert audit.absent_from_timepoint.tolist() == [176, 179]
    assert not tables["terminal_outcome_audit"].whole_track_excluded.any()
    assert census.set_index("timepoint").cumulative_confirmed_apoptosis.loc[
        [175, 176, 178, 179]
    ].tolist() == [0, 1, 1, 2]
    assert census.viable_cell_budget.iloc[-1] == 235
    counts = tables["apoptosis_adjusted_cell_counts"].set_index("tracker")
    assert counts.difference.to_dict() == {"BFS": -2, "HOCT": -1}
    assert counts.loc["BFS", "difference_percent"] == -200 / 235
    assert counts.loc["HOCT", "difference_percent"] == -100 / 235


def test_neighboring_positive_division_is_not_recounted_as_false(joint):
    matches = joint[2]["joint_event_matches"]
    neighbors = matches[
        matches.tracker.eq("BFS")
        & matches.reference_class.eq("non_division")
        & matches.nearby_confirmed_positive_parent.notna()
    ]
    assert len(neighbors) == 4
    assert not neighbors.matched.any()
    positive_ids = set(
        matches.loc[
            matches.tracker.eq("BFS")
            & matches.reference_class.eq("real_division")
            & matches.matched,
            "prediction_parent",
        ]
    )
    assert set(neighbors.nearby_confirmed_positive_parent) <= positive_ids
