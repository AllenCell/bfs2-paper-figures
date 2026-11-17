import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from bfs_figures.library.tracking_fix_comparison import (
    daughter_audit,
    observation_index,
    score_events,
    transfer_exclusions,
)


def row(t, label, parent=None, children=()):
    return dict(
        timepoint=t,
        label_id=label,
        parent_id=parent,
        children_ids=list(children),
        centroid=[0, 0, 0],
    )


def test_exclusions_follow_observations_not_new_track_ids():
    old = {"tracks": {"1": [row(0, 10), row(1, 11)], "2": [row(2, 12)]}}
    new = {"tracks": {"50": [row(0, 10), row(1, 11), row(2, 12)]}}
    ex = pd.DataFrame([dict(track_id=1, scope="whole_track", timepoint="")])
    filtered, audit, mapping = transfer_exclusions(old, new, ex)
    assert [r["label_id"] for r in filtered["tracks"]["50"]] == [12]
    assert audit.applied.all()
    assert set(mapping.candidate_track_id) == {50}


def test_ambiguous_object_identity_is_rejected():
    with pytest.raises(ValueError, match="Ambiguous"):
        observation_index({"tracks": {"1": [row(0, 10)], "2": [row(0, 10)]}})


def test_retained_daughter_is_not_a_correct_link():
    raw = {
        "tracks": {
            "9": [row(209, 193, children=[11, 12])],
            "10": [row(210, 208)],
            "11": [row(210, 205, parent=9)],
            "12": [row(211, 181, parent=9)],
        }
    }
    _, audit = daughter_audit(raw)
    assert audit["daughter349_observation_retained"]
    assert not audit["exact_reviewed_parent_daughter_links_correct"]
    raw["tracks"]["9"][0]["children_ids"] = [10, 11]
    raw["tracks"]["10"][0]["parent_id"] = 9
    assert daughter_audit(raw)[1]["exact_reviewed_parent_daughter_links_correct"]


def test_self_comparison_reproduces_published_rerun_scores():
    base = (
        Path(__file__).resolve().parents[1]
        / "data/lattice_tracking_2026-10-06/review_update_2026-10-21"
    )
    raw = json.loads(gzip.decompress((base / "rerun_tracking_data.json.gz").read_bytes()))
    exclusions = pd.read_csv(base / "comparison_exclusions.csv", keep_default_na=False).query(
        "tracker == 'BFS rerun'"
    )
    filtered, _, _ = transfer_exclusions(raw, raw, exclusions)
    metrics, _ = score_events(filtered, pd.read_csv(base / "corrected_reference_windows.csv"))
    expected = pd.read_csv(base / "comparison_metrics.csv").set_index("tracker").loc["BFS rerun"]
    for key in (
        "true_positive_checks",
        "false_positive_checks",
        "false_negative_checks",
        "precision",
        "recall",
        "f1",
    ):
        assert metrics[key] == pytest.approx(expected[key])
    assert metrics["unreviewed_prediction_parents"] == ""
    assert len(filtered["tracks"]) == 353


def test_changed_mask_geometry_is_not_blindly_excluded():
    old = {"tracks": {"1": [dict(row(0, 10), area=20)]}}
    new = {"tracks": {"50": [dict(row(0, 10), area=500)]}}
    exclusions = pd.DataFrame([dict(track_id=1, scope="whole_track", timepoint="")])
    filtered, audit, _ = transfer_exclusions(old, new, exclusions)
    assert "50" in filtered["tracks"]
    assert not audit.applied.any()
    assert audit.mapping_status.tolist() == ["changed_geometry"]


def test_completed_run_does_not_confuse_event_recall_with_correct_daughters():
    base = Path(__file__).resolve().parents[1] / "data/lattice_tracking_2026-10-06"
    result = base / "merge_fix_full_2026-10-21"
    raw = json.loads(gzip.decompress((result / "candidate_tracking_data.json.gz").read_bytes()))
    exclusions = pd.read_csv(
        base / "review_update_2026-10-21/comparison_exclusions.csv", keep_default_na=False
    ).query("tracker == 'BFS rerun'")
    filtered, _, _ = transfer_exclusions(
        json.loads(
            gzip.decompress(
                (base / "review_update_2026-10-21/rerun_tracking_data.json.gz").read_bytes()
            )
        ),
        raw,
        exclusions,
    )
    metrics, _ = score_events(
        filtered, pd.read_csv(base / "review_update_2026-10-21/corrected_reference_windows.csv")
    )
    assert metrics["true_positive_checks"] == 106
    assert metrics["false_positive_checks"] == 1
    assert len(filtered["tracks"]) == 353
    assert not daughter_audit(raw)[1]["exact_reviewed_parent_daughter_links_correct"]
    voxels = json.loads((result / "case_voxel_audit.json").read_text())
    daughter = next(r for r in voxels if r["role"] == "daughter349_at_T210")
    assert daughter["overlapping_track_ids"] == {"135": 132552}


def test_completed_rejoin_fix_preserves_reviewed_daughter_and_scores():
    base = Path(__file__).resolve().parents[1] / "data/lattice_tracking_2026-10-06"
    result = base / "rejoin_fix_full_2026-10-22"
    raw = json.loads(gzip.decompress((result / "candidate_tracking_data.json.gz").read_bytes()))
    assert daughter_audit(raw)[1]["exact_reviewed_parent_daughter_links_correct"]
    old = json.loads(
        gzip.decompress(
            (base / "review_update_2026-10-21/rerun_tracking_data.json.gz").read_bytes()
        )
    )
    exclusions = pd.read_csv(
        base / "review_update_2026-10-21/comparison_exclusions.csv", keep_default_na=False
    ).query("tracker == 'BFS rerun'")
    filtered, audit, _ = transfer_exclusions(old, raw, exclusions)
    metrics, _ = score_events(
        filtered, pd.read_csv(base / "review_update_2026-10-21/corrected_reference_windows.csv")
    )
    assert len(filtered["tracks"]) == 354
    assert metrics["true_positive_checks"] == 106
    assert metrics["false_positive_checks"] == 1
    assert metrics["unreviewed_prediction_parents"] == ""
    assert audit.mapping_status.eq("changed_geometry").sum() == 0
    voxels = json.loads((result / "case_voxel_audit.json").read_text())
    daughter = next(r for r in voxels if r["role"] == "daughter349_at_T210")
    assert daughter["overlapping_track_ids"] == {"336": 132552}
    assert daughter["total_candidate_track_voxels"] == daughter["source_voxels"]
    assert daughter["source_coverage"] == 1.0
