"""Scientific invariants of the released 800-case ablation and crop correction."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bfs_figures.library.visualize.matched_ablation import check_coverage

DATA = Path(__file__).resolve().parents[1] / "data/figure4_ablation_2026-09-23"
KEY = ["figure", "stack", "model", "input"]


def test_complete_ablation_has_fixed_references_and_paired_repairs():
    scores = pd.read_csv(DATA / "stack_scores.csv")
    assert check_coverage(scores)
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    assert scores.groupby("stack").n_reference.nunique().eq(1).all()
    assert scores.ap50.le(scores.recall05 + 1e-12).all()
    controls = scores[scores.self_reference]
    assert controls.prediction_sha256.eq(controls.reference_sha256).all()
    assert controls.ap50.eq(1).all()
    # The initial scores fix the case set. Their values predate the republish on BFS main
    # defadd9e6, which regenerated every mask (provenance/republish.json).
    original = pd.read_csv(DATA / "superseded_stack_scores.csv").set_index(KEY)
    assert set(original.index) == set(scores.set_index(KEY).index)
    republish = json.loads((DATA / "provenance/republish.json").read_text())
    assert republish["tree_head"].startswith("defadd9e6")
    repairs = json.loads((DATA / "crop_corrections.json").read_text())
    published = repairs["published"]["cases"]
    assert len(published) == 8
    assert all(set(c["parameter_changes"]) == {"seg_roi_enable"} for c in published)
    corrected = scores[scores["stack"] == "F3-H-S10"]
    # The same eight corrections were re-run on BFS main; their masks are the ones scored.
    republished = {
        (c["model"], c["input"]): c["prediction_sha256"] for c in repairs["republished"]["cases"]
    }
    assert republished == dict(
        zip(
            zip(corrected.model, corrected.input, strict=True),
            corrected.prediction_sha256,
            strict=True,
        )
    )
    assert len(corrected) == 8 and corrected.n_reference.eq(170).all()
    assert set(corrected.input) == {"raw", "br", "br_atten", "restored"}
    assert not corrected.self_reference.any()


def test_per_object_scores_reconcile_with_recall_and_physical_volume():
    scores = pd.read_csv(DATA / "stack_scores.csv").set_index(KEY)
    objects = pd.read_csv(DATA / "reference_object_scores.csv.gz", low_memory=False)
    assert not objects.duplicated([*KEY, "gt_label"]).any()
    groups = objects.groupby(KEY)
    pd.testing.assert_series_equal(
        groups.size().sort_index(),
        scores.n_reference.sort_index(),
        check_names=False,
        check_dtype=False,
    )
    recall = objects.assign(detected=objects.best_iou >= 0.5).groupby(KEY).detected.mean()
    np.testing.assert_allclose(recall.sort_index(), scores.recall05.sort_index(), atol=1e-12)
    detected = objects[objects.best_iou >= 0.5]
    np.testing.assert_allclose(
        detected.relative_volume_pct,
        100 * detected.best_prediction_volume_um3 / detected.volume_um3,
    )
    # Larger-than-reference detections are valid volumes, not clipped percentages.
    assert detected.relative_volume_pct.gt(100).any()
