"""Scientific regression checks on the retained workstation evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/workstation_audit"


def test_independent_lowpower_recomputation_matches_all_released_thresholds():
    rows = pd.read_csv(AUDIT / "low_mask_recheck_per_stack.csv")
    assert len(rows) == 25 * 4 * 2 * 10
    assert not rows.duplicated(["scene", "model", "condition", "iou_threshold"]).any()
    assert np.allclose(rows.average_precision, rows.tp / (rows.tp + rows.fp + rows.fn))
    actual = rows.groupby(["model", "condition", "iou_threshold"]).average_precision.mean()
    expected = pd.read_csv(ROOT / "data/h2b_lowpower_25/raw_vs_preprocessed_4model_eval.csv")
    expected = expected.set_index(["model", "condition", "iou_threshold"]).average_precision
    assert np.allclose(actual.sort_index(), expected.sort_index(), atol=1e-7, rtol=0)


def test_training_overlap_is_explicit_in_each_evaluation_cell():
    data = json.loads((AUDIT / "evidence.json").read_text())
    assert data["training"]["n_slices"] == 200
    assert data["training"]["plane_counts"] == {"YX": 100, "YZ": 50, "XZ": 50}
    for cell in data["evaluation_cells"]:
        assert cell["n_stacks"] == 25
        assert cell["training_scene_overlap"] == (23 if cell["dataset"] == "high" else 0)


def test_membrane_iou_uses_all_references_and_current_counts():
    checks = json.loads((AUDIT / "caax_metric_checks.json").read_text())
    assert len(checks) == 12
    for row in checks:
        assert row["n_objects"] == (9081 if row["power"] == "high" else 16210)
        assert row["mean_iou_all_reference_max_error"] < 1e-12


def test_depth_fit_units_and_image_pair_dimensions():
    fits = pd.read_csv(AUDIT / "attenuation_fits.csv")
    assert len(fits) == 100
    assert np.allclose(fits.half_depth_um, -0.5 * np.log(2) / fits.z_exp_b)
    with np.load(ROOT / "data/review_views/h2b_planes.npz") as data:
        assert data["raw"].shape == data["preprocessed"].shape == data["reference"].shape
    with np.load(ROOT / "data/review_views/caax_planes.npz") as data:
        assert all(data[k].shape == (620, 620) for k in data.files)
