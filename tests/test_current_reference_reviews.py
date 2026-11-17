"""Check reference identity, population coverage and volume interpretation."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/figure2_reference_options_2026-09-23/matched_cpdino"


def load_script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nuclear_reference_is_identical_and_complete():
    scores = pd.read_csv(BASE / "stack_scores.csv")
    assert len(scores) == 400
    assert not scores.duplicated(["stack", "model", "input"]).any()
    assert scores.groupby(["power", "model", "input"]).size().eq(25).all()
    controls = scores[scores.self_reference]
    assert len(controls) == 50
    assert controls.prediction_sha256.eq(controls.reference_sha256).all()
    assert controls[["ap50", "recall05", "mean_best_iou"]].eq(1).all().all()
    assert not scores[(scores.model == "cpdino") & (scores.input == "raw")].self_reference.any()
    for _, group in scores.groupby("stack"):
        assert group.reference_sha256.nunique() == 1
        assert group.n_reference.nunique() == 1


def test_all_displayed_self_reference_metrics_are_one():
    for filename, column in [
        ("figure_2_nuclei_ap.csv", "average_precision"),
        ("figure_2_nuclei_depth_and_cnr.csv", "y"),
        ("figure_2_nuclei_cnr_depth_facets.csv", "accuracy"),
    ]:
        frame = pd.read_csv(BASE / filename)
        control = frame[(frame.model == "cpdino") & (frame.condition == "preprocessed")]
        assert len(control) > 0 and control[column].eq(1).all()


def test_overlay_masks_match_current_scoring_reference():
    info = json.loads((ROOT / "data/figure2_matched/metadata.json").read_text())
    scores = pd.read_csv(BASE / "stack_scores.csv")
    for asset in info["powers"].values():
        image = asset["metadata"]
        rows = scores[scores["stack"] == image["scene"]]
        assert rows.reference_sha256.eq(image["sources"]["comparison"]["sha256"]).all()
        for condition in ["raw", "restored"]:
            row = rows[(rows.model == "cpsam") & (rows.input == condition)].iloc[0]
            assert row.prediction_sha256 == image["sources"][condition + "_pred"]["sha256"]


def test_volume_ratios_above_one_are_retained_and_misses_excluded():
    audit = load_script("audit_figure4_current")
    frame = pd.DataFrame(
        dict(
            power=["high"] * 3,
            model=["cpsam"] * 3,
            input=["raw"] * 3,
            z_um=[15] * 3,
            best_iou=[0.8, 0.75, 0.1],
            relative_volume_pct=[125, 90, 500],
        )
    )
    row = audit.aggregate_volume(frame).iloc[0]
    assert row.n_reference == 3 and row.n_detected == 2
    assert row.volume_ratio_mean_pct == 107.5
    assert row.n_detected_above_100 == 1
    np.testing.assert_allclose(row.reference_missed_pct, 100 / 3)


def test_cell_self_volume_is_100():
    frame = pd.read_csv(
        ROOT / "data/figure4_current_review_2026-09-23/cell_miss_volume_by_depth.csv"
    )
    ref = frame[(frame.model == "cpdino") & (frame.input == "restored")]
    assert ref.reference_missed_pct.eq(0).all()
    np.testing.assert_allclose(ref.volume_ratio_mean_pct, 100, rtol=0, atol=1e-10)


def test_classification_exact_phase_differs_from_binary_membership():
    frame = pd.read_csv(
        ROOT / "data/figure4_current_review_2026-09-23/classifier_agreement_verified.csv"
    )
    for power, n, mitotic in [("high", 7809, 570), ("low", 12000, 508)]:
        rows = frame[frame.power == power]
        assert rows.n_objects.eq(n).all() and rows.n_reference_mitotic.eq(mitotic).all()
        np.testing.assert_allclose(rows.agreement_all, rows.n_exact_agreement / n)
        np.testing.assert_allclose(
            rows.agreement_reference_mitotic, rows.n_exact_mitotic_phase_agreement / mitotic
        )
        raw = rows[rows.variant == "raw"].iloc[0]
        assert raw.binary_mitotic_retention > raw.agreement_reference_mitotic
