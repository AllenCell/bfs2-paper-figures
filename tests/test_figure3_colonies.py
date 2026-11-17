"""Verify that Figure 3's image counts, markers and power facets retain their populations."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/figure3_colonies"


def test_visible_reference_counts_follow_cropped_images_and_saved_3d_scores():
    meta = json.loads((DATA / "metadata.json").read_text())
    scores = pd.read_csv(DATA / "visible_reference_scores.csv")
    summary = pd.read_csv(DATA / "visible_reference_summary.csv")
    assert len(summary) == 16
    for item in meta["powers"]:
        power = item["power"]
        y0, y1, x0, x1 = item["xy_crop_y0_y1_x0_x1"]
        with np.load(DATA / f"{power}_planes.npz") as archive:
            assert (
                archive["raw"].shape == archive["preprocessed"].shape == archive["reference"].shape
            )
            reference = archive["reference"][:, y0:y1, x0:x1]
        for condition in ["raw", "preprocessed"]:
            assert item[condition + "_best_iou_max_error"] < 1e-7
            source = pd.read_csv(
                ROOT / f"data/workstation_audit/caax_{power}_{condition}_cpsam_objects.csv"
            )
            source = source[source.volume.str.endswith(item["scene"])].set_index("gt_label")
            for plane, z in zip(reference, item["z_um"], strict=True):
                ids = np.unique(plane)
                ids = ids[ids != 0]
                selected = scores[
                    (scores.power == power) & (scores.condition == condition) & (scores.z_um == z)
                ]
                assert set(selected.gt_label) == set(ids)
                expected = source.loc[selected.gt_label]
                assert np.allclose(selected.best_iou, expected.best_iou)
                row = summary[
                    (summary.power == power)
                    & (summary.condition == condition)
                    & (summary.z_um == z)
                ].iloc[0]
                assert row.n_visible == len(ids)
                assert row.n_missed == int((expected.best_iou < 0.5).sum())


def test_dropout_markers_identify_actual_raw_misses_recovered_by_restoration():
    from bfs_figures.library.visualize.membrane_colonies import example_ids

    scores = pd.read_csv(DATA / "visible_reference_scores.csv")
    for power in ["high", "low"]:
        labels = example_ids(scores, power, 75)
        assert len(labels) == 3 and len(set(labels)) == 3
        selected = scores[
            (scores.power == power) & (scores.z_um == 75) & scores.gt_label.isin(labels)
        ]
        assert (selected[selected.condition == "raw"].best_iou < 0.5).all()
        assert (selected[selected.condition == "preprocessed"].best_iou >= 0.5).all()


def test_cnr_facets_do_not_mix_powers_or_models(monkeypatch, tmp_path):
    from bfs_figures.library.visualize import caax_panels as panels

    captured = []
    monkeypatch.setattr(
        panels, "save_panel", lambda fig, *a, **kw: captured.append(fig) or tmp_path
    )
    frame = pd.read_csv(ROOT / "data/caax/local_cnr_accuracy_depth_matched.csv")
    panels.accuracy_vs_cnr_by_power(tmp_path, frame, figure_size=(6.6, 2.6))
    axes = captured[0].axes
    assert len(axes) == 8
    for i, ax in enumerate(axes):
        power = ["high", "low"][i // 4]
        band = ["0-30", "30-60", "60-90", "90-130"][i % 4]
        assert len(ax.lines) == 6
        for line, (model, condition) in zip(
            ax.lines, [(m, c) for m in panels.CAAX_MODELS for c in panels.CONDITIONS], strict=True
        ):
            rows = frame[
                (frame.power == power)
                & (frame.depth_band_um == band)
                & (frame.model == model)
                & (frame.condition == condition)
            ].sort_values("bin_center")
            assert np.array_equal(line.get_xdata(), rows.bin_center)
            assert np.array_equal(line.get_ydata(), rows.accuracy)
