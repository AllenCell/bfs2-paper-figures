"""All four-stage overlay assets must correspond to the complete scoring cohort."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.visualize.ablation_overlays import STAGES, load_example

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("figure,power", [(2, "high"), (2, "low"), (3, "high"), (3, "low")])
def test_every_stage_keeps_native_sections_and_scored_mask_identity(figure, power):
    scores = pd.read_csv(ROOT / "data/figure4_ablation_2026-09-23/stack_scores.csv")
    views, info = load_example(figure, power, scores)
    assert set(info["image_limits"]) == set(STAGES)
    for key, sections in views.items():
        for data, spec in zip(sections, info["sections"], strict=True):
            z0, z1, y0, y1, x0, x1 = spec["crop_zyx"]
            np.testing.assert_array_equal(data["xz"][spec["z"] - z0], data["xy"][spec["y"], x0:x1])
            np.testing.assert_array_equal(data["yz"][spec["z"] - z0], data["xy"][y0:y1, spec["x"]])
            np.testing.assert_array_equal(
                data["xz"][:, spec["x"] - x0], data["yz"][:, spec["y"] - y0]
            )
            assert data["xz"].shape == (z1 - z0, x1 - x0)
            assert data["yz"].shape == (z1 - z0, y1 - y0)
            if key == "reference" or key.endswith("_pred"):
                assert set(np.unique(data["xy"])) <= {0, *info["sources"][key]["eligible_labels"]}
    damaged = scores.copy()
    bad = (
        (damaged["stack"] == info["scene"])
        & (damaged.model == "cpsam")
        & (damaged.input == "br_atten")
    )
    damaged.loc[bad, "prediction_sha256"] = "different-stage-mask"
    with pytest.raises(AssertionError):
        load_example(figure, power, damaged)
