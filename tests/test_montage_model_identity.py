"""Bind montage labels to scored masks and distinguish raw from self-comparison."""

import numpy as np
import pytest

from bfs_figures.library.visualize.alternative_model_montages import MODELS, load_model_views
from bfs_figures.library.visualize.matched_reference import load_scores


@pytest.mark.parametrize("number", [2, 3])
@pytest.mark.parametrize("power", ["high", "low"])
@pytest.mark.parametrize("model", MODELS)
def test_each_displayed_model_has_both_scored_conditions(number, power, model):
    views, info = load_model_views(number, model, power)
    scores = load_scores(number)
    rows = scores[(scores["stack"] == info["scene"]) & (scores.model == model)]
    assert len(rows) == 2
    for condition in ("raw", "restored"):
        row = rows[rows.input == condition].iloc[0]
        assert row.prediction_sha256 == info["sources"][condition + "_pred"]["sha256"]
        same = all(
            np.array_equal(section[plane], ref[plane])
            for section, ref in zip(views[condition + "_pred"], views["comparison"], strict=True)
            for plane in ("xy", "xz", "yz")
        )
        assert same == (model == "cpdino" and condition == "restored")


def test_all_four_models_including_cpsam_have_explicit_pages():
    assert MODELS == ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
