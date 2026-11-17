"""Submission routing must retain complete cohorts and the plotted mask identities."""

import json
from pathlib import Path

import pytest

from bfs_figures.library.visualize import matched_reference as plots

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("number", [2, 3])
def test_submission_data_reject_missing_scene_or_changed_self_reference(monkeypatch, number):
    frame = plots.load_scores(number)
    with monkeypatch.context() as patch:
        patch.setattr(plots, "read_csv", lambda _: frame.iloc[1:])
        with pytest.raises(AssertionError):
            plots.load_scores(number)
    damaged = frame.copy()
    i = damaged.index[(damaged.model == "cpdino") & (damaged.input == "restored")][0]
    damaged.loc[i, "reference_sha256"] = "different-reference"
    with monkeypatch.context() as patch:
        patch.setattr(plots, "read_csv", lambda _: damaged)
        with pytest.raises(AssertionError):
            plots.load_scores(number)


@pytest.mark.parametrize(
    "number,directory,key",
    [(2, "figure2_matched", "comparison"), (3, "figure3_matched_review", "new_cpdino")],
)
def test_both_overlay_conditions_must_match_scored_masks(number, directory, key):
    frame = plots.load_scores(number)
    metadata = json.loads((ROOT / "data" / directory / "metadata.json").read_text())
    for asset in metadata["powers"].values():
        info = asset["metadata"]
        plots.verify_image_identity(frame, info, key)
        for condition in ("raw", "restored"):
            damaged = frame.copy()
            selected = (
                (damaged["stack"] == info["scene"])
                & (damaged.model == "cpsam")
                & (damaged.input == condition)
            )
            damaged.loc[selected, "prediction_sha256"] = "wrong-mask"
            with pytest.raises(AssertionError):
                plots.verify_image_identity(damaged, info, key)


@pytest.mark.parametrize(
    "stem,width,accepted",
    [
        ("figure_3_montage", 254, True),
        ("figure_4_montage", 254, True),
        ("figure_4", 254, False),
        ("figure_3", 254, False),
        ("figure_3_montage", 240, False),
    ],
)
def test_enlarged_companion_width_does_not_relax_main_figure_rules(stem, width, accepted):
    from types import SimpleNamespace

    from bfs_figures.workflows.testing.check_figure_layout import check_page_width

    page = SimpleNamespace(get_width=lambda: width * 72 / 25.4)
    assert (check_page_width(Path(stem + ".pdf"), page) is None) == accepted
