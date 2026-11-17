"""Examples preserve saved predictions and match the displayed lineage event."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.visualize.platform_outputs import descendants


def test_family_highlight_contains_later_descendants():
    assert descendants({11: [147, 148], 147: [472, 475], 148: [], 472: [], 475: []}, 11) == {
        11,
        147,
        148,
        472,
        475,
    }
    with pytest.raises(ValueError, match="cycle"):
        descendants({11: [147], 147: [11]}, 11)


def test_classifier_example_uses_the_same_scene_mask_and_saved_classes():
    root = DATA_DIR / "platform_examples"
    info = json.loads((root / "nikon_classifier.json").read_text())
    pred = pd.read_csv(root / "nikon_classifier_phenotypes.csv").set_index("object_id")
    assert set(pred.scene_id) == {info["scene"]}
    assert info["scene"].endswith("_S8") and info["z_index"] == 76
    with np.load(root / "nikon_classifier_xy.npz") as a:
        ids, counts = np.unique(a["nuclei"], return_counts=True)
        assert set(ids) - {0} <= set(pred.index)
        visible = (
            pred.loc[ids[(ids > 0) & (counts >= 150)]].predicted_class.value_counts().to_dict()
        )
        assert visible == info["visible_class_counts_area_ge_150_pixels"]
        assert {"prophase", "metaphase", "telophase"} <= set(visible)
    assert json.loads((root / "nikon_platform.json").read_text())["z_index"] == 100


def test_division_crops_match_the_json_links_and_frames():
    root = DATA_DIR / "platform_examples"
    info = json.loads((root / "platform_division.json").read_text())
    path = (
        DATA_DIR
        / "lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz"
    )
    with gzip.open(path, "rt") as f:
        tracks = json.load(f)["tracks"]
    parent, children = info["parent"], info["children"]
    end = max(o["timepoint"] for o in tracks[str(parent)])
    assert set(children) == {c for o in tracks[str(parent)] for c in o.get("children_ids", [])}
    assert info["rows"][0]["timepoint"] == end
    for row in info["rows"][1:]:
        assert row["timepoint"] == end + 1
        assert parent in {o.get("parent_id") for o in tracks[str(row["track_id"])]}
    with np.load(root / "platform_division.npz") as a:
        for i, row in enumerate(info["rows"]):
            assert (a[f"labels_{i}"] == row["track_id"]).any()
