"""Completed terminal annotations cannot silently change identity or the death count."""

import gzip
import json

import pandas as pd
import pytest

from bfs_figures.library.completed_remaining_review import REVIEW, validate_remaining
from bfs_figures.library.lattice_tracking import DATA
from bfs_figures.settings.panels import repo_root


@pytest.mark.parametrize(
    "field,value",
    [
        ("verdict", ""),
        ("verdict", "unsure"),
        ("timepoint", "299"),
        ("track_ids", "219"),
        ("tracker", "HOCT"),
        ("z", "0"),
        ("annotation_class", "segmentation_fragment"),
        ("notes", ""),
    ],
)
def test_invalid_terminal_outcomes_cannot_change_counts(field, value):
    folder = repo_root() / DATA
    review = pd.read_csv(folder / REVIEW / "annotations.csv", dtype=str, keep_default_na=False)
    template = pd.read_csv(folder / REVIEW / "template.csv", dtype=str, keep_default_na=False)
    runs = {
        tag: json.loads(gzip.decompress((folder / file).read_bytes()))
        for tag, file in (("BFS", "tracking_data.json.gz"), ("HOCT", "hoct_tracking_data.json.gz"))
    }
    review.at[0, field] = value
    with pytest.raises(ValueError):
        validate_remaining(review, template, runs)
