"""A completed prediction audit must not turn post-review edits into algorithm accuracy."""

import gzip
import json
from collections import Counter

import pandas as pd
import pytest

from bfs_figures.library.completed_lattice_review import (
    REVIEW,
    completed_review_tables,
    validate_completed_review,
)
from bfs_figures.library.lattice_tracking import DATA, load_tables, population_balance
from bfs_figures.settings.panels import repo_root


def inputs():
    folder = repo_root() / DATA

    def read(name):
        return pd.read_csv(folder / REVIEW / name, dtype=str, keep_default_na=False)

    return (
        read("annotations.csv"),
        read("template.csv"),
        read("coverage_audit.csv"),
        json.loads(gzip.decompress((folder / "tracking_data.json.gz").read_bytes())),
    )


def test_good_division_shortcut_preserves_original_ids_and_audits_misplaced_fields():
    reviewed, audit, warnings = validate_completed_review(*inputs())
    assert len(reviewed) == 76
    good = reviewed[(reviewed.case_type == "division_candidate") & (reviewed.verdict == "good")]
    assert len(good) == 57 and good.effective_class.eq("real_division").all()
    assert good.annotation_class.eq("").sum() == 37
    assert set(warnings.effective_value) == {15, 7}
    assert len(audit) == 106 and audit.confirmed_real_division.sum() == 105
    assert audit.loc[~audit.confirmed_real_division, "case_id"].tolist() == [
        "T278:parent347:children468,469"
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("verdict", ""),
        ("verdict", "unsure"),
        ("timepoint", "155"),
        ("case_id", "different case"),
        ("annotation_class", ""),
    ],
)
def test_incomplete_or_changed_parentless_rows_cannot_be_promoted(field, value):
    review, template, coverage, raw = inputs()
    review.loc[0, field] = value
    with pytest.raises(ValueError):
        validate_completed_review(review, template, coverage, raw)


def test_noncell_exclusion_cannot_silently_remove_true_descendants_or_repair_fragments():
    census, _, _, accounting, _ = load_tables()
    filtered, categories, tables = completed_review_tables(census, accounting)
    exclusions = tables["reviewed_noncell_exclusions"]
    assert exclusions.annotation_class.value_counts().to_dict() == {
        "bead": 11,
        "apoptotic_debris": 5,
    }
    assert not {244, 440, 347, 468, 469} & set(exclusions.track_id)
    # Independently recompute the filtered record census, not with derive_census.
    raw = inputs()[3]
    excluded = set(exclusions.track_id) | {
        int(t) for t in pd.read_csv(repo_root() / DATA / "fiducials.csv").track_id
    }
    counts = Counter(
        int(r["timepoint"])
        for tid, records in raw["tracks"].items()
        if int(tid) not in excluded
        for r in records
    )
    assert filtered.tracked_cells.tolist() == [counts[t] for t in filtered.timepoint]
    assert filtered.cumulative_track_ids.iloc[-1] == len(raw["tracks"]) - len(excluded) == 351
    assert filtered.tracked_cells.iloc[-1] == 233
    assert filtered.cumulative_predicted_divisions.iloc[-1] == 106
    assert filtered.cumulative_confirmed_real_divisions.iloc[-1] == 105
    assert filtered.division_only_cell_budget.iloc[-1] == 236
    assert filtered.division_only_track_id_budget.iloc[-1] == 341
    assert categories[categories.tracker == "BFS"].track_identifiers.sum() == 351
    balance = population_balance(filtered).set_index("tracker")
    assert balance.loc["BFS", "final_cells"] == 131 + 106 + 2 - 6
    assert filtered.hoct_cumulative_track_ids.equals(census.hoct_cumulative_track_ids)
    assert filtered.original_bfs_cumulative_track_ids.equals(census.cumulative_track_ids)
