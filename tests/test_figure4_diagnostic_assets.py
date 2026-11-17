"""Integrity of object-coordinate and diagnostic case coverage in review assets."""

import json

import numpy as np
import pandas as pd

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.visualize.ablation_object_examples import (
    load_cases,
    select_cell_examples,
)


def test_object_examples_share_exact_native_planes():
    cases = load_cases()
    assert set(cases) == {"nuclear_recovery", "nuclear_residual", "cell_excess", "cell_miss"}
    for arrays, info in cases.values():
        z, y, x = info["center_zyx"]
        z0, _, y0, _, x0, _ = info["crop_zyx"]
        for stage in ["raw", "restored"]:
            for key in ["image", "ref", "pred"]:
                xy, xz, yz = [arrays[f"{stage}_{key}_{v}"] for v in ["xy", "xz", "yz"]]
                assert np.array_equal(xy[y - y0], xz[z - z0])
                assert np.array_equal(xy[:, x - x0], yz[z - z0])
                assert np.array_equal(xz[:, x - x0], yz[:, y - y0])


def test_cell_examples_follow_their_selection_rules():
    """Regenerated masks moved the original examples off their rules; the staged ones must not."""
    objects = pd.read_csv(
        DATA_DIR / "figure4_ablation_2026-09-23/reference_object_scores.csv.gz", low_memory=False
    )
    meta = json.loads((DATA_DIR / "figure4_object_examples/metadata.json").read_text())
    staged = {c["key"]: (c["stack"], c["gt_label"]) for c in meta["cases"]}
    for key, chosen in select_cell_examples(objects).items():
        assert staged[key] == chosen


def test_all_requested_harmonization_cases_account_for_labels_and_foreground():
    root = DATA_DIR / "figure4_harmonization_diagnostic"
    manifest = json.loads((root / "run_manifest.json").read_text())
    receipts = json.loads((root / "run_receipts.json").read_text())
    summary = pd.read_csv(root / "summary.csv")
    assert len(receipts) == 32
    assert {r["id"] for r in receipts} == {r["id"] for r in manifest["cases"]} == set(summary.id)
    for r in receipts:
        assert r["state"] == "complete"
        assert r["settings"]["boundary_mode"] == "reassign"
        assert (
            r["input_foreground"] - r["output_foreground"]
            == r["unmatched_nuclear_voxels_dropped"] + r["boundary_voxels_removed"]
        )
    assert (summary.after_ge2000 + summary.after_small == summary.output_objects).all()
