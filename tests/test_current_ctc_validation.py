"""Check that current CTC plots retain complete, auditable paired evidence."""

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.visualize.ctc_detail import CURRENT_CTC, settings_accepted

RUNS = {
    "ctc_review_2026-10-22_current": "2f8bea617d60d9cad425818932c9198cdb52d9f1",
    "ctc_review_2026-11-11_main": "1f79d49aa3301921c4e1a6a9ee975bec94a20df1",
}


def test_figure_reads_the_bfs_main_run():
    assert CURRENT_CTC == "ctc_review_2026-11-11_main"


@pytest.mark.parametrize(("folder", "commit"), RUNS.items())
def test_current_run_has_complete_hash_verified_coverage(folder, commit):
    root = DATA_DIR / folder
    receipt = json.loads((root / "validation_receipt.json").read_text())
    hashes = json.loads(gzip.decompress((root / "hash_receipts.json.gz").read_bytes()))
    assert receipt["bfs_commit"] == commit
    assert receipt["success"] and settings_accepted(receipt)
    if not receipt["settings_match_previous"]:
        changes = root / "settings_changes.json"
        expected = receipt["settings_change"]["settings_changes_sha256"]
        assert hashlib.sha256(changes.read_bytes()).hexdigest() == expected
        assert len(json.loads(changes.read_text())) == receipt["settings_change"]["settings"]
    assert receipt["completed_sequences"] == len(hashes) == 38
    assert len({(r["dataset"], r["sequence"]) for r in hashes}) == 38
    for item in hashes:
        assert item["ground_truth_hashes"]
        assert item["files"] == len(item["output_hashes"])
        assert "res_track.txt" in item["output_hashes"]
        if item["mode"] == "reused_after_exact_result_and_GT_hash_verification":
            assert item["output_hashes"] == item["previous_output_hashes"]
        else:
            assert item["mode"] == "freshly_scored_changed_outputs"
            assert item["output_hashes"] != item["previous_output_hashes"]
    for name, expected in receipt["source_scores"].items():
        assert hashlib.sha256((root / "source_scores" / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("folder", RUNS)
def test_all_nine_metric_means_use_same_defined_pairs_and_retain_hoct(folder):
    root = DATA_DIR / folder
    pairs = pd.read_csv(root / "paired_scores.csv")
    old = pd.read_csv(DATA_DIR / "ctc_review_2026-10-22/paired_scores.csv")
    summary = pd.read_csv(root / "metric_summary.csv")
    assert len(pairs) == 38 and not pairs.duplicated(["dataset", "sequence"]).any()
    assert len(summary) == 27
    columns = {"CLB": "OP_CLB(0)", "BIO": "BIO(0)"}
    for row in summary.itertuples():
        metric = columns.get(row.metric, row.metric)
        group = pairs if row.group == "All" else pairs[pairs.dim.eq(row.group)]
        defined = group[[f"{metric}_BFS", f"{metric}_HOCT"]].dropna()
        assert row.n == len(defined)
        np.testing.assert_allclose(defined.mean(), [row.BFS_mean, row.HOCT_mean])
        assert row.BFS_wins + row.ties + row.HOCT_wins == row.n
    cols = [c for c in pairs if c.endswith("_HOCT")]
    pd.testing.assert_frame_equal(pairs[cols], old[cols])
