"""Freeze the latest locally scored CTC run; preserve the earlier review tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bfs_figures.library.data_locations import archive_path, workstation_path
from bfs_figures.library.visualize.ctc_detail import settings_accepted

ROOT = Path(__file__).resolve().parents[1]
SOURCE = archive_path("CTC_Tracking_Data/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu")
DEST = ROOT / "data/ctc_review_2026-10-22"
METRICS = {
    "CLB": "OP_CLB(0)",
    "LNK": "LNK",
    "BIO": "BIO(0)",
    "CT": "CT",
    "TF": "TF",
    "BC(0)": "BC(0)",
    "CCA": "CCA",
    "TRA": "TRA",
    "DET": "DET",
}
SCORE_FILES = ["scores_dev.csv", "scores_training.csv", "scores_heldout.csv", "scores_tric.csv"]
"""py-ctcmetrics tables, one per CTC download folder, in the order source_audit.json lists them."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--code-commit", default="d41ef7154")
    parser.add_argument(
        "--previous", type=Path, default=ROOT / "data/related_supplements/ctc_paired_scores.csv"
    )
    parser.add_argument("--validated-receipt", type=Path)
    args = parser.parse_args()
    receipt = None
    if args.validated_receipt:
        # checked before anything is written, so a mismatch leaves the staged tables alone
        receipt = json.loads(args.validated_receipt.read_text())
        assert receipt["bfs_commit"].startswith(args.code_commit)
        assert receipt["completed_sequences"] == 38 and settings_accepted(receipt)
        assert receipt["success"]
    dest = args.destination
    dest.mkdir(parents=True, exist_ok=True)
    paths = [args.source / n for n in SCORE_FILES]
    audit = write_review(dest, paths, args.previous, args.code_commit, receipt)
    print(audit["changed_sequences"])


def write_review(dest, paths, old_path, code_commit, receipt=None, labels=None, expected=38):
    """Write paired_scores, changes_vs_previous, metric_summary and source_audit into dest.

    ``paths`` are the four py-ctcmetrics score tables, ``old_path`` the previous paired
    table whose HOCT columns are kept. ``labels`` (one per source, previous last) replace
    the paths recorded in source_audit.json; ``expected`` is the number of sequences.
    Returns the audit.
    """
    current = pd.concat([pd.read_csv(p) for p in paths]).set_index(["dataset", "sequence"])
    table = pd.read_csv(old_path).set_index(["dataset", "sequence"])
    assert len(current) == expected and current.index.is_unique
    assert set(current.index) == set(table.index)
    assert current.Valid.eq(1).all()
    changes = []
    for metric, column in METRICS.items():
        values = current.loc[table.index, column]
        before = table[column + "_BFS"].copy()
        for idx in table.index[~np.isclose(values, before, atol=1e-12, rtol=0, equal_nan=True)]:
            changes.append(
                dict(
                    dataset=idx[0],
                    sequence=idx[1],
                    metric=metric,
                    previous=before.loc[idx],
                    current=values.loc[idx],
                )
            )
        table[column + "_BFS"] = values
    table["delta_CLB"] = table["OP_CLB(0)_BFS"] - table["OP_CLB(0)_HOCT"]
    delta = table["OP_CLB(0)_BFS"].round(4) - table["OP_CLB(0)_HOCT"].round(4)
    table["CLB_winner"] = np.select([delta > 0, delta < 0], ["BFS", "HOCT"], default="tie")
    table["CLB_winner_full_precision"] = np.select(
        [table.delta_CLB > 1e-12, table.delta_CLB < -1e-12], ["BFS", "HOCT"], default="tie"
    )
    table.reset_index().to_csv(dest / "paired_scores.csv", index=False)
    pd.DataFrame(changes, columns=["dataset", "sequence", "metric", "previous", "current"]).to_csv(
        dest / "changes_vs_previous.csv", index=False
    )
    summaries = []
    for group in ("All", "3D", "2D"):
        group_data = table if group == "All" else table[table.dim.eq(group)]
        for metric, column in METRICS.items():
            pair = group_data[[column + "_BFS", column + "_HOCT"]].dropna()
            a, b = pair.iloc[:, 0], pair.iloc[:, 1]
            delta = a.round(4) - b.round(4)
            summaries.append(
                dict(
                    group=group,
                    metric=metric,
                    n=len(pair),
                    BFS_mean=a.mean(),
                    HOCT_mean=b.mean(),
                    delta_mean=(a - b).mean(),
                    BFS_wins=int((delta > 0).sum()),
                    ties=int((delta == 0).sum()),
                    HOCT_wins=int((delta < 0).sum()),
                )
            )
    pd.DataFrame(summaries).to_csv(dest / "metric_summary.csv", index=False)
    audit = dict(
        bfs_code_commit=receipt["bfs_commit"] if receipt else code_commit,
        paired_sequences=len(table),
        changed_sequences=sorted({r["dataset"] + "-" + str(r["sequence"]) for r in changes}),
        limitation=(
            "Public CTC training sequences used during development; "
            "not an official hidden-test ranking."
        ),
        sources=[
            dict(path=label, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p, label in zip(
                [*paths, old_path],
                labels or [workstation_path(p) for p in [*paths, old_path]],
                strict=True,
            )
        ],
    )
    if receipt:
        audit["validation"] = receipt
    (dest / "source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    main()
