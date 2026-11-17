"""Folding the archive's per-file index into release/vast_path_map.tsv."""

from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_vast_path_map as builder

FIG = "Fig1_x"


def index(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    path = tmp_path / "path_map.tsv"
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("vast_path\toriginal_path\tbytes\tfigures\tcategory\n")
        for vast, original in rows:
            f.write(f"{vast}\t{original}\t1\tFig 1\tinput\n")
    return path


def test_rows_that_cannot_be_a_folder_prefix_are_counted_not_fatal(tmp_path):
    path = index(
        tmp_path,
        [
            (f"{FIG}\\inputs\\run\\a.tif", "F:\\run\\a.tif"),
            ("records\\BFS\\reproducibility\\x.out", "github.com/o/BFS@abc:reproducibility/x.out"),
            ("records\\BFS\\README.md", "written for this folder 2026-11-16"),
            (f"{FIG}\\env\\env.tar", "D:\\inputs\\fig6\\env.tar"),
        ],
    )
    skipped = collections.Counter()
    rows = builder.build(path, scan=False, skipped=skipped)
    assert skipped == {"not a workstation path": 2, "renamed on the archive": 1}
    assert [(r["original_prefix"], r["coverage"], r["files"]) for r in rows] == [
        ("F:\\run", "listed_files", 1)
    ]
    assert rows[0]["vast_prefix"] == f"{builder.ARCHIVE}\\{FIG}\\inputs\\run"


def test_a_pending_row_the_index_already_gives_is_dropped(tmp_path):
    rows = builder.build(index(tmp_path, [(f"{FIG}\\inputs\\run\\a.tif", "F:\\run\\a.tif")]), False)
    pending = tmp_path / "pending.tsv"
    with pending.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, builder.FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(dict(rows[0], categories="copy_in_progress"))
        moved = dict(rows[0], original_prefix="D:\\moved", vast_prefix="\\\\x\\moved")
        writer.writerow(dict(moved, coverage="whole_folder", categories="moved_whole"))
    assert [r["original_prefix"] for r in builder.pending(pending, rows)] == ["D:\\moved"]
    assert builder.pending(tmp_path / "absent.tsv", rows) == []
