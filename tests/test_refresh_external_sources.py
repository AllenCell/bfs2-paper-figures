"""external_sources.tsv follows the public data manifest: a moved source's new URL, the old kept."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "refresh", ROOT / "scripts/refresh_external_sources.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

OLD = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/ab/a.nd2"
NEW = "https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/raw_nd2/1/a.nd2"
ZARR = "https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/inputs/s.ome.zarr/"


def _row(file, s3_url="", where="not public yet"):
    return {
        "file": file,
        "s3_url": s3_url,
        "allen_path": "",
        "where": where,
        "named_in": "Figure 1",
    }


def test_a_moved_source_takes_its_new_url_and_keeps_the_old_one():
    manifest = [
        {"file_name": "a.nd2", "public_url": NEW, "previous_urls": OLD},
        {"file_name": "s.ome.zarr", "public_url": ZARR, "previous_urls": ""},
        {"file_name": "kept.csv", "public_url": "", "previous_urls": ""},
    ]
    rows = [
        _row("a.nd2", OLD, "Allen FMS (S3 + \\\\allen)"),
        _row("a.nd2", OLD, "\\\\allen (same file name is on FMS S3)"),
        _row("s.ome.zarr (the store BFS wrote; the copy to deposit)"),
        _row("kept.csv"),
        _row("unknown.csv"),
        _row(
            "ctc.zip",
            "https://data.celltrackingchallenge.net/x.zip",
            "external public (Cell Tracking Challenge)",
        ),
    ]
    out, changed = module.refresh(rows, manifest)
    assert changed == 3
    assert [r["s3_url"] for r in out[:3]] == [NEW, NEW, ZARR]
    assert [r["previous_urls"] for r in out[:3]] == [OLD, OLD, ""]
    assert [r["where"] for r in out[:3]] == [
        "public release S3 (+ Allen FMS, \\\\allen)",
        "\\\\allen (same file name is in the public release)",
        "public release S3",
    ]
    assert out[3:] == [{**r, "previous_urls": ""} for r in rows[3:]]
    again, changed_again = module.refresh(out, manifest)
    assert changed_again == 0 and again == out
