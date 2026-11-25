"""scripts/vast_assets.py lists, checks and copies an item's files from the mounted archive."""

import csv
import importlib.util
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("vast_assets", ROOT / "scripts/vast_assets.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

ARCHIVE = "\\\\allen\\aics\\bfs\\BFS_paper_2026"


def _row(**kw):
    row = dict(
        file_id="x",
        source_uri="/mnt/f/run/a.tif",
        figures="figure_5",
        roles="current_source",
        archive_status="archived",
        vast_path=ARCHIVE + "\\Fig1\\inputs\\run\\a.tif",
        fms_s3_url="",
        destination_s3_uri="",
        local_path="",
        bytes="3",
        sha256="",
        recorded_sha256="",
    )
    row.update(kw)
    return row


def test_every_display_item_inventory_is_readable():
    rows = module.rows_for(["figure_5", "supp_figure_8"])
    assert rows and len({r["file_id"] for r in rows}) == len(rows)
    with pytest.raises(SystemExit):
        module.rows_for(["figure_99"])


def test_the_public_deposit_takes_precedence_over_fms():
    assert module.public_url(_row(fms_s3_url="https://fms/a")) == "https://fms/a"
    assert module.public_url(_row(fms_s3_url="https://fms/a", destination_s3_uri="s3://b/a")) == (
        "s3://b/a"
    )


def test_check_and_copy_use_the_mounted_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("BFS_REPRO_VAST_MOUNT", str(tmp_path / "mount"))
    archived = tmp_path / "mount/BFS_paper_2026/Fig1/inputs/run/a.tif"
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"abc")
    good = _row(sha256=module.sha256(archived))
    assert module.check([good], with_hash=True) == 0
    assert module.check([_row(bytes="4")], with_hash=False) == 1
    assert module.check([_row(sha256="0" * 64)], with_hash=True) == 1
    module.copy_to([good, _row(archive_status="fms", vast_path="")], tmp_path / "out")
    assert (tmp_path / "out/Fig1/inputs/run/a.tif").read_bytes() == b"abc"
    out = io.StringIO()
    module.listing([good], out)
    listed = list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))
    assert listed[0]["vast"] == str(archived)
