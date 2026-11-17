"""scripts/rebuild_from_vast.py: what it compares, how it reports, and that --list reads nothing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rebuild_from_vast as rfv  # noqa: E402


def _npz(path: Path, when=(2026, 1, 1, 0, 0, 0), **arrays) -> Path:
    """An .npz the way numpy writes one, stamped ``when`` as numpy stamps the wall clock."""
    import io
    import zipfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(value))
            archive.writestr(zipfile.ZipInfo(name + ".npy", date_time=when), buffer.getvalue())
    return path


def test_compare_reports_each_file_and_accepts_npz_by_content(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    for d in (new, old):
        d.mkdir()
        (d / "same.csv").write_text("a,b\n1,2\n")
    (new / "changed.csv").write_text("a\n1\n")
    (old / "changed.csv").write_text("a\n2\n")
    (old / "absent.csv").write_text("a\n")
    a = _npz(old / "tiles.npz", x=np.arange(3))
    # written later: the zip headers differ, the arrays do not
    b = _npz(new / "tiles.npz", when=(2026, 11, 17, 3, 0, 0), x=np.arange(3))
    assert b.read_bytes() != a.read_bytes()
    for d, digest in ((old, rfv._sha256(a)), (new, rfv._sha256(b))):
        (d / "meta.json").write_text(json.dumps({"asset_sha256": digest, "n": 3}))
    results = dict(
        rfv.compare(new, old, ["same.csv", "changed.csv", "absent.csv", "tiles.npz", "meta.json"])
    )
    assert results["same.csv"] == "identical"
    assert results["changed.csv"] == "DIFFERENT"
    assert results["absent.csv"] == "missing"
    assert results["tiles.npz"] == "same arrays"
    # meta.json records each archive's own sha256; the new one is read as the committed one
    assert results["meta.json"] == "same"


def test_npz_with_other_values_is_different(tmp_path):
    a = _npz(tmp_path / "old/x.npz", x=np.arange(3))
    _npz(tmp_path / "new/x.npz", x=np.arange(3) + 1)
    assert not rfv.same_npz(tmp_path / "new/x.npz", a)
    assert dict(rfv.compare(tmp_path / "new", tmp_path / "old", ["x.npz"]))["x.npz"] == (
        "DIFFERENT"
    )


def test_ignored_json_keys_are_set_aside_and_named(tmp_path):
    for d, value in (("new", "aaa"), ("old", "bbb")):
        (tmp_path / d).mkdir()
        (tmp_path / d / "manifest.json").write_text(
            json.dumps({"rescore": {"script_sha256": value, "crops": "/mnt/d/x"}, "cases": [1]})
        )
    plain = dict(rfv.compare(tmp_path / "new", tmp_path / "old", ["manifest.json"]))
    assert plain["manifest.json"] == "DIFFERENT"
    ignored = dict(
        rfv.compare(
            tmp_path / "new", tmp_path / "old", ["manifest.json"], ("rescore.script_sha256",)
        )
    )
    assert ignored["manifest.json"] == "same ignoring rescore.script_sha256"


def test_verdict_is_identical_only_when_every_file_is():
    assert rfv.verdict([("a.csv", "identical")]) == "identical"
    assert rfv.verdict([("a.csv", "identical"), ("b.npz", "same arrays")]) == (
        "identical (same arrays)"
    )
    assert rfv.verdict([("a.csv", "identical"), ("b.csv", "missing")]).startswith(
        "DIFFERENT (1 of 2 files: b.csv"
    )


def test_list_prints_every_table_without_reading_the_archive(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(rfv.MOUNT_ENV, str(tmp_path / "not_mounted"))
    assert rfv.main(["--list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert str(tmp_path / "not_mounted" / "BFS_paper_2026") in lines[0]
    assert [line.split("\t")[0] for line in lines[1:]] == [t.name for t in rfv.TABLES]
    for line, table in zip(lines[1:], rfv.TABLES, strict=True):
        assert line.split("\t")[2] == table.committed
        assert (ROOT / table.committed).is_dir(), table.committed


def test_every_covered_table_names_committed_files():
    for table in rfv.TABLES:
        names = rfv.committed_files(table)
        assert names, table.name
        for name in names:
            assert (ROOT / table.committed / name).is_file(), (table.name, name)


def test_an_unknown_table_is_refused():
    with pytest.raises(SystemExit):
        rfv.main(["--only", "no_such_table", "--list"])


def test_an_unmounted_archive_stops_before_running(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(rfv.MOUNT_ENV, str(tmp_path / "not_mounted"))
    assert rfv.main(["--out", str(tmp_path / "out")]) == 2
    assert "not a folder" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def _table(tmp_path, content: str) -> rfv.Table:
    committed = tmp_path / "repo/data/t"
    committed.mkdir(parents=True)
    (committed / "t.csv").write_text("a\n1\n")
    code = "import sys, pathlib; pathlib.Path(sys.argv[1], 't.csv').write_text(sys.argv[2])"
    return rfv.Table("t", ("Fig/x",), str(committed), ("t.csv",), (("-c", code, "{out}", content),))


@pytest.mark.parametrize(("content", "status"), [("a\n1\n", 0), ("a\n2\n", 1)])
def test_main_writes_under_out_compares_and_sets_the_exit_status(
    monkeypatch, tmp_path, capsys, content, status
):
    monkeypatch.setenv(rfv.MOUNT_ENV, str(tmp_path / "mount"))
    (tmp_path / "mount/BFS_paper_2026").mkdir(parents=True)
    monkeypatch.setattr(rfv, "TABLES", (_table(tmp_path, content),))
    monkeypatch.setattr(rfv, "REPO", tmp_path / "repo")
    out = tmp_path / "out"
    assert rfv.main(["--out", str(out)]) == status
    name, source, verdict = capsys.readouterr().out.strip().split("\t")
    assert (name, source) == ("t", "Fig/x")
    assert verdict.startswith("identical" if status == 0 else "DIFFERENT")
    assert (out / "t/t.csv").read_text() == content
    assert (out / "report.tsv").is_file()


def test_a_failing_stager_is_reported_as_different(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(rfv.MOUNT_ENV, str(tmp_path / "mount"))
    (tmp_path / "mount/BFS_paper_2026").mkdir(parents=True)
    table = _table(tmp_path, "")
    failing = rfv.Table(
        "t", table.sources, table.committed, table.files, (("-c", "raise SystemExit('no input')"),)
    )
    monkeypatch.setattr(rfv, "TABLES", (failing,))
    monkeypatch.setattr(rfv, "REPO", tmp_path / "repo")
    assert rfv.main(["--out", str(tmp_path / "out")]) == 1
    assert "could not re-derive: exit 1: no input" in capsys.readouterr().out
