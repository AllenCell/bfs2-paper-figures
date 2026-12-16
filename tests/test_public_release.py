"""Reading the public data release without a mount: listing, URLs, resumable downloads, layouts."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from bfs_figures.library import public_release as pr
from bfs_figures.library.data_locations import RELEASE_URI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rebuild_from_vast as rfv  # noqa: E402
import vast_assets as va  # noqa: E402

NS = "http://s3.amazonaws.com/doc/2006-03-01/"


def _page(keys, token=None) -> bytes:
    items = "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size></Contents>" for k, s in keys)
    more = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return f'<ListBucketResult xmlns="{NS}">{items}{more}</ListBucketResult>'.encode()


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_https_url_quotes_the_key_and_refuses_other_buckets():
    url = pr.https_url(RELEASE_URI + "raw_nd2/1/page@a b(1).nd2")
    assert url == (
        "https://allencell.s3.us-east-1.amazonaws.com/aics/bfs2_segmentation_tracking_datasets/"
        "raw_nd2/1/page%40a%20b%281%29.nd2"
    )
    with pytest.raises(ValueError):
        pr.https_url("s3://other/aics/x.tif")


def test_list_files_follows_continuation_and_skips_markers_and_siblings(monkeypatch):
    p = pr.PREFIX
    pages = {
        None: _page([(f"{p}A/", 0), (f"{p}A/x.tif", 5), (f"{p}AB/z.tif", 9)], token="t1"),
        "t1": _page([(f"{p}A/sub/y.csv", 7)]),
    }
    seen = []

    def urlopen(url):
        query = parse_qs(urlsplit(url).query)
        assert query["prefix"] == [f"{p}A"]
        token = query.get("continuation-token", [None])[0]
        seen.append(token)
        return _Reply(pages[token])

    monkeypatch.setattr(pr.urllib.request, "urlopen", urlopen)
    assert pr.list_files("A/") == [("A/x.tif", 5), ("A/sub/y.csv", 7)]
    assert seen == [None, "t1"]


def test_list_files_finds_a_single_file(monkeypatch):
    p = pr.PREFIX
    reply = _page([(f"{p}F/m.py", 3), (f"{p}F/m.py.bak", 4)])
    monkeypatch.setattr(pr.urllib.request, "urlopen", lambda url: _Reply(reply))
    assert pr.list_files("F/m.py") == [("F/m.py", 3)]


def test_fetch_downloads_only_what_is_missing_or_the_wrong_size(monkeypatch, tmp_path):
    (tmp_path / "kept.csv").write_bytes(b"12345")
    (tmp_path / "short.csv").write_bytes(b"1")
    bodies = {"u/kept": b"xxxxx", "u/short": b"abc", "u/new": b"hello"}
    asked = []

    def urlopen(url):
        asked.append(url)
        return _Reply(bodies[url])

    monkeypatch.setattr(pr.urllib.request, "urlopen", urlopen)
    jobs = [
        ("u/kept", tmp_path / "kept.csv", 5),
        ("u/short", tmp_path / "short.csv", 3),
        ("u/new", tmp_path / "deep/new.csv", 5),
    ]
    assert pr.fetch(jobs, workers=2) == (2, 8)
    assert sorted(asked) == ["u/new", "u/short"]
    assert (tmp_path / "kept.csv").read_bytes() == b"12345"
    assert (tmp_path / "short.csv").read_bytes() == b"abc"
    assert (tmp_path / "deep/new.csv").read_bytes() == b"hello"
    assert not list(tmp_path.rglob("*.part"))


def test_fetch_keeps_no_short_download_and_leaves_the_old_file(monkeypatch, tmp_path):
    (tmp_path / "x.csv").write_bytes(b"1")
    monkeypatch.setattr(pr.urllib.request, "urlopen", lambda url: _Reply(b"abc"))
    with pytest.raises(OSError, match="3 bytes arrived, 5 expected"):
        pr.fetch([("u/x", tmp_path / "x.csv", 5)])
    assert (tmp_path / "x.csv").read_bytes() == b"1"
    assert not list(tmp_path.rglob("*.part"))


def test_fetch_downloads_a_target_named_twice_once(monkeypatch, tmp_path):
    asked = []

    def urlopen(url):
        asked.append(url)
        return _Reply(b"ab")

    monkeypatch.setattr(pr.urllib.request, "urlopen", urlopen)
    assert pr.fetch([("u/a", tmp_path / "a", 2), ("u/a", tmp_path / "a", 2)]) == (1, 2)
    assert asked == ["u/a"]


def test_fetch_public_lays_sources_out_below_bfs_paper_2026(monkeypatch, tmp_path):
    table = rfv.Table("t", ("F/a", "F/b"), "data/x", (), ())
    listing = {"F/a": [("F/a/1.csv", 1)], "F/b": [("F/b/2.csv", 2)]}
    monkeypatch.setattr(rfv, "list_files", lambda source: listing[source])
    got = {}
    monkeypatch.setattr(rfv, "fetch", lambda jobs, workers: got.setdefault("jobs", jobs) and (0, 0))
    rfv.fetch_public([table, table], tmp_path)
    assert got["jobs"] == [
        (pr.https_url(RELEASE_URI + "F/a/1.csv"), tmp_path / "BFS_paper_2026/F/a/1.csv", 1),
        (pr.https_url(RELEASE_URI + "F/b/2.csv"), tmp_path / "BFS_paper_2026/F/b/2.csv", 2),
    ]


def test_fetch_public_refuses_a_source_the_release_does_not_hold(monkeypatch, tmp_path):
    table = rfv.Table("t", ("F/gone",), "data/x", (), ())
    monkeypatch.setattr(rfv, "list_files", lambda source: [])
    with pytest.raises(FileNotFoundError, match="F/gone"):
        rfv.fetch_public([table], tmp_path)


def test_recorded_copies_maps_workstation_paths_to_their_archive_copies(monkeypatch, tmp_path):
    record = tmp_path / "metadata.json"
    record.write_text(
        '{"a": {"sources": ["/mnt/f/run/x.tif", "/mnt/f/run/x.tif"]}, "b": [1, "/mnt/f/gone.tif"],'
        ' "c": "not a path"}'
    )
    copies = {
        "/mnt/f/run/x.tif": [
            rfv.ARCHIVE_ROOT + "\\F1\\run\\x.tif",
            rfv.ARCHIVE_ROOT + "\\F2\\run\\x.tif",
            rfv.ARCHIVE_ROOT + "_not_released\\F3\\run\\x.tif",
        ],
        "/mnt/f/gone.tif": [],
    }
    monkeypatch.setattr(rfv, "REPO", tmp_path)
    monkeypatch.setattr(
        rfv, "resolve", lambda token: type("L", (), {"vast": tuple(copies[token])})()
    )
    table = rfv.Table("t", (), "data/x", (), (), recorded=("metadata.json",))
    assert rfv.recorded_copies(table) == [("F1/run/x.tif", "F2/run/x.tif")]


def test_fetch_public_needs_one_copy_of_each_recorded_file(monkeypatch, tmp_path):
    table = rfv.Table("t", ("F/a",), "data/x", (), ())
    monkeypatch.setattr(rfv, "recorded_copies", lambda t: [("F1/x.tif", "F2/x.tif")])
    listing = {"F/a": [("F/a/1.csv", 1)], "F1/x.tif": [], "F2/x.tif": [("F2/x.tif", 4)]}
    monkeypatch.setattr(rfv, "list_files", lambda path: listing[path])
    got = {}
    monkeypatch.setattr(rfv, "fetch", lambda jobs, workers: got.setdefault("jobs", jobs) and (0, 0))
    rfv.fetch_public([table], tmp_path)
    assert [j[1] for j in got["jobs"]] == [
        tmp_path / "BFS_paper_2026/F/a/1.csv",
        tmp_path / "BFS_paper_2026/F2/x.tif",
    ]
    listing["F2/x.tif"] = []
    with pytest.raises(FileNotFoundError, match=r"F1/x\.tif, F2/x\.tif"):
        rfv.fetch_public([table], tmp_path)


def test_copy_public_takes_one_copy_expands_folders_and_skips_unreleased_rows(
    monkeypatch, tmp_path
):
    sha = "a" * 64

    def row(uri, status="archived", sha256=sha):
        return {"archive_status": status, "destination_s3_uri": uri, "sha256": sha256}

    rows = [
        {**row(RELEASE_URI + "F/x.tif;" + RELEASE_URI + "G/x.tif"), "bytes": "3"},
        {**row(RELEASE_URI + "F/s.ome.zarr", sha256=""), "bytes": "9", "recorded_sha256": ""},
        {**row("", status="archived"), "bytes": "1"},
        {**row(RELEASE_URI + "raw_nd2/1/a.nd2", status="fms"), "bytes": "1"},
    ]
    monkeypatch.setattr(
        va, "list_files", lambda f: [(f + "/.zattrs", 4), (f + "/0/0", 5)] if "zarr" in f else []
    )
    got = {}
    monkeypatch.setattr(va, "fetch", lambda jobs: got.setdefault("jobs", jobs) and (0, 0))
    va.copy_public(rows, tmp_path)
    assert got["jobs"] == [
        (pr.https_url(RELEASE_URI + "F/x.tif"), tmp_path / "F/x.tif", 3),
        (pr.https_url(RELEASE_URI + "F/s.ome.zarr/.zattrs"), tmp_path / "F/s.ome.zarr/.zattrs", 4),
        (pr.https_url(RELEASE_URI + "F/s.ome.zarr/0/0"), tmp_path / "F/s.ome.zarr/0/0", 5),
    ]
