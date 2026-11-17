"""Regression checks for input attribution and full-content identity."""

import hashlib
from pathlib import Path

import pytest

from bfs_figures.library import provenance


def test_manifest_paths_match_components_and_choose_most_specific(tmp_path, monkeypatch):
    module = tmp_path / "src/bfs_figures/library/provenance.py"
    manifests = module.parent.parent / "manifests"
    manifests.mkdir(parents=True)
    monkeypatch.setattr(provenance, "__file__", str(module))
    for name, local in {
        "broad": "data/caax",
        "nested": "data/caax/stages",
        "exact": "data/exact.csv",
    }.items():
        (manifests / f"{name}.yaml").write_text(f"title: {name}\nlocal_path: {local}\n")

    def matched(local):
        return [r["manifest"] for r in provenance._manifests_for([str(tmp_path / local)])]

    assert matched("data/caax/table.csv") == ["broad"]
    assert matched("data/caax/stages/table.csv") == ["nested"]
    assert matched("data/caax_backup/table.csv") == []
    assert matched("data/exact.csv") == ["exact"]
    assert matched("data/exact.csv.bak") == []


def test_hash_covers_changes_past_64_mib(tmp_path):
    path = tmp_path / "large.bin"
    prefix = b"\0" * (64 * 1024 * 1024)
    path.write_bytes(prefix + b"a")
    before = provenance._sha256(path)
    with path.open("r+b") as stream:
        stream.seek(len(prefix))
        stream.write(b"b")
    assert provenance._sha256(path) != before
    assert provenance._sha256(path) == hashlib.sha256(prefix + b"b").hexdigest()[:16]


def test_serialized_inputs_hide_checkout_and_external_locations(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    data = root / "data/table.csv"
    data.parent.mkdir(parents=True)
    data.write_text("data")
    external = tmp_path / "private-experiment.csv"
    external.write_text("external data")
    monkeypatch.setattr(provenance, "__file__", str(root / "src/bfs_figures/library/provenance.py"))
    provenance.reset_reads()
    provenance.record_read(data)
    provenance.record_read(external)
    rows = provenance.reads()
    assert rows[0]["path"] == "data/table.csv"
    assert rows[1]["path"] == f"external:sha256:{rows[1]['sha256']}"
    old = r"C:\Users\someone\old-checkout\data\table.csv"
    assert provenance.public_input_path(old, rows[0]["sha256"]) == "data/table.csv"
    assert (
        provenance.public_input_path(old, "different-digest") == "external:sha256:different-digest"
    )
    provenance.reset_reads()


def test_bfs_version_omits_private_checkout(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv(provenance.BFS_CHECKOUT_ENV, str(tmp_path))
    monkeypatch.setattr(
        provenance,
        "_git",
        lambda _, command, *args: '{".": "2.0"}' if command == "show" else "abc123",
    )
    assert provenance._bfs_version() == {"version": "2.0", "ref": "origin/main", "commit": "abc123"}


@pytest.mark.parametrize("legacy", ["/mnt/c/old/data/table.csv", "C:/old/data/table.csv"])
def test_legacy_paths_from_either_os_require_content_match(tmp_path, monkeypatch, legacy):
    """Historical Linux paths must not become relative paths on Windows."""
    data = tmp_path / "data/table.csv"
    data.parent.mkdir()
    data.write_bytes(b"recorded input")
    monkeypatch.setattr(
        provenance, "__file__", str(tmp_path / "src/bfs_figures/library/provenance.py")
    )
    assert provenance.public_input_path(legacy, provenance._sha256(data)) == "data/table.csv"
    assert provenance.public_input_path(legacy, "mismatch") == "external:sha256:mismatch"
    data.unlink()
    assert provenance.public_input_path(legacy, "missing") == "external:sha256:missing"


def test_source_producer_revision_is_reset_between_figures(monkeypatch):
    from bfs_figures.library import provenance

    monkeypatch.delenv("BFS_REPO", raising=False)
    provenance.reset_reads()
    provenance.record_data_producer(commit="96dde40f", ref="validated lattice run")
    assert provenance._bfs_version() == {
        "commit": "96dde40f",
        "ref": "validated lattice run",
        "version": None,
    }
    provenance.reset_reads()
    assert provenance._bfs_version() == {"commit": None, "ref": None, "version": None}


def test_panel_producer_does_not_claim_the_whole_figure(tmp_path, monkeypatch):
    import json

    monkeypatch.delenv("BFS_REPO", raising=False)
    provenance.reset_reads()
    provenance.record_data_producer(commit="2f8bea61", ref="throughput", panel="ladder")
    output = tmp_path / "figure.pdf"
    output.write_bytes(b"pdf")
    record = json.loads(provenance.write_record("figure_x", tmp_path, {"pdf": output}).read_text())
    assert record["bfs"] == {"commit": None, "ref": None, "version": None}
    assert record["panel_producers"] == {
        "ladder": {"commit": "2f8bea61", "ref": "throughput", "version": None}
    }
    provenance.reset_reads()
    assert provenance._PANEL_PRODUCERS == {}


def test_historical_s6_input_is_declared_by_its_own_manifest():
    import yaml

    repo = Path(provenance.__file__).resolve().parents[3]
    table = repo / "data/performance/results_august_2026.csv"
    (record,) = provenance._manifests_for([str(table)])
    assert record["manifest"] == "performance_benchmark_august_2026"
    manifest = yaml.safe_load(
        (repo / "src/bfs_figures/manifests/performance_benchmark_august_2026.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["related_figures"] == ["historical_supp_figure_6"]
    assert manifest["sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    with table.open(encoding="utf-8") as stream:
        header = stream.readline().strip().split(",")
        assert sum(1 for _ in stream) == manifest["n_rows"]
    assert list(manifest["columns"]) == header
