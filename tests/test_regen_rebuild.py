"""Rebuilding figures from a regeneration run: staging, selection, comparison, report."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from bfs_figures.library import provenance, regen, regen_compare

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "rebuild_from_run", ROOT / "scripts/rebuild_from_run.py"
)
rebuild = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rebuild)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_run(
    tmp_path: Path, files: dict[str, bytes], *, stage="figures_stage", sums=True, info=True
):
    """A delivered run folder whose stage holds ``files`` (paths under data/)."""
    run = tmp_path / "20261108_test_run_v9.9.9"
    datasets: dict[str, dict[str, str]] = {}
    for rel, content in files.items():
        dataset, inner = rel.split("/", 1)
        target = run / stage / dataset / inner
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        datasets.setdefault(dataset, {})[inner] = digest(target)
    if sums:
        (run / stage / "STAGE.json").write_text(json.dumps({"schema": 1, "datasets": datasets}))
    if info:
        (run / "RUN_INFO.json").write_text(
            json.dumps(
                {
                    "run": "test_run",
                    "release": "v9.9.9",
                    "release_commit": "abc1234",
                    "image": "test/image",
                    "job": {
                        "workload": "01TEST",
                        "workload_url": "https://example.org/workload/01TEST",
                        "job_url": "https://example.org/job/01JOB",
                    },
                }
            )
        )
        (run / "REGEN_REPORT.md").write_text("# Regen report: test_run\n")
    return run


def test_unc_paths_translate_through_the_vast_mount(tmp_path, monkeypatch):
    monkeypatch.setenv(regen.MOUNT_ENV, str(tmp_path))
    unc = r"\\allen\aics\bfs\BFS_paper_2026_not_released\reproduction_runs\run1"
    expected = tmp_path / "BFS_paper_2026_not_released/reproduction_runs/run1"
    assert regen.unc_to_mount(unc) == expected
    assert regen.unc_to_mount("//allen/aics/bfs/x") == tmp_path / "x"
    assert regen.unc_to_mount(r"\\allen\aics\other\x") is None
    assert regen.unc_to_mount(r"\\allen\aics\bfs_archive\x") is None
    assert regen.unc_to_mount(r"\\allen\aics\bfs") == tmp_path
    monkeypatch.setenv(regen.MOUNT_ENV, str(tmp_path / "missing"))
    assert regen.unc_to_mount(unc) is None


def test_run_is_verified_against_its_recorded_checksums(tmp_path):
    run = make_run(tmp_path, {"figure4_overlays/a.csv": b"x,y\n1,2\n"})
    loaded = regen.load_run(str(run))
    assert loaded.name == "test_run" and loaded.kind == "beaker"
    assert loaded.verified == 1 and not loaded.unverified
    assert list(loaded.files()) == ["data/figure4_overlays/a.csv"]
    assert loaded.record()["workload_url"].endswith("01TEST")
    (run / "figures_stage/figure4_overlays/a.csv").write_bytes(b"x,y\n1,3\n")
    with pytest.raises(regen.RegenError, match="do not match"):
        regen.load_run(str(run))
    (run / "figures_stage/figure4_overlays/a.csv").unlink()
    (run / "figures_stage/figure4_overlays/b.csv").write_bytes(b"")
    with pytest.raises(regen.RegenError, match="not staged"):
        regen.load_run(str(run))


def test_older_stage_folder_and_sha256sums_are_accepted(tmp_path):
    run = make_run(
        tmp_path, {"figure4_overlays/a.csv": b"1\n"}, stage="stage", sums=False, info=False
    )
    (run / "stage/SHA256SUMS").write_text(
        f"{digest(run / 'stage/figure4_overlays/a.csv')}  figure4_overlays/a.csv\n"
    )
    loaded = regen.load_run(str(run))
    assert loaded.stage_dir.name == "stage" and loaded.verified == 1
    assert loaded.kind.startswith("workstation")


def test_run_without_stage_is_refused(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(regen.RegenError, match="assemble/stage"):
        regen.load_run(str(tmp_path / "run"))


def test_staged_files_must_be_declared_by_a_manifest(tmp_path):
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "overlays.yaml").write_text(
        "name: overlays\nlocal_paths: [data/figure4_overlays/]\n"
    )
    (manifests / "tables.yaml").write_text("name: tables\nlocal_path: data/tables/a.csv\n")
    for name in ("figure4_overlays", "tables", "undeclared"):
        (tmp_path / "data" / name).mkdir(parents=True)
    ok = {"data/figure4_overlays/x/a.npz": Path("a"), "data/tables/a.csv": Path("b")}
    assert regen.check_manifests(ok, tmp_path, manifests) == {
        "data/figure4_overlays/x/a.npz": ["overlays"],
        "data/tables/a.csv": ["tables"],
    }
    with pytest.raises(regen.RegenError, match="no manifest declares"):
        regen.check_manifests({"data/undeclared/a.csv": Path("c")}, tmp_path, manifests)
    with pytest.raises(regen.RegenError, match="not in data/"):
        regen.check_manifests({"data/figure4_overlay/a.csv": Path("d")}, tmp_path, manifests)
    assert regen.check_manifests({"data/new/a.csv": Path("e")}, tmp_path, manifests, allow_new=True)


def test_only_figures_reading_a_staged_dataset_are_selected():
    inputs = {
        "figure_2": [{"path": "data/figure2_matched/a.npz"}, {"path": "data/other/b.csv"}],
        "figure_5": [{"path": "data/lattice/c.csv"}],
        "figure_9": [{"path": "external:sha256:1234"}],
    }
    assert regen.figures_reading(inputs, {"figure2_matched"}) == {
        "figure_2": ["data/figure2_matched/a.npz"]
    }
    assert regen.figures_reading(inputs, {"figure2"}) == {}
    history = {"figure_2": {"versions": [{"inputs": [1]}, {"inputs": [2]}]}}
    assert regen.published_inputs(history) == {"figure_2": [2]}


def test_overlay_reports_what_each_staged_file_replaced(tmp_path):
    tree = tmp_path / "tree"
    (tree / "data/ds").mkdir(parents=True)
    (tree / "data/ds/same.csv").write_text("1")
    (tree / "data/ds/changed.csv").write_text("1")
    (tree / "data/ds/kept.csv").write_text("1")
    stage = tmp_path / "stage"
    stage.mkdir()
    for name, text in {"same.csv": "1", "changed.csv": "2", "new.csv": "3"}.items():
        (stage / name).write_text(text)
    files = {f"data/ds/{n}": stage / n for n in ("same.csv", "changed.csv", "new.csv")}
    rows = {r["path"].rsplit("/", 1)[1]: r["status"] for r in regen.overlay(tree, files)}
    assert rows == {"same.csv": "same", "changed.csv": "changed", "new.csv": "new"}
    assert (tree / "data/ds/changed.csv").read_text() == "2"
    assert regen.kept_files(tree, {"ds"}, files) == ["data/ds/kept.csv"]


def _pdf(path: Path, y: float, when: datetime) -> Path:
    figure, axis = plt.subplots(figsize=(2, 2))
    axis.plot([0, 1], [0, y])
    figure.savefig(path, metadata={"CreationDate": when})
    plt.close(figure)
    return path


def test_pdf_comparison_separates_metadata_pixels_and_drawing(tmp_path):
    first = _pdf(tmp_path / "a.pdf", 1, datetime(2026, 1, 1))
    later = _pdf(tmp_path / "b.pdf", 1, datetime(2026, 2, 1))
    changed = _pdf(tmp_path / "c.pdf", 0.5, datetime(2026, 1, 1))
    assert regen_compare.pdf_diff(first, first)["verdict"] == "identical"
    assert regen_compare.pdf_diff(first, later)["verdict"] == "identical except metadata"
    record = regen_compare.pdf_diff(first, changed, tmp_path / "diff", "fig")
    assert record["verdict"] == "differs"
    page = record["pages"][0]
    assert page["changed_pixels"] > 0 and page["max_abs_delta"] > 0
    assert (tmp_path / "diff" / page["diff_png"]).is_file()


def test_table_diff_counts_changed_cells():
    old = pd.DataFrame({"model": ["a", "b"], "ap": [0.5, 0.7], "n": [1, 2]})
    new = pd.DataFrame({"model": ["a", "b"], "ap": [0.5, 0.75], "n": [1, 2], "extra": [0, 0]})
    record = regen_compare.table_diff(old, new)
    assert record["rows_changed"] == 1 and record["cells_changed"] == 1
    assert record["columns_added"] == ["extra"] and not record["identical"]
    assert record["columns_changed"]["ap"]["max_abs_delta"] == pytest.approx(0.05)
    assert regen_compare.table_diff(old, old.copy())["identical"]


def test_provenance_records_the_regen_run_and_its_release(tmp_path, monkeypatch):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([{"name": "r1", "release": "v2.40.0", "release_commit": "af63165"}]))
    monkeypatch.setenv(provenance.REGEN_RUN_ENV, str(runs))
    provenance.reset_reads()
    record = json.loads(provenance.write_record("fig", tmp_path, {}).read_text())
    assert record["regen_runs"][0]["name"] == "r1"
    assert record["bfs"] == {"version": "2.40.0", "ref": "regen run r1", "commit": "af63165"}
    monkeypatch.delenv(provenance.REGEN_RUN_ENV)
    record = json.loads(provenance.write_record("fig", tmp_path, {}).read_text())
    assert "regen_runs" not in record


def test_default_output_folder_and_refusal_to_overwrite(tmp_path):
    class Args:
        out = None

    one = regen.Run(given="x", location=r"\\allen\aics\bfs\runs\a", path=tmp_path)
    two = regen.Run(given="y", location=r"\\allen\aics\bfs\runs\b", path=tmp_path)
    assert rebuild.destination(Args, [one]) == r"\\allen\aics\bfs\runs\a\figures_rebuild"
    assert rebuild.destination(Args, [one, two]).endswith("_figures_rebuild")
    assert rebuild.destination(Args, [one, two]).startswith("\\\\allen\\aics\\bfs\\runs\\2")
    occupied = tmp_path / "out"
    occupied.mkdir()
    (occupied / "x").write_text("")
    with pytest.raises(SystemExit, match="already holds files"):
        rebuild.writable_destination(str(occupied), tmp_path)
    assert (
        regen.relative_link(
            r"\\allen\aics\bfs\runs\a\REGEN_REPORT.md", r"\\allen\aics\bfs\runs\a\figures_rebuild"
        )
        == "../REGEN_REPORT.md"
    )


def test_change_report_summary(tmp_path):
    path = tmp_path / "change_report.csv"
    path.write_text(
        "quantity,published,republished,delta,changed\nap,1,1,0,False\nap,1,0.9,-0.1,True\n"
    )
    summary = rebuild.summarise_change_report(path)
    assert summary["rows"] == 2 and summary["changed_rows"] == 1
    assert summary["largest_changes"][0]["delta"] == "-0.1"


def test_rebuild_end_to_end_from_a_staged_run(tmp_path):
    """Stage the graphical abstract's own data as a run, rebuild it, and read the report back."""
    history = json.loads((ROOT / "figures/provenance/graphical_abstract.json").read_text())
    staged = [e["path"] for e in history["versions"][-1]["inputs"] if e["path"].startswith("data/")]
    assert staged, "the graphical abstract reads committed data"
    run = make_run(tmp_path, {p.removeprefix("data/"): (ROOT / p).read_bytes() for p in staged})
    out = tmp_path / "out"
    trees = set((ROOT / "regen/_work").glob("*/tree"))
    assert (
        rebuild.main(
            [
                str(run),
                "--figures",
                "graphical_abstract",
                "--out",
                str(out),
                "--no-tables",
                "--jobs",
                "1",
            ]
        )
        == 0
    )
    summary = json.loads((out / "rebuild.json").read_text())
    entry = summary["figures"][0]
    assert entry["figure"] == "graphical_abstract" and entry["runs"] == ["test_run"]
    # CI has no Arial, so a CI rebuild may differ from the published page; the drawing
    # is still compared and the inputs are the published ones.
    assert entry["verdict"] in {
        "identical",
        "identical except metadata",
        "pixel-identical",
        "differs",
    }
    assert entry["input_changes"] == []
    record = json.loads((out / "graphical_abstract/provenance.json").read_text())
    assert record["regen_runs"][0]["workload_url"] == "https://example.org/workload/01TEST"
    report = (out / "FIGURE_REBUILD_REPORT.md").read_text()
    assert "https://example.org/job/01JOB" in report and "REGEN_REPORT.md" in report
    sums = (out / "SHA256SUMS").read_text()
    assert (
        "./FIGURE_REBUILD_REPORT.md" in sums
        and "./graphical_abstract/graphical_abstract.pdf" in sums
    )
    assert set((ROOT / "regen/_work").glob("*/tree")) <= trees, "the worktree is removed"
