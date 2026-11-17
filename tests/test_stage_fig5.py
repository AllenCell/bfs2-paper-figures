"""Staging Figure 5's BFS tracking arms from plain BFS projects."""

from __future__ import annotations

import csv
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from bfs_figures.library.bfs_run import BfsRunError, Project, load_handoff

tifffile = pytest.importorskip("tifffile")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import stage_fig5_from_run as fig5  # noqa: E402

DATA = ROOT / "data/lattice_tracking_2026-10-06"
CHAIN = "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
SCENE = "stitched_with_metadata_S0"
COMMIT = "8ec5ffe7531d538c0e854ba8fa830ca4bab93acb"


def write_project(root: Path, name: str, scenes=(0,), tracking: bytes = b'{"tracks": {}}') -> Path:
    """A `bfs batch --stages track` project: CSV, file list, masks, tracking output."""
    p = root / name
    (p / "configs").mkdir(parents=True)
    (p / "configs/processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\ntrack_bead_filter,True,track,x\n"
    )
    (p / "paths_csv").mkdir()
    with open(p / "paths_csv/file_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "scene_index", "valid", "selected", "tp_start", "tp_end"])
        for i in scenes:
            w.writerow([r"F:\Lattice\stitched_with_metadata", i, "True", "True", 100, 101])
    for i in scenes:
        masks = p / "segmented" / f"{CHAIN}_3d_flows" / f"stitched_with_metadata_S{i}"
        masks.mkdir(parents=True)
        for t in (100, 101):
            tifffile.imwrite(
                masks / f"stitched_with_metadata_S{i}_C1_T{t:04d}_cp_masks.tif",
                np.full((2, 4, 4), t, np.uint16),
                photometric="minisblack",
            )
        tracked = p / "tracked" / f"{CHAIN}_3d_flows_tracked" / f"stitched_with_metadata_S{i}"
        tracked.mkdir(parents=True)
        (tracked / "tracking_data.json").write_bytes(tracking)
    return p


def write_provenance(project: Path, name: str, **fields) -> Path:
    record = dict(
        stage="tracking",
        success=True,
        started_at="2026-10-22T09:01:49",
        git_commit=COMMIT,
        bfs2_version="2.37.2",
        request_params={"tracking_method": "hybrid"},
    )
    record.update(fields)
    path = project / "performance_reports/provenance_run" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return path


def write_handoff(run: Path, rows: list[tuple[str, str]]) -> None:
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["role", "cohort", "model", "input", "project", "scenes"])
        for model, project in rows:
            w.writerow(["track", "F5", model, "", project, ""])


def test_handoff_accepts_the_track_role(tmp_path):
    write_project(tmp_path, "p")
    write_handoff(tmp_path, [("rejoin_fix", "p")])
    [row] = load_handoff(tmp_path)
    assert row.role == "track" and row.model == "rejoin_fix"


def test_arm_project_needs_the_rejoin_arm_and_skips_an_absent_merge_arm(tmp_path):
    write_project(tmp_path, "p")
    write_handoff(tmp_path, [("rejoin_fix", "p")])
    rows = load_handoff(tmp_path)
    project, scene = fig5.arm_project(rows, "rejoin_fix")
    assert project.path == tmp_path / "p" and scene == SCENE
    assert fig5.arm_project(rows, "merge_fix") is None
    write_handoff(tmp_path, [("merge_fix", "p")])
    with pytest.raises(BfsRunError, match="no track row for cohort=F5 model=rejoin_fix"):
        fig5.arm_project(load_handoff(tmp_path), "rejoin_fix")


def test_arm_project_refuses_a_project_with_two_scenes(tmp_path):
    write_project(tmp_path, "p", scenes=(0, 1))
    write_handoff(tmp_path, [("rejoin_fix", "p")])
    with pytest.raises(BfsRunError, match=r"expected one scene, the file list selects \[0, 1\]"):
        fig5.arm_project(load_handoff(tmp_path), "rejoin_fix")


def test_tracking_folder_reads_batch_and_api_layouts_and_refuses_both(tmp_path):
    p = Project(write_project(tmp_path, "p"))
    batch = p.path / "tracked" / f"{CHAIN}_3d_flows_tracked" / SCENE
    assert fig5.tracking_folder(p, SCENE) == batch
    api = p.path / "tracked" / SCENE
    api.mkdir()
    (api / "tracking_data.json").write_text("{}")
    with pytest.raises(BfsRunError, match="found"):
        fig5.tracking_folder(p, SCENE)
    shutil.rmtree(batch)
    assert fig5.tracking_folder(p, SCENE) == api
    shutil.rmtree(api)
    with pytest.raises(BfsRunError, match="found none"):
        fig5.tracking_folder(p, SCENE)


def test_tracking_provenance_takes_the_newest_tracking_record(tmp_path):
    p = Project(write_project(tmp_path, "p"))
    with pytest.raises(BfsRunError, match="no tracking provenance"):
        fig5.tracking_provenance(p)
    write_provenance(p.path, "provenance_segmentation_run_a.json", stage="segmentation")
    old = write_provenance(p.path, f"{SCENE}/provenance_tracking_run_a.json")
    path, record = fig5.tracking_provenance(p)
    assert path == old and record["git_commit"] == COMMIT
    write_provenance(
        p.path,
        "provenance_tracking_run_b.json",
        started_at="2026-10-23T00:00:00",
        success=False,
        error_message="out of memory",
    )
    with pytest.raises(BfsRunError, match="the tracking run failed: out of memory"):
        fig5.tracking_provenance(p)


def test_run_receipt_records_the_commit_and_every_tracked_mask(tmp_path):
    p = Project(write_project(tmp_path, "p"))
    path = write_provenance(p.path, "provenance_tracking_run_a.json")
    record = json.loads(path.read_text())
    receipt = fig5.run_receipt(p, SCENE, path, record, {})
    assert receipt["code_sha"] == COMMIT and receipt["status"] == "complete"
    assert (
        receipt["provenance"] == "performance_reports/provenance_run/provenance_tracking_run_a.json"
    )
    assert [m["name"] for m in receipt["input_masks"]] == [
        f"{SCENE}_C1_T0100_cp_masks.tif",
        f"{SCENE}_C1_T0101_cp_masks.tif",
    ]
    assert receipt["input_masks"][0]["sha256"] != receipt["input_masks"][1]["sha256"]
    record["git_commit"] = None
    released = fig5.run_receipt(p, SCENE, path, record, {"release_commit": "abc123"})
    assert released["code_sha"] == "abc123"
    with pytest.raises(BfsRunError, match="recorded no git_commit"):
        fig5.run_receipt(p, SCENE, path, record, {})


def test_figure_checks_name_every_refusal_of_the_figure():
    clean = dict(
        exclusions_requiring_geometry_review=0,
        exact_reviewed_parent_daughter_links_correct=True,
        unreviewed_prediction_parents="",
    )
    assert fig5.figure_checks(clean, "BFS rejoin fix") == []
    bad = dict(
        exclusions_requiring_geometry_review=2,
        exact_reviewed_parent_daughter_links_correct=False,
        unreviewed_prediction_parents="12 40",
    )
    notes = fig5.figure_checks(bad, "BFS rejoin fix")
    assert len(notes) == 3 and all(
        n.startswith("BFS rejoin fix: Figure 5 will refuse") for n in notes
    )
    assert notes[2].endswith("12 40")


def test_stage_reproduces_the_published_rejoin_arm(tmp_path):
    """The archived tracking output, staged as a BFS project, gives the published arm exactly."""
    published = DATA / "rejoin_fix_full_2026-10-22"
    candidate = gzip.decompress((published / "candidate_tracking_data.json.gz").read_bytes())
    p = write_project(tmp_path, "track_F5_rejoin_fix", tracking=candidate)
    tracked = p / "tracked" / f"{CHAIN}_3d_flows_tracked" / SCENE
    shutil.copy(published / "tracking_mask_consistency.json", tracked)
    request = json.loads((published / "resolved_request.json").read_text())
    write_provenance(p, "provenance_tracking_run_a.json", request_params=request)
    write_handoff(tmp_path, [("rejoin_fix", p.name)])
    out = tmp_path / "stage"
    result = fig5.stage(load_handoff(tmp_path), out, tmp_path / "work", 1, {})
    assert result["figures"] == ["figure_5"] and result["datasets"] == [DATA.name]
    assert any("merge_fix_full_2026-10-21/ stays as published" in n for n in result["notes"])
    assert not any("will refuse" in n for n in result["notes"])
    staged = out / DATA.name / "rejoin_fix_full_2026-10-22"
    names = sorted(f.name for f in staged.iterdir())
    assert len(names) == 14
    for name in names:
        if name != "run_receipt.json":
            assert (staged / name).read_bytes() == (published / name).read_bytes(), name
    receipt = json.loads((staged / "run_receipt.json").read_text())
    assert receipt["code_sha"] == COMMIT and receipt["status"] == "complete"
    assert not (out / DATA.name / "merge_fix_full_2026-10-21").exists()
