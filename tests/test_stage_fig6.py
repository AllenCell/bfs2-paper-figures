"""Staging Figure 6 (the Liberali organoid) from a BFS run folder: the workspace and the dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff

tifffile = pytest.importorskip("tifffile")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import stage_fig6_from_run as s  # noqa: E402

SCENE = "fused.ome_S0"
FRAMES = range(1, 3)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tif(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.full((2, 4, 4), value, np.uint16), photometric="minisblack")


def files(folder: Path, names: list[str]) -> Path:
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name)
    return folder


def bfs_project(root: Path, name: str, input: str, stages=("pre", "seg", "track")) -> Path:
    """A BFS project as run_arm.sh leaves it (C0 only, two frames)."""
    p = files(root / name, ["configs/processing_parameters.csv", "paths_csv/file_list.csv"])
    chain = s.INPUTS[input]
    for t in FRAMES:
        if "pre" in stages:
            tif(p / "preprocessed" / chain / SCENE / f"{SCENE}_C0_T{t:04d}.tif", t)
        if "seg" in stages:
            tif(
                p / "segmented" / f"{chain}_3d_flows" / SCENE / f"{SCENE}_C0_T{t:04d}_cp_masks.tif",
                t,
            )
    if "track" in stages:
        files(
            p,
            [
                "resources.json",
                "started_preprocess_segment.txt",
                "run_track.log",
                "DONE_track",
                f"tracked/{chain}_3d_flows_tracked/{SCENE}/tracking_data.json",
            ],
        )
        (p / "code_base_tracking.txt").write_text("172e3ef74 feat/mitotic-mask-correction\n")
    return p


def hoct_folder(root: Path, name: str) -> Path:
    p = files(root / name, ["RES/res_track.txt", "resources.json", "DONE_hoct"])
    (p / "frame_map.txt").write_text("".join(f"t{t - 1:03d} T{t:04d}\n" for t in FRAMES))
    return p


def fig6_run(root: Path) -> Path:
    rows = []

    def row(role, cohort, model, input, project):
        rows.append(dict(role=role, cohort=cohort, model=model, input=input, project=project))

    for input in s.INPUTS:
        bfs_project(root, f"arm_{input}", input)
        hoct_folder(root, f"hoct_{input}")
        for role, model in (("preprocess", ""), ("segment", "liberali_cpsam_v5"), ("track", "bfs")):
            row(role, "F6", model, input, f"arm_{input}")
        row("track", "F6", "hoct", input, f"hoct_{input}")
        for tracker in ("bfs", "hoct"):
            files(
                root / f"timing_{tracker}_{input}", ["resources.json", f"idle_before_{tracker}.txt"]
            )
            row("track", "F6-timing", tracker, input, f"timing_{tracker}_{input}")
    for sample, role in (("denoise_1_20", "preprocess"), ("seg_dn_1_20", "segment")):
        files(root / sample, ["resources.json", "run.log"])
        row(role, "F6-timing", "", sample, sample)
    for name in ("b4", "b7_override"):
        files(root / name, ["tracked/x/tracking_data.json"])
        row("track", "F6-curation", "bfs", name, name)
    files(root / "cal", ["segmented/m.tif"])
    row("segment", "F6-calibration", "", "raw_cp0_t150", "cal")
    files(root / "gold_masks", ["segmented/m.tif"])
    row("reference", "F6", "gold", "masks", "gold_masks")
    files(root / "gold_divisions", ["gold_v7_divisions.json"])
    row("reference", "F6", "gold", "divisions", "gold_divisions")
    files(root / "founders", ["founder_reference.json"])
    row("reference", "F6", "founders", "reviewed", "founders")
    files(root / "curated", ["lineage.csv"])
    row("reference", "F6", "curated", "lineage", "curated")
    with open(root / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project", "scenes"])
        w.writeheader()
        w.writerows(dict(r, scenes="") for r in rows)
    return root


def published(root: Path, names: dict[str, str]) -> Path:
    """A published dataset folder: the given files, analysis_source.zip and receipt.json."""
    root.mkdir(parents=True)
    with zipfile.ZipFile(root / "analysis_source.zip", "w") as z:
        z.writestr("run_all.py", "print('pipeline')\n")
        z.writestr("lib/core.py", "")
    for name, text in names.items():
        (root / name).write_text(text)
    receipt = dict(figure="figure_6", status="final", source_revision="v9", pending=[], files={})
    receipt["files"] = {p.name: sha(p) for p in sorted(root.iterdir())}
    (root / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return root


@pytest.fixture
def small(monkeypatch, tmp_path):
    monkeypatch.setattr(s, "FRAMES", FRAMES)
    monkeypatch.setattr(s, "PUBLISHED", published(tmp_path / "published", {"cost.csv": "a\n"}))
    return tmp_path


def test_load_handoff_accepts_track_and_reference_rows(small):
    rows = load_handoff(fig6_run(small / "run"))
    assert {r.role for r in rows} == {"preprocess", "segment", "track", "reference"}


def test_workspace_lays_the_run_out_as_the_organoid_project(small):
    run = fig6_run(small / "run")
    project = s.build_workspace(load_handoff(run), small / "work")
    arms = project / s.ARMS
    for input, chain in s.INPUTS.items():
        arm = arms / f"fig6_ft_{input}"
        assert (arm / "DONE_track").resolve() == (run / f"arm_{input}/DONE_track").resolve()
        assert (arm / "preprocessed").resolve() == (run / f"arm_{input}/preprocessed").resolve()
        image = arm / "preprocessed" / chain / SCENE / f"{SCENE}_C0_T0002.tif"
        mask = arm / "segmented" / f"{chain}_3d_flows" / SCENE / f"{SCENE}_C0_T0002_cp_masks.tif"
        hoct = arms / f"hoct_ft_{input}"
        assert (hoct / "stage/images/t001.tif").resolve() == image.resolve()
        assert (hoct / "stage/masks/t001.tif").resolve() == mask.resolve()
        timing = project / s.REGEN / f"timing_idle/hoct_ft_{input}/idle_before_hoct.txt"
        assert timing.is_file()
    assert (arms / "code_base_tracking.txt").read_text().startswith("172e3ef74")
    assert (project / "sweeps/ablation/cal_raw_cp0_t150/segmented/m.tif").is_file()
    assert (project / s.WORKSPACE["gold_divisions"]).read_text() == "gold_v7_divisions.json"
    assert (project / s.WORKSPACE["curated"] / "lineage.csv").is_file()
    pipeline = project / s.WORKSPACE["pipeline"]
    assert (pipeline / "run_all.py").read_text() == "print('pipeline')\n"
    assert (pipeline / "timing/denoise_1_20/resources.json").is_file()
    assert (pipeline / "timing/seg_dn_1_20/run.log").is_file()
    assert (project / "sweeps/divfix/score_div.py").read_bytes() == (
        SCRIPTS / "fig6_reference/score_div.py"
    ).read_bytes()
    assert (project / "analysis/verify_override_run.py").is_file()


def test_workspace_takes_images_and_masks_from_their_own_projects(small):
    run = fig6_run(small / "run")
    for input in s.INPUTS:
        bfs_project(run, f"pre_{input}", input, stages=("pre",))
    rows = [
        r.replace("arm_dn,", "pre_dn,") if r.startswith("preprocess,F6,,dn") else r
        for r in (run / "handoff.csv").read_text().splitlines()
    ]
    (run / "handoff.csv").write_text("\n".join(rows) + "\n")
    project = s.build_workspace(load_handoff(run), small / "work")
    arm = project / s.ARMS / "fig6_ft_dn"
    assert (arm / "preprocessed").resolve() == (run / "pre_dn/preprocessed").resolve()
    assert (arm / "segmented").resolve() == (run / "arm_dn/segmented").resolve()


def test_workspace_takes_a_re_tracked_arm_from_a_tracking_only_project(small):
    run = fig6_run(small / "run")
    retracked = bfs_project(run, "retrack_dn", "dn", stages=("track",))
    (retracked / "configs/processing_parameters.csv").write_text("re-tracked")
    rows = [
        r.replace("arm_dn,", "retrack_dn,") if r.startswith("track,F6,bfs,dn") else r
        for r in (run / "handoff.csv").read_text().splitlines()
    ]
    (run / "handoff.csv").write_text("\n".join(rows) + "\n")
    project = s.build_workspace(load_handoff(run), small / "work")
    arm = project / s.ARMS / "fig6_ft_dn"
    assert (arm / "configs/processing_parameters.csv").read_text() == "re-tracked"
    assert (arm / "segmented").resolve() == (run / "arm_dn/segmented").resolve()
    assert (project / s.ARMS / "hoct_ft_dn/stage/masks/t000.tif").resolve() == (
        run / "arm_dn/segmented" / f"{s.INPUTS['dn']}_3d_flows" / SCENE
    ).resolve() / f"{SCENE}_C0_T0001_cp_masks.tif"


def test_workspace_refuses_a_hoct_run_on_other_inputs(small):
    run = fig6_run(small / "run")
    stage = run / "hoct_dn/stage/images"
    stage.mkdir(parents=True)
    other = run / "elsewhere.tif"
    tif(other, 9)
    (stage / "t000.tif").symlink_to(other)
    with pytest.raises(BfsRunError, match="not the BFS arm"):
        s.build_workspace(load_handoff(run), small / "work")


def test_workspace_refuses_a_frame_map_that_misses_frames(small):
    run = fig6_run(small / "run")
    (run / "hoct_raw/frame_map.txt").write_text("t000 T0001\n")
    with pytest.raises(BfsRunError, match="frame_map"):
        s.build_workspace(load_handoff(run), small / "work")


def test_workspace_refuses_an_arm_without_its_run_records(small):
    run = fig6_run(small / "run")
    (run / "arm_raw/DONE_track").unlink()
    with pytest.raises(BfsRunError, match="DONE_track"):
        s.build_workspace(load_handoff(run), small / "work")


def test_workspace_refuses_arms_tracked_by_different_code(small):
    run = fig6_run(small / "run")
    (run / "arm_raw/code_base_tracking.txt").write_text("e003064fc\n")
    with pytest.raises(BfsRunError, match="code_base_tracking"):
        s.build_workspace(load_handoff(run), small / "work")


def test_workspace_refuses_a_pipeline_archive_that_is_not_the_published_one(small):
    (s.PUBLISHED / "analysis_source.zip").write_bytes(b"changed")
    with pytest.raises(BfsRunError, match="receipt"):
        s.build_workspace(load_handoff(fig6_run(small / "run")), small / "work")


def test_one_refuses_duplicate_and_scene_rows(small):
    run = fig6_run(small / "run")
    text = (run / "handoff.csv").read_text()
    (run / "handoff.csv").write_text(text + "reference,F6,curated,lineage,curated,\n")
    with pytest.raises(BfsRunError, match="found 2"):
        s.one(load_handoff(run), "reference", "F6", "curated", "lineage")
    (run / "handoff.csv").write_text(text.replace("b4,b4,", "b4,b4,0"))
    with pytest.raises(BfsRunError, match="one scene"):
        s.one(load_handoff(run), "track", "F6-curation", "bfs", "b4")


def pipeline_output(root: Path, data: dict[str, str]) -> Path:
    for name, text in data.items():
        (root / "data" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "data" / name).write_text(text)
    for name in ("figure/fig.pdf", "figure/fig.svg", *s.DOCS):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    return root


def test_collect_stages_bfs_derived_files_and_a_receipt_over_the_whole_dataset(small, monkeypatch):
    names = {n: n for n in ("figure_6.pdf", "figure_6.svg", *s.DOCS)}
    names |= {"cost.csv": "a\n", "seg_summary.csv": "old\n", "code_manifest.csv": "code\n"}
    names |= {"gold_v7_divisions.json": "gold"}
    monkeypatch.setattr(s, "PUBLISHED", published(small / "pub2", names))
    out = pipeline_output(
        small / "v9",
        {"cost.csv": "a\n", "seg_summary.csv": "new\n", "code_manifest.csv": "other\n"},
    )
    staged, notes = s.collect(out, small / "stage")
    target = small / "stage" / s.DATASET
    assert sorted(staged) == sorted(
        ["figure_6.pdf", "figure_6.svg", *s.DOCS, "cost.csv", "seg_summary.csv", "receipt.json"]
    )
    assert not (target / "code_manifest.csv").exists()
    assert (target / "figure_6.pdf").read_text() == "figure/fig.pdf"
    receipt = json.loads((target / "receipt.json").read_text())
    assert receipt["status"] == "final" and set(receipt["files"]) == set(names) | {
        "analysis_source.zip"
    }
    assert receipt["files"]["seg_summary.csv"] == sha(target / "seg_summary.csv")
    assert receipt["files"]["code_manifest.csv"] == sha(s.PUBLISHED / "code_manifest.csv")
    assert "figure_6.pdf" in notes[0] and "seg_summary.csv" in notes[0]
    assert "cost.csv," not in notes[0].split("not staged")[0]


def test_collect_refuses_an_output_the_published_dataset_does_not_hold(small, monkeypatch):
    names = {n: n for n in ("figure_6.pdf", "figure_6.svg", *s.DOCS)} | {"cost.csv": "a\n"}
    monkeypatch.setattr(s, "PUBLISHED", published(small / "pub2", names))
    out = pipeline_output(small / "v9", {"cost.csv": "a\n", "new_table.csv": "x\n"})
    with pytest.raises(SystemExit, match=r"new_table\.csv"):
        s.collect(out, small / "stage")


def test_collect_refuses_a_missing_output(small, monkeypatch):
    names = {n: n for n in ("figure_6.pdf", "figure_6.svg", *s.DOCS)} | {"seg_summary.csv": "x"}
    monkeypatch.setattr(s, "PUBLISHED", published(small / "pub2", names))
    with pytest.raises(SystemExit, match=r"seg_summary\.csv"):
        s.collect(pipeline_output(small / "v9", {}), small / "stage")


def test_runtime_pins_every_package_the_published_build_recorded():
    pins = dict(p.split("==") for p in s.RUNTIME)
    published_versions = s.ROOT / "data" / s.DATASET / "runtime_versions.csv"
    with open(published_versions, newline="") as f:
        for r in csv.DictReader(f):
            assert pins[r["package"]] == r["version"], r["package"]
    assert set(s.NOT_STAGED) <= set(
        json.loads((s.ROOT / "data" / s.DATASET / "receipt.json").read_text())["files"]
    )


def test_workspace_is_where_the_published_pipeline_reads():
    published = s.ROOT / "data" / s.DATASET
    receipt = json.loads((published / "receipt.json").read_text())
    assert receipt["source_revision"].endswith("/" + s.WORKSPACE["pipeline"])
    with zipfile.ZipFile(published / "analysis_source.zip") as z:
        config = z.read("config.py").decode()
    assert f'PUB_REGEN = ROOT / "{s.ARMS}"' in config
    assert f'REGEN = ROOT / "{s.ARMS}"' in config
    assert f'ROOT / "{s.REGEN}/timing_idle"' in config


def test_collect_refuses_a_run_on_other_hand_annotation(small, monkeypatch):
    gold = "file,source,sha256\ngold_v7_divisions.json,/x/gold_v7_divisions.json,aaa\n"
    names = {n: n for n in ("figure_6.pdf", "figure_6.svg", *s.DOCS)} | {"gold_inputs.csv": gold}
    monkeypatch.setattr(s, "PUBLISHED", published(small / "pub2", names))
    moved = gold.replace("/x/", "/work/project/")
    staged, _ = s.collect(pipeline_output(small / "v9", {"gold_inputs.csv": moved}), small / "a")
    assert "gold_inputs.csv" not in staged
    changed = moved.replace("aaa", "bbb")
    with pytest.raises(SystemExit, match=r"gold_inputs\.csv"):
        s.collect(pipeline_output(small / "v9b", {"gold_inputs.csv": changed}), small / "b")
    assert not (small / "b").exists()
