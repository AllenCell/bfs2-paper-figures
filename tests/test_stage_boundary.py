"""Staging the S3/S5 boundary-alignment data from a plain BFS run folder."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff
from bfs_figures.workflows.production import boundary_alignment as ba

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("scipy")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
stager = pytest.importorskip("stage_boundary_from_run")

PLATE = {
    "F2-H": "h2b_high.nd2",
    "F2-L": "h2b_low.nd2",
    "F3-H": "caax_high.nd2",
    "F3-L": "caax_low.nd2",
}
CHANNEL = {"F2": 1, "F3": 0}
CHAINS = stager.CHAINS


def scene(cohort: str, index: int) -> str:
    return f"{Path(PLATE[cohort]).stem}_S{index}"


def write_project(root: Path, name: str, cohort: str, scenes: set[int]) -> Path:
    p = root / name
    (p / "configs").mkdir(parents=True)
    (p / "configs/processing_parameters.csv").write_text("Parameter,Value\nvoxel_z_um,0.5\n")
    (p / "paths_csv").mkdir()
    with open(p / "paths_csv/file_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "scene_index", "selected"])
        for i in sorted(scenes):
            w.writerow([f"\\\\allen\\data\\{PLATE[cohort]}", i, "True"])
    return p


def boundary_run(root: Path, before: bool = True, chain_of: dict | None = None) -> Path:
    """A run with every project the stager reads, holding empty placeholder files."""
    run = root / "run"
    rows = []
    for cohort in PLATE:
        ch = CHANNEL[cohort[:2]]
        number = int(cohort[1])
        scenes = {stager.parse_stack(s)[1] for s in ba.SUBSET[number] if s.startswith(cohort)}
        pre = write_project(run, f"pre_{cohort}", cohort, scenes)
        for i in scenes:
            for chain in CHAINS.values():
                d = pre / "preprocessed" / chain / scene(cohort, i)
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{scene(cohort, i)}_C{ch}_T0001.tif").write_bytes(b"")
        rows.append(dict(role="preprocess", cohort=cohort, model="", input="", project=pre.name))
        labels = list(CHAINS) + (
            [f"{c}{stager.BEFORE}" for c in CHAINS] if cohort[:2] == "F3" else []
        )
        if not before:
            labels = list(CHAINS)
        for model in ba.MODELS:
            for label in labels:
                q = write_project(run, f"seg_{cohort}_{model}_{label}", cohort, scenes)
                chain = (chain_of or {}).get(label, CHAINS[label.removesuffix(stager.BEFORE)])
                for i in scenes:
                    d = q / "segmented" / f"{chain}_3d_flows" / scene(cohort, i)
                    d.mkdir(parents=True)
                    (d / f"{scene(cohort, i)}_C{ch}_T0001_cp_masks.tif").write_bytes(b"")
                rows.append(
                    dict(role="segment", cohort=cohort, model=model, input=label, project=q.name)
                )
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project"])
        w.writeheader()
        w.writerows(rows)
    return run


def test_stager_is_registered_and_its_metric_is_the_published_one():
    import stage_from_run

    assert stage_from_run.STAGERS["supp_figure_5"] == "stage_boundary_from_run"
    metric = stager.VENDOR / "boundary_alignment_metric.py"
    assert hashlib.sha256(metric.read_bytes()).hexdigest() == stager.METRIC_SHA256
    assert (stager.VENDOR / "run_matched_benchmark.py").is_file()


def test_build_maps_every_boundary_stack_onto_its_projects(tmp_path):
    run = boundary_run(tmp_path)
    manifest, preharm, records = stager.build(load_handoff(run))
    assert [e["stack"] for e in manifest] == [*ba.SUBSET[2], *ba.SUBSET[3]]
    by_stack = {e["stack"]: e for e in manifest}
    nuc, cell = by_stack["F2-L-S21"], by_stack["F3-H-S07"]
    assert (nuc["group"], nuc["channel"], cell["channel"]) == ("F2-L", "nuclei", "membrane")
    assert nuc["raw"].endswith(f"Raw_Crop/{scene('F2-L', 21)}/{scene('F2-L', 21)}_C1_T0001.tif")
    s7 = scene("F3-H", 7)
    assert cell["restored"].endswith(f"{CHAINS['restored']}/{s7}/{s7}_C0_T0001.tif")
    assert sorted(cell["predictions"]) == sorted(f"{m}_{i}" for m in ba.MODELS for i in CHAINS)
    assert cell["reference"] == cell["predictions"]["cpdino_restored"]
    assert "seg_F3-H_cpsam_raw/segmented/Raw_Crop_3d_flows" in cell["predictions"]["cpsam_raw"]
    # the pre-harmonisation manifest is the Figure 3 entries with the before masks
    assert [e["stack"] for e in preharm] == list(ba.SUBSET[3])
    before = preharm[[e["stack"] for e in preharm].index("F3-H-S07")]
    assert before["reference"] == cell["reference"]
    assert "seg_F3-H_cpsam_raw_before_harmonization/" in before["predictions"]["cpsam_raw"]
    # reference records follow the studies' record order and carry the ND2 spacing
    assert [r["id"] for r in records[3]] == list(stager.STACK_ORDER[3])
    record = records[2][0]
    assert record["id"] == "F2-H-S24" and record["spacing_zyx_um"] == [0.5, 0.161888, 0.161888]
    assert set(record["layers"]) == {"raw_image", "h2b_denoised", "reference"}
    assert records[3][1]["power"] == "low" and "caax_denoised" in records[3][1]["layers"]


def test_build_needs_the_masks_before_harmonization(tmp_path):
    run = boundary_run(tmp_path, before=False)
    with pytest.raises(BfsRunError, match="raw_before_harmonization"):
        stager.build(load_handoff(run))


def test_build_refuses_masks_segmented_from_another_chain(tmp_path):
    run = boundary_run(tmp_path, chain_of={"raw_before_harmonization": CHAINS["restored"]})
    with pytest.raises(BfsRunError, match="raw_before_harmonization masks are in"):
        stager.build(load_handoff(run))


def blobs(shape, centres, size, labels):
    a = np.zeros(shape, np.uint16)
    for (z, y, x), lab in zip(centres, labels, strict=True):
        a[z : z + size[0], y : y + size[1], x : x + size[2]] = lab
    return a


def test_reference_rows_match_the_scorers_table_layout(tmp_path):
    shape, size = (12, 96, 96), (10, 22, 22)
    ref = blobs(shape, [(1, 12, 12), (1, 12, 56), (1, 56, 30)], size, [1, 2, 3])
    pred = blobs(shape, [(1, 12, 12), (1, 12, 56)], size, [7, 4])  # 3 missed, ids renumbered
    rng = np.random.default_rng(0)
    paths = {}
    for name, array in {
        "raw": rng.integers(100, 200, shape, dtype=np.uint16),
        "restored": rng.integers(100, 200, shape, dtype=np.uint16),
        "ref": ref,
        "pred": pred,
    }.items():
        paths[name] = tmp_path / f"{name}.tif"
        tifffile.imwrite(paths[name], array)
    predictions = {f"{m}_{i}": str(paths["pred"]) for m in ba.MODELS for i in CHAINS}
    predictions["cpdino_restored"] = str(paths["ref"])
    record = dict(
        id="F3-L-S08",
        figure=3,
        power="low",
        spacing_zyx_um=[0.5, 0.1625, 0.1625],
        layers=dict(
            raw_image=dict(path=str(paths["raw"])),
            caax_denoised=dict(path=str(paths["restored"])),
            reference=dict(path=str(paths["ref"])),
        ),
        predictions=predictions,
    )
    rows = stager.reference_rows(record, tmp_path / "work")
    published = REPO / "data" / stager.REFERENCE_TABLE.format(n=3)
    assert list(rows.columns) == list(pd.read_csv(published, nrows=1).columns)
    assert len(rows) == 3 * 8 and rows.retained.all()
    assert rows.variant.eq("cell_by_nuclei_expand").all() and rows.figure.eq(3).all()
    own = rows[rows.self_reference]
    assert len(own) == 3 and own.best_iou.eq(1).all() and own.model.eq("cpdino").all()
    other = rows[(rows.model == "cpsam") & (rows.input == "raw")].set_index("gt_label")
    # an undetected object keeps the scorers' argmax id (the first prediction) at IoU 0
    assert other.best_prediction_id.to_dict() == {1: 7, 2: 4, 3: 4}
    assert other.best_iou.to_dict() == {1: 1.0, 2: 1.0, 3: 0.0}
    assert other.detected_at_05.to_dict() == {1: True, 2: True, 3: False}
    assert rows.z_um.round(6).eq(2.75).all()  # planes 1-10: centroid 5.5 at 0.5 um


def test_reference_rows_redo_a_cached_reference_made_from_another_raw_image(tmp_path):
    shape, size = (12, 96, 96), (10, 22, 22)
    ref = blobs(shape, [(1, 12, 12), (1, 12, 56)], size, [1, 2])
    paths = {name: tmp_path / f"{name}.tif" for name in ("raw", "restored", "ref")}
    tifffile.imwrite(paths["raw"], np.full(shape, 100, np.uint16))
    tifffile.imwrite(paths["restored"], np.full(shape, 100, np.uint16))
    tifffile.imwrite(paths["ref"], ref)
    record = dict(
        id="F3-L-S08",
        figure=3,
        power="low",
        spacing_zyx_um=[0.5, 0.1625, 0.1625],
        layers=dict(
            raw_image=dict(path=str(paths["raw"])),
            caax_denoised=dict(path=str(paths["restored"])),
            reference=dict(path=str(paths["ref"])),
        ),
        predictions={f"{m}_{i}": str(paths["ref"]) for m in ba.MODELS for i in CHAINS},
    )
    first = stager.reference_rows(record, tmp_path / "work")
    tifffile.imwrite(paths["raw"], np.full(shape, 200, np.uint16))
    second = stager.reference_rows(record, tmp_path / "work")
    assert first.background_mean.eq(100).all() and second.background_mean.eq(200).all()
    meta = json.loads((tmp_path / "work/analysis/reference/F3-L-S08/metadata.json").read_text())
    assert meta["raw_sha256"] == hashlib.sha256(paths["raw"].read_bytes()).hexdigest()


def test_gpu_devices_refuses_a_list_that_names_no_gpu(monkeypatch):
    monkeypatch.setenv("BFS_FIGURES_GPUS", " 0, 1 ,")
    assert stager.gpu_devices() == ["0", "1"]
    monkeypatch.delenv("BFS_FIGURES_GPUS")
    assert stager.gpu_devices() == ["0"]
    monkeypatch.setenv("BFS_FIGURES_GPUS", " , ")
    with pytest.raises(BfsRunError, match="names no GPU"):
        stager.gpu_devices()


def test_plan_jobs_repeats_the_published_runs(tmp_path):
    image = tmp_path / "restored.tif"
    tifffile.imwrite(image, np.zeros((3, 8, 8), np.uint16), photometric="minisblack")
    manifest = [
        dict(stack="F2-L-S05", channel="nuclei", restored=str(image), predictions={}),
        dict(stack="F3-L-S18", channel="membrane", restored=str(image), predictions={}),
    ]
    jobs = {j.name: j for j in stager.plan_jobs("py", tmp_path, manifest, manifest[1:])}
    nuclei = ["A_F2-L-S05", "B_F2-L-S05", "shift_F2-L-S05"]
    cells = ["A_F3-L-S18", "B_F3-L-S18", "C_F3-L-S18", "shift_F3-L-S18"]
    assert sorted(jobs) == sorted([*nuclei, *cells])
    a, b, c = jobs["A_F2-L-S05"], jobs["B_F2-L-S05"], jobs["C_F3-L-S18"]
    assert a.args[:3] == ["py", "-u", str(stager.VENDOR / "run_matched_benchmark.py")]
    assert a.args[3:5] == [
        str(tmp_path / "optimized/manifest.json"),
        str(tmp_path / "jobs/A_F2-L-S05"),
    ]
    assert a.args[-2:] == ["--stacks", "F2-L-S05"] and "--offsets-only" not in a.args
    assert b.args[-6:-2] == ["--image", "raw", "--inputs", "raw"]
    assert "manifest_preharmonization.json" in c.args[3] and "--offsets-only" in c.args
    assert a.gb == 8 and c.gb == 24
    h2b, caax = jobs["shift_F2-L-S05"], jobs["shift_F3-L-S18"]
    assert h2b.gb is None and h2b.args[-1] == "0"  # H2B ceiling on the CPU, as published
    assert caax.args[-1] == "1" and caax.env == {"BA_GPU_CAP_GB": "22"}  # small test stack


def test_run_jobs_reports_failures_and_keeps_each_log(tmp_path, monkeypatch):
    monkeypatch.setattr(stager, "free_gb", lambda device: 100.0)
    ok = [sys.executable, "-c", "import os; print('device', os.environ['CUDA_VISIBLE_DEVICES'])"]
    jobs = [
        stager.Job("gpu_a", ok, 30),
        stager.Job("gpu_b", ok, 30),
        stager.Job("cpu", [sys.executable, "-c", "raise SystemExit(3)"], None),
    ]
    failed = stager.run_jobs(jobs, ["5"], tmp_path / "logs", poll=0.01, settle=0)
    assert failed == ["cpu"]
    assert (tmp_path / "logs/gpu_a.log").read_text().strip() == "device 5"
    assert (tmp_path / "logs/gpu_b.log").read_text().strip() == "device 5"


def test_plan_jobs_keys_each_edge_job_on_the_content_it_reads(tmp_path):
    image = tmp_path / "restored.tif"
    tifffile.imwrite(image, np.zeros((3, 8, 8), np.uint16), photometric="minisblack")
    mask = tmp_path / "mask.tif"
    mask.write_bytes(b"one")
    manifest = [dict(stack="F2-L-S05", channel="nuclei", restored=str(image), predictions={})]
    manifest[0]["predictions"]["cpsam_raw"] = str(mask)

    def keys():
        jobs = stager.plan_jobs("py", tmp_path, manifest, [])
        return {j.name: (j.out, j.inputs) for j in jobs if j.out is not None}

    first = keys()
    assert sorted(first) == ["A_F2-L-S05", "B_F2-L-S05", "shift_F2-L-S05"]
    assert first["shift_F2-L-S05"][0] == tmp_path / "matched_benchmark_results_shifts/F2-L-S05"
    assert first["A_F2-L-S05"][0] == tmp_path / "jobs/A_F2-L-S05"
    assert keys() == first
    mask.write_bytes(b"two")
    assert {k: v[1] for k, v in keys().items()} != {k: v[1] for k, v in first.items()}


def test_run_jobs_resumes_only_a_folder_finished_on_the_same_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(stager, "free_gb", lambda device: 100.0)
    ok = [sys.executable, "-c", "pass"]
    done, partial, other = (tmp_path / n for n in ("done", "partial", "other"))
    for folder in (done, partial, other):
        (folder / "S00").mkdir(parents=True)
        (folder / "S00/cpsam_raw.csv").write_text("partial")
    (done / stager.COMPLETE).write_text("k")
    (other / stager.COMPLETE).write_text("old inputs")
    jobs = [stager.Job(f.name, ok, 1, out=f, inputs="k") for f in (done, partial, other)]
    assert stager.run_jobs(jobs, ["0"], tmp_path / "logs", poll=0.01, settle=0) == []
    assert (done / "S00/cpsam_raw.csv").is_file()
    assert not (partial / "S00").exists() and not (other / "S00").exists()
    assert all((f / stager.COMPLETE).read_text() == "k" for f in (done, partial, other))
    failing = stager.Job("fails", [sys.executable, "-c", "raise SystemExit(1)"], 1, out=partial)
    assert stager.run_jobs([failing], ["0"], tmp_path / "logs", poll=0.01, settle=0) == ["fails"]
    assert not (partial / stager.COMPLETE).exists()


def test_run_jobs_waits_for_free_gpu_memory(tmp_path, monkeypatch):
    """A job starts only once the device has its estimate plus the margin free."""
    readings = iter([10.0, 10.0, 40.0])
    monkeypatch.setattr(stager, "free_gb", lambda device: next(readings, 40.0))
    job = stager.Job("big", [sys.executable, "-c", "pass"], 30)
    assert stager.run_jobs([job], ["0"], tmp_path / "logs", poll=0.01, settle=0) == []
    assert next(readings, "exhausted") == "exhausted"  # it was measured until it fitted


def test_free_gb_without_nvidia_smi_does_not_block(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(stager.subprocess, "run", missing)
    assert stager.free_gb("0") == float("inf")


def test_edge_python_without_cupy_is_refused(monkeypatch):
    def run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args, 1, "", "ModuleNotFoundError: No module named 'cupy'"
        )

    monkeypatch.setattr(stager.subprocess, "run", run)
    monkeypatch.setenv("BFS_FIGURES_EDGE_PYTHON", "/opt/none/python")
    with pytest.raises(BfsRunError, match=r"BFS_FIGURES_EDGE_PYTHON.*cupy 14\.2\.0"):
        stager.edge_python()


def test_reduction_roots_point_at_the_work_folder_and_restore(tmp_path):
    before = (
        ba.RESULTS_ROOT,
        ba.DATA_DIR,
        ba.REFERENCE_TABLES,
        ba.attach_edge_ceiling.__defaults__,
    )
    with stager.reduction_roots(tmp_path, tmp_path / "lookup.json"):
        assert tmp_path / "matched_benchmark_results" == ba.RESULTS_ROOT
        assert ba.attach_edge_ceiling.__defaults__ == (
            tmp_path / "matched_benchmark_results_shifts",
        )
        assert tmp_path / "lookup.json" == ba.MASK_MANIFEST
        assert ba.REFERENCE_TABLES[3].relative_to(ba.DATA_DIR).as_posix() == (
            "figure3_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz"
        )
        assert ba.METRIC_SCRIPT == stager.VENDOR / "boundary_alignment_metric.py"
    assert before[:3] == (ba.RESULTS_ROOT, ba.DATA_DIR, ba.REFERENCE_TABLES)
    assert ba.attach_edge_ceiling.__defaults__ == before[3]


def test_preharmonization_lookup_links_each_mask_where_the_reduction_looks(tmp_path):
    mask = tmp_path / "before.tif"
    mask.write_bytes(b"x")
    cache = tmp_path / "matched_benchmark_tables/figure3_preharmonization_best_matches.csv"
    cache.parent.mkdir()
    cache.write_text("stale\n")
    manifest = [
        dict(stack="F2-H-S24", reference="r2", predictions={"cpsam_raw": "a"}),
        dict(stack="F3-H-S00", reference="r3", predictions={"cpsam_raw": "b"}),
    ]
    preharm = [dict(manifest[1], predictions={"cpsam_raw": str(mask)})]
    path = stager.preharmonization_lookup(manifest, preharm, tmp_path)
    lookup = json.loads(path.read_text())
    assert [e["stack"] for e in lookup] == ["F3-H-S00"] and lookup[0]["reference"] == "r3"
    found = Path(lookup[0]["predictions"]["cpsam_raw"]).parent / "cell_before_harmonization.tif"
    assert found.read_bytes() == b"x" and not cache.exists()
    stager.preharmonization_lookup(manifest, preharm, tmp_path)  # a second attempt re-links


def test_paired_tables_rebuild_byte_identically_from_the_committed_source(tmp_path):
    """stage_boundary_paired.write reproduces the committed tables, wherever it writes."""
    source = REPO / "data/boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz"
    published = REPO / "data/boundary_paired_2026-10-22"
    stager.write_paired(
        source, tmp_path / "paired", f"data/{stager.DATASET}/figure3/reference_objects.csv.gz"
    )
    for name in (
        "object_pairs.csv.gz",
        "pairing_coverage.csv",
        "provenance.json",
        "stack_summary.csv",
        "summary.csv",
    ):
        assert (tmp_path / "paired" / name).read_bytes() == (published / name).read_bytes(), name
