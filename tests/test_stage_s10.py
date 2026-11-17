"""Staging Figure S10 from a BFS run folder: benchmark step folders and TensorRT arm projects."""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff

tifffile = pytest.importorskip("tifffile")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reduce_october_throughput as reducer  # noqa: E402
import stage_s10_from_run as s10  # noqa: E402

SCENE = "plate_S0"
SEGMENT = {
    "A_cp_default": (2,),
    "B_bf16": (2,),
    "C_roi": (2,),
    "D_ds2": (3,),
    "E_roi_ds2": (3,),
    "F_trt_roi_ds2": (3,),
    "G_trt_only": (2,),
}
"""Variant -> (nuclear labels); each variant's cell mask holds one label more."""
DENOISE = {
    "den_P_cold": "P_pytorch",
    "den_P_warm": "P_pytorch",
    "den_Q": "Q_bf16",
    "den_R": "R_trt",
    "den_R2": "R_trt",
}
FIELDS = [
    "variant",
    "stage",
    "wall_s",
    "nuclei_inference_s",
    "cyto_inference_s",
    "denoise_phase_s",
    "dims",
    "succeeded",
    "returncode",
]


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def labels(n: int, value_base: int = 1) -> np.ndarray:
    mask = np.zeros((2, 4, 4), np.uint16)
    for i in range(n):
        mask[0, i % 4, i // 4] = value_base + i
    return mask


def write_tif(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, array, photometric="minisblack")


def segment_step(run: Path, step: str, variants: list[str], extra_cell: int = 1) -> None:
    folder = run / "benchmark" / step
    rows = []
    for i, v in enumerate(variants):
        rows.append([v, "segment", 100.0 + i, 10.0 + i, 20.0 + i, "", "4x8x8", "True", "0"])
        write_csv(
            folder / "configs" / f"{v}.csv",
            ["Parameter", "Value", "Stage", "Description"],
            [
                ["seg_nuclei_input_source", "Label-Free", "segment", "x"],
                ["seg_cell_input_source", "Label-Free", "segment", "x"],
                ["nuclei_channel_index", "1", "io", "x"],
                ["cyto_channel_index", "0", "io", "x"],
                ["lf_nuclei_channel_index", "4", "preprocessing", "x"],
                ["lf_cell_channel_index", "5", "preprocessing", "x"],
            ],
        )
        scene = folder / "outputs" / v / SCENE
        (scene / "roi_viz").mkdir(parents=True)
        n = SEGMENT[v][0]
        write_tif(scene / f"{SCENE}_C4_T0001_cp_masks.tif", labels(n, 7))
        write_tif(scene / f"{SCENE}_C5_T0001_cp_masks.tif", labels(n + extra_cell))
    write_csv(folder / "results.csv", FIELDS, rows)


def denoise_step(run: Path, step: str, variant: str, seconds: float) -> None:
    write_csv(
        run / "benchmark" / step / "results.csv",
        FIELDS,
        [[variant, "preprocess", seconds + 5, "", "", seconds, "", "True", "0"]],
    )


def arm(run: Path, sweep: str, name: str, stage: str, frames: list[np.ndarray]) -> None:
    p = run / sweep / name
    write_csv(p / "configs/processing_parameters.csv", ["Parameter", "Value"], [["x", "1"]])
    write_csv(
        p / "paths_csv/file_list.csv",
        ["path", "scene_index", "selected"],
        [["/data/fused.ome.tiff", 0, "True"]],
    )
    folder = p / s10.CHAINS[stage] / "fused.ome_S0"
    for t, frame in enumerate(frames, 1):
        suffix = "_cp_masks" if stage == "segmentation" else ""
        write_tif(folder / f"fused.ome_S0_C0_T{t:04d}{suffix}.tif", frame)
    (folder / "float_stats.json").write_text("{}")
    log = "Building with the saved TensorRT timing cache x.timing\n" if name in ("s3", "s4") else ""
    (p / "run.log").write_text(log)


def make_run(run: Path) -> None:
    segment_step(run, "run1", list(SEGMENT))
    segment_step(run, "run2", ["A_cp_default", "E_roi_ds2", "F_trt_roi_ds2", "G_trt_only"])
    segment_step(run, "warmup", ["F_trt_roi_ds2", "G_trt_only"])
    for i, (step, variant) in enumerate(DENOISE.items()):
        denoise_step(run, step, variant, 60.0 - 5 * i)
    hand = [["benchmark", "S10AB", step, "", f"benchmark/{step}"] for step in reducer.STEPS]
    hand.append(["benchmark", "S10AB", "warmup", "", "benchmark/warmup"])
    base = [np.full((2, 4, 4), t, np.uint16) for t in range(3)]
    fresh = [b + np.eye(4, dtype=np.uint16)[None] for b in base]
    for name in "abcdefg":
        arm(run, "repro_dntest", name, "denoise", base if name in "ab" else fresh)
        hand.append(["preprocess", "S10C", name, "", f"repro_dntest/{name}"])
    masks = [labels(n) for n in (1, 1, 3)]
    for name in ("s1", "s2", "s3", "s4"):
        frames = masks if name == "s1" else [m.copy() for m in masks]
        if name != "s1":
            for m in frames:
                m[1, 3, 3] = 1
        arm(run, "repro_segtest", name, "segmentation", frames)
        hand.append(["segment", "S10C", name, "", f"repro_segtest/{name}"])
    write_csv(run / "handoff.csv", ["role", "cohort", "model", "input", "project"], hand)


def test_stage_reduces_counts_from_masks_and_compares_the_arms(tmp_path):
    make_run(tmp_path / "run")
    rows = load_handoff(tmp_path / "run")
    result = s10.stage(rows, tmp_path / "out", tmp_path / "work", 1, {})
    assert result["figures"] == ["supp_figure_10"]
    assert result["datasets"] == ["performance", "trt_reproducibility_2026-10-22"]
    table = pd.read_csv(tmp_path / "out/performance/results.csv")
    seg = table[table.stage == "segment"].set_index("variant")
    assert list(seg.index) == list("ABCDEFG")
    assert seg.nuclei_objects.to_dict() == {v[0]: n for v, (n,) in SEGMENT.items()}
    assert (seg.cyto_objects - seg.nuclei_objects).eq(1).all()
    assert seg.loc["A", "n_timed_runs"] == 2 and seg.loc["B", "n_timed_runs"] == 1
    assert seg.loc["A", "inference_total_s"] == pytest.approx(30.0)
    den = table[table.stage == "denoise"].set_index("variant")
    assert list(den.index) == ["P", "P2", "Q", "R"]
    assert den.loc["R", "n_timed_runs"] == 2
    trt = pd.read_csv(tmp_path / "out/trt_reproducibility_2026-10-22/comparisons.csv")
    comparisons = trt[trt.kind == "comparison"]
    same = comparisons.condition != "Fresh engine"
    assert comparisons[same].changed_voxels.eq(0).all()
    assert comparisons[~same & (comparisons.stage == "denoise")].changed_voxels.gt(0).any()
    assert set(trt[trt.kind == "output"].arm) == set("abcdefg") | {"s1", "s2", "s3", "s4"}
    assert (tmp_path / "out/trt_reproducibility_2026-10-22/source_audit.json").is_file()


def test_reducer_core_reproduces_the_published_table(tmp_path):
    """The extracted reducer, fed the archived receipts, writes the committed results.csv."""
    source = ROOT / "data/performance/october_2026/results"
    counts = {}
    for row in reducer.read(source / "comparisons.csv"):
        for side in ("a", "b"):
            counts[row[side].split("/")[-1], row["compartment"]] = int(row[f"n_{side}"])
    steps = {s: reducer.read(source / s / "results.csv") for s in reducer.STEPS}
    reducer.write(reducer.throughput_rows(steps, counts), tmp_path / "results.csv")
    published = ROOT / "data/performance/results.csv"
    assert (tmp_path / "results.csv").read_bytes() == published.read_bytes()


def test_mask_counts_must_agree_between_steps(tmp_path):
    make_run(tmp_path / "run")
    folder = tmp_path / "run/benchmark/run2/outputs/A_cp_default" / SCENE
    write_tif(folder / f"{SCENE}_C4_T0001_cp_masks.tif", labels(5))
    with pytest.raises(BfsRunError, match="another step's A_cp_default nuclei"):
        s10.stage(load_handoff(tmp_path / "run"), tmp_path / "out", tmp_path, 1, {})


def test_segment_step_without_saved_outputs_is_refused(tmp_path):
    make_run(tmp_path / "run")
    shutil.rmtree(tmp_path / "run/benchmark/run1/outputs/C_roi")
    with pytest.raises(BfsRunError, match="--keep-outputs"):
        s10.stage(load_handoff(tmp_path / "run"), tmp_path / "out", tmp_path, 1, {})


def test_missing_benchmark_step_is_named(tmp_path):
    make_run(tmp_path / "run")
    rows = [r for r in load_handoff(tmp_path / "run") if r.model != "den_Q"]
    with pytest.raises(BfsRunError, match=r"steps \['den_Q'\]"):
        s10.benchmark_steps(rows)
    with pytest.raises(BfsRunError, match="named twice"):
        s10.benchmark_steps(rows + rows[:1])


def test_mask_channel_follows_the_compartment_input_source():
    params = {
        "seg_nuclei_input_source": "Label-Free",
        "seg_cell_input_source": "Denoised",
        "nuclei_channel_index": "1",
        "cyto_channel_index": "0",
        "lf_nuclei_channel_index": "4.0",
        "lf_cell_channel_index": "5",
    }
    assert s10.mask_channel(params, "nuclei") == 4
    assert s10.mask_channel(params, "cell") == 0


def test_arm_without_run_log_or_with_wrong_mask_chain_is_refused(tmp_path):
    make_run(tmp_path / "run")
    (tmp_path / "run/repro_dntest/c/run.log").unlink()
    with pytest.raises(BfsRunError, match=r"no run\.log"):
        s10.reproducibility_frames(load_handoff(tmp_path / "run"))
    make_run(tmp_path / "run2")
    seg = tmp_path / "run2/repro_segtest/s2/segmented"
    (seg / "FixedOffsetCorrected_Crop_3d_flows").rename(seg / "Raw_Crop_3d_flows")
    with pytest.raises(BfsRunError, match="masks are in Raw_Crop_3d_flows"):
        s10.reproducibility_frames(load_handoff(tmp_path / "run2"))
