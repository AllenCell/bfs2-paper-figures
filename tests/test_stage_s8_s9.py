"""Staging Figures S8 and S9 from a run folder of scaling harness outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff

tifffile = pytest.importorskip("tifffile")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import stage_s8_s9_from_run as s8s9  # noqa: E402
import stage_windows_scaling_addendum as windows  # noqa: E402

ROWS = [
    ("S8", "tracking_ladder", "scaling2"),
    ("S8", "cpu_ooc", "ooctrack"),
    ("S8", "gpu_queue", "queue"),
    ("S9", "in_memory", "segscale"),
    ("S9", "out_of_core", "segooc"),
    ("S9", "beaker", "segscale/job"),
]


def handoff(run: Path, rows: list[tuple[str, str, str]]) -> list:
    lines = ["role,cohort,model,input,project"]
    for cohort, model, folder in rows:
        (run / folder).mkdir(parents=True, exist_ok=True)
        lines.append(f"benchmark,{cohort},{model},,{folder}")
    (run / "handoff.csv").write_text("\n".join(lines) + "\n")
    return load_handoff(run)


def test_benchmark_folders_names_every_harness_folder_once(tmp_path):
    folders = s8s9.benchmark_folders(handoff(tmp_path, ROWS))
    assert folders["beaker"] == tmp_path / "segscale/job"
    assert sorted(folders) == sorted(model for _, model, _ in ROWS)


def test_benchmark_folders_refuses_a_missing_or_repeated_row(tmp_path):
    with pytest.raises(BfsRunError, match="benchmark,S9,beaker"):
        s8s9.benchmark_folders(handoff(tmp_path / "a", ROWS[:-1]))
    with pytest.raises(BfsRunError, match="named twice"):
        s8s9.benchmark_folders(handoff(tmp_path / "b", [*ROWS, ("S8", "cpu_ooc", "again")]))


def write_track(run: Path, arm: str, tracker: str, lines: list[str]) -> None:
    (run / arm).mkdir(parents=True)
    (run / arm / "point.json").write_text("{}")
    path = run / arm / tracker / "Fluo-N3DH-CE-x" / "01_RES" / "res_track.txt"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(lines) + "\n")


def test_per_tile_divides_tracks_and_parent_links_by_the_tile_count(tmp_path):
    write_track(tmp_path, "bfs_ce2_f10_u32", "bfs", ["1 0 9 0", "2 0 9 0", "3 5 9 1", "4 5 9 1"])
    write_track(tmp_path, "hoct_ce4", "hoct", ["1 0 39 0"] * 4 + ["2 1 39 1"] * 2)
    write_track(tmp_path, "smoke_bfs_x1", "bfs", ["1 0 0 0"])  # not a CE ladder arm
    (tmp_path / "bfs_ce9").mkdir()  # no point.json: not a measured run
    rows = s8s9.per_tile(tmp_path)
    assert rows == [
        dict(
            arm="bfs_ce2_f10_u32",
            tracker="bfs",
            scale=2,
            frames=10,
            tracks_per_tile=2.0,
            parent_links_per_tile=1.0,
        ),
        dict(
            arm="hoct_ce4",
            tracker="hoct",
            scale=4,
            frames=40,
            tracks_per_tile=1.5,
            parent_links_per_tile=0.5,
        ),
    ]


def test_per_tile_must_cover_every_ce_arm_the_ladder_measured(tmp_path):
    write_track(tmp_path, "bfs_ce2", "bfs", ["1 0 39 0"])
    write_track(tmp_path, "hoct_ce2", "hoct", ["1 0 39 0"])
    (tmp_path / "hoct_ce4").mkdir()
    (tmp_path / "hoct_ce4/point.json").write_text("{}")  # measured, but no res_track.txt
    rows = s8s9.per_tile(tmp_path)
    limits = pd.DataFrame(dict(arm=["bfs_ce2", "bfs_ce2", "hoct_ce2", "seg_c0"]))
    s8s9.check_per_tile_arms(rows, limits)
    with pytest.raises(BfsRunError, match=r"res_track\.txt \['hoct_ce4'\]"):
        s8s9.check_per_tile_arms(rows, pd.concat([limits, pd.DataFrame(dict(arm=["hoct_ce4"]))]))
    with pytest.raises(BfsRunError, match=r"does not list \['hoct_ce2'\]"):
        s8s9.check_per_tile_arms(rows, limits[limits.arm.ne("hoct_ce2")])


def ladder_run(ladder: Path, arm: str, dataset: str, totals: list[int]) -> None:
    folder = ladder / "runs" / arm
    folder.mkdir(parents=True)
    (folder / "point.json").write_text(json.dumps(dict(dataset=dataset)))
    stats = folder / "bfs" / dataset / "01_RES_bfs_app/tracked/ctc_S0/frame_statistics.csv"
    stats.parent.mkdir(parents=True)
    pd.DataFrame(dict(timepoint=[1, 0], total_objects=totals[::-1])).to_csv(stats, index=False)


def test_object_counts_must_match_every_bfs_run_except_label_wrapped_ones(tmp_path):
    ladder_run(tmp_path, "bfs_ce9", "CE-x9", [10, 12])
    ladder_run(tmp_path, "bfs_ce100", "CE-x100", [7, 7])  # wrapped ids: counts are wrong
    limits = pd.DataFrame(
        dict(
            tracker=["BFS", "BFS", "HOCT", "BFS"],
            series=["ce40", "ce40", "ce40", "ce40 (pre-fix)"],
            arm=["bfs_ce9", "bfs_ce100", "hoct_ce9", "bfs_ce100"],
            status=["ok", "ok [label-wrapped (pre-uint32 fix)]", "ok", "pre-fix"],
        )
    )
    counts = {"CE-x9": [10, 12], "CE-x100": [100, 120]}
    assert s8s9.check_object_counts(tmp_path, limits, counts) == 1
    with pytest.raises(BfsRunError, match=r"disagree with object_counts\.json for CE-x9"):
        s8s9.check_object_counts(tmp_path, limits, {**counts, "CE-x9": [10, 11]})


def test_segmentation_arms_name_the_current_wsl_receipts():
    points = pd.DataFrame(
        dict(
            series=["s1_ds2", "s1_ds2", "s1_ds2", "s1_ds2"],
            point=["p1", "p1", "p2", "p2"],
            variant=["C0", "OOC", "OOC-win", "F5"],
            platform=["wsl", "wsl", "win32", "wsl"],
            superseded=[False, False, False, True],
        )
    )
    assert s8s9.segmentation_arms(points) == [
        ("s1_ds2__p1__C0__trt16", False),
        ("ooc__s1_ds2__p1__OOC__trt16", True),
    ]


def test_count_labels_counts_distinct_labels_across_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(s8s9, "CHUNK_ROWS", 2)  # several chunks per page
    mask = np.zeros((3, 5, 4), np.uint32)
    mask[0, 0, 0], mask[1, 4, 3], mask[2, 2, 1], mask[2, 3, 1] = 1, 3, 70000, 3
    path = tmp_path / "mask.tif"
    tifffile.imwrite(path, mask, compression="zstd", photometric="minisblack")
    assert s8s9.count_labels(path, workers=2) == (3, 70000)


def write_windows_run(folder: Path, n_nuclei: int, mask: np.ndarray) -> None:
    folder.mkdir(parents=True)
    arm = "win__s1_ds2__lat_T0200_xy8__OOC"
    receipt = dict(
        arm=arm,
        state="complete",
        platform="win32",
        n_nuclei=n_nuclei,
        output_shape=list(mask.shape),
        input_voxels=int(mask.size),
    )
    (folder / "result.json").write_text(json.dumps(receipt))
    for name in ("memory.tsv", "counters.csv", "run.log"):
        (folder / name).write_text("x\n")
    meta = folder / "volumes/PreprocessCrops/lat_T0200_xy8_nuclei_3d_flows_masks_metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text("{}")
    (folder / "masks").mkdir()
    tifffile.imwrite(
        folder / "masks/nuclei_cp_masks.tif", mask, compression="zstd", photometric="minisblack"
    )


def test_a_windows_run_is_imported_and_its_saved_labels_counted(tmp_path):
    mask = np.zeros((2, 4, 4), np.uint16)
    mask[0, 0, 0], mask[1, 3, 3] = 1, 2
    run = tmp_path / "win"
    write_windows_run(run, 2, mask)
    dest = tmp_path / "snapshot"
    entry, records, _ = windows.import_run(run, None, dest, "snapshot")
    assert "input_volume.json" not in entry["files"]
    assert entry["output_mask"]["shape"] == [2, 4, 4]
    assert {r["file"] for r in records} == {
        f"data/snapshot/raw/windows/{entry['arm']}/{name}"
        for name in ("result.json", "memory.tsv", "counters.csv", "run.log", "metadata.json")
    }
    assert "2 labels counted" in s8s9.check_mask_count(run, workers=1)


def test_a_mask_whose_labels_disagree_with_the_receipt_is_refused(tmp_path):
    mask = np.zeros((2, 4, 4), np.uint16)
    mask[0, 0, 0], mask[1, 3, 3] = 1, 3  # label 2 missing: not compact
    write_windows_run(tmp_path / "gap", 2, mask)
    with pytest.raises(BfsRunError, match="2 distinct labels \\(largest 3\\)"):
        s8s9.check_mask_count(tmp_path / "gap", workers=1)
    write_windows_run(tmp_path / "short", 3, mask[:, :, :2])
    with pytest.raises(BfsRunError, match="receipt records 3"):
        s8s9.check_mask_count(tmp_path / "short", workers=1)


def test_as_committed_turns_crlf_text_to_lf_and_leaves_binary_files(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"x,y\r\n1,2\r\n")
    (tmp_path / "b.png").write_bytes(b"\x89PNG\0\r\n")
    s8s9.as_committed(tmp_path)
    assert (tmp_path / "a.csv").read_bytes() == b"x,y\n1,2\n"
    assert (tmp_path / "b.png").read_bytes() == b"\x89PNG\0\r\n"


def test_the_stager_is_registered_and_owns_no_s10_dataset():
    import stage_from_run

    assert stage_from_run.STAGERS["supp_figure_8"] == "stage_s8_s9_from_run"
    assert not {"performance", "trt_reproducibility_2026-10-22"} & set(s8s9.DATASETS)
    assert len(set(s8s9.DATASETS)) == 7
