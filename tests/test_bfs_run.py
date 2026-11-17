"""The BFS run handoff: reading plain BFS projects, and staging Figure 2 from them."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from bfs_figures.library.bfs_run import BfsRunError, Project, load_handoff, read_params, resolve

tifffile = pytest.importorskip("tifffile")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

ND2 = {"F2-H": "high_plate.nd2", "F2-L": "low_plate.nd2"}
CHAINS = {"raw": "Raw_Crop", "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"}


def write_params(path: Path, rows: dict[str, str], four: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["Parameter", "Value", "Stage", "Description"] if four else ["Parameter", "Value"]
        )
        for k, v in rows.items():
            w.writerow([k, v, "segment", "x"] if four else [k, v])


def write_list(path: Path, nd2: str, selected: dict[int, bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "br_path", "scene_index", "valid", "selected"])
        for i, on in selected.items():
            w.writerow([f"\\\\allen\\data\\{nd2}", "", i, "True", str(on)])


def project(
    root: Path, name: str, cohort: str, scenes: dict[int, bool], params: dict[str, str]
) -> Path:
    p = root / name
    write_params(p / "configs/processing_parameters.csv", params)
    write_list(p / "paths_csv/file_list.csv", ND2[cohort], scenes)
    return p


def scene_name(cohort: str, i: int) -> str:
    return f"{Path(ND2[cohort]).stem}_S{i}"


def handoff(run: Path, rows: list[dict]) -> None:
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project", "scenes"])
        w.writeheader()
        w.writerows(rows)


def test_read_params_accepts_two_and_four_column_csvs(tmp_path):
    write_params(tmp_path / "a.csv", {"voxel_z_um": "0.5"}, four=True)
    write_params(tmp_path / "b.csv", {"voxel_z_um": "0.5"}, four=False)
    assert (
        read_params(tmp_path / "a.csv") == read_params(tmp_path / "b.csv") == {"voxel_z_um": "0.5"}
    )
    (tmp_path / "c.csv").write_text("key,value\nx,1\n")
    with pytest.raises(BfsRunError, match="Parameter,Value"):
        read_params(tmp_path / "c.csv")


def test_project_scenes_follow_bfs_naming_and_skip_unselected_rows(tmp_path):
    p = Project(project(tmp_path, "p", "F2-H", {0: True, 3: False, 24: True}, {}))
    assert p.scenes() == {0: "high_plate_S0", 24: "high_plate_S24"}


def test_project_needs_exactly_one_mask_folder(tmp_path):
    p = Project(project(tmp_path, "p", "F2-H", {0: True}, {}))
    with pytest.raises(BfsRunError, match="found none"):
        p.mask_folder()
    for chain in CHAINS.values():
        (p.path / "segmented" / f"{chain}_3d_flows").mkdir(parents=True)
    with pytest.raises(BfsRunError, match="expected one"):
        p.mask_folder()


def test_missing_mask_names_the_file(tmp_path):
    p = Project(project(tmp_path, "p", "F2-H", {0: True}, {}))
    (p.path / "segmented/Raw_Crop_3d_flows").mkdir(parents=True)
    with pytest.raises(BfsRunError, match=r"high_plate_S0_C1_T0001_cp_masks\.tif"):
        p.mask("high_plate_S0", 1)


def test_resolve_lets_a_scenes_row_replace_the_base_project(tmp_path):
    project(tmp_path, "base", "F2-H", {0: True, 1: True, 2: False}, {})
    project(tmp_path, "repl", "F2-H", {0: False, 1: False, 2: True}, {})
    handoff(
        tmp_path,
        [
            dict(
                role="segment", cohort="F2-H", model="cpsam", input="raw", project="base", scenes=""
            ),
            dict(
                role="segment",
                cohort="F2-H",
                model="cpsam",
                input="raw",
                project="repl",
                scenes="2",
            ),
        ],
    )
    got = resolve(load_handoff(tmp_path), "segment", "F2-H", "cpsam", "raw")
    assert {i: p.path.name for i, p in got.items()} == {0: "base", 1: "base", 2: "repl"}


def test_resolve_refuses_a_scene_named_twice_or_not_selected(tmp_path):
    project(tmp_path, "a", "F2-H", {0: True, 1: True}, {})
    project(tmp_path, "b", "F2-H", {0: True, 1: True}, {})
    rows = [
        dict(role="segment", cohort="F2-H", model="m", input="raw", project="a", scenes="1"),
        dict(role="segment", cohort="F2-H", model="m", input="raw", project="b", scenes="1"),
    ]
    handoff(tmp_path, rows)
    with pytest.raises(BfsRunError, match="named twice"):
        resolve(load_handoff(tmp_path), "segment", "F2-H", "m", "raw")
    rows[1]["scenes"] = "5"
    handoff(tmp_path, rows)
    with pytest.raises(BfsRunError, match="does not select scenes"):
        resolve(load_handoff(tmp_path), "segment", "F2-H", "m", "raw")


def test_load_handoff_refuses_unknown_roles_and_missing_projects(tmp_path):
    project(tmp_path, "a", "F2-H", {0: True}, {})
    handoff(
        tmp_path, [dict(role="unknown", cohort="F2-H", model="", input="", project="a", scenes="")]
    )
    with pytest.raises(BfsRunError, match="role"):
        load_handoff(tmp_path)
    handoff(
        tmp_path,
        [dict(role="segment", cohort="F2-H", model="", input="", project="gone", scenes="")],
    )
    with pytest.raises(BfsRunError, match="not a folder"):
        load_handoff(tmp_path)
    (tmp_path / "handoff.csv").unlink()
    with pytest.raises(BfsRunError, match=r"no handoff\.csv"):
        load_handoff(tmp_path)


def test_load_handoff_refuses_projects_outside_the_run(tmp_path):
    run = tmp_path / "run"
    outside = project(tmp_path, "outside", "F2-H", {0: True}, {})
    run.mkdir()
    (run / "link").symlink_to(outside, target_is_directory=True)
    for name in (str(outside), "../outside", "link"):
        handoff(
            run,
            [dict(role="segment", cohort="F2-H", model="", input="", project=name, scenes="")],
        )
        with pytest.raises(BfsRunError, match="not a folder in the run"):
            load_handoff(run)


def figure2_run(root: Path, scenes=(0, 21, 24), wrong_chain: bool = False) -> Path:
    """A miniature Figure 2 run: both cohorts, every model and input, tiny volumes."""
    from score_figure2_reference_options import MODELS

    mask = np.zeros((4, 8, 8), np.uint16)
    mask[1:3, 2:6, 2:6] = 1
    image = np.arange(4 * 8 * 8, dtype=np.uint16).reshape(4, 8, 8)
    rows = []
    for cohort in ND2:
        sel = dict.fromkeys(scenes, True)
        pre = project(
            root, f"pre_{cohort}", cohort, sel, {"voxel_xy_um": "0.1625", "voxel_z_um": "0.5"}
        )
        for i in scenes:
            for chain in CHAINS.values():
                d = pre / "preprocessed" / chain / scene_name(cohort, i)
                d.mkdir(parents=True)
                tifffile.imwrite(
                    d / f"{scene_name(cohort, i)}_C1_T0001.tif", image, photometric="minisblack"
                )
        rows.append(
            dict(role="preprocess", cohort=cohort, model="", input="", project=pre.name, scenes="")
        )
        for model in MODELS:
            for condition, chain in CHAINS.items():
                folder = "Raw_Crop" if wrong_chain and condition == "restored" else chain
                seg = project(
                    root, f"{cohort}_{model}_{condition}", cohort, sel, {"seg_model_nuc": model}
                )
                for i in scenes:
                    d = seg / "segmented" / f"{folder}_3d_flows" / scene_name(cohort, i)
                    d.mkdir(parents=True)
                    tifffile.imwrite(
                        d / f"{scene_name(cohort, i)}_C1_T0001_cp_masks.tif",
                        mask,
                        photometric="minisblack",
                    )
                rows.append(
                    dict(
                        role="segment",
                        cohort=cohort,
                        model=model,
                        input=condition,
                        project=seg.name,
                    )
                )
    handoff(root, [dict(r, scenes=r.get("scenes", "")) for r in rows])
    return root


def test_figure2_build_orders_records_like_the_published_study(tmp_path):
    import stage_figure2_from_run as s

    records, cases, notes = s.build(load_handoff(figure2_run(tmp_path)))
    assert [r["id"] for r in records] == [
        "F2-H-S24",
        "F2-L-S24",
        "F2-H-S21",
        "F2-L-S21",
        "F2-H-S00",
        "F2-L-S00",
    ]
    assert all(len(cases[r["id"]]) == 8 for r in records)
    high = records[0]
    assert high["shape_zyx"] == [4, 8, 8] and high["spacing_zyx_um"] == [0.5, 0.161888, 0.161888]
    assert high["layers"]["raw_image"]["path"].endswith(
        "Raw_Crop/high_plate_S24/high_plate_S24_C1_T0001.tif"
    )
    ref = next(c for c in cases["F2-H-S24"] if c["model"] == "cpdino" and c["input"] == "restored")
    assert high["layers"]["reference"]["path"] == ref["prediction_path"]
    assert ref["protocol"] == {"seg_model_nuc": "cpdino"} and ref["expected_predictions"] is None
    assert notes == ["F2-H: pre_F2-H has voxel_xy_um=0.1625; scored with the ND2 header's 0.161888"]


def test_figure2_build_refuses_masks_from_the_wrong_input_chain(tmp_path):
    import stage_figure2_from_run as s

    with pytest.raises(BfsRunError, match="restored masks are in Raw_Crop_3d_flows"):
        s.build(load_handoff(figure2_run(tmp_path, wrong_chain=True)))


def test_stage_from_run_writes_stage_json_and_checksums(tmp_path, monkeypatch):
    import stage_from_run

    run = tmp_path / "run"
    project(run, "pre", "F2-H", {0: True}, {})
    handoff(
        run, [dict(role="preprocess", cohort="F2-H", model="", input="", project="pre", scenes="")]
    )
    (run / "RUN_INFO.json").write_text(
        json.dumps({"release": "2.40.0", "image": "img", "other": 1})
    )

    def stage(rows, out, work, workers, run_info):
        (out / "dataset_a" / "sub").mkdir(parents=True)
        (out / "dataset_a" / "sub" / "t.csv").write_text("a\n1\n")
        return dict(figures=["figure_x"], datasets=["dataset_a"], notes=["n"])

    monkeypatch.setitem(sys.modules, "fake_stager", types.SimpleNamespace(stage=stage))
    monkeypatch.setattr(stage_from_run, "STAGERS", {"figure_x": "fake_stager"})
    assert stage_from_run.main([str(run), "--figure", "figure_x"]) == 0
    staged = json.loads((run / "figures_stage/STAGE.json").read_text())
    checksum = staged["datasets"]["dataset_a"]["sub/t.csv"]
    assert staged["figures"] == ["figure_x"] and staged["notes"] == ["n"]
    assert staged["bfs_run"]["release"] == "2.40.0" and "other" not in staged["bfs_run"]
    assert (run / "figures_stage/SHA256SUMS").read_text() == f"{checksum}  dataset_a/sub/t.csv\n"
    with pytest.raises(SystemExit, match="not empty"):
        stage_from_run.main([str(run), "--figure", "figure_x"])


def test_stage_from_run_refuses_files_outside_the_declared_datasets(tmp_path, monkeypatch):
    import stage_from_run

    run = tmp_path / "run"
    project(run, "pre", "F2-H", {0: True}, {})
    handoff(
        run, [dict(role="preprocess", cohort="F2-H", model="", input="", project="pre", scenes="")]
    )

    def stage(rows, out, work, workers, run_info):
        (out / "stray.txt").write_text("x")
        return dict(figures=["figure_x"], datasets=["dataset_a"])

    monkeypatch.setitem(sys.modules, "fake_stager", types.SimpleNamespace(stage=stage))
    monkeypatch.setattr(stage_from_run, "STAGERS", {"figure_x": "fake_stager"})
    with pytest.raises(SystemExit, match="outside their datasets"):
        stage_from_run.main([str(run), "--figure", "figure_x"])


def test_stage_from_run_combines_stagers_and_refuses_a_shared_dataset(tmp_path, monkeypatch):
    import stage_from_run

    run = tmp_path / "run"
    project(run, "pre", "F2-H", {0: True}, {})
    handoff(
        run, [dict(role="preprocess", cohort="F2-H", model="", input="", project="pre", scenes="")]
    )

    def stager(dataset, figures):
        def stage(rows, out, work, workers, run_info):
            (out / dataset).mkdir(parents=True, exist_ok=True)
            (out / dataset / "t.csv").write_text(dataset)
            return dict(figures=figures, datasets=[dataset], notes=[dataset])

        return types.SimpleNamespace(stage=stage)

    monkeypatch.setitem(sys.modules, "stager_a", stager("dataset_a", ["figure_1", "figure_5"]))
    monkeypatch.setitem(sys.modules, "stager_b", stager("dataset_b", ["figure_1", "supp_1"]))
    monkeypatch.setitem(sys.modules, "stager_c", stager("dataset_a", ["figure_9"]))
    monkeypatch.setattr(
        stage_from_run, "STAGERS", {"a": "stager_a", "b": "stager_b", "c": "stager_c"}
    )
    assert stage_from_run.main([str(run), "--figure", "a", "--figure", "b"]) == 0
    staged = json.loads((run / "figures_stage/STAGE.json").read_text())
    assert sorted(staged["datasets"]) == ["dataset_a", "dataset_b"]
    assert staged["figures"] == ["figure_1", "figure_5", "supp_1"]
    assert staged["notes"] == ["dataset_a", "dataset_b"]
    assert sorted(staged["assembled_by"]["stagers"]) == ["a", "b"]
    order = tmp_path / "o3"
    assert (
        stage_from_run.main([str(run), "--figure", "b", "--figure", "a", "--out", str(order)]) == 0
    )
    assert json.loads((order / "STAGE.json").read_text())["notes"] == ["dataset_a", "dataset_b"]
    with pytest.raises(SystemExit, match="c and a both stage dataset dataset_a"):
        stage_from_run.main(
            [str(run), "--figure", "a", "--figure", "c", "--out", str(tmp_path / "o2")]
        )


def test_stage_from_run_reads_the_commit_before_staging_and_survives_no_git(tmp_path, monkeypatch):
    import stage_from_run

    run = tmp_path / "run"
    project(run, "pre", "F2-H", {0: True}, {})
    handoff(
        run, [dict(role="preprocess", cohort="F2-H", model="", input="", project="pre", scenes="")]
    )
    calls = []

    def no_git(cmd, **kwargs):
        calls.append("git")
        raise FileNotFoundError(cmd[0])

    def stage(rows, out, work, workers, run_info):
        calls.append("stage")
        (out / "dataset_a").mkdir(parents=True)
        (out / "dataset_a" / "t.csv").write_text("a\n")
        return dict(figures=["figure_x"], datasets=["dataset_a"])

    monkeypatch.setattr(stage_from_run.subprocess, "run", no_git)
    monkeypatch.setitem(sys.modules, "fake_stager", types.SimpleNamespace(stage=stage))
    monkeypatch.setattr(stage_from_run, "STAGERS", {"figure_x": "fake_stager"})
    assert stage_from_run.main([str(run), "--figure", "figure_x"]) == 0
    assert calls == ["git", "stage"]
    staged = json.loads((run / "figures_stage/STAGE.json").read_text())
    assert staged["assembled_by"]["commit"] == "unknown"
