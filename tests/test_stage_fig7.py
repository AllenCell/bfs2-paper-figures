"""Staging Figure 7's classifier data from the BFS feature projects of a run folder."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import stage_fig7_from_run as s7  # noqa: E402

KEYS = ["scene_id", "timepoint", "object_id"]


def write_project(root: Path, name: str, chains: list[str], source: str = "") -> Path:
    """A BFS project as a feature run leaves it: configs, file list and features/ tables."""
    p = root / name
    (p / "configs").mkdir(parents=True)
    (p / "paths_csv").mkdir()
    (p / "features").mkdir()
    with open(p / "configs/processing_parameters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Parameter", "Value", "Stage", "Description"])
        w.writerow(["feat_input_source", source, "features", "x"])
    with open(p / "paths_csv/file_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "br_path", "scene_index", "valid", "selected"])
        w.writerow(["\\\\allen\\data\\plate_A1.nd2", "", 0, "True", "True"])
    for chain in chains:
        pd.DataFrame(
            {
                "scene_id": ["plate_A1_S0"] * 2,
                "timepoint": [1, 1],
                "object_id": [1, 2],
                f"cp_Intensity_MeanIntensity_C1_nuclei_{chain}": [1.0, 2.0],
            }
        ).to_csv(p / "features" / f"{chain}_features.csv", index=False)
    return p


def write_run(run: Path, rows: list[dict] | None = None, one_project: bool = False) -> Path:
    run.mkdir(parents=True, exist_ok=True)
    if rows is None:
        if one_project:
            write_project(run, "classifier", list(s7.CHAINS.values()))
        rows = []
        for stage, chain in s7.CHAINS.items():
            name = "classifier" if one_project else f"feat_{stage}"
            if not one_project:
                write_project(run, name, [chain], f"preprocessed/{chain}")
            rows.append(dict(role="features", cohort="F7", input=stage, project=name))
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project", "scenes"])
        w.writeheader()
        w.writerows(rows)
    return run


@pytest.fixture
def annotations(tmp_path, monkeypatch):
    """A pinned annotation folder of our own, standing in for data/mitotic_annotations_*."""
    folder = tmp_path / "annotations_in_repo"
    folder.mkdir()
    (folder / s7.EXPORT).write_text(
        "object_id,timepoint,label,scene_id\n1,1,metaphase,plate_A1_S0\n"
    )
    (folder / s7.REVIEW).write_text("scene_id,object_id,timepoint,mask_qc\r\n")
    monkeypatch.setattr(s7, "ANNOTATIONS", folder)
    monkeypatch.setattr(
        s7,
        "PINNED",
        {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in (s7.EXPORT, s7.REVIEW)},
    )
    return folder


def fake_build(root: Path, target: Path, workers: int) -> None:
    """The outputs the classifier scripts write, small enough to read back."""
    for name in s7.OUTPUTS:
        (target / name).write_bytes(b"x")
    pd.DataFrame(
        [
            dict(variant=v, feature_set=s, metric="auroc", value=0.9)
            for v in ("Raw", "+ BR", "+ Z-atten.", "+ Denoise")
            for s in ("all", "filtered")
        ]
    ).to_csv(target / "scores.csv", index=False)
    pd.DataFrame([dict(zip(KEYS, ("plate_A1_S0", 1, 1), strict=True))]).to_csv(
        target / "out_of_fold_probabilities.csv.gz", index=False
    )
    pd.DataFrame({"variant": ["Raw", "+ Denoise"]}).to_csv(target / "learning_curve.csv")
    for name in (
        "mitotic_fnr_vs_z.csv",
        "miss_rate_tests.csv",
        "phase_recall_tests.csv",
        "scene_bootstrap.csv",
    ):
        pd.DataFrame({"n": [1]}).to_csv(target / name, index=False)


def test_load_handoff_accepts_the_features_role(tmp_path):
    rows = load_handoff(write_run(tmp_path / "run"))
    assert {r.role for r in rows} == {"features"}


def test_feature_tables_reads_one_project_per_stage_or_one_for_all(tmp_path):
    tables = s7.feature_tables(load_handoff(write_run(tmp_path / "run")))
    assert {s: p.name for s, p in tables.items()} == {
        s: f"{c}_features.csv" for s, c in s7.CHAINS.items()
    }
    assert tables["raw"].parent.parent.name == "feat_raw"
    shared = s7.feature_tables(load_handoff(write_run(tmp_path / "one", one_project=True)))
    assert {p.parent.parent.name for p in shared.values()} == {"classifier"}


def test_feature_tables_refuses_a_missing_stage_scenes_or_table(tmp_path):
    run = write_run(tmp_path / "run")
    rows = [r for r in load_handoff(run) if r.input != "br"]
    with pytest.raises(BfsRunError, match="input=br, found 0"):
        s7.feature_tables(rows)
    write_run(
        run,
        [
            dict(
                role="features",
                cohort="F7",
                input=s,
                project=f"feat_{s}",
                scenes="0" * (s == "raw"),
            )
            for s in s7.CHAINS
        ],
    )
    with pytest.raises(BfsRunError, match="names scenes"):
        s7.feature_tables(load_handoff(run))
    write_run(
        run, [dict(role="features", cohort="F7", input=s, project=f"feat_{s}") for s in s7.CHAINS]
    )
    (run / "feat_restored/features" / f"{s7.CHAINS['restored']}_features.csv").unlink()
    with pytest.raises(BfsRunError, match="missing features/BROffsetCorrected_Atten"):
        s7.feature_tables(load_handoff(run))


def test_classifier_root_links_tables_and_refuses_changed_annotations(tmp_path, annotations):
    tables = s7.feature_tables(load_handoff(write_run(tmp_path / "run")))
    root = s7.classifier_root(tables, tmp_path / "work")
    for stage, chain in s7.CHAINS.items():
        link = root / "features" / f"{chain}_features.csv"
        assert link.is_symlink() and link.resolve() == tables[stage].resolve()
    assert (root / "annotations" / s7.REVIEW).read_bytes().endswith(b"\r\n")
    (annotations / s7.EXPORT).write_text("object_id,timepoint,label,scene_id\n")
    with pytest.raises(BfsRunError, match="not the pinned"):
        s7.classifier_root(tables, tmp_path / "work2")


def test_build_runs_the_published_leaf3_steps_with_the_worker_cap(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    calls = []

    def run(command, cwd, env, stdout, stderr):
        calls.append((command, env["LOKY_MAX_CPU_COUNT"]))
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(s7.subprocess, "run", run)
    target = tmp_path / "data" / s7.DATASET
    target.mkdir(parents=True)
    s7.build(tmp_path / "root", target, 6)
    scripts = [Path(c[3]).name for c, _ in calls]
    assert scripts == [
        "compare_mitotic_ablation.py",
        "plot_mitotic_depth_stability.py",
        "test_mitotic_miss_rate.py",
        "test_phase_recall.py",
        "scene_bootstrap_mitotic.py",
        "learning_curve_mitotic.py",
    ]
    assert {w for _, w in calls} == {"6"}
    first = calls[0][0]
    assert first[first.index("--min-samples-leaf") + 1] == "3"
    assert first[first.index("--annotations") + 1].endswith(f"annotations/{s7.EXPORT}")
    assert calls[1][0][-1] == str(target / "mitotic_fnr_vs_z")


def test_build_stops_on_a_failed_step(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.setattr(s7.subprocess, "run", lambda *a, **k: type("Done", (), {"returncode": 3})())
    target = tmp_path / "data" / s7.DATASET
    target.mkdir(parents=True)
    with pytest.raises(SystemExit, match=r"compare_mitotic_ablation\.py failed"):
        s7.build(tmp_path / "root", target, 1)


def test_feature_tables_refuses_a_project_that_measured_another_stage(tmp_path):
    run = write_run(tmp_path / "run")
    params = run / "feat_raw/configs/processing_parameters.csv"
    restored = s7.CHAINS["restored"]
    params.write_text(
        params.read_text().replace("preprocessed/Raw_Crop", f"preprocessed/{restored}")
    )
    with pytest.raises(BfsRunError, match=f"feat_input_source=preprocessed/{restored}"):
        s7.feature_tables(load_handoff(run))
    params.write_text(params.read_text().replace(restored, "Raw_Crop\\"))
    assert s7.feature_tables(load_handoff(run))["raw"].name == "Raw_Crop_features.csv"


def test_build_names_the_extra_when_sklearn_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(s7.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="membrane-review"):
        s7.build(tmp_path, tmp_path, 1)


def test_stage_from_run_writes_the_figure7_dataset(tmp_path, monkeypatch, annotations):
    import stage_from_run

    run = write_run(tmp_path / "run")
    monkeypatch.setattr(s7, "build", fake_build)
    assert (
        stage_from_run.main([str(run), "--figure", "figure_7", "--work", str(tmp_path / "w")]) == 0
    )
    stage = json.loads((run / "figures_stage/STAGE.json").read_text())
    assert stage["figures"] == ["figure_7"]
    assert sorted(stage["datasets"][s7.DATASET]) == sorted(s7.OUTPUTS)
    assert any("feat_input_source=preprocessed/Raw_Crop" in n for n in stage["notes"])
    assert not (run / "figures_stage" / annotations.name).exists()


def test_renderer_checks_refuse_a_missing_output(tmp_path):
    folder = tmp_path / s7.DATASET
    folder.mkdir()
    fake_build(tmp_path, folder, 1)
    s7.renderer_checks(folder)
    (folder / "learning_curve.csv").unlink()
    with pytest.raises(AssertionError):
        s7.renderer_checks(folder)


def test_build_writes_the_scene_bootstrap_panel_e_reads(tmp_path, monkeypatch):
    """A regenerated headline needs scene_bootstrap.csv, or panel E loses its intervals."""
    pytest.importorskip("sklearn")
    calls = []
    monkeypatch.setattr(
        s7.subprocess,
        "run",
        lambda command, **k: calls.append(command) or type("Done", (), {"returncode": 0})(),
    )
    target = tmp_path / "data" / s7.DATASET
    target.mkdir(parents=True)
    s7.build(tmp_path / "root", target, 1)
    (step,) = [c for c in calls if Path(c[3]).name == "scene_bootstrap_mitotic.py"]
    assert step[step.index("--probs") + 1] == str(target / "out_of_fold_probabilities.csv.gz")
    assert step[step.index("--out") + 1] == str(target / "scene_bootstrap.csv")
    assert "scene_bootstrap.csv" in s7.OUTPUTS


def test_renderer_checks_refuse_a_stage_without_the_scene_bootstrap(tmp_path):
    folder = tmp_path / s7.DATASET
    folder.mkdir()
    fake_build(tmp_path, folder, 1)
    (folder / "scene_bootstrap.csv").unlink()
    with pytest.raises(AssertionError):
        s7.renderer_checks(folder)
