"""Staging Figure 3, its montage, S4 and the graphical abstract from a plain BFS run folder."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff

tifffile = pytest.importorskip("tifffile")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

ND2 = {"F3-H": "high_plate.nd2", "F3-L": "low_plate.nd2"}
CHAINS = {"raw": "Raw_Crop", "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"}
SHAPE = (192, 32, 32)
"""Deep enough for the 95 um section plane at 0.5 um, wide enough for the 8-pixel border rule."""


def write_params(path: Path, rows: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Parameter", "Value", "Stage", "Description"])
        for k, v in rows.items():
            w.writerow([k, v, "segment", "x"])


def project(root: Path, name: str, cohort: str, scenes, params: dict[str, str]) -> Path:
    p = root / name
    write_params(p / "configs/processing_parameters.csv", params)
    (p / "paths_csv").mkdir(parents=True)
    with open(p / "paths_csv/file_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "br_path", "scene_index", "valid", "selected"])
        for i, on in scenes.items():
            w.writerow([f"\\\\allen\\data\\{ND2[cohort]}", "", i, "True", str(on)])
    return p


def scene_name(cohort: str, i: int) -> str:
    return f"{Path(ND2[cohort]).stem}_S{i}"


def volume(kind: str) -> np.ndarray:
    if kind == "image":
        return (np.arange(np.prod(SHAPE)) % 977).astype(np.uint16).reshape(SHAPE)
    labels = np.zeros(SHAPE, np.uint16)
    labels[:, 8:20, 8:20] = 1
    labels[:, 22:24, 22:24] = 2  # too small to score: dropped by the eligibility rule
    return labels


def write(path: Path, kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, volume(kind), photometric="minisblack")


def figure3_run(root: Path, scenes=(0, 7, 22), wrong_chain=False, voxel_xy="0.1625") -> Path:
    """A miniature Figure 3 run: both cohorts, every model and input, one replacement row."""
    from score_figure3_reference_options import MODELS

    rows = []
    for cohort in ND2:
        sel = dict.fromkeys(scenes, True)
        pre = project(root, f"pre_{cohort}", cohort, sel, {"voxel_xy_um": voxel_xy})
        for i in scenes:
            for chain in CHAINS.values():
                d = pre / "preprocessed" / chain / scene_name(cohort, i)
                write(d / f"{scene_name(cohort, i)}_C0_T0001.tif", "image")
        rows.append(dict(role="preprocess", cohort=cohort, project=pre.name))
        for model in MODELS:
            for condition, chain in CHAINS.items():
                folder = "Raw_Crop" if wrong_chain and condition == "restored" else chain
                for suffix, picked in (("", scenes), ("_repl", scenes[-1:])):
                    if suffix and cohort == "F3-H":
                        continue
                    seg = project(
                        root,
                        f"{cohort}_{model}_{condition}{suffix}",
                        cohort,
                        {i: i in picked for i in scenes},
                        {"seg_model_cyto": model, "seg_roi_enable": str(not suffix)},
                    )
                    for i in picked:
                        d = seg / "segmented" / f"{folder}_3d_flows" / scene_name(cohort, i)
                        write(d / f"{scene_name(cohort, i)}_C0_T0001_cp_masks.tif", "labels")
                    rows.append(
                        dict(
                            role="segment",
                            cohort=cohort,
                            model=model,
                            input=condition,
                            project=seg.name,
                            scenes=str(picked[0]) if suffix else "",
                        )
                    )
    with open(root / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project", "scenes"])
        w.writeheader()
        w.writerows(rows)
    return root


def test_build_orders_records_like_the_published_study(tmp_path):
    import stage_fig3_from_run as s

    records, cases, notes = s.build(load_handoff(figure3_run(tmp_path, voxel_xy="0.2")))
    assert [r["id"] for r in records] == [
        "F3-H-S07",
        "F3-H-S22",
        "F3-L-S00",
        "F3-H-S00",
        "F3-L-S07",
        "F3-L-S22",
    ]
    assert all(len(cases[r["id"]]) == 8 for r in records)
    high = records[0]
    assert high["shape_zyx"] == list(SHAPE) and high["irradiance_mW_cm2"] == 1120
    assert high["layers"]["raw_image"]["path"].endswith(
        "Raw_Crop/high_plate_S7/high_plate_S7_C0_T0001.tif"
    )
    assert high["layers"]["caax_denoised"]["path"].endswith(
        f"{CHAINS['restored']}/high_plate_S7/high_plate_S7_C0_T0001.tif"
    )
    ref = next(c for c in cases["F3-H-S07"] if c["model"] == "cpdino" and c["input"] == "restored")
    assert high["layers"]["reference"]["path"] == ref["prediction_path"]
    assert ref["expected_predictions"] is None
    assert ref["protocol"] == {"seg_model_cyto": "cpdino", "seg_roi_enable": "True"}
    replaced = next(c for c in cases["F3-L-S22"] if c["model"] == "cpsam")
    assert "F3-L_cpsam_raw_repl" in replaced["prediction_path"]
    assert replaced["protocol"]["seg_roi_enable"] == "False"
    assert len(notes) == 2 and notes[1].startswith("F3-L: pre_F3-L has voxel_xy_um=0.2")


def test_build_refuses_masks_from_the_wrong_input_chain(tmp_path):
    import stage_fig3_from_run as s

    with pytest.raises(BfsRunError, match="restored masks are in Raw_Crop_3d_flows"):
        s.build(load_handoff(figure3_run(tmp_path, wrong_chain=True)))


def published_metadata(root: Path, reference: Path) -> None:
    """A stand-in for the committed data/figure3_matched_review/metadata.json."""
    from score_matched_benchmark import digest

    comparison = dict(path=str(reference), sha256=digest(reference), model="fine-tuned cpdino")
    powers = {p: dict(metadata=dict(sources=dict(comparison=comparison))) for p in ("high", "low")}
    path = root / "data/figure3_matched_review/metadata.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(powers=powers)))


def test_build_refuses_masks_of_another_scene(tmp_path):
    import stage_fig3_from_run as s

    run = figure3_run(tmp_path)
    file_list = run / "F3-L_cpsam_raw/paths_csv/file_list.csv"
    file_list.write_text(file_list.read_text().replace("low_plate.nd2", "other_plate.nd2"))
    with pytest.raises(BfsRunError, match="scene 0 is other_plate_S0, not low_plate_S0"):
        s.build(load_handoff(run))


def test_historical_reference_is_read_from_the_published_metadata_and_hash_checked(
    tmp_path, monkeypatch
):
    import stage_fig3_from_run as s

    reference = tmp_path / "historical.tif"
    write(reference, "labels")
    published_metadata(tmp_path, reference)
    monkeypatch.setattr(s, "ROOT", tmp_path)
    got = s.historical_reference("low")
    assert got["path"] == str(reference) and got["model"] == "fine-tuned cpdino"
    tifffile.imwrite(reference, np.zeros(SHAPE, np.uint16), photometric="minisblack")
    with pytest.raises(BfsRunError, match=r"historical low-power reference .* missing or changed"):
        s.historical_reference("low")


def test_stage_sections_writes_the_section_datasets_the_renderers_read(tmp_path, monkeypatch):
    import stage_fig3_from_run as s
    from score_matched_benchmark import digest

    run = figure3_run(tmp_path / "run", scenes=(0,))
    reference = tmp_path / "historical.tif"
    write(reference, "labels")
    published_metadata(tmp_path, reference)
    monkeypatch.setattr(s, "ROOT", tmp_path)
    rows = load_handoff(run)
    records, cases, _ = s.build(rows)
    summary = pd.DataFrame(
        [
            dict(
                stack=r["id"],
                model=c["model"],
                input=c["input"],
                prediction_path=c["prediction_path"],
                prediction_sha256=c["prediction_sha256"],
                reference_sha256=digest(r["layers"]["reference"]["path"]),
            )
            for r in records
            for c in cases[r["id"]]
        ]
    )
    out = tmp_path / "out"
    (out / s.T3).mkdir(parents=True)
    summary.to_csv(out / s.T3 / "stack_scores.csv", index=False)
    (out / s.T3 / "source_masks.json").write_text("{}")
    s.stage_sections(summary, records, rows, out)

    meta = json.loads((out / s.M3 / "metadata.json").read_text())
    assert meta["study_sha256"] == digest(out / s.T3 / "source_masks.json")
    info = meta["powers"]["low"]["metadata"]
    assert info["scene"] == "F3-L-S00" and info["irradiance_mW_cm2"] == 140
    assert list(info["sources"]) == [
        "raw",
        "restored",
        "comparison",
        "raw_pred",
        "restored_pred",
        "new_cpdino",
    ]
    assert info["sources"]["comparison"]["path"] == str(reference)
    assert info["sources"]["new_cpdino"]["eligible_labels"] == [1]
    assert info["sources"]["raw_pred"]["scoring_receipt"].endswith(
        "F3-L_cpsam_raw_repl/configs/processing_parameters.csv"
    )  # scene 0 of F3-L is the replacement row's
    assert [section["z"] for section in info["sections"]] == [30, 90, 150, 190]
    with np.load(out / s.M3 / "low_sections.npz") as archive:
        assert len(archive.files) == 6 * 4 * 3
        assert set(np.unique(archive["new_cpdino_0_xy"])) == {0, 1}
    alt = json.loads((out / s.M3 / "alternative_models.json").read_text())
    assert alt["score_table"] == f"data/{s.T3}/stack_scores.csv"
    assert alt["score_table_sha256"] == digest(out / s.T3 / "stack_scores.csv")
    assert sorted(alt["models"]) == ["cpdino", "cpdino-vitb", "cpsam_v2"]
    assert alt["models"]["cpdino"]["high"]["sources"]["raw_pred"]["cellprob"] == -6


def test_stage_sections_refuses_a_changed_prediction(tmp_path, monkeypatch):
    import stage_fig3_from_run as s

    run = figure3_run(tmp_path / "run", scenes=(0,))
    rows = load_handoff(run)
    records, cases, _ = s.build(rows)
    summary = pd.DataFrame(
        [
            dict(
                stack=r["id"],
                model=c["model"],
                input=c["input"],
                prediction_path=c["prediction_path"],
                prediction_sha256="0" * 64,
            )
            for r in records
            for c in cases[r["id"]]
        ]
    )
    out = tmp_path / "out"
    (out / s.T3).mkdir(parents=True)
    (out / s.T3 / "source_masks.json").write_text("{}")
    monkeypatch.setattr(s, "historical_reference", lambda power: {})
    with pytest.raises(AssertionError):
        s.stage_sections(summary, records, rows, out)


def test_figure3_scorer_accepts_cases_without_an_expected_count(tmp_path):
    import stage_fig3_from_run as s
    from score_figure3_reference_options import plan_scene, score_scene

    records, cases, _ = s.build(load_handoff(figure3_run(tmp_path / "run", scenes=(0,))))
    plan = plan_scene(records[0], cases[records[0]["id"]])
    assert plan["reference_path"] == records[0]["layers"]["reference"]["path"]
    assert plan["raw_path"] == records[0]["layers"]["raw_image"]["path"]
    result = score_scene(tmp_path / "scored", records[0], cases[records[0]["id"]])
    assert result["stack"] == "F3-L-S00" and not result["reused"]
    scores = pd.read_csv(tmp_path / "scored/scenes/F3-L-S00/stack_scores.csv")
    assert len(scores) == 8 and scores.ap50.eq(1).all() and scores.n_prediction_scored.eq(1).all()
