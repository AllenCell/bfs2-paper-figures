"""Staging Figure 4 (the four-stage ablation, its companion and S6) from a BFS run folder."""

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
pytest.importorskip("skimage")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import stage_fig4_from_run as s  # noqa: E402

ND2 = {
    "F2-H": "h2b_high.nd2",
    "F2-L": "h2b_low.nd2",
    "F3-H": "caax_high.nd2",
    "F3-L": "caax_low.nd2",
}
SHAPE = (8, 40, 40)


def blob() -> np.ndarray:
    mask = np.zeros(SHAPE, np.uint16)
    mask[1:7, 10:30, 10:30] = 1  # 2,400 voxels, clear of the 8-pixel XY border
    return mask


def scene(cohort: str, i: int) -> str:
    return f"{Path(ND2[cohort]).stem}_S{i}"


def write_project(run: Path, name: str, cohort: str, scenes, params: dict[str, str]) -> Path:
    p = run / name
    (p / "configs").mkdir(parents=True)
    with open(p / "configs/processing_parameters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Parameter", "Value"])
        w.writerows(params.items())
    (p / "paths_csv").mkdir()
    with open(p / "paths_csv/file_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "scene_index", "selected"])
        for i in range(25):
            w.writerow([f"\\\\allen\\data\\{ND2[cohort]}", i, str(i in scenes)])
    return p


def write_masks(p: Path, cohort: str, chain: str, scenes, mask: np.ndarray) -> None:
    channel = 1 if cohort.startswith("F2") else 0
    for i in scenes:
        d = p / "segmented" / f"{chain}_3d_flows" / scene(cohort, i)
        d.mkdir(parents=True)
        name = f"{scene(cohort, i)}_C{channel}_T0001_cp_masks.tif"
        tifffile.imwrite(d / name, mask, photometric="minisblack")


def fig4_run(
    run: Path,
    scenes: dict[str, tuple[int, ...]] | None = None,
    full_field: tuple[int, ...] = (10,),
    full_field_roi: str = "False",
    wrong_chain: bool = False,
) -> Path:
    """Every cohort, model and stage over a few scenes; F3-H-S10 corrected full field."""
    scenes = scenes or {"F2-H": (0,), "F2-L": (0,), "F3-H": (0, 10), "F3-L": (0,)}
    image = np.arange(np.prod(SHAPE), dtype=np.uint16).reshape(SHAPE)
    rows = []
    for cohort, sel in scenes.items():
        channel = 1 if cohort.startswith("F2") else 0
        pre = write_project(run, f"pre_{cohort}", cohort, sel, {"voxel_z_um": "0.5"})
        for i in sel:
            for chain in s.CHAINS.values():
                d = pre / "preprocessed" / chain / scene(cohort, i)
                d.mkdir(parents=True)
                name = f"{scene(cohort, i)}_C{channel}_T0001.tif"
                tifffile.imwrite(d / name, image, photometric="minisblack")
        rows.append(dict(role="preprocess", cohort=cohort, project=pre.name))
        for model in s.MODELS:
            for stage, chain in s.CHAINS.items():
                folder = "Raw_Crop" if wrong_chain and stage == "br" else chain
                seg = write_project(run, f"{cohort}_{model}_{stage}", cohort, sel, {})
                empty = model == "cpsam" and stage == "br"
                write_masks(
                    seg, cohort, folder, sel, np.zeros(SHAPE, np.uint16) if empty else blob()
                )
                rows.append(
                    dict(role="segment", cohort=cohort, model=model, input=stage, project=seg.name)
                )
                if cohort == "F3-H" and full_field:
                    fix = write_project(
                        run,
                        f"full_{model}_{stage}",
                        cohort,
                        full_field,
                        {"seg_roi_enable": full_field_roi},
                    )
                    write_masks(fix, cohort, chain, full_field, blob())
                    rows.append(
                        dict(
                            role="segment",
                            cohort="F3-H-full-field",
                            model=model,
                            input=stage,
                            project=fix.name,
                            scenes=";".join(map(str, full_field)),
                        )
                    )
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project", "scenes"], restval="")
        w.writeheader()
        w.writerows(rows)
    return run


def case(cases, model, stage):
    return next(c for c in cases if c["model"] == model and c["input"] == stage)


def test_build_replaces_a_full_field_scene_but_keeps_its_reference(tmp_path):
    records, cases, corrected, sources, notes = s.build(load_handoff(fig4_run(tmp_path)))
    assert sorted(records) == ["F2-H-S00", "F2-L-S00", "F3-H-S00", "F3-H-S10", "F3-L-S00"]
    assert corrected == {"F3-H-S10"} and notes == []
    assert all(len(v) == 8 for v in cases.values())
    s10 = records["F3-H-S10"]
    assert "/F3-H_cpdino_restored/" in s10["layers"]["reference"]["path"]
    assert s10["layers"]["caax_denoised"]["path"].endswith("caax_high_S10_C0_T0001.tif")
    assert all("/full_" in c["pred_path"] for c in cases["F3-H-S10"])
    assert not case(cases["F3-H-S10"], "cpdino", "restored")["self"]
    s00 = cases["F3-H-S00"]
    assert case(s00, "cpdino", "restored")["self"] and not case(s00, "cpsam", "restored")["self"]
    assert all("/full_" not in c["pred_path"] for c in s00)
    assert records["F2-H-S00"]["layers"]["raw_image"]["path"].endswith(
        "Raw_Crop/h2b_high_S0/h2b_high_S0_C1_T0001.tif"
    )
    assert records["F2-H-S00"]["shape_zyx"] == list(SHAPE)
    assert sources["F3-L-S00"][1] == "caax_low_S0"


def test_build_without_full_field_rows_corrects_nothing(tmp_path):
    _, cases, corrected, _, _ = s.build(load_handoff(fig4_run(tmp_path, full_field=())))
    assert corrected == set() and case(cases["F3-H-S10"], "cpdino", "restored")["self"]


def test_build_refuses_a_full_field_correction_run_with_the_roi(tmp_path):
    with pytest.raises(BfsRunError, match="seg_roi_enable False"):
        s.build(load_handoff(fig4_run(tmp_path, full_field_roi="True")))


def test_build_refuses_masks_from_the_wrong_stage_chain(tmp_path):
    with pytest.raises(BfsRunError, match="br masks are in Raw_Crop_3d_flows"):
        s.build(load_handoff(fig4_run(tmp_path, wrong_chain=True)))


def test_build_refuses_a_full_field_correction_of_another_scene(tmp_path):
    run = fig4_run(
        tmp_path,
        scenes={"F2-H": (0,), "F2-L": (0,), "F3-H": (0, 11), "F3-L": (0,)},
        full_field=(11,),
    )
    with pytest.raises(BfsRunError, match=r"replaces scenes \[10\], got \[11\]"):
        s.build(load_handoff(run))


def test_build_refuses_a_reference_or_prediction_of_another_scene(tmp_path):
    run = fig4_run(tmp_path)
    for project in ("F2-L_cpdino_restored", "F2-L_cpsam_br"):
        file_list = run / project / "paths_csv/file_list.csv"
        original = file_list.read_text()
        file_list.write_text(original.replace("h2b_low.nd2", "other.nd2"))
        with pytest.raises(BfsRunError, match=f"{project}: scene 0 is other_S0, not h2b_low_S0"):
            s.build(load_handoff(run))
        file_list.write_text(original)


def test_score_scene_redoes_cases_when_the_raw_image_changes(tmp_path):
    records, cases, _, _, _ = s.build(load_handoff(fig4_run(tmp_path / "run")))
    work, rid = tmp_path / "work", "F2-H-S00"
    first = s.score_scene(work, records[rid], cases[rid])
    raw = Path(records[rid]["layers"]["raw_image"]["path"])
    tifffile.imwrite(raw, np.full(SHAPE, 7, np.uint16), photometric="minisblack")
    second = s.score_scene(work, records[rid], cases[rid])
    assert {r["raw_sha256"] for r in first} != {r["raw_sha256"] for r in second}
    assert {r["raw_sha256"] for r in second} == {s.digest(raw)}
    cnr = pd.read_csv(Path(second[0]["case_dir"]) / "objects.csv.gz").local_cnr
    assert cnr.isna().all()  # a flat image has no background spread


def test_orders_reproduce_the_published_table_layout():
    data = ROOT / "data/figure4_ablation_2026-09-23"
    records = {
        f"{c}-S{i:02d}": dict(figure=meta["figure"])
        for c, meta in s.COHORTS.items()
        for i in range(25)
    }
    scores, objects = s.orders(records, {"F3-H-S10"})
    published = pd.read_csv(data / "stack_scores.csv", usecols=s.KEY)[s.KEY]
    assert scores == list(published.itertuples(index=False, name=None))
    table = pd.read_csv(data / "reference_object_scores.csv.gz", usecols=s.KEY)[s.KEY]
    assert objects == list(table.drop_duplicates().itertuples(index=False, name=None))


def test_scored_tables_keep_the_published_columns_and_blank_cells(tmp_path):
    records, cases, corrected, _, _ = s.build(load_handoff(fig4_run(tmp_path / "run")))
    work = tmp_path / "work"
    results = [row for rid in records for row in s.score_scene(work, records[rid], cases[rid])]
    assert len(results) == 40
    again = s.score_scene(work, records["F2-H-S00"], cases["F2-H-S00"])  # cached
    assert {r["case_dir"] for r in again} <= {r["case_dir"] for r in results}
    scores, ap, obj = s.tables(results, records, corrected)
    assert list(scores.columns) == s.SCORE_COLUMNS and len(ap) == 400 and len(obj) == 40
    assert list(ap.columns) == s.AP_COLUMNS and list(obj.columns) == s.OBJECT_COLUMNS
    assert scores["stack"].tolist()[:4] == ["F2-H-S00"] * 4
    assert scores["stack"].tolist()[-8:] == ["F3-H-S10"] * 8
    endpoint = scores.input.isin(["raw", "restored"]) & scores["stack"].ne("F3-H-S10")
    assert (
        scores.loc[endpoint, "variant"].tolist() == ["nuclei"] * 8 + ["cell_by_nuclei_expand"] * 8
    )
    assert scores.loc[~endpoint, ["variant", "raw_sha256"]].isna().all().all()
    assert scores.loc[endpoint, "empty_prediction"].isna().all()
    assert scores.loc[endpoint, "raw_sha256"].notna().all()
    empty = scores[scores.n_prediction_scored.eq(0)]
    assert set(empty.model) == {"cpsam"} and set(empty.input) == {"br"} and empty.ap50.eq(0).all()
    assert empty.empty_prediction.eq(True).all()
    selfs = scores[scores.self_reference]
    assert sorted(selfs["stack"]) == ["F2-H-S00", "F2-L-S00", "F3-H-S00", "F3-L-S00"]
    assert scores.loc[scores.input.ne("br") | scores.model.ne("cpsam"), "ap50"].eq(1).all()
    s.write_tables(tmp_path / "out", scores, ap, obj)
    out = tmp_path / "out"
    assert pd.read_csv(out / "coverage.csv").scenes.sum() == 40
    assert len(pd.read_csv(out / "mask_manifest.csv")) == 80
    depth = pd.read_csv(out / "miss_volume_by_depth.csv")
    assert set(depth.figure) == {2, 3} and depth.n_reference.gt(0).all()


def test_stage_examples_writes_sections_and_the_given_header(tmp_path):
    import stage_figure4_overlays as overlays

    ref, image = blob(), np.arange(np.prod(SHAPE), dtype=np.uint16).reshape(SHAPE)
    tifffile.imwrite(tmp_path / "ref.tif", ref, photometric="minisblack")
    tifffile.imwrite(tmp_path / "img.tif", image, photometric="minisblack")
    digest = overlays.digest(tmp_path / "ref.tif")
    pd.DataFrame(
        [
            dict(
                stack="F2-H-S00",
                model="cpsam",
                input=stage,
                reference_path=str(tmp_path / "ref.tif"),
                reference_sha256=digest,
                prediction_path=str(tmp_path / "ref.tif"),
                prediction_sha256=digest,
                n_reference=1,
                n_prediction_scored=1,
                ap50=1.0,
                recall05=1.0,
            )
            for stage in s.STAGES
        ]
    ).to_csv(tmp_path / "scores.csv", index=False)
    section = dict(z=3, y=20, x=20, crop_zyx=[0, 8, 5, 35, 5, 35])
    info = dict(scene="F2-H-S00", shape_zyx=list(SHAPE), sections=[section, section], sources={})
    (tmp_path / "sel.json").write_text(json.dumps({"powers": {"high": {"metadata": info}}}))
    calls = []

    def image_source(figure, rid, stage, meta):
        calls.append((figure, rid, stage))
        return dict(path=str(tmp_path / "img.tif"), sha256=overlays.digest(tmp_path / "img.tif"))

    result = overlays.stage_examples(
        tmp_path / "scores.csv", [(2, tmp_path / "sel.json")], image_source, tmp_path / "o", run="x"
    )
    assert list(result) == ["schema_version", "kind", "scores_sha256", "run", "examples"]
    assert calls == [(2, "F2-H-S00", stage) for stage in s.STAGES]
    meta = result["examples"]["F2-H-S00"]["metadata"]
    assert meta["power"] == "high" and meta["xy_crop_y0_y1_x0_x1"] == [0, 40, 0, 40]
    assert meta["sources"]["br_pred"]["eligible_labels"] == [1]
    with np.load(tmp_path / "o/F2-H-S00.npz") as saved:
        assert saved["br_atten_1_xy"].shape == (40, 40) and saved["reference_0_xz"].shape == (8, 30)
    assert json.loads((tmp_path / "o/metadata.json").read_text()) == result
