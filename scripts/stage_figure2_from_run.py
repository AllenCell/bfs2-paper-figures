"""Stage Figure 2 and S2 data from a BFS run folder (see ``bfs_figures.library.bfs_run``).

The run names 16 segmentation projects (F2-H and F2-L, four models, raw and restored
input) and one preprocessing project per cohort. Validated replacement scenes are extra
``segment`` rows with ``scenes``. This scores the 400 masks against each scene's
restored-cpdino mask with the published scorer, then writes the two datasets the
figures read::

    <out>/figure2_reference_options_2026-09-23/matched_cpdino/   scores (panels A-D)
    <out>/figure2_matched/                                       sections (panels E/F, S2)

Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from render_figure2_orthogonal_preview import read_sections, select_sections_from_planes
from score_figure2_reference_options import MODELS, score_all
from score_matched_benchmark import digest, write_json

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project, resolve

FIGURES = ["figure_2", "supp_figure_2"]
T2 = "figure2_reference_options_2026-09-23/matched_cpdino"
M2 = "figure2_matched"
CHANNEL = 1
"""H2B, the nuclear channel."""
CHAINS = {"raw": "Raw_Crop", "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"}
"""The preprocessed folder each input reads; its masks are in segmented/<chain>_3d_flows."""
COHORTS = {
    "F2-H": dict(power="high", irradiance_mW_cm2=1820, spacing_zyx_um=[0.5, 0.161888, 0.161888]),
    "F2-L": dict(power="low", irradiance_mW_cm2=224, spacing_zyx_um=[0.5, 0.1625, 0.1625]),
}
"""Spacing is the ND2 header's, as the published study used. BFS output TIFFs carry none,
and the F2-H project CSVs pin voxel_xy_um=0.1625; a project that disagrees is reported."""
FIRST = (24, 21)
"""Scenes drawn in panels E/F come first; then every scene by index, high before low."""
EF = {"high": "F2-H-S24", "low": "F2-L-S21"}
S2_MODELS = ("cpsam_v2", "cpdino", "cpdino-vitb")
PROTOCOL_KEYS = (
    "seg_model_nuc",
    "seg_nuclei_input_source",
    "seg_nuclei_method",
    "seg_anisotropy_override_value",
    "seg_downsample",
    "seg_nuclei_cellprob_threshold",
    "seg_roi_enable",
    "seg_roi_extend_dim_edges",
    "seg_flow_enable_percentile_stretch",
)


def record_id(cohort: str, index: int) -> str:
    return f"{cohort}-S{index:02d}"


def order(ids: list[str]) -> list[str]:
    def key(rid):
        cohort, scene = rid.rsplit("-S", 1)
        index = int(scene)
        first = FIRST.index(index) if index in FIRST else len(FIRST)
        return (first, index, list(COHORTS).index(cohort))

    return sorted(ids, key=key)


def shape_of(path: Path) -> list[int]:
    with tifffile.TiffFile(path) as tif:
        shape = tif.series[0].shape
    if len(shape) == 4 and shape[1] == 1:  # (z, 1, y, x), as score_matched_benchmark.read squeezes
        shape = (shape[0], *shape[2:])
    if len(shape) != 3:
        raise BfsRunError(f"{path}: expected a z, y, x volume, got shape {shape}")
    return [int(v) for v in shape]


def build(rows: list[HandoffRow]) -> tuple[list[dict], dict[str, list[dict]], list[str]]:
    """Records (the scorer's study records), cases {stack: [8 cases]}, and notes."""
    records, cases, notes = {}, {}, []
    for cohort, meta in COHORTS.items():
        pre = resolve(rows, "preprocess", cohort)
        for project in {id(p): p for p in pre.values()}.values():
            xy = project.params.get("voxel_xy_um", "")
            if xy and abs(float(xy) - meta["spacing_zyx_um"][1]) > 1e-6:
                notes.append(
                    f"{cohort}: {project.path.name} has voxel_xy_um={xy}; "
                    "scored with the ND2 header's "
                    f"{meta['spacing_zyx_um'][1]}"
                )
        arms = {(m, c): resolve(rows, "segment", cohort, m, c) for m in MODELS for c in CHAINS}
        for index, project in sorted(pre.items()):
            scene = project.scenes()[index]
            rid = record_id(cohort, index)
            raw = project.image(CHAINS["raw"], scene, CHANNEL)
            restored = project.image(CHAINS["restored"], scene, CHANNEL)
            scene_cases = []
            for (model, condition), sources in arms.items():
                if index not in sources:
                    raise BfsRunError(
                        f"{cohort} {model} {condition}: no project segments scene {index}"
                    )
                seg: Project = sources[index]
                folder = seg.mask_folder().name
                if not folder.startswith(CHAINS[condition] + "_"):
                    raise BfsRunError(
                        f"{seg.path}: {condition} masks are in {folder}, not {CHAINS[condition]}_*"
                    )
                mask = seg.mask(seg.scenes()[index], CHANNEL)
                stat = mask.stat()
                scene_cases.append(
                    dict(
                        model=model,
                        input=condition,
                        prediction_path=str(mask),
                        prediction_sha256=digest(mask),
                        source_size=stat.st_size,
                        source_mtime_ns=stat.st_mtime_ns,
                        original_score_receipt=str(seg.params_csv),
                        original_score_receipt_sha256=digest(seg.params_csv),
                        protocol={k: seg.params[k] for k in PROTOCOL_KEYS if k in seg.params},
                        expected_predictions=None,
                    )
                )
            ref = next(
                c for c in scene_cases if c["model"] == "cpdino" and c["input"] == "restored"
            )
            records[rid] = dict(
                id=rid,
                figure=2,
                power=meta["power"],
                scene=scene,
                shape_zyx=shape_of(Path(ref["prediction_path"])),
                spacing_zyx_um=meta["spacing_zyx_um"],
                irradiance_mW_cm2=meta["irradiance_mW_cm2"],
                layers=dict(
                    raw_image=dict(path=str(raw)),
                    h2b_denoised=dict(path=str(restored)),
                    reference=dict(path=ref["prediction_path"]),
                ),
            )
            cases[rid] = scene_cases
    return [records[i] for i in order(list(records))], cases, notes


def stage_tables(scoring: Path, out: Path, run_info: dict) -> pd.DataFrame:
    prov = json.loads((scoring / "tables/provenance.json").read_text())
    assert prov["predictions"] == 400 and prov["self_comparisons"] == 50
    for name, checksum in prov["outputs"].items():
        assert digest(scoring / "tables" / name) == checksum, name
    target = out / T2
    target.mkdir(parents=True)
    summary = pd.read_csv(scoring / "tables/stack_scores.csv")
    plans = {}
    for rid, group in summary.groupby("stack"):
        plan = json.loads((scoring / "scenes" / rid / "sources.json").read_text())
        plans[rid] = plan
        assert len(plan["cases"]) == 8 and group.reference_sha256.nunique() == 1
        ref = group[(group.model == "cpdino") & (group.input == "restored")].iloc[0]
        assert group.n_reference.eq(ref.n_prediction_scored).all()
        assert ref.prediction_sha256 == ref.reference_sha256
    controls = summary[summary.self_reference]
    assert len(controls) == 50 and controls[["ap50", "recall05", "mean_best_iou"]].eq(1).all().all()
    for f in (scoring / "tables").iterdir():
        if f.is_file():
            shutil.copy2(f, target / f.name)
    write_json(target / "source_masks.json", plans)
    write_json(
        target / "validation.json",
        dict(
            comparisons=400,
            scenes=50,
            self_comparisons=50,
            same_restored_cpdino_reference_for_every_model_and_input_within_scene=True,
            all_self_comparisons_exact=True,
            inference_run=True,
            inference="BFS run folder; per-case parameters in source_masks.json (protocol)",
            bfs_run=run_info,
            study_provenance=json.loads((scoring / "study_provenance.json").read_text()),
            outputs={p.name: digest(p) for p in sorted(target.glob("*.csv*"))},
        ),
    )
    return summary


def stage_sections(summary: pd.DataFrame, records: list[dict], out: Path) -> None:
    by_id = {r["id"]: r for r in records}
    target = out / M2
    target.mkdir(parents=True)
    metadata = {
        "schema_version": 1,
        "kind": "lossless native sections, not raw-volume replacement",
        "study_sha256": digest(out / T2 / "source_masks.json"),
        "powers": {},
    }
    for power, rid in EF.items():
        record = by_id[rid]
        shape, spacing = record["shape_zyx"], record["spacing_zyx_um"]
        pick = {(r.model, r.input): r for r in summary[summary["stack"] == rid].itertuples()}
        ref = pick[("cpdino", "restored")]
        with tifffile.TiffFile(ref.prediction_path) as tif:
            planes = [tif.pages[50].asarray(), tif.pages[170].asarray()]
        specs = select_sections_from_planes(planes, rid, shape, spacing)
        sources, views = {}, {}
        for condition, layer in [("raw", "raw_image"), ("restored", "h2b_denoised")]:
            path = Path(record["layers"][layer]["path"])
            sources[condition] = dict(path=str(path), sha256=digest(path))
            views[condition] = read_sections(path, specs, shape)
        for name, model, condition in [
            ("comparison", "cpdino", "restored"),
            ("raw_pred", "cpsam", "raw"),
            ("restored_pred", "cpsam", "restored"),
        ]:
            r = pick[(model, condition)]
            assert digest(r.prediction_path) == r.prediction_sha256
            views[name] = read_sections(Path(r.prediction_path), specs, shape)
            sources[name] = dict(
                path=r.prediction_path,
                sha256=r.prediction_sha256,
                model=model,
                input=condition,
                nuclear_cellprob=0,
            )
        limits = {
            c: np.percentile(np.stack([s["xy"] for s in views[c]]), [1, 99.5])
            for c in ["raw", "restored"]
        }
        info = dict(
            scene=rid,
            irradiance_mW_cm2=record["irradiance_mW_cm2"],
            panel="E" if power == "high" else "F",
            spacing_zyx_um=spacing,
            shape_zyx=shape,
            sections=specs,
            sources=sources,
            image_limits={c: v.tolist() for c, v in limits.items()},
            xy_matches_existing_main_panels=True,
            contours="2D boundaries of native mask sections; no projection",
            all_inputs_share_section_coordinates=True,
        )
        arrays = {
            f"{source}_{i}_{view}": value
            for source, sections in views.items()
            for i, section in enumerate(sections)
            for view, value in section.items()
        }
        asset = target / f"{power}_sections.npz"
        np.savez_compressed(asset, **arrays)
        with np.load(asset, allow_pickle=False) as check:
            assert all(np.array_equal(value, check[key]) for key, value in arrays.items())
        metadata["powers"][power] = {
            "asset": asset.name,
            "asset_sha256": digest(asset),
            "bytes": asset.stat().st_size,
            "metadata": info,
        }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = dict(
        figure=2,
        score_table=f"data/{T2}/stack_scores.csv",
        score_table_sha256=digest(out / T2 / "stack_scores.csv"),
    )
    manifest["models"] = {}
    for model in S2_MODELS:
        manifest["models"][model] = {}
        for power, saved in metadata["powers"].items():
            info = saved["metadata"]
            data, sources = {}, {}
            for condition in ("raw", "restored"):
                row = summary[
                    (summary["stack"] == info["scene"])
                    & (summary.model == model)
                    & (summary.input == condition)
                ].iloc[0]
                path = Path(row.prediction_path)
                if digest(path) != row.prediction_sha256:
                    raise ValueError(f"Prediction changed since scoring: {path}")
                for index, section in enumerate(
                    read_sections(path, info["sections"], info["shape_zyx"])
                ):
                    for plane, array in section.items():
                        data[f"{condition}_pred_{index}_{plane}"] = array
                sources[condition + "_pred"] = dict(
                    path=str(path),
                    sha256=row.prediction_sha256,
                    model=model,
                    input=condition,
                    cellprob=0,
                )
            asset = target / f"{model}_{power}_sections.npz"
            np.savez_compressed(asset, **data)
            manifest["models"][model][power] = dict(
                asset=asset.name, asset_sha256=digest(asset), scene=info["scene"], sources=sources
            )
    (target / "alternative_models.json").write_text(json.dumps(manifest, indent=2) + "\n")


def renderer_checks(out: Path) -> None:
    """The checks matched_reference.load_scores and the section renderers make before drawing."""
    scores = pd.read_csv(out / T2 / "stack_scores.csv")
    assert len(scores) == 400 and scores.figure.eq(2).all()
    assert scores.reference_option.eq("matched_cpdino").all()
    assert not scores.duplicated(["stack", "model", "input"]).any()
    assert set(scores.model) == set(MODELS)
    assert scores.groupby(["power", "model", "input"]).size().eq(25).all()
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    meta = json.loads((out / M2 / "metadata.json").read_text())
    for saved in meta["powers"].values():
        assert digest(out / M2 / saved["asset"]) == saved["asset_sha256"]
        info = saved["metadata"]
        rows = scores[scores["stack"] == info["scene"]]
        assert rows.reference_sha256.eq(info["sources"]["comparison"]["sha256"]).all()
    alt = json.loads((out / M2 / "alternative_models.json").read_text())
    assert alt["score_table_sha256"] == digest(out / T2 / "stack_scores.csv")


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write Figure 2's two datasets under ``out``; return what STAGE.json records."""
    records, cases, notes = build(rows)
    for note in notes:
        print(f"note: {note}", flush=True)
    provenance = dict(
        source_run=run_info.get("location"),
        handoff_sha256=run_info.get("handoff_sha256"),
        script_sha256=digest(Path(__file__)),
        workers=workers,
    )
    score_all(records, cases, work / "scoring", workers, provenance)
    summary = stage_tables(work / "scoring", out, run_info)
    stage_sections(summary, records, out)
    renderer_checks(out)
    return dict(figures=FIGURES, datasets=["figure2_reference_options_2026-09-23", M2], notes=notes)
