"""Stage Figure 3, its E/F montage, S4 and the graphical abstract from a BFS run folder.

See ``bfs_figures.library.bfs_run`` for the run folder. The run names 16 segmentation
projects (F3-H and F3-L, four models, raw and restored input; CAAX cell masks in C0) and
one preprocessing project per cohort. Validated replacement scenes (F3-L-S14 and S24, run
without the ROI) are extra ``segment`` rows with ``scenes``. This scores the 400 cell
masks against each scene's restored-cpdino mask with the published scorer, then writes the
two datasets the figures read::

    <out>/figure3_reference_options_2026-09-23/matched_cpdino/   scores (panels A-D)
    <out>/figure3_matched_review/                                sections (E/F, S4, abstract)

The sections also show the fixed historical fine-tuned cpdino reference (``comparison``),
which no BFS run regenerates. It is read, hash-checked, from the path the committed
``data/figure3_matched_review/metadata.json`` records, and is not part of the handoff.

Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import tifffile
from score_figure3_reference_options import MODELS, score_all
from score_matched_benchmark import digest, write_json
from stage_alternative_model_sections import freeze
from stage_figure3_orthogonal import eligible_labels, stage_power

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project, resolve

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ["figure_3", "figure_3_montage", "supp_figure_4", "graphical_abstract"]
T3 = "figure3_reference_options_2026-09-23/matched_cpdino"
M3 = "figure3_matched_review"
CHANNEL = 0
"""CAAX, the membrane channel: the cell masks and the images they are scored on."""
CHAINS = {"raw": "Raw_Crop", "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"}
"""The preprocessed folder each input reads; its masks are in segmented/<chain>_3d_flows."""
COHORTS = {
    "F3-H": dict(power="high", irradiance_mW_cm2=1120, spacing_zyx_um=[0.5, 0.161888, 0.161888]),
    "F3-L": dict(power="low", irradiance_mW_cm2=140, spacing_zyx_um=[0.5, 0.1625, 0.1625]),
}
"""Spacing is the ND2 header's, as the published study used; a project that disagrees is
reported."""
FIRST = ("F3-H-S07", "F3-H-S22", "F3-L-S01", "F3-L-S00")
"""The published study's tuning stacks come first; then every scene by index, high then low.
The tables are concatenated in this order."""
EXAMPLES = {"high": "F3-H-S00", "low": "F3-L-S00"}
"""The scenes drawn in panels E/F, S4 and the graphical abstract."""
SECTION_PREDICTIONS = (
    ("raw_pred", "cpsam", "raw"),
    ("restored_pred", "cpsam", "restored"),
    ("new_cpdino", "cpdino", "restored"),
)
PROTOCOL_KEYS = (
    "seg_model_cyto",
    "seg_cell_input_source",
    "seg_cell_method",
    "seg_anisotropy_override_value",
    "seg_downsample",
    "seg_cell_cellprob_threshold",
    "seg_boundary_mode",
    "seg_roi_enable",
    "seg_roi_extend_dim_edges",
    "seg_cell_flow_enable_percentile_stretch",
)


def record_id(cohort: str, index: int) -> str:
    return f"{cohort}-S{index:02d}"


def order(ids: list[str]) -> list[str]:
    def key(rid):
        cohort, scene = rid.rsplit("-S", 1)
        first = FIRST.index(rid) if rid in FIRST else len(FIRST)
        return (first, list(COHORTS).index(cohort), int(scene))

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
                    f"scored with the ND2 header's {meta['spacing_zyx_um'][1]}"
                )
        arms = {(m, c): resolve(rows, "segment", cohort, m, c) for m in MODELS for c in CHAINS}
        for index, project in sorted(pre.items()):
            scene = project.scenes()[index]
            rid = record_id(cohort, index)
            raw = str(project.image(CHAINS["raw"], scene, CHANNEL))
            restored = str(project.image(CHAINS["restored"], scene, CHANNEL))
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
                if seg.scenes()[index] != scene:
                    raise BfsRunError(
                        f"{seg.path}: scene {index} is {seg.scenes()[index]}, not {scene}"
                    )
                mask = seg.mask(scene, CHANNEL)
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
                figure=3,
                power=meta["power"],
                scene=scene,
                shape_zyx=shape_of(Path(ref["prediction_path"])),
                spacing_zyx_um=meta["spacing_zyx_um"],
                irradiance_mW_cm2=meta["irradiance_mW_cm2"],
                layers=dict(
                    raw_image=dict(path=raw),
                    caax_raw=dict(path=raw),
                    caax_denoised=dict(path=restored),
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
    target = out / T3
    target.mkdir(parents=True)
    summary = pd.read_csv(scoring / "tables/stack_scores.csv")
    plans = {}
    for rid, group in summary.groupby("stack"):
        plan = json.loads((scoring / "scenes" / rid / "sources.json").read_text())
        plans[rid] = plan
        assert len(plan["cases"]) == 8 and group.reference_sha256.nunique() == 1
        assert group.reference_sha256.eq(plan["reference_sha256"]).all()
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


def historical_reference(power: str) -> dict:
    """The fixed historical cpdino reference of one example scene, as published."""
    published = json.loads((ROOT / "data" / M3 / "metadata.json").read_text())
    source = published["powers"][power]["metadata"]["sources"]["comparison"]
    keep = {k: v for k, v in source.items() if k != "eligible_labels"}
    path = Path(keep["path"])
    if not path.is_file() or digest(path) != keep["sha256"]:
        raise BfsRunError(
            f"The historical {power}-power reference {path} is missing or changed; Figure 3's "
            "sections draw it next to the BFS masks. Mount it where "
            f"data/{M3}/metadata.json records it (sha256 {keep['sha256']})."
        )
    return keep


def stage_sections(summary: pd.DataFrame, records: list[dict], rows, out: Path) -> None:
    by_id = {r["id"]: r for r in records}
    target = out / M3
    target.mkdir(parents=True)
    meta = dict(schema_version=1, study_sha256=digest(out / T3 / "source_masks.json"), powers={})
    for power, rid in EXAMPLES.items():
        record = by_id[rid]
        pick = {(r.model, r.input): r for r in summary[summary["stack"] == rid].itertuples()}
        sources = {
            key: dict(path=record["layers"][layer]["path"])
            for key, layer in (("raw", "caax_raw"), ("restored", "caax_denoised"))
        }
        for key in sources:
            sources[key]["sha256"] = digest(sources[key]["path"])
        sources["comparison"] = historical_reference(power)
        cohort, index = rid.rsplit("-S", 1)
        for key, model, condition in SECTION_PREDICTIONS:
            r = pick[(model, condition)]
            assert digest(r.prediction_path) == r.prediction_sha256
            project = resolve(rows, "segment", cohort, model, condition)[int(index)]
            sources[key] = dict(
                path=r.prediction_path,
                sha256=r.prediction_sha256,
                model="fine-tuned " + model,
                input=condition,
                cellprob=-6,
                scoring_receipt=str(project.params_csv),
                scoring_receipt_sha256=digest(project.params_csv),
            )
        labels = eligible_labels(record, sources)
        meta["powers"][power] = stage_power(target, power, record, sources, labels)
        del labels
    (target / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    freeze(3, target, out / T3 / "stack_scores.csv", f"data/{T3}/stack_scores.csv")


def renderer_checks(out: Path) -> None:
    """The checks matched_reference.load_scores and the section renderers make before drawing."""
    scores = pd.read_csv(out / T3 / "stack_scores.csv")
    assert len(scores) == 400 and scores.figure.eq(3).all()
    assert scores.reference_option.eq("matched_cpdino").all()
    assert not scores.duplicated(["stack", "model", "input"]).any()
    assert set(scores.model) == set(MODELS)
    assert scores.groupby(["power", "model", "input"]).size().eq(25).all()
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    meta = json.loads((out / M3 / "metadata.json").read_text())
    for saved in meta["powers"].values():
        assert digest(out / M3 / saved["asset"]) == saved["asset_sha256"]
        info = saved["metadata"]
        rows = scores[scores["stack"] == info["scene"]]
        assert rows.reference_sha256.eq(info["sources"]["new_cpdino"]["sha256"]).all()
        for condition in ("raw", "restored"):
            row = rows[(rows.model == "cpsam") & (rows.input == condition)].iloc[0]
            assert row.prediction_sha256 == info["sources"][condition + "_pred"]["sha256"]
    alt = json.loads((out / M3 / "alternative_models.json").read_text())
    assert alt["score_table_sha256"] == digest(out / T3 / "stack_scores.csv")
    for saved in (s for model in alt["models"].values() for s in model.values()):
        assert digest(out / M3 / saved["asset"]) == saved["asset_sha256"]


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write Figure 3's two datasets under ``out``; return what STAGE.json records."""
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
    stage_sections(summary, records, rows, out)
    renderer_checks(out)
    return dict(figures=FIGURES, datasets=["figure3_reference_options_2026-09-23", M3], notes=notes)
