"""Stage Figure 4, its G/H companion and S6 from a BFS run folder (``bfs_figures.library.bfs_run``).

The run names, for each of the four cohorts (F2-H and F2-L: H2B nuclei in C1; F3-H and
F3-L: CAAX cells in C0), one preprocessing project with the four cumulative stages and
one segmentation project per fine-tuned model (cpsam, cpdino) and stage (``raw``, ``br``,
``br_atten``, ``restored``). The raw and restored projects are the ones Figures 2 and 3
score, validated replacement scenes included. The registered full-field correction of
CAAX F3-H-S10 is eight ``segment`` rows of cohort ``F3-H-full-field`` (both models, all
four stages, ``seg_roi_enable`` false) with ``scenes`` 10; they replace that scene's
predictions, while its reference stays the saved F3-H restored-cpdino mask.

Every scene's 8 masks are scored against its restored-cpdino mask exactly as the published
ablation was (``score_figure4_ablation.score_case``: the Figure 2/3 reference-option
scorer's object table, one-to-one AP at IoU 0.50..0.95, per-reference best overlap), and
the tables are written in the published row order::

    <out>/figure4_ablation_2026-09-23/   the six score tables, mask_manifest.csv, validation.json
    <out>/figure4_overlays/              the four section archives and metadata.json (G/H, S6)

The overlays take their scenes and native sections from Figures 2/3 (the co-staged
``figure2_matched``/``figure3_matched_review`` when this run stages them, else the
committed ones). Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from audit_figure4_current import aggregate_volume
from score_figure2_reference_options import compare
from score_matched_benchmark import digest, keep_ids, read, reference_info, write_json
from stage_figure2_from_run import order as figure2_order
from stage_figure2_from_run import record_id, shape_of
from stage_figure4_overlays import stage_examples

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project, resolve
from bfs_figures.library.visualize.matched_ablation import check_coverage

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ["figure_4", "figure_4_montage", "supp_figure_6"]
A4 = "figure4_ablation_2026-09-23"
O4 = "figure4_overlays"
MODELS = ("cpsam", "cpdino")
STAGES = ("raw", "br", "br_atten", "restored")
CHAINS = {
    "raw": "Raw_Crop",
    "br": "BROffsetCorrected_Crop",
    "br_atten": "BROffsetCorrected_AttenuationCorrected_Crop",
    "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
"""The preprocessed folder each stage reads; its masks are in segmented/<chain>_3d_flows."""
COHORTS = {
    "F2-H": dict(figure=2, power="high", spacing_zyx_um=[0.5, 0.161888, 0.161888]),
    "F2-L": dict(figure=2, power="low", spacing_zyx_um=[0.5, 0.1625, 0.1625]),
    "F3-H": dict(figure=3, power="high", spacing_zyx_um=[0.5, 0.161888, 0.161888]),
    "F3-L": dict(figure=3, power="low", spacing_zyx_um=[0.5, 0.1625, 0.1625]),
}
"""Spacing is the ND2 header's, as the published study used; a project that disagrees is
reported."""
CHANNEL = {2: 1, 3: 0}
"""H2B (C1) for Figure 2's nuclei, CAAX (C0) for Figure 3's cells."""
VARIANT = {2: "nuclei", 3: "cell_by_nuclei_expand"}
"""The Figure 2/3 scorers' variant, carried by the raw/restored rows they first scored."""
FULL_FIELD = {"F3-H": "F3-H-full-field"}
"""Cohort label of the registered full-field (no-ROI) re-runs that replace a scene's
predictions; the scene's reference is not replaced."""
FULL_FIELD_SCENES = {"F3-H": frozenset({10})}
"""The scenes each registered correction replaces (F3-H-S10), and only those."""
F3_FIRST = ("F3-H-S07", "F3-H-S22", "F3-L-S01", "F3-L-S00")
"""Figure 3's tuning stacks, first in its tables."""
KEY = ["figure", "stack", "model", "input"]
SCORE_COLUMNS = [
    "figure",
    "stack",
    "power",
    "model",
    "input",
    "variant",
    "reference_option",
    "self_reference",
    "n_reference",
    "n_prediction_scored",
    "ap50",
    "mean_best_iou",
    "recall05",
    "reference_path",
    "reference_sha256",
    "prediction_path",
    "prediction_sha256",
    "raw_sha256",
    "empty_prediction",
]
IDENTITY = ["figure", "stack", "power", "model", "input", "variant", "reference_option"]
AP_COLUMNS = [*IDENTITY, "self_reference", "iou_threshold", "tp", "fp", "fn", "ap"]
OBJECT_COLUMNS = [
    "gt_label",
    "volume_um3",
    "z_um",
    "local_cnr",
    "background_voxels",
    "background_mean",
    "background_sd",
    "retained",
    "best_iou",
    "best_prediction_id",
    "detected_at_05",
    "best_prediction_volume_um3",
    "relative_volume_pct",
    *IDENTITY,
    "self_reference",
]


def figure3_order(ids: list[str]) -> list[str]:
    return sorted(
        ids,
        key=lambda r: (F3_FIRST.index(r) if r in F3_FIRST else len(F3_FIRST), r.rsplit("-S")[0], r),
    )


def same_scene(project: Project, index: int, scene: str) -> str:
    """``scene``, once ``project``'s file list names scene ``index`` the same way."""
    if project.scenes()[index] != scene:
        raise BfsRunError(
            f"{project.path}: scene {index} is {project.scenes()[index]}, not {scene}"
        )
    return scene


def build(rows: list[HandoffRow]) -> tuple[dict, dict, set[str], dict, list[str]]:
    """(records, {stack: cases}, corrected stacks, {stack: (preprocess project, scene)}, notes)."""
    records, cases, corrected, sources, notes = {}, {}, set(), {}, []
    for cohort, meta in COHORTS.items():
        figure, channel = meta["figure"], CHANNEL[meta["figure"]]
        pre = resolve(rows, "preprocess", cohort)
        for project in {id(p): p for p in pre.values()}.values():
            xy = project.params.get("voxel_xy_um", "")
            if xy and abs(float(xy) - meta["spacing_zyx_um"][1]) > 1e-6:
                notes.append(
                    f"{cohort}: {project.path.name} has voxel_xy_um={xy}; scored with the ND2 "
                    f"header's {meta['spacing_zyx_um'][1]}"
                )
        arms = {(m, s): resolve(rows, "segment", cohort, m, s) for m in MODELS for s in STAGES}
        fixes = {}
        if cohort in FULL_FIELD and any(r.cohort == FULL_FIELD[cohort] for r in rows):
            fixes = {
                (m, s): resolve(rows, "segment", FULL_FIELD[cohort], m, s)
                for m in MODELS
                for s in STAGES
            }
            scenes = {frozenset(v) for v in fixes.values()}
            if len(scenes) != 1:
                raise BfsRunError(
                    f"{FULL_FIELD[cohort]}: a full-field correction replaces one scene set in "
                    f"both models and all four stages, got {sorted(map(sorted, scenes))}"
                )
            if scenes != {FULL_FIELD_SCENES[cohort]}:
                raise BfsRunError(
                    f"{FULL_FIELD[cohort]}: the registered correction replaces scenes "
                    f"{sorted(FULL_FIELD_SCENES[cohort])}, got {sorted(next(iter(scenes)))}"
                )
            for project in {id(p): p for v in fixes.values() for p in v.values()}.values():
                if project.params.get("seg_roi_enable", "").lower() not in ("false", "0"):
                    raise BfsRunError(
                        f"{project.path}: a full-field correction must run with "
                        "seg_roi_enable False"
                    )
        for index, project in sorted(pre.items()):
            scene = project.scenes()[index]
            rid = record_id(cohort, index)
            sources[rid] = (project, scene)
            reference_project = arms[("cpdino", "restored")].get(index)
            if reference_project is None:
                raise BfsRunError(f"{cohort} cpdino restored: no project segments scene {index}")
            reference = reference_project.mask(same_scene(reference_project, index, scene), channel)
            fixed = any(index in v for v in fixes.values())
            if fixed:
                corrected.add(rid)
            scene_cases = []
            for model, stage in arms:
                seg = (fixes if fixed else arms)[(model, stage)].get(index)
                if seg is None:
                    raise BfsRunError(
                        f"{cohort} {model} {stage}: no project segments scene {index}"
                    )
                folder = seg.mask_folder().name
                if not folder.startswith(CHAINS[stage] + "_"):
                    raise BfsRunError(
                        f"{seg.path}: {stage} masks are in {folder}, not {CHAINS[stage]}_*"
                    )
                mask = seg.mask(same_scene(seg, index, scene), channel)
                scene_cases.append(
                    dict(model=model, input=stage, pred_path=str(mask), self=mask == reference)
                )
            restored = project.image(CHAINS["restored"], scene, channel)
            records[rid] = dict(
                id=rid,
                figure=figure,
                power=meta["power"],
                scene=scene,
                shape_zyx=shape_of(reference),
                spacing_zyx_um=meta["spacing_zyx_um"],
                layers={
                    "reference": dict(path=str(reference)),
                    "raw_image": dict(path=str(project.image(CHAINS["raw"], scene, channel))),
                    ("h2b_denoised" if figure == 2 else "caax_denoised"): dict(path=str(restored)),
                },
            )
            cases[rid] = scene_cases
    return records, cases, corrected, sources, notes


def current_reference_info(work: Path, record: dict, ref: np.ndarray):
    """``reference_info``, recomputed when its cache under ``work`` was made from another
    reference mask or raw image (it checks only the reference, and asserts rather than redo)."""
    meta = work / "analysis/reference" / record["id"] / "metadata.json"
    if meta.is_file():
        cached = json.loads(meta.read_text())
        layers = record["layers"]
        if (cached["reference_sha256"], cached["raw_sha256"]) != (
            digest(layers["reference"]["path"]),
            digest(layers["raw_image"]["path"]),
        ):
            shutil.rmtree(meta.parent)
    return reference_info(work, record, ref)


def score_scene(work: Path, record: dict, cases: list[dict]) -> list[dict]:
    """All cases of one scene against its one reference (``score_figure4_ablation.score_case``)."""
    ref_path = record["layers"]["reference"]["path"]
    ref = read(ref_path)
    assert list(ref.shape) == record["shape_zyx"], (record["id"], ref.shape)
    _, meta = current_reference_info(work, record, ref)
    # Scores divide by the cached objects.csv's volumes, as score_case read them back.
    info = pd.read_csv(work / "analysis/reference" / record["id"] / "objects.csv")
    reference = info[info.retained].copy()
    rids = reference.gt_label.to_numpy(dtype=int)
    np.testing.assert_array_equal(rids, keep_ids(ref))
    voxel = float(np.prod(record["spacing_zyx_um"]))
    out = []
    for c in cases:
        target = work / "cases" / record["id"] / c["model"] / c["input"]
        done = target / "complete.json"
        st = Path(c["pred_path"]).stat()
        signature = dict(
            prediction=c["pred_path"],
            prediction_size_mtime=[st.st_size, st.st_mtime_ns],
            reference=ref_path,
            reference_sha256=meta["reference_sha256"],
            raw_sha256=meta["raw_sha256"],
            spacing_zyx_um=record["spacing_zyx_um"],
            self=c["self"],
        )
        if done.exists():
            saved = json.loads(done.read_text())
            if saved["signature"] == signature:
                out.append(dict(saved["summary"], case_dir=str(target)))
                continue
        if c["self"]:
            pred, pids = ref, rids
        else:
            pred = read(c["pred_path"])
            assert pred.shape == ref.shape, (record["id"], c, pred.shape, ref.shape)
            pids = keep_ids(pred)
        aps, best, bestid = compare(ref, pred, rids, pids, self_reference=c["self"])
        frame = reference.copy()
        frame["best_iou"], frame["best_prediction_id"] = best, bestid
        frame["detected_at_05"] = best >= 0.5
        volume = np.bincount(pred.ravel()) * voxel
        frame["best_prediction_volume_um3"] = volume[bestid]
        frame.loc[best == 0, "best_prediction_volume_um3"] = np.nan
        frame["relative_volume_pct"] = 100 * frame.best_prediction_volume_um3 / frame.volume_um3
        summary = dict(
            figure=record["figure"],
            stack=record["id"],
            power=record["power"],
            model=c["model"],
            input=c["input"],
            self_reference=bool(c["self"]),
            n_reference=len(rids),
            n_prediction_scored=len(pids),
            ap50=aps[0]["ap"],
            mean_best_iou=float(best.mean()),
            recall05=float((best >= 0.5).mean()),
            reference_path=ref_path,
            reference_sha256=meta["reference_sha256"],
            prediction_path=c["pred_path"],
            prediction_sha256=meta["reference_sha256"] if c["self"] else digest(c["pred_path"]),
            raw_sha256=meta["raw_sha256"],
            empty_prediction=not bool(len(pids)),
        )
        target.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target / "objects.csv.gz", index=False, compression="gzip")
        pd.DataFrame(aps).to_csv(target / "ap.csv", index=False)
        write_json(done, dict(signature=signature, summary=summary, finished=time.time()))
        out.append(dict(summary, case_dir=str(target)))
        del pred
    return out


def orders(records: dict, corrected: set[str]) -> tuple[list[tuple], list[tuple]]:
    """Case keys in the published order of stack_scores/ap_per_stack and of the object table.

    The raw/restored rows come first as the Figure 2 and Figure 3 tables listed them (the
    object table took Figure 3's from its sorted audit table), then the Figure 4-only stages
    by scene, model and stage name, and last the registered corrections.
    """
    endpoint = [(m, s) for m in MODELS for s in ("raw", "restored")]
    by_figure = {f: [r for r in records if records[r]["figure"] == f] for f in (2, 3)}

    def rows(ids, figure):
        return [(figure, r, m, s) for r in ids if r not in corrected for m, s in endpoint]

    f2 = rows(figure2_order(by_figure[2]), 2)
    added = sorted(
        (
            (records[r]["figure"], r, m, s)
            for r in records
            if r not in corrected
            for m in MODELS
            for s in ("br", "br_atten")
        ),
        key=lambda k: k[1:],
    )
    fixes = [
        (records[r]["figure"], r, m, s) for r in sorted(corrected) for m in MODELS for s in STAGES
    ]
    scores = f2 + rows(figure3_order(by_figure[3]), 3) + added + fixes
    objects = f2 + rows(sorted(by_figure[3]), 3) + added + fixes
    return scores, objects


def tables(results: list[dict], records: dict, corrected: set[str]):
    by_key = {tuple(r[k] for k in KEY): r for r in results}
    score_order, object_order = orders(records, corrected)
    assert set(score_order) == set(by_key) == set(object_order), "cases and order disagree"
    score_rows, aps, objects = [], {}, {}
    for key in score_order:
        r = by_key[key]
        endpoint = r["input"] in ("raw", "restored") and r["stack"] not in corrected
        row = {c: r.get(c) for c in SCORE_COLUMNS}
        row.update(
            variant=VARIANT[r["figure"]] if endpoint else np.nan,
            reference_option="matched_cpdino",
            raw_sha256=r["raw_sha256"] if endpoint else np.nan,
            empty_prediction=np.nan if endpoint else r["empty_prediction"],
        )
        score_rows.append(row)
        identity = {c: row[c] for c in IDENTITY} | dict(self_reference=r["self_reference"])
        case = Path(r["case_dir"])
        ap = pd.read_csv(case / "ap.csv")
        obj = pd.read_csv(case / "objects.csv.gz")
        for c, v in identity.items():
            ap[c] = v
            obj[c] = v
        aps[key] = ap[AP_COLUMNS]
        objects[key] = obj[OBJECT_COLUMNS]
    scores = pd.DataFrame(score_rows, columns=SCORE_COLUMNS)
    ap = pd.concat([aps[k] for k in score_order], ignore_index=True)
    obj = pd.concat([objects[k] for k in object_order], ignore_index=True)
    return scores, ap, obj


def write_tables(target: Path, scores: pd.DataFrame, ap: pd.DataFrame, obj: pd.DataFrame) -> None:
    """The six tables as ``score_figure4_ablation.export`` writes them, and the mask manifest."""
    target.mkdir(parents=True)
    scores.to_csv(target / "stack_scores.csv", index=False)
    ap.to_csv(target / "ap_per_stack.csv", index=False)
    obj.to_csv(target / "reference_object_scores.csv.gz", index=False, compression="gzip")
    group = ["figure", "power", "model", "input"]
    scores.groupby(group).size().rename("scenes").reset_index().to_csv(
        target / "coverage.csv", index=False
    )
    scores.groupby(group)[["ap50", "mean_best_iou", "recall05"]].agg(
        ["mean", "std", "count"]
    ).to_csv(target / "model_summary.csv")
    depth = []
    for figure, frame in obj.groupby("figure"):
        d = aggregate_volume(frame)
        d["figure"] = figure
        depth.append(d)
    pd.concat(depth).to_csv(target / "miss_volume_by_depth.csv", index=False)
    pd.DataFrame(
        [
            dict(
                role=role,
                stack=row["stack"],
                model=row.model,
                input=row.input,
                path=row[role + "_path"],
                sha256=row[role + "_sha256"],
            )
            for role in ("prediction", "reference")
            for _, row in scores.iterrows()
        ]
    ).to_csv(target / "mask_manifest.csv", index=False)


def selection(out: Path, dataset: str) -> Path:
    """Figure 2/3's section metadata: the co-staged copy when this run stages it."""
    staged = out / dataset / "metadata.json"
    return staged if staged.is_file() else ROOT / "data" / dataset / "metadata.json"


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write Figure 4's two datasets under ``out``; return what STAGE.json records."""
    records, cases, corrected, sources, notes = build(rows)
    for note in notes:
        print(f"note: {note}", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(score_scene, work, records[rid], cases[rid]): rid
            for rid in sorted(records, key=lambda r: -np.prod(records[r]["shape_zyx"]))
        }
        for i, future in enumerate(as_completed(futures), 1):
            results.extend(future.result())
            print(json.dumps(dict(scene=futures[future], done=i, of=len(futures))), flush=True)
    scores, ap, obj = tables(results, records, corrected)
    assert check_coverage(scores)
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    assert scores.groupby("stack").n_reference.nunique().eq(1).all()
    write_tables(out / A4, scores, ap, obj)
    write_json(
        out / A4 / "validation.json",
        dict(
            cases=len(scores),
            comparisons=int(scores.groupby(["figure", "power", "model", "input"]).ngroups),
            scenes_each=25,
            unresolved_empty_predictions=int(scores.n_prediction_scored.eq(0).sum()),
            corrected_cases=int(scores["stack"].isin(corrected).sum()),
            bfs_run=run_info,
        ),
    )

    def image_source(figure, rid, stage_name, info):
        project, scene = sources[rid]
        path = project.image(CHAINS[stage_name], scene, CHANNEL[figure])
        return dict(path=str(path), sha256=digest(path))

    meta = stage_examples(
        out / A4 / "stack_scores.csv",
        [(2, selection(out, "figure2_matched")), (3, selection(out, "figure3_matched_review"))],
        image_source,
        out / O4,
        handoff_sha256=run_info.get("handoff_sha256"),
    )
    assert meta["scores_sha256"] == digest(out / A4 / "stack_scores.csv")
    assert len(meta["examples"]) == 4
    return dict(figures=FIGURES, datasets=[A4, O4], notes=notes)
