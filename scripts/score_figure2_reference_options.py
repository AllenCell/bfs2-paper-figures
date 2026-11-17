"""Score saved Figure 2 predictions against restored matched cpdino, separately.

Never runs inference or alters benchmark masks/references. Each scene holds one
restored cpdino reference fixed across all four models and raw/restored inputs.
Self-comparisons are explicit controls rather than independent accuracy evidence.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from render_matched_benchmark import panel_tables
from score_matched_benchmark import (
    ap_scores,
    digest,
    iou_matrix,
    keep_ids,
    local,
    read,
    reference_info,
    write_json,
)

MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
VARIANT = "nuclei"
VERSION = "figure2-new-reference-v1"


def receipt_cases(root, record):
    """The eight cases of one scene from a job-runner study's ``complete.json`` receipts."""
    cases = []
    for model in MODELS:
        for condition in ("raw", "restored"):
            p = root / "analysis/cases" / record["id"] / model / condition / VARIANT
            receipt = p / "complete.json"
            score = json.loads(receipt.read_text())
            assert score["model"] == model and score["input"] == condition
            assert score["stack"] == record["id"] and score["variant"] == VARIANT
            path = local(score["prediction_path"])
            stat = path.stat()
            cases.append(
                dict(
                    model=model,
                    input=condition,
                    prediction_path=str(path),
                    prediction_sha256=score["prediction_sha256"],
                    source_size=stat.st_size,
                    source_mtime_ns=stat.st_mtime_ns,
                    original_score_receipt=str(receipt),
                    original_score_receipt_sha256=digest(receipt),
                    protocol=score["protocol"],
                    expected_predictions=score["n_prediction_scored"],
                )
            )
    return cases


def plan_scene(record, cases):
    """The scene's scoring plan from its eight cases (receipt_cases, or a BFS run's stager)."""
    ref = next(x for x in cases if x["model"] == "cpdino" and x["input"] == "restored")
    raw = local(record["layers"]["raw_image"]["path"])
    stat = raw.stat()
    return dict(
        version=VERSION,
        stack=record["id"],
        reference_path=ref["prediction_path"],
        reference_sha256=ref["prediction_sha256"],
        raw_path=str(raw),
        raw_size=stat.st_size,
        raw_mtime_ns=stat.st_mtime_ns,
        cases=cases,
        scorer_sha256=digest(Path(__file__).with_name("score_matched_benchmark.py")),
    )


def compare(ref, pred, rids, pids, *, self_reference=False):
    """Use exact full-volume one-to-one AP and per-reference best overlap."""
    if self_reference:
        assert pred is ref
        assert np.array_equal(rids, pids)
        aps = [
            dict(iou_threshold=round(float(t), 2), tp=len(rids), fp=0, fn=0, ap=1.0)
            for t in np.arange(0.5, 1, 0.05)
        ]
        return aps, np.ones(len(rids)), rids.copy()
    iou, _, _ = iou_matrix(ref, pred, rids, pids)
    best = iou.max(1) if len(pids) else np.zeros(len(rids))
    bestid = pids[iou.argmax(1)] if len(pids) else np.zeros(len(rids), int)
    return ap_scores(iou), best, bestid


def score_scene(destination, record, cases):
    start = time.monotonic()
    plan = plan_scene(record, cases)
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    scene = destination / "scenes" / record["id"]
    done = scene / "complete.json"
    if done.exists():
        cached = json.loads(done.read_text())
        assert cached["source_signature"] == fingerprint, (
            "Changed sources need a fresh output directory"
        )
        for name, checksum in cached["outputs"].items():
            assert digest(scene / name) == checksum
        return dict(stack=record["id"], reused=True, seconds=0)
    scene.mkdir(parents=True, exist_ok=True)
    write_json(scene / "sources.json", plan)
    ref = read(plan["reference_path"])
    assert digest(plan["reference_path"]) == plan["reference_sha256"]
    assert list(ref.shape) == record["shape_zyx"]
    changed = copy.deepcopy(record)
    changed["layers"]["reference"] = dict(path=plan["reference_path"])
    refinfo, refmeta = reference_info(destination, changed, ref)
    reference = refinfo[refinfo.retained].copy()
    rids = reference.gt_label.to_numpy(dtype=int)
    assert len(rids) > 0
    frames, aps_all, summaries = [], [], []
    for case in plan["cases"]:
        target = scene / f"{case['model']}_{case['input']}"
        signature = fingerprint + ":" + target.name
        if target.with_suffix(".json").exists():
            saved = json.loads(target.with_suffix(".json").read_text())
            assert saved["source_signature"] == signature
            for suffix, checksum in saved["outputs"].items():
                assert digest(target.with_suffix(suffix)) == checksum
            summaries.append(saved["summary"])
            frames.append(pd.read_csv(target.with_suffix(".objects.csv")))
            aps_all.append(pd.read_csv(target.with_suffix(".ap.csv")))
            continue
        is_self = case["model"] == "cpdino" and case["input"] == "restored"
        if is_self:
            pred, pids = ref, rids
        else:
            pred = read(case["prediction_path"])
            assert digest(case["prediction_path"]) == case["prediction_sha256"]
            assert pred.shape == ref.shape
            pids = keep_ids(pred)
        if case["expected_predictions"] is not None:
            assert len(pids) == case["expected_predictions"]
        aps, best, bestid = compare(ref, pred, rids, pids, self_reference=is_self)
        identity = dict(
            figure=2,
            stack=record["id"],
            power=record["power"],
            model=case["model"],
            input=case["input"],
            variant=VARIANT,
            reference_option="matched_cpdino",
            self_reference=is_self,
        )
        frame = reference.copy()
        frame["best_iou"], frame["best_prediction_id"] = best, bestid
        frame["detected_at_05"] = best >= 0.5
        volumes = np.bincount(pred.ravel()) * float(np.prod(record["spacing_zyx_um"]))
        frame["best_prediction_volume_um3"] = volumes[bestid]
        frame.loc[best == 0, "best_prediction_volume_um3"] = np.nan
        frame["relative_volume_pct"] = 100 * frame.best_prediction_volume_um3 / frame.volume_um3
        for key, value in identity.items():
            frame[key] = value
        ap = pd.DataFrame([{**identity, **a} for a in aps])
        summary = dict(
            **identity,
            n_reference=len(rids),
            n_prediction_scored=len(pids),
            ap50=aps[0]["ap"],
            mean_best_iou=float(best.mean()),
            recall05=float((best >= 0.5).mean()),
            reference_path=plan["reference_path"],
            reference_sha256=plan["reference_sha256"],
            prediction_path=case["prediction_path"],
            prediction_sha256=case["prediction_sha256"],
            raw_sha256=refmeta["raw_sha256"],
        )
        frame.to_csv(target.with_suffix(".objects.csv"), index=False)
        ap.to_csv(target.with_suffix(".ap.csv"), index=False)
        write_json(
            target.with_suffix(".json"),
            dict(
                source_signature=signature,
                summary=summary,
                outputs={s: digest(target.with_suffix(s)) for s in (".objects.csv", ".ap.csv")},
            ),
        )
        frames.append(frame)
        aps_all.append(ap)
        summaries.append(summary)
        del pred
        gc.collect()
    pd.concat(frames).to_csv(scene / "objects.csv.gz", index=False, compression="gzip")
    pd.concat(aps_all).to_csv(scene / "ap.csv", index=False)
    pd.DataFrame(summaries).to_csv(scene / "stack_scores.csv", index=False)
    elapsed = time.monotonic() - start
    write_json(
        done,
        dict(
            source_signature=fingerprint,
            reference_sha256=plan["reference_sha256"],
            cases=8,
            seconds=elapsed,
            outputs={
                n: digest(scene / n) for n in ("objects.csv.gz", "ap.csv", "stack_scores.csv")
            },
        ),
    )
    return dict(stack=record["id"], reused=False, seconds=round(elapsed, 1))


def export(destination, records):
    summaries, aps, objects = [], [], []
    for r in records:
        scene = destination / "scenes" / r["id"]
        assert json.loads((scene / "complete.json").read_text())["cases"] == 8
        summaries.append(pd.read_csv(scene / "stack_scores.csv"))
        aps.append(pd.read_csv(scene / "ap.csv"))
        objects.append(pd.read_csv(scene / "objects.csv.gz"))
    summary, ap, obj = map(pd.concat, (summaries, aps, objects))
    assert len(summary) == 400 and not summary.duplicated(["stack", "model", "input"]).any()
    assert summary.groupby(["power", "model", "input"]).size().eq(25).all()
    assert summary.self_reference.sum() == 50
    assert summary.loc[summary.self_reference, "ap50"].eq(1).all()
    out = destination / "tables"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "stack_scores.csv", index=False)
    ap.to_csv(out / "ap_per_stack.csv", index=False)
    obj.to_csv(out / "reference_object_scores.csv.gz", index=False, compression="gzip")
    a, curves, facets = panel_tables(ap, obj)
    for name, frame in (("ap", a), ("depth_and_cnr", curves), ("cnr_depth_facets", facets)):
        frame.to_csv(out / f"figure_2_{VARIANT}_{name}.csv", index=False)
    summary.groupby(["power", "model", "input", "self_reference"])[
        ["ap50", "mean_best_iou", "recall05", "n_reference", "n_prediction_scored"]
    ].mean().to_csv(out / "model_summary.csv")
    write_json(
        out / "provenance.json",
        dict(
            version=VERSION,
            predictions=400,
            scenes=50,
            self_comparisons=50,
            inference_run=False,
            historical_reference_changed=False,
            method=(
                "Matched restored cpdino nuclear masks without cell-guided harmonization "
                "is held fixed across every model/input in each scene. Same whole-volume scoring "
                "and binning as the fixed-reference option."
            ),
            limitations=[
                "Restored cpdino scores are self-comparisons, not independent accuracy.",
                "Reference IDs, volumes, depth centroids and local raw-image CNR are recalculated "
                "for the new masks; those denominators and bin memberships differ from the "
                "historical-reference option.",
            ],
            outputs={p.name: digest(p) for p in out.glob("*.csv*")},
        ),
    )


def score_all(records, cases, destination, workers, provenance):
    """Score every scene (``cases``: {stack id: its eight cases}) and export the tables."""
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "study_provenance.json", provenance)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(score_scene, destination, r, cases[r["id"]]) for r in records]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(
                json.dumps(dict(completed_scenes=i, total_scenes=len(records), **result)),
                flush=True,
            )
    export(destination, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    study = json.loads((args.root / "study.json").read_text())
    records = study["figure2"]["records"]
    assert len(records) == 50
    provenance = dict(
        source_study=str(args.root / "study.json"),
        source_sha256=digest(args.root / "study.json"),
        script_sha256=digest(Path(__file__)),
        workers=args.workers,
    )
    cases = {r["id"]: receipt_cases(args.root, r) for r in records}
    score_all(records, cases, args.output, args.workers, provenance)
    print("COMPLETE: 400 comparisons, 50 explicitly marked self-comparisons.", flush=True)


if __name__ == "__main__":
    main()
