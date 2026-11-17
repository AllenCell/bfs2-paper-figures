"""Score intermediate-stage masks against the same fixed references as Figures 2/3.

Completed raw/restored score tables are reused. The watcher only reads GPU outputs;
its completion guard requires all 800 cases and 25 scenes in every comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from audit_figure4_current import aggregate_volume
from score_figure2_reference_options import compare
from score_matched_benchmark import digest, keep_ids, local, read, write_json

from bfs_figures.library.data_locations import archive_path

MODELS = ("cpsam", "cpdino")
STAGES = ("raw", "br", "br_atten", "restored")
VERSION = "matched-four-stage-ablation-v1"
REPO = Path(__file__).resolve().parents[1]


def reference_root(figure):
    return archive_path(
        f"Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
        f"inputs/BFS_figure{figure}_reference_options_20260923"
    )


def pending_cases(root, study):
    records = {r["id"]: r for fig in [2, 3] for r in study[f"figure{fig}"]["records"]}
    jobs = []
    for job in study["jobs"]:
        # Diagnostic controls have separate outputs and never enter primary tables.
        if job.get("diagnostic", False):
            continue
        for rid in job["records"]:
            if job["kind"] == "nuclei":
                receipt = local(job["project"]) / "runs" / rid / "result.json"
                mask = "nuclei"
            else:
                receipt = (
                    local(job["project"])
                    / "runs"
                    / job["model"]
                    / rid
                    / "a3.09_p-6_normal/result.json"
                )
                mask = "cell"
            if not receipt.exists():
                continue
            done = root / "analysis/cases" / rid / job["model"] / job["condition"] / "complete.json"
            if done.exists():
                saved = json.loads(done.read_text())
                assert saved["inference_receipt_sha256"] == digest(receipt)
                continue
            result = json.loads(receipt.read_text())
            assert result["state"] == "complete"
            plan = dict(
                model=job["model"],
                input=job["condition"],
                mask=mask,
                receipt=str(receipt),
                receipt_sha256=digest(receipt),
            )
            jobs.append((root, records[rid], plan))
    return jobs


def score_case(root, record, plan):
    result = json.loads(local(plan["receipt"]).read_text())
    item = result["files"][plan["mask"]]
    path = local(item["path"])
    assert digest(path) == item["sha256"]
    cache = reference_root(record["figure"]) / "analysis/reference" / record["id"]
    meta = json.loads((cache / "metadata.json").read_text())
    assert digest(meta["reference_path"]) == meta["reference_sha256"]
    ref, pred = read(meta["reference_path"]), read(path)
    assert ref.shape == pred.shape == tuple(record["shape_zyx"])
    reference = pd.read_csv(cache / "objects.csv")
    frame = reference[reference.retained].copy()
    rids = frame.gt_label.to_numpy(dtype=int)
    np.testing.assert_array_equal(rids, keep_ids(ref))
    pids = keep_ids(pred)
    aps, best, bestid = compare(ref, pred, rids, pids)
    volume = np.bincount(pred.ravel()) * float(np.prod(record["spacing_zyx_um"]))
    frame["best_iou"], frame["best_prediction_id"] = best, bestid
    frame["detected_at_05"] = best >= 0.5
    frame["best_prediction_volume_um3"] = volume[bestid]
    frame.loc[best == 0, "best_prediction_volume_um3"] = np.nan
    frame["relative_volume_pct"] = 100 * frame.best_prediction_volume_um3 / frame.volume_um3
    identity = dict(
        figure=record["figure"],
        stack=record["id"],
        power=record["power"],
        model=plan["model"],
        input=plan["input"],
        self_reference=False,
        reference_option="matched_cpdino",
    )
    for key, value in identity.items():
        frame[key] = value
    summary = dict(
        **identity,
        n_reference=len(rids),
        n_prediction_scored=len(pids),
        ap50=aps[0]["ap"],
        mean_best_iou=float(best.mean()),
        recall05=float((best >= 0.5).mean()),
        reference_path=meta["reference_path"],
        reference_sha256=meta["reference_sha256"],
        prediction_path=str(path),
        prediction_sha256=item["sha256"],
        empty_prediction=not bool(len(pids)),
    )
    target = root / "analysis/cases" / record["id"] / plan["model"] / plan["input"]
    target.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target / "objects.csv.gz", index=False, compression="gzip")
    pd.DataFrame([{**identity, **a} for a in aps]).to_csv(target / "ap.csv", index=False)
    write_json(
        target / "complete.json",
        dict(
            version=VERSION,
            summary=summary,
            inference_receipt_sha256=plan["receipt_sha256"],
            source_receipt=plan["receipt"],
            outputs={name: digest(target / name) for name in ["objects.csv.gz", "ap.csv"]},
        ),
    )
    return {**identity, "ap50": summary["ap50"], "empty_prediction": summary["empty_prediction"]}


def endpoint_frames():
    summaries, aps, objects = [], [], []
    for figure in [2, 3]:
        source = reference_root(figure) / "tables"
        for name, collection in [("stack_scores.csv", summaries), ("ap_per_stack.csv", aps)]:
            frame = pd.read_csv(source / name)
            collection.append(frame[frame.model.isin(MODELS)])
        path = (
            source / "reference_object_scores.csv.gz"
            if figure == 2
            # committed copy of F:\BFS_figure4_audit_20260923\cell_reference_object_volume.csv.gz
            else REPO / "data/figure4_current_review_2026-09-23/cell_reference_object_volume.csv.gz"
        )
        frame = pd.read_csv(path)
        objects.append(frame[frame.model.isin(MODELS)])
    return pd.concat(summaries), pd.concat(aps), pd.concat(objects)


def apply_registered_repairs(root, summary, ap, obj):
    """Replace exactly the registered paired cases, preserving all references."""
    path = root / "repairs/applied.json"
    if not path.exists():
        return summary, ap, obj
    repair = json.loads(path.read_text())
    assert repair["state"] == "applied"
    assert {(c["model"], c["input"]) for c in repair["cases"]} == {
        (m, s) for m in MODELS for s in STAGES
    }
    assert len(repair["cases"]) == 8
    for case in repair["cases"]:
        receipt = local(case["score_receipt"])
        assert digest(receipt) == case["score_receipt_sha256"]
        saved = json.loads(receipt.read_text())
        row = saved["summary"]
        assert row["stack"] == "F3-H-S10" and row["figure"] == 3
        assert (row["model"], row["input"]) == (case["model"], case["input"])
        key = ["figure", "stack", "model", "input"]
        selected = summary[key].eq([row[k] for k in key]).all(axis=1)
        assert selected.sum() == 1
        baseline = summary.loc[selected].iloc[0]
        assert baseline.reference_sha256 == row["reference_sha256"]
        assert baseline.n_reference == row["n_reference"]
        assert baseline.prediction_sha256 == case["superseded_prediction_sha256"]
        summary = pd.concat([summary.loc[~selected], pd.DataFrame([row])], ignore_index=True)
        replacements = []
        for name, frame in [("ap.csv", ap), ("objects.csv.gz", obj)]:
            p = receipt.parent / name
            assert digest(p) == saved["outputs"][name]
            replacement = pd.read_csv(p)
            assert replacement[key].eq([row[k] for k in key]).all(axis=1).all()
            selected = frame[key].eq([row[k] for k in key]).all(axis=1)
            assert selected.any()
            if name == "objects.csv.gz":
                assert set(frame.loc[selected, "gt_label"]) == set(replacement.gt_label)
            replacements.append(pd.concat([frame.loc[~selected], replacement], ignore_index=True))
        ap, obj = replacements
    return summary, ap, obj


def export(root):
    initial, initial_ap, initial_objects = endpoint_frames()
    assert len(initial) == 400
    summaries, aps, objects = [initial], [initial_ap], [initial_objects]
    for done in sorted((root / "analysis/cases").glob("*/*/*/complete.json")):
        receipt = json.loads(done.read_text())
        summaries.append(pd.DataFrame([receipt["summary"]]))
        for name, collection in [("ap.csv", aps), ("objects.csv.gz", objects)]:
            assert digest(done.parent / name) == receipt["outputs"][name]
            collection.append(pd.read_csv(done.parent / name))
    summary, ap, obj = map(
        lambda frames: pd.concat(frames, ignore_index=True), (summaries, aps, objects)
    )
    summary, ap, obj = apply_registered_repairs(root, summary, ap, obj)
    key = ["figure", "stack", "model", "input"]
    assert not summary.duplicated(key).any()
    coverage = (
        summary.groupby(["figure", "power", "model", "input"]).size().rename("scenes").reset_index()
    )
    complete = len(summary) == 800 and len(coverage) == 32 and coverage.scenes.eq(25).all()
    out = root / "tables"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "stack_scores.csv", index=False)
    ap.to_csv(out / "ap_per_stack.csv", index=False)
    obj.to_csv(out / "reference_object_scores.csv.gz", index=False, compression="gzip")
    coverage.to_csv(out / "coverage.csv", index=False)
    summary.groupby(["figure", "power", "model", "input"])[
        ["ap50", "mean_best_iou", "recall05"]
    ].agg(["mean", "std", "count"]).to_csv(out / "model_summary.csv")
    depth = []
    for figure, group in obj.groupby("figure"):
        d = aggregate_volume(group)
        d["figure"] = figure
        depth.append(d)
    pd.concat(depth).to_csv(out / "miss_volume_by_depth.csv", index=False)
    empty = summary[summary.n_prediction_scored == 0]
    status = dict(
        state="complete" if complete and empty.empty else "partial",
        primary_cases=len(summary),
        new_cases=len(summary) - 400,
        reused_endpoint_cases=396 if (root / "repairs/applied.json").exists() else 400,
        corrected_cases=8 if (root / "repairs/applied.json").exists() else 0,
        expected_cases=800,
        empty_cases=empty[key].to_dict("records"),
        updated=time.time(),
    )
    write_json(root / "scoring_status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    study = json.loads((args.root / "study.json").read_text())
    endpoints = json.loads((args.root / "provenance/reused_endpoints.json").read_text())
    # Do this once per scoring invocation before trusting cached endpoint tables.
    initial, _, _ = endpoint_frames()
    reference_hashes = {
        case["stack"]: case["prediction_sha256"]
        for case in endpoints
        if case["model"] == "cpdino" and case["input"] == "restored"
    }
    for case in endpoints:
        assert digest(case["prediction_path"]) == case["prediction_sha256"]
        row = initial[
            (initial["stack"] == case["stack"])
            & (initial.model == case["model"])
            & (initial.input == case["input"])
        ]
        assert len(row) == 1
        assert row.iloc[0].prediction_sha256 == case["prediction_sha256"]
        assert row.iloc[0].reference_sha256 == reference_hashes[case["stack"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        last = None
        while True:
            jobs = pending_cases(args.root, study)
            for future in as_completed([pool.submit(score_case, *job) for job in jobs]):
                print(json.dumps(future.result()), flush=True)
            if jobs or last is None:
                last = export(args.root)
                print(json.dumps(last), flush=True)
            if last["state"] == "complete" or not args.watch:
                return
            if (args.root / "PAUSE_SCORING").exists():
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
