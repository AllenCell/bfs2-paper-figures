"""Audit actual Figure 3 crop support and paired old-mask controls without inference."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from audit_caax_roi_control import crop_in_place, native_bounds
from score_matched_benchmark import ap_scores, digest, iou_matrix, keep_ids, local, read, write_json

MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")


def current_case(root, record, model, condition):
    path = root / "analysis/cases" / record["id"] / model / condition / "before/complete.json"
    score = json.loads(path.read_text())
    receipt_path = local(score["source_receipt"])
    receipt = json.loads(receipt_path.read_text())
    project = local(score["prediction_path"]).parents[4]
    name = f"{record['scene']}_C0_T0001_cyto_3d_flows_masks_metadata.json"
    metadata_path = project / record["scene"] / "PreprocessCrops" / name
    metadata = json.loads(metadata_path.read_text())
    call = next(c for c in receipt["eval_calls"] if c["role"] == "cell")
    bounds = [
        list(pair) for pair in native_bounds(metadata, record["shape_zyx"], call["input_shape"])
    ]
    assert score["prediction_sha256"] == receipt["files"]["cell_before_harmonization"]["sha256"]
    assert receipt["files"]["cell"]["shape_zyx"] == record["shape_zyx"]
    assert receipt["files"]["cell_before_harmonization"]["shape_zyx"] == record["shape_zyx"]
    for channel in ("h2b", "caax"):
        layer = channel + ("_denoised" if condition == "restored" else "_raw")
        assert local(receipt["input_paths"][channel]) == local(record["layers"][layer]["path"])
    return score, dict(
        stack=record["id"],
        power=record["power"],
        model=model,
        input=condition,
        scoring_receipt=str(path),
        scoring_receipt_sha256=digest(path),
        inference_receipt=str(receipt_path),
        inference_receipt_sha256=digest(receipt_path),
        metadata_path=str(metadata_path),
        metadata_sha256=digest(metadata_path),
        prediction_path=score["prediction_path"],
        prediction_sha256=score["prediction_sha256"],
        reference_sha256=score["reference_sha256"],
        native_roi_zyx=bounds,
        corrected=bool(score["protocol"].get("benchmark_correction")),
        source_shapes_match=True,
        cellprob=call["kwargs"]["cellprob_threshold"],
        anisotropy=call["kwargs"]["anisotropy"],
        downsample=metadata["downsample"],
    )


def audit(root, out):
    out.mkdir(parents=True, exist_ok=True)
    study = json.loads((root / "study.json").read_text())
    records = study["figure3"]["records"]
    assert len(records) == 50
    evidence, rows, shapes = [], [], []
    for record in records:
        rid = record["id"]
        active = {}
        for condition in ("raw", "restored"):
            group = []
            for model in MODELS:
                score, source = current_case(root, record, model, condition)
                evidence.append(source)
                group.append(source)
                if model == "cpsam":
                    active[condition] = (score, source)
            assert all(g["native_roi_zyx"] == group[0]["native_roi_zyx"] for g in group), rid
        for layer in ("reference", "caax_raw", "caax_denoised", "h2b_raw", "h2b_denoised"):
            path = local(record["layers"][layer]["path"])
            with tifffile.TiffFile(path) as tf:
                shape = list(tf.series[0].shape)
            assert shape == record["shape_zyx"], (rid, layer, shape)
            shapes.append(dict(stack=rid, layer=layer, path=str(path), shape_zyx=shape))
        cache = out / "cases" / f"{rid}.json"
        signature = {c: e for c, (_, e) in active.items()}
        if cache.exists():
            saved = json.loads(cache.read_text())
            assert saved["current_sources"] == signature
            rows.extend(saved["rows"])
            continue
        ref_path = local(record["layers"]["reference"]["path"])
        assert digest(ref_path) == active["raw"][0]["reference_sha256"]
        ref = read(ref_path)
        rids = keep_ids(ref)
        nlabels = int(ref.max()) + 1
        by_z = np.stack([np.bincount(p.ravel(), minlength=nlabels) for p in ref])
        counts = by_z.sum(axis=0)
        scene_rows = []
        for condition, (new, source) in active.items():
            bounds = source["native_roi_zyx"]
            z0, z1 = bounds[0]
            z_inside = by_z[z0:z1].sum(axis=0)
            box = tuple(slice(lo, hi) for lo, hi in bounds)
            inside = np.bincount(ref[box].ravel(), minlength=len(counts))
            original_path = (
                root / "analysis/cases" / rid / "cpsam" / condition / "original/complete.json"
            )
            original = json.loads(original_path.read_text())
            assert original["reference_sha256"] == new["reference_sha256"]
            assert len(rids) == original["n_reference"] == new["n_reference"]
            prior_path = root / "diagnostics/caax_roi_control/cases" / f"{rid}_{condition}.json"
            if prior_path.exists():
                prior = json.loads(prior_path.read_text())
                assert prior["sources"]["native_roi_zyx"] == bounds
                assert (
                    prior["sources"]["original_prediction_sha256"] == original["prediction_sha256"]
                )
                assert prior["sources"]["reference_sha256"] == original["reference_sha256"]
                cropped_ap = prior["result"]["cropped_ap50"]
                cropped_count = prior["result"]["cropped_predictions"]
                control_source = str(prior_path)
            else:
                assert digest(original["prediction_path"]) == original["prediction_sha256"]
                pred = read(original["prediction_path"])
                assert pred.shape == ref.shape
                crop_in_place(pred, bounds)
                pids = keep_ids(pred)
                iou, _, _ = iou_matrix(ref, pred, rids, pids)
                cropped_ap = ap_scores(iou)[0]["ap"]
                cropped_count = len(pids)
                del pred, iou
                control_source = "fresh CPU rescore of unchanged old masks clipped to current ROI"
            row = dict(
                stack=rid,
                power=record["power"],
                input=condition,
                model="cpsam",
                n_reference=len(rids),
                original_ap50=original["ap50"],
                cropped_ap50=cropped_ap,
                crop_only_delta=cropped_ap - original["ap50"],
                new_before_ap50=new["ap50"],
                reference_voxel_fraction_outside=float(1 - inside[rids].sum() / counts[rids].sum()),
                reference_voxel_fraction_outside_z=float(
                    1 - z_inside[rids].sum() / counts[rids].sum()
                ),
                references_fully_outside_roi=int((inside[rids] == 0).sum()),
                references_partly_clipped=int(
                    ((inside[rids] > 0) & (inside[rids] < counts[rids])).sum()
                ),
                references_fully_outside_z=int((z_inside[rids] == 0).sum()),
                references_partly_clipped_z=int(
                    ((z_inside[rids] > 0) & (z_inside[rids] < counts[rids])).sum()
                ),
                original_predictions=original["n_prediction_scored"],
                cropped_predictions=cropped_count,
                corrected=source["corrected"],
                roi_z0_um=z0 * record["spacing_zyx_um"][0],
                roi_z1_um=z1 * record["spacing_zyx_um"][0],
                original_prediction_path=original["prediction_path"],
                original_prediction_sha256=original["prediction_sha256"],
                control_source=control_source,
            )
            scene_rows.append(row)
        write_json(cache, dict(current_sources=signature, rows=scene_rows))
        rows.extend(scene_rows)
        del ref, by_z
        gc.collect()
        print(rid, [(r["input"], round(r["crop_only_delta"], 5)) for r in scene_rows], flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == 100 and not frame.duplicated(["stack", "input"]).any()
    frame.to_csv(out / "per_stack.csv", index=False)
    summary = (
        frame.groupby(["power", "input"])
        .agg(
            scenes=("stack", "size"),
            original_ap50=("original_ap50", "mean"),
            cropped_ap50=("cropped_ap50", "mean"),
            crop_only_delta=("crop_only_delta", "mean"),
            new_before_ap50=("new_before_ap50", "mean"),
            mean_reference_voxel_fraction_outside=("reference_voxel_fraction_outside", "mean"),
            mean_reference_voxel_fraction_outside_z=("reference_voxel_fraction_outside_z", "mean"),
            fully_outside_roi=("references_fully_outside_roi", "sum"),
            fully_outside_z=("references_fully_outside_z", "sum"),
            corrected_scenes=("corrected", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "source_records.json", evidence)
    write_json(out / "source_geometry.json", shapes)
    write_json(
        out / "provenance.json",
        dict(
            study_sha256=digest(root / "study.json"),
            script_sha256=digest(__file__),
            cases=400,
            source_headers=250,
            controls=100,
            reference_labels_removed=False,
            inference_run=False,
            models_share_roi_within_each_scene_input=True,
            method="Map actual ROI to native coordinates, count retained reference voxels/labels "
            "outside Z and XYZ bounds, and rescore earlier CPSAM masks after clipping "
            "only their support. Reuse verified earlier high-power controls. Fixed references and "
            "2000-native-voxel / 8-pixel XY-border filters retained.",
            limitation="Crop-only masks isolate geometric support, not crop-context "
            "or normalization "
            "effects. Fixed references are model-derived. Identical source-array shapes "
            "do not establish completeness of acquisition before the saved inputs.",
            outputs={p.name: digest(p) for p in out.glob("*.csv")},
        ),
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    audit(args.root, args.output)
