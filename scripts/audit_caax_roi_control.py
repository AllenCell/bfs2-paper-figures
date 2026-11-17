"""Isolate saved CAAX ROI support by clipping earlier masks, without new inference.

The fixed references and common size/border filters remain unchanged. This control
measures crop support alone, not effects of cropped images on network inference.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from score_matched_benchmark import ap_scores, digest, iou_matrix, keep_ids, local, read, write_json


def native_bounds(metadata, shape, cell_input_shape):
    assert tuple(metadata["original_shape"]) == tuple(shape)
    factor = metadata["downsample"]
    roi = metadata["roi"]
    if roi is None:
        roi = [v for size in shape for v in [0, (size + factor - 1) // factor]]
    assert len(roi) == 6
    extents = [roi[i + 1] - roi[i] for i in [0, 2, 4]]
    # Saved cell eval inputs use the BFS composite Z,C,Y,X layout.
    assert len(cell_input_shape) == 4 and cell_input_shape[1] == 2
    assert extents == [cell_input_shape[0], cell_input_shape[2], cell_input_shape[3]]
    result = []
    for axis in range(3):
        lo, hi = [int(v) * factor for v in roi[2 * axis : 2 * axis + 2]]
        hi = min(hi, shape[axis])
        assert 0 <= lo < hi <= shape[axis]
        result.append((lo, hi))
    return result


def crop_in_place(array, bounds):
    for axis, (lo, hi) in enumerate(bounds):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis] = slice(0, lo)
        right[axis] = slice(hi, None)
        array[tuple(left)] = 0
        array[tuple(right)] = 0


def audit(root):
    study = json.loads((root / "study.json").read_text())
    records = [r for r in study["figure3"]["records"] if r["power"] == "high"]
    assert len(records) == 25
    out = root / "diagnostics/caax_roi_control"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in records:
        rid = record["id"]
        for condition in ["raw", "restored"]:
            key = f"{rid}/cpsam/{condition}"
            base = root / "analysis/cases" / key
            original = json.loads((base / "original/complete.json").read_text())
            new = json.loads((base / "before/complete.json").read_text())
            receipt = json.loads(local(new["source_receipt"]).read_text())
            project = next(
                j
                for j in study["jobs"]
                if not j.get("diagnostic")
                and j["figure"] == 3
                and j["model"] == "cpsam"
                and j["condition"] == condition
                and rid in j["records"]
            )
            filename = f"{record['scene']}_C0_T0001_cyto_3d_flows_masks_metadata.json"
            candidates = []
            for folder in [local(project["project"]), local(new["prediction_path"]).parents[4]]:
                candidates.extend(folder.glob(f"*/PreprocessCrops/{filename}"))
            candidates = list(dict.fromkeys(candidates))
            assert candidates, key
            meta_path = candidates[0]
            meta = json.loads(meta_path.read_text())
            call = next(c for c in receipt["eval_calls"] if c["role"] == "cell")
            bounds = native_bounds(meta, record["shape_zyx"], call["input_shape"])
            source = dict(
                original_prediction_path=original["prediction_path"],
                original_prediction_sha256=original["prediction_sha256"],
                reference_path=record["layers"]["reference"]["path"],
                reference_sha256=original["reference_sha256"],
                roi_metadata_path=str(meta_path),
                roi_metadata_sha256=digest(meta_path),
                new_receipt_path=new["source_receipt"],
                new_receipt_sha256=digest(new["source_receipt"]),
                native_roi_zyx=bounds,
            )
            target = out / "cases" / f"{rid}_{condition}.json"
            if target.exists():
                saved = json.loads(target.read_text())
                assert saved["sources"] == source, key
                rows.append(saved["result"])
                continue
            assert original["reference_sha256"] == new["reference_sha256"]
            assert (
                digest(source["original_prediction_path"]) == source["original_prediction_sha256"]
            )
            assert digest(source["reference_path"]) == source["reference_sha256"]
            ref, pred = read(source["reference_path"]), read(source["original_prediction_path"])
            assert ref.shape == pred.shape == tuple(record["shape_zyx"])
            rids = keep_ids(ref)
            assert len(rids) == original["n_reference"]
            counts = np.bincount(ref.ravel())
            box = tuple(slice(lo, hi) for lo, hi in bounds)
            inside = np.bincount(ref[box].ravel(), minlength=len(counts))
            crop_in_place(pred, bounds)
            pids = keep_ids(pred)
            iou, _, _ = iou_matrix(ref, pred, rids, pids)
            ap = ap_scores(iou)[0]
            row = dict(
                stack=rid,
                power="high",
                model="cpsam",
                input=condition,
                n_reference=len(rids),
                original_predictions=original["n_prediction_scored"],
                cropped_predictions=len(pids),
                original_ap50=original["ap50"],
                cropped_ap50=ap["ap"],
                crop_only_delta=ap["ap"] - original["ap50"],
                new_before_ap50=new["ap50"],
                references_fully_outside_roi=int((inside[rids] == 0).sum()),
                references_partly_clipped=int(
                    ((inside[rids] > 0) & (inside[rids] < counts[rids])).sum()
                ),
                reference_voxel_fraction_outside=float(1 - inside[rids].sum() / counts[rids].sum()),
                **{
                    f"roi_{axis}{edge}": value
                    for axis, pair in zip("zyx", bounds, strict=True)
                    for edge, value in zip([0, 1], pair, strict=True)
                },
            )
            write_json(target, dict(result=row, sources=source))
            rows.append(row)
            del ref, pred, iou
            gc.collect()
            print(rid, condition, f"crop-only AP change {row['crop_only_delta']:+.6f}", flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == 50 and not frame.duplicated(["stack", "input"]).any()
    frame.to_csv(out / "per_stack.csv", index=False)
    summary = (
        frame.groupby("input")
        .agg(
            scenes=("stack", "size"),
            original_ap50=("original_ap50", "mean"),
            cropped_ap50=("cropped_ap50", "mean"),
            crop_only_delta=("crop_only_delta", "mean"),
            new_before_ap50=("new_before_ap50", "mean"),
            mean_reference_voxel_fraction_outside=("reference_voxel_fraction_outside", "mean"),
            fully_excluded_references=("references_fully_outside_roi", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_json(
        out / "provenance.json",
        dict(
            scope="All 25 high-power CPSAM scenes, both inputs, unchanged retained references.",
            method=(
                "Zero earlier prediction labels outside the actual inference ROI after native-grid "
                "mapping; retain label identities and every voxel inside. Rescore with unchanged "
                "2000-native-voxel and 8-pixel XY-border filters. "
                "No new masks saved or inference run."
            ),
            limitation=(
                "Isolates geometric crop support, not effects of cropped image context or "
                "normalization on the network. References remain model-derived."
            ),
            source_records={p.name: digest(p) for p in sorted((out / "cases").glob("*.json"))},
            outputs={p.name: digest(p) for p in [out / "per_stack.csv", out / "summary.csv"]},
        ),
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    audit(parser.parse_args().root)
