"""Audit legacy class calls and recompute volume ratios from matched cell masks."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from score_matched_benchmark import digest, read, write_json

ROOT = Path(__file__).resolve().parents[1]
MITOTIC = {"prophase", "prometaphase", "metaphase", "anaphase", "telophase"}
KEYS = ["scene_id", "timepoint", "object_id"]


def classifier_audit(out, source_root):
    rows, confusion, checks = [], [], []
    for power in ["high", "low"]:
        source = source_root / f"ablation_figures_{power}/per_object_predictions.csv"
        df = pd.read_csv(source)
        assert not df.duplicated([*KEYS, "variant"]).any()
        ref = df[df.variant == "BR_atten_denoise"].set_index(KEYS)
        old = pd.read_csv(ROOT / f"data/caax/ablation_{power}/ablation_summary.csv").set_index(
            "variant"
        )
        for variant, g in df.groupby("variant"):
            g = g.set_index(KEYS)
            assert set(g.index) == set(ref.index)
            g = g.reindex(ref.index)
            exact = g.predicted_class.eq(ref.predicted_class)
            mitotic = ref.predicted_class.isin(MITOTIC)
            called = g.predicted_class.isin(MITOTIC)
            values = dict(
                power=power,
                variant=variant,
                n_objects=len(ref),
                n_scenes=ref.reset_index().scene_id.nunique(),
                n_reference_mitotic=int(mitotic.sum()),
                n_exact_agreement=int(exact.sum()),
                n_exact_mitotic_phase_agreement=int((exact & mitotic).sum()),
                agreement_all=float(exact.mean()),
                agreement_reference_mitotic=float(exact[mitotic].mean()),
                binary_mitotic_retention=float(called[mitotic].mean()),
                n_reference_mitotic_called_nonmitotic=int((mitotic & ~called).sum()),
                n_reference_nonmitotic_called_mitotic=int((~mitotic & called).sum()),
                n_undefined_feature=int(g.had_nan_feature.sum()),
                reference_self_comparison=variant == "BR_atten_denoise",
            )
            for column in ["agreement_all", "agreement_reference_mitotic"]:
                np.testing.assert_allclose(
                    values[column], old.loc[variant, column], rtol=0, atol=1e-14
                )
            rows.append(values)
            c = (
                pd.crosstab(ref.predicted_class.rename("reference_class"), g.predicted_class)
                .stack()
                .rename("n")
                .reset_index()
            )
            c.columns = ["reference_class", "predicted_class", "n"]
            c["power"] = power
            c["variant"] = variant
            confusion.append(c)
        target = out / f"classifier_{power}_per_object.csv.gz"
        df.to_csv(target, index=False, compression="gzip")
        checks.append(
            dict(
                power=power,
                source_path=str(source),
                source_sha256=digest(source),
                scenes=sorted(df.scene_id.unique()),
                original_summary_matches=True,
                cohort=(
                    "November 2025; 640 nm setting 40.6% in both arms; different 488 nm powers"
                ),
                reference=(
                    "same random-forest classifier on restored intensities "
                    "with shared historical masks"
                ),
                independent_classification_accuracy=False,
                current_matched_masks=False,
            )
        )
    pd.DataFrame(rows).to_csv(out / "classifier_agreement_verified.csv", index=False)
    pd.concat(confusion).to_csv(out / "classifier_confusion_counts.csv", index=False)
    write_json(
        out / "classifier_audit.json",
        dict(
            sources=checks,
            conclusions=[
                "Published exact class-agreement arithmetic reproduces from every per-object call.",
                "Reference-mitotic agreement means exact phase, not binary mitotic detection.",
                "Shared-mask classification establishes neither end-to-end accuracy "
                "nor a numerical lower bound.",
                "Low 488 nm cohort is not the newer 5% 640 nm Figure 2 acquisition.",
                "Calls have not been regenerated on current matched cpdino/CPSAM masks.",
            ],
        ),
    )


def cell_scene(source, out, rid):
    dest = out / "cell_scenes" / rid
    plan = json.loads((source / "scenes" / rid / "sources.json").read_text())
    obj = pd.read_csv(source / "scenes" / rid / "objects.csv.gz")
    if (dest / "complete.json").exists():
        receipt = json.loads((dest / "complete.json").read_text())
        assert receipt["source_sha256"] == digest(source / "scenes" / rid / "sources.json")
        assert receipt["output_sha256"] == digest(dest / "objects.csv.gz")
        return rid
    metadata = json.loads((source / "analysis/reference" / rid / "metadata.json").read_text())
    spacing = metadata["spacing"]
    frames = []
    for case in plan["cases"]:
        if case["model"] not in ("cpsam", "cpdino"):
            continue
        frame = obj[(obj.model == case["model"]) & (obj.input == case["input"])].copy()
        arr = read(case["prediction_path"])
        assert digest(case["prediction_path"]) == case["prediction_sha256"]
        volumes = np.bincount(arr.ravel()) * float(np.prod(spacing))
        ids = frame.best_prediction_id.to_numpy(dtype=int)
        frame["best_prediction_volume_um3"] = volumes[ids]
        frame.loc[frame.best_iou == 0, "best_prediction_volume_um3"] = np.nan
        frame["relative_volume_pct"] = 100 * frame.best_prediction_volume_um3 / frame.volume_um3
        frames.append(frame)
    dest.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(dest / "objects.csv.gz", index=False, compression="gzip")
    write_json(
        dest / "complete.json",
        dict(
            source_sha256=digest(source / "scenes" / rid / "sources.json"),
            output_sha256=digest(dest / "objects.csv.gz"),
            cases=4,
        ),
    )
    return rid


def aggregate_volume(frame):
    frame = frame.copy()
    frame["z_bin_um"] = np.floor(frame.z_um / 10) * 10 + 5
    rows = []
    for key, g in frame.groupby(["power", "model", "input", "z_bin_um"]):
        detected = g[g.best_iou >= 0.5]
        rows.append(
            dict(zip(["power", "model", "input", "z_bin_um"], key, strict=True))
            | dict(
                n_reference=len(g),
                n_detected=len(detected),
                reference_missed_pct=100 * float((g.best_iou < 0.5).mean()),
                volume_ratio_mean_pct=float(detected.relative_volume_pct.mean()),
                volume_ratio_median_pct=float(detected.relative_volume_pct.median()),
                n_detected_above_100=int((detected.relative_volume_pct > 100).sum()),
            )
        )
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--caax-training",
        type=Path,
        required=True,
        help="CAAX_FineTuning/training/training of the CAAX project (its ablation_figures_*)",
    )
    p.add_argument(
        "--reference-options",
        type=Path,
        required=True,
        help="the Figure 3 reference-option scoring run (its scenes/*/complete.json)",
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    classifier_audit(out, args.caax_training)
    source = args.reference_options
    scenes = sorted(p.name for p in (source / "scenes").iterdir() if (p / "complete.json").exists())
    assert len(scenes) == 50
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(cell_scene, source, out, rid) for rid in scenes]
        for i, f in enumerate(as_completed(jobs), 1):
            print(f"{i}/50 {f.result()}", flush=True)
    objects = pd.concat([pd.read_csv(out / "cell_scenes" / s / "objects.csv.gz") for s in scenes])
    aggregate_volume(objects).to_csv(out / "cell_miss_volume_by_depth.csv", index=False)
    objects.to_csv(out / "cell_reference_object_volume.csv.gz", index=False, compression="gzip")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
