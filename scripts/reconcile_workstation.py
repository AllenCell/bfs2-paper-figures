"""Stage and audit the workstation records; never modify acquisition files.

Run on the acquisition workstation with
`uv run python scripts/reconcile_workstation.py --drive <mount of its F: drive>`.
The archived scripts are evidence only and are never executed by this audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    args = parser.parse_args()
    drive = args.drive
    hp = drive / "Project_3.13_single tp_25%_488_40.6%_640"
    lp = drive / "single_tp_3500008568_20260501_25_5"
    training = (
        hp
        / "Training"
        / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_FineTunedModel"
        / "training"
    )
    pre = training / "H2B_3D_compare_models_200_epoch"
    raw = training / "H2B_3D_compare_raw_models"
    low = lp / "Training/H2B_3D_compare_models_200_epoch_eval_25stacks_corrected"
    out = ROOT / "data/workstation_audit"
    out.mkdir(parents=True, exist_ok=True)
    sources = []

    def archive(src, relative):
        dst = out / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        sources.append(
            {
                "source": str(src),
                "archived": str(dst.relative_to(ROOT)),
                "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            }
        )
        return dst

    def scene(value):
        match = re.search(r"350000\d+.*?_S\d+", value)
        if not match:
            raise ValueError(value)
        return match.group()

    ts = pd.read_csv(archive(pre / "_full/training_set.csv", "training_set.csv"))
    train_scenes = set(ts.loc[ts.split == "train", "volume"].map(scene))
    archive(pre / "model_sweep_results.csv", "model_sweep_results.csv")
    archive(pre / "loss_curve_comparison.png", "loss_curve_comparison.png")
    archive(lp / "Training/EVAL_AND_TRAINING_REPORT.md", "original_training_report.md")
    archive(raw / "eval_raw_models_25stacks/eval_command.txt", "high_raw_eval_command.txt")
    for model in MODELS:
        p = raw / f"model_{model}/training_command.txt"
        if p.exists():
            archive(p, f"raw_training_command_{model}.txt")
    for name in ["rescore_filtered_25stacks.py", "plot_aggregate_25stacks.py", "make_montage.py"]:
        archive(low / name, f"original_scripts/{name}")
    archive(training / "plot_accuracy_panels.py", "original_scripts/plot_accuracy_panels.py")
    archive(training / "plot_phenotype_panels.py", "original_scripts/plot_phenotype_panels.py")
    archive(
        training / "plot_raw_vs_preprocessed.py", "original_scripts/plot_raw_vs_preprocessed.py"
    )
    archive(low / "head_to_head_summary.csv", "low_head_to_head_summary.csv")
    ap_path = ROOT / "data/h2b_lowpower_25/raw_vs_preprocessed_4model_eval.csv"
    ap_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(low / ap_path.name, ap_path)
    sources.append(
        {
            "source": str(low / ap_path.name),
            "archived": str(ap_path.relative_to(ROOT)),
            "sha256": hashlib.sha256(ap_path.read_bytes()).hexdigest(),
        }
    )
    ap = pd.read_csv(ap_path)
    cells, metric_checks, keys = [], [], []
    for model in MODELS:
        for condition in ["raw", "preprocessed"]:
            hdir = (
                pre / f"model_{model}/eval_25stacks"
                if condition == "preprocessed"
                else raw / f"eval_raw_models_25stacks/raw/model_{model}"
            )
            h = pd.read_csv(
                archive(
                    hdir / "volumetric_object_eval.csv", f"high/{condition}_{model}_objects.csv"
                )
            )
            scenes = set(h.volume.map(scene))
            kept = h[h.gt_class != "apoptotic"]
            saved = pd.read_csv(hdir / "accuracy_vs_zcentroid.csv")
            z = kept.z_centroid_um.to_numpy()
            bins = np.clip(np.digitize(z, np.linspace(z.min(), z.max(), 11)) - 1, 0, 9)
            all_means = [kept.best_iou.to_numpy()[bins == b].mean() for b in range(10)]
            error = float(np.max(np.abs(saved.mean_iou.to_numpy() - all_means)))
            assert error < 1e-12
            metric_checks.append(
                {
                    "condition": condition,
                    "model": model,
                    "high_mean_iou_all_reference_max_error": error,
                }
            )
            cells.append(
                {
                    "dataset": "high",
                    "condition": condition,
                    "model": model,
                    "n_stacks": len(scenes),
                    "n_objects": len(h),
                    "training_scene_overlap": len(train_scenes & scenes),
                }
            )
            low_objects = pd.read_csv(
                archive(
                    low / condition / f"model_{model}/volumetric_object_eval.csv",
                    f"low/{condition}_{model}_objects.csv",
                )
            )
            assert not low_objects.duplicated(["volume", "gt_label"]).any()
            assert low_objects.best_iou.between(0, 1).all()
            assert (low_objects.matched == (low_objects.best_iou >= 0.5)).all()
            lk = set(zip(low_objects.volume, low_objects.gt_label, strict=True))
            keys.append(lk)
            ls = set(low_objects.volume.map(scene))
            cells.append(
                {
                    "dataset": "low",
                    "condition": condition,
                    "model": model,
                    "n_stacks": len(ls),
                    "n_objects": len(low_objects),
                    "training_scene_overlap": len(train_scenes & ls),
                    "mean_best_iou_all_references": float(low_objects.best_iou.mean()),
                    "mean_iou_detected_only": float(
                        low_objects.loc[low_objects.matched == 1, "best_iou"].mean()
                    ),
                }
            )
            metrics = pd.read_csv(
                archive(
                    low / condition / f"model_{model}/eval_metrics.csv",
                    f"low/{condition}_{model}_metrics.csv",
                )
            )
            selected = ap[(ap.model == model) & (ap.condition == condition)]
            assert np.allclose(selected.average_precision, metrics.average_precision, atol=1e-12)
    assert all(k == keys[0] for k in keys)
    assert all(c["n_stacks"] == 25 for c in cells)
    # Retained image-pipeline fits, in inverse slices. These are not pure scattering coefficients.
    fits = []
    for project, root in [("high", hp), ("low", lp)]:
        paths = sorted(
            (root / "preprocessed/BROffsetCorrected_AttenuationCorrected_Crop").glob(
                "*/QC_Diagnostics/z_fit_params.csv"
            )
        )
        if not paths:
            paths = sorted(
                (root / "preprocessed/BROffsetCorrected_AttenuationCorrected").glob(
                    "*/QC_Diagnostics/z_fit_params.csv"
                )
            )
        for p in paths:
            df = pd.read_csv(archive(p, f"fits/{project}/{p.parent.parent.name}.csv"))
            for row in df.to_dict("records"):
                b = float(row["z_exp_b"])
                fits.append(
                    {
                        "project": project,
                        "scene": p.parent.parent.name,
                        **row,
                        "half_depth_um": np.log(2) * 0.5 / -b if b < 0 else None,
                    }
                )
    fitdf = pd.DataFrame(fits)
    fitdf.to_csv(out / "attenuation_fits.csv", index=False)
    intensity_source = drive / "bfs_figure3/cnr_output_v3/cnr_master.csv"
    intensity = pd.read_csv(intensity_source)
    h2b = intensity[
        (intensity.channel == "C1")
        & (intensity.stage_label == "Black Ref")
        & (intensity.laser_power_pct == 25.2)
    ].copy()
    h2b.to_csv(out / "h2b_black_reference_objects.csv", index=False)
    sources.append(
        {
            "source": str(intensity_source),
            "sha256": hashlib.sha256(intensity_source.read_bytes()).hexdigest(),
            "selection": "C1, Black Ref, laser_power_pct 25.2; all selected rows retained",
        }
    )
    summaries = []
    for lo, hi in [(0, 40), (40, 80), (80, 120)]:
        a = h2b[(h2b.z_centroid >= lo) & (h2b.z_centroid < hi)]
        summaries.append(
            {
                "z_min_um": lo,
                "z_max_um": hi,
                "n": len(a),
                "median_object_mean_counts": float(a.signal_mean.median()),
            }
        )
    pd.DataFrame(summaries).to_csv(out / "h2b_intensity_by_depth.csv", index=False)
    for name in ["Nikon1_ArgoPower_SLPM115_20250923.csv", "fit_power_calibration.py"]:
        archive(
            drive / "irradiance/quarep_irradiance/power_calibration" / name, f"calibration/{name}"
        )
    archive(
        drive / "irradiance/quarep_irradiance/PROVENANCE.md", "calibration/original_provenance.md"
    )
    calibration = {}
    lines = (
        (out / "calibration/Nikon1_ArgoPower_SLPM115_20250923.csv")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    )
    start = next(i for i, line in enumerate(lines) if "power_instruction" in line.split(";"))
    columns = lines[start].split(";")
    values = []
    for line in lines[start + 1 :]:
        try:
            values.append([float(x) for x in line.split(";")])
        except ValueError:
            break
    arr = np.array(values)
    x = arr[:, columns.index("power_instruction")]
    sel = x <= 50
    for wavelength, settings in [("488", [3.15, 25.2, 25.23]), ("640", [5, 40.6])]:
        y = arr[:, columns.index(wavelength + "_power")] * 0.001
        slope = float(x[sel] @ y[sel] / (x[sel] @ x[sel]))
        calibration[wavelength] = {
            "slope_mw_per_percent": slope,
            "irradiance_mw_cm2": {str(s): slope * s / 0.2025 * 100 for s in settings},
        }
    scores = ap[ap.iou_threshold == 0.5]
    means = scores.groupby("condition").average_precision.mean().to_dict()
    spreads = (
        scores.groupby("condition").average_precision.agg(lambda x: x.max() - x.min()).to_dict()
    )
    result = {
        "training": {
            "n_slices": len(ts),
            "n_volumes": len(train_scenes),
            "plane_counts": ts.plane.value_counts().to_dict(),
            "objects_in_sampled_slices": int(ts.n_objects.sum()),
            "epochs": (
                "200, corroborated by saved loss plot and reconstructed recipe; "
                "preprocessed command not retained"
            ),
        },
        "evaluation_cells": cells,
        "low_means": means,
        "low_spreads": spreads,
        "low_gain": means["preprocessed"] - means["raw"],
        "low_reference_keys_identical": True,
        "metric_checks": metric_checks,
        "h2b_intensity": summaries,
        "attenuation_summary": fitdf.groupby(["project", "channel"])
        .half_depth_um.agg(["count", "median", "min", "max"])
        .reset_index()
        .to_dict("records")
        if len(fitdf)
        else [],
        "calibration": calibration,
        "author_confirmation": (
            "2026-09-18: same calibration and 450 x 450 um "
            "illuminated field apply to both acquisitions."
        ),
        "sources": sources,
    }
    (out / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ["sources", "metric_checks"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
