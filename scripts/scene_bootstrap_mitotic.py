"""Scene-level bootstrap of the Figure 7 miss rates and AUROC (intensity and texture features).

Nuclei cluster in scenes, so the object-level Wilson intervals and McNemar tests of
test_mitotic_miss_rate.py are optimistic. This resamples whole scenes with replacement and, in
every resample, recomputes each stage's threshold at the same false-positive rate (default 2%)
over the non-mitotic objects, so both the threshold and the miss rate carry scene-to-scene
variation. It reports 95% percentile intervals for each stage's AUROC (mitotic against every other
scored object, as in scores.csv), for each stage's miss rate per depth stratum, and for each
stage's miss rate minus the denoised stage's; ``boot_frac_le_0`` is the fraction of valid resamples
in which a difference is at most zero, and ``n_valid`` counts the resamples in which a measure is
defined (a stratum can hold no mitoses in a resample). A mitosis is missed when its probability is
below the threshold, as in test_mitotic_miss_rate.py; ``fpr|<stage>`` reports the false-positive
rate that threshold actually gives, so ties at the threshold are visible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KEYS = ["scene_id", "timepoint", "object_id"]
MITOTIC = {"prophase", "prometaphase", "metaphase", "anaphase", "telophase"}
STAGES = ("Raw", "+ BR", "+ Z-atten.", "+ Denoise")
STEM = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
Z_COLUMN = "cp_Center_Z_um_C1_nuclei"
STRATA = {
    "Pooled": (0, 1e9),
    "0-20 um": (0, 20),
    "20-40 um": (20, 40),
    "40-60 um": (40, 60),
    "60+ um": (60, 1e9),
}


def measures(d: pd.DataFrame, exclude: list[str], fpr_target: float) -> dict[str, float]:
    """AUROC per stage, and miss rate per stratum and its difference from + Denoise."""
    out = {}
    mitotic = d["label"].isin(MITOTIC)
    both = 0 < int(mitotic.sum()) < len(d)
    for v in STAGES:
        column = f"mitotic_prob|{v}|filtered"
        out[f"auroc|{v}"] = roc_auc_score(mitotic, d[column]) if both else np.nan
    out["auroc_gain|+ Denoise - Raw"] = out["auroc|+ Denoise"] - out["auroc|Raw"]
    e = d[~d["label"].isin(exclude)]
    is_mitotic = e["label"].isin(MITOTIC)
    m = e[is_mitotic]
    z = m["z_um"].to_numpy()
    negatives = e[~is_mitotic]
    miss = {}
    for v in STAGES:
        column = f"mitotic_prob|{v}|filtered"
        if negatives.empty:
            miss[v] = np.full(len(m), np.nan)
            out[f"fpr|{v}"] = np.nan
            continue
        threshold = np.quantile(negatives[column], 1 - fpr_target)
        miss[v] = (m[column] < threshold).to_numpy(dtype=float)
        out[f"fpr|{v}"] = float((negatives[column] >= threshold).mean())
    for stratum, (lo, hi) in STRATA.items():
        sel = (z >= lo) & (z < hi)
        for v in STAGES:
            out[f"miss|{stratum}|{v}"] = float(np.mean(miss[v][sel])) if sel.any() else np.nan
        for v in STAGES[:-1]:
            out[f"miss_minus_denoise|{stratum}|{v}"] = (
                out[f"miss|{stratum}|{v}"] - out[f"miss|{stratum}|+ Denoise"]
            )
    return out


def scene_bootstrap(
    d: pd.DataFrame, n_boot: int, seed: int, exclude: list[str], fpr_target: float
) -> pd.DataFrame:
    point = measures(d, exclude, fpr_target)
    groups = dict(tuple(d.groupby("scene_id")))
    scenes = np.array(list(groups))
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame(
        [
            measures(
                pd.concat([groups[s] for s in rng.choice(scenes, len(scenes))], ignore_index=True),
                exclude,
                fpr_target,
            )
            for _ in range(n_boot)
        ]
    )
    rows = []
    for name, value in point.items():
        valid = draws[name].dropna()
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        is_difference = name.startswith(("miss_minus_denoise", "auroc_gain"))
        rows.append(
            {
                "measure": name,
                "point": value,
                "ci_low": lo,
                "ci_high": hi,
                "n_valid": len(valid),
                "boot_frac_le_0": (
                    float((valid <= 0).mean()) if is_difference and len(valid) else np.nan
                ),
            }
        )
    out = pd.DataFrame(rows)
    out.insert(0, "n_scenes", len(scenes))
    out.insert(1, "n_boot", n_boot)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=["apoptotic"])
    ap.add_argument("--fpr-target", type=float, default=0.02)
    a = ap.parse_args()
    path = a.root / "features" / f"{STEM}_features.csv"
    z = pd.concat(pd.read_csv(path, usecols=[*KEYS, Z_COLUMN], chunksize=200_000))
    d = pd.read_csv(a.probs).merge(z, on=KEYS).rename(columns={Z_COLUMN: "z_um"})
    out = scene_bootstrap(d, a.n_boot, a.seed, a.exclude, a.fpr_target)
    out.to_csv(a.out, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
