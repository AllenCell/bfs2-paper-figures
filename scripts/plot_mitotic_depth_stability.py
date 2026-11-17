"""Mitotic miss rate versus z depth for each preprocessing stage, intensity+texture features only.

Reads out_of_fold_probabilities.csv.gz written by compare_mitotic_ablation.py plus z centroids from
the denoised feature table. A pooled AUROC or F1 hides that missed mitoses concentrate at depth
where signal is attenuated; this plots the false-negative rate by depth bin with Wilson intervals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KEYS = ["scene_id", "timepoint", "object_id"]
MITOTIC = {"prophase", "prometaphase", "metaphase", "anaphase", "telophase"}
VARIANTS = ["Raw", "+ BR", "+ Z-atten.", "+ Denoise"]
COLORS = ["#8c8c8c", "#4c78a8", "#f58518", "#2a9d3f"]
STEM = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="plate folder holding features/")
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--exclude",
        nargs="*",
        default=["apoptotic"],
        help="classes left out of evaluation (default apoptotic: mitotic vs interphase only)",
    )
    ap.add_argument(
        "--max-fpr", type=float, default=0.02, help="partial AUROC up to this FPR (matches B/E)"
    )
    ap.add_argument("--bin-um", type=float, default=10.0, help="depth bin width (um)")
    ap.add_argument(
        "--cap-um", type=float, default=80.0, help="objects deeper than this share a bin"
    )
    ap.add_argument(
        "--min-mitotic", type=int, default=5, help="skip bins with fewer mitotic objects"
    )
    ap.add_argument(
        "--fpr-target",
        type=float,
        default=0.02,
        help="miss rate is taken at each stage's own threshold giving this overall false-positive "
        "rate, so a stage cannot lower its misses by calling more objects mitotic",
    )
    a = ap.parse_args()
    probs = pd.read_csv(a.probs)
    path = a.root / "features" / f"{STEM}_features.csv"
    zc = "cp_Center_Z_um_C1_nuclei"
    z = pd.concat(pd.read_csv(path, usecols=[*KEYS, zc], chunksize=200_000))
    d = probs.merge(z, on=KEYS)
    d = d[~d["label"].isin(a.exclude)]
    d["mitotic"] = d["label"].isin(MITOTIC)
    lower = np.minimum(np.floor(d[zc] / a.bin_um) * a.bin_um, a.cap_um)
    d["bin"] = (lower / a.bin_um).astype(int)
    centres = {int(b): lo + a.bin_um / 2 for b, lo in zip(d["bin"], lower, strict=True)}
    counts = d[d["mitotic"]].groupby("bin").size()
    d = d[d["bin"].map(counts).fillna(0) >= a.min_mitotic].copy()
    rows = []
    rng = np.random.default_rng(0)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for v, c in zip(VARIANTS, COLORS, strict=True):
        col = f"mitotic_prob|{v}|filtered"
        threshold = float(np.quantile(d.loc[~d["mitotic"], col], 1 - a.fpr_target))
        d["called"] = d[col] >= threshold
        d["called_05"] = d[col] >= 0.5
        for b in sorted(d["bin"].unique()):
            g = d[d["bin"] == b]
            pos, neg = g[g["mitotic"]], g[~g["mitotic"]]
            # misses at the matched threshold; false positives at the default 0.5 cut
            miss, fp = int((~pos["called"]).sum()), int(neg["called_05"].sum())
            # threshold-free separation in this bin, with a 95% bootstrap interval over objects
            truth, score = g["mitotic"].to_numpy(), g[col].to_numpy()
            auc = roc_auc_score(truth, score)
            # standardized partial AUROC up to max_fpr (McClish): chance is 0.5
            pauc = roc_auc_score(truth, score, max_fpr=a.max_fpr)
            boot, boot_p = [], []
            for _ in range(500):
                i = rng.integers(0, len(g), len(g))
                if truth[i].any() and not truth[i].all():
                    boot.append(roc_auc_score(truth[i], score[i]))
                    boot_p.append(roc_auc_score(truth[i], score[i], max_fpr=a.max_fpr))
            auc_lo, auc_hi = np.percentile(boot, [2.5, 97.5])
            pauc_lo, pauc_hi = np.percentile(boot_p, [2.5, 97.5])
            rows.append(
                dict(
                    variant=v,
                    z_bin=int(b),
                    z_median_um=centres[b],
                    z_lo_um=centres[b] - a.bin_um / 2,
                    n_mitotic=len(pos),
                    n_missed=miss,
                    fnr=miss / max(len(pos), 1),
                    fnr_lo=wilson(miss, len(pos))[0],
                    fnr_hi=wilson(miss, len(pos))[1],
                    n_nonmitotic=len(neg),
                    n_false_pos=fp,
                    fpr=fp / max(len(neg), 1),
                    threshold=threshold,
                    auroc=auc,
                    auroc_lo=auc_lo,
                    auroc_hi=auc_hi,
                    pauc=pauc,
                    pauc_lo=pauc_lo,
                    pauc_hi=pauc_hi,
                )
            )
        r = pd.DataFrame(rows)
        r = r[r["variant"] == v]
        x = r["z_median_um"]
        ax.plot(x, r["fnr"], "-o", color=c, label=v, lw=2 if v == "+ Denoise" else 1.3)
        ax.fill_between(x, r["fnr_lo"], r["fnr_hi"], color=c, alpha=0.12, lw=0)
        ax2.plot(x, r["fpr"], "-o", color=c, label=v, lw=2 if v == "+ Denoise" else 1.3)
    ax.set(xlabel="z centroid (µm, bin median)", ylabel="mitotic miss rate (FNR)", ylim=(0, 1))
    ax2.set(xlabel="z centroid (µm, bin median)", ylabel="non-mitotic called mitotic (FPR)")
    ax.legend(frameon=False, title="preprocessing")
    for x_ in (ax, ax2):
        x_.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Intensity + texture features only, out-of-fold, plate 8816", fontsize=9)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=200)
    fig.savefig(a.out.with_suffix(".pdf"))
    pd.DataFrame(rows).to_csv(a.out.with_suffix(".csv"), index=False)
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    main()
