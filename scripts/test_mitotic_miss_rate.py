"""Paired tests of the mitotic miss rate, each stage versus + Denoise, by depth stratum.

Every stage classifies the same gold mitotic objects, so each comparison is paired: an exact
McNemar test on the objects one stage misses and the other catches. A miss is taken at each
stage's own threshold giving the same overall false-positive rate (default 2%), so a stage that
calls more objects mitotic does not get fewer misses for free. p values are Holm-adjusted
across the three comparisons within each stratum. Objects are not independent (they cluster in
scenes), so the p values are optimistic; read them with the Wilson intervals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEYS = ["scene_id", "timepoint", "object_id"]
MITOTIC = {"prophase", "prometaphase", "metaphase", "anaphase", "telophase"}
OTHERS = ("Raw", "+ BR", "+ Z-atten.")
STEM = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
STRATA = {
    "Pooled": (0, 1e9),
    "0-20 um": (0, 20),
    "20-40 um": (20, 40),
    "40-60 um": (40, 60),
    "60+ um": (60, 1e9),
}


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=p.__getitem__)
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--exclude",
        nargs="*",
        default=["apoptotic"],
        help="classes left out of evaluation (default apoptotic: mitotic vs interphase only)",
    )
    ap.add_argument(
        "--fpr-target", type=float, default=0.02, help="see plot_mitotic_depth_stability.py"
    )
    a = ap.parse_args()
    zc = "cp_Center_Z_um_C1_nuclei"
    path = a.root / "features" / f"{STEM}_features.csv"
    z = pd.concat(pd.read_csv(path, usecols=[*KEYS, zc], chunksize=200_000))
    d = pd.read_csv(a.probs).merge(z, on=KEYS)
    d = d[~d["label"].isin(a.exclude)]
    d["z_um"] = d[zc]
    non_mitotic = ~d["label"].isin(MITOTIC)
    thresholds = {
        v: float(np.quantile(d.loc[non_mitotic, f"mitotic_prob|{v}|filtered"], 1 - a.fpr_target))
        for v in (*OTHERS, "+ Denoise")
    }
    d = d[~non_mitotic]
    miss = {}
    for v in (*OTHERS, "+ Denoise"):
        miss[v] = d[f"mitotic_prob|{v}|filtered"] < thresholds[v]
    rows = []
    for stratum, (lo, hi) in STRATA.items():
        sel = (d["z_um"] >= lo) & (d["z_um"] < hi)
        n = int(sel.sum())
        raw_p, part = [], []
        for v in OTHERS:
            other_only = int((miss[v] & ~miss["+ Denoise"])[sel].sum())
            denoise_only = int((~miss[v] & miss["+ Denoise"])[sel].sum())
            discordant = other_only + denoise_only
            p = binomtest(other_only, discordant, 0.5).pvalue if discordant else 1.0
            raw_p.append(p)
            part.append(
                dict(
                    stratum=stratum,
                    variant=v,
                    n_mitotic=n,
                    miss_rate=miss[v][sel].mean(),
                    denoise_miss_rate=miss["+ Denoise"][sel].mean(),
                    missed_only_by_variant=other_only,
                    missed_only_by_denoise=denoise_only,
                    p_raw=p,
                )
            )
        for row, adj in zip(part, holm(raw_p), strict=True):
            rows.append({**row, "p_holm": adj})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
