"""Recall per mitotic phase group, shallow and deep, with paired tests Raw vs + Denoise.

Shallow and deep are physical depths (z centroid below or at/above ``--split-um``, default 40 um).
Prometaphase/metaphase and anaphase/telophase are each scored as one group: in a single timepoint
they are hard to tell apart even by eye, so a call within the group is not an error. For each group
and depth half, an object counts as recalled when the stage's 7-class call is in its group
(``--exact`` scores each phase on its own instead). Raw and + Denoise classify the same objects,
so each comparison is an exact McNemar test on the objects one stage gets right and the other
wrong. p values are Holm-adjusted across all group-by-depth tests. Intensity and texture features
only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEYS = ["scene_id", "timepoint", "object_id"]
PHASES = ("prophase", "prometaphase", "metaphase", "anaphase", "telophase")
GROUPS = {
    "prophase": ("prophase",),
    "prometa/metaphase": ("prometaphase", "metaphase"),
    "ana/telophase": ("anaphase", "telophase"),
}
STEM = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=p.__getitem__)
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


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
    ap.add_argument("root", type=Path)
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split-um", type=float, default=40.0)
    ap.add_argument("--exact", action="store_true", help="score each phase on its own")
    a = ap.parse_args()
    groups = {p: (p,) for p in PHASES} if a.exact else GROUPS
    zc = "cp_Center_Z_um_C1_nuclei"
    path = a.root / "features" / f"{STEM}_features.csv"
    z = pd.concat(pd.read_csv(path, usecols=[*KEYS, zc], chunksize=200_000))
    d = pd.read_csv(a.probs).merge(z, on=KEYS)
    d["half"] = np.where(d[zc] < a.split_um, f"<{a.split_um:g} µm", f"≥{a.split_um:g} µm")
    rows = []
    for phase, members in groups.items():
        for half in (f"<{a.split_um:g} µm", f"≥{a.split_um:g} µm"):
            g = d[d["label"].isin(members) & (d["half"] == half)]
            raw = g["pred|Raw|filtered"].isin(members).to_numpy()
            den = g["pred|+ Denoise|filtered"].isin(members).to_numpy()
            b, c = int((raw & ~den).sum()), int((~raw & den).sum())
            p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
            row = dict(
                phase=phase,
                half=half,
                n=len(g),
                raw_correct=int(raw.sum()),
                denoise_correct=int(den.sum()),
                only_raw=b,
                only_denoise=c,
                p_raw=p,
            )
            for stage, k in (("raw", int(raw.sum())), ("denoise", int(den.sum()))):
                lo, hi = wilson(k, len(g))
                row |= {
                    f"{stage}_recall": k / len(g) if len(g) else np.nan,
                    f"{stage}_lo": lo,
                    f"{stage}_hi": hi,
                }
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_raw"].tolist())
    out.to_csv(a.out, index=False)
    print(
        out[["phase", "half", "n", "raw_correct", "denoise_correct", "p_raw", "p_holm"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
