"""Membrane CNR of every Figure 3 reference cell, for the S8 v2 x axes.

CAAX labels the plasma membrane only, so a cell's whole-mask mean (the signal of the
Figure 3 local CNR) is mostly dark cytoplasm and understates the contrast its edge
carries. Here the signal is the mean raw intensity over the cell's boundary shell:
mask voxels with a 6-neighbour of another label or background, i.e. where the
membrane lies. Background mean and SD are those of the Figure 3 local CNR (the
expanding z-window of >= 20,000 unlabelled voxels), so

    membrane_cnr = (shell mean - background mean) / background SD

differs from local_cnr only in its signal. The script also recomputes each cell's
whole-mask mean, and checks it reproduces the table's local_cnr.

Writes data/boundary_alignment_2026-10-15/figure3/membrane_shell.csv.
Usage (bfs2 env, CPU, one stack in memory at a time):
    python scripts/boundary_alignment_membrane_cnr.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

REPO = Path(__file__).resolve().parents[1]
# Runs in the bfs2 environment, without this package: the archive path is spelled out.
ARCHIVE = Path(os.environ.get("BFS_REPRO_VAST_MOUNT") or "/allen/aics/bfs", "BFS_paper_2026")
MANIFEST = ARCHIVE / (
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/"
    "BFS_repro_main_20261027/republish_v5/s3s5/optimized/manifest.json"
)
REFERENCE = (
    REPO / "data/figure3_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz"
)
OUT = REPO / "data/boundary_alignment_2026-10-15/figure3/membrane_shell.csv"
SLAB = 16


def shell_sums(raw: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per label: (sum, count) over the boundary shell and over the whole mask."""
    n = int(lab.max()) + 1
    s_shell, c_shell = np.zeros(n), np.zeros(n)
    s_all, c_all = np.zeros(n), np.zeros(n)
    nz = lab.shape[0]
    for z0 in range(0, nz, SLAB):
        a, b = max(0, z0 - 1), min(nz, z0 + SLAB + 1)
        L = lab[a:b]
        edge = np.zeros(L.shape, bool)
        for axis in range(3):
            d = np.diff(L, axis=axis) != 0
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            edge[tuple(lo)] |= d
            edge[tuple(hi)] |= d
        # the volume's own faces are not membrane
        core = slice(z0 - a, z0 - a + min(SLAB, nz - z0))
        L, edge = L[core], edge[core]
        v = raw[z0 : z0 + SLAB].astype(np.float64)
        shell = edge & (L > 0)
        s_shell += np.bincount(L[shell], v[shell], n)
        c_shell += np.bincount(L[shell], minlength=n)
        s_all += np.bincount(L.ravel(), v.ravel(), n)
        c_all += np.bincount(L.ravel(), minlength=n)
    return s_shell, c_shell, s_all, c_all


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {e["stack"]: e for e in json.loads(MANIFEST.read_text())}
    ref = pd.read_csv(REFERENCE)
    ref = ref[ref.self_reference & ref["stack"].isin(manifest)]
    ref = ref.drop_duplicates(["stack", "gt_label"])
    rows = []
    for stack, cells in ref.groupby("stack"):
        t0 = time.time()
        e = manifest[stack]
        raw = tifffile.imread(e["raw"])
        lab = tifffile.imread(e["reference"]).astype(np.int32)
        s_shell, c_shell, s_all, c_all = shell_sums(raw, lab)
        ids = cells.gt_label.to_numpy()
        whole = (s_all[ids] / c_all[ids] - cells.background_mean) / cells.background_sd
        err = float(np.nanmax(np.abs(whole - cells.local_cnr)))
        if err > 1e-6:
            raise SystemExit(f"{stack}: whole-mask CNR differs from the table by {err:.3g}")
        rows.append(
            pd.DataFrame(
                {
                    "stack": stack,
                    "gt_label": ids,
                    "shell_mean": s_shell[ids] / np.maximum(c_shell[ids], 1),
                    "shell_voxels": c_shell[ids].astype(int),
                    "membrane_cnr": (
                        (s_shell[ids] / np.maximum(c_shell[ids], 1) - cells.background_mean)
                        / cells.background_sd
                    ).to_numpy(),
                }
            )
        )
        print(
            f"{stack}: {len(ids)} cells, whole-mask CNR reproduced to {err:.1e}, "
            f"median membrane CNR {np.nanmedian(rows[-1].membrane_cnr):.2f} "
            f"(whole-mask {np.nanmedian(cells.local_cnr):.2f}), {time.time() - t0:.0f}s",
            flush=True,
        )
        del raw, lab
    pd.concat(rows, ignore_index=True).to_csv(OUT, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
