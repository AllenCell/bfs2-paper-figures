"""Check that a BFS run with track_lineage_override_csv reproduces the curated lineage exactly.

    python verify_override_run.py <override run> <base run> <override csv>
        e.g. sweeps/seg/B6_bfs_T1_600_override sweeps/seg/B4_bfs_T1_600
             sweeps/seg/B4_bfs_T1_600/lineage_edits/final/lineage_override.csv

1. object_id_to_track_id.csv of the override run == the override (every (timepoint, object_id):
   same track; every track: same parent).
2. tracking_data.json: one track per override track, detections on the override's frames,
   parent_id as the override.
3. every tracked mask == the base run's tracked mask relabelled through (base track at t ->
   override track).
4. the GEFF graph (tracking_graph.geff): its division edges are exactly the override's parent
   links.

Ported from the organoid project's ``analysis/verify_override_run.py``, which the Figure 6
pipeline's ``run_all.py`` runs from ``<project>/analysis/`` (``override_reproduction.csv`` and the
B7 rows of ``acceptance_checks.csv`` parse its output); ``stage_fig6_from_run.py`` places this copy
there in its workspace. The checks and the printed lines are unchanged; the process count is
``FIG6_WORKERS`` (default 16, the original's), which does not change the output.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
RUN, BASE, OV = ROOT / sys.argv[1], ROOT / sys.argv[2], ROOT / sys.argv[3]
POS = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"

ov = pd.read_csv(OV)
ov_parent = {
    int(k): (int(v) if v == v else None)
    for k, v in ov.groupby("track_id")["parent_id"].first().items()
}
base = pd.read_csv(BASE / POS / "object_id_to_track_id.csv")
lut = base.merge(ov, on=["timepoint", "object_id"], suffixes=("_base", ""))
remap = {
    (int(t), int(b)): int(k)
    for t, b, k in zip(lut.timepoint, lut.track_id_base, lut.track_id, strict=True)
}


def check_frame(t: int) -> tuple[int, int]:
    b = tifffile.imread(BASE / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    r = tifffile.imread(RUN / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").astype(np.int64)
    want = np.zeros_like(b)
    for old in np.unique(b)[1:]:
        want[b == old] = remap.get((t, int(old)), -1)
    return t, int((want != r).sum())


if __name__ == "__main__":
    res = []
    run = pd.read_csv(RUN / POS / "object_id_to_track_id.csv")
    m = run.merge(
        ov, on=["timepoint", "object_id"], how="outer", suffixes=("_run", "_ov"), indicator=True
    )
    same_track = int((m["_merge"] == "both").sum()) and int((m.track_id_run == m.track_id_ov).sum())
    res.append(
        f"1. LUT: {len(run)} run rows, {len(ov)} override rows, "
        f"{int((m['_merge'] != 'both').sum())} unmatched keys, "
        f"{len(m) - same_track} rows with a different track"
    )
    run_parent = {
        int(k): (int(v) if v == v else None)
        for k, v in run.groupby("track_id")["parent_id"].first().items()
    }
    res.append(
        f"   parents: {sum(run_parent.get(k) != v for k, v in ov_parent.items())} "
        f"of {len(ov_parent)} tracks differ"
    )
    with open(RUN / POS / "tracking_data.json") as f:
        tr = {int(k): v for k, v in json.load(f)["tracks"].items()}
    frames_ok = sum(
        sorted(int(d["timepoint"]) for d in tr.get(k, []))
        == sorted(g.timepoint.astype(int).unique().tolist())
        for k, g in ov.groupby("track_id")
    )
    jpar = {k: min(v, key=lambda d: d["timepoint"]).get("parent_id") for k, v in tr.items()}
    res.append(
        f"2. tracking_data.json: {len(tr)} tracks (override {ov.track_id.nunique()}); "
        f"frames match on {frames_ok}; "
        f"parent_id differs on {sum(jpar.get(k) != v for k, v in ov_parent.items())}"
    )
    frames = sorted(ov.timepoint.unique().astype(int))
    with ProcessPoolExecutor(int(os.environ.get("FIG6_WORKERS", "16"))) as ex:
        diffs = list(ex.map(check_frame, frames, chunksize=4))
    bad = [(t, n) for t, n in diffs if n]
    res.append(
        f"3. masks: {len(frames) - len(bad)} of {len(frames)} frames identical "
        "to the relabelled base" + (f"; differing: {bad[:5]}" if bad else "")
    )
    try:
        import geff

        g, _meta = geff.read(str(RUN / POS / "tracking_graph.geff"), backend="networkx")
    except Exception as exc:  # report, do not hide
        g = None
        res.append(f"4. GEFF: could not read ({type(exc).__name__}: {exc})")
    if g is not None:
        tid = {n: int(d.get("track_id", -1)) for n, d in g.nodes(data=True)}
        div = {(tid[u], tid[v]) for u, v in g.edges() if tid[u] != tid[v]}
        want = {(p, k) for k, p in ov_parent.items() if p is not None}
        res.append(
            f"4. GEFF: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges; "
            f"division edges {len(div)} (override parent links {len(want)}); "
            f"missing {len(want - div)}, extra {len(div - want)}"
        )
    print("\n".join(res))
