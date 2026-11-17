"""Division and early-lineage scores of BFS tracking runs against the curated lineage (B4_op).

    python score_div.py <run dir> [<run dir> ...]

Ported from the organoid project's ``sweeps/divfix/score_div.py``, the independent reference
scorer that stage 05c of the Figure 6 pipeline runs and checks itself against
(``reference_parity.csv``). The original hardcoded the workstation project and imported
``figure_preprocessing_ablation/v2/lib/core.py``; this copy sits at ``<project>/sweeps/divfix/`` of
the workspace ``stage_fig6_from_run.py`` builds and imports the ``lib/core.py`` of the pipeline
that runs it (``FIG6_PIPELINE``, which the stager sets), whose loaders and matchers are v2's (v9
only lets ``mask_stats`` take an array, which this script never calls). The scoring and the
printed table are unchanged.

Uses the figure pipeline's own loaders and division matcher (both daughters within 6 um and +-2
frames), so the numbers are those of the figure's division panel. Early lineage: of the curated
nuclei at T100 / T200 / T300, the share whose matched track descends, through the run's own parent
links, from the run track matched to the same T7 founder.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = Path(os.environ["FIG6_PIPELINE"])
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(PIPELINE / "lib"))
import core  # noqa: E402
import pandas as pd  # noqa: E402

core.TRUTH = ROOT / "sweeps/seg/B4_op/lineage_edits/final"
from core import (  # noqa: E402
    division_events,
    load_bfs,
    load_truth,
    match_divisions,
    match_frame,
    parent_dict,
    prf,
)

TRK = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
WINDOWS = [(7, 100), (101, 200), (201, 300), (301, 400), (401, 500), (501, 600), (7, 600)]
tf, tl = load_truth()
te = division_events(tf, tl, True)
tpar = parent_dict(tl)


def founder_of(track, parent, anchors):
    seen = set()
    while track and track not in seen:
        if track in anchors:
            return anchors[track]
        seen.add(track)
        track = parent.get(track, 0)
    return 0


tanch = {
    int(k): int(f)
    for k, f in zip(tl.track, tl.founder, strict=True)
    if k in set(tf[tf.t == 7].track)
}
rows = []
for run in sys.argv[1:]:
    f, lineage = load_bfs(Path(run) / TRK)
    pe = division_events(f, lineage)
    pairs = match_divisions(te, pe)
    row = {"run": Path(run).name}
    for a, b in WINDOWS:
        ti = [i for i, e in enumerate(te) if a <= e["birth"] <= b]
        pj = [j for j, e in enumerate(pe) if a <= e["birth"] <= b]
        tp = sum(1 for i, j, c in pairs if i in ti)
        fp = len(pj) - sum(1 for i, j, c in pairs if j in pj)
        s = prf(tp, fp, len(ti) - tp)
        row[f"F1 {a}-{b}"] = round(s["f1"], 3)
        if (a, b) == (7, 600):
            row.update(TP=tp, FP=fp, FN=len(ti) - tp)
    # early lineage: T7 founders matched frame by frame
    ppar = parent_dict(lineage)
    m7 = {tt: pt for tt, pt, d in match_frame(tf[tf.t == 7], f[f.t == 7])}
    panch = {pt: tanch[tt] for tt, pt in m7.items() if tt in tanch}
    for T in (100, 200, 300, 400, 600):
        m = match_frame(tf[tf.t == T], f[f.t == T])
        ok = sum(
            1 for tt, pt, d in m if founder_of(pt, ppar, panch) == founder_of(tt, tpar, tanch) != 0
        )
        row[f"tree T{T}"] = f"{ok}/{int((tf.t == T).sum())}"
    rows.append(row)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
