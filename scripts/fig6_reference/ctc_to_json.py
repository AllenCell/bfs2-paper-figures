"""Convert a CTC result folder (maskTTT.tif + res_track.txt) into a BFS-like tracking_data.json.

Usage: python ctc_to_json.py <ctc_res_dir> <out_dir> [--t0 1] [--scale-um 2.0 0.26 0.26]
       [--no-merge]

Ported from the organoid project's ``sweeps/ablation/ctc_to_json.py``, which the Figure 6
pipeline's unit test ``test_anisotropic_conversion`` runs from there;
``stage_fig6_from_run.py`` places this copy at ``<project>/sweeps/ablation/`` in its workspace.
Behaviour unchanged (line wrapping only).

Writes <out_dir>/stitched_with_metadata_S0/tracking_data.json with, per track, a list of
{timepoint, centroid (z,y,x voxels), area (voxels), volume_um3, track_id, parent_id, children_ids}.

Default spacing is the Liberali (z,y,x) = (2.0,0.26,0.26) um; --voxel explicitly
selects isotropic spacing for legacy datasets. centroid remains in voxels; centroid_um
is physical. Volume is voxel count times the product of the three spacings.

CTC splits a track into segments at every frame gap (a gap-closed track becomes a parent with ONE
child). A single-child link therefore means "same object, linked across a gap" in CTC, so by
default every single-child chain is merged back into one track id, which is how BFS's own JSON
represents gap closing. Parents with >=2 children are divisions. --no-merge keeps CTC segments
as-is.
Also writes ctc_links.json: the raw single-child links (gap closings) and division rows.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

ap = argparse.ArgumentParser()
ap.add_argument("res")
ap.add_argument("out")
ap.add_argument("--t0", type=int, default=1)
scale = ap.add_mutually_exclusive_group()
scale.add_argument(
    "--scale-um",
    type=float,
    nargs=3,
    metavar=("Z", "Y", "X"),
    help="Voxel spacing in micrometres, z y x; default: 2.0 0.26 0.26",
)
scale.add_argument("--voxel", type=float, help="Explicit isotropic spacing (legacy datasets only)")
ap.add_argument("--no-merge", action="store_true")
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
spacing = np.asarray(
    a.scale_um
    if a.scale_um is not None
    else ([a.voxel] * 3 if a.voxel is not None else [2.0, 0.26, 0.26])
)
if not np.isfinite(spacing).all() or (spacing <= 0).any():
    ap.error("voxel spacings must be finite and positive")
res = Path(a.res)

rows = [
    tuple(int(v) for v in ln.split())
    for ln in (res / "res_track.txt").read_text().splitlines()
    if ln.strip()
]
span = {L: (B, E) for L, B, E, P in rows}
parent = {L: P for L, B, E, P in rows}
children = {}
for L, _B, _E, P in rows:
    if P:
        children.setdefault(P, []).append(L)

masks = sorted(res.glob("mask*.tif"), key=lambda p: int(p.stem[4:]))


def frame_stats(path):
    t = int(path.stem[4:])
    m = tifffile.imread(path)
    n = int(m.max()) + 1
    cnt = np.zeros(n, np.int64)
    sz, sy, sx = (np.zeros(n) for _ in range(3))
    yy, xx = np.mgrid[0 : m.shape[1], 0 : m.shape[2]]
    yy, xx = yy.ravel().astype(float), xx.ravel().astype(float)
    for z in range(m.shape[0]):
        pl = m[z].ravel()
        if not pl.any():
            continue
        c = np.bincount(pl, minlength=n)
        cnt += c
        sz += c * z
        sy += np.bincount(pl, weights=yy, minlength=n)
        sx += np.bincount(pl, weights=xx, minlength=n)
    out = {}
    for L in np.flatnonzero(cnt[1:]) + 1:
        k = cnt[L]
        out[int(L)] = (int(k), [sz[L] / k, sy[L] / k, sx[L] / k])
    return t, out


with ThreadPoolExecutor(a.workers) as ex:
    stats = dict(ex.map(frame_stats, masks))

# Track id for every CTC label: merge single-child chains into the head segment.
tid = {}
for L, _B, _E, P in sorted(rows, key=lambda r: r[1]):
    if not a.no_merge and P and len(children.get(P, [])) == 1:
        tid[L] = tid[P]
    else:
        tid[L] = L

V3 = float(np.prod(spacing))
tracks = {}
missing = []
for L, B, E, _P in rows:
    T = tid[L]
    for t in range(B, E + 1):
        s = stats.get(t, {}).get(L)
        if s is None:
            missing.append((L, t))
            continue
        tracks.setdefault(T, []).append(
            dict(
                timepoint=t + a.t0,
                label_id=L,
                centroid=s[1],
                centroid_um=(np.asarray(s[1]) * spacing).tolist(),
                area=s[0],
                volume_um3=s[0] * V3,
                track_id=T,
                parent_id=None,
                children_ids=[],
            )
        )
for v in tracks.values():
    v.sort(key=lambda d: d["timepoint"])
# parent/children at divisions (and unmerged single-child links with --no-merge)
for P, ks in children.items():
    if not a.no_merge and len(ks) == 1:
        continue
    pt = tid[P]
    if pt not in tracks:
        continue
    tracks[pt][-1]["children_ids"] = sorted({tid[k] for k in ks})
    for k in ks:
        if tid[k] in tracks:
            tracks[tid[k]][0]["parent_id"] = pt

od = Path(a.out) / "stitched_with_metadata_S0"
od.mkdir(parents=True, exist_ok=True)
(od / "tracking_data.json").write_text(
    json.dumps(
        {
            "voxel_size_um": spacing.tolist(),
            "centroid_units": "voxels",
            "tracks": {str(k): v for k, v in sorted(tracks.items())},
        }
    )
)
single = [
    dict(parent=P, child=ks[0], parent_end=span[P][1] + a.t0, child_begin=span[ks[0]][0] + a.t0)
    for P, ks in children.items()
    if len(ks) == 1
]
(Path(a.out) / "ctc_links.json").write_text(
    json.dumps(
        dict(
            n_ctc_segments=len(rows),
            n_tracks=len(tracks),
            single_child_links=sorted(single, key=lambda d: d["child_begin"]),
            n_divisions=sum(1 for ks in children.values() if len(ks) >= 2),
            n_multi_child=[len(ks) for ks in children.values() if len(ks) > 2],
            missing_label_frames=missing[:50],
            n_missing=len(missing),
        ),
        indent=1,
    )
)
print(
    f"segments={len(rows)} tracks={len(tracks)} single_child_links={len(single)} "
    f"divisions={sum(1 for ks in children.values() if len(ks) >= 2)} missing={len(missing)}"
)
