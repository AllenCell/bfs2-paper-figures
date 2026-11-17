"""Freeze read-only CPU tracking run receipts and generated-frame geometry.

Writes points.csv (committed) into --out; the source audit and the receipt copies it read
are not committed and go to --audit, under results/ by default.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bfs_figures.library.data_locations import archive_path, workstation_path

ROOT = archive_path(
    "Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/WSL_home/ooctrack_dev"
)
REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "data/tracking_ooc_2026-10-22"
AUDIT = REPO / "results/tracking_ooc_2026-10-22"


def main(root: Path = ROOT, dest: Path = DEST, audit: Path = AUDIT) -> pd.DataFrame:
    """Write ``dest``/points.csv, and ``audit``'s source_audit.json and receipt copies."""
    dest.mkdir(parents=True, exist_ok=True)
    audit.mkdir(parents=True, exist_ok=True)
    sources = []

    def read(path):
        raw = path.read_bytes()
        sources.append({"path": workstation_path(path), "sha256": hashlib.sha256(raw).hexdigest()})
        value = json.loads(raw)
        (audit / (path.parent.name + "_" + path.name)).write_bytes(raw)
        return value

    geometry = read(root / "ladder/z3/tiles.json")
    base_shape = np.array(geometry["big_shape"]) // 3
    rows = []
    for folder in sorted((root / "ladder_runs").iterdir()):
        name = folder.name
        if "preband" in name or not (folder / "runtime.json").exists():
            continue
        run = read(folder / "runtime.json")
        receipts = sorted((folder / "app/performance_reports/provenance_run").glob("*.json"))
        assert len(receipts) == 1, (folder, receipts)
        receipt = read(receipts[0])
        assert receipt["success"] and not receipt["git_dirty"]
        if name.startswith("zoom"):
            zoom = int(name.split("_")[0][4:])
            shape = base_shape * zoom
            frames = geometry["frames"]
            available = root / f"ladder/z{zoom}/tiles.json"
            if available.exists():
                explicit = read(available)
                assert explicit["big_shape"] == list(shape)
            per_frame = float(np.prod(shape, dtype=np.float64) / 1e9)
            counts = [f["objects_big"] for f in frames]
            series = "fixed_objects"
        else:
            big = read(root / "big155/tiles.json")
            one = "x1" in name
            per_frame = (
                float(np.prod(big["tile_shape"]) / 1e9) if one else big["frames"][0]["gvox_big"]
            )
            counts = [f["objects_tile" if one else "objects_big"] for f in big["frames"]]
            series = "capacity"
        assert run["frames"] == len(counts)
        assert abs(receipt["duration_seconds"] - run["track_s"]) < 2
        rows.append(
            dict(
                arm=name,
                series=series,
                backend="OOC" if name.endswith("_ooc") else "In RAM",
                frames=run["frames"],
                gvox_frame=per_frame,
                objects_min=min(counts),
                objects_max=max(counts),
                wall_s=run["track_s"],
                export_s=run["ctc_s"],
                rss_gib=run["peak_rss_gb"],
                tracks=run["tracks"],
                tracks_per_tile=run["per_tile"]["tracks"],
                parent_links_per_tile=run["per_tile"]["parent_links"],
                code_sha=receipt["git_commit"],
                completed_at=receipt["completed_at"],
            )
        )
    points = pd.DataFrame(rows)
    points.to_csv(dest / "points.csv", index=False)
    (audit / "source_audit.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                protocol=(
                    "Masks-only CPU, four threads. Tracking time excludes separately "
                    "recorded CTC export."
                ),
                geometry=(
                    "Missing zoom metadata reconstructed from z3 shape / 3 * zoom, "
                    "per zoom_ladder.sh and tile_series.py; existing z3/z4/z8 metadata checked."
                ),
                memory="peak_rss_gb in ooc_run.py uses ru_maxrss / 2**20: GiB, not decimal GB.",
                exclusions=(
                    "preband development runs excluded; no failed or pending run "
                    "represented as complete."
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    args = parser.parse_args()
    print(main(dest=args.out, audit=args.audit).to_string(index=False))
