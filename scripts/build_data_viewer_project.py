"""Lay the released Figure 5 BFS tracks out as the BFS2 project the Data Viewer opens.

Figure S12 shows BFS2's Data Viewer on released data. The viewer
(``bfs2.ui.dashboard.launch``) opens a project folder and reads, through
``bfs2.analytics.track_data.discover_sources`` and ``bfs2.analytics.lineage``::

    configs/processing_parameters.csv                      frame_interval_min, voxel sizes
    features/features.csv                                  one row per object and timepoint
    tracked/<chain>_tracked/<scene>/tracking_data.json     the tracker's own output
    tracked/<chain>_tracked/<scene>/object_id_to_track_id.csv
    tracked/<chain>_tracked/<scene>/tracking_statistics.csv

The acquisition, the masks and the feature table of the Figure 5 run are not in this
repository; the tracker's ``tracking_data.json`` is
(``data/lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz``,
BFS 2.41.0 at 1f79d49aa, checked against ``comparison_receipt.json``). Each of its records
carries the object's voxel count, volume in µm³, centroid and frame-to-frame motion, so
this script writes those values, unchanged, into the tables the viewer reads:

* ``tracking_data.json`` is the released file, decompressed byte for byte.
* ``object_id_to_track_id.csv`` has the columns and order of BFS2's
  ``NucleusTracker.object_id_lut_dataframe`` (scene_id, timepoint, object_id, track_id,
  parent_id).
* ``features.csv`` uses the names BFS2's feature stage gives the same quantities, which is
  how the viewer recognises a volume and a position: ``gpu_voxels`` (record ``area``),
  ``gpu_volume_um3_C1`` (record ``volume_um3``) and ``gpu_centroid_{z,y,x}_um`` (record
  ``centroid`` in voxels times the voxel size in ``acquisition_params.json``). No value is
  computed by BFS2's feature stage here, and no intensity or texture feature is present.
* ``tracking_statistics.csv`` holds only the columns of BFS2's file that the record itself
  carries (``area``, ``trajectory_x/y/z``, ``distance_traveled`` and the parent object).
* ``processing_parameters.csv`` holds ``frame_interval_min``, ``voxel_xy_um`` and
  ``voxel_z_um`` from the released ``acquisition_params.json``.

Nothing is filtered: the project has every track the tracker wrote (374), including the
20 bead and debris tracks that Figure 5 removes after review.

    uv run python scripts/build_data_viewer_project.py <scratch>/project

The folder must be outside this repository; ``project_receipt.json`` in it lists each
file written with its SHA-256, and ``scripts/capture_data_viewer.py`` copies that list
into the capture's receipt.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from bfs_figures.settings.panels import repo_root

DATASET = "data/lattice_tracking_2026-10-06"
TRACKING = f"{DATASET}/rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz"
RECEIPT = f"{DATASET}/rejoin_fix_full_2026-10-22/comparison_receipt.json"
PARAMETERS = f"{DATASET}/acquisition_params.json"
SCENE = "stitched_with_metadata_S0"
CHANNEL = "C1"
CHAIN = "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked"
FEATURE_COLUMNS = {
    "gpu_voxels": "area",
    f"gpu_volume_um3_{CHANNEL}": "volume_um3",
    "gpu_centroid_z_um": "centroid[0] * voxel_z_um",
    "gpu_centroid_y_um": "centroid[1] * voxel_xy_um",
    "gpu_centroid_x_um": "centroid[2] * voxel_xy_um",
}
"""features.csv column -> the tracking record field it is copied from."""
STATISTICS_COLUMNS = (
    "area",
    "trajectory_x",
    "trajectory_y",
    "trajectory_z",
    "distance_traveled",
    "parent_object_number",
    "parent_image_number",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def released_tracking() -> tuple[bytes, dict]:
    """The released tracking JSON, refused unless it is the file Figure 5 verified."""
    root = repo_root()
    raw = gzip.decompress((root / TRACKING).read_bytes())
    expected = json.loads((root / RECEIPT).read_text(encoding="utf-8"))["candidate_sha256"]
    if sha256(raw) != expected:
        raise ValueError(f"{TRACKING} is not the archive recorded in {RECEIPT}")
    return raw, json.loads(raw)


def tables(tracking: dict, voxel_xy_um: float, voxel_z_um: float) -> dict[str, pd.DataFrame]:
    """The three per-object tables, one row per record, sorted as BFS2 writes them."""
    features, lookup, statistics = [], [], []
    for key, records in tracking["tracks"].items():
        for record in records:
            keys = {"timepoint": int(record["timepoint"]), "object_id": int(record["object_id"])}
            z, y, x = record["centroid"]
            features.append(
                {
                    "scene_id": SCENE,
                    **keys,
                    "gpu_voxels": int(record["area"]),
                    f"gpu_volume_um3_{CHANNEL}": float(record["volume_um3"]),
                    "gpu_centroid_z_um": round(z * voxel_z_um, 3),
                    "gpu_centroid_y_um": round(y * voxel_xy_um, 3),
                    "gpu_centroid_x_um": round(x * voxel_xy_um, 3),
                }
            )
            lookup.append(
                {
                    "scene_id": SCENE,
                    **keys,
                    "track_id": int(key),
                    "parent_id": record["parent_id"],
                }
            )
            statistics.append(
                {
                    "position": f"{SCENE}_{CHANNEL}",
                    **keys,
                    "track_id": int(key),
                    **{column: record[column] for column in STATISTICS_COLUMNS},
                    "units": "um",
                }
            )
    order = ["timepoint", "object_id"]
    integers = {"parent_object_number": "Int64", "parent_image_number": "Int64"}
    return {
        "features": pd.DataFrame(features).sort_values(order),
        "lookup": pd.DataFrame(lookup).sort_values(order).astype({"parent_id": "Int64"}),
        "statistics": pd.DataFrame(statistics).sort_values(order).astype(integers),
    }


def build(out: Path) -> dict:
    """Write the project under ``out`` and return its receipt."""
    root = repo_root()
    out = out.resolve()
    if out == root or root in out.parents:
        raise SystemExit("Write the viewer project outside the repository; it is scratch.")
    raw, tracking = released_tracking()
    parameters = json.loads((root / PARAMETERS).read_text(encoding="utf-8"))
    voxel_xy_um, voxel_z_um = float(parameters["voxel_xy_um"]), float(parameters["voxel_z_um"])
    built = tables(tracking, voxel_xy_um, voxel_z_um)
    if built["features"].duplicated(["timepoint", "object_id"]).any():
        raise ValueError("A (timepoint, object_id) pair repeats; the viewer's join would fan out")
    tracked = out / "tracked" / CHAIN / SCENE
    for folder in (tracked, out / "features", out / "configs"):
        folder.mkdir(parents=True, exist_ok=True)
    (tracked / "tracking_data.json").write_bytes(raw)
    built["lookup"].to_csv(tracked / "object_id_to_track_id.csv", index=False)
    built["statistics"].to_csv(tracked / "tracking_statistics.csv", index=False)
    built["features"].to_csv(out / "features" / "features.csv", index=False)
    # BFS2's parameter file: Parameter, Value, Stage, Description (bfs2/config/params_io.py)
    settings = pd.DataFrame(
        {
            "Parameter": ["voxel_xy_um", "frame_interval_min", "voxel_z_um"],
            "Value": [voxel_xy_um, parameters["frame_interval_min"], voxel_z_um],
            "Stage": "metadata",
            "Description": [
                "XY pixel size in micrometers",
                "Minutes per frame",
                "Z step size in micrometers",
            ],
        }
    )
    settings.to_csv(out / "configs" / "processing_parameters.csv", index=False)
    written = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "project_receipt.json")
    children = {
        int(child)
        for records in tracking["tracks"].values()
        for record in records
        for child in record["children_ids"]
    }
    parents = [
        key
        for key, records in tracking["tracks"].items()
        if len({int(c) for r in records for c in r["children_ids"]}) == 2
    ]
    receipt = {
        "source": {
            "path": TRACKING,
            "sha256_gz": sha256((root / TRACKING).read_bytes()),
            "sha256_json": sha256(raw),
            "verified_against": RECEIPT,
            "parameters": PARAMETERS,
        },
        "scene": SCENE,
        "feature_columns": FEATURE_COLUMNS,
        "tracking_statistics_columns": list(STATISTICS_COLUMNS),
        "counts": {
            "objects": len(built["features"]),
            "tracks": len(tracking["tracks"]),
            "timepoints": int(built["features"].timepoint.nunique()),
            "first_timepoint": int(built["features"].timepoint.min()),
            "last_timepoint": int(built["features"].timepoint.max()),
            "two_daughter_divisions": len(parents),
            "tracks_with_a_parent": len(children),
            "frame_interval_min": float(parameters["frame_interval_min"]),
        },
        "files": {
            p.relative_to(out).as_posix(): {
                "sha256": sha256(p.read_bytes()),
                "bytes": p.stat().st_size,
            }
            for p in written
        },
    }
    (out / "project_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="project folder to write, outside the repository")
    receipt = build(parser.parse_args().out)
    print(json.dumps(receipt["counts"], indent=1))


if __name__ == "__main__":
    main()
