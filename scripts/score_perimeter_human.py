"""Score shared human perimeters directly, without an automatic membrane locator."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from membrane_review_data import ReviewTable, point_fields
from perimeter_review import membrane_line_cnr
from score_perimeter_review import mask_crossing


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(manifest_path, csv_path, source, out):
    manifest = json.loads(
        gzip.decompress(manifest_path.read_bytes())
        if manifest_path.suffix == ".gz"
        else manifest_path.read_bytes()
    )
    before = sha(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    table = ReviewTable(csv_path, manifest["cases"], shared=True)
    grouped = {}
    for i, case in enumerate(manifest["cases"]):
        grouped.setdefault(case["plane_id"], []).append((i, case))
    masks, orientations, metadata, assets = [], [], [], {}
    for entries in grouped.values():
        entries.sort(key=lambda ic: ic[1]["angle_deg"])
        asset = source / entries[0][1]["asset"]
        fingerprint = sha(asset)
        if any(c["asset_sha256"] != fingerprint for _, c in entries):
            raise ValueError(f"Changed source crop: {asset}")
        assets[str(asset)] = fingerprint
        with np.load(asset) as archive:
            arrays = dict(archive)
        for j, (i, case) in enumerate(entries):
            row = table.rows[i]
            spacing = np.array(case["spacing_um"])
            centre = np.array(case["centre_voxel"])
            common = dict(
                case_id=case["case_id"],
                plane_id=case["plane_id"],
                stack=case["stack"],
                power=case["stack"].split("-")[1],
                depth_band=case["depth_band"],
                depth_um=case["cell_depth_um"],
                human_status=row["shared_status"],
                notes=row["notes"],
                angle_deg=case["angle_deg"],
            )
            metadata.append({**common, "native_xy_um": min(spacing[1:])})
            point = None
            if row["shared_status"] == "located":
                point = table.local_point(i, "shared")
                fields = point_fields(point, case)
                for axis in "zyx":
                    if not np.isclose(
                        fields[f"{axis}_um"], float(row[f"shared_{axis}_um"]), atol=1e-4
                    ):
                        raise ValueError(f"Coordinate mismatch: {case['case_id']}")
                if not np.isclose(point[0], centre[0]):
                    raise ValueError(f"Point outside selected XY plane: {case['case_id']}")
            for model in ["cpsam", "cpdino"]:
                for inp in ["raw", "restored"]:
                    key = f"{model}_{inp}"
                    label = case["selected_labels"][key]
                    owns = label > 0 and arrays[key][tuple(np.rint(centre).astype(int))] == label
                    crossing = dict(mask_status="not_located", signed_offset_um=np.nan)
                    if point is not None:
                        crossing = mask_crossing(arrays[key], label, centre, point, spacing)
                    status = crossing["mask_status"]
                    if point is not None and not owns:
                        status = "centre_not_in_target"
                    masks.append(
                        {
                            **common,
                            "model": model,
                            "input": inp,
                            **crossing,
                            "owns_centre": bool(owns),
                            "strict_mask_status": status,
                            "strict_offset_um": crossing["signed_offset_um"]
                            if status == "measured"
                            else np.nan,
                        }
                    )
            orientation = dict(
                case_id=case["case_id"],
                orientation_status="neighbors_unlocated",
                normal_cnr=np.nan,
                normal_cnr_status="unavailable",
            )
            prev_i, next_i = entries[(j - 1) % len(entries)][0], entries[(j + 1) % len(entries)][0]
            if all(table.rows[k]["shared_status"] == "located" for k in (prev_i, i, next_i)):
                tangent = (
                    table.local_point(next_i, "shared") - table.local_point(prev_i, "shared")
                ) * spacing
                normal = np.array([0, tangent[2], -tangent[1]])
                if np.linalg.norm(normal) > 1e-9:
                    normal /= np.linalg.norm(normal)
                    cnr = membrane_line_cnr(arrays["raw"], point, normal, spacing)
                    orientation.update(
                        orientation_status="human_chord_normal",
                        normal_cnr=cnr["membrane_line_cnr"],
                        normal_cnr_status=cnr["status"],
                    )
                else:
                    orientation["orientation_status"] = "degenerate_contour"
            orientations.append(orientation)
    out.mkdir(parents=True, exist_ok=True)
    for name, records in [
        ("mask_measurements_with_coverage", masks),
        ("cnr_orientation_diagnostic", orientations),
        ("human_metadata", metadata),
    ]:
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    assert sha(csv_path) == before
    receipt = dict(
        annotation_sha256=before,
        manifest_sha256=sha(manifest_path),
        assets=assets,
        guides=len(metadata),
        located=sum(r["human_status"] == "located" for r in metadata),
        implementation_sha256={
            n: sha(Path(__file__).with_name(n))
            for n in [
                "score_perimeter_human.py",
                "score_perimeter_review.py",
                "perimeter_review.py",
            ]
        },
        scope=(
            "Direct mask-to-human radial distances; no automatic locator or acceptance filtering."
        ),
    )
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Scored {len(metadata)} guides, {receipt['located']} located, {len(masks)} mask rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["manifest", "csv", "source", "out"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    score(args.manifest, args.csv, args.source, args.out)
