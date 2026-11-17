"""Export per-edge native membrane CNR and mask crossings; annotations remain read-only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from membrane_review_data import ReviewTable, load_manifest
from perimeter_review import membrane_line_cnr
from scipy.ndimage import map_coordinates


def mask_crossing(mask, label, centre, point, spacing):
    # Compare along the actual human ray, without snapping the human point to a voxel.
    delta = (point - centre) * spacing
    radius = np.linalg.norm(delta)
    if radius <= 0:
        return dict(mask_status="invalid_ray", signed_offset_um=float("nan"))
    direction = delta / radius
    maximum = min(
        ((mask.shape[i] - 1 - centre[i]) if d > 0 else -centre[i]) * spacing[i] / d
        for i, d in enumerate(direction)
        if abs(d) > 1e-9
    )
    step = min(spacing[1:]) / 4
    distance = np.arange(0, maximum, step)
    coords = centre[:, None] + direction[:, None] * distance / spacing[:, None]
    values = map_coordinates(mask, coords, order=0) == label
    exits = np.flatnonzero(values[:-1] & ~values[1:])
    status = (
        "measured" if len(exits) == 1 else ("multiple_exits" if len(exits) > 1 else "no_crossing")
    )
    return dict(
        mask_status=status,
        signed_offset_um=float(distance[exits[0]] + step / 2 - radius)
        if len(exits) == 1
        else float("nan"),
        crossing_count=len(exits),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.csv.exists():
        raise FileNotFoundError(args.csv)
    manifest = load_manifest(args.manifest)
    before = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    table = ReviewTable(args.csv, manifest["cases"], shared=True)
    rows = []
    loaded = None
    for index, (case, row) in enumerate(zip(manifest["cases"], table.rows, strict=True)):
        # Every edge/model appears, including unreviewed and rejected edges.
        record = dict(
            case_id=case["case_id"],
            plane_id=case["plane_id"],
            stack=case["stack"],
            depth_um=case["cell_depth_um"],
            angle_deg=case["angle_deg"],
            human_status=row["shared_status"],
            notes=row["notes"],
        )
        measurements = dict(status="not_located", membrane_line_cnr=float("nan"))
        point = None
        if row["shared_status"] == "located":
            asset = args.manifest.parent / case["asset"]
            if loaded != asset:
                with np.load(asset) as archive:
                    arrays = dict(archive)
                loaded = asset
            point = table.local_point(index, "shared")
            centre = np.array(case["centre_voxel"])
            spacing = np.array(case["spacing_um"])
            direction = (point - centre) * spacing
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction /= norm
                measurements = membrane_line_cnr(arrays["raw"], point, direction, spacing)
            else:
                measurements = dict(status="invalid_ray", membrane_line_cnr=float("nan"))
        for model in ["cpsam", "cpdino"]:
            for inp in ["raw", "restored"]:
                key = f"{model}_{inp}"
                crossing = dict(mask_status="not_located", signed_offset_um=float("nan"))
                if point is not None:
                    crossing = mask_crossing(
                        arrays[key], case["selected_labels"][key], centre, point, spacing
                    )
                rows.append({**record, **measurements, "model": model, "input": inp, **crossing})
    args.out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "perimeter_measurements.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    assert hashlib.sha256(args.csv.read_bytes()).hexdigest() == before
    receipt = dict(
        annotation_sha256=before,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        implementation_sha256={
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("perimeter_review.py", "score_perimeter_review.py")
        },
        case_count=len(table.rows),
        model_rows=len(rows),
        status_counts={
            s: sum(r["shared_status"] == s for r in table.rows)
            for s in ["located", "ambiguous", "no_visible_boundary", "unreviewed"]
        },
        meaning="Radial offsets are not normal surface distances. Development review.",
        inference="Cluster comparisons by cell and stack. Guides are not independent cells.",
    )
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
