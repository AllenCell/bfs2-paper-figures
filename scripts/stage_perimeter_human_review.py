"""Stage the completed perimeter review; never use automatic locations for mask error.

--round1/--round2/--crops point at a rescoring of the same human review on other masks
(scripts/rescore_perimeter_human_masks.py); annotations, CNR and locator metadata stay as reviewed.
The defaults are the rescoring the committed tables were staged from: the defadd9e6 masks
(reviews/perimeter-rescore-defadd9e6-2026-10-30) and their round-1 crops on the archive.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from membrane_review_data import ReviewTable

from bfs_figures.library.data_locations import archive_path, readable
from bfs_figures.library.perimeter_human import cell_summary, cnr_summary, paired_edges

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "reviews/perimeter-validation-2026-10-23"
DEST = ROOT / "data/perimeter_human_2026-10-23"
RESCORE = ROOT / "reviews/perimeter-rescore-defadd9e6-2026-10-30"
CROPS = archive_path(
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
    "regen_run_outputs/BFS_repro_main_20261027/republish_v5/s5_perimeter/v5_round1"
)
"""The rescored round-1 crops (D:\\BFS_repro_main_20261027\\republish_v5\\s5_perimeter)."""
ROUND2_ANNOTATIONS = ROOT / "reviews/perimeter-round2-validation-2026-10-23"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round1", type=Path, default=RESCORE / "round1", help="round 1 measurements + manifest"
    )
    parser.add_argument(
        "--round2", type=Path, default=RESCORE / "round2", help="round 2 scorer output"
    )
    parser.add_argument("--crops", type=Path, default=CROPS, help="round 1 crops (examples)")
    parser.add_argument("--out", type=Path, default=DEST, help="where the tables are written")
    args = parser.parse_args()
    dest = args.out
    # a crop folder given as its recorded D: path is read from its VAST copy
    scores1, scores2, crops = (
        p.resolve() for p in (args.round1, args.round2, readable(args.crops))
    )
    masks = pd.concat(
        [
            pd.read_csv(scores1 / "mask_measurements_with_coverage.csv").assign(review_round=1),
            pd.read_csv(scores2 / "mask_measurements_with_coverage.csv").assign(review_round=2),
        ],
        ignore_index=True,
    )
    orientation = pd.concat(
        [
            pd.read_csv(REVIEW / "cnr_orientation_diagnostic.csv"),
            pd.read_csv(scores2 / "cnr_orientation_diagnostic.csv"),
        ],
        ignore_index=True,
    )
    original_validation = pd.read_csv(REVIEW / "frozen_locator/measurements.csv")
    validation = pd.concat(
        [
            original_validation,
            pd.read_csv(scores2 / "human_metadata.csv"),
        ],
        ignore_index=True,
    )
    if not validation.case_id.is_unique:
        raise ValueError("Review rounds contain duplicate case IDs")
    pairs = paired_edges(masks, orientation, validation)
    cells = cell_summary(pairs)
    cnr_cells, cnr_stacks, cnr = cnr_summary(pairs)
    # Human note plus native-mask audit identifies a split cell, not a locator
    # error. Keep the full-data tables; the conditional boundary view excludes
    # this entire cell in BOTH models/inputs rather than only its large errors.
    flags_path = ROOT / "reviews/perimeter-validation-2026-10-23/cell_identity_review.csv"
    flags = pd.read_csv(flags_path)
    excluded = flags.loc[
        flags.boundary_panel_role.eq("fragmentation_reported_separately"), "plane_id"
    ]
    boundary_pairs = pairs[~pairs.plane_id.isin(excluded)]
    boundary_cells = cell_summary(boundary_pairs)
    _, _, boundary_cnr = cnr_summary(boundary_pairs)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("all_edges", masks),
        ("paired_edges", pairs),
        ("cells", cells),
        ("cnr_cells", cnr_cells),
        ("cnr_stacks", cnr_stacks),
        ("cnr_bins", cnr),
        ("boundary_cells", boundary_cells),
        ("boundary_cnr_bins", boundary_cnr),
    ]:
        data.to_csv(dest / f"{name}.csv", index=False)
    manifest = json.loads((scores1 / "manifest.json").read_text())
    table = ReviewTable(REVIEW / "ANNOTATE_PERIMETERS.csv", manifest["cases"], shared=True)
    candidates = original_validation.groupby(
        ["plane_id", "power", "depth_band"], as_index=False
    ).agg(
        depth=("cell_depth_um", "first"), located=("human_status", lambda x: x.eq("located").sum())
    )
    # Native examples span every power/depth stratum, chosen by depth, never by error.
    band_centre = dict(shallow=15, middle=45, deep=75, deepest=110)
    candidates["distance"] = abs(candidates.depth - candidates.depth_band.map(band_centre))
    selected = (
        candidates[candidates.located.ge(20)]
        .sort_values(["distance", "plane_id"])
        .groupby(["power", "depth_band"], sort=False)
        .head(1)
    )
    selected["band_order"] = selected.depth_band.map({k: i for i, k in enumerate(band_centre)})
    selected = selected.sort_values(["power", "band_order"])
    arrays, examples = {}, []
    for slot, row in enumerate(selected.itertuples()):
        ids = [i for i, c in enumerate(manifest["cases"]) if c["plane_id"] == row.plane_id]
        case = manifest["cases"][ids[0]]
        points = np.array(
            [
                table.local_point(i, "shared")
                for i in ids
                if table.rows[i]["shared_status"] == "located"
            ]
        )
        with np.load(crops / case["asset"]) as archive:
            z = round(case["centre_voxel"][0])
            yy, xx = np.nonzero(archive["reference"][z] == case["gt_label"])
            extent = np.vstack([np.c_[yy, xx], points[:, 1:]])
            lo = np.maximum(np.floor(extent.min(axis=0)).astype(int) - 12, 0)
            hi = np.minimum(
                np.ceil(extent.max(axis=0)).astype(int) + 13, archive["reference"].shape[1:]
            )
            sy, sx = slice(lo[0], hi[0]), slice(lo[1], hi[1])
            for key in ["raw", "restored"]:
                arrays[f"e{slot}_{key}"] = archive[key][z, sy, sx]
            for key in ["cpsam_raw", "cpsam_restored", "cpdino_raw", "cpdino_restored"]:
                arrays[f"e{slot}_{key}"] = archive[key][z, sy, sx] == case["selected_labels"][key]
        arrays[f"e{slot}_points"] = points[:, 1:] - lo
        examples.append(
            dict(
                slot=slot,
                plane_id=row.plane_id,
                stack=case["stack"],
                power=row.power,
                depth_band=row.depth_band,
                depth_um=row.depth,
                plane_depth_um=(z + case["origin_voxel"][0]) * case["spacing_um"][0],
                xy_um=min(case["spacing_um"][1:]),
                crop_yx_start=lo.tolist(),
                crop_yx_stop=hi.tolist(),
                native_z=z,
                asset=case["asset"],
                asset_sha256=hashlib.sha256((crops / case["asset"]).read_bytes()).hexdigest(),
            )
        )
    np.savez_compressed(dest / "examples.npz", **arrays)
    (dest / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    provenance = dict(
        sources={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                REVIEW / "ANNOTATE_PERIMETERS.csv",
                scores1 / "manifest.json",
                scores1 / "mask_measurements_with_coverage.csv",
                REVIEW / "cnr_orientation_diagnostic.csv",
                REVIEW / "frozen_locator/measurements.csv",
                ROUND2_ANNOTATIONS / "ANNOTATE_PERIMETERS.csv",
                ROUND2_ANNOTATIONS / "manifest.json.gz",
                scores2 / "mask_measurements_with_coverage.csv",
                scores2 / "cnr_orientation_diagnostic.csv",
                scores2 / "human_metadata.csv",
                scores2 / "receipt.json",
                flags_path,
            ]
        },
        guides=len(validation),
        located=int(validation.human_status.eq("located").sum()),
        cells=int(validation.loc[validation.human_status.eq("located"), "plane_id"].nunique()),
        stacks=int(validation["stack"].nunique()),
        rounds=masks.drop_duplicates("case_id")
        .groupby("review_round")
        .agg(guides=("case_id", "size"), located=("human_status", lambda x: x.eq("located").sum()))
        .reset_index()
        .to_dict("records"),
        human_status_counts=validation.human_status.value_counts().to_dict(),
        pair_counts=pairs.groupby(["power", "model"])
        .size()
        .rename("edges")
        .reset_index()
        .to_dict("records"),
        conditional_boundary_view=dict(
            excluded_cells=flags.to_dict("records"),
            cells=int(boundary_cells.plane_id.nunique()),
            rule=(
                "Human-flagged fragmented cell excluded as a whole from both models and inputs; "
                "full-data paired_edges/cells/cnr tables retained. This is conditional boundary "
                "placement, not overall segmentation quality."
            ),
        ),
        measurement=(
            "Absolute radial mask-to-human distance on same native XY plane; one shared human "
            "boundary for both inputs. Not shortest surface distance or subpixel resolution."
        ),
        missing=(
            "One target-label exit and origin inside target required; absent and multiple exits "
            "remain coverage failures, not zero errors. Pairing is per edge/model."
        ),
        cnr=(
            "Raw-image membrane band at human point, normal from adjacent HUMAN perimeter points. "
            "Native pixels: signal +/-0.20 um, tangent +/-0.65 um, flanks 0.65-1.30 um, "
            "flank-centered MAD noise. Not legacy cell-wide intrinsic CNR."
        ),
        cnr_missing=(
            "CNR plot uses positive unflagged bands with both adjacent human points. Other edges "
            "remain in depth and paired plots. Complete CSVs preserve exclusions."
        ),
        cnr_aggregation=(
            "Fixed CNR bins 0,0.5,1,2,4,8,inf. Average paired edges within cell/bin, then cells "
            "within stack/bin, then equal stack means. No fitted trend or significance test."
        ),
        independence=(
            "Development annotations on eight previously inspected stacks. Repeated edges are not "
            "independent cells or stacks. Automatic locator accuracy is separate."
        ),
        examples=(
            "Original review: one plane per power/depth stratum, nearest band centre "
            "among planes with >=20 "
            "located edges; selection does not use model error."
        ),
    )
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        cells.groupby(["power", "model"])
        .agg(cells=("plane_id", "size"), edges=("paired_edges", "sum"))
        .to_string()
    )


if __name__ == "__main__":
    main()
