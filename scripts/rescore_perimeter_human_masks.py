"""Rescore the human perimeter review on regenerated copies of the same masks.

Only the masks change. Every plane keeps its crop box, radial guides, human points and raw and
restored images. The reference and the four predictions are cut from the new volumes at the
original box. The reference cell becomes the new label that best matches the original one (mutual
best match, IoU >= 0.5), and each prediction's target is that cell's best-overlap prediction in the
boundary-alignment table under restored-image scoring: the rule the original targets follow (all
224 reproduce from the table they were drawn from). Scoring is score_perimeter_human.score.

Round 1 keeps its published table layout: the mask-dependent columns of
mask_measurements_with_coverage.csv are replaced by the rescored ones and the image-only columns
stay; the scorer's own export is kept in scoring/.

usage (from the figures checkout):
  uv run python scripts/rescore_perimeter_human_masks.py --round 1 \
    --scores data/figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv \
    --table data/boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz \
    [--crops <archived crop folder>] --out <review folder>
The masks the tables name (workstation paths) are read from their VAST archive copies. The rebuilt
crops are written under --out (``<out>/crops/``), never into --crops. --crops names an earlier
rescoring's crop folder, read only: a rebuilt crop whose arrays equal the one there is written as
that file's bytes, so its recorded sha256 is unchanged, and the manifest records --crops as the
crop location. With --scores and --table taken from the published commit, --check asserts that
every crop array, target label and mask measurement equals the published one.
"""

import argparse
import ast
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from score_perimeter_human import score

from bfs_figures.library.data_locations import archive_path, readable, workstation_path
from bfs_figures.workflows.production.boundary_alignment import best_matches

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["cpsam_raw", "cpsam_restored", "cpdino_raw", "cpdino_restored"]
ROUNDS = {
    1: dict(
        review=ROOT / "reviews/perimeter-validation-2026-10-23",
        manifest="manifest.json",
        source=archive_path(
            "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
            "annotations/BFS_membrane_perimeter_review_20261023"
        ),
        measured=ROOT
        / "reviews/perimeter-validation-2026-10-23/mask_measurements_with_coverage.csv",
    ),
    2: dict(
        review=ROOT / "reviews/perimeter-round2-validation-2026-10-23",
        manifest="manifest.json.gz",
        source=archive_path(
            "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
            "annotations/BFS_membrane_perimeter_round2_20261023"
        ),
        measured=ROOT
        / "reviews/perimeter-round2-human-2026-10-23/mask_measurements_with_coverage.csv",
    ),
}
MASK_COLUMNS = [
    "mask_status",
    "signed_offset_um",
    "crossing_count",
    "owns_centre",
    "strict_mask_status",
    "strict_offset_um",
]
EDGE = ["case_id", "model", "input"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def reference_of(case):
    paths = case["source_paths"]
    return (ast.literal_eval(paths) if isinstance(paths, str) else paths)["reference"]


def same_columns(a, b, columns):
    """Statuses equal exactly; offsets to 1e-12 um (round 1 was exported by an earlier scorer
    revision whose last bit differs on 6 of 2,304 rows). Returns the largest offset deviation."""
    worst = 0.0
    for column in columns:
        x, y = a[column], b[column]
        if x.dtype.kind == "f":
            if not np.allclose(x, y, rtol=0, atol=1e-12, equal_nan=True):
                raise AssertionError(f"{column} differs from the published measurements")
            worst = max(worst, float(np.nanmax(np.abs(x.to_numpy() - y.to_numpy()), initial=0)))
        elif not np.array_equal(x.astype(str).to_numpy(), y.astype(str).to_numpy()):
            raise AssertionError(f"{column} differs from the published measurements")
    return worst


def same_arrays(path, arrays):
    """True when the npz at ``path`` holds exactly ``arrays`` (names, dtypes, values)."""
    if not path.is_file():
        return False
    with np.load(path) as saved:
        return set(saved.files) == set(arrays) and all(
            saved[k].dtype == v.dtype and np.array_equal(saved[k], v) for k, v in arrays.items()
        )


def rebuild(cfg, scores, table, out, check, archived=None):
    """The rescored manifest; crops are written under ``out`` (bytes of ``archived`` reused)."""
    manifest = load(cfg["review"] / cfg["manifest"])
    planes = {}
    for case in manifest["cases"]:
        planes.setdefault(case["plane_id"], case)
    prediction = {(r.stack, f"{r.model}_{r.input}"): r.prediction_path for r in scores.itertuples()}
    reference = dict(zip(scores["stack"], scores.reference_path, strict=True))
    best = {
        (r.stack, int(r.gt_label), f"{r.model}_{r.input}"): int(r.best_prediction_id)
        for r in table.itertuples()
    }
    (out / "crops").mkdir(parents=True, exist_ok=True)
    rebuilt = {}
    for stack in sorted({c["stack"] for c in planes.values()}):
        old_ref = {reference_of(c) for c in planes.values() if c["stack"] == stack}
        assert len(old_ref) == 1, (stack, old_ref)
        old_ref, new_ref = old_ref.pop(), reference[stack]
        identity = Path(old_ref) == Path(new_ref)
        forward = back = None
        if not identity:
            forward = best_matches(old_ref, new_ref).set_index("gt_label")
            back = best_matches(new_ref, old_ref).set_index("gt_label")
        volumes = {"reference": tifffile.imread(readable(new_ref))}
        volumes.update({k: tifffile.imread(readable(prediction[(stack, k)])) for k in KEYS})
        for plane, case in planes.items():
            if case["stack"] != stack:
                continue
            old_gt = int(case["gt_label"])
            new_gt, iou = old_gt, 1.0
            if forward is not None and back is not None:
                new_gt = int(forward.at[old_gt, "best_prediction_id"])
                iou = float(forward.at[old_gt, "best_iou"])
                mutual = new_gt > 0 and int(back.at[new_gt, "best_prediction_id"]) == old_gt
                if not mutual or iou < 0.5:
                    raise ValueError(
                        f"{plane}: no mutual match for reference {old_gt} (IoU {iou:.3f})"
                    )
            box = tuple(
                slice(o, o + n) for o, n in zip(case["origin_voxel"], case["shape"], strict=True)
            )
            with np.load(cfg["source"] / case["asset"]) as archive:
                old = {k: archive[k] for k in archive.files}
            arrays = {"raw": old["raw"], "restored": old["restored"]}
            arrays.update({k: v[box] for k, v in volumes.items()})
            assert set(arrays) == set(old), (plane, sorted(old))
            assert all(a.shape == tuple(case["shape"]) for a in arrays.values()), plane
            labels = {k: best[(stack, new_gt, k)] for k in KEYS}
            if check:
                assert all(np.array_equal(arrays[k], old[k]) for k in old), plane
                assert labels == case["selected_labels"], (plane, labels)
            asset = out / case["asset"]
            previous = archived / case["asset"] if archived is not None else None
            if previous is not None and same_arrays(previous, arrays):
                shutil.copyfile(previous, asset)  # npz bytes carry a timestamp; keep the archived
            else:
                np.savez_compressed(asset, **arrays)
            rebuilt[plane] = dict(
                asset_sha256=sha(asset),
                gt_label=new_gt,
                selected_labels=labels,
                rescored_from=dict(
                    asset_sha256=case["asset_sha256"],
                    gt_label=old_gt,
                    selected_labels=case["selected_labels"],
                    reference_iou=round(iou, 4),
                ),
            )
        print(stack, "planes", sum(c["stack"] == stack for c in planes.values()), flush=True)
    cases = [{**c, **rebuilt[c["plane_id"]]} for c in manifest["cases"]]
    return {**manifest, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=sorted(ROUNDS), required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument(
        "--crops", type=Path, help="an earlier rescoring's crops (read only; see the docstring)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = ROUNDS[args.round]
    scores = pd.read_csv(args.scores)
    scores = scores[scores.model.isin(["cpsam", "cpdino"]) & scores.input.isin(["raw", "restored"])]
    assert not scores.duplicated(subset=["stack", "model", "input"]).any()
    table = pd.read_csv(args.table, low_memory=False)
    table = table[table.scoring.eq("restored_image")]
    args.out.mkdir(parents=True, exist_ok=True)
    crops = readable(args.crops) if args.crops else None  # a recorded D: folder: its VAST copy
    manifest = rebuild(cfg, scores, table, args.out, args.check, crops)
    manifest["rescore"] = dict(
        scores=str(args.scores),
        scores_sha256=sha(args.scores),
        table=str(args.table),
        table_sha256=sha(args.table),
        crops=workstation_path(crops) if crops else str(args.out),
        script_sha256=sha(Path(__file__)),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    csv = Path(cfg["review"]) / "ANNOTATE_PERIMETERS.csv"
    scoring = args.out / "scoring" if args.round == 1 else args.out
    score(args.out / "manifest.json", csv, args.out, scoring)
    if crops is not None and all(
        (crops / c["asset"]).is_file() and sha(crops / c["asset"]) == c["asset_sha256"]
        for c in manifest["cases"]
    ):
        # Every crop is the archived file byte for byte: name it where it is kept, not the
        # scratch copy the scorer read, as the receipt of the original rescore did.
        receipt_path = scoring / "receipt.json"
        receipt = json.loads(receipt_path.read_text())
        recorded = workstation_path(crops)
        receipt["assets"] = {
            recorded + "/" + Path(k).relative_to(args.out).as_posix(): v
            for k, v in receipt["assets"].items()
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    published = pd.read_csv(cfg["measured"])
    rescored = pd.read_csv(scoring / "mask_measurements_with_coverage.csv")
    if args.round == 1:
        merged = (
            published.drop(columns=MASK_COLUMNS)
            .merge(rescored[[*EDGE, *MASK_COLUMNS]], on=EDGE, how="left", validate="one_to_one")
            .reindex(columns=published.columns)
        )
        assert len(merged) == len(published) and merged.strict_mask_status.notna().all()
        merged.to_csv(args.out / "mask_measurements_with_coverage.csv", index=False)
        rescored = merged
    if args.check:
        key = published[EDGE].merge(rescored, on=EDGE, how="left", validate="one_to_one")
        worst = same_columns(published, key, MASK_COLUMNS)
        print(
            "check: crops and target labels equal the published ones; mask statuses equal, "
            f"offsets within {worst:.1e} um"
        )
    changed = (
        published.set_index(EDGE)
        .strict_offset_um.astype(str)
        .ne(rescored.set_index(EDGE).strict_offset_um.astype(str))
        .sum()
    )
    print(f"round {args.round}: {len(published)} edge rows, {changed} with a changed strict offset")


if __name__ == "__main__":
    main()
