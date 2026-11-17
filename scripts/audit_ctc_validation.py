"""Verify a complete current-code CTC run against the previously scored settings."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


MISSING = object()  # a setting one run has and the other does not


def settings_difference(current, previous):
    """{key: (previous, current)} for every setting the two runs do not share."""
    return {
        key: (previous.get(key, MISSING), current.get(key, MISSING))
        for key in sorted(set(current) | set(previous))
        if current.get(key, MISSING) != previous.get(key, MISSING)
    }


def common_settings_change(differences):
    """The one settings change every sequence shares, or ValueError.

    A new BFS release changes its defaults for every sequence alike; a difference
    that varies between sequences is a per-sequence setting and is never accepted.
    """
    first = differences[0]
    if any(d != first for d in differences[1:]):
        raise ValueError("The settings change differs between sequences")
    return first


def settings_change_record(change):
    """The change as JSON-ready values, typed as in bfs_params.json; an absent side is omitted."""
    return {
        key: {
            side: value
            for side, value in (("previous", old), ("current", new))
            if value is not MISSING
        }
        for key, (old, new) in change.items()
    }


def audit(
    source,
    previous,
    code,
    previous_code,
    destination,
    scorer_python,
    accept_settings_change=False,
):
    commit = subprocess.check_output(
        ["git", "-C", str(code), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(
        ["git", "-C", str(code), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("BFS checkout is dirty")
    scores = pd.concat(
        [
            pd.read_csv(source / f"scores_{part}.csv", dtype={"sequence": str})
            for part in ("training", "dev", "heldout", "tric")
        ]
    )
    if (
        len(scores) != 38
        or scores.duplicated(["dataset", "sequence"]).any()
        or not scores.Valid.eq(1).all()
    ):
        raise ValueError("Require exactly 38 distinct, valid scored CTC sequences")
    rows, differences = [], []
    for item in scores.itertuples():
        rel = Path("bfs") / item.dataset / (item.sequence.zfill(2) + "_RES")
        current, old = source / rel, previous / rel
        params = [json.loads((p / "bfs_params.json").read_text()) for p in (current, old)]
        model_hashes = []
        for param, tree in zip(params, (code, previous_code), strict=True):
            model = param.pop("track_link_model")
            model_path = (
                tree / "bfs2/tracking/models/tracking_scorer.json"
                if model == "default"
                else Path(model)
            )
            model_hashes.append(digest(model_path))
            param.pop("track_intensity_image_folder", None)
        if model_hashes[0] != model_hashes[1]:
            raise ValueError(f"Model mismatch for {rel}")
        differences.append(settings_difference(params[0], params[1]))
        if differences[-1] and not accept_settings_change:
            raise ValueError(f"Settings mismatch for {rel}")
        configs = [json.loads((p / "run_config.json").read_text()) for p in (current, old)]
        for cfg in configs:
            cfg["bfs_params"].pop("track_link_model", None)
        if configs[0] != configs[1]:
            raise ValueError(f"Input/voxel-scale mismatch for {rel}")
        frames = sorted(current.glob("mask*.tif"))
        if len(frames) != len(list(old.glob("mask*.tif"))) or not frames:
            raise ValueError(f"Frame coverage mismatch for {rel}")
        rows.append(
            dict(
                dataset=item.dataset,
                sequence=item.sequence.zfill(2),
                frames=len(frames),
                settings_sha256=hashlib.sha256(
                    json.dumps(params[0], sort_keys=True).encode()
                ).hexdigest(),
                model_sha256=model_hashes[0],
                config_sha256=digest(current / "run_config.json"),
                lineage_sha256=digest(current / "res_track.txt"),
                lineage_matches_previous=digest(current / "res_track.txt")
                == digest(old / "res_track.txt"),
            )
        )
    change = common_settings_change(differences)
    scorer_version = subprocess.check_output(
        [
            scorer_python,
            "-c",
            "import importlib.metadata as m; print(m.version('py-ctcmetrics'))",
        ],
        text=True,
    ).strip()
    reuse = pd.read_csv(source / "score_reuse_audit.csv", dtype={"sequence": str})
    if len(reuse) != 38 or reuse.duplicated(["dataset", "sequence"]).any():
        raise ValueError("Every sequence requires an exact-reuse or fresh-scoring receipt")
    if set(zip(reuse.dataset, reuse.sequence, strict=True)) != set(
        zip(scores.dataset, scores.sequence, strict=True)
    ):
        raise ValueError("Scored sequence keys differ from the reuse audit")
    # every check has passed: only now is anything in the destination written
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination / "sequence_validation.csv", index=False)
    changes_path = destination / "settings_changes.json"
    if change:
        record = settings_change_record(change)
        changes_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    else:
        changes_path.unlink(missing_ok=True)
    receipt = dict(
        score_modes=reuse.groupby("mode").size().to_dict(),
        score_reuse_audit_sha256=digest(source / "score_reuse_audit.csv"),
        py_ctcmetrics_version=scorer_version,
        bfs_commit=commit,
        completed_sequences=len(rows),
        success=True,
        settings_match_previous=not change,
        source=str(source),
        previous=str(previous),
        device="CPU",
        segmentation_rerun=False,
        reused=(
            "Existing ST/TRA detections, images and leave-one-dataset-out division models; "
            "archived HOCT scores retained."
        ),
        harness_sha256=digest(code / "scripts/benchmark_ctc_tracking.py"),
        sequence_validation_sha256=digest(destination / "sequence_validation.csv"),
        source_scores={p.name: digest(p) for p in sorted(source.glob("scores_*.csv"))},
        checks=(
            "38 valid py-ctcmetrics evaluations; "
            + (
                f"the same {len(change)}-setting change in every sequence (settings_changes.json), "
                "otherwise identical settings"
                if change
                else "identical settings"
            )
            + " excluding image folder and hash-equivalent model paths; identical input "
            "source/voxel scale and frame coverage."
        ),
    )
    if change:
        receipt["settings_change"] = dict(
            accepted=True,
            settings=len(change),
            settings_changes_sha256=digest(changes_path),
        )
    (destination / "validation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "code", "previous-code", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scorer-python", default=sys.executable)
    parser.add_argument(
        "--accept-settings-change",
        action="store_true",
        help="accept a settings change shared by every sequence (a new BFS release's "
        "defaults) and record it in settings_changes.json",
    )
    args = parser.parse_args()
    audit(
        args.source,
        args.previous,
        args.code,
        args.previous_code,
        args.destination,
        args.scorer_python,
        args.accept_settings_change,
    )
