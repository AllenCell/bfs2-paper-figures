"""Score a full rerun against Figure 5's unchanged annotations and exclusions."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from bfs_figures.library.lattice_tracking import derive_census
from bfs_figures.library.tracking_fix_comparison import (
    daughter_audit,
    score_events,
    transfer_exclusions,
)


def compare(candidate_json: Path, output: Path, label: str, baseline_metrics: Path | None) -> dict:
    """Write the comparison tables and receipt for one rerun into ``output``; return the receipt."""
    root = Path(__file__).resolve().parents[1]
    base = root / "data/lattice_tracking_2026-10-06/review_update_2026-10-21"
    old = json.loads(gzip.decompress((base / "rerun_tracking_data.json.gz").read_bytes()))
    new = json.loads(candidate_json.read_text())
    exclusions = pd.read_csv(base / "comparison_exclusions.csv", keep_default_na=False).query(
        "tracker == 'BFS rerun'"
    )
    filtered, audit, mapping = transfer_exclusions(old, new, exclusions)
    output.mkdir(parents=True, exist_ok=True)
    (output / "candidate_tracking_data.json.gz").write_bytes(
        gzip.compress(candidate_json.read_bytes(), mtime=0)
    )
    audit.to_csv(output / "exclusion_transfer.csv", index=False)
    mapping.to_csv(output / "track_correspondence.csv", index=False)
    links, link_result = daughter_audit(new)
    links.to_csv(output / "daughter_link_audit.csv", index=False)
    terminal_rows = []
    for tid, records in new["tracks"].items():
        for record in records:
            if record.get("terminal_merge"):
                terminal_rows.append(dict(track_id=int(tid), **record["terminal_merge"]))
    pd.DataFrame(terminal_rows).to_csv(output / "terminal_merge_candidates.csv", index=False)
    receipt = dict(
        candidate_sha256=hashlib.sha256(candidate_json.read_bytes()).hexdigest(),
        unchanged_reference_files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                base / "annotations.csv",
                base / "comparison_exclusions.csv",
                base / "corrected_reference_windows.csv",
            ]
        },
        **link_result,
    )
    metrics, matches = score_events(filtered, pd.read_csv(base / "corrected_reference_windows.csv"))
    metrics["tracker"] = label
    unreviewed = []
    for value in metrics["unreviewed_prediction_parents"].split():
        records = new["tracks"][value]
        children = sorted({int(c) for r in records for c in (r.get("children_ids") or [])})
        unreviewed.append(
            dict(
                parent_track_id=int(value),
                daughter_track_ids=" ".join(map(str, children)),
                parent_last_timepoint=max(r["timepoint"] for r in records),
                verdict="",
                annotation_class="",
                notes="Not covered by unchanged review windows",
            )
        )
    pd.DataFrame(
        unreviewed,
        columns=[
            "parent_track_id",
            "daughter_track_ids",
            "parent_last_timepoint",
            "verdict",
            "annotation_class",
            "notes",
        ],
    ).to_csv(output / "unreviewed_new_divisions.csv", index=False)
    pd.concat(
        [
            pd.read_csv(baseline_metrics or base / "comparison_metrics.csv"),
            pd.DataFrame([metrics]),
        ],
        ignore_index=True,
    ).to_csv(output / "comparison_metrics.csv", index=False)
    matches.to_csv(output / "candidate_event_matches.csv", index=False)
    census, account = derive_census(filtered, (), 5)
    census.to_csv(output / "candidate_census.csv", index=False)
    account.to_csv(output / "candidate_accounting.csv", index=False)
    receipt.update(
        raw_track_ids=len(new["tracks"]),
        retained_track_ids=len(filtered["tracks"]),
        first_cells=int(census.tracked_cells.iloc[0]),
        last_cells=int(census.tracked_cells.iloc[-1]),
        excluded_observations=int(audit.applied.sum()),
        excluded_observations_absent=int(audit.mapping_status.eq("absent").sum()),
        exclusions_requiring_geometry_review=int(audit.mapping_status.eq("changed_geometry").sum()),
        unreviewed_prediction_parents=metrics["unreviewed_prediction_parents"],
    )
    (output / "comparison_receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="BFS merge fix")
    parser.add_argument("--baseline-metrics", type=Path)
    args = parser.parse_args()
    receipt = compare(args.candidate_json, args.output, args.label, args.baseline_metrics)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
