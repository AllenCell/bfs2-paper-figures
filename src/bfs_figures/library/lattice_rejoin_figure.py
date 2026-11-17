"""Recompute the restored Figure 5 layout from the verified full tracking rerun."""

import gzip
import hashlib
import json
from math import dist

import pandas as pd

from bfs_figures.library.lattice_rerun_review import read_table
from bfs_figures.library.lattice_tracking import DATA, derive_census
from bfs_figures.library.provenance import record_data_producer, record_read
from bfs_figures.library.tracking_fix_comparison import (
    daughter_audit,
    score_events,
    transfer_exclusions,
)
from bfs_figures.settings.panels import repo_root

CURRENT = "rejoin_fix_full_2026-10-22"


def followup_scores(raw, reference):
    """Replay the archived 4-um same-ID and division-presence checks."""
    tracks = {int(t): rows for t, rows in raw["tracks"].items()}
    at = {}
    for tid, rows in tracks.items():
        for r in rows:
            at.setdefault(int(r["timepoint"]), []).append((tid, r["centroid"]))
    results = []
    for r in reference.itertuples():

        def near(side, r=r):
            tp = int(getattr(r, "timepoint_" + side))
            xyz = [float(getattr(r, d + "_" + side)) for d in "zyx"]
            hits = [(dist(c, xyz) * r.voxel_um, tid) for tid, c in at.get(tp, [])]
            distance, tid = min(hits, default=(float("inf"), None))
            return tid if distance <= r.radius_um else None

        a = near("a")
        b = near("b") if r.kind == "same" else None
        children = sorted({c for row in tracks.get(a, []) for c in row.get("children_ids", [])})
        passed = (
            a is not None and a == b
            if r.kind == "same"
            else (len(children) >= 2) == (str(r.want_division).lower() == "true")
        )
        results.append(
            dict(
                case_id=r.case_id,
                passed=passed,
                track_a=a,
                track_b=b,
                children=" ".join(map(str, children)),
                kind=r.kind,
            )
        )
    return pd.DataFrame(results)


def current_tables(census, accounting, joint):
    root = repo_root() / DATA
    folder = root / CURRENT
    run_receipt_path = folder / "run_receipt.json"
    record_read(run_receipt_path)
    run_receipt = json.loads(run_receipt_path.read_text())
    if run_receipt["status"] != "complete":
        raise ValueError("Figure 5 requires a completed full tracking run")
    record_data_producer(
        commit=run_receipt["code_sha"],
        ref=f"BFS {run_receipt['bfs2_version']}",
    )

    def load(path):
        record_read(path)
        return json.loads(gzip.decompress(path.read_bytes()))

    candidate_path = folder / "candidate_tracking_data.json.gz"
    candidate = load(candidate_path)
    receipt_path = folder / "comparison_receipt.json"
    record_read(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    if (
        hashlib.sha256(gzip.decompress(candidate_path.read_bytes())).hexdigest()
        != receipt["candidate_sha256"]
    ):
        raise ValueError("Candidate archive differs from verified comparison")
    review = root / "review_update_2026-10-21"
    for name, expected in receipt["unchanged_reference_files"].items():
        path = review / name
        record_read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen Figure 5 reference changed")
    prior = load(review / "rerun_tracking_data.json.gz")
    excluded = read_table(review / "comparison_exclusions.csv").query("tracker == 'BFS rerun'")
    bfs, exclusions, mapping = transfer_exclusions(prior, candidate, excluded)
    if exclusions.mapping_status.eq("changed_geometry").any():
        raise ValueError("Changed exclusion geometry requires review")
    links, result = daughter_audit(candidate)
    if not result["exact_reviewed_parent_daughter_links_correct"]:
        raise ValueError("The reviewed daughter correction is missing")
    hoct = load(root / "hoct_tracking_data.json.gz")
    removed = set(joint["hoct_noncell_exclusion_audit"].query("applied").track_id.astype(int))
    hoct["tracks"] = {t: rows for t, rows in hoct["tracks"].items() if int(t) not in removed}
    new_census, new_account = derive_census(bfs, (), 5)
    if census.timepoint.tolist() != new_census.timepoint.tolist():
        raise ValueError("Tracking windows differ")
    # Keep the independently reviewed division/apoptosis budgets and HOCT census.
    for column in new_census:
        if column not in {"division_only_cell_budget", "division_only_track_id_budget"}:
            census[column] = new_census[column].to_numpy()
    baseline = dict(
        initial=int(census.tracked_cells.iloc[0]),
        division_daughters=2 * int(census.cumulative_confirmed_real_divisions.iloc[-1]),
        continuation_children=0,
        parentless_later=0,
    )
    new_account["tracker"] = "BFS"
    new_account["baseline_track_identifiers"] = new_account.origin.map(baseline)
    accounting = pd.concat([new_account, accounting.query("tracker == 'HOCT'")], ignore_index=True)
    windows = read_table(review / "corrected_reference_windows.csv")
    followup = read_table(folder / "followup_reference.csv")
    checks, metrics, matches, followups, recalls = [], [], [], [], []
    for name, raw in (("BFS", bfs), ("HOCT", hoct)):
        metric, events = score_events(raw, windows)
        if metric["unreviewed_prediction_parents"]:
            raise ValueError("Unreviewed division predictions remain")
        metric["tracker"] = name
        metrics.append(metric)
        matches.append(events.assign(tracker=name))
        detail = followup_scores(raw, followup)
        followups.append(detail.assign(tracker=name))
        for label, passed, total in (
            (
                "Reviewed division checks",
                metric["true_positive_checks"],
                metric["reviewed_positive_checks"],
            ),
            ("Tracking follow-up checks", int(detail.passed.sum()), len(detail)),
            (
                "False-division checks",
                metric["true_negative_checks"],
                metric["reviewed_negative_checks"],
            ),
        ):
            checks.append(
                dict(
                    tracker=name,
                    check=label,
                    passed=passed,
                    total=total,
                    percent=100 * passed / total,
                )
            )
        recalls.append(
            dict(
                tracker=name,
                passed=metric["true_positive_checks"],
                total=metric["reviewed_positive_checks"],
                percent=100 * metric["recall"],
            )
        )
    return (
        census,
        accounting,
        dict(
            joint_reference_windows=windows,
            joint_curated_checks=pd.DataFrame(checks),
            joint_review_metrics=pd.DataFrame(metrics),
            joint_division_recall=pd.DataFrame(recalls),
            joint_event_matches=pd.concat(matches),
            current_followup_details=pd.concat(followups),
            current_exclusion_transfer=exclusions,
            current_track_correspondence=mapping,
            current_daughter_links=links,
            current_exclusion_summary=pd.DataFrame(
                [
                    dict(
                        raw_ids=len(candidate["tracks"]),
                        retained_ids=len(bfs["tracks"]),
                        removed_ids=len(candidate["tracks"]) - len(bfs["tracks"]),
                    )
                ]
            ),
        ),
    )
