"""Use the complete BFS prediction review as a unique, shared event reference.

The positive set is BFS-selected, not exhaustive movie ground truth. HOCT F1
uses the reviewed negative windows only, not all its unreviewed predictions.
"""

from __future__ import annotations

import ast
import gzip
import json
import re

import pandas as pd

from bfs_figures.library.lattice_tracking import DATA
from bfs_figures.library.lineage_review_metrics import event_window_recall, review_check_metrics
from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root


def reference_windows(raw, division_audit, scorer_source):
    """Build unique confirmed events and literal archived non-division windows."""
    positive, rejected = [], []
    for row in division_audit.itertuples():
        match = re.fullmatch(r"T(\d+):parent(\d+):children(\d+),(\d+)", row.case_id)
        if match is None:
            raise ValueError("Invalid audited division identity")
        born, parent, first, second = map(int, match.groups())
        children = [first, second]
        records = sorted(raw["tracks"][str(parent)], key=lambda d: int(d["timepoint"]))
        actual_children = {int(k) for r in records for k in r.get("children_ids", [])}
        actual_birth = min(
            min(int(r["timepoint"]) for r in raw["tracks"][str(k)]) for k in children
        )
        if actual_children != set(children) or actual_birth != born:
            raise ValueError("Audited event differs from the archived prediction")
        previous = [r for r in records if int(r["timepoint"]) < born]
        if not previous:
            raise ValueError("Reviewed division has no preceding mother record")
        event = dict(
            kind="division",
            case_id=row.case_id,
            t=born - 1,
            latest_birth=born + 1,
            mc=previous[-1]["centroid"],
            gt_labels=[parent, *children],
            evidence=row.evidence,
        )
        (positive if row.confirmed_real_division else rejected).append(event)
    if len({e["case_id"] for e in positive}) != len(positive):
        raise ValueError("Confirmed division reference repeats a biological event")
    # Parse literals only; never execute the archived upstream scorer.
    node = next(
        n.value
        for n in ast.parse(scorer_source).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "FALSE" for t in n.targets)
    )
    negative = []
    for item in node.elts:
        name, lo, hi = [ast.literal_eval(n) for n in item.elts[:3]]
        position = item.elts[3]
        if not isinstance(position, ast.Call) or not isinstance(position.func, ast.Name):
            raise ValueError("Unexpected negative-window coordinate expression")
        if position.func.id != "vox" or len(position.args) != 3 or position.keywords:
            raise ValueError("Negative-window coordinates must be three voxel literals")
        negative.append(
            dict(
                kind="division",
                case_id=name,
                t=lo,
                latest_birth=hi,
                mc=[ast.literal_eval(a) for a in position.args],
                gt_labels=[0],
                evidence="Archived human-reviewed non-division window",
            )
        )
    return positive, negative + rejected


def expanded_review_tables(reviewed, original_checks):
    """Rescore both archived trackers with the same fixed temporal/spatial rule."""
    folder = repo_root() / DATA
    runs = {}
    for tracker, filename in (
        ("BFS", "tracking_data.json.gz"),
        ("HOCT", "hoct_tracking_data.json.gz"),
    ):
        path = folder / filename
        record_read(path)
        runs[tracker] = json.loads(gzip.decompress(path.read_bytes()))
    source = folder / "g_score_source.txt"
    record_read(source)
    positive, negative = reference_windows(
        runs["BFS"], reviewed["bfs_division_prediction_audit"], source.read_text()
    )
    checks, matches, recall = [], [], []
    for tracker, raw in runs.items():
        result, positives = event_window_recall(raw, positive)
        false_result, negatives = event_window_recall(raw, negative)
        combined = pd.concat([positives, negatives], ignore_index=True)
        assigned = combined.loc[combined.matched, "prediction_parent"]
        if assigned.duplicated().any():
            raise ValueError("One prediction cannot count in multiple positive/negative windows")
        old_negative = original_checks[
            original_checks.tracker.eq(tracker) & original_checks.check.eq("False-division checks")
        ].iloc[0]
        historical = negatives.iloc[: int(old_negative.total)]
        if int((~historical.matched).sum()) != int(old_negative.passed):
            raise ValueError("Recomputed negative windows differ from archived human-review scores")
        matches.extend(
            [
                positives.assign(tracker=tracker, reference_class="real_division"),
                negatives.assign(tracker=tracker, reference_class="non_division"),
            ]
        )
        recall.append(dict(tracker=tracker, method="105 confirmed events", **result))
        followup = original_checks[
            original_checks.tracker.eq(tracker)
            & original_checks.check.eq("Tracking follow-up checks")
        ].iloc[0]
        for category, passed, total in (
            ("Reviewed division checks", result["passed"], result["total"]),
            ("Tracking follow-up checks", int(followup.passed), int(followup.total)),
            (
                "False-division checks",
                false_result["total"] - false_result["passed"],
                false_result["total"],
            ),
        ):
            checks.append(
                dict(
                    tracker=tracker,
                    check=category,
                    passed=passed,
                    total=total,
                    percent=100 * passed / total,
                )
            )
    checks = pd.DataFrame(checks)
    metrics = review_check_metrics(checks)
    metrics["scope"] = (
        "105 BFS-selected human-confirmed unique events and 14 reviewed negative windows; "
        "not exhaustive or held-out whole-movie F1; HOCT prediction review incomplete"
    )
    windows = pd.DataFrame(
        [
            dict(
                case_id=e["case_id"],
                reference_class=category,
                earliest_birth=e["t"],
                latest_birth=e["latest_birth"],
                z=e["mc"][0],
                y=e["mc"][1],
                x=e["mc"][2],
                evidence=e["evidence"],
                radius_um=8.0,
            )
            for category, events in (("real_division", positive), ("non_division", negative))
            for e in events
        ]
    )
    return dict(
        expanded_reference_windows=windows,
        expanded_event_matches=pd.concat(matches, ignore_index=True),
        expanded_curated_checks=checks,
        expanded_division_recall=pd.DataFrame(recall),
        expanded_review_metrics=metrics,
    )
