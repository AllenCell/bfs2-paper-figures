"""Compare a tracking rerun without transferring biology by mutable track IDs."""

from __future__ import annotations

import copy
from collections import Counter
from math import dist

import pandas as pd

from bfs_figures.library.lineage_review_metrics import event_window_recall


def observation_index(raw):
    result = {}
    for tid, records in raw["tracks"].items():
        for row in records:
            key = (int(row["timepoint"]), int(row.get("object_id", row["label_id"])))
            if key in result:
                raise ValueError(f"Ambiguous timepoint/object identity: {key}")
            result[key] = (int(tid), row)
    return result


def transfer_exclusions(reference, candidate, exclusions):
    """Apply the same annotated noncell observations on unchanged input masks.

    A new mixed track loses only its annotated noncell observations. Never discard
    its nuclear history merely because one of its old IDs was an excluded bead.
    """
    old_index, new_index = observation_index(reference), observation_index(candidate)
    whole = {int(r.track_id) for r in exclusions.itertuples() if r.scope == "whole_track"}
    partial = {
        (int(r.track_id), int(r.timepoint))
        for r in exclusions.itertuples()
        if r.scope != "whole_track"
    }
    excluded_keys = {
        key for key, (tid, _) in old_index.items() if tid in whole or (tid, key[0]) in partial
    }
    audit = []
    applied_keys = set()
    for key in sorted(excluded_keys):
        hit = new_index.get(key)
        prior = old_index[key][1]
        unchanged = hit is not None and (
            prior.get("area") == hit[1].get("area")
            and dist(prior["centroid"], hit[1]["centroid"]) < 0.001
        )
        if unchanged:
            applied_keys.add(key)
        audit.append(
            dict(
                timepoint=key[0],
                object_id=key[1],
                previous_track_id=old_index[key][0],
                candidate_track_id=hit[0] if hit else "",
                applied=unchanged,
                mapping_status=(
                    "unchanged_object" if unchanged else "changed_geometry" if hit else "absent"
                ),
                reason="Same previously reviewed noncell observation",
            )
        )
    filtered = copy.deepcopy(candidate)
    filtered["tracks"] = {
        tid: [
            r
            for r in rows
            if (int(r["timepoint"]), int(r.get("object_id", r["label_id"]))) not in applied_keys
        ]
        for tid, rows in candidate["tracks"].items()
    }
    filtered["tracks"] = {t: r for t, r in filtered["tracks"].items() if r}
    correspondence = Counter(
        (old_index[key][0], tid) for key, (tid, _) in new_index.items() if key in old_index
    )
    mapping = pd.DataFrame(
        [
            dict(previous_track_id=a, candidate_track_id=b, matched_observations=n)
            for (a, b), n in sorted(correspondence.items())
        ]
    )
    return filtered, pd.DataFrame(audit), mapping


def division_parents(raw):
    tracks = raw["tracks"]
    return {
        int(tid)
        for tid, rows in tracks.items()
        if len({int(c) for r in rows for c in (r.get("children_ids") or []) if str(c) in tracks})
        >= 2
    }


def score_events(raw, windows):
    positive = windows[windows.reference_class.eq("real_division")]
    negative = windows[windows.reference_class.eq("non_division")]

    def events(table):
        return [
            dict(
                kind="division",
                case_id=r.case_id,
                t=int(r.earliest_birth),
                latest_birth=int(r.latest_birth),
                mc=[r.z, r.y, r.x],
                gt_labels=[0],
            )
            for r in table.itertuples()
        ]

    pos_result, pos = event_window_recall(raw, events(positive))
    hit = set(pos.loc[pos.matched, "prediction_parent"].astype(int))
    neg_result, neg = event_window_recall(raw, events(negative), exclude_prediction_parents=hit)
    negative_hit = set(neg.loc[neg.matched, "prediction_parent"].astype(int))
    unknown = division_parents(raw) - hit - negative_hit
    tp, fn, fp = (
        pos_result["passed"],
        pos_result["total"] - pos_result["passed"],
        neg_result["passed"],
    )
    metrics = dict(
        true_positive_checks=tp,
        false_negative_checks=fn,
        false_positive_checks=fp,
        reviewed_positive_checks=pos_result["total"],
        reviewed_negative_checks=neg_result["total"],
        true_negative_checks=neg_result["total"] - fp,
        predicted_divisions=len(division_parents(raw)),
        unreviewed_prediction_parents=" ".join(map(str, sorted(unknown))),
        precision=tp / (tp + fp) if tp + fp else 0,
        recall=tp / (tp + fn) if tp + fn else 0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        scope="Same annotated event windows; daughter identity evaluated separately",
    )
    return metrics, pd.concat(
        [pos.assign(reference_class="real_division"), neg.assign(reference_class="non_division")],
        ignore_index=True,
    )


def daughter_audit(candidate):
    """Match the author's corrected daughter IDs to actual segmentation observations."""
    index = observation_index(candidate)
    seeds = {
        "parent_at_T209": (209, 193),
        "daughter349_at_T210": (210, 208),
        "daughter350_at_T210": (210, 205),
        "merged_object_at_T211": (211, 181),
    }
    matches = {name: index.get(key) for name, key in seeds.items()}
    rows = []
    for name, key in seeds.items():
        hit = matches[name]
        rows.append(
            dict(
                role=name,
                timepoint=key[0],
                object_id=key[1],
                track_id=hit[0] if hit else "",
                present=hit is not None,
                track_start=(
                    min(r["timepoint"] for r in candidate["tracks"][str(hit[0])]) if hit else ""
                ),
                track_end=(
                    max(r["timepoint"] for r in candidate["tracks"][str(hit[0])]) if hit else ""
                ),
                parent_id=hit[1].get("parent_id") if hit else "",
                children_ids=" ".join(map(str, hit[1].get("children_ids") or [])) if hit else "",
                terminal_merge=hit[1].get("terminal_merge") if hit else None,
            )
        )
    parent, a, b = (
        matches[k] for k in ("parent_at_T209", "daughter349_at_T210", "daughter350_at_T210")
    )
    correct = False
    if parent and a and b and len({parent[0], a[0], b[0]}) == 3:
        ptrack = candidate["tracks"][str(parent[0])]
        children = {int(c) for r in ptrack for c in (r.get("children_ids") or [])}
        correct = children == {a[0], b[0]} and all(
            min(candidate["tracks"][str(d[0])], key=lambda r: r["timepoint"]).get("parent_id")
            == parent[0]
            and max(r["timepoint"] for r in ptrack)
            < min(r["timepoint"] for r in candidate["tracks"][str(d[0])])
            for d in (a, b)
        )
    return pd.DataFrame(rows), dict(
        daughter349_observation_retained=a is not None,
        exact_reviewed_parent_daughter_links_correct=correct,
    )
