"""Event-window recall and F1 confined to explicitly reviewed check sets."""

from math import dist

import pandas as pd


def event_window_recall(
    raw,
    reference_events,
    fiducials=(),
    *,
    voxel_um=0.14499219272808386,
    exclude_prediction_parents=(),
):
    """Use the archived g_score event rule: 8 um proximity, births within T..T+2.

    This detects a division event near the reviewed mother; it does not require
    exact mask overlap, exactly two CTC children, or separately matched daughters.
    Both trackers use the same rule. Explicit latest_birth preserves archived
    wider negative-check windows. Ambiguous/repeated matches require review.
    """
    tracks = {
        int(t): sorted(v, key=lambda d: int(d["timepoint"]))
        for t, v in raw["tracks"].items()
        if v and int(t) not in fiducials
    }
    proposed = []
    for parent, records in tracks.items():
        if parent in exclude_prediction_parents:
            continue
        children = sorted(
            {
                int(k)
                for d in records
                for k in (d.get("children_ids") or [])
                if k and int(k) in tracks
            }
        )
        if len(children) < 2:
            continue
        born = min(int(tracks[k][0]["timepoint"]) for k in children)
        previous = [d for d in records if int(d["timepoint"]) < born]
        mother = previous[-1] if previous else records[-1]
        proposed.append(
            dict(
                parent=parent,
                born=born,
                positions=[mother["centroid"], *[tracks[k][0]["centroid"] for k in children]],
            )
        )
    rows, matched_ids = [], set()
    for event in reference_events:
        if event["kind"] != "division":
            continue
        hits = []
        for prediction in proposed:
            if event["t"] <= prediction["born"] <= event.get("latest_birth", event["t"] + 2):
                distance = min(dist(c, event["mc"]) * voxel_um for c in prediction["positions"])
                if distance <= 8.0:
                    hits.append((prediction, distance))
        if len(hits) > 1:
            raise ValueError("Multiple event-window candidates need review")
        if hits:
            prediction, distance = hits[0]
            if prediction["parent"] in matched_ids:
                raise ValueError("One prediction cannot count as two reference divisions")
            matched_ids.add(prediction["parent"])
        rows.append(
            dict(
                case_id=event.get("case_id", ""),
                reference_mother=int(event["gt_labels"][0]),
                timepoint=event["t"],
                matched=bool(hits),
                prediction_parent=hits[0][0]["parent"] if hits else None,
                daughter_start=hits[0][0]["born"] if hits else None,
                distance_um=hits[0][1] if hits else None,
                radius_um=8.0,
                earliest_birth=event["t"],
                latest_birth=event.get("latest_birth", event["t"] + 2),
            )
        )
    details = pd.DataFrame(rows)
    total = len(details)
    passed = int(details.matched.sum())
    return dict(passed=passed, total=total, percent=100 * passed / total), details


def review_check_metrics(checks):
    """Precision/recall/F1 on the supplied positive and negative review windows.

    Repeated positive review windows retain their check weights. Unreviewed
    predicted divisions are excluded, not declared false or assumed correct.
    """
    rows = []
    for tracker, group in checks.groupby("tracker", sort=False):
        indexed = group.set_index("check")
        positive = indexed.loc["Reviewed division checks"]
        negative = indexed.loc["False-division checks"]
        tp, fn = int(positive.passed), int(positive.total - positive.passed)
        tn, fp = int(negative.passed), int(negative.total - negative.passed)
        if int(negative.total) == 0:
            raise ValueError("Review-check F1 requires reviewed negative cases")
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        rows.append(
            dict(
                tracker=tracker,
                true_positive_checks=tp,
                false_negative_checks=fn,
                false_positive_checks=fp,
                true_negative_checks=tn,
                reviewed_positive_checks=int(positive.total),
                reviewed_negative_checks=int(negative.total),
                precision=precision,
                recall=recall,
                f1=f1,
                scope="Check-weighted curated development set; not whole-movie event F1",
            )
        )
    return pd.DataFrame(rows)
