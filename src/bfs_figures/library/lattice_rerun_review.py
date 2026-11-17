"""Recalculate the two BFS runs and HOCT against the same amended event reference.

Event proximity is deliberately separate from reviewed daughter-link correctness.
No prediction graph is repaired before scoring it.
"""

from __future__ import annotations

import copy
import gzip
import json

import pandas as pd

from bfs_figures.library.lattice_tracking import DATA, derive_census
from bfs_figures.library.lineage_review_metrics import event_window_recall
from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

REVIEW = "review_update_2026-10-21"


def read_table(path):
    record_read(path)
    return pd.read_csv(path, keep_default_na=False)


def binary_count(raw):
    tracks = raw["tracks"]
    return sum(
        len({int(c) for r in records for c in r.get("children_ids", []) if str(c) in tracks}) == 2
        for records in tracks.values()
    )


def corrected_comparison(joint, reviewed):
    root = repo_root() / DATA
    folder = root / REVIEW
    annotations = read_table(folder / "annotations.csv").set_index("case_id")
    correction = annotations.loc["division_T210_mixed334"]
    birth = int(correction.actual_division_timepoint)
    windows = joint["joint_reference_windows"].copy()
    key = "T210:parent136:children347,351"
    selected = windows.case_id.eq(key)
    if selected.sum() != 1:
        raise ValueError("Expected exactly one amended biological event")
    windows.loc[selected, ["earliest_birth", "latest_birth"]] = [birth - 1, birth + 1]
    windows.loc[selected, "evidence"] = "Direct author review 2026-10-21; corrected birth T211"
    events = {}
    for category in ["real_division", "non_division"]:
        events[category] = [
            dict(
                kind="division",
                case_id=r.case_id,
                t=int(r.earliest_birth),
                latest_birth=int(r.latest_birth),
                mc=[r.z, r.y, r.x],
                gt_labels=[0],
            )
            for r in windows[windows.reference_class.eq(category)].itertuples()
        ]
    paths = {
        "BFS original": root / "tracking_data.json.gz",
        "BFS rerun": folder / "rerun_tracking_data.json.gz",
        "HOCT": root / "hoct_tracking_data.json.gz",
    }
    runs = {}
    for name, path in paths.items():
        record_read(path)
        runs[name] = json.loads(gzip.decompress(path.read_bytes()))
    old_excluded = set(read_table(root / "fiducials.csv").track_id.astype(int))
    old_excluded |= set(reviewed["reviewed_noncell_exclusions"].track_id.astype(int))
    transfer = read_table(folder / "exclusion_correspondence.csv")
    new_excluded = set(
        int(r.new_track)
        for r in transfer.itertuples()
        if str(r.new_track) and int(r.new_track) != 334
    )
    assert annotations.loc["additional_track490", "annotation_class"] == "bead"
    assert annotations.loc["additional_track407", "rerun_verdict"] == "correct"
    new_excluded.add(490)
    assert 407 not in new_excluded and 334 not in new_excluded
    hoct_excluded = set(joint["hoct_noncell_exclusion_audit"].query("applied").track_id.astype(int))
    excluded = {"BFS original": old_excluded, "BFS rerun": new_excluded, "HOCT": hoct_excluded}
    partial = read_table(folder / "partial_noncell_observations.csv")
    censuses, accounts, metrics, matches, balances, exclusions = [], [], [], [], [], []
    for name, raw in runs.items():
        filtered = copy.deepcopy(raw)
        filtered["tracks"] = {
            t: r for t, r in raw["tracks"].items() if int(t) not in excluded[name]
        }
        for tid in sorted(excluded[name]):
            exclusions.append(dict(tracker=name, track_id=tid, scope="whole_track", timepoint=""))
        if name == "BFS rerun":
            for r in partial.itertuples():
                tid = str(r.new_track_id)
                filtered["tracks"][tid] = [
                    v for v in filtered["tracks"][tid] if int(v["timepoint"]) != r.timepoint
                ]
                exclusions.append(
                    dict(
                        tracker=name,
                        track_id=int(tid),
                        scope="bead_observation",
                        timepoint=r.timepoint,
                    )
                )
        census, account = derive_census(filtered, (), 5)
        census["tracker"] = name
        account["tracker"] = name
        censuses.append(census)
        accounts.append(account)
        end = census.iloc[-1]
        start = census.iloc[0]
        balance = dict(
            tracker=name,
            initial_cells=int(start.tracked_cells),
            predicted_divisions=int(end.cumulative_predicted_divisions),
            later_starts_without_parent=int(end.cumulative_later_parentless_starts),
            ends_without_children=int(end.cumulative_ends_without_children),
            final_cells=int(end.tracked_cells),
            track_ids=int(end.cumulative_track_ids),
            object_frame_observations=int(census.tracked_cells.sum()),
        )
        assert (
            balance["initial_cells"]
            + balance["predicted_divisions"]
            + balance["later_starts_without_parent"]
            - balance["ends_without_children"]
            == balance["final_cells"]
        )
        balances.append(balance)
        result, pos = event_window_recall(filtered, events["real_division"])
        parents = set(pos.loc[pos.matched, "prediction_parent"].astype(int))
        negative, neg = event_window_recall(
            filtered, events["non_division"], exclude_prediction_parents=parents
        )
        tp = int(result["passed"])
        fn = int(result["total"]) - tp
        count = binary_count(filtered)
        fp = count - tp
        if fp != int(negative["passed"]):
            raise ValueError(
                f"{name}: unmatched predictions not accounted for by reviewed negative windows"
            )
        metrics.append(
            dict(
                tracker=name,
                true_positive_checks=tp,
                false_negative_checks=fn,
                false_positive_checks=fp,
                true_negative_checks=int(negative["total"]) - fp,
                reviewed_positive_checks=result["total"],
                reviewed_negative_checks=negative["total"],
                predicted_divisions=count,
                precision=tp / (tp + fp),
                recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn),
            )
        )
        matches.extend(
            [
                pos.assign(tracker=name, reference_class="real_division"),
                neg.assign(tracker=name, reference_class="non_division"),
            ]
        )
    supplied = [int(x) for x in correction.confirmed_parent_and_daughters.split()]
    missing = [t for t in supplied if str(t) not in runs["BFS rerun"]["tracks"]]
    link_audit = pd.DataFrame(
        [
            dict(
                tracker=name,
                case_id=key,
                verdict=correction[col],
                confirmed_rerun_ids=correction.confirmed_parent_and_daughters,
                actual_division_timepoint=birth,
                missing_rerun_ids=" ".join(map(str, missing)),
                scope="Reviewed daughter-link error; separate from event-window recall",
                notes=correction.notes,
            )
            for name, col in [("BFS original", "figure5_verdict"), ("BFS rerun", "rerun_verdict")]
        ]
    )
    return dict(
        corrected_reference_windows=windows,
        comparison_metrics=pd.DataFrame(metrics),
        comparison_census=pd.concat(censuses, ignore_index=True),
        comparison_accounting=pd.concat(accounts, ignore_index=True),
        comparison_population_balance=pd.DataFrame(balances),
        comparison_exclusions=pd.DataFrame(exclusions),
        comparison_event_matches=pd.concat(matches, ignore_index=True),
        corrected_daughter_link_audit=link_audit,
    )
