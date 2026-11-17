"""Portable Figure 5 calculations from archived lattice tracking receipts."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
from collections import Counter

import pandas as pd

from bfs_figures.library.lineage_review_metrics import event_window_recall, review_check_metrics
from bfs_figures.library.partial_ctc import division_scores
from bfs_figures.library.provenance import record_data_producer, record_read
from bfs_figures.settings.panels import repo_root

DATA = "data/lattice_tracking_2026-10-06"


def derive_census(raw, fiducial_ids, interval_min):
    """Exclude bead tracks; compare final records with a conditional division budget."""
    tracks = {
        int(key): sorted(values, key=lambda d: int(d["timepoint"]))
        for key, values in raw["tracks"].items()
        if values and int(key) not in fiducial_ids
    }
    census = Counter(int(d["timepoint"]) for values in tracks.values() for d in values)
    first, last = min(census), max(census)
    divisions, origins = Counter(), Counter()
    starts = Counter(int(v[0]["timepoint"]) for v in tracks.values())
    later_roots, leaf_ends, lineage_parents = Counter(), Counter(), set()
    daughter_ids, continuation_ids = set(), set()
    for tid, values in tracks.items():
        times = [int(d["timepoint"]) for d in values]
        if len(times) != len(set(times)):
            raise ValueError(f"Duplicate track/timepoint records: {tid}")
        children = {
            int(child)
            for d in values
            for child in (d.get("children_ids") or [])
            if child and int(child) in tracks
        }
        if children:
            lineage_parents.add(tid)
        if len(children) == 2:
            divisions[min(int(tracks[child][0]["timepoint"]) for child in children)] += 1
            daughter_ids.update(children)
        elif len(children) == 1:
            continuation_ids.update(children)
        elif children:
            raise ValueError("Conditional binary-division accounting requires <=2 children")
    for tid, values in tracks.items():
        if int(values[0]["timepoint"]) == first:
            origins["initial"] += 1
        elif tid in daughter_ids:
            origins["division_daughters"] += 1
        elif tid in continuation_ids:
            origins["continuation_children"] += 1
        elif not values[0].get("parent_id"):
            origins["parentless_later"] += 1
            later_roots[int(values[0]["timepoint"])] += 1
        else:
            raise ValueError(f"Unaccounted lineage origin: {tid}")
    for tid, values in tracks.items():
        if tid not in lineage_parents and int(values[-1]["timepoint"]) < last:
            leaf_ends[int(values[-1]["timepoint"]) + 1] += 1
    rows = []
    cumulative = cumulative_starts = cumulative_roots = cumulative_leaf_ends = 0
    for timepoint in range(first, last + 1):
        cumulative += divisions[timepoint]
        cumulative_starts += starts[timepoint]
        cumulative_roots += later_roots[timepoint]
        cumulative_leaf_ends += leaf_ends[timepoint]
        rows.append(
            dict(
                timepoint=timepoint,
                elapsed_hours=(timepoint - first) * interval_min / 60,
                tracked_cells=census[timepoint],
                divisions_this_frame=divisions[timepoint],
                cumulative_predicted_divisions=cumulative,
                division_only_cell_budget=census[first] + cumulative,
                cumulative_track_ids=cumulative_starts,
                division_only_track_id_budget=census[first] + 2 * cumulative,
                cumulative_later_parentless_starts=cumulative_roots,
                cumulative_ends_without_children=cumulative_leaf_ends,
            )
        )
    assert cumulative_starts == len(tracks)
    assert sum(origins.values()) == len(tracks)
    assert origins["initial"] == census[first]
    assert origins["division_daughters"] == 2 * sum(divisions.values())
    accounting = [
        dict(origin=key, track_identifiers=origins[key])
        for key in ("initial", "division_daughters", "continuation_children", "parentless_later")
    ]
    return pd.DataFrame(rows), pd.DataFrame(accounting)


def _event_names(scorer, name):
    """Read curator event definitions without importing or executing the scorer."""
    tree = ast.parse(scorer)
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    )
    return [ast.literal_eval(item.elts[0]) for item in assignment.value.elts]


def end_counts(census):
    """Compare both final cell censuses against the same BFS-derived division budget."""
    budget = int(census.division_only_cell_budget.iloc[-1])
    rows = []
    for tracker, column in (("BFS", "tracked_cells"), ("HOCT", "hoct_tracked_cells")):
        count = int(census[column].iloc[-1])
        rows.append(
            dict(
                tracker=tracker,
                timepoint=int(census.timepoint.iloc[-1]),
                final_cells=count,
                division_budget=budget,
                difference_cells=count - budget,
                signed_difference_percent=100 * (count - budget) / budget,
                absolute_difference_percent=100 * abs(count - budget) / budget,
            )
        )
    return pd.DataFrame(rows)


def population_balance(census):
    """Reconcile endpoint counts, distinguishing later starts from ends without children."""
    rows = []
    for tracker, prefix, count in (
        ("BFS", "", "tracked_cells"),
        ("HOCT", "hoct_", "hoct_tracked_cells"),
    ):
        initial = int(census[count].iloc[0])
        divisions = int(census[prefix + "cumulative_predicted_divisions"].iloc[-1])
        starts = int(census[prefix + "cumulative_later_parentless_starts"].iloc[-1])
        ends = int(census[prefix + "cumulative_ends_without_children"].iloc[-1])
        final = int(census[count].iloc[-1])
        if initial + divisions + starts - ends != final:
            raise ValueError("Endpoint graph does not satisfy the stated population accounting")
        rows.append(
            dict(
                tracker=tracker,
                initial_cells=initial,
                predicted_divisions=divisions,
                later_starts_without_parent=starts,
                ends_without_children=ends,
                final_cells=final,
            )
        )
    return pd.DataFrame(rows)


def reviewed_case_details():
    """Export scored review cases; repeat matches do not imply distinct biological events."""
    folder = repo_root() / DATA
    receipt = json.loads((folder / "source_index.json").read_text())
    real = _event_names((folder / "g_score_source.txt").read_text(), "REAL")
    false = _event_names((folder / "g_score_source.txt").read_text(), "FALSE")
    rows = []
    for tracker, file, arm in (
        ("BFS", "score.json", receipt["score_arm"]),
        ("HOCT", "hoct_score.json", "hoct"),
    ):
        score = json.loads((folder / file).read_text())[arm]
        for category, keys, scored in (
            ("division_check", real, score["truth"]),
            ("false_division_check", false, score["truth"]),
            ("tracking_followup", score["followup"], score["followup"]),
        ):
            for key in keys:
                value = scored[key]
                event = ""
                if value[0] in {"FOUND", "FALSE_DIV_PRESENT"}:
                    event = f"T{value[1]}:parent{value[2]}:children" + ",".join(map(str, value[3]))
                rows.append(
                    dict(
                        tracker=tracker,
                        category=category,
                        check_name=key,
                        status=value[0],
                        matched_prediction_event=event,
                        score_record=json.dumps(value),
                    )
                )
    return pd.DataFrame(rows)


def load_tables():
    """Verify the archived source hashes and derive every plotted value."""
    folder = repo_root() / DATA
    index = folder / "source_index.json"
    record_read(index)
    receipt = json.loads(index.read_text())
    for item in receipt["files"]:
        path = folder / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Figure 5 source changed: {item['file']}")
        record_read(path)
    record_data_producer(commit=receipt["code_sha"], ref="validated PR777 lattice run")

    def archived_tracking(name):
        raw_bytes = gzip.decompress((folder / name).read_bytes())
        track_receipt = next(r for r in receipt["files"] if r["file"] == name)
        if hashlib.sha256(raw_bytes).hexdigest() != track_receipt["uncompressed_sha256"]:
            raise ValueError("Archived tracking records do not reproduce the original source bytes")
        return json.loads(raw_bytes)

    raw = archived_tracking("tracking_data.json.gz")
    hoct_raw = archived_tracking("hoct_tracking_data.json.gz")
    fiducials = pd.read_csv(folder / "fiducials.csv")
    params = json.loads((folder / "acquisition_params.json").read_text())
    census, accounting = derive_census(
        raw, set(fiducials.track_id.astype(int)), float(params["frame_interval_min"])
    )
    hoct_census, hoct_accounting = derive_census(
        hoct_raw, set(), float(params["frame_interval_min"])
    )
    if not census.timepoint.equals(hoct_census.timepoint):
        raise ValueError("BFS and HOCT must cover identical evaluated frames")
    census["hoct_tracked_cells"] = hoct_census.tracked_cells
    for name in (
        "cumulative_predicted_divisions",
        "cumulative_track_ids",
        "cumulative_later_parentless_starts",
        "cumulative_ends_without_children",
    ):
        census["hoct_" + name] = hoct_census[name]
    population_balance(census)
    accounting = pd.concat(
        [accounting.assign(tracker="BFS"), hoct_accounting.assign(tracker="HOCT")],
        ignore_index=True,
    )
    bfs = json.loads((folder / "score.json").read_text())[receipt["score_arm"]]
    hoct = json.loads((folder / "hoct_score.json").read_text())["hoct"]
    scorer = (folder / "g_score_source.txt").read_text()
    real, false = _event_names(scorer, "REAL"), _event_names(scorer, "FALSE")
    checks = []
    for tracker, score in (("BFS", bfs), ("HOCT", hoct)):
        categories = [
            (
                "Reviewed division checks",
                sum(score["truth"][k][0] == "FOUND" for k in real),
                len(real),
            ),
            (
                "Tracking follow-up checks",
                sum(v[0] == "OK" for v in score["followup"].values()),
                len(score["followup"]),
            ),
            (
                "False-division checks",
                sum(score["truth"][k][0] == "ok_absent" for k in false),
                len(false),
            ),
        ]
        for category, passed, total in categories:
            checks.append(
                dict(
                    tracker=tracker,
                    check=category,
                    passed=passed,
                    total=total,
                    percent=100 * passed / total,
                )
            )
    latest_folder = folder / "latest_partial_ctc"
    latest_receipt = json.loads((latest_folder / "receipt.json").read_text())
    archive = next(f for f in receipt["files"] if f["file"] == "tracking_data.json.gz")
    if latest_receipt["tracking_archive_sha256"] != archive["sha256"]:
        raise ValueError("Panel C was scored from a different tracking snapshot")
    if latest_receipt["code_sha"] != receipt["code_sha"]:
        raise ValueError("Panel C code version differs from the validated tracking run")
    latest_scores, _ = division_scores(
        pd.read_csv(latest_folder / "marker_overlaps.csv"),
        pd.read_csv(latest_folder / "reference_lineage.txt", sep=" ", header=None).values,
        pd.read_csv(latest_folder / "prediction_lineage.txt", sep=" ", header=None).values,
    )
    for score, official in zip(
        latest_scores.itertuples(), latest_receipt["official_metrics"], strict=True
    ):
        if (score.tolerance, score.passed, score.missed) != (
            official["tolerance"],
            official["tp"],
            official["fn"],
        ):
            raise ValueError("Portable division calculation differs from official CTC result")
    latest = latest_scores.iloc[0]
    hoct_partial = json.loads((folder / "partial_ctc_metrics.json").read_text())["arms"]["hoct"]
    recall = [
        dict(
            tracker="BFS",
            passed=int(latest.passed),
            total=int(latest.total),
            percent=float(latest.percent),
            scoring_run=latest_receipt["run"],
        ),
        dict(
            tracker="HOCT",
            passed=int(hoct_partial["tp_div(0)"]),
            total=int(hoct_partial["gt_divisions"]),
            percent=100 * int(hoct_partial["tp_div(0)"]) / int(hoct_partial["gt_divisions"]),
            scoring_run="archived bead-filtered HOCT",
        ),
    ]
    assert len(census) == receipt["n_frames"]
    assert len(raw["tracks"]) == bfs["summary"]["tracks"]
    assert census.tracked_cells.sum() + len(fiducials) == bfs["summary"]["detections"]
    assert census.cumulative_predicted_divisions.iloc[-1] == bfs["summary"]["divisions"]
    assert len(hoct_raw["tracks"]) == hoct["summary"]["tracks"]
    assert hoct_census.tracked_cells.sum() == hoct["summary"]["detections"]
    assert hoct_census.cumulative_predicted_divisions.iloc[-1] == hoct["summary"]["divisions"]
    return census, pd.DataFrame(checks), pd.DataFrame(recall), accounting, receipt


def review_comparison_tables(checks, partial):
    """Compare both recall rules on the same 39 events; derive review-check F1."""
    folder = repo_root() / DATA
    events_file = folder / "latest_partial_ctc/events.json"
    record_read(events_file)
    events = json.loads(events_file.read_text())["events"]
    fiducials = set(pd.read_csv(folder / "fiducials.csv").track_id.astype(int))
    comparison = partial.assign(method="CTC marker matching")
    rows, details = [], []
    for tracker, name, excluded in (
        ("BFS", "tracking_data.json.gz", fiducials),
        ("HOCT", "hoct_tracking_data.json.gz", set()),
    ):
        archive = folder / name
        record_read(archive)
        result, matched = event_window_recall(
            json.loads(gzip.decompress(archive.read_bytes())), events, excluded
        )
        if result["total"] != int(partial[partial.tracker == tracker].total.iloc[0]):
            raise ValueError("Recall comparisons must use the same event denominator")
        rows.append(
            dict(
                tracker=tracker,
                method="Event-window matching",
                scoring_run=partial[partial.tracker == tracker].scoring_run.iloc[0],
                **result,
            )
        )
        details.append(matched.assign(tracker=tracker))
    comparison = pd.concat([comparison, pd.DataFrame(rows)], ignore_index=True)
    return comparison, pd.concat(details, ignore_index=True), review_check_metrics(checks)
