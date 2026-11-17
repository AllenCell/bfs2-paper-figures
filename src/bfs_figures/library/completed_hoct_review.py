"""Frozen HOCT verdicts, conservative noncell filtering and joint event review.

Transferred biological labels do not certify HOCT links. The common-window
metrics use all explicitly rejected events, with unresolved links reported apart.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re

import pandas as pd

from bfs_figures.library.completed_lattice_review import NONCELL, ids
from bfs_figures.library.completed_remaining_review import full_annotation_tables, load_remaining
from bfs_figures.library.expanded_lattice_review import reference_windows
from bfs_figures.library.lattice_tracking import DATA, derive_census
from bfs_figures.library.lineage_review_metrics import event_window_recall, review_check_metrics
from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

REVIEW = "completed_hoct_review"


def validate_hoct_review(review, template, raw):
    """Require every immutable case identity and a completed author verdict."""
    if not review.case_id.is_unique or set(review.case_id) != set(template.case_id):
        raise ValueError("HOCT review must cover each template case exactly once")
    original = template.set_index("case_id")
    rows = []
    for row in review.to_dict("records"):
        case = original.loc[row["case_id"]]
        for field in ("tracker", "case_type", "timepoint", "track_ids", "mask_label"):
            if str(row[field]) != str(case[field]):
                raise ValueError(f"HOCT review identity changed: {row['case_id']} / {field}")
        verdict = row["verdict"].strip().lower()
        category = row["annotation_class"].strip()
        if verdict not in {"good", "bad"}:
            raise ValueError(f"Unresolved HOCT verdict: {row['case_id']}")
        track_ids = ids(row["track_ids"])
        if row["case_type"] == "division_candidate":
            if len(track_ids) != 3:
                raise ValueError("HOCT division requires mother and two daughters")
            parent, *children = track_ids
            actual = {int(c) for r in raw["tracks"][str(parent)] for c in r.get("children_ids", [])}
            born = min(int(r["timepoint"]) for c in children for r in raw["tracks"][str(c)])
            if actual != set(children) or not row["case_id"].startswith(f"T{born}:"):
                raise ValueError("HOCT review differs from archived division")
            if verdict == "good":
                if category not in {"", "real_division"}:
                    raise ValueError("Good HOCT division conflicts with class")
                category = "real_division"
            elif not category:
                if not row["notes"].strip():
                    raise ValueError("Rejected HOCT event requires class or explanatory notes")
                # Rejection is explicit, but do not invent a specific biological class.
                category = "rejected_event_with_notes"
        elif row["case_type"] == "new_id_without_parent":
            if len(track_ids) != 1:
                raise ValueError("Parentless case requires one track")
            records = raw["tracks"][str(track_ids[0])]
            if min(int(r["timepoint"]) for r in records) != int(row["timepoint"]):
                raise ValueError("Parentless review differs from archived birth")
            if not category:
                if not row["notes"].strip():
                    raise ValueError("Parentless verdict requires class or explanatory notes")
                category = "mixed_object_with_notes"
        else:
            raise ValueError("Unexpected HOCT case type")
        rows.append({**row, "effective_class": category, "effective_verdict": verdict})
    return pd.DataFrame(rows)


def _read_sources():
    folder = repo_root() / DATA
    source = folder / REVIEW
    receipt_path = source / "receipt.json"
    record_read(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    tables = {}
    for name, checksum in receipt["sha256"].items():
        path = source / name
        record_read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("HOCT annotation source hash differs from receipt")
        if name.endswith(".csv"):
            tables[name] = pd.read_csv(path, dtype=str, keep_default_na=False)
    runs = {}
    for tracker, name in (("BFS", "tracking_data.json.gz"), ("HOCT", "hoct_tracking_data.json.gz")):
        path = folder / name
        record_read(path)
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != receipt["tracking_archive_sha256"][name]
        ):
            raise ValueError("HOCT review refers to a different tracking archive")
        runs[tracker] = json.loads(gzip.decompress(path.read_bytes()))
    return folder, tables, runs


def _joint_events(folder, runs, bfs_review, reviewed):
    scorer = folder / "g_score_source.txt"
    record_read(scorer)
    source = scorer.read_text()
    positive, negative = reference_windows(
        runs["BFS"], bfs_review["bfs_division_prediction_audit"], source
    )
    divisions = reviewed[reviewed.case_type.eq("division_candidate")]
    audit = pd.DataFrame(
        [
            dict(
                case_id=r.case_id,
                confirmed_real_division=r.effective_verdict == "good",
                evidence="Completed HOCT author review",
            )
            for r in divisions.itertuples()
        ]
    )
    extra_positive, extra_negative = reference_windows(runs["HOCT"], audit, source)
    extra_negative = extra_negative[13:]  # Historical literal negative windows are already present.
    for event in extra_positive:
        # Do not add another positive if the confirmed HOCT call is already represented.
        _, matches = event_window_recall(runs["HOCT"], positive)
        parent = event["gt_labels"][0]
        if not matches.loc[matches.matched, "prediction_parent"].eq(parent).any():
            event["case_id"] = "HOCT:" + event["case_id"]
            positive.append(event)
    negative.extend([{**e, "case_id": "HOCT:" + e["case_id"]} for e in extra_negative])
    return positive, negative


def _noncell_candidates(reviewed, deduplication, raw):
    candidates = []
    for row in reviewed[reviewed.case_type.eq("new_id_without_parent")].itertuples():
        if row.effective_class in NONCELL:
            candidates.append(
                (
                    ids(row.track_ids)[0],
                    row.effective_class,
                    row.case_id,
                    row.notes,
                    "Completed HOCT author review",
                )
            )
    shared = deduplication[
        deduplication.disposition.eq("already_biologically_reviewed_in_BFS")
        & deduplication.biological_class.isin(NONCELL)
    ]
    for row in shared.itertuples():
        if ":unlinked" not in row.case_id:
            continue
        candidates.append(
            (
                int(float(row.hoct_track_id)),
                row.biological_class,
                row.case_id,
                "",
                "Reciprocal unambiguous BFS biological-label transfer",
            )
        )
    audit = []
    for tid, category, case, notes, evidence in candidates:
        records = raw["tracks"][str(tid)]
        children = {int(c) for r in records for c in r.get("children_ids", [])}
        mixed = bool(re.search(r"\bmerged\b|\bmergd\b", notes.lower()))
        applied = not children and not mixed
        audit.append(
            dict(
                track_id=tid,
                annotation_class=category,
                case_id=case,
                first_timepoint=min(int(r["timepoint"]) for r in records),
                last_timepoint=max(int(r["timepoint"]) for r in records),
                removed_records=len(records) if applied else 0,
                applied=applied,
                notes=notes,
                evidence=evidence,
                reason=(
                    "Reviewed later-start noncell, no descendants or mixed history"
                    if applied
                    else "Retained: descendants or mixed-cell history"
                ),
            )
        )
    frame = pd.DataFrame(audit)
    if not frame.track_id.is_unique:
        raise ValueError("HOCT noncell exclusion candidates repeat a track")
    return frame


def joint_review_tables(census, accounting, bfs_review, original_checks):
    """Apply completed HOCT review without modifying either archived lineage."""
    folder, sources, runs = _read_sources()
    reviewed = validate_hoct_review(
        sources["annotations.csv"], sources["template.csv"], runs["HOCT"]
    )
    remaining, remaining_template, terminals = load_remaining(runs)
    added = validate_hoct_review(
        remaining[remaining.tracker.eq("HOCT")],
        remaining_template[remaining_template.tracker.eq("HOCT")],
        runs["HOCT"],
    )
    if set(added.case_id) & set(reviewed.case_id):
        raise ValueError("Remaining HOCT link reviews overlap earlier completed cases")
    reviewed = pd.concat([reviewed, added], ignore_index=True)
    prior = sources["prior_hoct_annotations.csv"]
    prior_template = sources["prior_hoct_template.csv"]
    prior = prior[prior.verdict.ne("")]
    prior = validate_hoct_review(
        prior, prior_template[prior_template.case_id.isin(prior.case_id)], runs["HOCT"]
    )
    if set(prior.case_id) & set(reviewed.case_id):
        raise ValueError("Prior and remaining HOCT review cases overlap")
    all_reviewed = pd.concat([prior, reviewed], ignore_index=True)
    positive, negative = _joint_events(folder, runs, bfs_review, reviewed)
    checks, matches, recall = [], [], []
    for tracker, raw in runs.items():
        result, positives = event_window_recall(raw, positive)
        positive_parents = set(positives.loc[positives.matched, "prediction_parent"].astype(int))
        _, nearby = event_window_recall(raw, negative)
        false_result, negatives = event_window_recall(
            raw, negative, exclude_prediction_parents=positive_parents
        )
        negatives["nearby_confirmed_positive_parent"] = nearby.prediction_parent.where(
            nearby.prediction_parent.isin(positive_parents)
        )
        combined = pd.concat([positives, negatives], ignore_index=True)
        assigned = combined.loc[combined.matched, "prediction_parent"]
        if not assigned.is_unique:
            raise ValueError("Joint review credits one prediction in multiple windows")
        matches.extend(
            [
                positives.assign(tracker=tracker, reference_class="real_division"),
                negatives.assign(tracker=tracker, reference_class="non_division"),
            ]
        )
        recall.append(dict(tracker=tracker, method="Joint BFS and HOCT confirmed events", **result))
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
        "All binary predictions resolved; division-event precision over all predictions, "
        "recall/F1 on the joint human-confirmed reference; not exhaustive independent movie truth."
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
    matches = pd.concat(matches, ignore_index=True)
    exclusions = _noncell_candidates(all_reviewed, sources["deduplication.csv"], runs["HOCT"])
    excluded = set(exclusions.loc[exclusions.applied, "track_id"].astype(int))
    params = folder / "acquisition_params.json"
    record_read(params)
    interval = float(json.loads(params.read_text())["frame_interval_min"])
    hc, ha = derive_census(runs["HOCT"], excluded, interval)
    census = census.copy()
    for name in census.columns:
        if name.startswith("hoct_") and name.removeprefix("hoct_") in hc:
            census["original_" + name] = census[name]
            census[name] = hc[name.removeprefix("hoct_")]
    births = [e["t"] + 1 for e in positive]
    census["cumulative_confirmed_real_divisions"] = census.timepoint.map(
        lambda t: sum(b <= t for b in births)
    )
    initial = int(census.tracked_cells.iloc[0])
    census["division_only_cell_budget"] = initial + census.cumulative_confirmed_real_divisions
    census["division_only_track_id_budget"] = (
        initial + 2 * census.cumulative_confirmed_real_divisions
    )
    accounting = accounting[accounting.tracker.eq("BFS")].copy()
    accounting.loc[accounting.origin.eq("division_daughters"), "baseline_track_identifiers"] = (
        2 * len(positive)
    )
    ha["tracker"], ha["baseline_track_identifiers"] = "HOCT", 0
    accounting = pd.concat([accounting, ha], ignore_index=True)
    coverage = pd.read_csv(
        folder / "completed_bfs_review/coverage_audit.csv", dtype=str, keep_default_na=False
    )
    hoct_coverage = coverage[
        coverage.tracker.eq("HOCT") & coverage.case_type.eq("division_candidate")
    ].copy()
    scored = matches[matches.tracker.eq("HOCT") & matches.matched].set_index("prediction_parent")
    explicit = all_reviewed.set_index("case_id")
    audit = []
    for row in hoct_coverage.itertuples():
        parent = int(re.search(r":parent(\d+):", row.case_id).group(1))
        if row.case_id in explicit.index:
            case = explicit.loc[row.case_id]
            outcome = (
                "confirmed_event" if case.effective_verdict == "good" else "author_rejected_event"
            )
            evidence = "Completed HOCT author verdict"
        elif parent in scored.index:
            item = scored.loc[parent]
            outcome = (
                "matched_confirmed_event"
                if item.reference_class == "real_division"
                else "matched_reviewed_non_division"
            )
            evidence = item.case_id
        else:
            outcome, evidence = "link_outcome_not_certified", row.disposition
        audit.append(
            dict(case_id=row.case_id, prediction_parent=parent, outcome=outcome, evidence=evidence)
        )
    audit = pd.DataFrame(audit)
    if len(audit) != 157 or not audit.case_id.is_unique:
        raise ValueError("HOCT audit must cover every archived binary prediction")
    correction_rows = []
    for row in reviewed[reviewed.actual_division_timepoint.ne("")].itertuples():
        daughters = ids(row.confirmed_daughter_track_ids)
        if len(daughters) != 2:
            raise ValueError("Corrected division requires two supplied daughters")
        records = [runs["HOCT"]["tracks"][str(c)][0] for c in daughters]
        born = min(int(r["timepoint"]) for r in records)
        if born != int(row.actual_division_timepoint):
            raise ValueError("Author-corrected division time differs from daughter birth")
        candidate = dict(
            kind="division",
            case_id=row.case_id,
            t=born - 1,
            latest_birth=born + 1,
            mc=records[0]["centroid"],
            gt_labels=[int(row.confirmed_parent_track_id)],
        )
        result, _ = event_window_recall(runs["BFS"], [candidate])
        correction_rows.append(
            dict(
                case_id=row.case_id,
                proposed_parent=ids(row.track_ids)[0],
                supplied_parent=row.confirmed_parent_track_id,
                supplied_daughters=row.confirmed_daughter_track_ids,
                confirmed_birth=born,
                bfs_later_division_match=bool(result["passed"]),
                original_false_event_retained=True,
                notes=row.notes,
            )
        )
    if audit.outcome.eq("link_outcome_not_certified").any():
        raise ValueError("Final HOCT division audit has unresolved predictions")
    for tracker, total in (
        ("BFS", len(bfs_review["bfs_division_prediction_audit"])),
        ("HOCT", len(audit)),
    ):
        index = metrics.index[metrics.tracker.eq(tracker)][0]
        if (
            int(
                metrics.at[index, "true_positive_checks"]
                + metrics.at[index, "false_positive_checks"]
            )
            != total
        ):
            raise ValueError(
                "Complete-prediction precision does not reconcile with archived divisions"
            )
        metrics.at[index, "predicted_divisions"] = total
    census["cumulative_confirmed_apoptosis"] = census.timepoint.map(
        lambda t: int(
            (terminals.distinct_confirmed_apoptosis & terminals.absent_from_timepoint.le(t)).sum()
        )
    )
    census["viable_cell_budget"] = (
        census.division_only_cell_budget - census.cumulative_confirmed_apoptosis
    )
    apoptosis = terminals[terminals.distinct_confirmed_apoptosis].copy()
    final_budget = int(census.viable_cell_budget.iloc[-1])
    cell_counts = pd.DataFrame(
        [
            dict(
                tracker=tracker,
                initial_cells=initial,
                confirmed_divisions=len(positive),
                confirmed_apoptosis=len(apoptosis),
                expected_final_viable_cells=final_budget,
                observed_final_cells=int(census[column].iloc[-1]),
                difference=int(census[column].iloc[-1]) - final_budget,
                difference_percent=100
                * (int(census[column].iloc[-1]) - final_budget)
                / final_budget,
            )
            for tracker, column in (("BFS", "tracked_cells"), ("HOCT", "hoct_tracked_cells"))
        ]
    )
    ledger = full_annotation_tables(
        coverage,
        runs,
        bfs_review["completed_bfs_review"],
        all_reviewed,
        bfs_review["bfs_division_prediction_audit"],
        audit,
        sources["deduplication.csv"],
        terminals,
    )
    corrections = pd.DataFrame(correction_rows)
    roots = all_reviewed[all_reviewed.case_type.eq("new_id_without_parent")]
    shared_roots = sources["deduplication.csv"][
        sources["deduplication.csv"].disposition.eq("already_biologically_reviewed_in_BFS")
        & sources["deduplication.csv"].case_id.str.contains(":unlinked")
    ]
    all_roots = set(roots.case_id) | set(shared_roots.case_id)
    expected_roots = set(
        coverage.loc[
            coverage.tracker.eq("HOCT") & coverage.case_type.eq("new_id_without_parent"), "case_id"
        ]
    )
    if all_roots != expected_roots or len(all_roots) != 71:
        raise ValueError("HOCT review does not cover all parentless-start biological cases")
    return (
        census,
        accounting,
        dict(
            **ledger,
            completed_remaining_review=remaining,
            terminal_outcome_audit=terminals,
            apoptosis_event_audit=apoptosis,
            apoptosis_adjusted_cell_counts=cell_counts,
            completed_hoct_review=all_reviewed,
            hoct_noncell_exclusion_audit=exclusions,
            hoct_division_prediction_audit=audit,
            hoct_author_event_corrections=corrections,
            joint_reference_windows=windows,
            joint_event_matches=matches,
            joint_curated_checks=checks,
            joint_division_recall=pd.DataFrame(recall),
            joint_review_metrics=metrics,
        ),
    )
