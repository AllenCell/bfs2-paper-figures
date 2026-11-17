"""Completed prediction review, kept separate from paired partial-reference scores."""

from __future__ import annotations

import gzip
import hashlib
import json
import re

import pandas as pd

from bfs_figures.library.lattice_tracking import DATA, derive_census, reviewed_case_details
from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

REVIEW = "completed_bfs_review"
NONCELL = {"bead", "apoptotic_debris"}


def ids(value):
    return [int(x) for x in re.split(r"[,\s]+", str(value).strip()) if x]


def validate_completed_review(review, template, coverage, raw):
    """Validate source identities and infer real_division only for good division rows."""
    if not review.case_id.is_unique or set(review.case_id) != set(template.case_id):
        raise ValueError("Completed review must cover each template case exactly once")
    original = template.set_index("case_id")
    rows, warnings = [], []
    for row in review.to_dict("records"):
        case = original.loc[row["case_id"]]
        for field in ("tracker", "case_type", "timepoint", "track_ids", "mask_label"):
            if str(row[field]) != str(case[field]):
                raise ValueError(f"Review identity changed: {row['case_id']} / {field}")
        verdict = row["verdict"].strip().lower()
        category = row["annotation_class"].strip()
        if verdict not in {"good", "bad", "unsure"}:
            raise ValueError(f"Missing or invalid verdict: {row['case_id']}")
        if verdict == "unsure":
            raise ValueError(f"Unresolved completed-review case: {row['case_id']}")
        expected_ids = ids(row["track_ids"])
        if row["case_type"] == "division_candidate":
            if len(expected_ids) != 3:
                raise ValueError("Division row must identify a mother and two daughters")
            parent, *children = expected_ids
            records = raw["tracks"][str(parent)]
            actual_children = {int(k) for r in records for k in r.get("children_ids", [])}
            if actual_children != set(children):
                raise ValueError("Reviewed division differs from archived lineage")
            if verdict == "good":
                if category not in {"", "real_division"}:
                    raise ValueError("Good division conflicts with its biological class")
                category = "real_division"
                # Good confirms the existing IDs, per the agreed abbreviated protocol.
                # Preserve redundant/misplaced fields without applying them as corrections.
                supplied = row.get("confirmed_parent_track_id", "")
                if supplied and ids(supplied) != [parent]:
                    warnings.append(
                        dict(
                            case_id=row["case_id"],
                            field="confirmed_parent_track_id",
                            supplied_value=supplied,
                            effective_value=parent,
                            reason=(
                                "Good verdict confirms displayed IDs; redundant field not applied"
                            ),
                        )
                    )
            elif not category:
                raise ValueError("Rejected division requires a biological class")
        elif not category:
            raise ValueError("Parentless-start review requires a biological class")
        if category in NONCELL and verdict != "bad":
            raise ValueError("Noncell exclusion conflicts with a good verdict")
        row.update(
            effective_class=category,
            effective_verdict=verdict,
            inference=("good division confirms displayed IDs" if verdict == "good" else ""),
        )
        rows.append(row)
    reviewed = pd.DataFrame(rows)
    audited = coverage[coverage.tracker.eq("BFS") & coverage.case_type.eq("division_candidate")]
    if not audited.case_id.is_unique:
        raise ValueError("Division coverage audit duplicates events")
    predicted = set(audited.case_id)
    queue_ids = set(reviewed.loc[reviewed.case_type.eq("division_candidate"), "case_id"])
    prior = audited[~audited.case_id.isin(queue_ids)]
    allowed = {"already_scored_curated_event", "already_annotated_reference_event"}
    if not set(prior.disposition).issubset(allowed) or predicted != queue_ids | set(prior.case_id):
        raise ValueError("Complete prediction precision has unsupported prior classifications")
    division_rows = []
    for case in audited.to_dict("records"):
        matching = reviewed[reviewed.case_id.eq(case["case_id"])]
        good = matching.empty or matching.iloc[0].effective_verdict == "good"
        division_rows.append(
            dict(
                case_id=case["case_id"],
                confirmed_real_division=good,
                evidence=(case["disposition"] if matching.empty else "completed BFS human review"),
                annotation_class=(
                    "real_division" if matching.empty else matching.iloc[0].effective_class
                ),
            )
        )
    division_audit = pd.DataFrame(division_rows)
    all_binary = sum(
        len({int(k) for d in records for k in d.get("children_ids", [])}) == 2
        for records in raw["tracks"].values()
    )
    if len(division_audit) != all_binary:
        raise ValueError("Prediction review does not cover every archived binary division")
    return (
        reviewed,
        division_audit,
        pd.DataFrame(
            warnings, columns=["case_id", "field", "supplied_value", "effective_value", "reason"]
        ),
    )


def completed_review_tables(original_census, original_accounting):
    """Exclude explicitly reviewed noncells; retain fragment/identity errors in output counts."""
    folder = repo_root() / DATA
    review_folder = folder / REVIEW
    paths = {
        name: review_folder / name
        for name in ("annotations.csv", "template.csv", "coverage_audit.csv", "receipt.json")
    }
    for path in paths.values():
        record_read(path)
    receipt = json.loads(paths["receipt.json"].read_text())
    archive = folder / "tracking_data.json.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != receipt["tracking_archive_sha256"]:
        raise ValueError("Completed review refers to a different tracking run")
    for name in ("annotations.csv", "template.csv", "coverage_audit.csv"):
        if hashlib.sha256(paths[name].read_bytes()).hexdigest() != receipt["sha256"][name]:
            raise ValueError("Completed review source hash differs from receipt")
    raw = json.loads(gzip.decompress(archive.read_bytes()))

    def read(name):
        return pd.read_csv(paths[name], dtype=str, keep_default_na=False)

    reviewed, division_audit, warnings = validate_completed_review(
        read("annotations.csv"), read("template.csv"), read("coverage_audit.csv"), raw
    )
    exclusions = []
    for row in reviewed[reviewed.effective_class.isin(NONCELL)].to_dict("records"):
        if row["case_type"] != "new_id_without_parent":
            raise ValueError(
                "Whole-track noncell filtering is only supported for reviewed later starts"
            )
        tid = ids(row["track_ids"])[0]
        records = raw["tracks"][str(tid)]
        if min(int(r["timepoint"]) for r in records) != int(row["timepoint"]):
            raise ValueError("Noncell annotation does not refer to the track's start")
        if any(r.get("children_ids") for r in records):
            raise ValueError("Noncell exclusion has descendants requiring separate review")
        exclusions.append(
            dict(
                track_id=tid,
                annotation_class=row["effective_class"],
                case_id=row["case_id"],
                first_timepoint=min(int(r["timepoint"]) for r in records),
                last_timepoint=max(int(r["timepoint"]) for r in records),
                removed_records=len(records),
                notes=row["notes"],
                exclusion_scope="Complete reviewed later-start noncell track",
            )
        )
    exclusions = pd.DataFrame(exclusions)
    # Independently tie the previously confirmed predictions to their actual receipts.
    details = reviewed_case_details()
    prior = details[(details.tracker == "BFS") & (details.category == "division_check")]
    confirmed_names = set(prior.loc[prior.status == "FOUND", "matched_prediction_event"])
    curated_names = set(
        division_audit.loc[division_audit.evidence == "already_scored_curated_event", "case_id"]
    )
    if curated_names != confirmed_names:
        raise ValueError("Prior division confirmations disagree with scored event identities")
    reference_names = set(
        division_audit.loc[
            division_audit.evidence == "already_annotated_reference_event", "case_id"
        ]
    )
    from bfs_figures.library.lineage_review_metrics import event_window_recall

    events = json.loads((folder / "latest_partial_ctc/events.json").read_text())["events"]
    _, matches = event_window_recall(raw, events)
    matched_parents = set(matches.loc[matches.matched, "prediction_parent"].astype(int))
    if not all(
        int(re.search(r":parent(\d+):", name).group(1)) in matched_parents
        for name in reference_names
    ):
        raise ValueError("Additional prior confirmation lacks a matching annotated reference event")
    excluded = set(exclusions.track_id.astype(int))
    fiducials = set(pd.read_csv(folder / "fiducials.csv").track_id.astype(int))
    if excluded & fiducials:
        raise ValueError("New exclusion overlaps the existing fiducial filter")
    interval = float(
        json.loads((folder / "acquisition_params.json").read_text())["frame_interval_min"]
    )
    census, accounting = derive_census(raw, fiducials | excluded, interval)
    for column in original_census.columns:
        if column.startswith("hoct_"):
            census[column] = original_census[column]
    census["original_bfs_tracked_cells"] = original_census.tracked_cells
    census["original_bfs_cumulative_track_ids"] = original_census.cumulative_track_ids
    census["original_bfs_division_only_cell_budget"] = original_census.division_only_cell_budget
    census["original_bfs_division_only_track_id_budget"] = (
        original_census.division_only_track_id_budget
    )
    false_events = division_audit[~division_audit.confirmed_real_division]
    births = [int(re.search(r"^T(\d+):", name).group(1)) for name in false_events.case_id]
    rejected = census.timepoint.map(lambda t: sum(b <= t for b in births))
    census["cumulative_confirmed_real_divisions"] = census.cumulative_predicted_divisions - rejected
    initial = int(census.tracked_cells.iloc[0])
    census["division_only_cell_budget"] = initial + census.cumulative_confirmed_real_divisions
    census["division_only_track_id_budget"] = (
        initial + 2 * census.cumulative_confirmed_real_divisions
    )
    accounting["tracker"] = "BFS"
    accounting["baseline_track_identifiers"] = accounting.track_identifiers.where(
        accounting.origin.eq("initial"), 0
    )
    accounting.loc[accounting.origin.eq("division_daughters"), "baseline_track_identifiers"] = (
        2 * int(census.cumulative_confirmed_real_divisions.iloc[-1])
    )
    hoct = original_accounting[original_accounting.tracker.eq("HOCT")].copy()
    hoct["baseline_track_identifiers"] = 0
    accounting = pd.concat([accounting, hoct], ignore_index=True)
    tp, fp = int(division_audit.confirmed_real_division.sum()), len(false_events)
    summary = pd.DataFrame(
        [
            dict(
                tracker="BFS",
                reviewed_rows=len(reviewed),
                newly_reviewed_divisions=int(reviewed.case_type.eq("division_candidate").sum()),
                predicted_divisions=len(division_audit),
                confirmed_real_divisions=tp,
                false_divisions=fp,
                division_precision=tp / (tp + fp),
                later_parentless_starts=int(reviewed.case_type.eq("new_id_without_parent").sum()),
                excluded_bead_ids=int(exclusions.annotation_class.eq("bead").sum()),
                excluded_debris_ids=int(exclusions.annotation_class.eq("apoptotic_debris").sum()),
                retained_parentless_fragment_ids=int(
                    (
                        (reviewed.case_type == "new_id_without_parent")
                        & (reviewed.effective_class == "segmentation_fragment")
                    ).sum()
                ),
                final_review_filtered_cells=int(census.tracked_cells.iloc[-1]),
                review_filtered_track_ids=int(census.cumulative_track_ids.iloc[-1]),
                confirmed_division_cell_budget=int(census.division_only_cell_budget.iloc[-1]),
                confirmed_division_track_id_budget=int(
                    census.division_only_track_id_budget.iloc[-1]
                ),
                scope=(
                    "Precision of all predicted binary divisions; "
                    "recall and whole-movie F1 not established"
                ),
                hoct_new_review="Incomplete; existing bead-filtered output retained",
            )
        ]
    )
    return (
        census,
        accounting,
        dict(
            completed_bfs_review=reviewed,
            bfs_division_prediction_audit=division_audit,
            review_field_warnings=warnings,
            reviewed_noncell_exclusions=exclusions,
            completed_review_summary=summary,
        ),
    )
