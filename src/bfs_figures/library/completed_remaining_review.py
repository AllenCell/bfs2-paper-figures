"""Frozen final link/terminal verdicts and a complete per-case annotation ledger."""

from __future__ import annotations

import hashlib
import json
import re

import pandas as pd

from bfs_figures.library.completed_lattice_review import ids
from bfs_figures.library.lattice_tracking import DATA
from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

REVIEW = "completed_remaining_review"


def validate_remaining(review, template, runs):
    if not review.case_id.is_unique or set(review.case_id) != set(template.case_id):
        raise ValueError("Remaining review must cover each of the original cases exactly once")
    original = template.set_index("case_id")
    terminals = []
    for row in review.to_dict("records"):
        case = original.loc[row["case_id"]]
        for field in (
            "tracker",
            "case_type",
            "timepoint",
            "track_ids",
            "mask_label",
            "z",
            "y",
            "x",
        ):
            left, right = str(row[field]), str(case[field])
            match = (
                float(left) == float(right)
                if field in {"timepoint", "mask_label", "z", "y", "x"}
                else left == right
            )
            if not match:
                raise ValueError(f"Remaining review identity changed: {row['case_id']} / {field}")
        verdict = row["verdict"].strip().lower()
        if verdict not in {"good", "bad"}:
            raise ValueError(f"Unresolved remaining case: {row['case_id']}")
        if row["tracker"] != "BFS":
            continue
        if row["case_type"] != "terminal_track" or not row["annotation_class"].strip():
            raise ValueError("Terminal outcome requires a biological or tracking class")
        tid = ids(row["track_ids"])[0]
        records = runs["BFS"]["tracks"][str(tid)]
        last = max(int(r["timepoint"]) for r in records)
        if last != int(row["timepoint"]) or any(r.get("children_ids") for r in records):
            raise ValueError("Terminal verdict differs from archived track ending")
        category = row["annotation_class"].strip()
        death = verdict == "good" and category in {"apoptosis", "apoptotic_debris"}
        if verdict == "good" and category not in {
            "apoptosis",
            "apoptotic_debris",
            "left_field_of_view",
        }:
            raise ValueError("Good terminal verdict requires a biological ending")
        if verdict == "bad" and category == "apoptosis":
            raise ValueError("Bad terminal verdict conflicts with confirmed apoptosis")
        if death and not re.search(r"apopto", row["notes"], re.I):
            raise ValueError(
                "Apoptosis budget requires an explicit distinct-cell death interpretation"
            )
        terminals.append(
            {
                **row,
                "effective_verdict": verdict,
                "effective_class": "apoptosis" if death else category,
                "distinct_confirmed_apoptosis": death,
                "last_observed_timepoint": last,
                "absent_from_timepoint": last + 1,
                "whole_track_excluded": False,
                "time_basis": "First absent frame; exact biological death onset not annotated",
            }
        )
    terminal = pd.DataFrame(terminals)
    if len(terminal) != 6 or not terminal.track_ids.is_unique:
        raise ValueError("Terminal coverage must include six distinct tracks")
    return terminal


def load_remaining(runs):
    folder = repo_root() / DATA / REVIEW
    receipt_path = folder / "receipt.json"
    record_read(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    tables = {}
    for name, sha in receipt["sha256"].items():
        path = folder / name
        record_read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Remaining review hash differs from frozen receipt")
        tables[name] = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name, sha in receipt["tracking_archive_sha256"].items():
        path = folder.parent / name
        record_read(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Remaining review refers to a different tracking archive")
    terminal = validate_remaining(tables["annotations.csv"], tables["template.csv"], runs)
    return tables["annotations.csv"], tables["template.csv"], terminal


def full_annotation_tables(
    coverage, runs, bfs_review, hoct_review, bfs_audit, hoct_audit, deduplication, terminals
):
    """Preserve human fields separately from prior event-window/biological transfers."""
    explicit = pd.concat([bfs_review, hoct_review], ignore_index=True).fillna("")
    rows = []
    for case in coverage.to_dict("records"):
        tracker, key = case["tracker"], case["case_id"]
        human = explicit[explicit.tracker.eq(tracker) & explicit.case_id.eq(key)]
        if len(human) > 1:
            raise ValueError("Repeated human verdict in full annotation table")
        row = {
            **case,
            "verdict": "",
            "annotation_class": "",
            "notes": "",
            "review_basis": "",
            "effective_verdict": "",
            "effective_class": "",
        }
        if not human.empty:
            row.update(human.iloc[0].to_dict())
            row["review_basis"] = "Direct saved author verdict"
        if case["case_type"] == "division_candidate":
            audit = bfs_audit if tracker == "BFS" else hoct_audit
            item = audit.set_index("case_id").loc[key]
            good = (
                bool(item.confirmed_real_division)
                if tracker == "BFS"
                else item.outcome in {"confirmed_event", "matched_confirmed_event"}
            )
            row["effective_verdict"] = "good" if good else "bad"
            if not row["review_basis"]:
                row["review_basis"] = str(item.evidence)
            if not row["effective_class"]:
                row["effective_class"] = "real_division" if good else "reviewed_non_division"
            row["prediction_outcome"] = "true_positive" if good else "false_positive"
            tid = int(re.search(r":parent(\d+):", key).group(1))
            born = int(re.match(r"T(\d+):", key).group(1))
            record = max(
                (r for r in runs[tracker]["tracks"][str(tid)] if int(r["timepoint"]) < born),
                key=lambda r: int(r["timepoint"]),
            )
        else:
            tid = int(re.search(r":unlinked(\d+)$", key).group(1))
            record = min(runs[tracker]["tracks"][str(tid)], key=lambda r: int(r["timepoint"]))
            if human.empty:
                transfer = deduplication[deduplication.case_id.eq(key)]
                if (
                    len(transfer) != 1
                    or transfer.iloc[0].disposition != "already_biologically_reviewed_in_BFS"
                ):
                    raise ValueError("Full parentless table lacks biological review evidence")
                row["effective_class"] = transfer.iloc[0].biological_class
                row["review_basis"] = (
                    "Reciprocal BFS biological review transfer; not a link verdict"
                )
        row.update(track_id=tid, timepoint=int(record["timepoint"]))
        if not row.get("track_ids", ""):
            children = sorted(
                {
                    int(c)
                    for r in runs[tracker]["tracks"][str(tid)]
                    for c in r.get("children_ids", [])
                }
            )
            row["track_ids"] = " ".join(map(str, [tid, *children]))
        if not row.get("mask_label", ""):
            row["mask_label"] = record.get("mask_label", tid)
        row.update(zip(("z", "y", "x"), record["centroid"], strict=True))
        # Supplied corrected IDs are retained, never interpreted in the wrong namespace.
        row["review_status"] = (
            "Resolved biological review"
            if case["case_type"] == "new_id_without_parent"
            else "Resolved division outcome"
        )
        row["corrected_ids_applied_to_lineage"] = False
        row["correction_id_namespace"] = (
            "BFS"
            if re.search(r"\bbfs\b", str(row["notes"]), re.I)
            else "Unspecified"
            if row.get("confirmed_parent_track_id", "")
            else ""
        )
        rows.append(row)
    frame = pd.concat(
        [
            pd.DataFrame(rows),
            terminals.assign(
                review_basis="Direct terminal author verdict",
                review_status="Resolved terminal outcome",
            ),
        ],
        ignore_index=True,
    ).fillna("")
    if frame.duplicated(["tracker", "case_id"]).any() or len(frame) != len(coverage) + len(
        terminals
    ):
        raise ValueError("Full annotation ledger repeats or omits cases")
    return {
        "full_annotation_table": frame,
        "full_bfs_annotation_table": frame[frame.tracker.eq("BFS")].copy(),
        "full_hoct_annotation_table": frame[frame.tracker.eq("HOCT")].copy(),
    }
