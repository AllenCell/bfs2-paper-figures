"""Validate all eight matched crop corrections, retain originals, and export scores."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import pandas as pd
from prepare_figure4_ablation import scientific_parameters
from score_figure4_ablation import export, score_case
from score_matched_benchmark import digest, local, write_json


def parameters(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


def finalize(root):
    target = root / "repairs/F3-H-S10_full_field"
    registered = json.loads((target / "registered.json").read_text())
    assert len(registered["cases"]) == 8
    assert all(local(c["receipt"]).exists() for c in registered["cases"])
    original = target / "original_tables"
    if not original.exists():
        shutil.copytree(root / "tables", original)
        shutil.copy2(root / "scoring_status.json", target / "original_scoring_status.json")
    baseline = pd.read_csv(original / "stack_scores.csv")
    record = next(
        r
        for r in json.loads((root / "study.json").read_text())["figure3"]["records"]
        if r["id"] == "F3-H-S10"
    )
    replacement_root = target / "scores"
    cases = []
    for case in registered["cases"]:
        project = local(case["project"])
        assert digest(project / "project.json") == case["project_sha256"]
        receipt = local(case["receipt"])
        done = json.loads(receipt.read_text())
        assert done["state"] == "complete" and done["input_condition"] == case["input"]
        assert done["files"]["cell"]["shape_zyx"] == record["shape_zyx"]
        assert done["files"]["cell"]["roundtrip_exact"]
        assert all(c["engine"] == "TRTEngineModule" for c in done["eval_calls"])
        row = baseline[
            (baseline["stack"] == case["stack"])
            & (baseline.model == case["model"])
            & (baseline.input == case["input"])
        ].iloc[0]
        old = scientific_parameters(
            parameters(local(row.prediction_path).parent / "processing_parameters.csv")
        )
        new = scientific_parameters(parameters(receipt.parent / "processing_parameters.csv"))
        delta = {
            k: {"old": old.get(k), "new": new.get(k)}
            for k in set(old) | set(new)
            if old.get(k) != new.get(k)
        }
        assert set(delta) == {"seg_roi_enable"}, delta
        assert new["seg_roi_enable"] == "false"
        plan = dict(
            model=case["model"],
            input=case["input"],
            mask="cell",
            receipt=str(receipt),
            receipt_sha256=digest(receipt),
        )
        score_case(replacement_root, record, plan)
        score = (
            replacement_root
            / "analysis/cases"
            / case["stack"]
            / case["model"]
            / case["input"]
            / "complete.json"
        )
        result = json.loads(score.read_text())["summary"]
        assert result["reference_sha256"] == row.reference_sha256
        assert result["n_reference"] == row.n_reference
        assert not result["empty_prediction"]
        cases.append(
            dict(
                case,
                score_receipt=str(score),
                score_receipt_sha256=digest(score),
                superseded_prediction_sha256=row.prediction_sha256,
                parameter_changes=delta,
                original_ap50=row.ap50,
                corrected_ap50=result["ap50"],
                corrected_recall05=result["recall05"],
            )
        )
        print(
            json.dumps(dict(model=case["model"], stage=case["input"], ap50=result["ap50"])),
            flush=True,
        )
    write_json(
        root / "repairs/applied.json",
        dict(
            state="applied",
            reason=registered["reason"],
            selection=registered["selection"],
            reference_unchanged=True,
            original_tables=str(original),
            cases=cases,
        ),
    )
    status = export(root)
    assert status["state"] == "complete" and status["primary_cases"] == 800
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    finalize(parser.parse_args().root)
