"""Stage complete, corrected Figure 4 data for portable CLI rendering."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from score_matched_benchmark import digest, local, write_json

from bfs_figures.library.visualize.matched_ablation import check_coverage


def stage(root):
    status = json.loads((root / "scoring_status.json").read_text())
    assert status["state"] == "complete" and status["primary_cases"] == 800
    scores = pd.read_csv(root / "tables/stack_scores.csv")
    assert check_coverage(scores)
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    assert scores.groupby("stack").n_reference.nunique().eq(1).all()
    assert scores.ap50.between(0, 1).all()
    repo = Path(__file__).resolve().parents[1]
    out = repo / "data/figure4_ablation_2026-09-23"
    out.mkdir(exist_ok=True)
    for path in (root / "tables").iterdir():
        shutil.copy2(path, out / path.name)
    correction = json.loads((root / "repairs/applied.json").read_text())
    write_json(out / "crop_corrections.json", correction)
    shutil.copy2(
        root / "repairs/F3-H-S10_full_field/original_tables/stack_scores.csv",
        out / "superseded_stack_scores.csv",
    )
    receipt_rows = []
    study = json.loads((root / "study.json").read_text())
    for job in study["jobs"]:
        if job.get("diagnostic"):
            continue
        for rid in job["records"]:
            p = local(job["project"]) / "runs"
            p = (
                p / rid / "result.json"
                if job["kind"] == "nuclei"
                else p / job["model"] / rid / "a3.09_p-6_normal/result.json"
            )
            d = json.loads(p.read_text())
            assert d["state"] == "complete"
            calls = d.get("eval_calls", [])
            # Nuclear workers record the checked engine in their engine receipt.
            if job["kind"] == "caax":
                assert len(calls) == 2 and all(c["engine"] == "TRTEngineModule" for c in calls)
            receipt_rows.append(
                dict(
                    stack=rid,
                    model=job["model"],
                    input=job["condition"],
                    receipt=str(p),
                    sha256=digest(p),
                    seconds=d["seconds"],
                )
            )
    assert len(receipt_rows) == 400
    write_json(out / "inference_receipts.json", receipt_rows)
    inventory = []
    for role, prefix in [("prediction", "prediction"), ("reference", "reference")]:
        for _, row in scores.iterrows():
            inventory.append(
                dict(
                    role=role,
                    stack=row["stack"],
                    model=row.model,
                    input=row.input,
                    path=row[prefix + "_path"],
                    sha256=row[prefix + "_sha256"],
                )
            )
    pd.DataFrame(inventory).to_csv(out / "mask_manifest.csv", index=False)
    write_json(
        out / "completion.json",
        dict(
            primary_cases=800,
            corrected_cases=8,
            reference_masks_unchanged=True,
            primary_inference_cases=400,
            additional_repair_inference_cases=8,
            reused_endpoint_cases=396,
            source_tables={p.name: digest(p) for p in (root / "tables").iterdir()},
            checkpoint_hashes=json.loads((root / "provenance/checkpoint_hashes.json").read_text()),
            original_crop_evidence=json.loads(
                (root / "diagnostics/F3-H-S10_roi_evidence.json").read_text()
            ),
        ),
    )
    print(json.dumps(dict(staged=str(out), cases=800, corrected_cases=8)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    stage(parser.parse_args().root)
