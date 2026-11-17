"""Export complete matched-benchmark tables and the exact inputs to the plot helpers."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from render_matched_benchmark import panel_tables
from score_matched_benchmark import digest, write_json


def export(root, destination):
    status = json.loads((root / "analysis/status.json").read_text())
    assert status["state"] == "complete" and status["completed_prediction_cases"] == 800
    assert not status["pending_input_corrections"]
    study_hash = digest(root / "study.json")
    names = ["stack_scores.csv", "ap_per_stack.csv", "model_summary.csv", "old_vs_new_ap50.csv"]
    source_hashes = {name: digest(root / "analysis" / name) for name in names}
    scores = pd.read_csv(root / "analysis/stack_scores.csv")
    ap = pd.read_csv(root / "analysis/ap_per_stack.csv")
    assert len(scores) == 1900
    frames = []
    for row in scores.to_dict("records"):
        path = root / "analysis/cases" / row["stack"] / row["model"] / row["input"] / row["variant"]
        receipt = json.loads((path / "complete.json").read_text())
        assert receipt["prediction_sha256"] == row["prediction_sha256"]
        assert receipt["reference_sha256"] == row["reference_sha256"]
        frame = pd.read_csv(path / "objects.csv")
        assert len(frame) == row["n_reference"]
        frames.append(frame)
    objects = pd.concat(frames, ignore_index=True)
    assert len(objects) == 739738
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(root / "analysis" / name, destination / name)
    objects.to_csv(destination / "reference_object_scores.csv.gz", index=False, compression="gzip")
    counts = []
    for number in [2, 3]:
        for variant in ["nuclei"] if number == 2 else ["before", "cell_by_nuclei_expand"]:
            a, curves, cnr = panel_tables(
                ap[(ap.figure == number) & (ap.variant == variant)],
                objects[(objects.figure == number) & (objects.variant == variant)],
            )
            for name, table in [("ap", a), ("depth_and_cnr", curves), ("cnr_depth_facets", cnr)]:
                filename = f"figure_{number}_{variant}_{name}.csv"
                table.to_csv(destination / filename, index=False)
                counts.append(dict(file=filename, rows=len(table)))
    assert digest(root / "study.json") == study_hash
    assert all(digest(root / "analysis" / n) == h for n, h in source_hashes.items())
    write_json(
        destination / "table_export_provenance.json",
        dict(
            primary_cases=800,
            scored_mask_variants=1900,
            reference_object_rows=len(objects),
            source_root=str(root),
            source_study_sha256=study_hash,
            source_tables=source_hashes,
            plot_tables=counts,
            outputs={p.name: digest(p) for p in destination.glob("*.csv*")},
            note=(
                "Plot tables come from the same helper used by the verified renderer. "
                "Object scores include historical controls and unchanged retained reference IDs. "
                "These are model-assisted reference comparisons, not independent accuracy."
            ),
        ),
    )
    print(
        f"Exported {len(objects):,} reference-object rows and {len(counts)} plotted input tables."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.out)
