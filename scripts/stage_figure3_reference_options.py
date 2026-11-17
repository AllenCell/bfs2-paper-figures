"""Verify and stage the complete alternative-reference scores for portable plotting."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from score_matched_benchmark import digest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/figure3_reference_options_2026-09-23/matched_cpdino"),
    )
    args = p.parse_args()
    provenance = json.loads((args.source / "tables/provenance.json").read_text())
    assert provenance["predictions"] == 400 and provenance["self_comparisons"] == 50
    for name, checksum in provenance["outputs"].items():
        assert digest(args.source / "tables" / name) == checksum
    summary = pd.read_csv(args.source / "tables/stack_scores.csv")
    old = pd.read_csv(args.root / "analysis/stack_scores.csv")
    old = old[(old.figure == 3) & (old.variant == "cell_by_nuclei_expand")]
    keys = ["stack", "model", "input"]
    joined = summary.merge(old, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
    assert len(joined) == 400
    assert joined.prediction_sha256_new.eq(joined.prediction_sha256_old).all()
    assert joined.n_prediction_scored_new.eq(joined.n_prediction_scored_old).all()
    plans = {}
    for rid, group in summary.groupby("stack"):
        plan = json.loads((args.source / "scenes" / rid / "sources.json").read_text())
        plans[rid] = plan
        assert len(plan["cases"]) == 8
        assert group.reference_sha256.nunique() == 1
        assert group.reference_sha256.eq(plan["reference_sha256"]).all()
        ref = group[(group.model == "cpdino") & (group.input == "restored")].iloc[0]
        assert group.n_reference.eq(ref.n_prediction_scored).all()
        assert ref.prediction_sha256 == ref.reference_sha256
        prior_raw = json.loads(
            (args.root / "analysis/reference" / rid / "metadata.json").read_text()
        )
        assert group.raw_sha256.eq(prior_raw["raw_sha256"]).all()
    prior = pd.read_csv(args.root / "diagnostics/cross_model_agreement/scores.csv")
    prior = prior[prior.variant.eq("cell_by_nuclei_expand")]
    checks = []
    for row in prior.to_dict("records"):
        current = summary[
            (summary["stack"] == row["stack"])
            & (summary.model == "cpsam")
            & summary.input.eq("restored")
        ].iloc[0]
        assert current.prediction_sha256 == row["cpsam_sha256"]
        assert current.reference_sha256 == row["cpdino_sha256"]
        np.testing.assert_allclose(current.ap50, row["agreement_at_iou_05"], rtol=0, atol=1e-15)
        checks.append(dict(stack=row["stack"], matched_ap50=float(current.ap50)))
    args.output.mkdir(parents=True, exist_ok=True)
    for source in (args.source / "tables").iterdir():
        if source.is_file():
            shutil.copy2(source, args.output / source.name)
    write_json(args.output / "source_masks.json", plans)
    write_json(
        args.output / "validation.json",
        dict(
            comparisons=400,
            scenes=50,
            self_comparisons=50,
            all_prediction_hashes_match_historical_option=True,
            all_prediction_eligibility_counts_match=True,
            same_restored_cpdino_reference_for_every_model_and_input_within_scene=True,
            raw_image_hashes_match_historical_option=True,
            preexisting_reverse_direction_checks=checks,
            original_benchmark_preserved=True,
            inference_run=False,
            study_provenance=json.loads((args.source / "study_provenance.json").read_text()),
            outputs={p.name: digest(p) for p in args.output.glob("*.csv*")},
        ),
    )
    print("Staged 400 verified comparisons; both earlier saved controls agree exactly.")


if __name__ == "__main__":
    main()
