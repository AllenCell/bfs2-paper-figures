"""Derive paired changes from the existing, reviewed CAAX boundary measurements."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from bfs_figures.library.visualize.boundary_paired import paired_changes, stack_summary

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz"
DEST = ROOT / "data/boundary_paired_2026-10-22"


def write(source: Path, dest: Path, source_name: str) -> pd.DataFrame:
    """Write the paired-change tables for ``source`` (a figure3 reference_objects table)
    into ``dest``; ``source_name`` is the source's ``data/`` path recorded in provenance."""
    source_table = pd.read_csv(source)
    pairs = paired_changes(source_table)
    coverage = (
        source_table[source_table.scoring.eq("restored_image") & source_table.input.eq("raw")]
        .groupby(["power", "model"])
        .agg(reference_rows=("gt_label", "size"), paired_rows=("paired", "sum"))
    )
    coverage["unpaired_rows"] = coverage.reference_rows - coverage.paired_rows
    stacks = stack_summary(pairs)
    dest.mkdir(exist_ok=True)
    coverage.to_csv(dest / "pairing_coverage.csv")
    pairs.to_csv(
        dest / "object_pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    stacks.to_csv(dest / "stack_summary.csv", index=False)
    summary = stacks.groupby(["metric", "power", "model"], as_index=False).agg(
        n_stacks=("stack", "size"),
        n_pairs=("n_pairs", "sum"),
        median_stack_delta=("delta_median", "median"),
        min_stack_delta=("delta_median", "min"),
        max_stack_delta=("delta_median", "max"),
    )
    summary.to_csv(dest / "summary.csv", index=False)
    audit = dict(
        source=source_name,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        sign="restored minus raw, same reference object/model/stack",
        scoring="same restored-image ridge map",
        replication=(
            "four stacks per irradiance; median of within-object changes per stack; "
            "no pooled-cell significance test"
        ),
        missing=(
            "Each metric requires finite measurements in both inputs. Counts are per metric; "
            "objects touching the field edge lack roughness."
        ),
        scope=(
            "Matched reference objects detected/scored in both inputs only; missing detections "
            "are outside this conditional boundary analysis. Reference matches need not be "
            "one-to-one with predictions."
        ),
    )
    (dest / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    return summary


def main():
    summary = write(SOURCE, DEST, str(SOURCE.relative_to(ROOT)))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
