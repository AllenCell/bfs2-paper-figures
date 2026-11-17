"""Generate the supplementary tables as markdown and Excel.

The author-confirmed allowance is fourteen supplementary figures, with tables
counted separately. Long tables are provided as Excel files as well as CSV.

#production #tables

## Example usage

```bash
bfs-figures build-supp-tables
```
"""

from __future__ import annotations

import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from bfs_figures.library.data import read_csv
from bfs_figures.library.provenance import source_commit_time
from bfs_figures.settings.panels import repo_root

OUTPUT_DIR = repo_root() / "results" / "supp_tables"


def workbook_time() -> datetime:
    """The sources' commit time (UTC, naive), so an unchanged checkout writes the same workbook."""
    text = source_commit_time(repo_root())
    if not text:
        return datetime(1980, 1, 1)
    return datetime.fromisoformat(text).astimezone(UTC).replace(tzinfo=None)


def freeze_zip(path: Path, when: datetime) -> None:
    """Rewrite a workbook with every zip entry and document date stamped ``when``.

    openpyxl stamps each entry with the wall clock and the platform it ran on, and sets the
    workbook's modified date to the time of saving whatever it was given, so two builds of
    identical sheets would otherwise differ byte for byte.
    """
    stamp = when.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    with zipfile.ZipFile(path) as source:
        entries = [(info, source.read(info)) for info in source.infolist()]
    entries = [
        (
            info,
            re.sub(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*", rb"\g<1>" + stamp, data)
            if info.filename == "docProps/core.xml"
            else data,
        )
        for info, data in entries
    ]
    staged = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(staged, "w") as target:
        for info, data in entries:
            entry = zipfile.ZipInfo(info.filename, date_time=when.timetuple()[:6])
            entry.compress_type = info.compress_type
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            target.writestr(entry, data)
    staged.replace(path)


TITLES = {
    "S1": "Table S1. Matched segmentation evaluation context, related to Figures 2 and 3.",
    "S2": "Table S2. Per-scene model and preprocessing scores, related to Figures 2 to 4.",
    "S3": "Table S3. Reviewed tracking metrics and endpoint accounting, related to Figure 5.",
    "S4": "Table S4. Throughput and scaling measurements, related to Figures 1 and 5.",
    "S5": "Table S5. BFS2 capabilities and the evidence provided in this study, related to Figure 1.",
}


# The training_set.csv beside each figure's checkpoints: Figure 2's lists 23 high-irradiance
# nuclear volumes without S4 and S13; Figure 3's lists a different 23, without S04 and S12,
# whose labels were BFS cell segmentations (masks-dir in its training_command.txt).
TRAINING = {
    2: "23 high-irradiance nuclear volumes supplied training slices; not fully held out",
    3: (
        "23 high-irradiance cell volumes (all but S04 and S12) supplied training slices "
        "labelled with BFS cell masks; not fully held out"
    ),
}


def table_s1() -> pd.DataFrame:
    """Keep benchmark reference and training differences visible without a false ranking."""
    rows = []
    for number, compartment in ((2, "H2B nuclei"), (3, "CAAX/H2B cells")):
        frame = read_csv(
            f"figure{number}_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
        )
        independent = frame[~frame.model.eq("cpdino")]
        for (power, condition), group in independent.groupby(["power", "input"]):
            means = group.groupby("model").ap50.mean()
            rows.append(
                dict(
                    figure=number,
                    compartment=compartment,
                    irradiance=power,
                    input=condition,
                    scenes=group["stack"].nunique(),
                    nonreference_models=means.size,
                    ap50_min=means.min(),
                    ap50_max=means.max(),
                    reference="restored fine-tuned cpdino",
                    interpretation="Model-derived agreement; cpdino self-reference omitted from range",
                    training=TRAINING[number],
                )
            )
    return pd.DataFrame(rows)


def table_s2() -> pd.DataFrame:
    """Current per-scene scores, including all stages of the Figure 4 ablation."""
    parts = []
    for number in (2, 3):
        data = read_csv(
            f"figure{number}_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
        )
        data.insert(0, "experiment", f"Figure {number} matched benchmark")
        parts.append(data)
    data = read_csv("figure4_ablation_2026-09-23/stack_scores.csv")
    data.insert(0, "experiment", "Figure 4 preprocessing ablation")
    parts.append(data)
    combined = pd.concat(parts, ignore_index=True)
    # Content hashes are portable; absolute workstation paths remain in source receipts.
    combined = combined.drop(columns=[c for c in combined if c.endswith("_path")])
    return combined.sort_values(["experiment", "figure", "power", "model", "input", "stack"])


def table_s3() -> pd.DataFrame:
    """Current Figure 5 results with explicitly marked historical comparisons."""
    base = "lattice_tracking_2026-10-06"
    current = f"{base}/rejoin_fix_full_2026-10-22"
    metrics = read_csv(f"{current}/comparison_metrics.csv")
    balance = read_csv(f"{base}/review_update_2026-10-21/comparison_population_balance.csv")
    for tracker, folder in (
        ("BFS merge fix", "merge_fix_full_2026-10-21"),
        ("BFS rejoin fix", "rejoin_fix_full_2026-10-22"),
    ):
        census = read_csv(f"{base}/{folder}/candidate_census.csv")
        accounts = read_csv(f"{base}/{folder}/candidate_accounting.csv")
        first, last = census.iloc[0], census.iloc[-1]
        row = dict(
            tracker=tracker,
            initial_cells=int(first.tracked_cells),
            predicted_divisions=int(last.cumulative_predicted_divisions),
            later_starts_without_parent=int(last.cumulative_later_parentless_starts),
            ends_without_children=int(last.cumulative_ends_without_children),
            final_cells=int(last.tracked_cells),
            track_ids=int(accounts.track_identifiers.sum()),
            object_frame_observations=int(census.tracked_cells.sum()),
        )
        balance = pd.concat([balance, pd.DataFrame([row])], ignore_index=True)
    result = metrics.merge(
        balance, on="tracker", suffixes=("", "_accounting"), validate="one_to_one"
    )
    assert len(result) == len(metrics) == len(balance)
    assert (
        result.initial_cells
        + result.predicted_divisions
        + result.later_starts_without_parent
        - result.ends_without_children
        == result.final_cells
    ).all()
    result["shown_in_figure_5"] = result.tracker.isin(["BFS rejoin fix", "HOCT"])
    return result


def table_s4() -> pd.DataFrame:
    """Measured throughput and scaling, retaining status and exclusion flags."""
    from bfs_figures.library.performance_scaling import segmentation_points, tracking_points

    frames = []
    for name, data in (
        ("Single-stack throughput", read_csv("performance/results.csv")),
        ("Tracking scaling", tracking_points()),
        ("Segmentation scaling", segmentation_points()),
        ("Masks-only CPU tracking", read_csv("tracking_ooc_2026-10-22/points.csv")),
        ("GPU object ladder", read_csv("tracking_fresh_2026-10-24/ladder.csv")),
        ("Out-of-core tracking 2026-10-24", read_csv("tracking_fresh_2026-10-24/points.csv")),
        (
            "In-RAM versus out-of-core identity",
            read_csv("tracking_fresh_2026-10-24/identity_gate.csv"),
        ),
        (
            "TensorRT rebuild reproducibility",
            read_csv("trt_reproducibility_2026-10-22/comparisons.csv"),
        ),
    ):
        data = data.copy()
        data.insert(0, "experiment", name)
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def table_s5() -> pd.DataFrame:
    """The capability table, transcribed verbatim from the final manuscript's Table S5."""
    return read_csv("table_s5/capabilities.csv", dtype=str, keep_default_na=False)


BUILDERS = {"S1": table_s1, "S2": table_s2, "S3": table_s3, "S4": table_s4, "S5": table_s5}


def main() -> str:
    """Write every supplementary table as markdown, and one Excel workbook."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {key: builder() for key, builder in BUILDERS.items()}
    for key, frame in tables.items():
        frame.to_csv(OUTPUT_DIR / f"table_{key}.csv", index=False)

    lines = ["# Supplementary Tables", ""]
    for key, frame in tables.items():
        lines += [f"## {TITLES[key]}", ""]
        # A table past three pages ships as Excel per CRM; markdown then carries
        # a pointer rather than fifteen pages of rows.
        if len(frame) > 60:
            lines += [
                f"{len(frame):,} rows, supplied as a separate Excel file "
                f"(`supplementary_tables.xlsx`, sheet `{key}`) per journal policy.",
                "",
                "First ten rows:",
                "",
                frame.head(10).to_markdown(index=False),
                "",
            ]
        else:
            lines += [frame.to_markdown(index=False), ""]

    markdown = OUTPUT_DIR / "supplementary_tables.md"
    markdown.write_text("\n".join(lines), encoding="utf-8")

    workbook = OUTPUT_DIR / "supplementary_tables.xlsx"
    when = workbook_time()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for key, frame in tables.items():
            frame.to_excel(writer, sheet_name=key, index=False)
    freeze_zip(workbook, when)

    sizes = ", ".join(f"{k} ({len(v)} rows)" for k, v in tables.items())
    return f"wrote {sizes} to {markdown.name} and {workbook.name} in {OUTPUT_DIR}"


if __name__ == "__main__":
    print(main())
