"""Inventory figure inputs and original acquisitions for a future S3 release.

No uploads, downloads or access-policy changes. Large local files are statted;
pass --hash-all to stream their full SHA-256. Prior hashes are reused only when
size and mtime_ns still match. Network/URL sources remain explicit unresolved
rows until a --locations JSON maps each source URI to a readable local file.

Every row also says where its source is kept now (archive_status, vast_path,
fms_s3_url), resolved through release/vast_path_map.tsv and
release/external_sources.tsv. --relocate-only refreshes just those columns in the
committed CSVs, without reading any source file.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from bfs_figures.library.data_locations import archive_path, load_archive_index, resolve

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_FIELDS = ["archive_status", "vast_path", "fms_s3_url"]
FIGURES = [
    *[f"figure_{n}" for n in range(1, 8)],
    *[f"supp_figure_{n}" for n in range(1, 15)],
    "graphical_abstract",
    "figure_3_montage",
    "figure_3_matched_review",
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def normalize(value):
    value = str(value).replace("\\", "/")
    if value.startswith(("https://", "http://")):
        return value
    if re.match(r"^[A-Za-z]:/", value):
        value = "/mnt/" + value[0].lower() + value[2:]
    prefix = "//" if value.startswith("//") else "/" if value.startswith("/") else ""
    return prefix + re.sub(r"/+", "/", value.lstrip("/"))


class Inventory:
    def __init__(self, plan, previous, hash_all=False, locations=None):
        self.plan = plan
        self.previous = previous
        self.hash_all = hash_all
        self.locations = locations or {}
        self.rows = {}
        self.gaps = []

    def add(self, source, figures, role, evidence, scope="", recorded_sha=""):
        source = normalize(source)
        key = hashlib.sha256(source.encode()).hexdigest()[:20]
        if source not in self.rows:
            self.rows[source] = dict(
                file_id=key,
                source_uri=source,
                figures=set(),
                roles=set(),
                evidence=set(),
                scope=set(),
                recorded_sha256=set(),
            )
        row = self.rows[source]
        row["figures"].update(figures)
        row["roles"].add(role)
        row["evidence"].add(str(evidence))
        if scope:
            row["scope"].add(scope)
        if recorded_sha and len(recorded_sha) == 64:
            row["recorded_sha256"].add(recorded_sha)
        return row

    def walk(self, obj, figures, role, evidence, keep_missing=False):
        """Follow explicit file paths in receipts, never infer filenames from prose.

        keep_missing keeps a path that is absent here, so materialize can report it
        unavailable (or resolve it through --locations) instead of dropping its row.
        """
        if isinstance(obj, list):
            for item in obj:
                self.walk(item, figures, role, evidence, keep_missing)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, str):
                    normalized = normalize(value)
                    if normalized.startswith(("/mnt/", "F:/", "C:/")) and "\n" not in value:
                        path = Path(normalized)
                        if path.is_file() or (keep_missing and not path.exists()):
                            checksum = (
                                obj.get("sha256", "")
                                if key in ("path", "source")
                                else obj.get(key.removesuffix("_path") + "_sha256", "")
                            )
                            self.add(value, figures, role, evidence, recorded_sha=checksum)
                elif isinstance(value, (dict, list)):
                    self.walk(value, figures, role, evidence, keep_missing)

    def materialize(self):
        output = []
        for i, (source, row) in enumerate(sorted(self.rows.items())):
            path = Path(self.locations.get(source, source))
            if not path.is_absolute() and not source.startswith(("http:", "https:", "//")):
                path = ROOT / path
            # Never attempt implicit SMB/network access. Locations must be explicit.
            accessible = (
                not source.startswith(("http:", "https:", "//")) or source in self.locations
            )
            exists = accessible and path.is_file()
            old = self.previous.get(source, {})
            size = path.stat().st_size if exists else ""
            mtime = path.stat().st_mtime_ns if exists else ""
            checksum = ""
            state = "unavailable_in_this_environment"
            present_dir = accessible and path.is_dir()
            if present_dir:
                # a container such as an OME-Zarr: present, sized, not content-hashed
                files, errors = [], []
                for parent, _, names in os.walk(path, onerror=errors.append):
                    # is_file() also drops dangling symlinks, which stat() would raise on
                    files.extend(f for f in (Path(parent, n) for n in names) if f.is_file())
                size = sum(p.stat().st_size for p in files)
                state = f"directory_present_{len(files)}_files"
                if errors:
                    # a partial count is not the container's size
                    state = f"directory_incomplete_{len(files)}_files_scanned"
                    self.gaps.append(
                        {
                            "kind": "directory_scan_failed",
                            "source": source,
                            "detail": ";".join(sorted(str(e) for e in errors)),
                        }
                    )
            if exists:
                if (
                    old.get("bytes") == str(size)
                    and old.get("mtime_ns") == str(mtime)
                    and old.get("sha256")
                ):
                    checksum, state = old["sha256"], "verified_cached_size_mtime"
                elif self.hash_all or size <= (16 << 20):
                    checksum, state = digest(path), "verified_full_content"
                else:
                    state = "pending_full_hash"
            if checksum and row["recorded_sha256"] and checksum not in row["recorded_sha256"]:
                state = "changed_since_recorded_receipt"
            if len(row["recorded_sha256"]) > 1:
                self.gaps.append(
                    {
                        "kind": "conflicting_historical_hashes",
                        "source": source,
                        "detail": ";".join(sorted(row["recorded_sha256"])),
                    }
                )
            is_raw = bool(
                row["roles"] & {"original_acquisition", "black_reference", "acquisition_input"}
            )
            name = Path(source).name
            category = "acquisitions" if is_raw else "analysis"
            object_key = f"{self.plan['proposed_key_prefix']}/{category}/{row['file_id']}/{name}"
            # A file in this repository is recorded by its repository path, so the
            # manifests do not depend on where the checkout that built them lived.
            local = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            output.append(
                {
                    **{k: ";".join(sorted(v)) if isinstance(v, set) else v for k, v in row.items()},
                    "local_path": str(local) if exists or present_dir else "",
                    "exists_local": exists or present_dir,
                    "bytes": size,
                    "mtime_ns": mtime,
                    "sha256": checksum,
                    "checksum_status": state,
                    "proposed_s3_key": object_key,
                    "destination_s3_uri": "",
                    "public_access_verified": False,
                }
            )
            if i % 500 == 0:
                print(f"Inventoried {i}/{len(self.rows)} files", flush=True)
        return output


ARCHIVE_INDEX = None


def archive_location(source):
    """Where a source is kept now; a repository file is kept by git."""
    source = str(source)
    if not source.startswith(("/", "//", "http://", "https://")) and not re.match(
        r"^[A-Za-z]:[\\/]", source
    ):
        return {"archive_status": "repository", "vast_path": "", "fms_s3_url": ""}
    location = resolve(source, ARCHIVE_INDEX)
    return {
        "archive_status": location.status,
        "vast_path": ";".join(location.vast),
        "fms_s3_url": location.s3,
    }


def with_archive_locations(rows):
    """Add or refresh the archive columns on rows that carry a source_uri."""
    return [
        {
            **{k: v for k, v in r.items() if k not in ARCHIVE_FIELDS},
            **archive_location(r["source_uri"]),
        }
        for r in rows
    ]


def archive_summary(rows):
    """Count rows by archive_status, for summary.json."""
    return dict(sorted(Counter(r["archive_status"] for r in rows).items()))


def relocate(output):
    """Refresh only the archive columns of an existing inventory."""
    paths = [
        output / "files.csv",
        output / "raw-acquisitions.csv",
        output / "acquisition-scenes.csv",
        *sorted((output / "by-figure").glob("*.csv")),
    ]
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        write_csv(path, with_archive_locations(rows))
        if path.name == "files.csv":
            files = rows
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["archive_status"] = archive_summary(with_archive_locations(files))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["archive_status"], indent=2))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# A committed figure input names the files it was made from. Keys and columns that
# name an earlier or superseded run, or where a committed copy came from, are not
# sources of the final figure.
HISTORICAL_KEYS = ("published", "superseded", "original", "previous", "old_", "before")
# Code (kept in git) and what a step wrote are not its sources.
NOT_SOURCE_WORDS = ("renderer", "script", "output")
NOT_A_SOURCE = {"source_path", "CUPY_CACHE_DIR"}
CODE_SUFFIXES = (".py", ".sh", ".ipynb")
# The earlier checkout of this repository; a file committed here is listed by its repository path.
OLD_CHECKOUT = "/mnt/c/Users/derekt/Documents/GitHub/bfs-paper-figures/"


def _source_key(key):
    lowered = key.lower()
    return (
        key not in NOT_A_SOURCE
        and not lowered.startswith(HISTORICAL_KEYS)
        and not any(word in lowered for word in NOT_SOURCE_WORDS)
    )


def _workstation_file(value):
    """The normalized path of an existing local workstation file, else None."""
    if not isinstance(value, str) or "\n" in value:
        return None
    normalized = normalize(value.strip())
    if not normalized.startswith("/mnt/") or normalized.endswith(CODE_SUFFIXES):
        return None
    if normalized.startswith(OLD_CHECKOUT) and (ROOT / normalized[len(OLD_CHECKOUT) :]).is_file():
        return None
    if Path(normalized).is_file():
        return normalized
    return None


def current_sources(inv, path, figures):
    """List the files a committed figure input names as its sources (role current_source)."""
    evidence = str(path.relative_to(ROOT))
    if path.suffix == ".json" and path.stat().st_size < (32 << 20):

        def walk(obj):
            if isinstance(obj, list):
                for item in obj:
                    walk(item)
            elif isinstance(obj, dict):
                for key, value in obj.items():
                    if not _source_key(key):
                        continue
                    source = _workstation_file(value)
                    if source:
                        sha = obj.get("sha256", "") if key in ("path", "source") else ""
                        sha = sha or obj.get(key.removesuffix("_path") + "_sha256", "")
                        inv.add(source, figures, "current_source", evidence, recorded_sha=sha)
                    elif isinstance(value, (dict, list)):
                        walk(value)

        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
    elif path.suffix == ".csv" and path.stat().st_size < (64 << 20):
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            columns = [
                c
                for c in reader.fieldnames or []
                if _source_key(c)
                and (c == "path" or c.endswith("_path") or c.startswith("source_"))
            ]
            if not columns:
                return
            for row in reader:
                for c in columns:
                    source = _workstation_file(row.get(c))
                    if source:
                        sha = (
                            row.get(c.removesuffix("path") + "sha256", "")
                            if c.endswith("path")
                            else ""
                        )
                        inv.add(source, figures, "current_source", evidence, recorded_sha=sha or "")


def build(args):
    plan = json.loads(args.plan.read_text())
    output = args.output
    previous = {}
    if (output / "files.csv").is_file():
        previous = {r["source_uri"]: r for r in csv.DictReader((output / "files.csv").open())}
    locations = (
        {normalize(k): v for k, v in json.loads(args.locations.read_text()).items()}
        if args.locations
        else {}
    )
    inv = Inventory(plan, previous, args.hash_all, locations)
    scenes = []
    for a in plan["acquisitions"]:
        # a plate imaged as one file per scene lists every file in source_uris
        uris = a.get("source_uris") or [a["source_uri"]]
        for uri in uris:
            inv.add(
                uri,
                a["figures"],
                a.get("source_role", "original_acquisition"),
                a["file_list"],
                a["scope"],
            )
        if a.get("black_reference_uri"):
            inv.add(a["black_reference_uri"], a["figures"], "black_reference", a["file_list"])
        inv.add(
            a["file_list"],
            a["figures"],
            "acquisition_file_list",
            "release/source-plan.json",
            a["scope"],
        )
        with Path(a["file_list"]).open(encoding="utf-8-sig") as f:
            records = list(csv.DictReader(f))
        wanted = {normalize(u) for u in uris}
        for r in records:
            if normalize(r["path"]) not in wanted:
                continue
            scenes.append(
                {
                    "acquisition_id": a["id"],
                    "figures": ";".join(a["figures"]),
                    "source_uri": normalize(r["path"]),
                    "scene_index": r.get("scene_index", ""),
                    "tp_start": r.get("tp_start", ""),
                    "tp_end": r.get("tp_end", ""),
                    "channels": r.get("channels", ""),
                    "source_file_list": a["file_list"],
                    "file_list_row_json": json.dumps(r, sort_keys=True),
                }
            )

    # Exact committed inputs for each canonical export. Publication records are
    # authoritative; do not silently substitute an unapproved scratch build.
    for fig in FIGURES:
        if fig == "figure_3_matched_review":
            continue
        record_path = ROOT / f"figures/provenance/{fig}.json"
        record = json.loads(record_path.read_text())["versions"][-1]
        for item in record["inputs"]:
            if item["path"].startswith("external:"):
                inv.gaps.append(
                    dict(kind="unresolved_published_input", source=item["path"], detail=fig)
                )
            else:
                inv.add(
                    item["path"], [fig], "committed_render_input", f"figures/provenance/{fig}.json"
                )
                current_sources(inv, ROOT / item["path"], [fig])

    for s in plan["selectors"]:
        print(f"Scanning {s['role']}: {s['root']}", flush=True)
        # network files cannot be globbed here, so they are listed one by one
        for source in s.get("sources", []):
            inv.add(source, s["figures"], s["role"], "release/source-plan.json", s["scope"])
        for pattern in s.get("patterns", []):
            source_root = Path(s["root"])
            if not source_root.is_absolute():
                source_root = ROOT / source_root
            paths = sorted(p for p in source_root.glob(pattern) if p.is_file())
            if not paths:
                inv.gaps.append(
                    dict(
                        kind="selector_no_matches",
                        source=s["root"] + "/" + pattern,
                        detail=";".join(s["figures"]),
                    )
                )
            for p in paths:
                source = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
                inv.add(source, s["figures"], s["role"], "release/source-plan.json", s["scope"])

    for rel, figures in [
        ("data/figure2_matched/metadata.json", ["figure_2"]),
        ("data/platform_examples/metadata.json", ["figure_1"]),
        # Figure S4 draws the Figure 3 S00 images and the masks of all four models
        ("data/figure3_matched_review/metadata.json", ["supp_figure_4"]),
        ("data/figure3_matched_review/alternative_models.json", ["supp_figure_4"]),
    ]:
        inv.walk(
            json.loads((ROOT / rel).read_text()),
            figures,
            "image_panel_source",
            rel,
            keep_missing=True,
        )

    # The matched Figure 2/3 benchmark as the final figures use it. Every mask was
    # regenerated on BFS main defadd9e6 (republish_v5) and rescored; the committed
    # tables name those masks and their references, and the current-sources pass
    # below lists them. From the September study the republish still reads only its
    # definition, checkpoints, input images, the current case receipts (it rewrites
    # them to point at the new masks), the reference metadata and, for Figure 3,
    # the cross-model agreement scores. The September masks, references, other
    # receipts, scoring caches, job projects and repairs are superseded: they are
    # not listed, so they are not staged for release.
    study_path = ROOT / "data/matched_benchmark_complete_2026-09-22/study.json"
    study = json.loads(study_path.read_text())
    benchmark = Path(args.benchmark_root)
    current_receipt = {2: "nuclei", 3: "cell_by_nuclei_expand"}
    for num, fig in [(2, "figure_2"), (3, "figure_3_matched_review")]:
        inv.add(study_path.relative_to(ROOT), [fig], "study_definition", "matched benchmark")
        print(f"Reading complete matched Figure {num} receipts", flush=True)
        data = study[f"figure{num}"]
        for model, path in data["models"].items():
            inv.add(
                path,
                [fig],
                "fine_tuned_checkpoint",
                str(study_path.relative_to(ROOT)),
                model,
                data["model_sha256"][model],
            )
        for r in data["records"]:
            for name, layer in r["layers"].items():
                if name in ("raw_image", "h2b_denoised", "caax_denoised", "h2b_raw", "caax_raw"):
                    inv.add(
                        layer["path"],
                        [fig],
                        "processed_image",
                        str(study_path.relative_to(ROOT)),
                        r["id"] + ":" + name,
                    )
        for p in sorted((benchmark / "analysis/reference").glob(f"F{num}-*/metadata.json")):
            inv.add(p, [fig], "reference_scoring_cache", "read by the republish assembly")
        name = current_receipt[num]
        casefiles = sorted(
            (benchmark / "analysis/cases").glob(f"F{num}-*/*/*/{name}/complete.json")
        )
        if not casefiles:
            inv.gaps.append(dict(kind="missing_case_receipts", source=str(benchmark), detail=fig))
        for p in casefiles:
            inv.add(p, [fig], "scoring_record", "read by the republish assembly")
        if num == 3:
            inv.add(
                benchmark / "diagnostics/cross_model_agreement/scores.csv",
                [fig],
                "complete_analysis_table",
                "read by the republish assembly",
            )

    # What each republished case read: its settings, input image and checkpoint.
    republish = Path(args.republish_root)
    evidence = "republish_v5 case table"
    with (republish / "fig2/cases.csv").open(encoding="utf-8", newline="") as f:
        for c in csv.DictReader(f):
            figs = ["figure_2", "supp_figure_2"]
            inv.add(c["published_params_csv"], figs, "inference_settings", evidence)
            inv.add(
                c["input_path"], figs, "processed_image", evidence, recorded_sha=c["input_sha256"]
            )
            inv.add(
                c["checkpoint"],
                figs,
                "fine_tuned_checkpoint",
                evidence,
                recorded_sha=c["checkpoint_sha256"],
            )
    with (republish / "fig3/tools/cases.jsonl").open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            figs = ["figure_3", "figure_3_matched_review", "supp_figure_4"]
            inv.add(c["params"], figs, "inference_settings", evidence)
    # A Figure 4 case is built from its published job's project.json (records and base_params)
    for case_file in sorted(republish.glob("fig4/fig4_*/case.json")):
        c = json.loads(case_file.read_text(encoding="utf-8"))
        for source in c["sources"]:
            job = Path(normalize(source))
            inv.add(
                job / "project.json", ["figure_4", "supp_figure_6"], "inference_settings", evidence
            )

    # Figure S5's perimeter rescore finds each reviewed cell in the regenerated masks by matching
    # it in the original reference mask its review was drawn on (eight masks).
    rescore = ROOT / "reviews/perimeter-rescore-defadd9e6-2026-10-30"
    for manifest in sorted(rescore.glob("round*/manifest.json")):
        for case in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
            paths = case["source_paths"]
            paths = ast.literal_eval(paths) if isinstance(paths, str) else paths
            inv.add(
                paths["reference"],
                ["supp_figure_5"],
                "reference_mask",
                "read by scripts/rescore_perimeter_human_masks.py",
            )

    # Figure S3 rescores Figure 2's saved masks on eight of its stacks against the
    # restored image: list exactly those images, references and predictions.
    boundary = "data/boundary_alignment_2026-10-15/figure2/provenance.json"
    s3_stacks = set(json.loads((ROOT / boundary).read_text())["stacks"])
    for r in study["figure2"]["records"]:
        if r["id"] in s3_stacks:
            for name in ("raw_image", "h2b_denoised"):
                inv.add(
                    r["layers"][name]["path"],
                    ["supp_figure_3"],
                    "processed_image",
                    str(study_path.relative_to(ROOT)),
                    r["id"] + ":" + name,
                )
    scores = "data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
    with (ROOT / scores).open(encoding="utf-8") as f:
        scored = [r for r in csv.DictReader(f) if r["stack"] in s3_stacks]
    assert {r["stack"] for r in scored} == s3_stacks, "S3 stacks missing from Figure 2 scores"
    for r in scored:
        inv.add(
            r["reference_path"],
            ["supp_figure_3"],
            "reference_mask",
            scores,
            r["stack"],
            r["reference_sha256"],
        )
        inv.add(
            r["prediction_path"],
            ["supp_figure_3"],
            "scored_prediction_or_run_evidence",
            scores,
            f"{r['stack']}:{r['model']}:{r['input']}",
            r["prediction_sha256"],
        )

    rows = with_archive_locations(inv.materialize())
    scenes = with_archive_locations(scenes)
    write_csv(output / "files.csv", rows)
    raw = [
        r
        for r in rows
        if set(r["roles"].split(";"))
        & {"original_acquisition", "black_reference", "acquisition_input"}
    ]
    write_csv(output / "raw-acquisitions.csv", raw)
    write_csv(output / "acquisition-scenes.csv", scenes)
    summaries = []
    for fig in FIGURES:
        subset = [r for r in rows if fig in r["figures"].split(";")]
        assert subset, fig
        assert any(
            set(r["roles"].split(";")) & {"original_acquisition", "acquisition_input"}
            for r in subset
        ), fig
        write_csv(output / "by-figure" / f"{fig}.csv", subset)
        summaries.append(
            dict(
                figure=fig,
                files=len(subset),
                local_bytes=sum(int(r["bytes"] or 0) for r in subset),
                original_containers=sum("original_acquisition" in r["roles"] for r in subset),
                unavailable=sum(not r["exists_local"] for r in subset),
                pending_hash=sum(r["checksum_status"] == "pending_full_hash" for r in subset),
            )
        )
    write_csv(output / "figure-summary.csv", summaries)
    write_csv(output / "gaps.csv", inv.gaps, ["kind", "source", "detail"])
    summary = dict(
        unique_files=len(rows),
        local_bytes=sum(int(r["bytes"] or 0) for r in rows),
        original_containers=sum("original_acquisition" in r["roles"] for r in rows),
        black_reference_files=sum("black_reference" in r["roles"] for r in rows),
        hash_status={
            s: sum(r["checksum_status"] == s for r in rows)
            for s in sorted({r["checksum_status"] for r in rows})
        },
        gaps=len(inv.gaps),
        archive_status=archive_summary(rows),
        figures=summaries,
        known_gaps=plan["known_gaps"],
        upload_performed=False,
        destination_bucket=None,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("figures", "known_gaps")}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "release/source-plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "release/manifests")
    parser.add_argument(
        "--benchmark-root",
        default=str(
            archive_path(
                "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921"
            )
        ),
        help="the matched benchmark run (complete on the workstation; its figure files archived)",
    )
    parser.add_argument(
        "--republish-root",
        default=str(
            archive_path(
                "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/regen_run_outputs/"
                "BFS_repro_main_20261027/republish_v5"
            )
        ),
        help="the republish_v5 run Figures 2-4 draw (its case tables name each case's inputs)",
    )
    parser.add_argument("--hash-all", action="store_true")
    parser.add_argument(
        "--locations",
        type=Path,
        help="JSON mapping original source URI to mounted/downloaded local path",
    )
    parser.add_argument(
        "--archive-index",
        type=Path,
        help="the archive's per-file 00_index/path_map.tsv, to settle each file exactly",
    )
    parser.add_argument(
        "--relocate-only",
        action="store_true",
        help="only refresh the archive columns of the existing CSVs in --output",
    )
    args = parser.parse_args()
    if args.archive_index:
        ARCHIVE_INDEX = load_archive_index(args.archive_index)
    if args.relocate_only:
        relocate(args.output)
    else:
        build(args)
