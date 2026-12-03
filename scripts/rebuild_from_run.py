"""Rebuild the figures a regeneration run feeds, and compare them with the published figures.

    uv run python scripts/rebuild_from_run.py <run folder> [<run folder> ...]
        [--figures figure_2 supp_figure_2] [--out <folder>] [--against <ref>] [--dry-run]

A run folder is what BFS's reproducibility tools deliver (``beaker_run.py collect``
or ``repro_out.py run``): local, on the VAST mount, or a UNC path such as
``\\\\allen\\aics\\bfs\\BFS_paper_2026_not_released\\reproduction_runs\\<run>``. Its
``figures_stage/`` (``stage/`` in the older workstation runs) holds the data the
figures read, laid out like ``data/<dataset>/``.

1. Each run's staged files are checked against the checksums it recorded, and
   every staged file must be a ``data/`` path a manifest declares.
2. The figures are the ones whose published provenance read a staged dataset
   (or ``--figures``). Tables S1-S5 are rebuilt too and kept when they read one.
3. The figures are built in a separate detached worktree of this repository at
   HEAD, with the staged files copied over its ``data/``; this checkout is never
   written. Each build's provenance names the runs (``regen_runs``).
4. Each rebuilt PDF is compared with the published one at ``--against``: bytes,
   bytes without PDF dates and ids, and pixels of every page at 144 dpi, with a
   difference image for each page that differs. Inputs are compared by checksum
   with what the published figure read, and changed tables cell by cell.
5. The output folder gets the rebuilt PDFs and previews, the diffs,
   ``rebuild.json``, ``SHA256SUMS`` and ``FIGURE_REBUILD_REPORT.md``, which links
   each figure to its run's ``REGEN_REPORT.md`` and Beaker workload and job.

The default output is ``<run>/figures_rebuild/`` for one run and
``<parent of the first run>/<YYYYMMDD>_figures_rebuild/`` for several; ``--out``
chooses another. An existing non-empty output folder is never written into. A
UNC output is written locally first and copied with robocopy (only adding files).

Exit status: 0 when every figure built and was compared, 1 on a build failure,
3 with ``--fail-on-diff`` when a figure differs from the published one.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from bfs_figures.library import regen
from bfs_figures.library.regen_compare import (
    csv_diff,
    pdf_diff,
    sha256,
    tiff_diff,
    workbook_diff,
)

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/AllenCell/bfs2-paper-figures"
TABLES = "supp_tables"
WORK = ROOT / "regen" / "_work"

BUILD = r"""
import sys
from bfs_figures.cli import main
raise SystemExit(main([sys.argv[1]]))
"""

BUILD_TABLES = r"""
import json, sys
from bfs_figures.library import provenance
provenance.reset_reads()
from bfs_figures.workflows.production import build_supp_tables
print(build_supp_tables.main())
open(sys.argv[1], "w").write(json.dumps(provenance.reads(), indent=1))
"""


def git(*args: str, cwd: Path = ROOT, binary: bool = False):
    result = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=False)
    if result.returncode:
        raise SystemExit(f"git {' '.join(args)}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout if binary else result.stdout.decode().strip()


def git_file(ref: str, rel: str, target: Path) -> Path | None:
    """Write ``ref:rel`` to target; None when the ref has no such file."""
    result = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{rel}"], capture_output=True)
    if result.returncode:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(result.stdout)
    return target


def workflow_exists(figure: str) -> bool:
    return (ROOT / "src/bfs_figures/workflows/figures" / f"{figure}.py").is_file()


def newest(tree: Path, figure: str, suffix: str = ".pdf") -> Path | None:
    found = sorted(tree.glob(f"results/2*/{figure}/{figure}{suffix}"))
    return found[-1] if found else None


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------


def load_runs(args, work: Path) -> list[regen.Run]:
    runs = []
    for index, given in enumerate(args.runs):
        cache = work / "runs" / f"{index:02d}"
        run = regen.load_run(given, cache=cache, stage_name=args.stage_dir)
        print(
            f"run {run.name}: {run.kind}; stage {run.stage_dir.name}/ with datasets "
            f"{', '.join(run.datasets())}; {run.verified} files verified against "
            f"{', '.join(run.stage_sums_source) or 'nothing'}, {len(run.unverified)} without a "
            "checksum"
        )
        runs.append(run)
    return runs


def staged_files(runs: list[regen.Run]) -> tuple[dict[str, Path], dict[str, regen.Run]]:
    """Every staged file, with the run that staged it; two runs may not stage different copies."""
    files: dict[str, Path] = {}
    owner: dict[str, regen.Run] = {}
    for run in runs:
        for rel, path in run.files().items():
            if rel in files and sha256(files[rel]) != sha256(path):
                raise SystemExit(
                    f"{rel} is staged by both {owner[rel].name} and {run.name} with different "
                    "content; rebuild them separately"
                )
            files.setdefault(rel, path)
            owner.setdefault(rel, run)
    return files, owner


def select(args, runs, files) -> tuple[list[str], dict[str, list[str]], dict]:
    history = regen.load_provenance_dir(ROOT / "figures/provenance")
    inputs = regen.published_inputs(history)
    datasets = {rel.split("/")[1] for rel in files}
    reading = regen.figures_reading(inputs, datasets)
    if args.figures:
        figures = [f.replace("-", "_") for f in args.figures]
    else:
        declared = sorted({f for run in runs for f in (run.stage_json or {}).get("figures", [])})
        figures = declared or sorted(reading)
    skipped = [f for f in figures if not workflow_exists(f)]
    if skipped and args.figures:
        raise SystemExit(f"no workflow builds {skipped}")
    figures = [f for f in figures if workflow_exists(f)]
    return figures, reading, {"no_workflow": skipped, "published_inputs": inputs}


def destination(args, runs: list[regen.Run]) -> str:
    if args.out:
        return (
            regen.normalise_unc(args.out)
            if regen.is_unc(args.out)
            else str(Path(args.out).resolve())
        )
    first = runs[0].location
    sep = "\\" if regen.is_unc(first) else "/"
    if len(runs) == 1:
        return f"{first.rstrip(sep)}{sep}figures_rebuild"
    parent = first.rstrip(sep).rsplit(sep, 1)[0]
    return f"{parent}{sep}{datetime.now().strftime('%Y%m%d')}_figures_rebuild"


def writable_destination(target: str, work: Path) -> tuple[Path, str | None]:
    """(local folder to write, UNC to copy it to afterwards); refuses an occupied target."""
    if regen.is_unc(target):
        mounted = regen.unc_to_mount(target)
        if mounted is None:
            if regen.unc_files(target):
                raise SystemExit(f"{target} already holds files; choose another --out")
            return work / "out", target
        target = str(mounted)
    path = Path(target)
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} already holds files; choose another --out")
    return path, None


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


def build(tree: Path, command: str, log: Path, runs_json: Path) -> tuple[bool, float]:
    env = {
        **os.environ,
        "PYTHONPATH": str(tree / "src"),
        "MPLBACKEND": "Agg",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "BFS_FIGURES_REGEN_RUN": str(runs_json),
    }
    started = time.time()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            [sys.executable, "-c", BUILD, command],
            cwd=tree,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    return result.returncode == 0, round(time.time() - started, 1)


def build_tables(tree: Path, log: Path, reads_json: Path) -> bool:
    env = {**os.environ, "PYTHONPATH": str(tree / "src"), "MPLBACKEND": "Agg"}
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            [sys.executable, "-c", BUILD_TABLES, str(reads_json)],
            cwd=tree,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    return result.returncode == 0


def layout_check(tree: Path, log: Path) -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": str(tree / "src"), "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, "-c", BUILD, "check-figure-layout"],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
    )
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    status = {}
    for line in result.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] in ("OK", "FAIL", "note"):
            detail = line.strip().split(",", 1)[1].strip() if "," in line else ""
            status[parts[1].rstrip(",")] = parts[0] + (f" ({detail})" if detail else "")
    return status


def render_preview(pdf: Path, target: Path) -> None:
    from bfs_figures.workflows.production.publish_figures import _render_preview

    _render_preview(pdf, target)


# --------------------------------------------------------------------------
# Compare
# --------------------------------------------------------------------------


def input_changes(published: list[dict], rebuilt: list[dict]) -> list[dict]:
    """Inputs whose checksum differs from what the published figure read (sha256[:16])."""
    old = {e["path"]: e["sha256"] for e in published}
    new = {e["path"]: e["sha256"] for e in rebuilt}
    rows = []
    for path in sorted(set(old) | set(new)):
        if old.get(path) != new.get(path):
            rows.append(
                {
                    "path": path,
                    "status": "added"
                    if path not in old
                    else "removed"
                    if path not in new
                    else "changed",
                    "published_sha256_16": old.get(path),
                    "rebuilt_sha256_16": new.get(path),
                }
            )
    return rows


def interpret(verdict: str, inputs_changed: bool) -> str:
    if verdict == "differs":
        return (
            "differs; its inputs changed (data change)"
            if inputs_changed
            else "differs with identical inputs (figure code or environment, e.g. fonts)"
        )
    if inputs_changed:
        return f"{verdict}; inputs changed but the change does not reach the page"
    return f"{verdict}; inputs identical"


def compare_figure(
    figure, tree, out, cache, ref, published_inputs, owner, files, layout, built
) -> dict:
    folder = out / figure
    folder.mkdir(parents=True, exist_ok=True)
    entry: dict = {"figure": figure, "command": f"bfs-figures {figure.replace('_', '-')}", **built}
    pdf = newest(tree, figure)
    if not built["built"] or pdf is None:
        entry["verdict"] = "build failed"
        log = out / "logs" / f"build_{figure}.log"
        tail = [x for x in log.read_text(errors="replace").splitlines() if x.strip()][-3:]
        entry["error"] = " / ".join(x.strip() for x in tail)
        entry["interpretation"] = f"build failed: {entry['error']}"
        return entry
    shutil.copy2(pdf, folder / pdf.name)
    record = json.loads((pdf.parent / "provenance.json").read_text(encoding="utf-8"))
    shutil.copy2(pdf.parent / "provenance.json", folder / "provenance.json")
    render_preview(pdf, folder / f"{figure}.png")
    entry["rebuilt_pdf"] = f"{figure}/{pdf.name}"
    entry["rebuilt_preview"] = f"{figure}/{figure}.png"
    published = git_file(ref, f"figures/{figure}.pdf", cache / f"{figure}.pdf")
    if git_file(ref, f"figures/preview/{figure}.png", folder / f"{figure}_published.png"):
        entry["published_preview"] = f"{figure}/{figure}_published.png"
    if published is None:
        entry["verdict"] = "new figure (nothing published at the reference)"
        entry["pdf"] = None
    else:
        entry["pdf"] = pdf_diff(published, folder / pdf.name, folder / "diff", figure)
        entry["pdf"]["published"] = f"figures/{figure}.pdf @ {ref}"
        entry["pdf"]["rebuilt"] = entry["rebuilt_pdf"]
        entry["verdict"] = entry["pdf"]["verdict"]
    tif = newest(tree, figure, ".tif")
    if tif is not None:
        shutil.copy2(tif, folder / tif.name)
        old_tif = git_file(ref, f"figures/{figure}.tif", cache / f"{figure}.tif")
        if old_tif is not None:
            entry["tif"] = tiff_diff(old_tif, folder / tif.name)
            if entry["tif"]["verdict"] == "differs":
                entry["verdict"] = "differs"
    history = git_file(
        ref, f"figures/provenance/{figure}.json", cache / f"{figure}.provenance.json"
    )
    if history is not None:
        versions = json.loads(history.read_text(encoding="utf-8")).get("versions") or [{}]
        published_inputs = {figure: versions[-1].get("inputs") or []}
    changes = input_changes(published_inputs.get(figure, []), record.get("inputs", []))
    entry["inputs_read"] = len(record.get("inputs", []))
    entry["inputs_staged"] = sorted(
        e["path"] for e in record.get("inputs", []) if e["path"] in files
    )
    entry["input_changes"] = changes
    entry["runs"] = sorted({owner[p].name for p in entry["inputs_staged"]})
    entry["bfs"] = record.get("bfs")
    entry["layout"] = layout.get(figure, "not checked")
    entry["interpretation"] = interpret(entry["verdict"], bool(changes))
    return entry


def table_diffs(rows: list[dict], files: dict[str, Path], commit: str, cache: Path) -> dict:
    """Cell-wise diffs of the staged tables that differ from the committed ones."""
    out = {}
    for row in rows:
        rel = row["path"]
        if row["status"] != "changed" or not rel.endswith((".csv", ".csv.gz")):
            continue
        if row["bytes"] > 500_000_000:
            out[rel] = {"skipped": "larger than 500 MB"}
            continue
        try:
            out[rel] = csv_diff(git_file(commit, rel, cache / rel), files[rel])
        except Exception as error:  # a malformed table is reported, not fatal
            out[rel] = {"error": f"{type(error).__name__}: {error}"}
    return out


def summarise_change_report(path: Path) -> dict:
    import pandas as pd

    frame = pd.read_csv(path, low_memory=False)
    record: dict = {"rows": len(frame), "columns": list(frame.columns)}
    if "changed" in frame:
        flags = frame["changed"].astype(str).str.lower().isin(["true", "1", "yes"])
        record["changed_rows"] = int(flags.sum())
    elif "status" in frame:
        record["status_counts"] = {
            str(k): int(v) for k, v in frame["status"].value_counts().items()
        }
        flags = ~frame["status"].astype(str).isin(["equal", "same", "unchanged"])
        record["changed_rows"] = int(flags.sum())
    elif "delta" in frame:
        flags = pd.to_numeric(frame["delta"], errors="coerce").fillna(0).ne(0)
        record["changed_rows"] = int(flags.sum())
    else:
        flags = None
    if flags is not None and "delta" in frame and flags.any():
        delta = pd.to_numeric(frame["delta"], errors="coerce").abs()
        top = frame[flags].assign(_abs=delta[flags]).sort_values("_abs", ascending=False).head(10)
        record["largest_changes"] = top.drop(columns="_abs").astype(str).to_dict("records")
    return record


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def md_link(text: str, target: str | None) -> str:
    if not target:
        return text
    return f"[{text}]({target.replace(' ', '%20')})"


def run_links(record: dict, out_location: str) -> dict:
    report = record.get("regen_report")
    return {
        "report": md_link("REGEN_REPORT.md", regen.relative_link(report, out_location))
        if report
        else "none (workstation run without a regen report)",
        "beaker": ", ".join(
            md_link(label, record.get(key))
            for label, key in (("workload", "workload_url"), ("job", "job_url"))
            if record.get(key)
        )
        or "no Beaker job",
    }


def fmt_pages(pdf: dict | None) -> str:
    if not pdf:
        return ""
    differing = [p for p in pdf["pages"] if p.get("status") != "identical"]
    if not differing:
        return f"{pdf['pages_rebuilt']}/{pdf['pages_published']} identical"
    worst = max((p.get("changed_fraction", 1.0) for p in differing), default=0)
    return (
        f"{len(differing)} of {max(pdf['pages_published'], pdf['pages_rebuilt'])} differ; "
        f"up to {worst:.4%} of pixels"
    )


def describe_table_diff(diff: dict) -> str:
    if diff.get("identical"):
        return "identical"
    if "rows_changed" not in diff:
        return json.dumps(diff, default=str)
    columns = ", ".join(
        f"{c} ({v['cells_changed']} cells"
        + (f", max |Δ| {v['max_abs_delta']:.4g}" if "max_abs_delta" in v else "")
        + ")"
        for c, v in list(diff["columns_changed"].items())[:8]
    )
    extra = "".join(
        f"; columns {label}: {', '.join(diff[key])}"
        for label, key in (("added", "columns_added"), ("removed", "columns_removed"))
        if diff.get(key)
    )
    return (
        f"{diff['rows_changed']} of {diff['rows_rebuilt']} rows "
        f"({diff['cells_changed']} cells) changed; {columns}{extra}"
    )


def write_report(summary: dict, out: Path, out_location: str) -> None:
    lines = [
        "# Figure rebuild report",
        "",
        "Figures rebuilt from the staged outputs of regeneration runs and compared with the "
        "published figures, by `scripts/rebuild_from_run.py` in bfs2-paper-figures.",
        "",
        f"- **Built:** {summary['built_utc']} on {summary['host']} (Python {summary['python']})",
        f"- **Figure code:** bfs2-paper-figures "
        f"{md_link(summary['figures_commit'][:10], summary['figures_commit_url'])}"
        + ("" if summary["figures_commit_pushed"] else " (not on GitHub yet)")
        + ", in a detached worktree whose `data/` had the staged files copied over it",
        f"- **Compared with:** `figures/` at `{summary['against']}` "
        f"({summary['against_commit'][:10]})",
        f"- **Verdicts:** {summary['verdict_counts']}",
        "",
        "## Runs",
        "",
        "| Run | Folder | Regen report | Beaker | Release | Image | Stage |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in summary["runs"]:
        links = run_links(run, out_location)
        lines.append(
            f"| {run['name']} | `{run['folder']}` | {links['report']} | {links['beaker']} | "
            f"{run.get('release') or ''} {(run.get('release_commit') or '')[:10]} | "
            f"{run.get('image') or ''} | `{run['stage']}/` ({run['verified']} files verified, "
            f"{run['unverified']} without checksum) |"
        )
    lines += [
        "",
        "## Figures",
        "",
        "| Figure | Verdict | Pages | Inputs changed | Runs | Layout | Files |",
        "|---|---|---|---:|---|---|---|",
    ]
    for entry in summary["figures"]:
        files = ", ".join(
            md_link(label, entry.get(key))
            for label, key in (
                ("PDF", "rebuilt_pdf"),
                ("preview", "rebuilt_preview"),
                ("published", "published_preview"),
            )
            if entry.get(key)
        )
        lines.append(
            f"| {entry['figure']} | {entry['verdict']} | {fmt_pages(entry.get('pdf'))} | "
            f"{len(entry.get('input_changes', []))} | {', '.join(entry.get('runs', [])) or '-'} | "
            f"{entry.get('layout', '')} | {files} |"
        )
    tables = summary.get("tables")
    if tables:
        lines.append(
            f"| Tables S1-S5 | {'identical' if tables['diff'].get('identical') else 'differs'} | | "
            f"| {', '.join(tables.get('runs', []))} | | "
            f"{md_link('xlsx', 'supp_tables/supplementary_tables.xlsx')} |"
        )
    for entry in summary["figures"]:
        lines += [
            "",
            f"### {entry['figure']}",
            "",
            f"- **Verdict:** {entry.get('interpretation', entry['verdict'])}",
        ]
        lines.append(
            f"- **Command:** `{entry['command']}` ({entry.get('seconds', '?')} s; log "
            f"{md_link('build log', 'logs/build_' + entry['figure'] + '.log')})"
        )
        for name in entry.get("runs", []):
            run = next(r for r in summary["runs"] if r["name"] == name)
            links = run_links(run, out_location)
            lines.append(f"- **Run:** {name}: {links['report']}; Beaker {links['beaker']}")
        if entry.get("bfs"):
            bfs = entry["bfs"]
            note = (
                ""
                if str(bfs.get("ref", "")).startswith(("regen run", "receipt"))
                or any(r.get("release") for r in summary["runs"] if r["name"] in entry["runs"])
                else " (from a local BFS checkout: the run has no RUN_INFO.json naming its release)"
            )
            lines.append(
                f"- **BFS recorded in provenance:** {bfs.get('version')} "
                f"({bfs.get('ref')}, {bfs.get('commit')}){note}"
            )
        pdf = entry.get("pdf")
        if pdf:
            lines.append(
                f"- **PDF:** published `{pdf['published_sha256'][:16]}`, rebuilt "
                f"`{pdf['rebuilt_sha256'][:16]}`; "
                f"byte-identical {pdf['byte_identical']}, identical without dates/ids "
                f"{pdf['identical_except_metadata']}, pixel-identical at 144 dpi "
                f"{pdf['pixel_identical']}"
            )
            for page in pdf["pages"]:
                if page.get("status") == "identical":
                    continue
                lines.append(
                    f"  - page {page['page']}: {page.get('status')}"
                    + (
                        f", {page['changed_pixels']} px ({page['changed_fraction']:.4%}), max |Δ| "
                        f"{page['max_abs_delta']}, box {page['changed_box']}: "
                        + md_link("diff", f"{entry['figure']}/diff/{page['diff_png']}")
                        if page.get("diff_png")
                        else ""
                    )
                )
        if entry.get("tif"):
            lines.append(f"- **TIFF:** {entry['tif']['verdict']}")
        lines.append(
            f"- **Inputs:** {entry.get('inputs_read', 0)} read, "
            f"{len(entry.get('inputs_staged', []))} "
            f"from the runs' stage, {len(entry.get('input_changes', []))} with another checksum "
            "than "
            "the published figure read"
        )
        for change in entry.get("input_changes", [])[:15]:
            lines.append(
                f"  - `{change['path']}` {change['status']}: {change['published_sha256_16']} -> "
                f"{change['rebuilt_sha256_16']}"
            )
        if len(entry.get("input_changes", [])) > 15:
            lines.append(f"  - ... {len(entry['input_changes']) - 15} more in rebuild.json")
    if tables:
        lines += ["", "### Tables S1-S5", ""]
        for sheet, diff in tables["diff"].get("sheets", {}).items():
            lines.append(f"- {sheet}: {describe_table_diff(diff)}")
    lines += [
        "",
        "## Staged inputs",
        "",
        "Every staged file was copied over the worktree's `data/`, attributed to the manifest that "
        "declares its path. Files the stage did not include stay as published.",
        "",
        "| Dataset | Manifest | Run | Files | Same | Changed | New | Kept as published |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["datasets"]:
        lines.append(
            f"| `data/{row['dataset']}` | {', '.join(row['manifests'])} | {row['run']} | "
            f"{row['files']} | "
            f"{row['same']} | {row['changed']} | {row['new']} | {row['kept']} |"
        )
    lines.append("")
    lines.append(
        f"Per-file checksums: {md_link('inputs/staged_inputs.csv', 'inputs/staged_inputs.csv')}."
    )
    if summary["table_diffs"]:
        lines += ["", "Staged tables that differ from the committed ones (cell by cell):", ""]
    for rel, diff in summary["table_diffs"].items():
        lines.append(f"- `{rel}`: {describe_table_diff(diff)}")
    if summary["change_reports"]:
        lines += ["", "## Number changes reported by the runs", ""]
        for name, report in summary["change_reports"].items():
            lines.append(
                f"- {name}: {md_link('change_report.csv', report['copy'])}, {report['rows']} "
                "numbers, "
                f"{report.get('changed_rows', '?')} changed"
            )
            for row in report.get("largest_changes", [])[:5]:
                lines.append(
                    "  - " + "; ".join(f"{k}={v}" for k, v in row.items() if v not in ("", "nan"))
                )
    lines += [
        "",
        "## Reading this report",
        "",
        "- *identical*: same bytes. *identical except metadata*: same bytes once the PDF's "
        "creation "
        "date and document id are blanked. *pixel-identical*: every page renders to the same "
        "pixels at "
        "144 dpi. *differs*: see the per-page difference images (red: ink only in the rebuild, "
        "blue: ink "
        "only in the published figure, purple: a colour change).",
        "- A change with changed inputs is a data change; a change with identical inputs is a "
        "figure-code "
        "or environment change (fonts: build on a machine with Arial; Liberation Sans changes "
        "every PDF).",
        "- GPU stages rebuilt on Beaker build their own TensorRT engines, so masks, and the "
        "figures drawn "
        "from them, are not expected to be byte-identical to the workstation run; judge them by "
        "the "
        "numbers above and the difference images.",
        "- SVG and Illustrator files are written by the same drawing as the PDF and are not "
        "compared.",
        "",
    ]
    (out / "FIGURE_REBUILD_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_sums(out: Path) -> None:
    lines = []
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        rel = path.relative_to(out).as_posix()
        if rel != "SHA256SUMS":
            lines.append(f"{sha256(path)}  ./{rel}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "runs", nargs="+", help="delivered regen run folders (local, mounted or UNC)"
    )
    parser.add_argument(
        "--figures", nargs="+", help="figures to rebuild (default: those reading a staged dataset)"
    )
    parser.add_argument(
        "--out", help="output folder (default: <run>/figures_rebuild or <date>_figures_rebuild)"
    )
    parser.add_argument(
        "--against", default="HEAD", help="git ref whose figures/ is the published figure"
    )
    parser.add_argument(
        "--stage-dir", help="stage folder name inside each run (default: figures_stage, then stage)"
    )
    parser.add_argument(
        "--new-dataset", action="store_true", help="accept staged datasets no manifest declares"
    )
    parser.add_argument("--no-tables", action="store_true", help="do not rebuild Tables S1-S5")
    parser.add_argument("--jobs", type=int, default=4, help="figures built in parallel")
    parser.add_argument(
        "--dry-run", action="store_true", help="check the runs and print the plan only"
    )
    parser.add_argument(
        "--keep-work", action="store_true", help="keep the worktree and caches under regen/_work/"
    )
    parser.add_argument("--fail-on-diff", action="store_true", help="exit 3 when a figure differs")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=WORK))
    tree = work / "tree"
    try:
        return _main(args, work, tree)
    finally:
        if (tree / ".git").exists():
            subprocess.run(
                ["git", "-C", str(ROOT), "worktree", "remove", "--force", str(tree)],
                capture_output=True,
            )
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"kept the work folder {work}")


def _main(args, work: Path, tree: Path) -> int:
    runs = load_runs(args, work)
    files, owner = staged_files(runs)
    manifests = regen.check_manifests(
        files, ROOT, ROOT / "src/bfs_figures/manifests", args.new_dataset
    )
    figures, reading, extra = select(args, runs, files)
    target = destination(args, runs)
    print(f"figures: {', '.join(figures) or 'none'}")
    for figure in figures:
        print(
            f"  {figure}: published version read {len(reading.get(figure, []))} staged-dataset "
            "files"
        )
    if extra["no_workflow"]:
        print(f"  no workflow of their own (built by another): {', '.join(extra['no_workflow'])}")
    print(f"output: {target}")
    if args.dry_run:
        return 0
    if not figures and args.no_tables:
        raise SystemExit("nothing to rebuild")
    local_out, copy_to = writable_destination(target, work)
    local_out.mkdir(parents=True, exist_ok=True)
    (local_out / "logs").mkdir(exist_ok=True)

    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--", "src", "data", "scripts"):
        print(
            "note: this checkout has uncommitted changes; the rebuild uses the committed HEAD "
            + commit[:10]
        )
    against_commit = git("rev-parse", args.against)
    git("worktree", "add", "--detach", str(tree), commit)
    rows = regen.overlay(tree, files)
    datasets = sorted({rel.split("/")[1] for rel in files})
    kept = regen.kept_files(tree, set(datasets), files)

    # Each figure's provenance names only the runs whose staged files it can read.
    run_records = {
        run.name: {**run.record(), "verified": run.verified, "unverified": len(run.unverified)}
        for run in runs
    }
    runs_json = {}
    for figure in figures:
        names = sorted(
            {
                owner[p].name
                for p in files
                if p.split("/")[1] in {r.split("/")[1] for r in reading.get(figure, [])}
            }
        ) or [r.name for r in runs]
        runs_json[figure] = work / f"regen_runs_{figure}.json"
        runs_json[figure].write_text(json.dumps([run_records[n] for n in names], indent=1))

    print(f"building {len(figures)} figures in {tree} ({args.jobs} at a time)", flush=True)
    built = {}
    with concurrent.futures.ThreadPoolExecutor(max(1, args.jobs)) as pool:
        futures = {
            pool.submit(
                build,
                tree,
                f.replace("_", "-"),
                local_out / "logs" / f"build_{f}.log",
                runs_json[f],
            ): f
            for f in figures
        }
        for future in concurrent.futures.as_completed(futures):
            ok, seconds = future.result()
            built[futures[future]] = {"built": ok, "seconds": seconds}
            print(f"  {futures[future]}: {'built' if ok else 'FAILED'} in {seconds} s", flush=True)
    layout = layout_check(tree, local_out / "logs" / "check_figure_layout.log") if figures else {}

    entries = [
        compare_figure(
            f,
            tree,
            local_out,
            work / "published",
            args.against,
            extra["published_inputs"],
            owner,
            files,
            layout,
            built[f],
        )
        for f in figures
    ]

    tables = None
    if not args.no_tables:
        reads_json = work / "tables_reads.json"
        if build_tables(tree, local_out / "logs" / "build_supp_tables.log", reads_json):
            reads = json.loads(reads_json.read_text())
            staged_reads = sorted(r["path"] for r in reads if r["path"] in files)
            if staged_reads:
                (local_out / TABLES).mkdir(exist_ok=True)
                for item in sorted((tree / "results" / TABLES).iterdir()):
                    shutil.copy2(item, local_out / TABLES / item.name)
                published = git_file(
                    args.against,
                    "figures/supplementary_tables.xlsx",
                    work / "published" / "supplementary_tables.xlsx",
                )
                tables = {
                    "inputs_staged": staged_reads,
                    "runs": sorted({owner[p].name for p in staged_reads}),
                    "diff": workbook_diff(
                        published, local_out / TABLES / "supplementary_tables.xlsx"
                    )
                    if published
                    else {"identical": False, "note": "no published workbook"},
                }
        else:
            print("Tables S1-S5 failed to build; see logs/build_supp_tables.log")

    # Staged inputs: per file, per dataset, and cell-wise diffs of changed tables.
    (local_out / "inputs").mkdir(exist_ok=True)
    with (local_out / "inputs" / "staged_inputs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            [
                "path",
                "dataset",
                "manifests",
                "run",
                "status",
                "published_sha256",
                "staged_sha256",
                "bytes",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "dataset": row["path"].split("/")[1],
                    "manifests": ";".join(manifests[row["path"]]),
                    "run": owner[row["path"]].name,
                }
            )
        for rel in kept:
            writer.writerow(
                {"path": rel, "dataset": rel.split("/")[1], "status": "kept as published"}
            )
    dataset_rows = []
    for dataset in datasets:
        mine = [r for r in rows if r["path"].split("/")[1] == dataset]
        dataset_rows.append(
            {
                "dataset": dataset,
                "manifests": sorted({m for r in mine for m in manifests[r["path"]]}),
                "run": ", ".join(sorted({owner[r["path"]].name for r in mine})),
                "files": len(mine),
                **{s: sum(r["status"] == s for r in mine) for s in ("same", "changed", "new")},
                "kept": sum(k.split("/")[1] == dataset for k in kept),
            }
        )
    diffs = table_diffs(rows, files, commit, work / "committed")

    change_reports = {}
    for run in runs:
        if run.change_report is not None:
            copy = f"runs/{run.folder_name}/change_report.csv"
            (local_out / copy).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run.change_report, local_out / copy)
            change_reports[run.name] = {"copy": copy, **summarise_change_report(run.change_report)}

    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["verdict"]] = counts.get(entry["verdict"], 0) + 1
    pushed = bool(
        subprocess.run(
            ["git", "-C", str(ROOT), "branch", "-r", "--contains", commit],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    summary = {
        "schema": 1,
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": platform.python_version(),
        "figures_commit": commit,
        "figures_commit_url": f"{GITHUB}/commit/{commit}",
        "figures_commit_pushed": pushed,
        "against": args.against,
        "against_commit": against_commit,
        "output": target,
        "verdict_counts": ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "none",
        "runs": list(run_records.values()),
        "figures": entries,
        "tables": tables,
        "datasets": dataset_rows,
        "table_diffs": diffs,
        "change_reports": change_reports,
    }
    (local_out / "rebuild.json").write_text(
        json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8"
    )
    write_report(summary, local_out, target)
    write_sums(local_out)
    if copy_to:
        # Until the copy is checked, the local report is the only one: keep it on any failure.
        keep_work, args.keep_work = args.keep_work, True
        regen.robocopy(regen.winpath(local_out), copy_to, recurse=True)
        got = regen.unc_files(copy_to)
        mine = {
            p.relative_to(local_out).as_posix(): p.stat().st_size
            for p in local_out.rglob("*")
            if p.is_file()
        }
        missing = [k for k, v in mine.items() if got.get(k) != v]
        if missing:
            raise SystemExit(
                f"copy to {copy_to} is incomplete: {missing[:3]}; local copy kept at {local_out}"
            )
        args.keep_work = keep_work
        print(f"copied the report to {copy_to}")
    sep = "\\" if regen.is_unc(target) else "/"
    print(f"report: {target}{sep}FIGURE_REBUILD_REPORT.md")
    print(f"verdicts: {summary['verdict_counts']}")
    if any(not e.get("built") for e in entries):
        return 1
    if args.fail_on_diff and any(e["verdict"] == "differs" for e in entries):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
