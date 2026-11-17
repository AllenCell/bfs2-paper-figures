"""Turn a BFS run folder into ``figures_stage/`` for ``scripts/rebuild_from_run.py``.

    uv run --extra images python scripts/stage_from_run.py <run folder> --figure figure_2
        [--figure ...] [--out <run>/figures_stage] [--work <scratch folder>] [--workers 8]

The run folder holds plain BFS projects (from ``bfs batch``, the GUI or a Beaker job) and
a ``handoff.csv`` naming them (``bfs_figures.library.bfs_run``). The figure's stager
reads the projects, scores or reduces them with this repository's own code, and writes
``<out>/<dataset>/`` shaped like ``data/<dataset>/``, with ``STAGE.json`` and
``SHA256SUMS``. Then:

    uv run python scripts/rebuild_from_run.py <run folder>

BFS itself contains no figure code: this is the only path from its outputs to figure
data. ``--figure`` may be repeated to stage several stagers into one ``--out`` (a figure
such as Figure 1 reads datasets that other stagers own); two stagers may not claim the same
dataset. An existing non-empty ``--out`` is never written into.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bfs_figures.library.bfs_run import HANDOFF, load_handoff

ROOT = Path(__file__).resolve().parents[1]
STAGERS = {
    "figure_2": "stage_figure2_from_run",
    "figure_3": "stage_fig3_from_run",
    "supp_figure_5": "stage_boundary_from_run",
    "figure_4": "stage_fig4_from_run",
    "figure_5": "stage_fig5_from_run",
    "supp_figure_1": "stage_s1_from_run",
    "supp_figure_10": "stage_s10_from_run",
    "supp_figure_7": "stage_s7_from_run",
    "figure_6": "stage_fig6_from_run",
    "figure_7": "stage_fig7_from_run",
    "supp_figure_8": "stage_s8_s9_from_run",
}
"""Stager name -> module in scripts/ with ``stage(rows, out, work, workers, run_info) -> dict``
returning ``figures``, ``datasets`` and optionally ``notes``."""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_commit() -> str:
    """This checkout's HEAD, or ``unknown`` without git or outside a checkout."""
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return r.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("run", type=Path)
    p.add_argument("--figure", required=True, action="append", choices=sorted(STAGERS))
    p.add_argument("--out", type=Path, help="default <run>/figures_stage")
    p.add_argument("--work", type=Path, help="scratch for scoring (default: a temporary folder)")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    run = a.run.resolve()
    out = (a.out or run / "figures_stage").resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose another --out")
    rows = load_handoff(run)
    run_info = dict(location=str(run), handoff_sha256=digest(run / HANDOFF))
    if (run / "RUN_INFO.json").is_file():
        info = json.loads((run / "RUN_INFO.json").read_text(encoding="utf-8"))
        run_info.update(
            {k: info.get(k) for k in ("release", "release_commit", "image", "job") if k in info}
        )
    # before the stagers: a failure after hours of scoring would leave a non-empty --out
    commit = repo_commit()
    # in STAGERS order, not the command line's: Figure 4 reads the sections of a co-staged 2 and 3
    names = [n for n in STAGERS if n in a.figure]
    figures: list[str] = []
    owner: dict[str, str] = {}
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="stage_from_run_") as tmp:
        work = (a.work or Path(tmp)).resolve()
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            stager = importlib.import_module(STAGERS[name])
            result = stager.stage(rows, out, work / name, a.workers, run_info)
            for d in result["datasets"]:
                if d in owner:
                    raise SystemExit(f"{name} and {owner[d]} both stage dataset {d}")
                owner[d] = name
            figures += [f for f in result["figures"] if f not in figures]
            notes += result.get("notes", [])
    files = sorted(
        f for f in out.rglob("*") if f.is_file() and f.name not in ("STAGE.json", "SHA256SUMS")
    )
    datasets: dict[str, dict[str, str]] = {d: {} for d in owner}
    for f in files:
        rel = f.relative_to(out).as_posix()
        dataset, _, inner = rel.partition("/")
        if dataset not in datasets:
            raise SystemExit(
                f"{', '.join(names)} wrote {rel}, outside their datasets {sorted(datasets)}"
            )
        datasets[dataset][inner] = digest(f)
    stage_json = dict(
        schema=1,
        datasets=datasets,
        figures=figures,
        assembled_by=dict(
            repo="bfs2-paper-figures",
            commit=commit,
            script="scripts/stage_from_run.py " + " ".join(f"--figure {n}" for n in names),
            stagers={n: f"scripts/{STAGERS[n]}.py" for n in names},
        ),
        bfs_run=run_info,
        notes=notes,
    )
    (out / "STAGE.json").write_text(json.dumps(stage_json, indent=2) + "\n", encoding="utf-8")
    with open(out / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:
        for d, entries in datasets.items():
            for inner, checksum in entries.items():
                f.write(f"{checksum}  {d}/{inner}\n")
    print(f"staged {len(files)} files for {', '.join(figures)} into {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
