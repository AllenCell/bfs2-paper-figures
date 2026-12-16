"""Re-derive the committed tables computed from processed outputs archived on VAST.

    uv run python scripts/rebuild_from_vast.py [--list] [--only NAME ...] [--out DIR]
    uv run python scripts/rebuild_from_vast.py --from-public DIR [--only NAME ...]

Each covered table is re-derived by the stager or scorer that wrote it, reading only the paper
archive under ``$BFS_REPRO_VAST_MOUNT/BFS_paper_2026`` (default ``/allen/aics/bfs``; on Windows
``\\\\allen\\aics\\bfs``). The results go to ``DIR/<name>/`` (default ``results/from_vast/``,
which git ignores) and are compared with the committed copies. One line is printed per table:
its name, its VAST source and ``identical`` or ``DIFFERENT``; the command exits 1 if any table
differs or could not be re-derived. Per-file results are in ``DIR/report.tsv`` and each
stager's own output in ``DIR/<name>/log.txt``.

Identical means byte for byte, with two stated exceptions. An ``.npz`` holds the time it was
written in its zip headers, so one counts as identical when its arrays (names, dtypes, values)
are, and a JSON file that records such an archive's sha256 is compared with that hash taken as
the committed one. A table can also name JSON keys that record the run rather than the data
(``ignore``); the printed line says which were set aside.

``--from-public DIR`` needs no VAST mount: it first downloads each table's sources from the
paper's public data release (``s3://allencell/aics/bfs2_segmentation_tracking_datasets/``, which
holds the archive's released files at their paths below ``BFS_paper_2026``) into
``DIR/BFS_paper_2026/``, skipping files already there at their size, and then reads that copy as the
archive. A table's sources are the folders and files it lists and the workstation paths its
``recorded`` JSON names (resolved to their archive copies); every one is public, about 11 GB in all.

``--list`` prints the covered tables, their VAST sources and committed outputs without reading
any data. Tables this does not cover are derived from raw acquisitions or from runs that are
not archived as processed outputs; BFS reproducibility/ (pull request #841) covers those. The
perimeter rescore (reviews/perimeter-rescore-defadd9e6-2026-10-30) is one: it reads the original
review's eight reference masks, which are not on VAST.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bfs_figures.library.data_locations import (  # noqa: E402
    ARCHIVE_ROOT,
    DEFAULT_MOUNT,
    MOUNT_ENV,
    RELEASE_URI,
    archive_path,
    path_tokens,
    resolve,
)
from bfs_figures.library.public_release import fetch, https_url, list_files  # noqa: E402

SEG = "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks"
V5 = f"{SEG}/regen_run_outputs/BFS_repro_main_20261027/republish_v5"
S3S5 = f"{V5}/s3s5"
LATTICE = "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking"
ORGANOID = "Fig6_S1_S8-S11_TableS4_organoid_and_scaling"

BOUNDARY = f"""
import sys
from pathlib import Path
from bfs_figures.library.data_locations import archive_path
from bfs_figures.workflows.production import boundary_alignment as ba
from bfs_figures.workflows.production import boundary_alignment_shape as bs

out = Path(sys.argv[1])
ba.FULL_TABLES = bs.FULL_TABLES = out / "full_tables"
print(bs.main())
s3s5 = archive_path("{S3S5}")
(out / "figure3").mkdir(parents=True, exist_ok=True)
# input of the Figure 3 reduction, written by scripts/boundary_alignment_membrane_cnr.py
shell = s3s5 / "boundary_alignment_s5/figure3/membrane_shell.csv"
(out / "figure3/membrane_shell.csv").write_bytes(shell.read_bytes())
repo = Path.cwd()
print(ba.main(output_dir=out, ceiling=True, figures=(2,),
              exclusions=repo / "data/boundary_alignment_2026-10-15/excluded_objects.csv"))
# Figure 3's references were renumbered at defadd9e6; its list names the new labels.
print(ba.main(output_dir=out, ceiling=True, figures=(3,),
              exclusions=s3s5 / "excluded_objects_new_labels.csv"))
"""

TILES = """
import sys
from bfs_figures.workflows.production.extract_abstract_tiles import main
print(main(output=sys.argv[1]))
"""


@dataclass(frozen=True)
class Table:
    """One committed table and how to re-derive it from the archive."""

    name: str
    sources: tuple[str, ...]
    """Archive paths below BFS_paper_2026 that the derivation reads."""
    committed: str
    """The committed folder (repository-relative) the outputs are compared with."""
    files: tuple[str, ...]
    """Committed files compared, relative to ``committed``; empty means every tracked file."""
    commands: tuple[tuple[str, ...], ...]
    """Python arguments, run from the repository root; ``{out}`` is the output folder."""
    ignore: tuple[str, ...] = field(default_factory=tuple)
    """JSON keys (dotted) that record the run, not the data."""
    recorded: tuple[str, ...] = field(default_factory=tuple)
    """Committed JSON files whose recorded workstation paths the derivation also reads."""


TABLES = (
    Table(
        "trt_reproducibility",
        (f"{ORGANOID}/published_run_records/BFS2_Projects/Project_Liberali_Organoid/sweeps",),
        "data/trt_reproducibility_2026-10-22",
        ("comparisons.csv",),
        (("scripts/stage_trt_reproducibility.py", "--out", "{out}", "--audit", "{out}/audit"),),
    ),
    Table(
        "tracking_ooc",
        (f"{ORGANOID}/published_run_records/WSL_home/ooctrack_dev",),
        "data/tracking_ooc_2026-10-22",
        ("points.csv",),
        (("scripts/stage_ooc_tracking_scaling.py", "--out", "{out}", "--audit", "{out}/audit"),),
    ),
    Table(
        "tracking_fresh",
        (
            "CTC_Tracking_Data/BFS_tracking_figure/fresh_2026-10-22",
            "CTC_Tracking_Data/BFS_tracking_figure/work/fresh_queue",  # JOBS.md
        ),
        "data/tracking_fresh_2026-10-24",
        (),
        (("scripts/stage_fresh_queue_tracking.py", "--out", "{out}"),),
    ),
    Table(
        "ctc_review",
        ("CTC_Tracking_Data/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu",),
        "data/ctc_review_2026-10-22",
        ("paired_scores.csv",),
        (("scripts/stage_current_ctc_review.py", "--destination", "{out}"),),
    ),
    Table(
        "tom20_label_free",
        (
            f"{LATTICE}/published_run_records/Tom20_str",
            # configs/detected_crops.csv: the byte-identical copy of the S1 regeneration
            f"{ORGANOID}/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s1/project/configs",
        ),
        "data/platform_examples",
        (
            "tom20_label_free.json",
            "tom20_label_free_brightfield_xy.npz",
            "tom20_label_free_nuclei_xy.npz",
            "tom20_label_free_nuclei_volume.npz",
            "tom20_label_free_nuclei_3d.npz",
            "tom20_label_free_cells_xy.npz",
            "tom20_label_free_cells_volume.npz",
            "tom20_label_free_cells_3d.npz",
        ),
        (("scripts/stage_tom20_label_free.py", "--out", "{out}"),),
    ),
    Table(
        "perimeter_human",
        (f"{V5}/s5_perimeter/v5_round1",),
        "data/perimeter_human_2026-10-23",
        (),
        (("scripts/stage_perimeter_human_review.py", "--out", "{out}"),),
    ),
    Table(
        "figure4_overlays",
        (f"{SEG}/inputs/BFS_figure4_ablation_20260923", f"{V5}/fig2", f"{V5}/fig3"),
        "data/figure4_overlays",
        (),
        (("scripts/stage_figure4_overlays.py", "--output", "{out}"),),
        recorded=("data/figure4_overlays/metadata.json",),  # the sectioned images and masks
    ),
    Table(
        "boundary_alignment",
        (
            S3S5,
            f"{V5}/fig2",
            f"{V5}/fig3",
            # the edge metric, whose sha256 the provenance records
            f"{ORGANOID}/published_run_records/seg_boundary_alignment_score/optimized/"
            "boundary_alignment_metric.py",
        ),
        "data/boundary_alignment_2026-10-15",
        (
            "figure2/curves.csv",
            "figure2/reference_objects.csv.gz",
            "figure2/provenance.json",
            "figure3/curves.csv",
            "figure3/reference_objects.csv.gz",
        ),
        (("-c", BOUNDARY, "{out}"),),
    ),
    Table(
        "abstract_tiles",
        (f"{SEG}/published_run_records/bfs_movies",),
        "data/abstract_modalities",
        ("tiles.npz", "metadata.json"),
        (("-c", TILES, "{out}"),),
    ),
)
"""Every committed table a stager or scorer re-derives from the archive."""


def vast_root() -> Path:
    return archive_path("")


def recorded_copies(table: Table) -> list[tuple[str, ...]]:
    """Per workstation path the table's ``recorded`` files name: its archive copies.

    Each copy is a path below BFS_paper_2026; a path in a folder split across figure folders has
    one candidate per folder, of which the release holds at least one.
    """
    root = ARCHIVE_ROOT.casefold() + "\\"
    found = []
    for name in table.recorded:
        values = []
        stack = [json.loads((REPO / name).read_text(encoding="utf-8"))]
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                stack += value.values()
            elif isinstance(value, list):
                stack += value
            elif isinstance(value, str):
                values += path_tokens(value)
        for token in dict.fromkeys(values):
            copies = tuple(
                v[len(root) :].replace("\\", "/")
                for v in resolve(token).vast
                if v.casefold().startswith(root)
            )
            if copies:
                found.append(copies)
    return found


def fetch_public(tables: list[Table], root: Path, workers: int = 16) -> tuple[int, int]:
    """Download the tables' sources from the public release into ``root/BFS_paper_2026``.

    A file already there at its size is kept. Returns (files, bytes) downloaded; raises
    FileNotFoundError when a source has no public files.
    """
    jobs = {}
    wanted = [(s,) for s in dict.fromkeys(s for t in tables for s in t.sources)]
    wanted += [copies for t in tables for copies in recorded_copies(t)]
    for copies in dict.fromkeys(wanted):
        found = [f for c in copies for f in list_files(c)]
        if not found:
            raise FileNotFoundError(f"the public release holds none of {', '.join(copies)}")
        for relative, size in found:
            jobs[relative] = (
                https_url(RELEASE_URI + relative),
                root / "BFS_paper_2026" / relative,
                size,
            )
    return fetch(list(jobs.values()), workers)


def committed_files(table: Table) -> list[str]:
    """The compared files, relative to the table's committed folder."""
    if table.files:
        return list(table.files)
    listed = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "-z", "--", table.committed],
        capture_output=True,
        check=False,
    ).stdout.decode()
    prefix = table.committed.rstrip("/") + "/"
    names = [p[len(prefix) :] for p in listed.split("\0") if p.startswith(prefix)]
    if names:
        return sorted(n for n in names if not n.endswith(".md"))
    folder = REPO / table.committed
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_npz(a: Path, b: Path) -> bool:
    """Equal arrays (names, dtypes, values), whatever the zip headers record."""
    import numpy as np

    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        if set(x.files) != set(y.files):
            return False
        return all(
            x[k].dtype == y[k].dtype
            and np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind in "fc")
            for k in x.files
        )


def _drop(value, dotted: str):
    head, _, rest = dotted.partition(".")
    if isinstance(value, dict) and head in value:
        if rest:
            _drop(value[head], rest)
        else:
            value.pop(head)
    elif isinstance(value, list):
        for item in value:
            _drop(item, dotted)


def same_json(new: Path, old: Path, hashes: dict[str, str], ignore: tuple[str, ...]) -> bool:
    """Equal JSON once ``hashes`` (new sha256 to committed) replace and ``ignore`` drops keys."""
    text = new.read_text(encoding="utf-8")
    for fresh, committed in hashes.items():
        text = text.replace(fresh, committed)
    a, b = json.loads(text), json.loads(old.read_text(encoding="utf-8"))
    for key in ignore:
        _drop(a, key)
        _drop(b, key)
    return a == b


def compare(produced: Path, committed: Path, names: list[str], ignore=()) -> list[tuple[str, str]]:
    """``[(file, status)]``: identical, same arrays, same after ..., missing or DIFFERENT."""
    results: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for name in sorted(names, key=lambda n: not n.endswith(".npz")):  # archives first
        new, old = produced / name, committed / name
        if not new.is_file():
            results[name] = "missing"
        elif new.read_bytes() == old.read_bytes():
            results[name] = "identical"
        elif name.endswith(".npz") and same_npz(new, old):
            results[name] = "same arrays"
            hashes[_sha256(new)] = _sha256(old)
        else:
            results[name] = "DIFFERENT"
    for name, status in results.items():
        if status == "DIFFERENT" and name.endswith(".json"):
            new, old = produced / name, committed / name
            if same_json(new, old, hashes, tuple(ignore)):
                results[name] = "same" + (f" ignoring {', '.join(ignore)}" if ignore else "")
    return [(name, results[name]) for name in names]


def verdict(results: list[tuple[str, str]]) -> str:
    bad = [n for n, s in results if s in ("missing", "DIFFERENT")]
    if bad:
        more = ", ..." if len(bad) > 3 else ""
        return f"DIFFERENT ({len(bad)} of {len(results)} files: {', '.join(bad[:3])}{more})"
    notes = sorted({s for _, s in results if s != "identical"})
    return "identical" + (f" ({'; '.join(notes)})" if notes else "")


def run(table: Table, out: Path) -> str | None:
    """Run the table's commands into ``out``; None, or why they failed."""
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.txt").open("w", encoding="utf-8")
    paths = [str(REPO / "src"), str(REPO / "scripts"), os.environ.get("PYTHONPATH", "")]
    # unbuffered, so a failure is the log's last line rather than a buffered print
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in paths if p), PYTHONUNBUFFERED="1")
    for command in table.commands:
        argv = [
            sys.executable,
            *(a.replace("{out}", str(out)) for a in command),
        ]
        shown = [a if "\n" not in a else "<inline>" for a in argv[1:]]
        log.write("$ python " + " ".join(shown) + "\n")
        log.flush()
        try:
            done = subprocess.run(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as error:
            log.close()
            return f"could not start: {error}"
        if done.returncode:
            log.close()
            tail = (out / "log.txt").read_text(encoding="utf-8").strip().splitlines()
            return f"exit {done.returncode}: {tail[-1][:160] if tail else ''}"
    log.close()
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="print the tables; read no data")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="re-derive only these tables")
    parser.add_argument("--out", type=Path, default=REPO / "results/from_vast")
    parser.add_argument(
        "--from-public",
        type=Path,
        metavar="DIR",
        help="download the sources from the public data release into DIR and read them there",
    )
    args = parser.parse_args(argv)
    names = [t.name for t in TABLES]
    unknown = sorted(set(args.only or ()) - set(names))
    if unknown:
        parser.error(f"unknown table(s) {', '.join(unknown)}; choose from {', '.join(names)}")
    tables = [t for t in TABLES if not args.only or t.name in args.only]
    if args.from_public and not args.list:
        files, size = fetch_public(tables, args.from_public)
        print(
            f"public release: {files} files ({size / 1e9:.2f} GB) downloaded to {args.from_public}"
        )
        os.environ[MOUNT_ENV] = str(args.from_public.resolve())
    mount = os.environ.get(MOUNT_ENV) or DEFAULT_MOUNT
    if args.list:
        print(f"VAST archive: {vast_root()} ({MOUNT_ENV}={mount})")
        for table in tables:
            print(f"{table.name}\t{'; '.join(table.sources)}\t{table.committed}")
        return 0
    if not vast_root().is_dir():
        print(
            f"{vast_root()} is not a folder: mount \\\\allen\\aics\\bfs and set {MOUNT_ENV} "
            f"(default {DEFAULT_MOUNT}).",
            file=sys.stderr,
        )
        return 2
    report = []
    status = 0
    for table in tables:
        out = args.out / table.name
        failure = run(table, out)
        if failure:
            line = f"DIFFERENT (could not re-derive: {failure}; see {out / 'log.txt'})"
            results = []
        else:
            results = compare(out, REPO / table.committed, committed_files(table), table.ignore)
            line = verdict(results)
        status |= line.startswith("DIFFERENT")
        print(f"{table.name}\t{table.sources[0]}\t{line}", flush=True)
        report += [(table.name, f"{table.committed}/{n}", s) for n, s in results] or [
            (table.name, table.committed, line)
        ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.tsv").write_text(
        "table\tcommitted\tresult\n" + "".join("\t".join(r) + "\n" for r in report),
        encoding="utf-8",
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
