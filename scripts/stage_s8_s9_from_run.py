"""Stage Figures S8 and S9 (and their part of Table S4) from a BFS run folder.

S8 plots tracking scaling and S9 segmentation scaling. Both read the receipts of BFS
scaling harness runs, not a per-scene project, so the run names each harness folder as a
``benchmark`` row (see ``bfs_figures.library.bfs_run``)::

    benchmark,S8,tracking_ladder,,<folder>   matched BFS/HOCT crop and tile ladder:
        scaling_limits.csv, scaling_fits.csv, object_counts.json (the harness's analysis) and
        runs/<arm>/point.json, with each run's tracker outputs under
        runs/<arm>/<tracker>/<dataset>/<seq>_RES/res_track.txt and, for BFS,
        <seq>_RES_bfs_app/tracked/ctc_S0/frame_statistics.csv
    benchmark,S8,cpu_ooc,,<folder>           masks-only CPU ladder: ladder/z<k>/tiles.json,
        big155/tiles.json, ladder_runs/<arm>/{runtime.json, app/performance_reports/...}
    benchmark,S8,gpu_queue,,<folder>         the 2026-10-22 queue: job2..job6 and JOBS.md
    benchmark,S9,in_memory,,<folder>         runs/<arm>/point.json of the in-memory C0/F3/F5 runs
    benchmark,S9,out_of_core,,<folder>       analysis/{points,fits,stages}.csv, compare.csv,
        runs/<arm>/point.json (WSL out-of-core), windows_runs/<arm>/ (native Windows: result.json,
        memory.tsv, counters.csv, run.log, volumes/PreprocessCrops/*_metadata.json,
        masks/nuclei_cp_masks.tif) and volumes/<point>.json
    benchmark,S9,beaker,,<folder>            the Beaker job folder: runs/<arm>/ (as Windows, with
        monitor.tsv, beaker_workload.json, beaker_job.log), code/, spec_h200_*.json, volumes/

This writes the seven datasets the figures and Table S4 read. What each value is:

- Derived from BFS outputs, and checked here: every saved Windows and Beaker mask is
  hashed and its distinct labels counted, which must equal the receipt's ``n_nuclei``;
  ``per_tile.csv`` is recomputed from each run's ``res_track.txt``; each BFS tracking run's
  per-frame object totals must equal ``object_counts.json`` (label-wrapped runs excepted).
- Measured by the route: wall times, memory, GPU memory and scratch, as each receipt
  recorded them, and the harness's compiled tables. They are copied byte for byte.
- Fixed text: which runs belong to which dated snapshot, and the importers' notes.

Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import stage_beaker_scaling_point
import stage_fresh_queue_tracking
import stage_ooc_tracking_scaling
import tifffile
from stage_windows_scaling_addendum import import_run

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow
from bfs_figures.library.performance_scaling import TRACKING_SERIES

FIGURES = ["supp_figure_8", "supp_figure_9"]
PERF = "performance_scaling_2026-10-05"
CORRECTED = "segmentation_scaling_2026-10-06_corrected"
WINDOWS = {
    "segmentation_scaling_2026-10-06_windows": (
        "lat_T0200_xy8",
        "lat_T0200_xy64",
        "lat_T0200_xy256",
    ),
    "segmentation_scaling_2026-10-08_windows": ("lat_T0200_xy512",),
}
"""Native-Windows runs per dated snapshot. The 10-06 runs were imported without their
input-volume record, so only the 10-08 run carries input_volume.json."""
BEAKER = "segmentation_scaling_2026-10-29_beaker"
BEAKER_ARM = "beaker_h200__s1_ds2__lat_T0200_xy1536__OOC_noroi"
FRESH = "tracking_fresh_2026-10-24"
OOC = "tracking_ooc_2026-10-22"
DATASETS = [PERF, CORRECTED, *WINDOWS, BEAKER, FRESH, OOC]
FOLDERS = {
    ("S8", "tracking_ladder"),
    ("S8", "cpu_ooc"),
    ("S8", "gpu_queue"),
    ("S9", "in_memory"),
    ("S9", "out_of_core"),
    ("S9", "beaker"),
}
"""(cohort, model) of every benchmark row this stager needs, each exactly once."""
PER_TILE_ARM = re.compile(r"(bfs|hoct)_ce(\d+)(_f10)?(_u32|_nocap|_rep)?$")
CHUNK_ROWS = 1024


def benchmark_folders(rows: list[HandoffRow]) -> dict[str, Path]:
    """{model: folder} for this stager's benchmark rows; each must be named once."""
    found: dict[str, Path] = {}
    for r in rows:
        if r.role == "benchmark" and (r.cohort, r.model) in FOLDERS:
            if r.model in found:
                raise BfsRunError(f"handoff.csv: benchmark,{r.cohort},{r.model} is named twice")
            found[r.model] = r.project.path
    missing = sorted(f"benchmark,{c},{m}" for c, m in FOLDERS if m not in found)
    if missing:
        raise BfsRunError(f"handoff.csv: no rows {missing} (one per scaling harness folder)")
    return found


def copy(source: Path, dest: Path, rel: str, records: list[dict], label: str) -> Path:
    """Copy ``source`` to ``dest/rel`` byte for byte and record it for source_index.json."""
    if not source.is_file():
        raise BfsRunError(f"{source}: missing")
    content = source.read_bytes()
    target = dest / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    records.append(
        dict(
            file=f"data/{dest.name}/{rel}",
            source=label,
            sha256=hashlib.sha256(content).hexdigest(),
            bytes=len(content),
        )
    )
    return target


def write_index(dest: Path, records: list[dict], **extra) -> None:
    index = dict(staged_by="scripts/stage_s8_s9_from_run.py", **extra, files=records)
    (dest / "source_index.json").write_text(json.dumps(index, indent=2) + "\n")


def per_tile(runs: Path) -> list[dict]:
    """Tracks and parent links per tile of every CE run, from its CTC res_track.txt.

    The tiles are exact copies, so a correct tracker gives the same numbers at every scale.
    Same rule as the harness's per_tile.py.
    """
    rows = []
    for d in sorted(runs.iterdir()):
        m = PER_TILE_ARM.match(d.name)
        if not m or not (d / "point.json").exists():
            continue
        track = next(d.glob(f"{m.group(1)}/*/01_RES/res_track.txt"), None)
        if track is None:
            continue
        x = int(m.group(2))
        lines = [line.split() for line in track.read_text().split("\n") if line.strip()]
        rows.append(
            {
                "arm": d.name,
                "tracker": m.group(1),
                "scale": x,
                "frames": 10 if m.group(3) else 40,
                "tracks_per_tile": round(len(lines) / x, 2),
                "parent_links_per_tile": round(sum(line[3] != "0" for line in lines) / x, 2),
            }
        )
    return rows


def check_per_tile_arms(rows: list[dict], limits: pd.DataFrame) -> None:
    """per_tile.csv must cover exactly the CE arms the ladder measured (scaling_limits.csv):
    per_tile skips an arm with no res_track.txt, which would drop it without a word."""
    measured = {a for a in limits.arm if PER_TILE_ARM.match(a)}
    found = {r["arm"] for r in rows}
    if found != measured:
        raise BfsRunError(
            f"per_tile.csv: CE arms of scaling_limits.csv with no runs/<arm>/<tracker>/*/01_RES/"
            f"res_track.txt {sorted(measured - found) or 'none'}; runs that it does not list "
            f"{sorted(found - measured) or 'none'}"
        )


def check_object_counts(ladder: Path, limits: pd.DataFrame, counts: dict) -> int:
    """Each BFS run's per-frame object totals against object_counts.json; returns runs checked."""
    checked = 0
    for row in limits.itertuples():
        # pre-fix rows describe earlier runs whose folders the final runs replaced
        if row.tracker != "BFS" or row.series not in TRACKING_SERIES:
            continue
        if "label-wrapped" in row.status:
            continue
        point = json.loads((ladder / "runs" / row.arm / "point.json").read_text())
        found = sorted(
            (ladder / "runs" / row.arm / "bfs" / point["dataset"]).glob(
                "*_RES_bfs_app/tracked/ctc_S0/frame_statistics.csv"
            )
        )
        if len(found) != 1:
            raise BfsRunError(f"{ladder / 'runs' / row.arm}: no single frame_statistics.csv")
        totals = pd.read_csv(found[0]).sort_values("timepoint").total_objects.tolist()
        if totals != counts[point["dataset"]]:
            raise BfsRunError(
                f"{found[0]}: per-frame object totals disagree with object_counts.json "
                f"for {point['dataset']}"
            )
        checked += 1
    return checked


def stage_tracking_ladder(ladder: Path, dest: Path, records: list[dict]) -> list[str]:
    raw = "raw/tracking"
    for name in ("scaling_limits.csv", "scaling_fits.csv", "object_counts.json"):
        copy(ladder / name, dest, f"{raw}/{name}", records, f"tracking_ladder/{name}")
    limits = pd.read_csv(ladder / "scaling_limits.csv")
    for arm in dict.fromkeys(limits.arm):
        copy(
            ladder / "runs" / arm / "point.json",
            dest,
            f"{raw}/receipts/{arm}/point.json",
            records,
            f"tracking_ladder/runs/{arm}/point.json",
        )
    rows = per_tile(ladder / "runs")
    check_per_tile_arms(rows, limits)
    target = dest / raw / "per_tile.csv"
    with open(target, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    content = target.read_bytes()
    records.append(
        dict(
            file=f"data/{dest.name}/{raw}/per_tile.csv",
            source="computed from tracking_ladder/runs/<arm>/<tracker>/*/01_RES/res_track.txt",
            sha256=hashlib.sha256(content).hexdigest(),
            bytes=len(content),
        )
    )
    counts = json.loads((ladder / "object_counts.json").read_text())
    checked = check_object_counts(ladder, limits, counts)
    return [
        f"{PERF}/raw/tracking/per_tile.csv: recomputed from {len(rows)} runs' res_track.txt",
        f"{PERF}/raw/tracking/object_counts.json: {checked} BFS runs' per-frame object totals "
        "(frame_statistics.csv) agree with it; the harness's own copy is staged",
    ]


def segmentation_arms(points: pd.DataFrame) -> list[tuple[str, bool]]:
    """(receipt arm, out of core) of every current WSL row of the compiled points table."""
    arms = []
    for row in points[points.platform.eq("wsl") & ~points.superseded].itertuples():
        ooc = row.variant == "OOC"
        prefix = "ooc__" if ooc else ""
        arms.append((f"{prefix}{row.series}__{row.point}__{row.variant}__trt16", ooc))
    return arms


def stage_segmentation(in_memory: Path, out_of_core: Path, out: Path) -> list[dict]:
    perf, records = out / PERF, []
    copy(
        out_of_core / "compare.csv",
        perf,
        "raw/segmentation/compare.csv",
        records,
        "out_of_core/compare.csv",
    )
    points = pd.read_csv(out_of_core / "analysis/points.csv")
    for arm, ooc in segmentation_arms(points):
        root, kind = (out_of_core, "out_of_core") if ooc else (in_memory, "in_memory")
        copy(
            root / "runs" / arm / "point.json",
            perf,
            f"raw/segmentation/receipts/{kind}/{arm}/point.json",
            records,
            f"{kind}/runs/{arm}/point.json",
        )
    return records


def label_histogram(path: str, page: int) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        plane = tif.pages[page].asarray(maxworkers=1)
    counts = np.zeros(1, dtype=np.int64)
    for start in range(0, plane.shape[0], CHUNK_ROWS):
        part = np.bincount(plane[start : start + CHUNK_ROWS].ravel())
        if part.size > counts.size:
            part[: counts.size] += counts
            counts = part
        else:
            counts[: part.size] += part
    return counts


def count_labels(mask: Path, workers: int) -> tuple[int, int]:
    """(distinct nonzero labels, largest label) of a saved mask, page by page."""
    with tifffile.TiffFile(mask) as tif:
        pages = len(tif.pages)
    total = np.zeros(1, dtype=np.int64)
    with ProcessPoolExecutor(max(1, workers)) as pool:
        for part in pool.map(label_histogram, [str(mask)] * pages, range(pages)):
            if part.size > total.size:
                part[: total.size] += total
                total = part
            else:
                total[: part.size] += part
    present = np.flatnonzero(total[1:])
    return int(present.size), int(present[-1] + 1) if present.size else 0


def check_mask_count(run_dir: Path, workers: int) -> str:
    receipt = json.loads((run_dir / "result.json").read_text())
    mask = run_dir / "masks/nuclei_cp_masks.tif"
    count, largest = count_labels(mask, workers)
    if count != receipt["n_nuclei"] or largest != count:
        raise BfsRunError(
            f"{mask}: {count} distinct labels (largest {largest}), but the receipt records "
            f"{receipt['n_nuclei']} compact nuclear labels"
        )
    return f"{receipt['arm']}: {count} labels counted in the saved mask, as the receipt records"


def stage_windows(out_of_core: Path, out: Path, workers: int) -> list[str]:
    notes = []
    for snapshot, points in WINDOWS.items():
        dest, runs, records = out / snapshot, [], []
        dest.mkdir(parents=True)
        for point in points:
            run_dir = out_of_core / "windows_runs" / f"win__s1_ds2__{point}__OOC"
            volume = out_of_core / "volumes" / f"{point}.json"
            with_volume = snapshot == "segmentation_scaling_2026-10-08_windows"
            run, files, _ = import_run(run_dir, volume if with_volume else None, dest, snapshot)
            runs.append(run)
            records += files
            notes.append(f"{snapshot}: {check_mask_count(run_dir, workers)}")
        write_index(dest, records, runs=runs)
    return notes


def stage_beaker(job: Path, out: Path, workers: int) -> str:
    run_dir = job / "runs" / BEAKER_ARM
    point = BEAKER_ARM.split("__")[2]
    stage_beaker_scaling_point.stage(
        run_dir,
        job / "volumes" / f"{point}.json",
        job,
        BEAKER,
        "2026-10-29",
        "segmentation_scaling_2026-10-08_windows",
        data=out,
    )
    return f"{BEAKER}: {check_mask_count(run_dir, workers)}"


def as_committed(dest: Path) -> None:
    """CRLF to LF in text files, as git stores this dataset (it is not marked -text)."""
    for path in dest.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            if b"\0" not in content and b"\r\n" in content:
                path.write_bytes(content.replace(b"\r\n", b"\n"))


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write S8's and S9's seven datasets under ``out``; return what STAGE.json records."""
    folders = benchmark_folders(rows)
    perf = out / PERF
    perf.mkdir(parents=True)
    records: list[dict] = []
    notes = stage_tracking_ladder(folders["tracking_ladder"], perf, records)
    records += stage_segmentation(folders["in_memory"], folders["out_of_core"], out)
    write_index(perf, records)
    corrected, records = out / CORRECTED, []
    for name in ("points.csv", "fits.csv", "stages.csv"):
        copy(
            folders["out_of_core"] / "analysis" / name,
            corrected,
            f"raw/segmentation/{name}",
            records,
            f"out_of_core/analysis/{name}",
        )
    write_index(corrected, records)
    notes += stage_windows(folders["out_of_core"], out, workers)
    notes.append(stage_beaker(folders["beaker"], out, workers))
    queue = folders["gpu_queue"]
    stage_fresh_queue_tracking.main(queue, queue / "JOBS.md", out / FRESH)
    as_committed(out / FRESH)
    stage_ooc_tracking_scaling.main(folders["cpu_ooc"], out / OOC, out / OOC)
    notes += [
        "S8/S9 timings, memory and scratch: as each harness receipt recorded them (measurements)",
        f"{PERF}, {CORRECTED}: the harness's compiled tables (scaling_limits, scaling_fits, "
        "points, fits, stages, compare) are staged as the route wrote them",
        f"{FRESH}: text files CRLF to LF, as the published copy was committed",
    ]
    return dict(figures=FIGURES, datasets=DATASETS, notes=notes)
