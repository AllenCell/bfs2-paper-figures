"""Stage Figure S10 data from a BFS run folder (see ``bfs_figures.library.bfs_run``).

Panels A/B (and Figure 1D) plot a throughput table; panel C plots TensorRT rebuild
reproducibility. The run names::

    benchmark,S10AB,<step>,,<folder>     one row per step of BFS's
        scripts/benchmark_performance.py sweep (run1, run2, den_P_cold, den_P_warm, den_Q,
        den_R, den_R2; warmup optionally): results.csv, configs/<variant>.csv and, for the
        segment steps (run with --keep-outputs), outputs/<variant>/<scene>/*_cp_masks.tif
    preprocess,S10C,<a..g>,,<project>    the seven denoise arms (bfs batch --stages preprocess)
    segment,S10C,<s1..s4>,,<project>     the four segmentation arms (--stages segment)

Each S10C project also holds ``run.log``, the stdout of its ``bfs batch``. This writes::

    <out>/performance/results.csv                      (scripts/reduce_october_throughput.py)
    <out>/trt_reproducibility_2026-10-22/comparisons.csv, source_audit.json
                                                       (scripts/stage_trt_reproducibility.py)

Label counts come from the saved masks. The timings are measurements: they are read from
each step's results.csv, where the harness recorded them (wall_s from its own clock around
the BFS call, inference and denoise seconds from BFS's log lines), and a re-run reproduces
them only approximately. Called by ``scripts/stage_from_run.py``; nothing here writes
``data/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from reduce_october_throughput import STEPS, read, throughput_rows, write
from stage_trt_reproducibility import CHAINS, STUDY, arms, compare
from stage_trt_reproducibility import write as write_trt

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, read_params, resolve

FIGURES = ["supp_figure_10"]
DATASETS = ["performance", "trt_reproducibility_2026-10-22"]
BENCHMARK = "S10AB"
REPRODUCIBILITY = "S10C"
SEGMENT_STEPS = ("run1", "run2", "warmup")
"""Segment steps whose saved masks are counted; warmup (engine builds) is optional."""
COMPARTMENTS = {
    "nuclei": ("seg_nuclei_input_source", "nuclei_channel_index", "lf_nuclei_channel_index"),
    "cell": ("seg_cell_input_source", "cyto_channel_index", "lf_cell_channel_index"),
}
"""Compartment -> (input-source key, fluorescence channel key, label-free channel key)."""


def benchmark_steps(rows: list[HandoffRow]) -> dict[str, Path]:
    """{step: folder} for the S10AB benchmark rows; every reduced step must be named once."""
    steps: dict[str, Path] = {}
    for r in rows:
        if r.role == "benchmark" and r.cohort == BENCHMARK:
            if r.model in steps:
                raise BfsRunError(f"handoff.csv: benchmark step {r.model} is named twice")
            steps[r.model] = r.project.path
    missing = [s for s in STEPS if s not in steps]
    if missing:
        raise BfsRunError(
            f"handoff.csv: no benchmark,{BENCHMARK} rows for steps {missing} "
            "(one row per scripts/benchmark_performance.py step folder)"
        )
    return steps


def mask_channel(params: dict[str, str], compartment: str) -> int:
    source, fluorescent, label_free = COMPARTMENTS[compartment]
    key = label_free if params.get(source, "") == "Label-Free" else fluorescent
    return int(float(params[key]))


def label_count(path: Path) -> int:
    """Distinct nonzero labels in a saved mask."""
    mask = tifffile.imread(path)
    return int(np.count_nonzero(np.bincount(mask.ravel())[1:]))


def mask_counts(steps: dict[str, Path], results: dict[str, list[dict]]) -> dict:
    """{(variant, compartment): labels} from every segment step's saved masks; must agree."""
    counts: dict[tuple[str, str], int] = {}
    for step in SEGMENT_STEPS:
        if step not in steps:
            continue
        folder = steps[step]
        for row in results[step]:
            variant = row["variant"]
            params = read_params(folder / "configs" / f"{variant}.csv")
            outputs = folder / "outputs" / variant
            scenes = sorted(p for p in outputs.iterdir() if p.is_dir()) if outputs.is_dir() else []
            if len(scenes) != 1:
                raise BfsRunError(
                    f"{outputs}: expected one saved scene folder, found {len(scenes)} "
                    "(run the benchmark with --keep-outputs)"
                )
            scene = scenes[0]
            for compartment in COMPARTMENTS:
                channel = mask_channel(params, compartment)
                found = sorted(scene.glob(f"{scene.name}_C{channel}_T*_cp_masks.tif"))
                if len(found) != 1:
                    raise BfsRunError(f"{scene}: expected one C{channel} mask, found {len(found)}")
                key = (variant, compartment)
                n = label_count(found[0])
                if counts.get(key, n) != n:
                    raise BfsRunError(
                        f"{found[0]}: {n} labels, but another step's {variant} {compartment} "
                        f"mask has {counts[key]}"
                    )
                counts[key] = n
    return counts


def stage_performance(rows: list[HandoffRow], out: Path) -> None:
    steps = benchmark_steps(rows)
    results = {s: read(folder / "results.csv") for s, folder in steps.items()}
    table = throughput_rows(results, mask_counts(steps, results))
    target = out / "performance"
    target.mkdir(parents=True)
    write(table, target / "results.csv")


def reproducibility_frames(rows: list[HandoffRow]) -> dict:
    """{stage: {arm: (three frames, run.log)}} from the S10C preprocess and segment rows."""
    role = {"denoise": "preprocess", "segmentation": "segment"}
    frames: dict[str, dict] = {}
    for stage, _, comparisons in STUDY:
        frames[stage] = {}
        for arm in arms(comparisons):
            projects = resolve(rows, role[stage], REPRODUCIBILITY, arm)
            if len(projects) != 1:
                raise BfsRunError(f"S10C {arm}: expected one scene, found {sorted(projects)}")
            [(index, project)] = projects.items()
            scene = project.scenes()[index]
            if stage == "segmentation" and project.mask_folder() != project.path / CHAINS[stage]:
                raise BfsRunError(
                    f"{project.path}: masks are in {project.mask_folder().name}, "
                    f"not {Path(CHAINS[stage]).name}"
                )
            folder = project.path / CHAINS[stage] / scene
            run_log = project.path / "run.log"
            if not run_log.is_file():
                raise BfsRunError(f"{project.path}: no run.log (the stdout of its bfs batch)")
            frames[stage][arm] = (sorted(folder.glob("*.tif")), run_log)
    return frames


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write S10's two datasets under ``out``; return what STAGE.json records."""
    stage_performance(rows, out)
    table, sources = compare(reproducibility_frames(rows))
    target = out / DATASETS[1]
    target.mkdir(parents=True)
    write_trt(table, sources, target, target)
    notes = [
        "performance/results.csv: label counts from the saved masks; timings as the "
        "benchmark harness recorded them in each step's results.csv (measurements)",
        "performance/results.csv: denoise dims_processed and the notes column are the "
        "reducer's fixed text, not read from the run",
    ]
    return dict(figures=FIGURES, datasets=DATASETS, notes=notes)
