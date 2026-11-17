"""Stage the Figure S3 / S5 boundary-alignment data from a BFS run folder (``bfs_run``).

The run's Figure 2 (H2B nuclei, channel 1) and Figure 3 (CAAX cells, channel 0)
projects supply, for the 8 boundary stacks of each figure (``boundary_alignment.SUBSET``),
the raw and restored images and the masks of 4 models x 2 inputs; the restored cpdino
mask is the reference. Figure 3 also needs each cell mask as it was before nuclei/cell
harmonisation: ``segment`` rows with input ``raw_before_harmonization`` and
``restored_before_harmonization`` (same chains as ``raw`` and ``restored``). From those
files alone this stager recomputes, with this repository's code::

    reference rows      the Figure 2/3 matched-cpdino reference table rows of the 16 stacks
                        (score_matched_benchmark.reference_info + the scorers' compare)
    edge metrics        vendor/boundary_alignment/run_matched_benchmark.py on the GPU:
                        restored-image, raw-image (raw masks) and pre-harmonisation scorings
    edge ceiling        scripts/boundary_alignment_shift_ceiling.py (CAAX on the GPU, H2B CPU)
    shape               boundary_alignment_shape.mask_shapes
    membrane CNR        scripts/boundary_alignment_membrane_cnr.py
    reduction           boundary_alignment.main(..., ceiling=True) with the reviewed exclusions
    paired changes      scripts/stage_boundary_paired.write

and writes::

    <out>/boundary_alignment_2026-10-15/figure{2,3}/{curves,summary}.csv,
        reference_objects.csv.gz, provenance.json; figure3/membrane_shell.csv
    <out>/boundary_paired_2026-10-22/   (the five derived tables)

Not staged, so the published copies stay: ``excluded_objects.csv`` (human debris review),
the rest of ``boundary_alignment_2026-10-15`` (no figure reads it), the frozen 2026-09-28
tables (pre-regeneration masks, reduced by the 2026-09-29 code) and the human perimeter
dataset.

The edge metric and the shift ceiling run in a separate interpreter with CuPy,
``BFS_FIGURES_EDGE_PYTHON`` (the published runs: Python 3.13.13, numpy 2.4.6, scipy
1.18.0, scikit-image 0.26.0, CuPy 14.2.0), on the GPUs in ``BFS_FIGURES_GPUS``
(comma-separated, default ``0``). Called by ``scripts/stage_from_run.py``.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from score_figure2_reference_options import compare
from score_matched_benchmark import digest, keep_ids, read, reference_info
from stage_boundary_paired import write as write_paired

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project, resolve
from bfs_figures.workflows.production import boundary_alignment as ba
from bfs_figures.workflows.production.boundary_alignment_shape import mask_shapes

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
VENDOR = SCRIPTS / "vendor/boundary_alignment"
FIGURES = ["supp_figure_3", "supp_figure_5"]
DATASET = "boundary_alignment_2026-10-15"
PAIRED = "boundary_paired_2026-10-22"
EXCLUSIONS = ROOT / "data" / DATASET / "excluded_objects.csv"
"""Human debris/fragment decisions: a non-BFS input, read from the published data."""
REFERENCE_TABLE = (
    "figure{n}_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz"
)
CHAINS = {"raw": "Raw_Crop", "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"}
BEFORE = "_before_harmonization"
INPUTS = ("raw", "restored")
SPEC = {
    2: dict(channel=1, kind="nuclei", layer="h2b_denoised", variant="nuclei"),
    3: dict(channel=0, kind="membrane", layer="caax_denoised", variant="cell_by_nuclei_expand"),
}
SPACING = {"H": [0.5, 0.161888, 0.161888], "L": [0.5, 0.1625, 0.1625]}
"""The ND2 headers' spacing, as the published scorers and run_matched_benchmark use."""
POWER = {"H": "high", "L": "low"}
STACK_ORDER = {
    2: (
        "F2-H-S24",
        "F2-L-S21",
        "F2-H-S00",
        "F2-H-S05",
        "F2-L-S05",
        "F2-L-S11",
        "F2-L-S14",
        "F2-H-S17",
    ),
    3: (
        "F3-H-S07",
        "F3-L-S00",
        "F3-H-S00",
        "F3-H-S13",
        "F3-H-S17",
        "F3-L-S08",
        "F3-L-S12",
        "F3-L-S18",
    ),
}
"""The boundary stacks in the Figure 2/3 studies' record order, which is the row order of
their reference tables and so of every table the reduction joins to them."""
METRIC_SHA256 = "414be59f9d328e1f51437ce06ac694ab5f08fe0e88f6b46da691ef38cecb9b3d"
GPU_SLOTS, MARGIN_GB = 2, 4
"""Concurrent jobs per GPU, and the free memory each needs beyond its estimate, as in the
published republish scheduler (``republish_v5/sched.py`` and ``slots.json``)."""
JOB_GB = {"nuclei": 8, "membrane": 24}
"""The published jobs' GPU estimates; a shift job's is its CuPy cap plus 4 GB."""
SHIFT_CAP_GB = (22, 32)
"""The shift script's CuPy cap: 22 GB, and 32 GB for a stack over 1e9 voxels, whose
smallest Meijering slab needs ~26 GB (F3-L-S18 failed twice at 22). The cap sets only
the slab size, and slabs reproduce the full-volume result exactly."""
VERSIONS = (
    "import sys, numpy, scipy, skimage, cupy; print('python', sys.version.split()[0], 'numpy', "
    "numpy.__version__, 'scipy', scipy.__version__, 'skimage', skimage.__version__, 'cupy', "
    "cupy.__version__)"
)
SHIFT_DRIVER = """
import importlib.util, sys
from pathlib import Path
vendor, script, root, stack, gpu = sys.argv[1:6]
sys.path.insert(0, vendor)
import boundary_alignment_metric  # the vendored copy, before the script adds its F: folder
spec = importlib.util.spec_from_file_location("shift_ceiling", script)
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
assert sc.bam is boundary_alignment_metric, sc.bam.__file__
sc.ROOT = Path(root)
sc.OUT_ROOT = sc.ROOT / "matched_benchmark_results_shifts"
sc.OUT_ROOT.mkdir(parents=True, exist_ok=True)
sc.run(stack, gpu=gpu == "1")
print("done", stack, flush=True)
"""


def stack_id(cohort: str, index: int) -> str:
    return f"{cohort}-S{index:02d}"


def parse_stack(stack: str) -> tuple[str, int]:
    cohort, index = stack.rsplit("-S", 1)
    return cohort, int(index)


def mask_of(rows: list[HandoffRow], cohort: str, model: str, label: str, index: int, ch: int):
    """The mask one segment row supplies for scene ``index``, from its own chain's folder."""
    sources = resolve(rows, "segment", cohort, model, label)
    if index not in sources:
        raise BfsRunError(f"{cohort} {model} {label}: no project segments scene {index}")
    seg: Project = sources[index]
    chain = CHAINS[label.removesuffix(BEFORE)]
    folder = seg.mask_folder().name
    if not folder.startswith(chain + "_"):
        raise BfsRunError(f"{seg.path}: {label} masks are in {folder}, not {chain}_*")
    return seg.mask(seg.scenes()[index], ch)


def build(rows: list[HandoffRow]) -> tuple[list[dict], list[dict], dict[int, list[dict]]]:
    """(edge-metric manifest, pre-harmonisation manifest, reference records per figure).

    The manifests have the layout of run_matched_benchmark.py's ``manifest.json``; a
    record is what score_matched_benchmark.reference_info reads, plus its eight masks.
    """
    manifest, preharm, records = [], [], {2: [], 3: []}
    for number, spec in SPEC.items():
        by_id = {}
        for stack in ba.SUBSET[number]:
            cohort, index = parse_stack(stack)
            pre = resolve(rows, "preprocess", cohort)
            if index not in pre:
                raise BfsRunError(f"{cohort}: no preprocess project holds scene {index}")
            project = pre[index]
            scene = project.scenes()[index]
            raw = project.image(CHAINS["raw"], scene, spec["channel"])
            restored = project.image(CHAINS["restored"], scene, spec["channel"])
            predictions = {
                f"{model}_{inp}": str(mask_of(rows, cohort, model, inp, index, spec["channel"]))
                for model in ba.MODELS
                for inp in INPUTS
            }
            entry = dict(
                stack=stack,
                group=cohort,
                channel=spec["kind"],
                raw=str(raw),
                restored=str(restored),
                reference=predictions["cpdino_restored"],
                predictions=predictions,
            )
            manifest.append(entry)
            if number == 3:
                before = {
                    f"{model}_{inp}": str(
                        mask_of(rows, cohort, model, inp + BEFORE, index, spec["channel"])
                    )
                    for model in ba.MODELS
                    for inp in INPUTS
                }
                preharm.append({**entry, "predictions": before})
            by_id[stack] = dict(
                id=stack,
                figure=number,
                power=POWER[cohort[-1]],
                scene=scene,
                spacing_zyx_um=SPACING[cohort[-1]],
                layers={
                    "raw_image": dict(path=str(raw)),
                    spec["layer"]: dict(path=str(restored)),
                    "reference": dict(path=predictions["cpdino_restored"]),
                },
                predictions=predictions,
            )
        records[number] = [by_id[s] for s in STACK_ORDER[number]]
    return manifest, preharm, records


def current_reference_info(work: Path, record: dict, ref: np.ndarray):
    """``reference_info``, recomputed when its cache under ``work`` was made from another
    reference mask or raw image (it checks only the reference, and asserts rather than redo)."""
    meta = work / "analysis/reference" / record["id"] / "metadata.json"
    if meta.is_file():
        cached = json.loads(meta.read_text())
        layers = record["layers"]
        if (cached["reference_sha256"], cached["raw_sha256"]) != (
            digest(layers["reference"]["path"]),
            digest(layers["raw_image"]["path"]),
        ):
            shutil.rmtree(meta.parent)
    return reference_info(work, record, ref)


def reference_rows(record: dict, work: Path) -> pd.DataFrame:
    """One stack's rows of the matched-cpdino reference table: the retained reference
    objects with each case's best overlap, as score_figure{2,3}_reference_options'
    score_scene builds them (Figure 2's scorer also adds two prediction-volume columns,
    which nothing here reads)."""
    number = record["figure"]
    ref = read(record["layers"]["reference"]["path"])
    info, _ = current_reference_info(work, record, ref)
    reference = info[info.retained].copy()
    rids = reference.gt_label.to_numpy(dtype=int)
    frames = []
    for model in ba.MODELS:
        for inp in INPUTS:
            is_self = model == "cpdino" and inp == "restored"
            if is_self:
                pred, pids = ref, rids
            else:
                pred = read(record["predictions"][f"{model}_{inp}"])
                if pred.shape != ref.shape:
                    raise BfsRunError(f"{record['id']} {model} {inp}: mask shape {pred.shape}")
                pids = keep_ids(pred)
            _, best, bestid = compare(ref, pred, rids, pids, self_reference=is_self)
            frame = reference.copy()
            frame["best_iou"], frame["best_prediction_id"] = best, bestid
            frame["detected_at_05"] = best >= 0.5
            identity = dict(
                figure=number,
                stack=record["id"],
                power=record["power"],
                model=model,
                input=inp,
                variant=SPEC[number]["variant"],
                reference_option="matched_cpdino",
                self_reference=is_self,
            )
            for key, value in identity.items():
                frame[key] = value
            frames.append(frame)
            del pred
    return pd.concat(frames)


def reference_table(records: list[dict], work: Path, workers: int) -> pd.DataFrame:
    """The reference table of these stacks, in their order.

    Each stack's rows go through a CSV and are read back before they are joined, as the
    scorers' ``score_scene`` and ``export`` do. That round trip is part of the published
    values: pandas' float parser is not round-trip exact before 3.1, so it moves some
    values by an ulp, and skipping it gives a table that differs in the last digit.
    """
    scenes = work / "scenes"
    with ProcessPoolExecutor(workers) as pool:
        frames = list(pool.map(reference_rows, records, [work] * len(records)))
    paths = []
    for record, frame in zip(records, frames, strict=True):
        path = scenes / record["id"] / "objects.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, compression="gzip")
        paths.append(path)
    return pd.concat([pd.read_csv(p) for p in paths])


def shape_tables(manifest: list[dict], preharm: list[dict], target: Path, workers: int) -> None:
    """``figure{2,3}_shape.csv.gz`` as boundary_alignment_shape.main writes them, with each
    pre-harmonisation mask taken from its own handoff row."""
    before = {e["stack"]: e["predictions"] for e in preharm}
    jobs = []
    for e in manifest:
        spacing = tuple(SPACING[e["group"][-1]])
        for key, path in e["predictions"].items():
            model, inp = key.rsplit("_", 1)
            jobs.append((e, model, inp, "saved", path, spacing))
            if e["channel"] == "membrane":
                jobs.append((e, model, inp, "pre_harmonization", before[e["stack"]][key], spacing))
    with ProcessPoolExecutor(workers) as pool:
        frames = list(pool.map(mask_shapes, [j[4] for j in jobs], [j[5] for j in jobs]))
    target.mkdir(parents=True, exist_ok=True)
    for number, kind in ((2, "nuclei"), (3, "membrane")):
        table = pd.concat(
            [
                f.assign(stack=e["stack"], model=model, input=inp, masks=masks)
                for (e, model, inp, masks, _, _), f in zip(jobs, frames, strict=True)
                if e["channel"] == kind
            ],
            ignore_index=True,
        )
        table.to_csv(target / f"figure{number}_shape.csv.gz", index=False)


def preharmonization_lookup(manifest: list[dict], preharm: list[dict], work: Path) -> Path:
    """The manifest boundary_alignment.preharmonization_reference reads.

    That function finds each pre-harmonisation mask as ``cell_before_harmonization.tif``
    beside the saved mask (the job runner's layout) and matches it in memory, as the
    published reduction did; a BFS run keeps it in its own project, so each one is linked
    into a folder of that name. (Reading the matches back from a CSV cache instead would
    put them through pandas' float parser, which is not round-trip exact before 3.1.)
    """
    before = {e["stack"]: e["predictions"] for e in preharm}
    lookup = []
    for e in manifest:
        if e["stack"] not in before:
            continue
        predictions = {}
        for key, path in before[e["stack"]].items():
            folder = work / "preharmonization_masks" / e["stack"] / key
            folder.mkdir(parents=True, exist_ok=True)
            link = folder / "cell_before_harmonization.tif"
            if link.is_symlink():
                link.unlink()
            link.symlink_to(Path(path).resolve())
            predictions[key] = str(folder / "cell.tif")  # only its folder is used
        lookup.append({**e, "predictions": predictions})
    path = work / "optimized/manifest_preharmonization_lookup.json"
    write_json(path, lookup)
    cache = work / "matched_benchmark_tables/figure3_preharmonization_best_matches.csv"
    cache.unlink(missing_ok=True)  # a cache from an earlier attempt would be read instead
    return path


# --------------------------------------------------------------------------
# Edge-metric and shift-ceiling jobs (separate interpreter, GPU)
# --------------------------------------------------------------------------


@dataclass
class Job:
    name: str
    args: list[str]
    gb: int | None
    """GPU memory estimate; None runs on the CPU."""
    env: dict[str, str] = field(default_factory=dict)
    out: Path | None = None
    """The folder an edge-metric job resumes from; kept only if it finished on ``inputs``."""
    inputs: str = ""
    """sha256 over the job's arguments and the content of every file it reads."""


COMPLETE = ".complete"
"""Written into a job's ``out`` when it exits 0, holding its ``inputs``. run_matched_benchmark
and the shift ceiling skip any mask whose CSV exists, so a folder without it (a killed job's
partial CSVs) or with other inputs (a reused --work) is cleared before the job runs."""


def job_inputs(args: list[str], entry: dict, digests: dict[str, str]) -> str:
    images = [entry[k] for k in ("raw", "restored", "reference") if k in entry]
    files = sorted({*images, *entry["predictions"].values()})
    for f in files:
        if f not in digests:
            digests[f] = digest(f)
    record = dict(args=args, files={f: digests[f] for f in files})
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def plan_jobs(python: str, work: Path, manifest: list[dict], preharm: list[dict]) -> list[Job]:
    """Every per-stack run the published S3/S5 regeneration made (``s3s5.jobs``).

    Each run_matched_benchmark job writes into its own folder (the script rewrites a
    summary table from every CSV under its output folder, which concurrent jobs would
    race on); the reduction reads the stack folders through links under one root.
    """
    driver = [python, "-u", str(VENDOR / "run_matched_benchmark.py")]
    common = ["--gpu", "--dtype", "float32", "--min-free-gb", "40", "--search-um", "1.5"]
    jobs = []
    kinds = [
        ("A", "manifest.json", "matched_benchmark_results", []),
        (
            "B",
            "manifest.json",
            "matched_benchmark_results_raw_image",
            ["--image", "raw", "--inputs", "raw"],
        ),
        (
            "C",
            "manifest_preharmonization.json",
            "matched_benchmark_results_preharmonization",
            ["--offsets-only"],
        ),
    ]
    before = {e["stack"]: e for e in preharm}
    digests: dict[str, str] = {}
    for e in manifest:
        stack, gb = e["stack"], JOB_GB[e["channel"]]
        for tag, man, _, extra in kinds:
            if tag == "C" and stack not in before:
                continue
            out = work / "jobs" / f"{tag}_{stack}"
            args = [
                *driver,
                str(work / "optimized" / man),
                str(out),
                *common,
                *extra,
                "--stacks",
                stack,
            ]
            entry = before[stack] if tag == "C" else e
            jobs.append(
                Job(f"{tag}_{stack}", args, gb, out=out, inputs=job_inputs(args, entry, digests))
            )
        shift = [
            python,
            "-u",
            "-c",
            SHIFT_DRIVER,
            str(VENDOR),
            str(SCRIPTS / "boundary_alignment_shift_ceiling.py"),
            str(work),
            stack,
        ]
        out = work / "matched_benchmark_results_shifts" / stack
        if e["channel"] == "membrane":
            with tifffile.TiffFile(e["restored"]) as tif:
                voxels = int(np.prod(tif.series[0].shape))
            cap = SHIFT_CAP_GB[voxels > 1e9]
            args, gb, env = [*shift, "1"], cap + 4, {"BA_GPU_CAP_GB": str(cap)}
        else:
            args, gb, env = [*shift, "0"], None, {}
        inputs = job_inputs(args, e, digests)
        jobs.append(Job(f"shift_{stack}", args, gb, env, out=out, inputs=inputs))
    return jobs


def link_results(work: Path, manifest: list[dict], preharm: list[dict]) -> None:
    membrane = {e["stack"] for e in preharm}
    for tag, root in (
        ("A", "matched_benchmark_results"),
        ("B", "matched_benchmark_results_raw_image"),
        ("C", "matched_benchmark_results_preharmonization"),
    ):
        (work / root).mkdir(parents=True, exist_ok=True)
        for e in manifest:
            if tag == "C" and e["stack"] not in membrane:
                continue
            link = work / root / e["stack"]
            if not link.exists():
                link.symlink_to(work / "jobs" / f"{tag}_{e['stack']}" / e["stack"])


def free_gb(device: str) -> float:
    """Free memory on one GPU (``nvidia-smi``); unknown counts as enough."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                device,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
        return int(out.strip()) / 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return float("inf")


def run_jobs(
    jobs: list[Job],
    devices: list[str],
    logs: Path,
    cpu_slots: int = 2,
    poll: float = 15,
    settle: float = 20,
) -> list[str]:
    """Run the jobs as the published republish scheduler did; return the failed names.

    A GPU job starts on a device with a free slot (GPU_SLOTS) and at least its estimate
    plus MARGIN_GB of free memory, measured; after a start the device is left ``settle``
    seconds so the job can allocate before the next measurement. Each job's output is in
    ``logs/<name>.log``.
    """
    logs.mkdir(parents=True, exist_ok=True)
    pending, running, failed = list(jobs), {}, []
    outs = {j.name: j.out for j in jobs}
    inputs = {j.name: j.inputs for j in jobs}
    while pending or running:
        for name, (proc, _, log) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            del running[name]
            print(f"  {name}: {'done' if rc == 0 else f'FAILED (rc {rc})'}", flush=True)
            if rc:
                failed.append(name)
            elif outs[name] is not None:
                (outs[name] / COMPLETE).write_text(inputs[name], encoding="utf-8")
        free = {d: free_gb(d) for d in devices} if pending else {}
        for job in list(pending):
            if job.gb is None:
                if sum(d is None for _, d, _ in running.values()) >= cpu_slots:
                    continue
                device = None
            else:
                device = next(
                    (
                        d
                        for d in devices
                        if sum(x == d for _, x, _ in running.values()) < GPU_SLOTS
                        and free[d] >= job.gb + MARGIN_GB
                    ),
                    None,
                )
                if device is None:
                    continue
                free[device] -= job.gb
            pending.remove(job)
            if job.out is not None:
                marker = job.out / COMPLETE
                if not marker.is_file() or marker.read_text(encoding="utf-8") != job.inputs:
                    shutil.rmtree(job.out, ignore_errors=True)
                job.out.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                **job.env,
                "MPLBACKEND": "Agg",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": device or "",
            }
            log = open(logs / f"{job.name}.log", "w", encoding="utf-8")  # noqa: SIM115
            proc = subprocess.Popen(
                job.args, env=env, cwd=logs, stdout=log, stderr=subprocess.STDOUT
            )
            running[job.name] = (proc, device, log)
            if device is not None:
                time.sleep(settle)
        if running:
            time.sleep(poll)
    return failed


def edge_python() -> tuple[str, str]:
    """(interpreter, its version line); it must import CuPy and the metric's dependencies."""
    python = os.environ.get("BFS_FIGURES_EDGE_PYTHON", sys.executable)
    probe = subprocess.run(
        [python, "-c", VERSIONS + "; import joblib, tifffile, pandas, matplotlib"],
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise BfsRunError(
            f"{python} cannot run the GPU edge metric ({probe.stderr.strip().splitlines()[-1:]}). "
            "Set BFS_FIGURES_EDGE_PYTHON to an interpreter with CuPy; the published runs used "
            "python 3.13.13, numpy 2.4.6, scipy 1.18.0, skimage 0.26.0, cupy 14.2.0"
        )
    return python, probe.stdout.strip()


# --------------------------------------------------------------------------
# Reduction (this repository's boundary_alignment.main, roots pointed at the work folder)
# --------------------------------------------------------------------------


@contextlib.contextmanager
def reduction_roots(work: Path, mask_manifest: Path):
    """Point boundary_alignment's module-level roots at ``work`` and restore them after."""
    names = (
        "RESULTS_ROOT",
        "RAW_IMAGE_ROOT",
        "SHIFTS_ROOT",
        "PREHARM_ROOT",
        "METRIC_SCRIPT",
        "MASK_MANIFEST",
        "FULL_TABLES",
        "REFERENCE_TABLES",
        "DATA_DIR",
    )
    saved = {n: getattr(ba, n) for n in names}
    saved_defaults = ba.attach_edge_ceiling.__defaults__
    try:
        ba.RESULTS_ROOT = work / "matched_benchmark_results"
        ba.RAW_IMAGE_ROOT = work / "matched_benchmark_results_raw_image"
        ba.SHIFTS_ROOT = work / "matched_benchmark_results_shifts"
        ba.attach_edge_ceiling.__defaults__ = (ba.SHIFTS_ROOT,)
        ba.PREHARM_ROOT = work / "matched_benchmark_results_preharmonization"
        ba.METRIC_SCRIPT = VENDOR / "boundary_alignment_metric.py"
        ba.MASK_MANIFEST = mask_manifest
        ba.FULL_TABLES = work / "matched_benchmark_tables"
        ba.DATA_DIR = work / "data"
        ba.REFERENCE_TABLES = {n: ba.DATA_DIR / REFERENCE_TABLE.format(n=n) for n in (2, 3)}
        yield
    finally:
        for n, v in saved.items():
            setattr(ba, n, v)
        ba.attach_edge_ceiling.__defaults__ = saved_defaults


def membrane_cnr(manifest_path: Path, reference: Path, out: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "boundary_alignment_membrane_cnr", SCRIPTS / "boundary_alignment_membrane_cnr.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MANIFEST, module.REFERENCE, module.OUT = manifest_path, reference, out
    module.main()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def checks(out: Path) -> None:
    """What the S3/S5 renderers rely on, checked before the stage is handed over."""
    for number in (2, 3):
        folder = out / DATASET / f"figure{number}"
        objects = pd.read_csv(folder / "reference_objects.csv.gz")
        assert set(objects["stack"]) == set(ba.SUBSET[number]), number
        assert set(objects.scoring) == {"restored_image", "own_input"}, number
        assert objects.edge_ceiling.notna().any(), number
        curves = pd.read_csv(folder / "curves.csv")
        assert curves.row.str.startswith("ridge_vs_").any(), number
        prov = json.loads((folder / "provenance.json").read_text())
        assert prov["metric_script_sha256"] == METRIC_SHA256
    paired = json.loads((out / PAIRED / "provenance.json").read_text())
    assert paired["sha256"] == digest(out / DATASET / "figure3/reference_objects.csv.gz")


def gpu_devices() -> list[str]:
    """``BFS_FIGURES_GPUS`` (default ``0``) as device ids; an empty list would never schedule."""
    value = os.environ.get("BFS_FIGURES_GPUS", "0")
    devices = [d.strip() for d in value.split(",") if d.strip()]
    if not devices:
        raise BfsRunError(f"BFS_FIGURES_GPUS={value!r} names no GPU; give ids such as 0 or 0,1")
    return devices


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write the S3/S5 boundary datasets under ``out``; return what STAGE.json records."""
    if digest(VENDOR / "boundary_alignment_metric.py") != METRIC_SHA256:
        raise BfsRunError(f"{VENDOR}/boundary_alignment_metric.py is not the published metric")
    manifest, preharm, records = build(rows)
    python, versions = edge_python()
    print(f"edge metric: {python} ({versions})", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "optimized/manifest.json", manifest)
    write_json(work / "optimized/manifest_preharmonization.json", preharm)
    devices = gpu_devices()
    jobs = plan_jobs(python, work, manifest, preharm)
    print(f"{len(jobs)} edge-metric jobs on GPUs {devices}", flush=True)
    with ThreadPoolExecutor(1) as background:
        running = background.submit(run_jobs, jobs, devices, work / "logs")
        tables = work / "matched_benchmark_tables"
        for number, recs in records.items():
            table = reference_table(recs, work / "reference_tables", workers)
            path = work / "data" / REFERENCE_TABLE.format(n=number)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False, compression="gzip")
            print(f"figure {number}: reference rows for {len(recs)} stacks", flush=True)
        shape_tables(manifest, preharm, tables, workers)
        membrane_cnr(
            work / "optimized/manifest.json",
            work / "data" / REFERENCE_TABLE.format(n=3),
            out / DATASET / "figure3/membrane_shell.csv",
        )
        failed = running.result()
    if failed:
        raise BfsRunError(
            f"{len(failed)} edge-metric job(s) failed, e.g. {failed[:3]}; see {work / 'logs'}"
        )
    link_results(work, manifest, preharm)
    with reduction_roots(work, preharmonization_lookup(manifest, preharm, work)):
        for number in (2, 3):
            print(
                ba.main(
                    output_dir=out / DATASET, exclusions=EXCLUSIONS, ceiling=True, figures=(number,)
                )
            )
    source = out / DATASET / "figure3/reference_objects.csv.gz"
    write_paired(source, out / PAIRED, f"data/{DATASET}/figure3/reference_objects.csv.gz")
    checks(out)
    notes = [
        f"edge metric and shift ceiling ran in {python}: {versions}",
        f"{DATASET}/figure{{2,3}}/provenance.json name this run's work folder ({work}) as the "
        "results roots",
        f"not staged (published copies kept): {DATASET}/excluded_objects.csv (human review), "
        f"the rest of {DATASET} (no figure reads it), boundary_alignment_2026-09-28 (frozen "
        "tables from the pre-regeneration masks) and perimeter_human_2026-10-23 (human points)",
    ]
    return dict(figures=FIGURES, datasets=[DATASET, PAIRED], notes=notes)
