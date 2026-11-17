"""Stage Figure 6 (the Liberali organoid) from a BFS run folder (``bfs_figures.library.bfs_run``).

Figure 6 is the 2 x 2 raw/denoised x BFS/HOCT tracking comparison on one organoid. Its dataset,
``data/liberali_organoid_draft/``, is the output of the v9_main_lag1 figure pipeline (v23): scoring
against hand annotation, then the pipeline's own artwork (``figure_6.pdf``/``.svg``, kept as the
reference rendering; ``bfs-figures figure-6`` draws the journal page from the scored tables).
That pipeline's code is in this repository as ``analysis_source.zip``
(checksummed by the dataset's ``receipt.json``, with its pinned ``vendor/`` tree). In v9_main_lag1
the published preprocessing is segmented again on BFS main and both arms are BFS-tracked
(``track_reclaim_lag_frames=1``, BFS PR #903) and HOCT-tracked on those masks: the pipeline reads
images, masks and all four arms from ``regen_main_lag1/{fig6,hoct}_ft_<input>``, and only panel g's
idle-GPU timings from the published ``regen/timing_idle``. This stager

1. lays the handoff's projects out as the organoid project the pipeline expects (links only), under
   ``<work>/project`` (``WORKSPACE`` below names each path), with HOCT's ``stage/`` input links
   rebuilt from its ``frame_map.txt``, since a delivered folder holds no links;
2. extracts the archived pipeline to ``<work>/project/figure_preprocessing_ablation/v9_main_lag1``
   and puts the three project scripts it calls (``scripts/fig6_reference/``: the reference
   division scorer, the lineage-override check, the CTC converter its unit test runs) where it
   calls them;
3. runs ``run_all.py --in-place`` in a venv of the published build's packages (``RUNTIME``, made
   with ``uv``), CPU only;
4. writes ``<out>/liberali_organoid_draft/`` the way BFS's ``stage_snapshot.py`` froze it, keeping
   only what the run derived from BFS outputs (``NOT_STAGED`` stays published), and a
   ``receipt.json`` over the staged and published files together.

Handoff rows (cohort ``F6``; ``input`` is ``dn`` or ``raw``)::

    preprocess,F6,,<input>              the project holding preprocessed/ C0 (and C1) images
    segment,F6,liberali_cpsam_v5,<input>  the project holding segmented/ (fine-tuned masks)
    track,F6,bfs,<input>                the BFS tracking project (tracked/, run records,
                                        code_base_tracking.txt); it may hold no images or masks
    track,F6,hoct,<input>               HOCT's folder (RES/, frame_map.txt, resources.json)
    track,F6-timing,{bfs,hoct},<input>  the idle-GPU rerun of that tracking step (panel g)
    {preprocess,segment},F6-timing,,<sample>  the 40-frame timing samples (denoise_1_20, ...)
    track,F6-curation,bfs,{b4,b7_override}  the stock-model runs behind the curated lineage
    segment,F6-calibration,,raw_cp<c>_t<t>  the raw cell-probability calibration runs
    reference,F6,{gold,gold,founders,curated},{masks,divisions,reviewed,lineage}  hand annotation

Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow

ROOT = Path(__file__).resolve().parents[1]
DATASET = "liberali_organoid_draft"
PUBLISHED = ROOT / "data" / DATASET
FIGURES = ["figure_6"]
SCENE = "fused.ome_S0"
INPUTS = {"dn": "FixedOffsetCorrected_Denoised_Crop", "raw": "FixedOffsetCorrected_Crop"}
"""The preprocessed chain each input reads; its masks are ``segmented/<chain>_3d_flows``."""
FRAMES = range(1, 601)
REGEN = "sweeps/finetune/regen"
ARMS = "sweeps/finetune/regen_main_lag1"
WORKSPACE = {
    "arm": ARMS + "/fig6_ft_{input}",
    "images": ARMS + "/fig6_ft_{input}",
    "hoct": ARMS + "/hoct_ft_{input}",
    "timing_bfs": REGEN + "/timing_idle/fig6_ft_{input}",
    "timing_hoct": REGEN + "/timing_idle/hoct_ft_{input}",
    "code_base_tracking": ARMS + "/code_base_tracking.txt",
    "b4": "sweeps/seg/B4_bfs_T1_600",
    "b7_override": "sweeps/seg/B7_bfs_T1_600_override_resolved",
    "calibration": "sweeps/ablation/cal_{input}",
    "gold_masks": "sweeps/finetune/retrack/final_sweep/goldmask_fix10",
    "gold_divisions": "sweeps/finetune/retrack/final_sweep/tools/gold_v7_divisions.json",
    "founders": "sweeps/finetune/retrack/final_sweep/tools/founder_reference.json",
    "curated": "sweeps/seg/B4_op/lineage_edits/final",
    "pipeline": "figure_preprocessing_ablation/v9_main_lag1",
    "score_div": "sweeps/divfix/score_div.py",
    "verify_override": "analysis/verify_override_run.py",
    "ctc_to_json": "sweeps/ablation/ctc_to_json.py",
}
"""Where the pipeline's ``config.py`` and ``run_all.py`` look, relative to the project root.
``arm`` is the BFS tracking project, ``images`` the folder whose ``preprocessed/`` and
``segmented/`` it reads (in v9_main_lag1 the same folder)."""
RUNTIME = [
    "annotated-doc==0.0.5",
    "annotated-types==0.8.0",
    "click==8.5.0",
    "cloudpickle==3.1.2",
    "contourpy==1.4.0",
    "cycler==0.12.1",
    "donfig==0.8.1.post1",
    "fonttools==4.66.1",
    "geff==1.3.1.1.3",
    "geff-spec==1.3.0",
    "google-crc32c==1.8.0",
    "imagecodecs==2026.8.16",
    "imageio==2.38.1",
    "joblib==1.6.0",
    "kiwisolver==1.5.1",
    "lazy-loader==0.6",
    "llvmlite==0.50.0",
    "markdown-it-py==4.2.0",
    "matplotlib==3.11.2",
    "mdurl==0.1.2",
    "msgspec==0.22.0",
    "narwhals==2.27.1",
    "networkx==3.7",
    "numba==0.68.0",
    "numcodecs==0.17.0",
    "numpy==2.5.4",
    "packaging==26.3",
    "pandas==3.0.6",
    "pillow==12.3.0",
    "pyarrow==25.0.1",
    "pydantic==2.12.5",
    "pydantic-core==2.41.5",
    "pygments==2.21.0",
    "pyparsing==3.3.3",
    "python-dateutil==2.9.0.post0",
    "pyyaml==6.0.3",
    "rich==15.0.0",
    "scikit-image==0.26.0",
    "scikit-learn==1.9.1",
    "scipy==1.18.1",
    "shellingham==1.5.4",
    "six==1.17.0",
    "threadpoolctl==3.7.0",
    "tifffile==2026.9.20",
    "toolz==1.2.0",
    "tqdm==4.70.1",
    "typer==0.27.3",
    "typing-extensions==4.16.0",
    "typing-inspection==0.4.4",
    "zarr==3.4.1",
]
"""The published build's environment (``bfs2-trt11``, Python 3.13), installed package for package
with ``--no-deps``: the versions its ``runtime_versions.csv`` records, the ones that write the PDF
(matplotlib, fonttools, pillow) and everything the vendored traccuracy and skan and the GEFF check
import. A resolve cannot rebuild it: geff 1.3.1.1.3 declares numcodecs<0.16; that env ran 0.17.0."""
NOT_STAGED = {
    "analysis_source.zip": "the pipeline code itself, not a BFS output",
    "code_manifest.csv": "checksums of the pipeline code",
    "runtime_versions.csv": "the Python packages the pipeline ran in",
    "gold_inputs.csv": "checksums of the hand-annotated gold divisions and founder review",
    "gold_mask_inputs.csv": "checksums of the hand-painted gold masks",
    "gold_v7_divisions.json": "hand annotation (gold divisions)",
    "founder_reference.json": "hand annotation (reviewed founders)",
}
"""Published files the stager never writes: code, environment and hand annotation."""
DOCS = ("README.md", "captions.md", "checks.md", "figure6_caption.md")
REFERENCE_CHECKSUMS = {
    "gold_inputs.csv": ("file", "sha256"),
    "gold_mask_inputs.csv": ("t", "file", "sha256"),
}
"""The pipeline's record of the hand annotation it read, and the columns that identify it (not the
``source`` path, which names the workspace). The published copies stay, so a run must have read
exactly the published annotation."""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def one(rows: list[HandoffRow], role: str, cohort: str, model: str = "", input: str = "") -> Path:
    """The one project folder of these labels (Figure 6 has one scene, so no ``scenes`` rows)."""
    found = [r for r in rows if r.labels == (role, cohort, model, input)]
    if len(found) != 1:
        raise BfsRunError(
            f"handoff.csv: expected one {role} row for {cohort} {model} {input}, found {len(found)}"
        )
    if found[0].scenes is not None:
        raise BfsRunError(f"handoff.csv: Figure 6 has one scene; {role} {cohort} names scenes")
    return found[0].project.path


def inputs_of(rows: list[HandoffRow], role: str, cohort: str) -> dict[str, Path]:
    """{input label: project} for every row of one role and cohort."""
    return {
        r.input: one(rows, role, cohort, r.model, r.input)
        for r in rows
        if r.labels[:2] == (role, cohort)
    }


def link(target: Path, at: Path) -> None:
    at.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target.absolute(), at)


def link_entries(source: Path, at: Path, skip: tuple[str, ...] = ()) -> None:
    """A real folder ``at`` whose entries are links to ``source``'s (so entries can be replaced)."""
    at.mkdir(parents=True)
    for entry in sorted(source.iterdir()):
        if entry.name not in skip and not entry.name.startswith("."):
            link(entry, at / entry.name)


def require(path: Path, what: str) -> Path:
    if not path.exists():
        raise BfsRunError(f"{path}: missing ({what})")
    return path


def bfs_arm(rows: list[HandoffRow], input: str, at: Path, images: Path) -> None:
    """One BFS arm: the tracking project at ``at``, and at ``images`` the preprocessed/ and
    segmented/ of the preprocess and segment projects (the same folder when one ``bfs batch`` ran;
    the tracking project itself when it was not re-tracked on its own)."""
    track = one(rows, "track", "F6", "bfs", input)
    pre = one(rows, "preprocess", "F6", "", input)
    seg = one(rows, "segment", "F6", "liberali_cpsam_v5", input)
    link_entries(track, at, skip=("preprocessed", "segmented"))
    chain = INPUTS[input]
    for name, project, folder in (
        ("preprocessed", pre, chain),
        ("segmented", seg, f"{chain}_3d_flows"),
    ):
        require(project / name / folder / SCENE, f"{input} {name}")
        link(project / name, images / name)
    for name in (
        "resources.json",
        "started_preprocess_segment.txt",
        "run_track.log",
        "DONE_track",
        "configs/processing_parameters.csv",
        "paths_csv/file_list.csv",
        f"tracked/{chain}_3d_flows_tracked/{SCENE}/tracking_data.json",
    ):
        require(at / name, f"BFS {input} arm (run_arm.sh record or tracking output)")


def hoct_arm(rows: list[HandoffRow], input: str, arm: Path, at: Path) -> None:
    """HOCT's folder, with ``stage/`` rebuilt: t<i> -> the C0 image and mask in ``arm`` (the
    BFS arm's ``images`` folder)."""
    hoct = one(rows, "track", "F6", "hoct", input)
    link_entries(hoct, at, skip=("stage",))
    for name in ("RES/res_track.txt", "frame_map.txt", "resources.json", "DONE_hoct"):
        require(at / name, f"HOCT {input}")
    chain = INPUTS[input]
    pairs = [line.split() for line in (at / "frame_map.txt").read_text().splitlines() if line]
    if [b for _, b in pairs] != [f"T{t:04d}" for t in FRAMES]:
        raise BfsRunError(f"{hoct}/frame_map.txt does not map t000.. onto T0001-T0600 in order")
    for i, frame in pairs:
        image = arm / "preprocessed" / chain / SCENE / f"{SCENE}_C0_{frame}.tif"
        mask = arm / "segmented" / f"{chain}_3d_flows" / SCENE / f"{SCENE}_C0_{frame}_cp_masks.tif"
        for kind, source in (("images", image), ("masks", mask)):
            delivered = hoct / "stage" / kind / f"{i}.tif"
            if delivered.is_symlink() and delivered.resolve() != source.resolve():
                raise BfsRunError(
                    f"{delivered} -> {delivered.resolve()}, not the BFS arm's {source}"
                )
            os.makedirs(at / "stage" / kind, exist_ok=True)
            os.symlink(source, at / "stage" / kind / f"{i}.tif")


def build_workspace(rows: list[HandoffRow], work: Path) -> Path:
    """The organoid project the v9 pipeline reads, made of links into the run folder."""
    project = work / "project"
    path = WORKSPACE
    for input in INPUTS:
        images = project / path["images"].format(input=input)
        bfs_arm(rows, input, project / path["arm"].format(input=input), images)
        hoct_arm(rows, input, images, project / path["hoct"].format(input=input))
        for tracker in ("bfs", "hoct"):
            timing = one(rows, "track", "F6-timing", tracker, input)
            link_entries(timing, project / path[f"timing_{tracker}"].format(input=input))
    commits = {
        digest(require(one(rows, "track", "F6", "bfs", i) / "code_base_tracking.txt", "commit"))
        for i in INPUTS
    }
    if len(commits) != 1:
        raise BfsRunError("the two BFS arms record different code_base_tracking.txt")
    link(
        one(rows, "track", "F6", "bfs", "dn") / "code_base_tracking.txt",
        project / path["code_base_tracking"],
    )
    for name in ("b4", "b7_override"):
        link_entries(one(rows, "track", "F6-curation", "bfs", name), project / path[name])
    for name, folder in inputs_of(rows, "segment", "F6-calibration").items():
        link_entries(folder, project / path["calibration"].format(input=name))
    link_entries(one(rows, "reference", "F6", "gold", "masks"), project / path["gold_masks"])
    link_entries(one(rows, "reference", "F6", "curated", "lineage"), project / path["curated"])
    for key, model, input in (
        ("gold_divisions", "gold", "divisions"),
        ("founders", "founders", "reviewed"),
    ):
        file = one(rows, "reference", "F6", model, input) / Path(path[key]).name
        link(require(file, f"reference {model} {input}"), project / path[key])
    pipeline = project / path["pipeline"]
    receipt = json.loads((PUBLISHED / "receipt.json").read_text())
    zipped = PUBLISHED / "analysis_source.zip"
    if digest(zipped) != receipt["files"]["analysis_source.zip"]:
        raise BfsRunError(f"{zipped} does not match receipt.json; it is not the published pipeline")
    with zipfile.ZipFile(zipped) as z:
        z.extractall(pipeline)
    for name in ("data/cache", "figure", "logs"):
        (pipeline / name).mkdir(parents=True, exist_ok=True)
    timing = {
        **inputs_of(rows, "preprocess", "F6-timing"),
        **inputs_of(rows, "segment", "F6-timing"),
    }
    for sample, folder in timing.items():
        link_entries(folder, pipeline / "timing" / sample)
    for key in ("score_div", "verify_override", "ctc_to_json"):
        target = project / path[key]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "scripts/fig6_reference" / Path(path[key]).name, target)
    return project


def runtime(work: Path) -> Path:
    """A venv of exactly ``RUNTIME``; returns its python."""
    uv = shutil.which("uv") or os.environ.get("UV")
    if not uv:
        raise SystemExit("uv is needed to build the Figure 6 pipeline's pinned runtime")
    venv = work / "runtime"
    subprocess.run([uv, "venv", "--quiet", "--python", "3.13", str(venv)], check=True)
    python = venv / "bin" / "python"
    subprocess.run(
        [uv, "pip", "install", "--quiet", "--no-deps", "--python", str(python), *RUNTIME],
        check=True,
    )
    return python


def run_pipeline(project: Path, python: Path, workers: int) -> None:
    """``run_all.py --in-place`` in the published runtime, CPU only; its logs stay in ``logs/``."""
    pipeline = project / WORKSPACE["pipeline"]
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    env.update(
        CUDA_VISIBLE_DEVICES="",
        MPLBACKEND="Agg",
        FIG6_WORKERS=str(workers),
        FIG6_PIPELINE=str(pipeline),
    )
    print(f"running the Figure 6 pipeline in {pipeline} (about 30 min)", flush=True)
    result = subprocess.run(
        [str(python), str(pipeline / "run_all.py"), "--in-place"], cwd=project, env=env
    )
    if result.returncode:
        logs = sorted((pipeline / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
        tail = logs[-1].read_text(errors="replace").splitlines()[-15:] if logs else []
        raise SystemExit(
            f"the Figure 6 pipeline failed (exit {result.returncode}); last log "
            f"{logs[-1] if logs else '-'}:\n" + "\n".join(tail)
        )


def reference_rows(path: Path, columns: tuple[str, ...]) -> list[tuple[str, ...]]:
    with open(path, newline="", encoding="utf-8") as f:
        return [tuple(row[c] for c in columns) for row in csv.DictReader(f)]


def check_references(pipeline: Path) -> None:
    """Refuse a run whose hand annotation differs from the one the published dataset records."""
    for name, columns in REFERENCE_CHECKSUMS.items():
        if not (PUBLISHED / name).is_file():
            continue
        ran = reference_rows(require(pipeline / "data" / name, "pipeline output"), columns)
        if ran != reference_rows(PUBLISHED / name, columns):
            raise SystemExit(
                f"the run read hand annotation that differs from the published {name}; the "
                "staged dataset would keep the published annotation and its checksums"
            )


def collect(pipeline: Path, out: Path) -> tuple[list[str], list[str]]:
    """Write the dataset as stage_snapshot.py does; returns (staged names, notes)."""
    check_references(pipeline)
    target = out / DATASET
    target.mkdir(parents=True)
    produced = {
        "figure_6.pdf": pipeline / "figure/fig.pdf",
        "figure_6.svg": pipeline / "figure/fig.svg",
    }
    produced |= {p.name: p for p in sorted((pipeline / "data").glob("*.csv"))}
    produced |= {name: pipeline / name for name in DOCS}
    receipt = json.loads((PUBLISHED / "receipt.json").read_text())
    published = set(receipt["files"])
    staged, notes = [], []
    for name, source in produced.items():
        if name in NOT_STAGED:
            continue
        if name not in published:
            raise SystemExit(
                f"the pipeline wrote {name}, which the published dataset does not hold"
            )
        shutil.copy2(require(source, "pipeline output"), target / name)
        staged.append(name)
    missing = sorted(published - set(staged) - set(NOT_STAGED) - {"receipt.json"})
    if missing:
        raise SystemExit(f"the pipeline did not write {missing}")
    files = {}
    for name in sorted(published - {"receipt.json"}):
        files[name] = digest(target / name if name in staged else PUBLISHED / name)
    differ = [n for n in staged if files[n] != receipt["files"][n]]
    receipt["files"] = files
    (target / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    staged.append("receipt.json")
    notes.append(
        f"{DATASET}: staged {len(staged)} of {len(published)} files; {len(differ)} differ from the "
        f"published bytes{': ' + ', '.join(differ) if differ else ''}; not staged (published copy "
        f"kept): {', '.join(sorted(NOT_STAGED))}"
    )
    return staged, notes


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write Figure 6's dataset under ``out``; return what STAGE.json records."""
    project = build_workspace(rows, work)
    run_pipeline(project, runtime(work), workers)
    _, notes = collect(project / WORKSPACE["pipeline"], out)
    for note in notes:
        print(f"note: {note}", flush=True)
    return dict(figures=FIGURES, datasets=[DATASET], notes=notes)
