"""Stage Figure 7's classifier data from a BFS run folder (see ``bfs_figures.library.bfs_run``).

The run names one ``features`` row per preprocessing stage, cohort ``F7`` (plate 3500008816).
Each points at a BFS project whose ``features/`` holds the table BFS measured on that stage
inside the denoised segmentation's masks; one project may hold all four::

    role,cohort,model,input,project
    features,F7,,raw,<project>        features/Raw_Crop_features.csv
    features,F7,,br,<project>         features/BROffsetCorrected_Crop_features.csv
    features,F7,,br_atten,<project>   features/BROffsetCorrected_AttenuationCorrected_Crop_...
    features,F7,,restored,<project>   features/BROffsetCorrected_AttenuationCorrected_Denoised_...

(each ``<chain>_features.csv``, chain as in ``CHAINS``)

The labels are not a BFS output: they are the reviewed annotation export and the bad-mask
review committed in ``data/mitotic_annotations_8816_2026-11-10/``, pinned by sha256. This runs
the published leaf-3 build of ``scripts/build_figure7_data.sh`` on them (forests, depth bins,
miss-rate and phase-recall tests, scene-level bootstrap, learning curve) and writes the
dataset Figure 7 reads::

    <out>/mitotic_ablation_leaf3_sisters_reviewed_2026-11-10/

The scripts need scikit-learn: run ``stage_from_run.py`` with ``--extra membrane-review``.
Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from stage_from_run import digest

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project

FIGURES = ["figure_7"]
COHORT = "F7"
LEAF = 3
DATASET = f"mitotic_ablation_leaf{LEAF}_sisters_reviewed_2026-11-10"
CHAINS = {
    "raw": "Raw_Crop",
    "br": "BROffsetCorrected_Crop",
    "br_atten": "BROffsetCorrected_AttenuationCorrected_Crop",
    "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
"""handoff input -> the stage its table measured, ``features/<chain>_features.csv``."""
REPO = Path(__file__).resolve().parents[1]
ANNOTATIONS = REPO / "data" / "mitotic_annotations_8816_2026-11-10"
EXPORT = "mitotic_annotations_20261110_150913.csv"
REVIEW = "mitotic_annotations_review.csv"
PINNED = {
    EXPORT: "a2cb73c7eb24a796ccf4398c46d422c5c1a1da104c2526c8bb17c7bbd38a1819",
    REVIEW: "ad33b3c4276b040f0ab29e6e80bd187e6e23a4d396154988308579d438f2e48d",
}
"""The export the published version was built from (1,945 rows) and the bad-mask review."""
OUTPUTS = (
    "depth_accuracy.csv",
    "importance_by_family.csv",
    "learning_curve.csv",
    "miss_rate_tests.csv",
    "mitotic_fnr_vs_z.csv",
    "mitotic_fnr_vs_z.pdf",
    "mitotic_fnr_vs_z.png",
    "out_of_fold_probabilities.csv.gz",
    "paired_differences.csv",
    "phase_recall_tests.csv",
    "scene_bootstrap.csv",
    "scores.csv",
)


def feature_tables(rows: list[HandoffRow]) -> dict[str, Path]:
    """{handoff input: feature table}; one row per stage, naming a whole project."""
    tables = {}
    for stage, chain in CHAINS.items():
        matching = [r for r in rows if r.labels == ("features", COHORT, "", stage)]
        if len(matching) != 1:
            raise BfsRunError(
                f"handoff.csv: expected one features row for cohort={COHORT} input={stage}, "
                f"found {len(matching)}"
            )
        row = matching[0]
        if row.scenes is not None:
            raise BfsRunError(
                f"handoff.csv: features {COHORT} {stage} names scenes; a feature table is "
                "measured over the whole project, so name the project without scenes"
            )
        table = row.project.path / "features" / f"{chain}_features.csv"
        if not table.is_file():
            raise BfsRunError(f"{row.project.path}: missing features/{table.name}")
        shared = sum(r.role == "features" and r.project.path == row.project.path for r in rows)
        source = row.project.params.get("feat_input_source", "") if shared == 1 else ""
        # a project holding several stages' tables records only the last stage it measured
        if source and Path(source.replace("\\", "/").rstrip("/")).name != chain:
            raise BfsRunError(
                f"{row.project.path}: feat_input_source={source}, but the {stage} row reads "
                f"features/{table.name}; name the project that measured {chain}"
            )
        tables[stage] = table
    return tables


def source_notes(rows: list[HandoffRow], tables: dict[str, Path]) -> list[str]:
    """What each table is, for STAGE.json: its project, sha256 and the stage BFS says it read."""
    notes = []
    for stage, table in tables.items():
        project: Project = next(
            r.project for r in rows if r.labels == ("features", COHORT, "", stage)
        )
        source = project.params.get("feat_input_source", "") if project.params_csv.is_file() else ""
        notes.append(
            f"features {stage}: {project.path.name}/features/{table.name} sha256 {digest(table)}"
            + (f"; feat_input_source={source}" if source else "")
        )
    return notes


def classifier_root(tables: dict[str, Path], work: Path) -> Path:
    """The project layout the classifier scripts read: features/ and annotations/, as links."""
    for name, checksum in PINNED.items():
        if digest(ANNOTATIONS / name) != checksum:
            raise BfsRunError(f"{ANNOTATIONS / name}: sha256 is not the pinned {checksum[:16]}")
    root = work / "root"
    (root / "features").mkdir(parents=True)
    (root / "annotations").mkdir()
    for stage, table in tables.items():
        (root / "features" / f"{CHAINS[stage]}_features.csv").symlink_to(table.resolve())
    for name in PINNED:
        (root / "annotations" / name).symlink_to(ANNOTATIONS / name)
    return root


def build(root: Path, target: Path, workers: int) -> None:
    """The leaf-3 half of build_figure7_data.sh, plus its learning curve, into ``target``."""
    if importlib.util.find_spec("sklearn") is None:
        raise SystemExit(
            "Figure 7 trains classifiers: run stage_from_run.py with "
            "`uv run --extra images --extra membrane-review`"
        )
    annotations = root / "annotations" / EXPORT
    probs = target / "out_of_fold_probabilities.csv.gz"
    steps = [
        [
            "compare_mitotic_ablation.py",
            root,
            "--annotations",
            annotations,
            "--out-dir",
            target,
            "--min-samples-leaf",
            LEAF,
        ],
        [
            "plot_mitotic_depth_stability.py",
            root,
            "--probs",
            probs,
            "--out",
            target / "mitotic_fnr_vs_z",
        ],
        [
            "test_mitotic_miss_rate.py",
            root,
            "--probs",
            probs,
            "--out",
            target / "miss_rate_tests.csv",
        ],
        [
            "test_phase_recall.py",
            root,
            "--probs",
            probs,
            "--out",
            target / "phase_recall_tests.csv",
        ],
        # Panel E's scene-level intervals; without this table figure_7.py has nothing to
        # draw them from (build_figure7_data.sh runs it too).
        [
            "scene_bootstrap_mitotic.py",
            root,
            "--probs",
            probs,
            "--out",
            target / "scene_bootstrap.csv",
        ],
        [
            "learning_curve_mitotic.py",
            root,
            "--annotations",
            annotations,
            "--out",
            target / "learning_curve.csv",
        ],
    ]
    # the forests ask for every CPU (n_jobs=-1); joblib counts LOKY_MAX_CPU_COUNT instead
    env = dict(os.environ, LOKY_MAX_CPU_COUNT=str(workers))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO / "src"), env.get("PYTHONPATH")]))
    log = target.parent / "build.log"
    with open(log, "a", encoding="utf-8") as f:
        for script, *args in steps:
            command = [
                sys.executable,
                "-W",
                "ignore",
                str(REPO / "scripts" / script),
                *map(str, args),
            ]
            print(f"running {script}", flush=True)
            f.write(f"$ {' '.join(command)}\n")
            f.flush()
            done = subprocess.run(command, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
            if done.returncode:
                raise SystemExit(f"{script} failed (exit {done.returncode}); see {log}")


def renderer_checks(folder: Path) -> None:
    """What figure_7.py and the panel functions read, before the stage is handed over."""
    assert sorted(p.name for p in folder.iterdir()) == sorted(OUTPUTS), sorted(folder.iterdir())
    scores = pd.read_csv(folder / "scores.csv")
    assert set(scores.variant) == {"Raw", "+ BR", "+ Z-atten.", "+ Denoise"}
    assert set(scores.feature_set) == {"all", "filtered"}
    assert not scores.duplicated(["variant", "feature_set", "metric"]).any()
    oof = pd.read_csv(folder / "out_of_fold_probabilities.csv.gz")
    assert not oof.duplicated(["scene_id", "timepoint", "object_id"]).any()
    curve = pd.read_csv(folder / "learning_curve.csv")
    assert set(curve.variant) == {"Raw", "+ Denoise"}
    for name in (
        "mitotic_fnr_vs_z.csv",
        "miss_rate_tests.csv",
        "phase_recall_tests.csv",
        "scene_bootstrap.csv",
    ):
        assert len(pd.read_csv(folder / name)), name


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write Figure 7's dataset under ``out``; return what STAGE.json records."""
    tables = feature_tables(rows)
    notes = source_notes(rows, tables)
    for note in notes:
        print(f"note: {note}", flush=True)
    root = classifier_root(tables, work)
    built = work / "data" / DATASET
    built.mkdir(parents=True)
    build(root, built, workers)
    renderer_checks(built)
    target = out / DATASET
    target.mkdir(parents=True)
    for name in OUTPUTS:
        shutil.copy2(built / name, target / name)
    notes.append(
        f"{DATASET}: labels {EXPORT} and {REVIEW} (data/{ANNOTATIONS.name}, not staged); "
        "mitotic_fnr_vs_z.pdf/.png carry their render's metadata, and "
        "out_of_fold_probabilities.csv.gz its gzip timestamp"
    )
    return dict(figures=FIGURES, datasets=[DATASET], notes=notes)
