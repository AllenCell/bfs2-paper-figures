"""Stage Figure 5's BFS tracking arms from a BFS run folder (see ``bfs_figures.library.bfs_run``).

The run names one ``track`` project per arm, cohort ``F5``::

    role,cohort,model,input,project
    track,F5,rejoin_fix,,<project>    required: the BFS run Figure 5 plots (and Figure 1, Table S3)
    track,F5,merge_fix,,<project>     optional: Table S3's historical "BFS merge fix" row

Each project tracked the reviewed segmentation, one scene (``stitched_with_metadata_S0``),
and holds what BFS wrote for it::

    configs/processing_parameters.csv
    paths_csv/file_list.csv
    segmented/<chain>_3d_flows/<scene>/<scene>_C1_T<tttt>_cp_masks.tif   the masks it tracked
    tracked/<chain>_3d_flows_tracked/<scene>/tracking_data.json        (API: tracked/<scene>/)
    performance_reports/provenance_run/**/provenance_tracking_*.json

The tracking output is scored by ``scripts/compare_tracking_merge_fix.py`` against the frozen
review in ``data/lattice_tracking_2026-10-06/review_update_2026-10-21/`` (the reviewed run the
noncell exclusions are keyed to, the exclusions and the 106/89 reference windows), which writes
the arm's comparison tables. ``run_receipt.json`` and ``resolved_request.json`` come from BFS's
provenance, and ``tracking_mask_consistency.json`` is copied as BFS wrote it::

    <out>/lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22/
    <out>/lattice_tracking_2026-10-06/merge_fix_full_2026-10-21/     (with a merge_fix row)

Everything else in the dataset stays as published: the human reviews, annotations and
reference windows, HOCT, the archived reviewed runs those verdicts are keyed to by track id
(PR777 ``tracking_data.json.gz`` and its scores, the v2.37.2 ``rerun_tracking_data.json.gz``),
and each arm's workstation verification records. Called by ``scripts/stage_from_run.py``;
nothing here writes ``data/``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from compare_tracking_merge_fix import compare
from stage_from_run import digest

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project, resolve
from bfs_figures.library.lattice_tracking import DATA
from bfs_figures.settings.panels import repo_root

FIGURES = ["figure_5"]
DATASET = Path(DATA).name
COHORT = "F5"
ARMS = {
    "merge_fix": ("merge_fix_full_2026-10-21", "BFS merge fix"),
    "rejoin_fix": ("rejoin_fix_full_2026-10-22", "BFS rejoin fix"),
}
"""handoff model -> (folder in the dataset, comparison_metrics.csv label). Merge fix first:
its comparison_metrics.csv is the rejoin fix's baseline."""
REQUIRED = "rejoin_fix"


def arm_project(rows: list[HandoffRow], model: str) -> tuple[Project, str] | None:
    """(project, scene folder) of one arm; None for an optional arm the run does not name."""
    if model != REQUIRED and not any(r.labels == ("track", COHORT, model, "") for r in rows):
        return None
    projects = resolve(rows, "track", COHORT, model)
    if len(projects) != 1:
        raise BfsRunError(
            f"track {COHORT} {model}: expected one scene, the file list selects {sorted(projects)}"
        )
    [(index, project)] = projects.items()
    return project, project.scenes()[index]


def tracking_folder(project: Project, scene: str) -> Path:
    """The scene's tracking output: ``tracked/*_tracked/<scene>/`` or ``tracked/<scene>/``."""
    root = project.path / "tracked"
    found = [p.parent for p in sorted(root.glob(f"*_tracked/{scene}/tracking_data.json"))]
    if (root / scene / "tracking_data.json").is_file():
        found.append(root / scene)
    if len(found) != 1:
        names = [p.relative_to(project.path).as_posix() for p in found] or "none"
        raise BfsRunError(
            f"{project.path}: expected one tracked/<chain>_3d_flows_tracked/{scene}/"
            f"tracking_data.json, found {names}"
        )
    return found[0]


def tracking_provenance(project: Project) -> tuple[Path, dict]:
    """The newest tracking provenance BFS wrote under performance_reports/provenance_run/."""
    found = []
    for path in sorted(project.path.glob("performance_reports/provenance_run/**/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("stage") == "tracking":
            found.append((record.get("started_at") or "", path, record))
    if not found:
        raise BfsRunError(
            f"{project.path}: no tracking provenance in performance_reports/provenance_run/"
        )
    _, path, record = max(found, key=lambda item: item[0])
    if not record.get("success"):
        raise BfsRunError(f"{path}: the tracking run failed: {record.get('error_message')}")
    return path, record


def run_receipt(project: Project, scene: str, provenance: Path, record: dict, run_info: dict):
    """What the figure reads (``status``, ``code_sha``), plus the masks the run tracked."""
    code = record.get("git_commit") or run_info.get("release_commit")
    if not code:
        raise BfsRunError(
            f"{provenance}: BFS {record.get('bfs2_version')} recorded no git_commit; name the "
            "release commit in the run's RUN_INFO.json (release_commit)"
        )
    masks = sorted((project.mask_folder() / scene).glob("*_cp_masks.tif"))
    if not masks:
        raise BfsRunError(f"{project.mask_folder() / scene}: no *_cp_masks.tif")
    return dict(
        code_sha=code,
        status="complete",
        bfs2_version=record.get("bfs2_version"),
        git_branch=record.get("git_branch"),
        git_dirty=record.get("git_dirty"),
        run_id=record.get("run_id"),
        started_at=record.get("started_at"),
        completed_at=record.get("completed_at"),
        duration_seconds=record.get("duration_seconds"),
        provenance=provenance.relative_to(project.path).as_posix(),
        parameter_sha256=digest(project.params_csv),
        input_masks=[dict(name=p.name, sha256=digest(p), bytes=p.stat().st_size) for p in masks],
    )


def stage_arm(project, scene, folder, label, baseline, run_info) -> tuple[dict, list[str]]:
    tracked = tracking_folder(project, scene)
    provenance, record = tracking_provenance(project)
    receipt = run_receipt(project, scene, provenance, record, run_info)
    comparison = compare(tracked / "tracking_data.json", folder, label, baseline)
    (folder / "run_receipt.json").write_text(json.dumps(receipt, indent=2))
    (folder / "resolved_request.json").write_text(
        json.dumps(record["request_params"], default=str, indent=2)
    )
    if (tracked / "tracking_mask_consistency.json").is_file():
        shutil.copyfile(
            tracked / "tracking_mask_consistency.json", folder / "tracking_mask_consistency.json"
        )
    notes = [
        f"{label}: {project.path.name} tracked by BFS {receipt['bfs2_version']} at "
        f"{receipt['code_sha'][:10]}; {comparison['raw_track_ids']} raw IDs, "
        f"{comparison['retained_track_ids']} after exclusions"
    ]
    return comparison, notes


def figure_checks(comparison: dict, label: str) -> list[str]:
    """The preconditions figure_5 (lattice_rejoin_figure.current_tables) refuses to plot without."""
    problems = []
    if comparison["exclusions_requiring_geometry_review"]:
        problems.append("noncell exclusions changed geometry and need review")
    if not comparison["exact_reviewed_parent_daughter_links_correct"]:
        problems.append("the reviewed T210 parent/daughter links are not correct")
    if comparison["unreviewed_prediction_parents"]:
        problems.append(
            "divisions outside the reviewed windows: " + comparison["unreviewed_prediction_parents"]
        )
    return [f"{label}: Figure 5 will refuse this run: {p}" for p in problems]


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write the dataset's BFS arms under ``out``; return what STAGE.json records."""
    target = out / DATASET
    published = repo_root() / DATA
    notes = []
    for model, (folder, label) in ARMS.items():
        found = arm_project(rows, model)
        if found is None:
            notes.append(f"{label}: no track {COHORT} {model} row; {folder}/ stays as published")
            continue
        baseline = None
        if model == "rejoin_fix":
            merge = ARMS["merge_fix"][0]
            staged = target / merge / "comparison_metrics.csv"
            baseline = staged if staged.is_file() else published / merge / "comparison_metrics.csv"
        comparison, arm_notes = stage_arm(*found, target / folder, label, baseline, run_info)
        notes += arm_notes
        if model == REQUIRED:
            notes += figure_checks(comparison, label)
    for note in notes:
        print(f"note: {note}", flush=True)
    return dict(figures=FIGURES, datasets=[DATASET], notes=notes)
