"""Read a BFS run folder: the projects ``bfs batch``, the GUI or a Beaker job wrote.

This is the handoff between BFS (which processes data) and this repository (which turns
BFS outputs into figure data). A run folder holds one or more BFS projects and a
``handoff.csv`` that says what each project is for::

    <run>/
        handoff.csv            role,cohort,model,input,project,scenes
        <project>/             a plain BFS project, as BFS wrote it
            configs/processing_parameters.csv
            paths_csv/file_list.csv        (or file_list.processed.csv)
            preprocessed/<chain>/<scene>/<scene>_C<c>_T<tttt>.tif
            segmented/<chain>_3d_flows/<scene>/<scene>_C<c>_T<tttt>_cp_masks.tif

``role`` is ``preprocess`` (the project whose ``preprocessed/`` images the figure reads),
``segment`` (a project whose masks it scores), ``track`` (a project or tracker folder whose
tracks it scores), ``reference`` (hand annotation it scores against: read, never staged),
``benchmark`` (a timing step folder that BFS's ``scripts/benchmark_performance.py`` wrote:
``results.csv``, ``configs/``, ``logs/``, ``outputs/``; or, for S8/S9, a scaling harness
folder of receipts) or ``features`` (a project whose
``features/<chain>_features.csv`` tables it reads). ``cohort``, ``model`` and ``input`` are
the figure's own labels for that project (for Figure 2: ``F2-H``, ``cpsam``, ``raw``; for
S7: CTC dataset, empty, sequence).
``project`` is a path relative to the run folder. ``scenes`` (optional, ``;``-separated
scene indices) limits a row to those scenes; a row with scenes overrides the row without
for the same labels, which is how a scene re-run with different settings (a validated
replacement) is named. Nothing here knows about figures; each figure's stager in
``scripts/stage_<figure>_from_run.py`` maps these labels onto its own data.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

__all__ = [
    "HANDOFF",
    "BfsRunError",
    "HandoffRow",
    "Project",
    "load_handoff",
    "read_params",
    "resolve",
]

HANDOFF = "handoff.csv"
ROLES = ("preprocess", "segment", "track", "reference", "benchmark", "features")
_TRUE = {"true", "1", "yes"}


class BfsRunError(ValueError):
    """A run folder that does not hold what its handoff.csv says."""


def read_params(path: Path) -> dict[str, str]:
    """A BFS parameter CSV (``Parameter,Value[,Stage,Description]``) as a dict."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or [c.strip() for c in rows[0][:2]] != ["Parameter", "Value"]:
        raise BfsRunError(f"{path}: not a BFS parameter CSV (no Parameter,Value header)")
    return {
        r[0].strip(): (r[1].strip() if len(r) > 1 else "") for r in rows[1:] if r and r[0].strip()
    }


def _file_name(value: str) -> str:
    """The file name of a file-list path: Windows, UNC, POSIX or URL."""
    value = value.strip()
    if "\\" in value:
        return PureWindowsPath(value).name
    return PurePosixPath(value.split("?", 1)[0]).name


@dataclass
class Project:
    """One BFS project folder."""

    path: Path
    _params: dict[str, str] | None = field(default=None, repr=False)

    @property
    def params_csv(self) -> Path:
        return self.path / "configs" / "processing_parameters.csv"

    @property
    def params(self) -> dict[str, str]:
        if self._params is None:
            if not self.params_csv.is_file():
                raise BfsRunError(f"{self.path}: no configs/processing_parameters.csv")
            self._params = read_params(self.params_csv)
        return self._params

    @property
    def file_list(self) -> Path:
        for name in ("paths_csv/file_list.csv", "file_list.processed.csv"):
            if (self.path / name).is_file():
                return self.path / name
        raise BfsRunError(f"{self.path}: no paths_csv/file_list.csv or file_list.processed.csv")

    def scenes(self) -> dict[int, str]:
        """Selected file-list rows as {scene index: scene folder name}, e.g. {0: 'X_S0'}."""
        with open(self.file_list, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        out: dict[int, str] = {}
        for r in rows:
            if r.get("selected", "True").strip().lower() not in _TRUE:
                continue
            index = int(float(r["scene_index"]))
            name = f"{Path(_file_name(r['path'])).stem}_S{index}"
            if out.get(index, name) != name:
                raise BfsRunError(f"{self.file_list}: scene index {index} names two files")
            out[index] = name
        if not out:
            raise BfsRunError(f"{self.file_list}: no selected rows")
        return out

    def image(self, chain: str, scene: str, channel: int, timepoint: int = 1) -> Path:
        """``preprocessed/<chain>/<scene>/<scene>_C<channel>_T<tttt>.tif``; must exist."""
        p = self.path / "preprocessed" / chain / scene / f"{scene}_C{channel}_T{timepoint:04d}.tif"
        if not p.is_file():
            raise BfsRunError(f"{self.path}: missing image {p.relative_to(self.path)}")
        return p

    def mask_folder(self) -> Path:
        """The project's one ``segmented/*_3d_flows`` (or ``*_2d_stitched``) folder."""
        root = self.path / "segmented"
        found = (
            sorted(
                p
                for p in root.iterdir()
                if p.is_dir() and re.search(r"_(3d_flows|2d_stitched)$", p.name)
            )
            if root.is_dir()
            else []
        )
        if len(found) != 1:
            names = [p.name for p in found] or "none"
            raise BfsRunError(
                f"{self.path}: expected one segmented/<chain>_3d_flows folder, found {names}"
            )
        return found[0]

    def mask(self, scene: str, channel: int, timepoint: int = 1) -> Path:
        """``segmented/<chain>_3d_flows/<scene>/<scene>_C<c>_T<tttt>_cp_masks.tif``; must exist."""
        p = self.mask_folder() / scene / f"{scene}_C{channel}_T{timepoint:04d}_cp_masks.tif"
        if not p.is_file():
            raise BfsRunError(f"{self.path}: missing mask {p.relative_to(self.path)}")
        return p


@dataclass(frozen=True)
class HandoffRow:
    role: str
    cohort: str
    model: str
    input: str
    project: Project
    scenes: frozenset[int] | None

    @property
    def labels(self) -> tuple[str, str, str, str]:
        return (self.role, self.cohort, self.model, self.input)


def load_handoff(run: Path) -> list[HandoffRow]:
    """Parse ``<run>/handoff.csv``; every project path must be a folder inside the run."""
    path = Path(run) / HANDOFF
    if not path.is_file():
        raise BfsRunError(
            f"{run}: no {HANDOFF}. Write one row per BFS project: "
            "role,cohort,model,input,project[,scenes]"
        )
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"role", "cohort", "project"} - set(reader.fieldnames or [])
        if missing:
            raise BfsRunError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    out = []
    for i, r in enumerate(rows, 2):
        role = r["role"].strip()
        if role not in ROLES:
            raise BfsRunError(f"{path}:{i}: role {role!r} is not one of {ROLES}")
        project = Path(run) / r["project"].strip()
        # resolve() so an absolute path, ``..`` or a symlink out of the run is refused too
        if not project.resolve().is_relative_to(Path(run).resolve()) or not project.is_dir():
            raise BfsRunError(f"{path}:{i}: project {r['project']!r} is not a folder in the run")
        scenes = (r.get("scenes") or "").strip()
        out.append(
            HandoffRow(
                role=role,
                cohort=r["cohort"].strip(),
                model=(r.get("model") or "").strip(),
                input=(r.get("input") or "").strip(),
                project=Project(project),
                scenes=frozenset(int(s) for s in scenes.split(";") if s.strip())
                if scenes
                else None,
            )
        )
    return out


def resolve(
    rows: list[HandoffRow], role: str, cohort: str, model: str = "", input: str = ""
) -> dict[int, Project]:
    """{scene index: project} for one set of labels.

    The row without ``scenes`` supplies every scene of its file list; a row with ``scenes``
    replaces it for those scenes. Two rows claiming the same scene is an error.
    """
    matching = [r for r in rows if r.labels == (role, cohort, model, input)]
    if not matching:
        raise BfsRunError(
            f"{HANDOFF}: no {role} row for cohort={cohort} model={model} input={input}"
        )
    bases = [r for r in matching if r.scenes is None]
    if len(bases) > 1:
        raise BfsRunError(
            f"{HANDOFF}: {len(bases)} {role} rows without scenes for {cohort} {model} {input}"
        )
    out: dict[int, Project] = (
        {i: bases[0].project for i in bases[0].project.scenes()} if bases else {}
    )
    claimed: set[int] = set()
    for r in matching:
        if r.scenes is None:
            continue
        overlap = claimed & r.scenes
        if overlap:
            raise BfsRunError(
                f"{HANDOFF}: scenes {sorted(overlap)} of {cohort} {model} {input} named twice"
            )
        absent = r.scenes - set(r.project.scenes())
        if absent:
            raise BfsRunError(
                f"{r.project.path}: file list does not select scenes {sorted(absent)}"
            )
        claimed |= r.scenes
        out.update({i: r.project for i in r.scenes})
    return out
