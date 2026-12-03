"""Read a delivered regeneration run and turn its staged outputs into figure inputs.

A regeneration run (BFS PR #841: ``beaker_run.py collect`` or ``repro_out.py run``)
is one folder, on the workstation or on VAST under
``\\\\allen\\aics\\bfs\\BFS_paper_2026_not_released\\reproduction_runs\\<run>``, holding the run's
outputs, ``RUN_INFO.json`` (release, image and the Beaker workload and job),
``REGEN_REPORT.md`` and ``SHA256SUMS``. The figure's assemble step adds the data the
figures read, laid out exactly like this repository's ``data/<dataset>/``::

    <run>/figures_stage/            (older workstation runs: <run>/stage/)
        STAGE.json                  optional: {"datasets": {name: {rel: sha256}}, "figures": [...],
                                    "assembled_by": {...}, "change_report": "change_report.csv"}
        SHA256SUMS | STAGE_SHA256.json   optional checksums of the staged files
        <dataset>/...               replaces files of data/<dataset>/

Nothing here copies a file into a figure input by name. A staged dataset is
accepted only where a manifest in ``manifests/`` declares that ``data/`` path, every
staged file is checked against the checksums the run recorded, and the figures to
rebuild are the ones whose published provenance read a staged dataset. The
rebuild itself happens in a separate worktree (``scripts/rebuild_from_run.py``),
never in this checkout's ``data/``.
"""

from __future__ import annotations

import json
import ntpath
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from bfs_figures.library.data_locations import MOUNT_ENV, VAST_SHARE
from bfs_figures.library.provenance import _declared_paths
from bfs_figures.library.regen_compare import sha256

__all__ = [
    "MOUNT_ENV",
    "RegenError",
    "Run",
    "check_manifests",
    "figures_reading",
    "is_unc",
    "load_run",
    "manifest_claims",
    "overlay",
    "published_inputs",
    "unc_to_mount",
]

STAGE_DIRS = ("figures_stage", "stage")
STAGE_METADATA = ("STAGE.json", "SHA256SUMS", "STAGE_SHA256.json", "REPUBLISH.json")
RUN_METADATA = ("RUN_INFO.json", "REGEN_REPORT.md", "SHA256SUMS", "README.md", "change_report.csv")
ROBOCOPY = "/mnt/c/Windows/System32/Robocopy.exe"


class RegenError(SystemExit):
    """A regen folder that cannot be used as figure input, with the reason."""


# --------------------------------------------------------------------------
# Locations
# --------------------------------------------------------------------------


def is_unc(text: str) -> bool:
    return str(text).startswith(("\\\\", "//"))


def normalise_unc(text: str) -> str:
    return "\\\\" + str(text).replace("/", "\\").lstrip("\\").rstrip("\\")


def unc_to_mount(unc: str, mount: str | None = None) -> Path | None:
    """The WSL path of a ``\\\\allen\\aics\\bfs\\...`` path when the share is mounted, else None."""
    mount = mount if mount is not None else os.environ.get(MOUNT_ENV, "")
    unc = normalise_unc(unc)
    if not mount or not os.path.isdir(mount):
        return None
    share = VAST_SHARE.lower()
    if unc.lower() != share and not unc.lower().startswith(share + "\\"):
        return None
    rest = unc[len(VAST_SHARE) :].strip("\\")
    return Path(mount, *rest.split("\\")) if rest else Path(mount)


def winpath(path: Path) -> str:
    return subprocess.run(
        ["wslpath", "-w", str(path)], capture_output=True, text=True, check=True
    ).stdout.strip()


def robocopy(source: str, target: str, *names: str, recurse: bool = False) -> int:
    """Copy from or to a UNC path with Windows' robocopy; exit codes below 8 are success."""
    command = [ROBOCOPY, source, target, *names, "/COPY:DAT", "/R:2", "/W:5", "/NP", "/NJH"]
    if recurse:
        command.append("/E")
    result = subprocess.run(command, capture_output=True, text=True, cwd="/mnt/c")
    if result.returncode >= 8:
        raise RegenError(
            f"robocopy {source} -> {target} failed ({result.returncode}): " + result.stdout[-800:]
        )
    return result.returncode


def powershell(script: str) -> str:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        cwd="/mnt/c",
    )
    if result.returncode:
        raise RegenError(f"powershell failed ({result.returncode}): {result.stderr.strip()[:500]}")
    return result.stdout


def unc_exists(unc: str) -> bool:
    quoted = unc.replace("'", "''")
    return powershell(f"Test-Path -LiteralPath '{quoted}'").strip().lower() == "true"


def unc_files(unc: str) -> dict[str, int]:
    """Relative path -> size of every file under a UNC folder (empty when it does not exist)."""
    quoted = unc.replace("'", "''")
    out = powershell(
        f"$r='{quoted}'; if (-not (Test-Path -LiteralPath $r)) {{ exit 0 }}; "
        "Get-ChildItem -LiteralPath $r -Recurse -File -Force | ForEach-Object { "
        "$_.FullName.Substring($r.Length).TrimStart('\\').Replace('\\','/') + \"`t\" + $_.Length }"
    )
    listing = {}
    for line in out.splitlines():
        if line.strip():
            rel, size = line.rstrip("\r").rsplit("\t", 1)
            listing[rel] = int(size)
    return listing


# --------------------------------------------------------------------------
# The run folder
# --------------------------------------------------------------------------


@dataclass
class Run:
    """One delivered regeneration run, readable at ``path``."""

    given: str
    location: str
    """Where the run lives, for the report: the UNC path or the absolute local path."""
    path: Path
    """A readable copy: the folder itself, the VAST mount, or a cache of its metadata and stage."""
    run_info: dict | None = None
    sums: dict[str, str] = field(default_factory=dict)
    stage_dir: Path | None = None
    stage_json: dict | None = None
    stage_sums: dict[str, str] = field(default_factory=dict)
    stage_sums_source: list[str] = field(default_factory=list)
    change_report: Path | None = None
    verified: int = 0
    unverified: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        if self.run_info and self.run_info.get("run"):
            return str(self.run_info["run"])
        return Path(self.location.replace("\\", "/")).name

    @property
    def folder_name(self) -> str:
        return Path(self.location.replace("\\", "/")).name

    @property
    def job(self) -> dict:
        return dict((self.run_info or {}).get("job") or {})

    @property
    def regen_report(self) -> str | None:
        return "REGEN_REPORT.md" if (self.path / "REGEN_REPORT.md").is_file() else None

    @property
    def kind(self) -> str:
        if self.job.get("workload") or self.job.get("workload_url"):
            return "beaker"
        return "workstation" if self.run_info else "workstation (no RUN_INFO.json)"

    def datasets(self) -> list[str]:
        """Names of the staged datasets: STAGE.json's list, else the stage's subfolders."""
        if self.stage_dir is None:
            return []
        declared = (self.stage_json or {}).get("datasets")
        if declared:
            return sorted(declared)
        return sorted(
            p.name
            for p in self.stage_dir.iterdir()
            if p.is_dir() and not p.name.startswith((".", "_"))
        )

    def files(self) -> dict[str, Path]:
        """``data/<dataset>/<rel>`` -> staged file, for every staged dataset."""
        out = {}
        for dataset in self.datasets():
            root = self.stage_dir / dataset
            if not root.is_dir():
                raise RegenError(
                    f"{self.location}: STAGE.json lists {dataset}, which is not staged"
                )
            for path in sorted(root.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    out[f"data/{dataset}/{path.relative_to(root).as_posix()}"] = path
        return out

    def record(self) -> dict:
        """What a figure's provenance and the report say about this run."""
        info = self.run_info or {}
        job = self.job
        sep = "\\" if is_unc(self.location) else "/"
        return {
            "name": self.name,
            "folder": self.location,
            "kind": self.kind,
            "regen_report": f"{self.location.rstrip(sep)}{sep}REGEN_REPORT.md"
            if self.regen_report
            else None,
            "workload_url": job.get("workload_url"),
            "job_url": job.get("job_url"),
            "job_status": job.get("status"),
            "release": info.get("release"),
            "release_commit": info.get("release_commit"),
            "image": info.get("image"),
            "cluster": info.get("cluster"),
            "stage": self.stage_dir.name if self.stage_dir else None,
            "stage_checksums": self.stage_sums_source,
            "assembled_by": (self.stage_json or {}).get("assembled_by"),
        }


def _read_sums(path: Path) -> dict[str, str]:
    sums = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and len(parts[0]) == 64:
                sums[parts[1].lstrip("*").removeprefix("./")] = parts[0].lower()
    return sums


def _fetch_unc(unc: str, cache: Path, stage_name: str | None) -> Path:
    """Copy a VAST run's metadata and stage (never its bulk outputs) into a local cache."""
    if not unc_exists(unc):
        raise RegenError(f"{unc} does not exist (or VAST is not reachable)")
    cache.mkdir(parents=True, exist_ok=True)
    target = winpath(cache)
    robocopy(unc, target, *RUN_METADATA)
    names = [stage_name] if stage_name else list(STAGE_DIRS)
    for name in names:
        if unc_exists(f"{unc}\\{name}"):
            robocopy(f"{unc}\\{name}", f"{target}\\{name}", recurse=True)
            break
    return cache


def load_run(given: str, cache: Path | None = None, stage_name: str | None = None) -> Run:
    """Open a run folder (local, mounted VAST or UNC) and verify its staged files."""
    if is_unc(given):
        location = normalise_unc(given)
        path = unc_to_mount(location)
        if path is None:
            if cache is None:
                raise RegenError(
                    f"{location}: VAST is not mounted ({MOUNT_ENV}) and no cache was given"
                )
            path = _fetch_unc(location, cache, stage_name)
    else:
        path = Path(given).expanduser().resolve()
        location = str(path)
    if not path.is_dir():
        raise RegenError(f"{location} is not a folder")
    run = Run(given=given, location=location, path=path)
    if (path / "RUN_INFO.json").is_file():
        run.run_info = json.loads((path / "RUN_INFO.json").read_text(encoding="utf-8"))
    run.sums = _read_sums(path / "SHA256SUMS")
    for name in [stage_name] if stage_name else STAGE_DIRS:
        if name and (path / name).is_dir():
            run.stage_dir = path / name
            break
    if run.stage_dir is None:
        raise RegenError(
            f"{location} has no {' or '.join(STAGE_DIRS)}/ folder: run the figure's assemble/stage "
            "step on this run first (it writes figures_stage/<dataset>/ shaped like "
            "data/<dataset>/)"
        )
    if (run.stage_dir / "STAGE.json").is_file():
        run.stage_json = json.loads((run.stage_dir / "STAGE.json").read_text(encoding="utf-8"))
    _collect_stage_sums(run)
    run.change_report = _change_report(run)
    verify(run)
    return run


def _collect_stage_sums(run: Run) -> None:
    """Every checksum the run recorded for its staged files, keyed by path inside the stage."""
    stage = run.stage_dir
    for dataset, entry in ((run.stage_json or {}).get("datasets") or {}).items():
        files = entry.get("sha256", entry) if isinstance(entry, dict) else {}
        for rel, digest in files.items():
            if isinstance(digest, str) and len(digest) == 64:
                run.stage_sums[f"{dataset}/{rel}"] = digest.lower()
        if files:
            run.stage_sums_source.append("STAGE.json")
    if (stage / "SHA256SUMS").is_file():
        run.stage_sums.update(_read_sums(stage / "SHA256SUMS"))
        run.stage_sums_source.append(f"{stage.name}/SHA256SUMS")
    if (stage / "STAGE_SHA256.json").is_file():
        listed = json.loads((stage / "STAGE_SHA256.json").read_text(encoding="utf-8"))
        run.stage_sums.update({k: v.lower() for k, v in listed.items()})
        run.stage_sums_source.append(f"{stage.name}/STAGE_SHA256.json")
    prefix = f"{stage.name}/"
    from_run = {k[len(prefix) :]: v for k, v in run.sums.items() if k.startswith(prefix)}
    if from_run:
        run.stage_sums.update({k: v for k, v in from_run.items() if k not in run.stage_sums})
        run.stage_sums_source.append("SHA256SUMS")
    run.stage_sums_source = sorted(set(run.stage_sums_source))


def _change_report(run: Run) -> Path | None:
    """The run's every-number comparison, published vs regenerated, when it has one."""
    candidates = []
    if run.stage_json and run.stage_json.get("change_report"):
        candidates.append(run.stage_dir / run.stage_json["change_report"])
    candidates += [run.stage_dir / "change_report.csv", run.path / "change_report.csv"]
    return next((p for p in candidates if p.is_file()), None)


def verify(run: Run) -> None:
    """Refuse a stage whose files do not match the checksums the run recorded for them."""
    bad, unverified, verified = [], [], 0
    staged = run.files()
    # A truncated stage (an interrupted copy) would otherwise pass, and the rebuild
    # would silently keep the published copy of each missing file.
    datasets = set(run.datasets())
    missing = sorted(
        k for k in run.stage_sums if k.split("/", 1)[0] in datasets and f"data/{k}" not in staged
    )
    if missing:
        raise RegenError(
            f"{run.location}: {len(missing)} files have a recorded sha256 but are not staged, "
            f"e.g. {missing[:3]}"
        )
    for rel, path in staged.items():
        inside = rel.removeprefix("data/")
        expected = run.stage_sums.get(inside)
        if expected is None:
            unverified.append(rel)
        elif sha256(path) != expected:
            bad.append(rel)
        else:
            verified += 1
    if bad:
        raise RegenError(
            f"{run.location}: {len(bad)} staged files do not match their recorded sha256, e.g. "
            f"{bad[:3]}"
        )
    run.verified, run.unverified = verified, unverified


# --------------------------------------------------------------------------
# Manifests and figure selection
# --------------------------------------------------------------------------


def manifest_claims(manifest_dir: Path) -> list[tuple[str, str]]:
    """(``data/...`` path, manifest name) for every local path a manifest declares."""
    claims = []
    for manifest in sorted(Path(manifest_dir).glob("*.yaml")):
        data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        for local in _declared_paths(data):
            claims.append((local.rstrip("/"), manifest.stem))
    return claims


def claimants(path: str, claims: list[tuple[str, str]]) -> list[str]:
    """The manifests that most specifically declare a ``data/`` path (several on a tie)."""
    matching = [(c, m) for c, m in claims if path == c or path.startswith(c + "/")]
    if not matching:
        return []
    depth = max(len(c.split("/")) for c, _ in matching)
    return sorted({m for c, m in matching if len(c.split("/")) == depth})


def check_manifests(
    files: dict[str, Path], repo: Path, manifest_dir: Path, allow_new: bool = False
) -> dict[str, list[str]]:
    """Map every staged file to its manifest; refuse files no manifest declares.

    Also refuses a staged dataset absent from ``data/``, which is almost always a
    typo in a stage script rather than a new dataset.
    """
    claims = manifest_claims(manifest_dir)
    out, undeclared, unknown = {}, [], set()
    for rel in files:
        dataset = rel.split("/")[1]
        if not (repo / "data" / dataset).exists():
            unknown.add(dataset)
        out[rel] = claimants(rel, claims)
        if not out[rel]:
            undeclared.append(rel)
    problems = []
    if unknown and not allow_new:
        problems.append(f"staged datasets not in data/: {sorted(unknown)}")
    if undeclared and not allow_new:
        problems.append(
            f"{len(undeclared)} staged files no manifest declares (local_path(s)), "
            f"e.g. {undeclared[:3]}"
        )
    if problems:
        raise RegenError("; ".join(problems) + " (pass --new-dataset if this is intended)")
    return out


def published_inputs(provenance: dict[str, dict]) -> dict[str, list[dict]]:
    """Figure -> the inputs its latest published version read."""
    out = {}
    for figure, history in provenance.items():
        versions = history.get("versions") or []
        if versions:
            out[figure] = list(versions[-1].get("inputs") or [])
    return out


def load_provenance_dir(directory: Path) -> dict[str, dict]:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(Path(directory).glob("*.json"))
    }


def figures_reading(inputs: dict[str, list[dict]], datasets: set[str]) -> dict[str, list[str]]:
    """Figures whose published inputs include a file of a staged dataset, with those files."""
    prefixes = tuple(f"data/{d}/" for d in datasets)
    out = {}
    for figure, entries in sorted(inputs.items()):
        hits = sorted(e["path"] for e in entries if str(e.get("path", "")).startswith(prefixes))
        if hits:
            out[figure] = hits
    return out


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------


def overlay(tree: Path, files: dict[str, Path]) -> list[dict]:
    """Copy staged files over a worktree's ``data/``; report what each one replaced."""
    rows = []
    for rel, source in sorted(files.items()):
        target = tree / rel
        before = sha256(target) if target.is_file() else None
        after = sha256(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        rows.append(
            {
                "path": rel,
                "status": "new" if before is None else "same" if before == after else "changed",
                "published_sha256": before,
                "staged_sha256": after,
                "bytes": source.stat().st_size,
            }
        )
    return rows


def kept_files(tree: Path, datasets: set[str], files: dict[str, Path]) -> list[str]:
    """Committed files of a staged dataset that the stage did not replace (kept as published)."""
    kept = []
    for dataset in sorted(datasets):
        root = tree / "data" / dataset
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                rel = path.relative_to(tree).as_posix()
                if path.is_file() and rel not in files:
                    kept.append(rel)
    return kept


def relative_link(target: str, start: str) -> str:
    """A link from one report location to another, relative when both are on the same root."""
    if is_unc(target) != is_unc(start):
        return target
    module = ntpath if is_unc(target) else os.path
    try:
        rel = module.relpath(target, start)
    except ValueError:
        return target
    return rel.replace("\\", "/")
