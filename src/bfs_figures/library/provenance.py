"""Record what went into each figure, every time one is built.

A figure is only as citable as the account of how it was made. This module keeps
that account automatically rather than asking anyone to remember: which tidy
tables were read and their checksums, which commit of this repository drew it,
which release of BFS2 produced the data, and where the primary data sits on the
acquisition drive.

Records are versioned by content. Rebuilding a figure that comes out identical
does not create a new version, so the history shows changes rather than builds,
and a figure can be rolled back to the state a particular version describes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

__all__ = [
    "reads",
    "record_data_producer",
    "record_read",
    "regen_runs",
    "reset_reads",
    "write_record",
]

_READS: list[dict[str, str | int]] = []
_READ_PATHS: list[str] = []
_COMPLETE_FIGURE = True
_DATA_PRODUCER: dict[str, str | None] | None = None
_PANEL_PRODUCERS: dict[str, dict[str, str | None]] = {}

BFS_CHECKOUT_ENV = "BFS_REPO"
"""Optional path to a BFS checkout, so the data-producing version is recorded.

Unset, a figure that pins no producer records ``"bfs": null``.
"""

REGEN_RUN_ENV = "BFS_FIGURES_REGEN_RUN"
"""Path to a JSON list of the regeneration runs whose staged outputs this build reads.

Set by ``scripts/rebuild_from_run.py``; each entry names the run's folder, its
release and release commit, image, and Beaker workload and job links.
"""


def _sha256(path: Path) -> str:
    """Full-content digest.

    An earlier version stopped after 64 MiB, so two files differing only past
    that point recorded the same hash and an output change could fail to cut a
    new version. Provenance identity has to cover the whole file.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def reset_reads(*, complete_figure: bool = True) -> None:
    """Start a fresh record. Called at the top of a figure build."""
    global _COMPLETE_FIGURE, _DATA_PRODUCER
    _DATA_PRODUCER = None
    _PANEL_PRODUCERS.clear()
    _COMPLETE_FIGURE = complete_figure
    _READS.clear()
    _READ_PATHS.clear()


def record_data_producer(
    *, commit: str, ref: str, version: str | None = None, panel: str | None = None
) -> None:
    """Pin the producing BFS revision from a source receipt, not a local checkout.

    A panel that is the only one drawn from a receipt passes ``panel``, so its
    producer is kept beside the figure's rather than claiming every panel.
    """
    global _DATA_PRODUCER
    producer = {"commit": commit, "ref": ref, "version": version}
    if panel is None:
        _DATA_PRODUCER = producer
    else:
        _PANEL_PRODUCERS[panel] = producer


def public_input_path(path: str, checksum: str) -> str:
    """Keep repository input identities portable without exposing checkout paths."""
    repo = Path(__file__).resolve().parents[3]
    normalized = path.replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_absolute() and candidate.is_relative_to(repo):
        return candidate.relative_to(repo).as_posix()
    if (
        not candidate.is_absolute()
        and not PurePosixPath(normalized).is_absolute()
        and not PureWindowsPath(normalized).drive
        and ".." not in candidate.parts
        and not normalized.startswith("external:")
    ):
        return candidate.as_posix()
    # Migrate prior Windows/Linux checkout paths only when the local data exists.
    if "/data/" in normalized:
        relative = "data/" + normalized.split("/data/", 1)[1]
        if (
            ".." not in Path(relative).parts
            and (repo / relative).is_file()
            and _sha256(repo / relative) == checksum
        ):
            return relative
    return f"external:sha256:{checksum}"


def record_read(path: Path) -> None:
    """Note that a figure read this file."""
    path = Path(path).resolve()
    if not path.exists() or str(path) in _READ_PATHS:
        return
    checksum = _sha256(path)
    _READ_PATHS.append(str(path))
    _READS.append(
        {
            "path": public_input_path(str(path), checksum),
            "sha256": checksum,
            "bytes": path.stat().st_size,
        }
    )


def reads() -> list[dict]:
    return list(_READS)


def _git(directory: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


BUILD_WRITTEN = ("figures", "docs/data_provenance.md", "docs/crm-reproduction-verification.json")
"""What a build writes into the tree. They are outputs, so they never count as sources."""


def _source_pathspec() -> list[str]:
    return ["--", ".", *(f":(exclude){p}" for p in BUILD_WRITTEN)]


def source_commit(directory: Path, *, full: bool = False) -> str | None:
    """The last commit that changed a source: every path except what the build writes.

    Not HEAD: the commit that publishes a build changes only outputs, so a figure rebuilt
    there records the same commit as one built from the sources' own commit.
    """
    return _git(directory, "log", "-1", f"--format=%{'H' if full else 'h'}", *_source_pathspec())


def source_commit_time(directory: Path) -> str | None:
    """Committer time (ISO 8601) of :func:`source_commit`."""
    return _git(directory, "log", "-1", "--format=%cI", *_source_pathspec())


def _repo_state(directory: Path) -> dict[str, str | bool | None]:
    return {
        "commit": source_commit(directory),
        "branch": _git(directory, "rev-parse", "--abbrev-ref", "HEAD"),
        # A dirty tree means the recorded commit does not fully describe the
        # code that ran, which is worth knowing when reading the record back.
        # Build outputs do not count: a second build over the first would otherwise flip it.
        "dirty": bool(_git(directory, "status", "--porcelain", *_source_pathspec())),
    }


BFS_REF = "origin/main"
"""The ref whose version is recorded, not whatever the checkout happens to sit on.

A local checkout is often parked on an older branch for a debugging session, and
recording that would misattribute the data to a release it did not come from.
The released line is what belongs in a provenance record.
"""


def regen_runs() -> list[dict]:
    """The regeneration runs this build draws on (empty for an ordinary build)."""
    path = os.environ.get(REGEN_RUN_ENV)
    if not path:
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data) if isinstance(data, list) else [data]


def _bfs_version() -> dict[str, str | None]:
    """Version of the software that produced the data, read from the released ref.

    A source receipt pinned by a loader wins; then the release a regeneration run
    recorded, since that is the code that made the staged data; only then a local
    checkout, which says what is installed here rather than what ran.
    """
    if _DATA_PRODUCER is not None:
        return dict(_DATA_PRODUCER)
    for run in regen_runs():
        if run.get("release") or run.get("release_commit"):
            return {
                "version": str(run["release"]).removeprefix("v") if run.get("release") else None,
                "ref": f"regen run {run.get('name')}",
                "commit": run.get("release_commit"),
            }
    candidates = [Path(env)] if (env := os.environ.get(BFS_CHECKOUT_ENV)) else []
    for directory in candidates:
        if not (directory / ".git").exists():
            continue
        manifest = _git(directory, "show", f"{BFS_REF}:.release-please-manifest.json")
        ref = BFS_REF
        if manifest is None:
            # No fetched remote; fall back to the working tree and say so.
            local = directory / ".release-please-manifest.json"
            if not local.exists():
                continue
            manifest = local.read_text(encoding="utf-8")
            ref = "working tree"
        try:
            version = json.loads(manifest).get(".")
        except ValueError:
            continue
        return {
            "version": version,
            "ref": ref,
            "commit": _git(directory, "rev-parse", "--short", ref)
            or _git(directory, "rev-parse", "--short", "HEAD"),
        }
    return {"version": None, "ref": None, "commit": None}


def _manifests_for(read_paths: list[str]) -> list[dict]:
    """Manifests whose declared local_path covers a file the figure actually read.

    Each read is attributed to the **most specific** manifest that claims it.
    `data/caax/` and `data/caax/ablation_stages/` both match a file in the
    latter, and without longest-prefix matching the broader manifest swallows the
    narrower one and the record names the wrong dataset.
    """
    import yaml

    repo = Path(__file__).resolve().parents[3]
    directory = Path(__file__).resolve().parents[1] / "manifests"

    claims: list[tuple[Path, Path]] = []
    for manifest_path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        for local in _declared_paths(data):
            claims.append(((repo / local).resolve(), manifest_path))

    matched: set[Path] = set()
    for read in read_paths:
        read_path = Path(read).resolve()
        winner = max(
            (c for c in claims if read_path.is_relative_to(c[0])),
            key=lambda c: len(c[0].parts),
            default=None,
        )
        if winner:
            matched.add(winner[1])

    out = []
    for manifest_path in sorted(matched):
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        out.append(
            {
                "manifest": manifest_path.stem,
                "title": data.get("title"),
                "source_path": data.get("source_path"),
                "produced_by": " ".join(str(data.get("produced_by", "")).split()) or None,
            }
        )
    return out


def _declared_paths(data: dict) -> list[str]:
    """Every local path a manifest claims, from local_path or local_paths."""
    raw = data.get("local_paths") or data.get("local_path")
    if not raw:
        return []
    return [str(p) for p in (raw if isinstance(raw, list) else [raw])]


def write_record(figure: str, output_dir: Path, outputs: dict[str, Path]) -> Path:
    """Write provenance.json beside a figure's outputs and return its path.

    ``outputs`` maps extension to path, as returned by the page assembler.
    """
    repo = Path(__file__).resolve().parents[3]

    read_paths = list(_READ_PATHS)

    record = {
        "figure": figure,
        "complete_figure": _COMPLETE_FIGURE,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "figure_repo": _repo_state(repo),
        "bfs": _bfs_version(),
        "inputs": sorted(_READS, key=lambda r: r["path"]),
        "primary_data": _manifests_for(read_paths),
        "outputs": {
            extension: {"name": path.name, "sha256": _sha256(path)}
            for extension, path in sorted(outputs.items())
        },
    }
    if _PANEL_PRODUCERS:
        record["panel_producers"] = dict(sorted(_PANEL_PRODUCERS.items()))
    if runs := regen_runs():
        record["regen_runs"] = runs
    target = output_dir / "provenance.json"
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return target
