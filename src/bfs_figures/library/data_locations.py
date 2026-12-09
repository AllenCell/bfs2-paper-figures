"""Where a workstation data path is kept now: the VAST paper archive, its public release, or FMS.

The manifests and release inventories record where each run happened, on the
acquisition and analysis workstation (``D:\\``, ``F:\\``, ``C:\\``, the WSL home).
Readers cannot open those drives. The data the final figures read are archived on
the Allen Institute VAST storage under ``\\\\allen\\aics\\bfs\\BFS_paper_2026``, and
raw acquisitions stay in the Allen file management system (FMS). Since 2026-12-09 both are
public in the paper's data release, ``RELEASE_URI`` (``s3://allencell/aics/...``): an archive
file at its path below ``BFS_paper_2026``, a raw file under ``raw_nd2/`` or ``raw_czi/``. The FMS
URLs recorded earlier still answer; ``external_sources.tsv`` maps each to its release copy.

Two committed tables make the translation:

- ``release/vast_path_map.tsv``: workstation folder prefix to archive folder prefix.
  It is the archive's own per-file index (``00_index\\path_map.tsv``, about 187,000
  rows) collapsed to folders. ``coverage`` says whether the whole workstation folder
  was archived (``whole_folder``) or only the files the figures read that sit
  directly in it (``listed_files``); subfolders holding archived files have rows of
  their own. A path below a ``listed_files`` row with no row of its own was not
  archived, except possibly as a file directly in that folder.
- ``release/external_sources.tsv``: the raw sources the display items use, which were not
  copied into the archive: FMS files with their public URL in the release (``previous_urls``:
  the FMS URL) and ``\\\\allen`` path, Cell Tracking Challenge datasets with their download URL,
  folder sources deposited with the release, and sources not public (no URL).

:func:`resolve` touches neither the network nor the drives; it only reads the two tables.
:func:`archive_path` turns an archive path into where the share is mounted on this
machine, ``$BFS_REPRO_VAST_MOUNT`` (default ``/allen/aics/bfs``; on Windows
``\\\\allen\\aics\\bfs``).

Code that opens a path recorded in a committed table goes through :func:`readable`, which
returns the archive copy on the mount and never opens the workstation drive the table
names; :func:`workstation_path` is its inverse, so a stager reading the archive still
records the path its committed table always recorded.
"""

from __future__ import annotations

import csv
import ntpath
import os
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote

from bfs_figures.settings.panels import repo_root

__all__ = [
    "ARCHIVE_ROOT",
    "MOUNT_ENV",
    "VAST_SHARE",
    "Location",
    "archive_path",
    "describe",
    "describe_text",
    "load_archive_index",
    "mounted",
    "path_tokens",
    "readable",
    "release_copy",
    "resolve",
    "windows_form",
    "workstation_path",
]

VAST_SHARE = "\\\\allen\\aics\\bfs"
ARCHIVE_ROOT = VAST_SHARE + "\\BFS_paper_2026"
# Since 2026-12-02 ARCHIVE_ROOT holds only the files released with the paper; the rest of the
# archive is in NOT_RELEASED_ROOT, at the same relative paths (00_index/path_map.tsv lists those
# as ..\\BFS_paper_2026_not_released\\...).
NOT_RELEASED_ROOT = VAST_SHARE + "\\BFS_paper_2026_not_released"
RELEASE_URI = "s3://allencell/aics/bfs2_segmentation_tracking_datasets/"
"""The paper's public data release: ARCHIVE_ROOT's files at their paths; raw_nd2/, raw_czi/."""
_RELEASE_HTTPS = re.compile(
    r"^https://s3[.-][a-z0-9-]+\.amazonaws\.com/allencell/(aics/bfs2_segmentation_tracking_datasets/.+)$"
)
MOUNT_ENV = "BFS_REPRO_VAST_MOUNT"
"""Where VAST_SHARE is mounted here (the variable BFS reproducibility/ uses too)."""
DEFAULT_MOUNT = "/allen/aics/bfs"
PATH_MAP = repo_root() / "release" / "vast_path_map.tsv"
EXTERNAL_SOURCES = repo_root() / "release" / "external_sources.tsv"

WSL_HOME = "\\\\wsl.localhost\\Ubuntu\\home\\derekt"
# A workstation path inside free text: a drive path, a WSL mount path or a UNC path.
# Windows folder names contain spaces, so a path runs to the next ';', ' (' or the end.
_TOKEN = re.compile(r"(?:[A-Za-z]:[\\/]|/mnt/[a-z]/|/home/derekt/|\\\\|//)[^;\n]*")
# A whole value that is a workstation or UNC path (what readable() maps instead of opening).
_WORKSTATION = re.compile(r"^(?:[A-Za-z]:[\\/]|/mnt/[a-z]/|/home/derekt/|\\\\|//)")
ARCHIVE_INDEX = "00_index/path_map.tsv"
"""The archive's own per-file index, below BFS_paper_2026 on the mount."""


def archive_path(relative: str) -> Path:
    """Where a path of the paper archive is mounted on this machine.

    ``relative`` is the part below ``BFS_paper_2026``, as release/vast_path_map.tsv
    writes it (either slash).
    """
    mount = os.environ.get(MOUNT_ENV) or DEFAULT_MOUNT
    return Path(mount, "BFS_paper_2026", *(p for p in re.split(r"[\\/]", relative) if p))


@dataclass(frozen=True)
class Location:
    """Where one workstation path is kept now.

    ``status`` is one of:

    - ``archived``: in a folder archived whole; ``vast`` is its archive path.
    - ``partial``: the folder is in the archive with only the figure files;
      ``vast`` lists its archive copy (one per figure folder it was split across).
    - ``in_partial_folder``: directly inside a partially archived folder; the file
      is in the archive only if a figure reads it (``00_index\\path_map.tsv`` lists it).
    - ``fms``: a raw file kept by FMS; ``s3`` is its public URL.
    - ``not_archived``: no archived file lies at or under this path.
    """

    path: str
    status: str
    vast: tuple[str, ...] = field(default_factory=tuple)
    s3: str = ""


def windows_form(path: str) -> str:
    """Write a workstation path the way the archive index does (``F:\\a\\b``)."""
    text = str(path).strip()
    if m := re.match(r"^/mnt/([a-z])(?:/(.*))?$", text):
        text = m.group(1).upper() + ":\\" + (m.group(2) or "")
    elif text.startswith("/home/derekt"):
        text = WSL_HOME + text[len("/home/derekt") :]
    elif text.startswith("//"):
        text = "\\\\" + text[2:]
    elif re.match(r"^[A-Za-z]:/", text):
        text = text[0].upper() + ":\\" + text[3:]
    text = text.replace("/", "\\")
    unc = text.startswith("\\\\")
    text = re.sub(r"\\+", r"\\", text.lstrip("\\"))
    if unc:
        text = "\\\\" + text
    if re.match(r"^[a-z]:", text):
        text = text[0].upper() + text[1:]
    return text.rstrip("\\") if not re.fullmatch(r"[A-Za-z]:\\", text) else text


def _key(path: str) -> tuple[str, ...]:
    """Case-insensitive components, the way Windows compares paths."""
    parts = [p for p in windows_form(path).split("\\") if p]
    return tuple(p.casefold() for p in parts)


@dataclass(frozen=True)
class _Row:
    prefix: str
    vast: str
    coverage: str


@cache
def _rows() -> dict[tuple[str, ...], tuple[_Row, ...]]:
    """The committed path map, keyed by case-folded folder components."""
    table: dict[tuple[str, ...], list[_Row]] = {}
    with PATH_MAP.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            row = _Row(r["original_prefix"], r["vast_prefix"], r["coverage"])
            table.setdefault(_key(row.prefix), []).append(row)
    return {k: tuple(v) for k, v in table.items()}


@cache
def _children() -> dict[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Every proper ancestor of a row, mapped to the rows below it."""
    below: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    for key in _rows():
        for i in range(1, len(key)):
            below.setdefault(key[:i], []).append(key)
    return {k: tuple(v) for k, v in below.items()}


@cache
def _external() -> tuple[dict[tuple[str, ...], dict], dict[str, list[dict]], dict[str, dict]]:
    """The FMS sources, by \\\\allen path, by file name and by any URL they have had."""
    by_path: dict[tuple[str, ...], dict] = {}
    by_name: dict[str, list[dict]] = {}
    by_url: dict[str, dict] = {}
    with EXTERNAL_SOURCES.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("allen_path"):
                by_path[_key(r["allen_path"])] = r
            by_name.setdefault(r["file"].casefold(), []).append(r)
            for url in [r["s3_url"], *(r.get("previous_urls") or "").split(";")]:
                if url.strip():
                    by_url[url.strip()] = r
    return by_path, by_name, by_url


def _join(prefix: str, rest: tuple[str, ...]) -> str:
    """Append path components to an archive prefix."""
    return "\\".join([prefix.rstrip("\\"), *rest]) if rest else prefix


def _literal(path: str) -> str:
    """The folder part of a pattern: stop before the first component with a wildcard."""
    parts = windows_form(path).split("\\")
    for i, part in enumerate(parts):
        if any(c in part for c in "{}<>*?"):
            return "\\".join(parts[:i])
    return "\\".join(parts)


def _components(path: str) -> list[str]:
    """The non-empty components of a path, case kept."""
    return [p for p in windows_form(path).split("\\") if p]


def _archive_key(path: str) -> tuple[str, ...] | None:
    """The normalised key of a path inside the archive (either root), or None for any other path."""
    key = _key(ntpath.normpath(_literal(path)))
    for root in (_key(ARCHIVE_ROOT), _key(NOT_RELEASED_ROOT)):
        if key[: len(root)] == root:
            return key
    return None


def _with_not_released(key: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """An archive key and, below ARCHIVE_ROOT, its twin at the same path below NOT_RELEASED_ROOT."""
    root, other = _key(ARCHIVE_ROOT), _key(NOT_RELEASED_ROOT)
    return (key, other + key[len(root) :]) if key[: len(root)] == root else (key,)


def load_archive_index(path: Path) -> dict[tuple[str, ...], tuple[str, ...]]:
    """Read the archive's per-file ``00_index\\path_map.tsv``: original path to archive copies."""
    copies: dict[tuple[str, ...], list[str]] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            vast = ntpath.normpath("\\".join([ARCHIVE_ROOT, r["vast_path"]]))
            copies.setdefault(_key(r["original_path"]), []).append(vast)
    return {k: tuple(v) for k, v in copies.items()}


def resolve(path: str, index: dict[tuple[str, ...], tuple[str, ...]] | None = None) -> Location:
    """Find where one workstation, WSL or ``\\\\allen`` path is kept now.

    With the archive's per-file ``index`` (see :func:`load_archive_index`), a file
    is settled exactly: archived at its indexed path, or, inside a partially
    archived folder, not archived.
    """
    text = str(path).strip()
    if index is not None:
        exact = index.get(_key(text))
        if exact:
            return Location(text, "archived", exact)
        # An archive path is settled by the index too: archived only if the index holds it
        # or, for a folder, a file under it.
        held = _archive_key(text)
        if held is not None:
            if any(_key(v)[: len(held)] == held for vs in index.values() for v in vs):
                return Location(text, "archived", (windows_form(text),))
            # A folder moved to the archive whole (release/vast_pending.tsv) is not in
            # the index, but everything under it is archived: its released files at its
            # path, the rest at the same path below NOT_RELEASED_ROOT (the 2026-12-02 split).
            if any(
                held[: len(twin)] == twin
                for rs in _rows().values()
                for r in rs
                if r.coverage == "whole_folder"
                for twin in _with_not_released(_key(r.vast))
            ):
                return Location(text, "archived", (windows_form(text),))
            return Location(text, "not_archived")
        found = resolve(text)
        if found.status == "in_partial_folder":
            return Location(text, "not_archived")
        return found
    if text.startswith(("https://", "http://", "s3://")):
        # A recorded URL is read from where its source is public now (FMS: its release copy).
        if source := _external()[2].get(text):
            return Location(text, "fms", s3=source["s3_url"])
        return Location(text, "fms" if "allencell.org" in text else "not_archived", s3=text)
    literal = _literal(text)
    key = _key(literal)
    original = _components(literal)
    # A path already inside the archive names its own archive copy.
    if _archive_key(text) is not None:
        return Location(text, "archived", (windows_form(text),))
    rows = _rows()

    by_path, by_name, _ = _external()
    if key in by_path:
        return Location(text, "fms", s3=by_path[key]["s3_url"])

    # A folder archived whole holds everything below it, even where a figure folder
    # of the archive also has copies of some of its files.
    for depth in range(len(key), 0, -1):
        for row in rows.get(key[:depth], ()):
            if row.coverage == "whole_folder":
                rest = tuple(_components(text))[len(_components(row.prefix)) :]
                return Location(text, "archived", (_join(row.vast, rest),))
    copies: set[str] = set()
    for depth in range(len(key), 0, -1):
        if key[:depth] in rows:
            if depth == len(key):
                copies |= {r.vast for r in rows[key]}
            break

    # Archived files below this folder, possibly split across figure folders.
    for child in _children().get(key, ()):
        for row in rows[child]:
            tail = len(_components(row.prefix)) - len(original)
            parts = row.vast.split("\\")
            copies.add("\\".join(parts[: len(parts) - tail]))
    if copies:
        return Location(text, "partial", tuple(sorted(copies)))

    for depth in range(len(key) - 1, 0, -1):
        if key[:depth] in rows:
            if depth == len(key) - 1:
                vast = tuple(sorted({_join(r.vast, (original[-1],)) for r in rows[key[:depth]]}))
                return Location(text, "in_partial_folder", vast)
            break

    name = PureWindowsPath(windows_form(text)).name.casefold()
    if name.endswith((".nd2", ".czi", ".lif")) and len(by_name.get(name, [])) == 1:
        return Location(text, "fms", s3=by_name[name][0]["s3_url"])
    return Location(text, "not_archived")


def release_copy(location: Location) -> str:
    """Where the paper's data release holds a location: ``s3://`` URIs, ``;``-joined, or ``""``.

    An archived path below ``ARCHIVE_ROOT`` is at its relative path (the archive holds exactly
    the released files there since 2026-12-02; ``BFS_paper_2026_not_released`` is not released);
    a raw file whose public URL is in the release is at that URL's key.
    """
    if location.status == "fms":
        m = _RELEASE_HTTPS.match(location.s3)
        return "s3://allencell/" + unquote(m.group(1)) if m else ""
    root = _key(ARCHIVE_ROOT)
    copies = []
    for vast in location.vast:
        key = _key(vast)
        if key[: len(root)] == root and len(key) > len(root) and key[len(root)] != "00_index":
            copies.append(RELEASE_URI + "/".join(_components(vast)[len(root) :]))
    return ";".join(copies) if location.status in ("archived", "partial") else ""


def describe(location: Location) -> str:
    """One short markdown phrase for a resolved location."""
    vast = "; ".join(f"`{v}`" for v in location.vast)
    return {
        "archived": f"VAST {vast}",
        "partial": f"VAST, figure files only: {vast}",
        "in_partial_folder": f"VAST if a figure reads it: {vast}",
        "fms": f"public S3 {location.s3}",
        "not_archived": "not archived",
    }[location.status]


def _expand(text: str) -> list[str]:
    """Expand ``{a,b}`` alternatives into one path each."""
    m = re.search(r"\{([^{}]*)\}", text)
    if not m:
        return [text]
    options = [o.strip() for o in m.group(1).split(",")]
    return [x for o in options for x in _expand(text[: m.start()] + o + text[m.end() :])]


def path_tokens(text: str) -> list[str]:
    """The workstation paths written in a manifest field, braces expanded."""
    # A note in parentheses inside {a (note), b} would otherwise end the path early.
    text = re.sub(r"\{[^{}]*\}", lambda m: re.sub(r"\s*\([^()]*\)", "", m.group(0)), str(text))
    tokens = []
    for match in _TOKEN.finditer(text):
        token = re.split(r" \(", match.group(0))[0].strip().rstrip(".,")
        tokens += _expand(token)
    return tokens


def describe_text(text: str) -> str:
    """Archive locations for every workstation path in a free-text field.

    With several paths, each location is labelled with the folder it belongs to.
    """
    tokens = path_tokens(text)
    found: dict[tuple[str, str], None] = {}
    for token in tokens:
        label = PureWindowsPath(_literal(token)).name or token
        found.setdefault((label, describe(resolve(token))), None)
    if len({d for _, d in found}) == 1:
        return next(iter(found))[1]
    return "; ".join(f"{label}: {d}" for label, d in found)


def mounted(vast: str) -> Path:
    """Where one archive path is mounted here.

    The path is ``\\\\allen\\aics\\bfs\\BFS_paper_2026\\...``, or for a file that is not released,
    ``\\\\allen\\aics\\bfs\\BFS_paper_2026_not_released\\...``.
    """
    parts = _components(vast)
    root = _components(ARCHIVE_ROOT)
    if [p.casefold() for p in parts[: len(root)]] == [p.casefold() for p in root]:
        return archive_path("\\".join(parts[len(root) :]))
    other = _components(NOT_RELEASED_ROOT)
    if [p.casefold() for p in parts[: len(other)]] == [p.casefold() for p in other]:
        mount = os.environ.get(MOUNT_ENV) or DEFAULT_MOUNT
        return Path(mount, other[-1], *parts[len(other) :])
    raise ValueError(
        f"{vast} is not inside the paper archive {ARCHIVE_ROOT} (or {NOT_RELEASED_ROOT})"
    )


@cache
def _live_index() -> dict[tuple[str, ...], tuple[str, ...]]:
    """The mounted archive's per-file index; empty where the archive is not mounted."""
    try:
        return load_archive_index(archive_path(ARCHIVE_INDEX))
    except OSError:
        return {}


def readable(path: str | Path) -> Path:
    """The file to open for a path recorded in a table: its copy on the mounted archive.

    A workstation, WSL or ``\\\\allen`` path is never opened where it was recorded. It is
    looked up in release/vast_path_map.tsv and then in the archive's own
    ``00_index/path_map.tsv`` on the mount, and the first copy that exists is returned. Any
    other path (inside this repository, already on the mount, scratch) comes back unchanged.
    Raises FileNotFoundError naming the archive path that is missing.
    """
    text = str(path).strip()
    if not _WORKSTATION.match(text) or Path(text).is_relative_to(repo_root()):
        return Path(path)
    found = resolve(text)
    expected = [mounted(v) for v in found.vast] if found.status != "fms" else []
    for candidate in expected:
        if candidate.exists():
            return candidate
    exact = resolve(text, _live_index())
    indexed = [mounted(v) for v in exact.vast] if exact.status == "archived" else []
    for candidate in indexed:
        if candidate.exists():
            return candidate
    mount = os.environ.get(MOUNT_ENV) or DEFAULT_MOUNT
    if expected or indexed:
        where = ", ".join(dict.fromkeys(str(c) for c in [*expected, *indexed]))
        raise FileNotFoundError(
            f"{text} is not on the VAST archive yet: release/vast_path_map.tsv maps it to {where}, "
            f"which does not exist. Copy it there (and add it to 00_index), or set {MOUNT_ENV} "
            f"if the archive is mounted somewhere other than {mount}."
        )
    # Name where it belongs: beside the archived files of its nearest indexed folder.
    key, parts = _key(text), _components(text)
    for depth in range(len(key) - 1, 1, -1):
        if folders := _indexed_folders().get(key[:depth]):
            if len(folders) > 3:  # a folder split across many: no single place to name
                break
            where = ", ".join(str(mounted(_join(f, tuple(parts[depth:])))) for f in folders)
            raise FileNotFoundError(
                f"{text} is not on the VAST archive yet: its folder's other archived files put "
                f"it at {where}, which does not exist. Copy it there, add it to 00_index and "
                "rebuild release/vast_path_map.tsv (scripts/build_vast_path_map.py)."
            )
    raise FileNotFoundError(
        f"{text} has no copy on the VAST archive: no row of release/vast_path_map.tsv covers it "
        f"and {archive_path(ARCHIVE_INDEX)} lists nothing in its folders"
        + (f" ({found.s3} is its FMS source)" if found.s3 else "")
        + ". Archive it, add it to 00_index and rebuild the map (scripts/build_vast_path_map.py)."
    )


@cache
def _indexed_folders() -> dict[tuple[str, ...], tuple[str, ...]]:
    """Every workstation folder holding an indexed file, to the archive folders holding its copy."""
    folders: dict[tuple[str, ...], set[str]] = {}
    for original, copies in _live_index().items():
        for depth in range(1, len(original)):
            for copy in copies:
                vast = copy.split("\\")
                folders.setdefault(original[:depth], set()).add(
                    "\\".join(vast[: len(vast) - (len(original) - depth)])
                )
    return {k: tuple(sorted(v)) for k, v in folders.items()}


@cache
def _originals() -> dict[tuple[str, ...], tuple[str, ...]]:
    """Archive folder prefix to the workstation folders copied into it."""
    table: dict[tuple[str, ...], set[str]] = {}
    for rows in _rows().values():
        for row in rows:
            table.setdefault(_key(row.vast), set()).add(row.prefix)
    return {k: tuple(sorted(v)) for k, v in table.items()}


def _wsl_form(path: str) -> str:
    """A Windows workstation path written the way the WSL tools recorded it (``/mnt/f/a/b``)."""
    if path.casefold().startswith(WSL_HOME.casefold()):
        return "/home/derekt" + path[len(WSL_HOME) :].replace("\\", "/")
    if m := re.match(r"^([A-Za-z]):\\?(.*)$", path):
        return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return path


def workstation_path(path: str | Path) -> str:
    """The workstation path an archive copy on the mount was made from (inverse of readable).

    Stagers record where a source came from in committed audits. They now read the archive,
    so this keeps the recorded path the original one (as a WSL path) and the committed table
    unchanged. A path outside the mounted archive, or one release/vast_path_map.tsv cannot
    attribute to a single workstation folder, comes back as it is.
    """
    root = archive_path("")
    try:
        relative = Path(path).relative_to(root)
    except ValueError:
        return str(path)
    base = _key(ARCHIVE_ROOT)
    key = base + tuple(p.casefold() for p in relative.parts)
    for depth in range(len(key), len(base), -1):
        originals = _originals().get(key[:depth])
        if originals:
            if len(originals) != 1:
                return str(path)
            rest = relative.parts[depth - len(base) :]
            return _wsl_form(_join(originals[0], tuple(rest)))
    # a file the map has no folder row for yet may still be in the archive's own index
    original = _live_originals().get(key)
    return _wsl_form(original) if original else str(path)


@cache
def _live_originals() -> dict[tuple[str, ...], str]:
    """Archive file (case-folded key) to the workstation path it was copied from."""
    try:
        with archive_path(ARCHIVE_INDEX).open(encoding="utf-8", newline="") as f:
            rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            found: dict[tuple[str, ...], set[str]] = {}
            for r in rows:
                vast = _key("\\".join([ARCHIVE_ROOT, r["vast_path"]]))
                found.setdefault(vast, set()).add(windows_form(r["original_path"]))
    except OSError:
        return {}
    return {k: next(iter(v)) for k, v in found.items() if len(v) == 1}
