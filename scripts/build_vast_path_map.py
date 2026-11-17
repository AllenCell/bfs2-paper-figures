"""Collapse the VAST archive's per-file index into release/vast_path_map.tsv.

The archive at \\\\allen\\aics\\bfs\\BFS_paper_2026 keeps the data behind the final
figures, and its 00_index\\path_map.tsv has one row per archived file (vast_path,
original_path, bytes, figures, category). This script folds those rows into
folder prefixes, so a workstation path in a manifest or release inventory can be
translated without committing 187,000 rows.

A folder becomes one ``whole_folder`` row when every entry the workstation folder
holds now is archived, under a single figure folder of the archive. Otherwise the
archived files directly in it give a ``listed_files`` row, and its subfolders are
examined in turn. The completeness test lists the workstation folders read-only;
pass --no-scan where the drives are not mounted, and every folder is treated as
partial (correct, but less compact).

``release/vast_pending.tsv`` adds folders the index does not list, in this file's
own columns: a folder moved to the archive whole, or a copy still in progress when
the map was built (``categories`` says which). A row is dropped when the index
already gives the same folder the same archive prefix; delete the rows of a copy
once the index lists its files.

Run on the workstation after the archive index changes:

    uv run python scripts/build_vast_path_map.py --index /path/to/00_index/path_map.tsv
"""

from __future__ import annotations

import argparse
import collections
import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "\\\\allen\\aics\\bfs\\BFS_paper_2026"
WSL_HOME = "\\\\wsl.localhost\\Ubuntu\\home\\derekt\\"
# Staging copies made while the archive was assembled (renamed logs, code bundles);
# no manifest or inventory refers to these paths.
STAGING = "\\\\wsl.localhost\\Ubuntu\\tmp\\"
FIELDS = ["original_prefix", "vast_prefix", "coverage", "files", "bytes", "categories", "figures"]


def split(original: str, vast: str) -> tuple[str, ...]:
    """A drive or WSL-home path as (drive or ~, components...).

    A network original (``\\\\server\\share\\...``) is archived under a shorter path,
    so its "drive" is everything before the components the archive path keeps.
    """
    if original.startswith(WSL_HOME):
        return ("~", *original[len(WSL_HOME) :].split("\\"))
    if original.startswith("\\\\"):
        names, kept = original[2:].split("\\"), vast.split("\\")
        k = 0
        while k < min(len(names) - 1, len(kept)) and (
            names[-1 - k].casefold() == kept[-1 - k].casefold()
        ):
            k += 1
        if not k:
            raise ValueError(f"archive path keeps no part of {original}")
        return ("\\\\" + "\\".join(names[:-k]), *names[-k:])
    m = re.match(r"^([A-Za-z]):\\(.*)$", original)
    if not m:
        raise ValueError(f"unexpected original path: {original}")
    return (m.group(1).upper() + ":", *m.group(2).split("\\"))


def shown(parts: tuple[str, ...]) -> str:
    """The Windows form of split() components."""
    if parts[0] == "~":
        return WSL_HOME + "\\".join(parts[1:])
    return parts[0] + "\\" + "\\".join(parts[1:])


def local(parts: tuple[str, ...]) -> Path:
    """Where the folder is mounted under WSL."""
    head = "/home/derekt" if parts[0] == "~" else "/mnt/" + parts[0][0].lower()
    return Path(head, *parts[1:])


def listing(parts: tuple[str, ...]) -> list[tuple[str, bool]] | None:
    """The folder's entries as (name, is_dir), or None if it cannot be listed."""
    if parts[0].startswith("\\\\"):
        return None  # a network folder is not listed: treated as partial
    try:
        with os.scandir(local(parts)) as entries:
            return [(e.name, e.is_dir(follow_symlinks=False)) for e in entries]
    except OSError:
        return None


def workstation(original: str) -> bool:
    """True for a drive, WSL-home or network path; False for a git ref or a note."""
    return bool(re.match(r"^[A-Za-z]:\\", original)) or original.startswith("\\\\")


def build(index: Path, scan: bool, skipped: collections.Counter | None = None) -> list[dict]:
    """Fold the per-file index into whole_folder and listed_files rows.

    Two kinds of index row cannot become a folder prefix and are counted in ``skipped``
    instead: an ``original_path`` that is no workstation path (a file of a git commit, or a
    note written for the archive), and a file the archive keeps under another name or folder.
    Such a file still resolves through the archive's index itself (data_locations.readable).
    """
    skipped = collections.Counter() if skipped is None else skipped
    files = collections.defaultdict(list)
    roots = collections.defaultdict(set)
    kids = collections.defaultdict(set)
    with index.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["original_path"].startswith(STAGING):
                continue
            if not workstation(r["original_path"]):
                skipped["not a workstation path"] += 1
                continue
            parts = split(r["original_path"], r["vast_path"])
            rest = "\\".join(parts[1:])
            if not r["vast_path"].endswith("\\" + rest):
                skipped["renamed on the archive"] += 1
                continue
            r["root"] = r["vast_path"][: -len(rest) - 1]
            files[parts[:-1]].append((parts[-1], r))
            for i in range(1, len(parts)):
                roots[parts[:i]].add(r["root"])
                if i > 1:
                    kids[parts[: i - 1]].add(parts[:i])

    memo: dict[tuple[str, ...], bool] = {}

    def complete(node):
        """True when everything the workstation folder holds is archived."""
        if node not in memo:
            entries = listing(node) if scan else None
            archived = {name.casefold() for name, _ in files.get(node, [])}
            subdirs = {child[-1].casefold(): child for child in kids.get(node, ())}
            memo[node] = entries is not None and all(
                (is_dir and n.casefold() in subdirs and complete(subdirs[n.casefold()]))
                or (not is_dir and n.casefold() in archived)
                for n, is_dir in entries
            )
        return memo[node]

    def below(node):
        """Every archived file at or under a folder."""
        stack, out = [node], []
        while stack:
            x = stack.pop()
            out += [r for _, r in files.get(x, [])]
            stack += kids.get(x, ())
        return out

    rows = []

    def emit(node, coverage, records):
        """One row per archive figure folder the records went to."""
        by_root = collections.defaultdict(list)
        for r in records:
            by_root[r["root"]].append(r)
        for root, group in sorted(by_root.items()):
            figures = {f.strip() for r in group for f in r["figures"].split(";") if f.strip()}
            rows.append(
                {
                    "original_prefix": shown(node),
                    "vast_prefix": "\\".join([ARCHIVE, root, *node[1:]]),
                    "coverage": coverage,
                    "files": len(group),
                    "bytes": sum(int(r["bytes"]) for r in group),
                    "categories": ";".join(sorted({r["category"] for r in group})),
                    "figures": "; ".join(sorted(figures)),
                }
            )

    def walk(node):
        """Emit a folder whole if possible, else its own files, then recurse."""
        if len(node) > 1 and len(roots[node]) == 1 and complete(node):
            emit(node, "whole_folder", below(node))
            return
        if files.get(node):
            emit(node, "listed_files", [r for _, r in files[node]])
        for child in sorted(kids.get(node, ())):
            walk(child)

    for top in sorted({k[:1] for k in roots}):
        walk(top)
    return sorted(rows, key=lambda r: r["original_prefix"].casefold())


def pending(path: Path, rows: list[dict]) -> list[dict]:
    """Rows of ``path`` for folders the index-derived ``rows`` do not already cover."""
    if not path.is_file():
        return []
    have = {(r["original_prefix"].casefold(), r["vast_prefix"].casefold()) for r in rows}
    with path.open(encoding="utf-8", newline="") as f:
        extra = list(csv.DictReader(f, delimiter="\t"))
    return [
        r
        for r in extra
        if (r["original_prefix"].casefold(), r["vast_prefix"].casefold()) not in have
    ]


def main():
    """Write release/vast_path_map.tsv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="00_index/path_map.tsv")
    parser.add_argument("--output", type=Path, default=ROOT / "release/vast_path_map.tsv")
    parser.add_argument("--no-scan", action="store_true", help="do not list workstation folders")
    parser.add_argument("--pending", type=Path, default=ROOT / "release/vast_pending.tsv")
    args = parser.parse_args()
    skipped: collections.Counter = collections.Counter()
    rows = build(args.index, scan=not args.no_scan, skipped=skipped)
    rows = sorted(rows + pending(args.pending, rows), key=lambda r: r["original_prefix"].casefold())
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    coverage = collections.Counter(r["coverage"] for r in rows)
    print(
        f"wrote {len(rows)} prefixes ({dict(coverage)}) covering "
        f"{sum(int(r['files'] or 0) for r in rows)} files to {args.output}"
        + (f"; index rows not folded: {dict(skipped)}" if skipped else "")
    )


if __name__ == "__main__":
    main()
