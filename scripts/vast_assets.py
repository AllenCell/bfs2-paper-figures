"""List, check or copy every file a display item uses, from the VAST archive or its public URL.

The release inventories (release/manifests/) list each file a display item uses: its raw
acquisitions, the committed inputs and every source those name. Each row says where the file is
kept now: ``archived`` (``vast_path``, on the Allen Institute VAST archive
\\\\allen\\aics\\bfs\\BFS_paper_2026), ``fms`` (``fms_s3_url``, the public Allen file management
system URL), ``repository`` (this repository) or ``not_archived``. Once the release deposit is
public, ``destination_s3_uri`` holds each file's public copy and takes precedence over FMS.
Since 2026-12-09 the release is public, so ``--copy-to DIR --from-public`` downloads the archived
files from it instead, with no mount.

Mount \\\\allen\\aics\\bfs and set BFS_REPRO_VAST_MOUNT to the mount point (default
/allen/aics/bfs), then:

    uv run python scripts/vast_assets.py                           # files and bytes by status
    uv run python scripts/vast_assets.py --figure figure_5 --list  # one row per file: where it is
    uv run python scripts/vast_assets.py --figure figure_5 --check # archived files there, at size
    uv run python scripts/vast_assets.py --figure figure_5 --check --hash  # and at their sha256
    uv run python scripts/vast_assets.py --figure figure_5 --copy-to DIR   # copy, archive layout
    uv run python scripts/vast_assets.py --figure figure_5 --copy-to DIR --from-public  # download

``--figure`` may repeat (names as in release/manifests/by-figure/, e.g. supp_figure_8); without it
every display item is used. ``--check`` exits 1 when an archived file is missing or differs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path

from bfs_figures.library.data_locations import (
    ARCHIVE_ROOT,
    MOUNT_ENV,
    RELEASE_URI,
    archive_path,
    mounted,
)
from bfs_figures.library.public_release import fetch, https_url, list_files

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "release" / "manifests"


def rows_for(figures: list[str]) -> list[dict]:
    """The inventory rows of these display items (each file once), or of all of them."""
    if not figures:
        with (MANIFESTS / "files.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    seen: dict[str, dict] = {}
    for figure in figures:
        path = MANIFESTS / "by-figure" / f"{figure}.csv"
        if not path.is_file():
            known = sorted(p.stem for p in (MANIFESTS / "by-figure").glob("*.csv"))
            raise SystemExit(f"no inventory for {figure}; known: {', '.join(known)}")
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                seen.setdefault(row["file_id"], row)
    return list(seen.values())


def public_url(row: dict) -> str:
    return row.get("destination_s3_uri") or row.get("fms_s3_url") or ""


def first_vast(row: dict) -> Path | None:
    """The mounted path of a file's first archive copy, or None if it is not archived."""
    if row["archive_status"] != "archived" or not row["vast_path"]:
        return None
    return mounted(row["vast_path"].split(";")[0])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expected_sha(row: dict) -> str:
    for value in (row.get("sha256", ""), *row.get("recorded_sha256", "").split(";")):
        if len(value) == 64:
            return value
    return ""


def summary(rows: list[dict]) -> None:
    by = Counter(r["archive_status"] for r in rows)
    size = Counter()
    for r in rows:
        size[r["archive_status"]] += int(r["bytes"] or 0)
    print(f"{len(rows)} files")
    for status, n in sorted(by.items()):
        print(f"  {status:14s} {n:7d} files  {size[status] / 1e9:10.2f} GB")


def listing(rows: list[dict], out) -> None:
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "file_id",
            "figures",
            "roles",
            "archive_status",
            "vast",
            "public_url",
            "recorded_path",
            "bytes",
            "sha256",
        ]
    )
    for r in sorted(rows, key=lambda r: r["source_uri"]):
        vast = first_vast(r)
        local = r["local_path"] if r["archive_status"] == "repository" else ""
        writer.writerow(
            [
                r["file_id"],
                r["figures"],
                r["roles"],
                r["archive_status"],
                str(vast) if vast else "",
                public_url(r),
                local or r["source_uri"],
                r["bytes"],
                expected_sha(r),
            ]
        )


def check(rows: list[dict], with_hash: bool) -> int:
    problems = Counter()
    for r in rows:
        vast = first_vast(r)
        if vast is None:
            continue
        if (
            vast.is_dir()
        ):  # a folder container (an OME-Zarr store, the CTC tree) is checked by its presence
            continue
        if not vast.is_file():
            problems["missing"] += 1
            print(f"missing\t{vast}")
            continue
        if r["bytes"] and vast.stat().st_size != int(r["bytes"]):
            problems["size"] += 1
            print(f"size {vast.stat().st_size} != {r['bytes']}\t{vast}")
            continue
        want = expected_sha(r)
        if with_hash and want and sha256(vast) != want:
            problems["sha256"] += 1
            print(f"sha256 differs\t{vast}")
    checked = sum(1 for r in rows if first_vast(r) is not None)
    print(f"checked {checked} archived files: {dict(problems) or 'all present'}")
    return 1 if problems else 0


def copy_to(rows: list[dict], dest: Path) -> None:
    root = archive_path("")
    copied = 0
    for r in rows:
        vast = first_vast(r)
        if vast is None or not vast.is_file():
            continue
        target = dest / vast.relative_to(root)
        if target.is_file() and target.stat().st_size == vast.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vast, target)
        copied += 1
    print(f"copied {copied} files under {dest} (archive layout; already present files skipped)")


def copy_public(rows: list[dict], dest: Path) -> None:
    """Download the archived files from the public release into ``dest``, archive layout.

    A row whose public copy is a folder (an OME-Zarr store, a stitched series) has no sha256;
    such a row is listed and every file below it downloaded.
    """
    jobs = []
    for r in rows:
        uri = r["destination_s3_uri"].split(";")[0]  # one copy is enough
        if r["archive_status"] != "archived" or not uri.startswith(RELEASE_URI):
            continue
        relative = uri.removeprefix(RELEASE_URI)
        inside = [] if expected_sha(r) else list_files(relative)
        for path, size in inside or [(relative, int(r["bytes"] or 0))]:
            jobs.append((https_url(RELEASE_URI + path), dest / path, size))
    files, size = fetch(jobs)
    print(
        f"downloaded {files} files ({size / 1e9:.2f} GB) from the public release under {dest} "
        "(archive layout; already present files skipped)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--figure", action="append", default=[], help="a display item; may repeat")
    parser.add_argument("--list", action="store_true", help="one tab-separated row per file")
    parser.add_argument(
        "--check", action="store_true", help="check each archived file on the mount"
    )
    parser.add_argument("--hash", action="store_true", help="with --check: also compare sha256")
    parser.add_argument("--copy-to", type=Path, help="copy the archived files under this folder")
    parser.add_argument(
        "--from-public",
        action="store_true",
        help="with --copy-to: download from the public release instead of the mount",
    )
    args = parser.parse_args()
    if args.from_public and (not args.copy_to or args.check):
        parser.error("--from-public goes with --copy-to only (--check reads the mount)")
    rows = rows_for(args.figure)
    if args.list:
        try:
            listing(rows, sys.stdout)
        except BrokenPipeError:  # piped into head
            sys.stderr.close()
        return 0
    summary(rows)
    status = 0
    if args.copy_to and args.from_public:
        copy_public(rows, args.copy_to)
        return 0
    if (args.check or args.copy_to) and not archive_path("").is_dir():
        raise SystemExit(f"{ARCHIVE_ROOT} is not mounted at {archive_path('')} (set {MOUNT_ENV})")
    if args.check:
        status = check(rows, args.hash)
    if args.copy_to:
        copy_to(rows, args.copy_to)
    return status


if __name__ == "__main__":
    sys.exit(main())
