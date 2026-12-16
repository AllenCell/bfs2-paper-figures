"""Read the paper's public data release over anonymous HTTPS, without a VAST mount.

The release (``data_locations.RELEASE_URI``, bucket ``allencell`` in us-east-1) holds the VAST
archive's released files at their paths below ``BFS_paper_2026``, so a folder downloaded from it
can stand in for the mounted archive (``$BFS_REPRO_VAST_MOUNT/BFS_paper_2026``).
"""

from __future__ import annotations

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bfs_figures.library.data_locations import RELEASE_URI

ENDPOINT = "https://allencell.s3.us-east-1.amazonaws.com/"
PREFIX = RELEASE_URI.removeprefix("s3://allencell/")
"""The release's key prefix: an archive path below BFS_paper_2026 follows it."""
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def https_url(uri: str) -> str:
    """The anonymous HTTPS URL of an ``s3://allencell/...`` URI."""
    if not uri.startswith("s3://allencell/"):
        raise ValueError(f"{uri} is not in the allencell bucket")
    return ENDPOINT + urllib.parse.quote(uri.removeprefix("s3://allencell/"))


def list_files(path: str) -> list[tuple[str, int]]:
    """The release's copy of an archive file, or its files below an archive folder.

    ``path`` is below BFS_paper_2026; each result is (path below BFS_paper_2026, size).
    """
    path = path.strip("/")
    files, token = [], None
    while True:
        query = {"list-type": "2", "prefix": PREFIX + path}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(ENDPOINT + "?" + urllib.parse.urlencode(query)) as reply:
            page = ET.fromstring(reply.read())
        for item in page.iter(_S3 + "Contents"):
            key = item.findtext(_S3 + "Key") or ""
            relative = key[len(PREFIX) :]
            # not a sibling that shares the prefix, nor a zero-byte folder marker
            if (relative == path or relative.startswith(path + "/")) and not key.endswith("/"):
                files.append((relative, int(item.findtext(_S3 + "Size") or 0)))
        token = page.findtext(_S3 + "NextContinuationToken")
        if not token:
            return files


def _download(url: str, target: Path, size: int) -> None:
    """Download into ``target``, kept only if the body arrived whole (``size`` bytes)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as reply, part.open("wb") as out:
        while chunk := reply.read(1 << 20):
            out.write(chunk)
    if part.stat().st_size != size:
        got = part.stat().st_size
        part.unlink()
        raise OSError(f"{url}: {got} bytes arrived, {size} expected; run again to resume")
    part.replace(target)


def fetch(jobs: list[tuple[str, Path, int]], workers: int = 16) -> tuple[int, int]:
    """Download each (url, target, size) whose target is not already there at that size.

    Returns the files and bytes downloaded; a short download raises and is not kept.
    """
    unique = {t: (u, t, s) for u, t, s in jobs}.values()  # one download per target
    todo = [(u, t, s) for u, t, s in unique if not (t.is_file() and t.stat().st_size == s)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: _download(*job), todo))
    return len(todo), sum(s for _, _, s in todo)
