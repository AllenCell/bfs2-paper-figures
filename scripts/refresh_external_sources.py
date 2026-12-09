"""Refresh release/external_sources.tsv from the public data manifest.

usage: uv run python scripts/refresh_external_sources.py <public_data_manifest.csv> [--check]

The manifest (BFS2 ``reproducibility/public_data_manifest.csv``, the archive's
``00_index/public_data_manifest_<date>.csv``) is where a raw source's public URL lives. Each row
here is found in it by its URL (``public_url``, or one of the ``previous_urls`` it had) or, for a
source that had no URL, by its ``file_name`` (which ``file`` may follow with a description in
parentheses). The row then takes the source's current ``public_url`` and keeps any earlier one in
``previous_urls``, and ``where`` says the copy is in the paper's public release. Rows the manifest
does not know, and sources it still lists without a URL, are left as they are. ``--check`` writes
nothing and fails if the table is out of date.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "release" / "external_sources.tsv"
RELEASE = "/allencell/aics/bfs2_segmentation_tracking_datasets/"
WHERE = {
    "Allen FMS (S3 + \\\\allen)": "public release S3 (+ Allen FMS, \\\\allen)",
    "\\\\allen (same file name is on FMS S3)": (
        "\\\\allen (same file name is in the public release)"
    ),
    "not public yet": "public release S3",
}


def refresh(rows: list[dict], manifest: list[dict]) -> tuple[list[dict], int]:
    by_url, by_name = {}, {}
    for m in manifest:
        for url in [m["public_url"], *(m.get("previous_urls") or "").split(";")]:
            if url.strip():
                by_url[url.strip()] = m
        by_name.setdefault(m["file_name"], []).append(m)
    out, changed = [], 0
    for r in rows:
        r = {**r, "previous_urls": r.get("previous_urls", "")}
        source = by_url.get(r["s3_url"]) if r["s3_url"] else None
        if source is None and not r["s3_url"]:
            # the manifest's file_name, or it followed by a description in parentheses
            named = by_name.get(r["file"]) or by_name.get(r["file"].split(" (", 1)[0], [])
            source = named[0] if len(named) == 1 else None
        new = (source or {}).get("public_url", "")
        if source and new and new != r["s3_url"]:
            earlier = [u for u in r["previous_urls"].split(";") if u]
            if r["s3_url"] and r["s3_url"] not in earlier:
                earlier.append(r["s3_url"])
            r["previous_urls"], r["s3_url"] = ";".join(earlier), new
            if RELEASE in new:
                r["where"] = WHERE.get(r["where"], r["where"] or "public release S3")
            changed += 1
        out.append(r)
    return out, changed


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    with TABLE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "previous_urls" not in fields:
        fields.insert(fields.index("s3_url") + 1, "previous_urls")
    out, changed = refresh(rows, manifest)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    unchanged = text.getvalue() == TABLE.read_text(encoding="utf-8")
    print(f"{TABLE.relative_to(ROOT)}: {changed} of {len(rows)} rows take a new public URL")
    if args.check:
        return 0 if unchanged else 1
    if not unchanged:
        TABLE.write_text(text.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
