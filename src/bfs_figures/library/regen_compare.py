"""Compare a rebuilt figure, table or input file with the published one.

A rebuilt figure can differ from the published one in three ways that mean
different things. Its bytes can differ only in the PDF's creation date and
document id, which says nothing. Its rendered pages can be identical although
the bytes are not, which is still a reproduction. Or the drawing itself can
change, which needs a person to look at it. Each comparison here separates
those cases, and draws a difference image when the pages differ, so a reviewer
looks at the changed pixels instead of hunting for them.

Used by ``scripts/rebuild_from_run.py`` (regeneration runs) and
``scripts/verify_crm_reproduction.py`` (isolated rebuilds from committed data).
Rendering needs ``pypdfium2``, a development dependency (as for
``check-figure-layout``), imported only when a PDF is rendered.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

__all__ = [
    "csv_diff",
    "diff_image",
    "masked_pdf_sha256",
    "pdf_diff",
    "render_pages",
    "sha256",
    "table_diff",
    "tiff_diff",
    "workbook_diff",
]

RENDER_SCALE = 2
"""144 dpi, the resolution the CRM reproduction check has always compared at."""

# Values that change on every save without changing what the page shows.
_PDF_VOLATILE = (
    re.compile(rb"/CreationDate\s*\(D:[^)]*\)"),
    re.compile(rb"/ModDate\s*\(D:[^)]*\)"),
    re.compile(rb"/ID\s*\[\s*<[0-9A-Fa-f]*>\s*<[0-9A-Fa-f]*>\s*\]"),
)


def sha256(path: Path) -> str:
    """Full-content digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def masked_pdf_sha256(path: Path) -> str:
    """Digest of a PDF with its creation/modification dates and document id blanked."""
    data = Path(path).read_bytes()
    for pattern in _PDF_VOLATILE:
        data = pattern.sub(b"", data)
    return hashlib.sha256(data).hexdigest()


def render_pages(path: Path, scale: float = RENDER_SCALE) -> list[np.ndarray]:
    """Every page of a PDF as an RGB array."""
    import pypdfium2 as pdfium

    pages = []
    with pdfium.PdfDocument(str(path)) as document:
        for index in range(len(document)):
            page = document[index]
            pages.append(np.asarray(page.render(scale=scale).to_pil().convert("RGB")))
            page.close()
    return pages


def _pad(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.full((*shape, 3), 255, dtype=np.uint8)
    out[: image.shape[0], : image.shape[1]] = image
    return out


def diff_image(published: np.ndarray, rebuilt: np.ndarray):
    """A difference picture: the published page faded, ink only in the rebuild red, ink lost blue.

    Pixels that differ but are equally dark in both (a colour change) are shown in purple.
    """
    from PIL import Image

    shape = (max(published.shape[0], rebuilt.shape[0]), max(published.shape[1], rebuilt.shape[1]))
    a = _pad(published, shape).astype(np.int16)
    b = _pad(rebuilt, shape).astype(np.int16)
    gray = a.mean(axis=2)
    canvas = np.repeat((255 - (255 - gray) * 0.25)[..., None], 3, axis=2)
    changed = np.abs(a - b).max(axis=2) > 0
    darker = b.mean(axis=2) < gray  # the rebuild added ink here
    lighter = b.mean(axis=2) > gray  # the rebuild removed ink here
    canvas[changed & darker] = (214, 39, 40)
    canvas[changed & lighter] = (31, 119, 180)
    canvas[changed & ~darker & ~lighter] = (148, 103, 189)
    return Image.fromarray(canvas.astype(np.uint8))


def pdf_diff(published: Path, rebuilt: Path, diff_dir: Path | None = None, stem: str = "") -> dict:
    """Bytes, metadata-blind bytes and per-page pixels of two PDFs; diff PNGs for differing "
    "pages."""
    published, rebuilt = Path(published), Path(rebuilt)
    record: dict = {
        "published": str(published),
        "rebuilt": str(rebuilt),
        "published_sha256": sha256(published),
        "rebuilt_sha256": sha256(rebuilt),
    }
    record["byte_identical"] = record["published_sha256"] == record["rebuilt_sha256"]
    record["identical_except_metadata"] = masked_pdf_sha256(published) == masked_pdf_sha256(rebuilt)
    old, new = render_pages(published), render_pages(rebuilt)
    record["pages_published"], record["pages_rebuilt"] = len(old), len(new)
    pages = []
    for index in range(max(len(old), len(new))):
        entry: dict = {"page": index + 1}
        if index >= len(old) or index >= len(new):
            entry.update(status="missing in " + ("published" if index >= len(old) else "rebuild"))
            pages.append(entry)
            continue
        a, b = old[index], new[index]
        entry["size_published"] = list(a.shape[1::-1])
        entry["size_rebuilt"] = list(b.shape[1::-1])
        if a.shape == b.shape and np.array_equal(a, b):
            entry.update(status="identical", changed_pixels=0, changed_fraction=0.0)
            pages.append(entry)
            continue
        shape = (max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1]))
        delta = np.abs(_pad(a, shape).astype(np.int16) - _pad(b, shape).astype(np.int16)).max(
            axis=2
        )
        changed = delta > 0
        rows, cols = np.nonzero(changed)
        entry.update(
            status="differs",
            changed_pixels=int(changed.sum()),
            changed_fraction=round(float(changed.mean()), 6),
            max_abs_delta=int(delta.max()),
            mean_abs_delta=round(float(delta.mean()), 4),
            # Where the change is, in rendered pixels, so a reader knows where to look.
            changed_box=[int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())],
        )
        if diff_dir is not None:
            diff_dir.mkdir(parents=True, exist_ok=True)
            target = diff_dir / f"{stem or rebuilt.stem}_page{index + 1}_diff.png"
            diff_image(a, b).save(target, format="PNG", optimize=True)
            entry["diff_png"] = target.name
        pages.append(entry)
    record["pages"] = pages
    record["pixel_identical"] = len(old) == len(new) and all(
        p.get("status") == "identical" for p in pages
    )
    record["verdict"] = (
        "identical"
        if record["byte_identical"]
        else "identical except metadata"
        if record["identical_except_metadata"]
        else "pixel-identical"
        if record["pixel_identical"]
        else "differs"
    )
    return record


def tiff_diff(published: Path, rebuilt: Path) -> dict:
    """Bytes and decoded pixels of two raster images (the graphical abstract's TIFF)."""
    from PIL import Image

    record = {
        "published_sha256": sha256(published),
        "rebuilt_sha256": sha256(rebuilt),
    }
    record["byte_identical"] = record["published_sha256"] == record["rebuilt_sha256"]
    with Image.open(published) as a, Image.open(rebuilt) as b:
        x, y = np.asarray(a), np.asarray(b)
    record["pixel_identical"] = x.shape == y.shape and np.array_equal(x, y)
    if not record["pixel_identical"] and x.shape == y.shape:
        delta = np.abs(x.astype(np.int32) - y.astype(np.int32))
        record["changed_fraction"] = round(float((delta > 0).mean()), 6)
        record["max_abs_delta"] = int(delta.max())
    record["verdict"] = (
        "identical"
        if record["byte_identical"]
        else "pixel-identical"
        if record["pixel_identical"]
        else "differs"
    )
    return record


def table_diff(old, new, max_rows: int = 20) -> dict:
    """Cell-wise comparison of two data frames read from the same table.

    Rows are compared by position: the tables the figures read are written in a
    fixed sort order, so a shifted row is itself a change worth seeing.
    """
    import pandas as pd

    record: dict = {
        "rows_published": len(old),
        "rows_rebuilt": len(new),
        "columns_added": [c for c in new.columns if c not in old.columns],
        "columns_removed": [c for c in old.columns if c not in new.columns],
    }
    shared = [c for c in old.columns if c in new.columns]
    n = min(len(old), len(new))
    a = old[shared].iloc[:n].reset_index(drop=True)
    b = new[shared].iloc[:n].reset_index(drop=True)
    changed = pd.DataFrame(False, index=a.index, columns=shared)
    columns = {}
    for column in shared:
        x, y = a[column], b[column]
        both_na = x.isna() & y.isna()
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xf, yf = x.astype(float), y.astype(float)
            differs = ~both_na & ~np.isclose(xf, yf, rtol=0, atol=0, equal_nan=True)
            if differs.any():
                gap = (xf - yf).abs()[differs]
                columns[column] = {
                    "cells_changed": int(differs.sum()),
                    "max_abs_delta": float(gap.max()),
                    "mean_abs_delta": float(gap.mean()),
                }
        else:
            differs = ~both_na & (x.astype(str) != y.astype(str))
            if differs.any():
                columns[column] = {"cells_changed": int(differs.sum())}
        changed[column] = differs
    rows = changed.any(axis=1)
    record["rows_changed"] = int(rows.sum()) + abs(len(old) - len(new))
    record["cells_changed"] = int(changed.values.sum())
    record["columns_changed"] = columns
    examples = []
    for index in list(rows[rows].index[:max_rows]):
        cells = {
            column: {
                "published": _plain(a.at[index, column]),
                "rebuilt": _plain(b.at[index, column]),
            }
            for column in shared
            if changed.at[index, column]
        }
        examples.append({"row": int(index) + 1, "cells": cells})
    record["example_rows"] = examples
    record["identical"] = (
        record["rows_changed"] == 0
        and not record["columns_added"]
        and not record["columns_removed"]
    )
    return record


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    return value if isinstance(value, (int, float, str, bool)) or value is None else str(value)


def csv_diff(published: Path, rebuilt: Path, max_rows: int = 20) -> dict:
    """Cell-wise comparison of two CSV files (gzip allowed)."""
    import pandas as pd

    return table_diff(
        pd.read_csv(published, low_memory=False), pd.read_csv(rebuilt, low_memory=False), max_rows
    )


def workbook_diff(published: Path, rebuilt: Path, max_rows: int = 20) -> dict:
    """Cell-wise comparison of every sheet of two Excel workbooks."""
    import pandas as pd

    old = pd.read_excel(published, sheet_name=None)
    new = pd.read_excel(rebuilt, sheet_name=None)
    sheets = {}
    for name in sorted(set(old) | set(new)):
        if name not in old or name not in new:
            sheets[name] = {
                "identical": False,
                "missing_in": "published" if name not in old else "rebuild",
            }
        else:
            sheets[name] = table_diff(old[name], new[name], max_rows)
    return {"sheets": sheets, "identical": all(s["identical"] for s in sheets.values())}
