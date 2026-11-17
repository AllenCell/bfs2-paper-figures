"""Check every built figure for text that collides with other text or with graphics.

Written after several rounds of shipping figures whose legends sat on top of
bars, or whose titles ran past the page edge. Eyeballing a page catches the
collision you happen to look at; this catches all of them, on the PDF that
actually ships.

Two checks, because the failure has two shapes:

* **text on text** -- two runs whose bounding boxes overlap. Always a defect.
* **text on graphics** -- a run whose *modal* background pixel is not paper
  white, meaning it was drawn over a bar, a line or an image. The modal pixel
  rather than the mean is what distinguishes coloured text on white, which is
  fine, from white text on a coloured bar, which may be deliberate, from a
  legend dropped on top of the data, which is not. This one needs a human to
  confirm, so it reports rather than fails.

#testing

## Example usage

```bash
bfs-figures check-figure-layout
```
"""

from __future__ import annotations

from pathlib import Path

from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import repo_root

TEXT_OVERLAP_FRACTION = 0.18
"""Fraction of the smaller box that must be covered before it counts."""

GRAPHIC_BACKGROUND_MIN = 232
"""Any modal background channel below this is not paper."""

RENDER_SCALE = 4.0


def _text_runs(page) -> list[tuple[float, float, float, float, str]]:
    text_page = page.get_textpage()
    runs = []
    for index in range(text_page.count_rects()):
        left, bottom, right, top = text_page.get_rect(index)
        content = text_page.get_text_bounded(left=left, bottom=bottom, right=right, top=top).strip()
        if content:
            runs.append((left, bottom, right, top, content))
    return runs


def _overlap_fraction(a, b, pad: float = 0.4) -> float:
    ax0, ay0, ax1, ay1 = a[:4]
    bx0, by0, bx1, by1 = b[:4]
    width = min(ax1, bx1) - max(ax0, bx0) - pad
    height = min(ay1, by1) - max(ay0, by0) - pad
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0))
    return (width * height) / smaller if smaller else 0.0


PAINT_OPERATORS = frozenset({"S", "s", "f", "F", "f*", "B", "B*", "b", "b*"})

LEGEND_HANDLE_MAX_PT = 26.0
"""Longest dimension a mark may have and still be treated as a legend handle."""

TEXT_OVER_PATH_COVERAGE = 0.35
"""How much of a label may sit over drawn geometry before it counts as covered."""


def _multiply(a, b):
    return (
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    )


def _transform(matrix, x, y):
    return (matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5])


def painted_paths(page, reader, ctm=(1, 0, 0, 1, 0, 0), depth: int = 0) -> list[tuple]:
    """Bounding boxes of every painted vector path on a page, in page coordinates.

    Walks the content stream, tracking the transformation matrix through q/Q and
    cm, and recurses into form XObjects, which is where a panel's contents live
    once pages are assembled from separate panel PDFs.

    This exists because colour cannot answer the question. A label drawn in the
    same colour as the curve it covers is invisible to any pixel test, and that
    is exactly the case that reached the graphical abstract.
    """
    from pypdf.generic import ContentStream

    boxes: list[tuple] = []
    try:
        stream = ContentStream(page.get_contents(), reader)
    except Exception:
        return boxes

    stack: list[tuple] = []
    current = ctm
    subpaths: list[list[tuple[float, float]]] = []

    def emit() -> None:
        # One box per subpath. A bar chart is drawn as many subpaths painted by a
        # single operator, so a shared box would span the whole plot and mark
        # every nearby label as covered.
        for points in subpaths:
            if len(points) < 2:
                continue
            xs = [q[0] for q in points]
            ys = [q[1] for q in points]
            axis_aligned = (max(xs) - min(xs) < 0.6) or (max(ys) - min(ys) < 0.6)
            if len(points) == 2 and axis_aligned:
                # A straight two-point segment is a gridline, a spine, a tick or
                # a reference line. Text over those is normal.
                continue
            boxes.append((min(xs), min(ys), max(xs), max(ys), len(points)))
        subpaths.clear()

    for operands, operator in stream.operations:
        name = operator.decode() if isinstance(operator, bytes) else str(operator)
        try:
            if name == "q":
                stack.append(current)
            elif name == "Q":
                current = stack.pop() if stack else ctm
            elif name == "cm":
                current = _multiply(tuple(float(v) for v in operands), current)
            elif name == "m":
                subpaths.append([_transform(current, float(operands[0]), float(operands[1]))])
            elif name == "l":
                if not subpaths:
                    subpaths.append([])
                subpaths[-1].append(_transform(current, float(operands[0]), float(operands[1])))
            elif name == "c":
                if not subpaths:
                    subpaths.append([])
                for i in (0, 2, 4):
                    subpaths[-1].append(
                        _transform(current, float(operands[i]), float(operands[i + 1]))
                    )
            elif name == "re":
                x, y, w, h = (float(v) for v in operands[:4])
                subpaths.append(
                    [
                        _transform(current, px, py)
                        for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
                    ]
                )
            elif name in PAINT_OPERATORS:
                emit()
            elif name == "n":
                subpaths.clear()
            elif name == "Do" and depth < 3:
                xobject = page["/Resources"]["/XObject"][operands[0]].get_object()
                if xobject.get("/Subtype") == "/Form":
                    matrix = tuple(float(v) for v in xobject.get("/Matrix", [1, 0, 0, 1, 0, 0]))
                    boxes += painted_paths(xobject, reader, _multiply(matrix, current), depth + 1)
        except Exception:
            subpaths.clear()
    return boxes


def text_over_paths(path: Path, runs, page_index=0) -> list[str]:
    """Report labels sitting on top of plotted geometry.

    Paths spanning most of the page are panel backgrounds and axis frames rather
    than data, so they are excluded; text over a frame is normal, text over a
    curve is not.
    """
    from pypdf import PdfReader

    reader = PdfReader(path)
    page = reader.pages[page_index]
    width = float(page.mediabox.width)
    height = float(page.mediabox.height)

    page_area = width * height
    marks = []
    for x0, y0, x1, y1, count in painted_paths(page, reader):
        # A bar on a log axis starts at zero, which the renderer clips to a
        # coordinate far off the page. Its true extent is unknowable from the
        # content stream, and clamping it to the page edge would make it span
        # everything to its left, so such a path is skipped rather than guessed.
        if x0 < -width or y0 < -height or x1 > 2 * width or y1 > 2 * height:
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        area = (x1 - x0) * (y1 - y0)
        # A large filled rectangle is an axes background or a panel frame, not a
        # data mark. Text inside an axes necessarily sits on its background.
        if count <= 5 and area > 0.12 * page_area:
            continue
        if (x1 - x0) >= 0.75 * width and (y1 - y0) >= 0.75 * height:
            continue
        # A legend draws a short line sample beside each label, and a label
        # sitting next to its own sample is correct typography rather than a
        # defect. Data marks span a plot; legend handles are a few points long.
        if max(x1 - x0, y1 - y0) < LEGEND_HANDLE_MAX_PT:
            continue
        marks.append((x0, y0, x1, y1, count))

    reported = []
    for left, bottom, right, top, content in runs:
        area = max((right - left) * (top - bottom), 1e-6)
        covered = 0.0
        for x0, y0, x1, y1, _ in marks:
            overlap_x = min(right, x1) - max(left, x0)
            overlap_y = min(top, y1) - max(bottom, y0)
            if overlap_x > 0 and overlap_y > 0:
                covered = max(covered, overlap_x * overlap_y / area)
        if covered > TEXT_OVER_PATH_COVERAGE and len(content.strip()) > 1:
            reported.append(f"{covered:.0%} of {content.strip()[:44]!r} sits on plotted geometry")
    return reported


def undersized_text(path: Path, page_index: int | None = None) -> list[str]:
    """Report font sizes after composing page, form and text placement."""
    from bfs_figures.library.pdf_text import text_sizes

    smallest: dict[float, str] = {}
    for size, text in text_sizes(path, page_index):
        if size < spec.FONTSIZE_MIN - 0.05:
            key = round(size, 2)
            smallest[key] = (smallest.get(key, "") + text)[:40]
    return [
        f"{size:.2f} pt (floor {spec.FONTSIZE_MIN:.0f}): {text!r}"
        for size, text in sorted(smallest.items())
    ]


def check_page_width(path: Path, page) -> str | None:
    """Report a page that is not one of the journal's column widths."""
    mm = page.get_width() / (72 / spec.MM_PER_INCH)
    if any(abs(mm - w) < 0.6 for w in spec.COLUMN_WIDTHS_MM.values()):
        return None
    # The graphical abstract is specified in pixels, not columns, so it is
    # exempt from the column rule and checked by its own workflow.
    if "graphical" in path.stem:
        return None
    # The explicitly enlarged, unnumbered review companions retains
    # native-sized orthogonal tiles. Main numbered figures keep journal widths.
    if (
        path.stem
        in {
            "figure_3_montage",
            "figure_4_montage",
            "figure_4_ef_companion",
            "F2-L-S21_harmonization",
            "F2-H-S24_harmonization",
            "F3-L-S00_harmonization",
            "F3-H-S00_harmonization",
            "nuclear_harmonization_review",
        }
        and abs(mm - 254) < 0.6
    ):
        return None
    return f"page is {mm:.1f} mm wide; the journal takes 85, 114 or 174"


def _check_page(path: Path, page_index=0) -> tuple[list[str], list[str]]:
    """Return (failures, text-on-graphic warnings) for one page."""
    import numpy as np
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(path)
    page = document[page_index]
    runs = _text_runs(page)

    collisions = []
    if width_problem := check_page_width(path, page):
        collisions.append(width_problem)
    collisions.extend(f"text below the size floor: {u}" for u in undersized_text(path, page_index))

    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            fraction = _overlap_fraction(runs[i], runs[j])
            if fraction > TEXT_OVERLAP_FRACTION:
                collisions.append(
                    f"{fraction:.0%} overlap: {runs[i][4][:40]!r} vs {runs[j][4][:40]!r}"
                )

    image = np.asarray(page.render(scale=RENDER_SCALE).to_pil().convert("RGB"))
    height_px, width_px = image.shape[:2]
    page_height = page.get_height()

    on_graphics = []
    for left, bottom, right, top, content in runs:
        if len(content) < 2:
            continue
        x0, x1 = max(int(left * RENDER_SCALE), 0), min(int(right * RENDER_SCALE), width_px)
        y0 = max(int((page_height - top) * RENDER_SCALE), 0)
        y1 = min(int((page_height - bottom) * RENDER_SCALE), height_px)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        patch = image[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
        packed = (patch[:, 0] << 16) | (patch[:, 1] << 8) | patch[:, 2]
        values, counts = np.unique(packed, return_counts=True)
        modal = int(values[counts.argmax()])
        rgb = ((modal >> 16) & 255, (modal >> 8) & 255, modal & 255)
        if min(rgb) < GRAPHIC_BACKGROUND_MIN:
            on_graphics.append(f"{content[:40]!r} drawn on rgb{rgb}")
    # Text over plotted geometry is reported rather than failed. A legend
    # placed inside axes legitimately sits over its own backing and often over
    # sparse curve regions, so this surfaces candidates for a human to judge; the
    # cases worth acting on are the ones at or near full coverage.
    on_graphics.extend(text_over_paths(path, runs, page_index))
    page.close()
    document.close()
    return collisions, on_graphics


def check_pdf(path: Path) -> tuple[list[str], list[str]]:
    """Check every page, including supplementary continuation pages."""
    from pypdf import PdfReader

    count = len(PdfReader(path).pages)
    failures, notes = [], []
    for index in range(count):
        bad, warn = _check_page(path, index)
        prefix = f"Page {index + 1}: " if count > 1 else ""
        failures.extend(prefix + item for item in bad)
        notes.extend(prefix + item for item in warn)
    return failures, notes


def main(include_panels: list[str] | None = None) -> str:
    """Check every PDF under the newest results directory."""
    if include_panels:
        raise ValueError("check-figure-layout takes no arguments; every figure is checked")
    results = repo_root() / "results"
    dated = sorted((p for p in results.glob("2*") if p.is_dir()), reverse=True)
    if not dated:
        raise SystemExit("no build to check; run `bfs-figures run-all-main-figures` first")

    # Check assembled pages, not panels such as the shared caption PDF.
    pdfs = sorted(p for p in dated[0].glob("*/*.pdf") if p.stem == p.parent.name)
    total_collisions = 0
    lines = []
    for pdf in pdfs:
        collisions, on_graphics = check_pdf(pdf)
        total_collisions += len(collisions)
        if collisions:
            lines.append(f"\nFAIL {pdf.parent.name}, {len(collisions)} text collision(s)")
            lines += [f"    {c}" for c in collisions[:6]]
        elif on_graphics:
            lines.append(f"note {pdf.parent.name}, {len(on_graphics)} text-on-graphic (review)")
            lines += [f"    {g}" for g in on_graphics[:3]]
        else:
            lines.append(f"OK   {pdf.parent.name}")

    verdict = (
        f"{len(pdfs)} figures checked, {total_collisions} problem(s)"
        if total_collisions
        else f"{len(pdfs)} figures checked, no text collisions"
    )
    report = "\n".join(lines) + f"\n\n{verdict}"
    if total_collisions:
        raise SystemExit(report)
    return report


if __name__ == "__main__":
    print(main())
