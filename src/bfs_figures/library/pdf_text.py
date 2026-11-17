"""Measure PDF text sizes after page, form and text-matrix placement."""

from math import hypot
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import ContentStream, DictionaryObject

IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _multiply(a, b):
    """Compose PDF row-vector affine transforms in execution order."""
    return (
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    )


def text_sizes(path: Path, page_index: int | None = None) -> list[tuple[float, str]]:
    """Return rendered em heights in points for text painted on every page, or on
    ``page_index`` alone.

    Font size is multiplied by the transformed text y axis, not a glyph box.
    q/Q preserve graphics state; form calls inherit it without leaking changes
    back to their caller. Text positioning only changes translation, except Tm.
    """
    reader = PdfReader(path)
    found = []

    def walk(stream, resources, ctm, font_size=0.0, depth=0):
        if depth > 32:
            raise ValueError("PDF form nesting exceeds 32 levels; cannot verify text sizes")
        stack = []
        tm = IDENTITY
        for operands, op in ContentStream(stream, reader).operations:
            if op == b"q":
                stack.append((ctm, font_size))
            elif op == b"Q":
                ctm, font_size = stack.pop()
            elif op == b"cm":
                ctm = _multiply(tuple(float(v) for v in operands), ctm)
            elif op == b"BT":
                tm = IDENTITY
            elif op == b"Tm":
                tm = tuple(float(v) for v in operands)
            elif op == b"Tf":
                font_size = float(operands[1])
            elif op == b"gs":
                states = resources.get("/ExtGState", DictionaryObject()).get_object()
                state = states.get(operands[0])
                if state is not None:
                    font = state.get_object().get("/Font")
                    if font is not None:
                        font_size = float(font[1])
            elif op == b"Do":
                xobjects = resources.get("/XObject", DictionaryObject()).get_object()
                ref = xobjects.get(operands[0])
                if ref is None:
                    raise ValueError(f"Missing PDF XObject {operands[0]}")
                form = ref.get_object()
                if form.get("/Subtype") == "/Form":
                    matrix = tuple(float(v) for v in form.get("/Matrix", IDENTITY))
                    walk(
                        form,
                        form.get("/Resources", resources).get_object(),
                        _multiply(matrix, ctm),
                        font_size,
                        depth + 1,
                    )
            elif op in {b"Tj", b"TJ", b"'", b'"'}:
                values = operands[0] if op == b"TJ" else [operands[-1]]
                text = "".join(
                    value.decode("latin-1") if isinstance(value, bytes) else value
                    for value in values
                    if isinstance(value, (str, bytes))
                )
                if text.strip():
                    placed = _multiply(tm, ctm)
                    found.append((abs(font_size) * hypot(placed[2], placed[3]), text))

    pages = reader.pages if page_index is None else [reader.pages[page_index]]
    for page in pages:
        unit = float(page.get("/UserUnit", 1))
        walk(page.get_contents(), page["/Resources"], (unit, 0, 0, unit, 0, 0))
    return found
