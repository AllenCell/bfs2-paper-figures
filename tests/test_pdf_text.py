"""Small PDFs exercise rendered size, independent of the plotting backend."""

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NameObject,
)

from bfs_figures.library.pdf_text import text_sizes
from bfs_figures.settings import figures as spec
from bfs_figures.workflows.testing.check_figure_layout import undersized_text


def make_pdf(path, content, forms=(), unit=1):
    """Write nested forms with real PDF resource dictionaries and text operators."""
    writer = PdfWriter()
    page = writer.add_blank_page(246.6, 200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    resources = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    for form_content, matrix in forms:
        form = DecodedStreamObject()
        form.set_data(form_content)
        form.update(
            {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Form"),
                NameObject("/BBox"): ArrayObject([FloatObject(v) for v in [0, 0, 200, 200]]),
                NameObject("/Matrix"): ArrayObject([FloatObject(v) for v in matrix]),
                NameObject("/Resources"): resources,
            }
        )
        resources = DictionaryObject(
            {
                NameObject("/XObject"): writer._add_object(
                    DictionaryObject({NameObject("/Panel"): writer._add_object(form)})
                )
            }
        )
    page[NameObject("/Resources")] = resources
    page[NameObject("/UserUnit")] = FloatObject(unit)
    stream = DecodedStreamObject()
    stream.set_data(content)
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


TEXT = b"BT /F1 6 Tf 1 0 0 1 20 20 Tm (Label) Tj ET"
IDENTITY = (1, 0, 0, 1, 0, 0)


@pytest.mark.parametrize(
    ("content", "forms", "expected"),
    [
        (TEXT, (), [6]),
        (b"q .5 0 0 .5 0 0 cm " + TEXT + b" Q " + TEXT, (), [3, 6]),
        (b"q .5 0 0 .5 0 0 cm /Panel Do Q", ((TEXT, IDENTITY),), [3]),
        (b"/Panel Do", ((TEXT, (0.5, 0, 0, 0.5, 0, 0)),), [3]),
        (b"/Panel Do", ((TEXT, IDENTITY), (b".5 0 0 .5 0 0 cm /Panel Do", IDENTITY)), [3]),
        (TEXT.replace(b"1 0 0 1 20 20 Tm", b".5 0 0 .5 20 20 Tm"), (), [3]),
        (b"0 1 -1 0 100 0 cm " + TEXT, (), [6]),
        (b"2 0 0 2 0 0 cm " + TEXT, (), [12]),
        (b"2 0 0 2 0 0 cm /Panel Do", ((TEXT, (0.5, 0, 0, 0.5, 0, 0)),), [6]),
        (TEXT.replace(b"(Label) Tj", b"[(La) 40 (bel)] TJ"), (), [6]),
    ],
)
def test_composed_rendered_font_sizes(tmp_path, content, forms, expected):
    path = tmp_path / "size.pdf"
    make_pdf(path, content, forms)
    assert [size for size, _ in text_sizes(path)] == pytest.approx(expected)
    assert bool(undersized_text(path)) == (min(expected) < spec.FONTSIZE_MIN)


def test_user_unit_converts_text_to_physical_points(tmp_path):
    path = tmp_path / "unit.pdf"
    make_pdf(path, TEXT.replace(b"6 Tf", b"3 Tf"), unit=2)
    assert text_sizes(path) == [(6, "Label")]
    assert bool(undersized_text(path)) == (spec.FONTSIZE_MIN > 6)


def test_text_sizes_are_scoped_to_the_requested_page(tmp_path):
    writer = PdfWriter()
    for index, size in enumerate((b"10", b"3")):
        page = tmp_path / f"page{index}.pdf"
        make_pdf(page, TEXT.replace(b"6 Tf", size + b" Tf"))
        writer.append(page)
    path = tmp_path / "two_pages.pdf"
    writer.write(path)
    assert [size for size, _ in text_sizes(path)] == pytest.approx([10, 3])
    assert [size for size, _ in text_sizes(path, 1)] == pytest.approx([3])
    assert not undersized_text(path, 0)
    assert undersized_text(path, 1)
