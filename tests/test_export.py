"""Every figure must leave the build as a submittable, editable vector file."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from pypdf import PdfReader

from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import (
    PT_PER_MM,
    FigurePanel,
    build_figure_from_panels,
    save_panel,
)
from bfs_figures.settings.style import ACCEPTABLE_FAMILIES, use_crm_style

PAGE_HEIGHT_MM = 40.0


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    """A two-panel figure exported in every format."""
    out = tmp_path_factory.mktemp("figure")
    use_crm_style()
    paths = []
    for name in ("panel_a", "panel_b"):
        fig, ax = plt.subplots(figsize=(spec.mm_to_in(80.0), spec.mm_to_in(32.0)))
        ax.plot([0.5, 0.7, 0.9], [0.81, 0.72, 0.35])
        ax.set_xlabel("IoU threshold")
        ax.set_ylabel("AP")
        paths.append(save_panel(fig, out, name))
        plt.close(fig)
    return build_figure_from_panels(
        [FigurePanel("A", paths[0], 3.0, 3.0), FigurePanel("B", paths[1], 90.0, 3.0)],
        out / "figure_test",
        width="full",
        height_mm=PAGE_HEIGHT_MM,
    )


def test_every_requested_format_is_written(built: dict) -> None:
    assert set(built) == {"svg", "pdf", "ai"}
    for path in built.values():
        assert path.exists() and path.stat().st_size > 0


def test_illustrator_file_is_the_pdf(built: dict) -> None:
    """A PDF-compatible .ai, which is what Illustrator itself writes by default."""
    assert built["ai"].read_bytes() == built["pdf"].read_bytes()
    assert built["ai"].read_bytes()[:5] == b"%PDF-"


def test_page_is_exactly_the_requested_crm_size(built: dict) -> None:
    box = PdfReader(built["pdf"]).pages[0].mediabox
    assert float(box.width) == pytest.approx(spec.COLUMN_FULL_MM * PT_PER_MM, abs=0.5)
    assert float(box.height) == pytest.approx(PAGE_HEIGHT_MM * PT_PER_MM, abs=0.5)


def test_text_survives_as_text(built: dict) -> None:
    """Outlined text would extract as nothing and be uneditable in Illustrator."""
    extracted = PdfReader(built["pdf"]).pages[0].extract_text()
    assert "IoU threshold" in extracted
    assert "AP" in extracted


def test_panel_letters_reach_the_page(built: dict) -> None:
    extracted = PdfReader(built["pdf"]).pages[0].extract_text()
    assert "A" in extracted and "B" in extracted


def _page_fonts(pdf) -> dict:
    resources = PdfReader(pdf).pages[0]["/Resources"].get_object()
    return resources["/Font"].get_object()


def test_all_fonts_are_embedded(built: dict) -> None:
    """CRM requires embedded fonts; a missing face reflows the figure silently."""
    fonts = _page_fonts(built["pdf"])
    assert fonts, "no fonts on the page at all"
    for ref in fonts.values():
        font = ref.get_object()
        descriptors = []
        if "/FontDescriptor" in font:
            descriptors.append(font["/FontDescriptor"].get_object())
        for descendant in font.get("/DescendantFonts", []) or []:
            child = descendant.get_object()
            if "/FontDescriptor" in child:
                descriptors.append(child["/FontDescriptor"].get_object())
        embedded = any(
            key in d for d in descriptors for key in ("/FontFile", "/FontFile2", "/FontFile3")
        )
        assert embedded, f"{font.get('/BaseFont')} is not embedded"


def test_typeface_is_one_the_journal_accepts(built: dict) -> None:
    """Guards the silent DejaVu fallback that a bare plt.style.use produces."""
    names = {
        str(ref.get_object()["/BaseFont"]).split("+")[-1]
        for ref in _page_fonts(built["pdf"]).values()
    }
    normalised = {n.replace("MT", "").replace("-Bold", "").replace("-Italic", "") for n in names}
    assert normalised, "no font names on the page"
    for name in normalised:
        assert any(
            family.replace(" ", "") in name or name in family.replace(" ", "")
            for family in ACCEPTABLE_FAMILIES
        ), f"{name} is not an accepted typeface"


def test_panel_and_letter_pdfs_carry_no_build_date(built: dict, tmp_path) -> None:
    """A creation timestamp would make every rebuild of an unchanged panel differ."""
    from bfs_figures.settings.panels import _letter_overlay

    folder = built["pdf"].parent
    letters = _letter_overlay(
        [FigurePanel("A", folder / "panel_a.svg", 3.0, 3.0)], 200, 100, tmp_path
    )
    for path in (folder / "panel_a.pdf", folder / "panel_b.pdf", letters):
        assert b"/CreationDate" not in path.read_bytes(), path.name


def test_a_panel_missing_its_pdf_fails_loudly(built: dict, tmp_path) -> None:
    """Silent omission of a panel from the PDF would be far worse than an error."""
    # Copy a panel-sized SVG, not the assembled page, so this exercises the
    # missing-sibling error rather than tripping the geometry check first.
    orphan = tmp_path / "lonely.svg"
    orphan.write_text((built["svg"].parent / "panel_a.svg").read_text())
    with pytest.raises(FileNotFoundError, match="save_panel"):
        build_figure_from_panels(
            [FigurePanel("A", orphan, 3.0, 3.0)],
            tmp_path / "broken",
            width="full",
            height_mm=PAGE_HEIGHT_MM,
        )
