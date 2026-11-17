"""Failures hidden by correct defaults must be caught in the final artwork."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter, Transformation

from bfs_figures.library.pdf_spec import check_pdf_spec
from bfs_figures.settings.export import prepare_figure
from bfs_figures.settings.style import use_crm_style


@pytest.fixture
def artwork(tmp_path):
    use_crm_style()
    fig = plt.figure(figsize=(174 / 25.4, 80 / 25.4))
    ax = fig.add_axes([0.15, 0.2, 0.7, 0.6])
    ax.plot([0, 1], [0, 1], lw=0.5)
    ax.set_axis_off()
    fig.text(0.3, 0.9, "CRM validation", fontsize=7)
    path = tmp_path / "figure.pdf"
    yield fig, ax, path
    plt.close(fig)


def test_detects_artist_overrides_not_just_defaults(artwork):
    fig, ax, path = artwork
    ax.plot([0, 1], [1, 0], lw=0.18)
    fig.text(0.3, 0.05, "Small annotation", fontsize=6)
    fig.savefig(path)
    errors = check_pdf_spec(path)["errors"]
    assert any("strokes" in e for e in errors)
    assert any("Smallest text" in e for e in errors)
    prepare_figure(fig)
    fig.savefig(path)
    assert not check_pdf_spec(path)["errors"]


def test_detects_font_and_stroke_reduction_during_assembly(artwork, tmp_path):
    fig, _, path = artwork
    fig.savefig(path)
    writer = PdfWriter()
    page = writer.add_blank_page(width=174 / 25.4 * 72, height=80 / 25.4 * 72)
    page.merge_transformed_page(PdfReader(path).pages[0], Transformation().scale(0.5))
    merged = tmp_path / "merged.pdf"
    writer.write(merged)
    errors = check_pdf_spec(merged)["errors"]
    assert any("3.50 pt" in e for e in errors)
    assert any("0.25" in e for e in errors)


def test_checks_embedded_raster_at_placed_size(artwork):
    fig, ax, path = artwork
    ax.imshow(np.arange(100).reshape(10, 10), cmap="gray")
    fig.savefig(path, dpi=72)
    assert any("Embedded image" in e for e in check_pdf_spec(path)["errors"])


def test_review_width_exception_is_explicit(artwork):
    fig, _, path = artwork
    fig.set_size_inches(10, 3)
    fig.savefig(path)
    assert any("exceeds" in e for e in check_pdf_spec(path)["errors"])
    assert not check_pdf_spec(path, profile="review")["errors"]


def test_abstract_has_separate_type_and_geometry_rules(artwork):
    fig, _, path = artwork
    fig.savefig(path)
    errors = check_pdf_spec(path, graphical_abstract=True)["errors"]
    assert any("square" in e for e in errors)
    assert any("12 pt" in e for e in errors)


def test_file_size_limit_distinguishes_review_and_production(artwork):
    fig, _, path = artwork
    fig.savefig(path)
    with path.open("ab") as f:
        f.write(b"\n%" + b"padding " * 400_000)
    assert any("limit" in e for e in check_pdf_spec(path)["errors"])
    assert not check_pdf_spec(path, profile="production")["errors"]


def test_graphical_abstract_tiff_requires_rgb_size_and_density(tmp_path):
    from PIL import Image

    from bfs_figures.library.pdf_spec import require_abstract_tiff

    path = tmp_path / "abstract.tif"
    Image.new("RGBA", (1200, 1200)).save(path, dpi=(300, 300))
    with pytest.raises(ValueError, match="RGB"):
        require_abstract_tiff(path)
    Image.new("RGB", (1200, 1200)).save(path)
    with pytest.raises(ValueError, match="300 dpi"):
        require_abstract_tiff(path)
    Image.new("RGB", (1200, 1200)).save(path, dpi=(300, 300))
    assert require_abstract_tiff(path)["pixels"] == (1200, 1200)


def test_two_page_supplement_keeps_per_page_artwork_checks(artwork, tmp_path):
    fig, _, path = artwork
    fig.savefig(path)
    writer = PdfWriter()
    writer.append(path)
    writer.append(path)
    combined = tmp_path / "two_pages.pdf"
    writer.write(combined)
    assert any("exactly 1" in e for e in check_pdf_spec(combined)["errors"])
    assert not check_pdf_spec(combined, expected_pages=2)["errors"]
    fig.text(0.2, 0.2, "Too small on the second page", fontsize=5)
    fig.savefig(path)
    writer = PdfWriter()
    writer.add_page(PdfReader(combined).pages[0])
    writer.append(path)
    writer.write(combined)
    assert any("Smallest text" in e for e in check_pdf_spec(combined, expected_pages=2)["errors"])
