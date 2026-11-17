"""The Cell Reports Methods spec, asserted.

These are the checks that stop the submission requirements drifting: the style
file and the constants module must agree, every palette must satisfy the
red-and-green rule, and nothing may quietly fall below a stroke or type minimum.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from bfs_figures.settings import colors
from bfs_figures.settings import figures as spec

PALETTES = {
    "MODEL_COLORS": colors.MODEL_COLORS,
    "CONDITION_COLORS": colors.CONDITION_COLORS,
    "STAGE_COLORS": colors.STAGE_COLORS,
    "POWER_COLORS": colors.POWER_COLORS,
    "CHANNEL_COLORS": colors.CHANNEL_COLORS,
    "CNR_ZONE_COLORS": colors.CNR_ZONE_COLORS,
}


@pytest.fixture(scope="module")
def style_rcparams() -> dict:
    """The rcParams the style file actually produces."""
    with plt.style.context("bfs_figures.figure"):
        return dict(matplotlib.rcParams)


# -- Colour ----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PALETTES))
def test_palette_never_pairs_red_with_green(name: str) -> None:
    colors.assert_crm_safe(PALETTES[name], name)


def test_rule_catches_the_palette_it_replaced() -> None:
    """The old build_full_manuscript_figures palette must still be rejected.

    A validator that passes everything is worse than no validator, so this pins
    the exact pairing that motivated the check.
    """
    with pytest.raises(ValueError, match="red and green"):
        colors.assert_crm_safe({"green": "#2A9D55", "red": "#C83E4D"}, "old palette")


def test_hue_classifier_distinguishes_neighbouring_hues() -> None:
    assert colors.is_red("#C0392B")
    assert not colors.is_red("#E69F00"), "amber is not red"
    assert colors.is_green("#2A9D55")
    assert not colors.is_green("#0E7C7B"), "teal is not green"


def test_prop_cycle_is_crm_safe(style_rcparams: dict) -> None:
    cycle = [c for c in style_rcparams["axes.prop_cycle"].by_key()["color"]]
    colors.assert_crm_safe(cycle, "axes.prop_cycle")


# -- Typography and strokes -------------------------------------------------


def test_style_font_size_matches_the_spec(style_rcparams: dict) -> None:
    assert style_rcparams["font.size"] == spec.FONTSIZE_BASE


def test_style_uses_the_documented_font_stack(style_rcparams: dict) -> None:
    stack = style_rcparams["font.sans-serif"]
    assert stack[: len(spec.FONT_STACK)] == list(spec.FONT_STACK)
    assert stack[0] == spec.FONT_FAMILY
    assert spec.FONT_FAMILY_FALLBACK in stack


def test_strokes_are_never_below_the_minimum(style_rcparams: dict) -> None:
    for key in (
        "axes.linewidth",
        "lines.linewidth",
        "grid.linewidth",
        "xtick.major.width",
        "ytick.major.width",
    ):
        assert style_rcparams[key] >= spec.LINEWIDTH_MIN_PT, key


def test_line_widths_stay_within_the_permitted_range(style_rcparams: dict) -> None:
    assert spec.LINEWIDTH_MIN_PT <= style_rcparams["lines.linewidth"] <= spec.LINEWIDTH_MAX_PT


def test_fonts_are_embedded_as_truetype(style_rcparams: dict) -> None:
    """fonttype 42 keeps text selectable and editable in Illustrator."""
    assert style_rcparams["pdf.fonttype"] == spec.PDF_FONT_TYPE
    assert style_rcparams["ps.fonttype"] == spec.PDF_FONT_TYPE
    assert style_rcparams["svg.fonttype"] == spec.SVG_FONT_TYPE


# -- Resolution and geometry ------------------------------------------------


def test_save_dpi_meets_the_colour_minimum(style_rcparams: dict) -> None:
    assert style_rcparams["savefig.dpi"] >= spec.DPI_COLOR
    assert style_rcparams["figure.dpi"] >= spec.DPI_COLOR


@pytest.mark.parametrize(
    ("width", "expected_mm"),
    [("single", 85.0), ("wide", 114.0), ("full", 174.0)],
)
def test_column_widths(width: str, expected_mm: float) -> None:
    inches, _ = spec.figure_size(width, 50.0)
    assert inches == pytest.approx(expected_mm / spec.MM_PER_INCH)


def test_figure_size_refuses_to_overflow_a_page() -> None:
    with pytest.raises(ValueError, match="single-page limit"):
        spec.figure_size("full", 400.0)


# -- Display-item budget ----------------------------------------------------


def test_display_item_budget_matches_the_journal() -> None:
    assert spec.MAX_DISPLAY_ITEMS == 7
    assert spec.MAX_WORDS_ARTICLE == 7000
    assert spec.MAX_SUPP_FIGURES == 2 * spec.MAX_DISPLAY_ITEMS == 14


def test_graphical_abstract_is_an_exact_square() -> None:
    """CRM requires it, and requires it square at 1200 px."""
    assert spec.GRAPHICAL_ABSTRACT_PX == (1200, 1200)
    assert spec.GRAPHICAL_ABSTRACT_DPI == 300
