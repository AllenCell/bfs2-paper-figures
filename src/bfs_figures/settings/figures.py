"""Cell Reports Methods figure specification, encoded as constants.

Every value here traces to ``CRM_figure_specs_BFS.xlsx`` (compiled 2026-08-18 from
the Cell Press and Cell Reports Methods author pages). The spreadsheet's own
``Confidence`` column is preserved in the comments: rows it flags ``Medium`` were
taken from general Cell Press guidance covering "all other Cell Press journals"
rather than a CRM-specific page, and should be confirmed with the editorial
office before final artwork.

Nothing in this module should be overridden inside a figure module. If a figure
cannot be drawn within these limits, the figure is wrong, not the limit.
"""

from __future__ import annotations

from typing import Final, Literal

# --------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------
# Confidence: Medium - the three column widths were not stated on a CRM-specific
# page. Verify with the editorial office before submitting final artwork.

COLUMN_1_MM: Final = 85.0
"""Single-column figure width in millimetres."""

COLUMN_1_5_MM: Final = 114.0
"""One-and-a-half-column figure width in millimetres."""

COLUMN_FULL_MM: Final = 174.0
"""Full-page-width figure width in millimetres."""

ColumnWidth = Literal["single", "wide", "full"]

COLUMN_WIDTHS_MM: Final[dict[ColumnWidth, float]] = {
    "single": COLUMN_1_MM,
    "wide": COLUMN_1_5_MM,
    "full": COLUMN_FULL_MM,
}
"""Named column widths, for `figure_size(width="full", height_mm=...)`."""

MAX_PAGE_IN: Final = (8.5, 11.0)
"""Each figure must fit on a single 8.5 x 11 inch page, legend excluded."""

# Multi-page artwork and its page count; every other figure is one page. Publishing
# and the spec check both read this, so a new multi-page figure is declared once.
PAGE_COUNTS: Final[dict[str, int]] = {
    "supp_figure_2": 4,
    "supp_figure_3": 2,
    "supp_figure_4": 4,
    "supp_figure_5": 3,
    "supp_figure_8": 3,
    "supp_figure_11": 3,
    "supp_figure_12": 2,
    "membrane_perimeter_review": 3,
}

MM_PER_INCH: Final = 25.4


def mm_to_in(mm: float) -> float:
    """Convert millimetres to inches (matplotlib's figure-size unit)."""
    return mm / MM_PER_INCH


def figure_size(width: ColumnWidth, height_mm: float) -> tuple[float, float]:
    """Return a matplotlib ``figsize`` in inches for a named CRM column width.

    Raises if the requested height would push the figure off a single page.
    """
    height_in = mm_to_in(height_mm)
    if height_in > MAX_PAGE_IN[1]:
        raise ValueError(
            f"height {height_mm} mm ({height_in:.2f} in) exceeds the "
            f"{MAX_PAGE_IN[1]} in single-page limit"
        )
    return (mm_to_in(COLUMN_WIDTHS_MM[width]), height_in)


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------
# Minimums are "at the desired print size" - so always render at final width.
# Raster artwork placed inside a vector document must itself meet these.

DPI_COLOR: Final = 300
"""Minimum DPI for colour or grayscale artwork (micrographs, 3D renders)."""

DPI_BW: Final = 500
"""Minimum DPI for pure black-and-white artwork (binary mask panels)."""

DPI_LINE_ART: Final = 1000
"""Minimum DPI for line art. Prefer keeping line art vector over rasterising."""

FIGURE_SAVE_DPI: Final = DPI_COLOR
"""Default save DPI. Raise per-figure only when a panel is B/W or line art."""


# --------------------------------------------------------------------------
# Typography
# --------------------------------------------------------------------------

FONT_FAMILY: Final = "Avenir"
"""CRM's first choice."""

FONT_FAMILY_FALLBACK: Final = "Arial"
"""Used when Avenir is unavailable, which it is on this machine."""

FONT_STACK: Final = (FONT_FAMILY, FONT_FAMILY_FALLBACK, "Helvetica", "DejaVu Sans")
"""Resolution order handed to matplotlib's ``font.sans-serif``."""

FONTSIZE_BASE: Final = 7.0
"""Text should be approximately 7 pt at final print size.

Design at final width so labels land at 7 pt rather than being scaled down later.
"""

FONTSIZE_TICK: Final = 7.0
FONTSIZE_LEGEND: Final = 7.0
FONTSIZE_PANEL_LABEL: Final = 8.0
FONTSIZE_TITLE: Final = 7.5

FONTSIZE_MIN: Final = 7.0
"""Publication floor implementing the workbook's approximately 7 pt guidance.

Use a consistent 7 pt minimum rather than reducing secondary labels to fit.
Change the layout when text would overlap at this size.
"""

PANEL_LABEL_CASE: Final = "upper"
"""CRM uses capital letters (A, B, C) - not Nature-style lowercase."""

PDF_FONT_TYPE: Final = 42
"""TrueType, so text stays selectable and editable in Illustrator."""

SVG_FONT_TYPE: Final = "none"
"""Emit text as text, assuming the font is installed, rather than as paths."""


# --------------------------------------------------------------------------
# Lines and fills
# --------------------------------------------------------------------------

LINEWIDTH_MIN_PT: Final = 0.5
"""Never narrower than 0.5 pt."""

LINEWIDTH_MAX_PT: Final = 1.5
"""Stroke weights run 0.5-1.5 pt."""

LINEWIDTH_DEFAULT_PT: Final = 0.8
LINEWIDTH_AXIS_PT: Final = 0.5

GRAY_FILL_MIN: Final = 0.10
"""Gray fills no lighter than 10%."""

GRAY_FILL_MAX: Final = 0.80
"""Gray fills no darker than 80%."""

GRAY_FILL_MIN_SEPARATION: Final = 0.20
"""Gray fills must differ from each other by at least 20%."""


# --------------------------------------------------------------------------
# Colour
# --------------------------------------------------------------------------

COLOR_MODE: Final = "RGB"
"""Do not convert to CMYK."""

# Accessibility: red and green must not be used together. This is enforced in
# settings.colors, which is where the actual palette lives.


# --------------------------------------------------------------------------
# File formats
# --------------------------------------------------------------------------

INITIAL_SUBMISSION_FORMATS: Final = (".tif", ".pdf", ".jpg", ".eps")
"""TIFF or PDF preferred; JPEG or EPS accepted."""

INITIAL_SUBMISSION_MAX_MB: Final = 2.0
"""Keep individual files small (1-2 MB) for editors and reviewers."""

INITIAL_SUBMISSION_PDF_MAX_MB: Final = 3.0

FINAL_PRODUCTION_FORMATS: Final = (".tif", ".pdf", ".cdx")
FINAL_PRODUCTION_MAX_MB: Final = 20.0
"""No more than 20 MB per file at final production."""


# --------------------------------------------------------------------------
# Display-item budget
# --------------------------------------------------------------------------
# Tables count against the same allowance as figures.

MAX_DISPLAY_ITEMS: Final = 7
"""Article: no more than 7 figures and/or tables."""

MAX_WORDS_ARTICLE: Final = 7000
"""Under 7,000 words, excluding references and STAR Methods."""

MAX_WORDS_REPORT: Final = 4000

MAX_SUPP_FIGURES: Final = 2 * MAX_DISPLAY_ITEMS
"""Author-confirmed allowance: fourteen supplemental figures, tables counted separately."""

SUPP_TABLE_MAX_PAGES: Final = 3
"""Longer supplemental tables ship as separate Excel files."""


# --------------------------------------------------------------------------
# Graphical abstract - required for Cell Reports Methods, not optional
# --------------------------------------------------------------------------

GRAPHICAL_ABSTRACT_PX: Final = (1200, 1200)
"""Exact square, 1,200 x 1,200 pixels."""

GRAPHICAL_ABSTRACT_DPI: Final = 300
GRAPHICAL_ABSTRACT_FONTSIZE_RANGE: Final = (12.0, 16.0)
"""Much larger type than main figures; smaller will not be legible online."""

GRAPHICAL_ABSTRACT_FORMATS: Final = (".tif", ".pdf", ".jpg")
GRAPHICAL_ABSTRACT_SINGLE_PANEL: Final = True
"""One panel only - the whole pipeline has to read as one image."""


# --------------------------------------------------------------------------
# Microscopy panels
# --------------------------------------------------------------------------

SCALE_BAR_REQUIRED: Final = True
"""A scale bar - not a magnification value - is required on every micrograph.

State its length in the legend.
"""

SCALE_BAR_LINEWIDTH_PT: Final = 1.5
SCALE_BAR_COLOR: Final = "#FFFFFF"
