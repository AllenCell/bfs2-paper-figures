"""The one drawn element of Supplementary Figure S12: the title line above each screenshot.

Every pixel of the panels themselves comes from BFS2's Data Viewer
(``library/data_viewer_screenshots.py``). A panel's letter is set by the page assembler;
the title beside it names the part of the viewer the crop shows and is drawn here, so it
is the same embedded type as the letter and is never painted over a screenshot.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from bfs_figures.library.visualize.schematic import blank_canvas, text_line
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import save_panel

SIZE = spec.FONTSIZE_BASE  # 7 pt: the smallest text the journal accepts
LETTER_MM = 5.0
"""Room left for the panel letter before the title starts."""
BASELINE_MM = 3.2
"""Baseline below the top of the line; the page assembler puts the letter on the same one."""


def title_panel(output_path: Path, text: str, *, width_mm: float, height_mm: float, name: str):
    """A ``width_mm`` wide line of text, left clear at its start for the panel letter."""
    fig, ax = blank_canvas((spec.mm_to_in(width_mm), spec.mm_to_in(height_mm)))
    # no painted background: the page is already white, and a filled rectangle under the
    # title would read as text placed on a graphic
    fig.patch.set_visible(False)
    text_line(
        ax,
        LETTER_MM / width_mm,
        1 - BASELINE_MM / height_mm,
        text,
        size=SIZE,
        ha="left",
        va="baseline",
    )
    fig.canvas.draw()
    extent = ax.texts[0].get_window_extent()
    if extent.x1 > fig.bbox.x1:
        plt.close(fig)
        raise ValueError(f"The title {text!r} does not fit a {width_mm:.0f} mm panel")
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
