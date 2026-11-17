"""Apply common publication typography and strokes before panel export."""

from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from bfs_figures.settings import figures as spec

SVG_HASHSALT = "bfs2-paper-figures"
"""Fixed salt for matplotlib's SVG element ids, which are otherwise random on every save."""


def prepare_figure(fig, *, minimum_font=spec.FONTSIZE_MIN):
    """Normalize visible artists; the final PDF/layout checks still reject defects.

    Zero-width, deliberately unstroked fills stay unstroked. Data, positions,
    contours, image contrast and masks are never modified here.
    """
    # Every SVG writer calls this first, so it is the one place that keeps their ids stable.
    matplotlib.rcParams["svg.hashsalt"] = SVG_HASHSALT
    fig.canvas.draw()  # Materialize automatic ticks before inspecting their text.
    for artist in fig.findobj():
        if isinstance(artist, Text) and artist.get_text():
            artist.set_fontsize(max(artist.get_fontsize(), minimum_font))
        if isinstance(artist, Line2D):
            if artist.get_linewidth() > 0:
                artist.set_linewidth(
                    np.clip(artist.get_linewidth(), spec.LINEWIDTH_MIN_PT, spec.LINEWIDTH_MAX_PT)
                )
            if artist.get_markeredgewidth() > 0:
                artist.set_markeredgewidth(
                    np.clip(
                        artist.get_markeredgewidth(), spec.LINEWIDTH_MIN_PT, spec.LINEWIDTH_MAX_PT
                    )
                )
        elif isinstance(artist, Patch) and artist.get_linewidth() > 0:
            artist.set_linewidth(
                np.clip(artist.get_linewidth(), spec.LINEWIDTH_MIN_PT, spec.LINEWIDTH_MAX_PT)
            )
        elif isinstance(artist, Collection):
            widths = np.asarray(artist.get_linewidths())
            artist.set_linewidths(
                np.where(
                    widths > 0,
                    np.clip(widths, spec.LINEWIDTH_MIN_PT, spec.LINEWIDTH_MAX_PT),
                    widths,
                )
            )
