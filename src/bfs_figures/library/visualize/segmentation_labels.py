"""Common wording for nuclear and cell segmentation figure annotations."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Rectangle

from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import save_panel


def irradiance_title(power, value, wavelength=None):
    if power not in ("high", "low"):
        raise ValueError(f"Unknown irradiance cohort: {power}")
    title = f"{power.capitalize()} irradiance: {value:g} mW/cm²"
    return title + (f" ({wavelength} nm)" if wavelength is not None else "")


def caption_lines(*, comparison, prediction_cp, xy_bar, processing, plot_reference):
    return [
        f"Magenta: {comparison}; yellow: fine-tuned CPSAM (CP {prediction_cp}); "
        "white: shared contours.",
        f"Single planes; cyan: section guides. Bars: XY {xy_bar} µm, XZ/YZ 10 µm. "
        f"{processing.capitalize()}.",
    ]


def add_contour_key(fig, line, *, y, font_size=spec.FONTSIZE_MIN):
    """Show actual contour colours, including a visible white sample on dark grey."""
    entries = []
    for text, colour in zip(line.split("; "), ("magenta", "yellow", "white"), strict=True):
        sample = DrawingArea(12, 7, 0, 0)
        sample.add_artist(Rectangle((0, 0), 12, 7, facecolor="0.15", edgecolor="none"))
        sample.add_artist(Line2D([1, 11], [3.5, 3.5], color=colour, linewidth=1.1))
        entries.append(
            HPacker(
                children=[sample, TextArea(text, textprops={"fontsize": font_size})],
                align="center",
                pad=0,
                sep=3,
            )
        )
    key = HPacker(children=entries, align="center", pad=0, sep=7)
    artist = AnnotationBbox(
        key,
        (0.5, y),
        xycoords=fig.transFigure,
        frameon=False,
        box_alignment=(0.5, 0.5),
        pad=0,
    )
    fig.add_artist(artist)
    return artist


def save_caption(out, lines, *, width_mm=168, font_size=spec.FONTSIZE_MIN, name):
    """Keep both figures' image descriptions on two shared lines."""
    fig = plt.figure(figsize=(spec.mm_to_in(width_mm), spec.mm_to_in(6)))
    add_contour_key(fig, lines[0], y=0.78, font_size=font_size)
    fig.text(0.5, 0.28, lines[1], ha="center", va="center", fontsize=font_size)
    path = save_panel(fig, out, name)
    plt.close(fig)
    return path
