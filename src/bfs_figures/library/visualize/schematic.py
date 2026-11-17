"""Drawing primitives for the schematic figures.

Matplotlib is a plotting library, not a diagramming one, so a schematic drawn in
it needs a small vocabulary of its own. These are the pieces: a rounded box that
can carry a title and body text, an arrow between boxes, and a bracket for
annotating a run of them.

Everything works in axes coordinates on a unit canvas (0--1 in both directions),
so a panel's layout is written as fractions of itself and stays correct whatever
physical size the panel is given.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from bfs_figures.settings.colors import INK, MUTED

__all__ = ["Box", "arrow", "blank_canvas", "bracket", "rounded_box", "text_line"]


@dataclass(frozen=True)
class Box:
    """A drawn box, returned so callers can attach arrows without re-deriving geometry."""

    x: float
    y: float
    width: float
    height: float

    @property
    def left(self) -> tuple[float, float]:
        return self.x, self.y + self.height / 2

    @property
    def right(self) -> tuple[float, float]:
        return self.x + self.width, self.y + self.height / 2

    @property
    def top(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height

    @property
    def bottom(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2


def blank_canvas(figure_size: tuple[float, float]):
    """A figure whose single axes is a unit canvas with no decoration."""
    fig = plt.figure(figsize=figure_size)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = MUTED,
    linewidth: float = 0.6,
    radius: float = 0.012,
    zorder: float = 2,
) -> Box:
    """Draw a rounded rectangle and return its geometry."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    return Box(x, y, width, height)


def text_line(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 5.4,
    color: str = INK,
    weight: str = "normal",
    ha: str = "center",
    va: str = "center",
    style: str = "normal",
    linespacing: float = 1.35,
    zorder: float = 4,
) -> None:
    """Place a line (or short block) of text on the canvas."""
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        style=style,
        linespacing=linespacing,
        zorder=zorder,
    )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = MUTED,
    linewidth: float = 0.7,
    head: float = 2.2,
    connection: str = "arc3,rad=0",
    linestyle: str = "-",
    zorder: float = 3,
) -> None:
    """Draw an arrow between two points."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=f"-|>,head_width={head / 10},head_length={head / 6}",
            connectionstyle=connection,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            shrinkA=1.0,
            shrinkB=1.0,
            zorder=zorder,
            mutation_scale=6,
        )
    )


def bracket(
    ax,
    x0: float,
    x1: float,
    y: float,
    *,
    depth: float = 0.02,
    color: str = MUTED,
    linewidth: float = 0.6,
    label: str | None = None,
    label_size: float = 5.0,
    below: bool = True,
) -> None:
    """Draw a horizontal bracket spanning ``x0``--``x1``, optionally labelled.

    Used to mark a run of pipeline stages as sharing a property -- which stages
    are CNR-neutral, which are GPU-accelerated -- without repeating the
    annotation on each one.
    """
    sign = -1 if below else 1
    ax.plot(
        [x0, x0, x1, x1],
        [y, y + sign * depth, y + sign * depth, y],
        color=color,
        linewidth=linewidth,
        zorder=3,
        solid_joinstyle="miter",
    )
    if label:
        text_line(
            ax,
            (x0 + x1) / 2,
            y + sign * (depth + 0.022),
            label,
            size=label_size,
            color=color,
            va="top" if below else "bottom",
        )
