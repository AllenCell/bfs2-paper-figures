"""Small vector schematics for the platform workflow, not measured image data."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Ellipse, Polygon

INK = "#25465A"
BLUE = "#267CB3"
TEAL = "#148D93"
GOLD = "#D69B2D"
PURPLE = "#7664A2"


def stage_glyph(ax, title, x, y, *, size=4.8):
    """Draw an operation-specific symbol in physical panel coordinates."""

    def line(points, color=INK, width=0.85, **kwargs):
        points = np.asarray(points) * size + [x, y]
        ax.plot(points[:, 0], points[:, 1], color=color, lw=width, **kwargs)

    def poly(points, fill="white", edge=INK, width=0.8):
        points = np.asarray(points) * size + [x, y]
        ax.add_patch(Polygon(points, closed=True, facecolor=fill, edgecolor=edge, lw=width))

    def ellipse(cx, cy, w, h, fill, edge="none", width=0.7, angle=0):
        ax.add_patch(
            Ellipse(
                (x + cx * size, y + cy * size),
                w * size,
                h * size,
                facecolor=fill,
                edgecolor=edge,
                lw=width,
                angle=angle,
            )
        )

    if title == "Read":
        for dy, alpha in ((-0.45, "#EDF3F7"), (0, "#DDEBF2"), (0.45, "#FFFFFF")):
            poly(
                [(-0.95, dy), (-0.25, dy + 0.36), (0.95, dy + 0.04), (0.25, dy - 0.35)], alpha, BLUE
            )
        for cx, cy in ((-0.38, 0.5), (0.18, 0.37), (0.44, 0.52)):
            ellipse(cx, cy, 0.23, 0.13, BLUE)
    elif title == "Restore":
        # Noise on the left, ordered objects on the right: a schematic operation.
        for j in range(6):
            for k in range(5):
                cx = -1.03 + j * 0.145 + 0.025 * (k % 2)
                cy = -0.58 + k * 0.28 + 0.035 * ((j * 3 + k) % 3)
                ellipse(cx, cy, 0.065 + 0.018 * ((j + k) % 3), 0.075, "#93ABB7")
        line([(-0.15, 0), (0.27, 0)], TEAL, 1.1)
        line([(0.13, 0.14), (0.27, 0), (0.13, -0.14)], TEAL, 1.1)
        for cx, cy in ((0.6, 0.44), (0.97, 0.04), (0.52, -0.4)):
            ellipse(cx, cy, 0.38, 0.45, "#B4E4DD", TEAL)
            ellipse(cx, cy, 0.12, 0.16, TEAL)
    elif title == "Segment":
        for points, fill in (
            ([(-1, -0.3), (-0.82, 0.5), (-0.26, 0.75), (0.1, 0.25), (-0.17, -0.45)], "#C7E9E3"),
            ([(0.1, 0.25), (-0.26, 0.75), (0.55, 0.87), (0.98, 0.25), (0.63, -0.23)], "#D7E9F3"),
            ([(-0.17, -0.45), (0.1, 0.25), (0.63, -0.23), (0.75, -0.73), (-0.2, -0.91)], "#F4E5BB"),
        ):
            poly(points, fill, TEAL)
        for cx, cy in ((-0.49, 0.2), (0.5, 0.38), (0.29, -0.48)):
            ellipse(cx, cy, 0.28, 0.36, TEAL)
    elif title == "Measure":
        ellipse(0, 0.15, 1.25, 1.03, "#E2EFF3", BLUE, angle=-15)
        ellipse(0.04, 0.15, 0.34, 0.45, BLUE)
        line([(-0.84, -0.6), (0.86, -0.6)], BLUE)
        for cx in (-0.84, 0.86):
            line([(cx, -0.42), (cx, -0.78)], BLUE)
        line([(-0.94, -0.28), (-0.94, 0.74)], BLUE)
        for cy in (-0.28, 0.74):
            line([(-1.09, cy), (-0.79, cy)], BLUE)
    elif title == "Classify":
        for cx, cy, color in (
            (-0.7, 0.4, BLUE),
            (-0.35, 0.6, BLUE),
            (-0.54, 0.04, BLUE),
            (0.47, 0.4, GOLD),
            (0.83, 0.16, GOLD),
            (0.43, -0.03, GOLD),
            (-0.13, -0.55, PURPLE),
            (0.23, -0.53, PURPLE),
        ):
            ellipse(cx, cy, 0.26, 0.26, color)
        line([(-1, -0.84), (-1, 0.87)], "#B4C5CE", 0.6)
        line([(-1, -0.84), (1, -0.84)], "#B4C5CE", 0.6)
    elif title == "Track":
        nodes = [
            (-0.95, -0.32),
            (-0.42, -0.09),
            (0.06, 0.07),
            (0.48, 0.54),
            (0.99, 0.73),
            (0.5, -0.35),
            (1.02, -0.56),
        ]
        for indices, color in (((0, 1, 2), BLUE), ((2, 3, 4), TEAL), ((2, 5, 6), GOLD)):
            line([nodes[i] for i in indices], color, 1.2)
        for i, (cx, cy) in enumerate(nodes):
            ellipse(cx, cy, 0.22, 0.22, BLUE if i < 3 else TEAL if i < 5 else GOLD)
    elif title == "Plugins":
        poly(
            [
                (-0.37, -0.32),
                (-0.37, 0.34),
                (0.02, 0.58),
                (0.42, 0.34),
                (0.42, -0.32),
                (0.02, -0.55),
            ],
            "#E6E0F1",
            PURPLE,
        )
        for end in ((-0.9, 0.7), (0.96, 0.7), (-0.9, -0.7), (0.96, -0.7)):
            start = (np.sign(end[0]) * 0.45, np.sign(end[1]) * 0.37)
            line([start, end], PURPLE, 0.9)
            ellipse(*end, 0.26, 0.26, "#FFFFFF", PURPLE)
        line([(-0.17, 0), (0.2, 0)], PURPLE, 1.2)
        line([(0.02, -0.18), (0.02, 0.18)], PURPLE, 1.2)
    elif title == "Export":
        poly(
            [(-0.68, -0.76), (-0.68, 0.7), (0.37, 0.7), (0.72, 0.37), (0.72, -0.76)],
            "#FFFFFF",
            BLUE,
        )
        line([(0.37, 0.7), (0.37, 0.37), (0.72, 0.37)], BLUE)
        for cy in (-0.31, -0.52):
            line([(-0.41, cy), (0.47, cy)], BLUE, 0.65)
        for cx, cy, color in ((-0.27, 0.29, TEAL), (0.08, 0.21, GOLD), (-0.1, -0.04, BLUE)):
            ellipse(cx, cy, 0.21, 0.25, color)
    else:
        raise ValueError(f"Unknown workflow stage: {title}")
