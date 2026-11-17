"""Resolution-independent pixel-edge contours for native single-plane labels."""

from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection


def edge_maps(labels):
    """Internal pixel faces separating labels, including foreground/background."""
    return labels[:, :-1] != labels[:, 1:], labels[:-1, :] != labels[1:, :]


def interface_segments(vertical, horizontal, extent):
    """Join only contiguous collinear pixel faces; preserve every interface.

    This is lossless path consolidation, not contour smoothing/simplification.
    It reduces PDF/SVG overhead without changing vertices at turns or gaps.
    """
    left, right, bottom, top = extent
    height, width = horizontal.shape[0] + 1, vertical.shape[1] + 1
    sx, sy = (right - left) / width, (bottom - top) / height

    def runs(mask):
        changes = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        rows, starts = np.nonzero(changes == 1)
        end_rows, ends = np.nonzero(changes == -1)
        assert np.array_equal(rows, end_rows)
        return rows, starts, ends

    x, start, end = runs(vertical.T)
    v = np.stack(
        [
            np.column_stack([left + (x + 1) * sx, top + start * sy]),
            np.column_stack([left + (x + 1) * sx, top + end * sy]),
        ],
        axis=1,
    )
    y, start, end = runs(horizontal)
    h = np.stack(
        [
            np.column_stack([left + start * sx, top + (y + 1) * sy]),
            np.column_stack([left + end * sx, top + (y + 1) * sy]),
        ],
        axis=1,
    )
    return np.concatenate([v, h])


def draw_overlay(ax, image, reference, prediction, limits, extent, *, linewidth=0.5):
    """Keep the image raster; draw unsmoothed label interfaces as vector strokes.

    Shared interfaces are white. Crop edges are not artificial mask boundaries.
    No outlines are projected from neighboring z planes or geometrically smoothed.
    """
    lo, hi = limits
    gray = np.clip((image.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1)
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    av, ah = edge_maps(reference)
    bv, bh = edge_maps(prediction)
    left, right, bottom, top = extent
    for v, h, color in [
        (av & ~bv, ah & ~bh, "#ff00ff"),
        (bv & ~av, bh & ~ah, "#ffe600"),
        (av & bv, ah & bh, "white"),
    ]:
        segments = interface_segments(v, h, extent)
        ax.add_collection(
            LineCollection(
                segments, colors=color, linewidths=linewidth, antialiaseds=True, capstyle="round"
            )
        )
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
