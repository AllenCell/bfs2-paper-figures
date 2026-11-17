"""Native label interfaces remain vector paths through figure scaling."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bfs_figures.library.visualize.native_contours import (
    draw_overlay,
    edge_maps,
    interface_segments,
)


def test_label_interfaces_include_instance_split_but_not_uniform_crop_edges():
    labels = np.array([[1, 1, 2], [1, 1, 2]])
    v, h = edge_maps(labels)
    assert v.tolist() == [[False, True], [False, True]]
    assert not h.any()
    assert sum(x.sum() for x in edge_maps(np.ones((3, 3), dtype=int))) == 0


def test_shared_edges_are_white_vectors_and_masks_unchanged():
    a = np.zeros((5, 5), dtype=int)
    a[1:4, 1:4] = 7
    before = a.copy()
    fig, ax = plt.subplots()
    draw_overlay(ax, a, a, a, (0, 7), [-0.5, 4.5, 4.5, -0.5])
    assert len(ax.collections[-1].get_segments()) == 4
    assert len(ax.collections[0].get_segments()) == 0
    assert len(ax.collections[1].get_segments()) == 0
    assert np.array_equal(a, before)
    plt.close(fig)


def test_collinear_consolidation_preserves_all_faces_and_gaps():
    labels = np.random.default_rng(19).integers(0, 4, size=(15, 17))
    vertical, horizontal = edge_maps(labels)
    segments = interface_segments(vertical, horizontal, [0, 17, 15, 0])
    recovered_v = np.zeros_like(vertical)
    recovered_h = np.zeros_like(horizontal)
    for (x0, y0), (x1, y1) in np.rint(segments).astype(int):
        if x0 == x1:
            recovered_v[y0:y1, x0 - 1] = True
        else:
            recovered_h[y0 - 1, x0:x1] = True
    assert np.array_equal(recovered_v, vertical)
    assert np.array_equal(recovered_h, horizontal)
