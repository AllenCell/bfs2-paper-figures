"""3D scale annotations retain their projection while moving into vector art."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bfs_figures.library.visualize.instance_volume import _frame, draw_volume_view
from bfs_figures.settings import figures as spec


def test_vector_annotations_preserve_camera_and_display_crop():
    shape = np.array([20, 30, 40])
    spacing = np.array([0.5, 0.5, 0.5])
    camera = dict(
        elevation_deg=30,
        azimuth_deg=-60,
        scale_bar_um=2,
        scale_bar_start_xyz_um=[3, 0, 0],
        scale_text_offset_xyz_um=[0, 0, 0],
    )
    first, ax1, _, region1 = _frame(shape, spacing, camera, 250)
    second, ax2, frame, region2 = _frame(
        shape, spacing, {**camera, "vector_annotations": True}, 250
    )
    assert region1 == region2
    assert np.array_equal(ax1.get_proj(), ax2.get_proj())
    annotations = second._bfs_annotations
    assert annotations["label"] == "2 µm"
    assert all(not x.get_visible() for x in ax2.lines)
    fig, ax = plt.subplots()
    draw_volume_view(ax, (frame[region2], annotations), square=True)
    assert ax.texts[0].get_fontsize() == spec.FONTSIZE_MIN
    assert all(line.get_linewidth() >= 0.5 for line in ax.lines)
    plt.close(first)
    plt.close(second)
    plt.close(fig)


def test_bottom_right_scale_is_translation_only():
    camera = dict(elevation_deg=30, azimuth_deg=-60, vector_annotations=True, scale_bar_um=2)
    frame_fig, _, frame, region = _frame(np.array([20, 30, 40]), np.ones(3), camera, 250)
    annotations = frame_fig._bfs_annotations
    bar = next(line for line in annotations["lines"] if line["is_scale"])
    fig, ax = plt.subplots()
    draw_volume_view(ax, (frame[region], annotations), square=True, scale_location="lower right")
    drawn = np.column_stack(ax.lines[-1].get_data())
    np.testing.assert_allclose(np.diff(drawn, axis=0), np.diff(bar["points"], axis=0))
    height, width = ax.images[0].get_array().shape[:2]
    np.testing.assert_allclose(drawn.max(axis=0), [width * 0.94, height * 0.92])
    plt.close(frame_fig)
    plt.close(fig)
