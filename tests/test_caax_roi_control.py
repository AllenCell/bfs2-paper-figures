"""The ROI-only control must not resample labels or silently use another crop."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location(
    "caax_roi_control", scripts / "audit_caax_roi_control.py"
)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


def test_native_roi_clamps_odd_shape_and_checks_actual_eval_shape():
    metadata = dict(original_shape=[7, 9, 11], downsample=2, roi=[1, 4, 1, 5, 1, 6])
    assert control.native_bounds(metadata, [7, 9, 11], [3, 2, 4, 5]) == [(2, 7), (2, 9), (2, 11)]
    with pytest.raises(AssertionError):
        control.native_bounds(metadata, [7, 9, 11], [4, 2, 4, 5])


def test_clipping_preserves_every_interior_voxel_and_sparse_label_id():
    labels = np.arange(7 * 9 * 11, dtype=np.uint16).reshape(7, 9, 11) + 10
    original = labels.copy()
    bounds = [(2, 7), (2, 8), (2, 10)]
    control.crop_in_place(labels, bounds)
    np.testing.assert_array_equal(labels[2:7, 2:8, 2:10], original[2:7, 2:8, 2:10])
    expected = np.zeros_like(original)
    expected[2:7, 2:8, 2:10] = original[2:7, 2:8, 2:10]
    np.testing.assert_array_equal(labels, expected)
