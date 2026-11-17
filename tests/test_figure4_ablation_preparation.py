"""Guard matched-stage parameters and input identity before expensive inference."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import tifffile

MODULE = Path(__file__).resolve().parents[1] / "scripts/prepare_figure4_ablation.py"
spec = importlib.util.spec_from_file_location("prepare_f4", MODULE)
f4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f4)


def test_parameter_comparison_retains_threshold_and_harmonization():
    base = {
        "seg_gpu_device": "0",
        "seg_cell_cellprob_threshold": "-6",
        "seg_relabel_mode": "cell_by_nuclei",
    }
    other = dict(base, seg_gpu_device="1")
    assert f4.scientific_parameters(base) == f4.scientific_parameters(other)
    for key, value in [
        ("seg_cell_cellprob_threshold", "0"),
        ("seg_relabel_mode", "nuclei_by_cell"),
    ]:
        assert f4.scientific_parameters(base) != f4.scientific_parameters(
            dict(other, **{key: value})
        )


def test_worker_patch_fails_on_changed_or_ambiguous_source():
    assert f4.patch_worker("stage = 'old'", [("'old'", "'new'")]) == "stage = 'new'"
    for source in ["stage = 'unknown'", "'old' + 'old'"]:
        with pytest.raises(AssertionError):
            f4.patch_worker(source, [("'old'", "'new'")])


def test_input_manifest_rejects_cropped_z_and_records_content_hash(tmp_path):
    path = tmp_path / "input.tif"
    data = np.arange(5 * 7 * 9, dtype=np.uint16).reshape(5, 7, 9)
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "ZYX"})
    row = f4.inspect_input(dict(path=str(path), shape_zyx=[5, 7, 9]))
    original = row["sha256"]
    with pytest.raises(AssertionError):
        f4.inspect_input(dict(path=str(path), shape_zyx=[4, 7, 9]))
    data[0, 0, 0] += 1
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "ZYX"})
    assert f4.inspect_input(dict(path=str(path), shape_zyx=[5, 7, 9]))["sha256"] != original


def test_stage_alignment_keeps_channels_and_planes(tmp_path):
    rng = np.random.default_rng(7)
    data = rng.integers(100, 1000, (8, 12, 12), dtype=np.uint16)
    paths = {}
    for name, arr in [("raw", data), ("br", data - 50), ("br_atten", 2 * (data - 50))]:
        path = tmp_path / f"{name}.tif"
        tifffile.imwrite(path, arr, photometric="minisblack", metadata={"axes": "ZYX"})
        paths[name] = str(path)
    record = dict(
        id="F2-L-S00",
        figure=2,
        shape_zyx=list(data.shape),
        layers={"raw_image": {"path": paths["raw"]}},
    )
    inputs = {(record["id"], stage, 1): {"path": paths[stage]} for stage in ["br", "br_atten"]}
    result = f4.check_alignment(record, inputs)
    assert len(result) == 3
    assert all(row["channel"] == 1 and row["stack"] == record["id"] for row in result)
    np.testing.assert_allclose([row["br_atten_correlation"] for row in result], 1)


def test_stage_alignment_rejects_shifted_plane(tmp_path):
    rng = np.random.default_rng(4)
    raw = rng.integers(100, 2000, (8, 30, 30), dtype=np.uint16)
    br = raw - 80
    br[3] = np.roll(br[3], 2, axis=1)
    paths = {}
    for name, array in [("raw", raw), ("br", br), ("br_atten", br * 2)]:
        path = tmp_path / f"{name}.tif"
        tifffile.imwrite(path, array, photometric="minisblack", metadata={"axes": "ZYX"})
        paths[name] = str(path)
    record = dict(
        id="test", figure=2, shape_zyx=list(raw.shape), layers={"raw_image": {"path": paths["raw"]}}
    )
    inputs = {("test", stage, 1): {"path": paths[stage]} for stage in ["br", "br_atten"]}
    with pytest.raises(AssertionError):
        f4.check_alignment(record, inputs)
