"""Spatial correspondence of the frozen Supplement 1 example."""

import json

import numpy as np

from bfs_figures.library.data import DATA_DIR


def test_label_free_and_tom20_are_same_scene_and_physical_crop():
    root = DATA_DIR / "platform_examples"
    paired = json.loads((root / "tom20_label_free.json").read_text())
    examples = {e["id"]: e for e in json.loads((root / "metadata.json").read_text())["examples"]}
    for key in ("tom20_denoised", "megaseg", "nellie"):
        e = examples[key]
        assert e["scene"] == paired["scene"]
        assert e["timepoint"] == paired["timepoint"]
        assert paired["crop_zyx"] == [0, 71, 0, 741, 0, 701]
        assert e["detail"]["source_crop_zyx"] == paired["detail_crop_zyx"]
    for e in paired["rows"]:
        with np.load(root / e["plane_asset"]) as native:
            assert native["image"].shape == (741, 701)
            if "surface_asset" in e:
                with np.load(root / e["surface_asset"]) as mesh:
                    np.testing.assert_allclose(mesh["spacing_zyx_um"], paired["spacing_zyx_um"])
                    assert set(np.unique(native["labels"])) - {0} <= set(mesh["label_ids"])
        assert e["camera"]["roi_bounds_zyx"] == paired["detail_crop_zyx"]
        if "volume_asset" in e:
            with np.load(root / e["volume_asset"]) as volume:
                assert list(volume["image"].shape) == paired["native_shape_zyx"]
                np.testing.assert_array_equal(
                    volume["image"][paired["z_index"]], native_image(root, e)
                )
        if "cell_probability" in e:
            assert e["cell_probability"] == 0
    assert paired["z_index"] == 45


def native_image(root, entry):
    with np.load(root / entry["plane_asset"]) as plane:
        return plane["image"]
