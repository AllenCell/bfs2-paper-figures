"""rescore_perimeter_human_masks writes its crops under --out and never into --crops."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

tifffile = pytest.importorskip("tifffile")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rescore_perimeter_human_masks as rescore  # noqa: E402

SHAPE = (2, 4, 4)


def _old_npz(path, arrays):
    """An npz stamped 2020, so a fresh write (stamped now) cannot have the same bytes."""
    import io
    import zipfile

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, value)
            info = zipfile.ZipInfo(name + ".npy", date_time=(2020, 1, 1, 0, 0, 0))
            archive.writestr(info, buffer.getvalue())


def _arrays(volumes):
    raw = np.arange(32, dtype=np.uint16).reshape(SHAPE)
    return {"raw": raw, "restored": raw + 1, **volumes}


@pytest.fixture
def review(tmp_path):
    mask = np.zeros(SHAPE, dtype=np.uint16)
    mask[:, 1:3, 1:3] = 1
    masks = tmp_path / "masks"
    masks.mkdir()
    tifffile.imwrite(masks / "reference.tif", mask)
    for key in rescore.KEYS:
        tifffile.imwrite(masks / f"{key}.tif", mask)
    volumes = {"reference": mask, **{k: mask for k in rescore.KEYS}}
    source = tmp_path / "published"
    (source / "crops").mkdir(parents=True)
    np.savez_compressed(source / "crops/P1.npz", **_arrays(volumes))
    case = dict(
        plane_id="P1",
        stack="S",
        gt_label=1,
        origin_voxel=[0, 0, 0],
        shape=list(SHAPE),
        asset="crops/P1.npz",
        asset_sha256="0" * 64,
        selected_labels={k: 1 for k in rescore.KEYS},
        source_paths={"reference": str(masks / "reference.tif")},
    )
    folder = tmp_path / "review"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({"cases": [case]}))
    cfg = dict(review=folder, manifest="manifest.json", source=source)
    scores = pd.DataFrame(
        [
            dict(
                stack="S",
                model=k.split("_")[0],
                input=k.split("_")[1],
                prediction_path=str(masks / f"{k}.tif"),
                reference_path=str(masks / "reference.tif"),
            )
            for k in rescore.KEYS
        ]
    )
    table = pd.DataFrame(
        [
            dict(
                stack="S",
                gt_label=1,
                model=k.split("_")[0],
                input=k.split("_")[1],
                best_prediction_id=1,
            )
            for k in rescore.KEYS
        ]
    )
    return cfg, scores, table, volumes


def test_crops_are_written_under_out_and_the_crops_folder_is_untouched(review, tmp_path):
    cfg, scores, table, volumes = review
    archived = tmp_path / "archived"
    (archived / "crops").mkdir(parents=True)
    _old_npz(archived / "crops/P1.npz", _arrays(volumes))
    before = {p: p.read_bytes() for p in archived.rglob("*") if p.is_file()}
    out = tmp_path / "out"
    manifest = rescore.rebuild(cfg, scores, table, out, check=True, archived=archived)
    assert {p: p.read_bytes() for p in archived.rglob("*") if p.is_file()} == before
    # identical arrays: the archived crop's own bytes, so its recorded sha256 still holds
    assert (out / "crops/P1.npz").read_bytes() == before[archived / "crops/P1.npz"]
    assert manifest["cases"][0]["asset_sha256"] == rescore.sha(archived / "crops/P1.npz")


def test_a_changed_crop_is_written_fresh_without_an_archived_copy(review, tmp_path):
    cfg, scores, table, volumes = review
    archived = tmp_path / "archived"
    (archived / "crops").mkdir(parents=True)
    stale = dict(_arrays(volumes), raw=np.zeros(SHAPE, dtype=np.uint16))
    np.savez_compressed(archived / "crops/P1.npz", **stale)
    out = tmp_path / "out"
    rescore.rebuild(cfg, scores, table, out, check=False, archived=archived)
    assert not rescore.same_arrays(out / "crops/P1.npz", stale)
    assert rescore.same_arrays(out / "crops/P1.npz", _arrays(volumes))
    rescore.rebuild(cfg, scores, table, tmp_path / "out2", check=False)
    assert rescore.same_arrays(tmp_path / "out2/crops/P1.npz", _arrays(volumes))
