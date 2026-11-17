"""Crop diagnostics must use the mask's actual project after reuse or repair."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_figure3_crop_support import current_case


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("project_name", ["reused_sweep", "diagnostic_roi_repair"])
def test_reads_roi_beside_actual_mask_instead_of_primary_job(tmp_path, project_name):
    rid, scene = "F3-L-S01", "scene1"
    shape = [7, 9, 11]
    project = tmp_path / project_name
    mask = project / "runs/cpsam" / rid / "a3.09_p-6_normal/cell_before_harmonization.tif"
    receipt = tmp_path / "benchmark/jobs/primary/result.json"
    images = {k: str(tmp_path / f"{k}.tif") for k in ("h2b", "caax")}
    write(
        receipt,
        dict(
            input_paths=images,
            files={
                "cell_before_harmonization": dict(sha256="mask", shape_zyx=shape),
                "cell": dict(shape_zyx=shape),
            },
            eval_calls=[
                dict(
                    role="cell",
                    input_shape=[4, 2, 5, 6],
                    kwargs=dict(cellprob_threshold=-6, anisotropy=3.09),
                )
            ],
        ),
    )
    write(
        project / scene / "PreprocessCrops" / f"{scene}_C0_T0001_cyto_3d_flows_masks_metadata.json",
        dict(original_shape=shape, downsample=2, roi=None),
    )
    write(
        tmp_path / "analysis/cases" / rid / "cpsam/restored/before/complete.json",
        dict(
            source_receipt=str(receipt),
            prediction_path=str(mask),
            prediction_sha256="mask",
            reference_sha256="fixed_reference",
            protocol={},
        ),
    )
    record = dict(
        id=rid,
        scene=scene,
        power="low",
        shape_zyx=shape,
        layers={k + "_denoised": dict(path=v) for k, v in images.items()},
    )
    _, source = current_case(tmp_path, record, "cpsam", "restored")
    assert source["native_roi_zyx"] == [[0, 7], [0, 9], [0, 11]]
    assert source["metadata_path"].startswith(str(project))
    broken = json.loads(receipt.read_text())
    broken["eval_calls"][0]["input_shape"][0] = 3
    write(receipt, broken)
    with pytest.raises(AssertionError):
        current_case(tmp_path, record, "cpsam", "restored")
