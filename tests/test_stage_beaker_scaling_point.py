"""The Beaker importer must write portable, all-or-nothing snapshots."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "stage_beaker_scaling_point", ROOT / "scripts/stage_beaker_scaling_point.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

ARM = "beaker_h200__s1_ds2__lat_T0200_xy8__OOC_noroi"


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def run(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    monkeypatch.setattr(module, "ROOT", repo)
    job = tmp_path / "machine/job"
    run_dir = job / "runs" / ARM
    shape = [2, 4, 4]
    _write_json(
        run_dir / "result.json",
        dict(
            arm=ARM,
            state="complete",
            gpu="NVIDIA H200, 143771 MiB",
            n_nuclei=3,
            output_shape=shape,
            input_voxels=32,
        ),
    )
    (run_dir / "run.log").write_text(
        "out-of-core segmentation done in 12.5s: nuclei 3, cells 0, "
        "scratch 1.5 GiB, RAM budget 8.0 GiB\n"
    )
    for name in ("monitor.tsv", "beaker_workload.json", "beaker_job.log"):
        (run_dir / name).write_text("{}\n")
    _write_json(
        run_dir / "volumes/PreprocessCrops/lat_T0200_xy8_nuclei_3d_flows_masks_metadata.json", {}
    )
    (run_dir / "masks").mkdir()
    tifffile.imwrite(
        run_dir / "masks/nuclei_cp_masks.tif", np.arange(32, dtype=np.uint8).reshape(shape) % 4
    )
    _write_json(job / "spec_h200_noroi.json", dict(params_json="code/params_noroi.json"))
    (job / "code").mkdir()
    (job / "code/tvox_seg_job.py").write_text("print('job')\n")
    _write_json(job / "code/params_noroi.json", dict(seg_roi_enable="False"))
    volume = job / "volumes/lat_T0200_xy8.json"
    _write_json(volume, dict(shape=shape, voxels=32))
    return repo, run_dir, volume, job


def _stage(run):
    _, run_dir, volume, job = run
    module.stage(run_dir, volume, job, "snapshot", "2026-10-29", "previous")


def test_recorded_sources_name_the_input_folder_not_this_machine(run, tmp_path):
    _stage(run)
    index = json.loads((run[0] / "data/snapshot/source_index.json").read_text())
    text = json.dumps(index)
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    assert index["runs"][0]["output_mask"]["source"] == "run-dir/masks/nuclei_cp_masks.tif"
    sources = {record["source"] for record in index["files"]}
    assert "run-dir/result.json" in sources and "job-dir/code/params_noroi.json" in sources
    assert "job-dir/volumes/lat_T0200_xy8.json" in sources
    for record in index["files"]:
        assert (run[0] / record["file"]).is_file()


def test_a_failed_import_leaves_no_snapshot_and_can_be_rerun(run):
    repo, _, _, job = run
    params = job / "code/params_noroi.json"
    content = params.read_bytes()
    params.unlink()  # the last source copied, so earlier files were already written
    with pytest.raises(FileNotFoundError):
        _stage(run)
    assert list((repo / "data").iterdir()) == []  # no snapshot, no staging folder
    params.write_bytes(content)
    _stage(run)
    assert (repo / "data/snapshot/source_index.json").is_file()
    assert [p.name for p in (repo / "data").iterdir()] == ["snapshot"]
