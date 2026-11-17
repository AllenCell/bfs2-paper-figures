"""Staging Figure S1's platform_examples files from plain BFS projects."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("skimage")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import stage_s1_from_run as s1  # noqa: E402

SCENE = "tom20_plate_S0"
DEN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
SHAPE = (48, 20, 18)
"""stage_label_free draws native plane 45, so at least 46 planes."""
NELLIE = f"{SCENE}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, array, photometric="minisblack")
    return path


def bfs_project(root: Path, name: str) -> Path:
    p = root / name
    (p / "configs").mkdir(parents=True)
    with open(p / "configs/processing_parameters.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Parameter", "Value"], ["voxel_z_um", "0.3"]])
    (p / "paths_csv").mkdir()
    with open(p / "paths_csv/file_list.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "scene_index", "selected"])
        w.writerow(["\\\\allen\\data\\tom20_plate.nd2", 0, "True"])
    return p


def blobs(seed: int, n: int) -> np.ndarray:
    labels = np.zeros(SHAPE, np.uint16)
    rng = np.random.default_rng(seed)
    for i in range(1, n + 1):
        z, y, x = rng.integers((2, 2, 2), np.subtract(SHAPE, 6))
        labels[z : z + 4, y : y + 4, x : x + 4] = i
    return labels


def build_run(root: Path, *, receipts: int = 1) -> Path:
    """A preprocess+segment project and a MegaSeg project, as the BFS route delivers them."""
    rng = np.random.default_rng(0)
    t = bfs_project(root, "s1_tom20")
    (t / "configs/detected_crops.csv").write_text("scene,z0\nS0,0\n")
    stacks = {
        ("Raw_Crop", 0): rng.integers(100, 60000, SHAPE, dtype=np.uint16),
        ("LabelFree_Crop", 2): rng.integers(0, 50000, SHAPE, dtype=np.uint16),
        ("LabelFree_Crop", 3): rng.integers(0, 50000, SHAPE, dtype=np.uint16),
        (DEN, 1): rng.integers(0, 30000, SHAPE, dtype=np.uint16),
    }
    paths = {
        k: write(t / "preprocessed" / k[0] / SCENE / f"{SCENE}_C{k[1]}_T0001.tif", v)
        for k, v in stacks.items()
    }
    for channel, seed in ((2, 1), (3, 2)):
        write(
            t / f"segmented/LabelFree_Crop_3d_flows/{SCENE}/{SCENE}_C{channel}_T0001_cp_masks.tif",
            blobs(seed, 3),
        )
    folder = t / "performance_reports/provenance_run" / SCENE
    folder.mkdir(parents=True)
    for i in range(receipts):
        params = dict(
            nuclei_input_override=f"D:\\run\\LabelFree_Crop\\{SCENE}\\{SCENE}_C2_T0001.tif",
            cyto_input_override=f"/data/run/LabelFree_Crop/{SCENE}/{SCENE}_C3_T0001.tif",
            model_nuc="cpdino",
            model_cyto="cpdino",
            nuclei_cellprob_threshold=0.0,
            cell_cellprob_threshold=0.0,
            relabel_mode="nuclei_by_cell",
            boundary_mode="none",
            extra_params=dict(voxel_z_um="0.3", voxel_xy_um="0.1625", lf_model_variant="lf"),
        )
        receipt = dict(success=True, run_id=f"run_2026092{i}", request_params=params)
        (folder / f"provenance_segmentation_run_2026092{i}_000000_x.json").write_text(
            json.dumps(receipt)
        )
    m = bfs_project(root, "s1_megaseg")
    den = m / "preprocessed" / DEN / SCENE
    image = write(den / f"{SCENE}_C1_T0001.tif", stacks[(DEN, 1)])
    nellie = write(den / "nellie_output/nellie_necessities" / NELLIE, blobs(3, 5).astype(np.int32))
    out = m / "segmented/structure_megaseg_denoised" / SCENE
    mask = write(out / f"{SCENE}_C1_T0001_megaseg_masks.tif", (blobs(4, 4) > 0).astype(np.uint8))
    receipt = dict(
        status="complete",
        nellie_unchanged=True,
        spacing_zyx_um=[0.3, 0.1625, 0.1625],
        input=dict(sha256=sha(image)),
        output=dict(sha256=sha(mask)),
        nellie_reference=dict(sha256=sha(nellie)),
    )
    (out / "first_timepoint_receipt.json").write_text(json.dumps(receipt))
    assert sha(paths[(DEN, 1)]) == sha(image)
    with open(root / "handoff.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["role", "cohort", "model", "input", "project"])
        w.writerow(["preprocess", "S1", "", "", "s1_tom20"])
        w.writerow(["segment", "S1", "cpdino", "label_free", "s1_tom20"])
        w.writerow(["segment", "S1", "megaseg", "restored", "s1_megaseg"])
    return root


@pytest.fixture
def base_metadata(tmp_path, monkeypatch):
    """A data/platform_examples/metadata.json with one Figure 1 entry around S1's three."""
    data = tmp_path / "data"
    data.mkdir()
    examples = [{"id": "nuclei", "asset": "nuclei.npz", "keep": [1, 2]}]
    examples += [{"id": i, "old": True} for i in s1.STRUCTURES]
    examples.append({"id": "restoration_raw", "asset": "r.npz"})
    base = dict(schema_version=10, examples=examples, pending=[], restoration_recipe={"x": 1})
    (data / "metadata.json").write_text(json.dumps(base))
    monkeypatch.setattr(s1, "DEST", data)
    return base


def test_stage_writes_s1_assets_and_replaces_only_its_metadata_entries(tmp_path, base_metadata):
    run = build_run(tmp_path / "run")
    out = tmp_path / "stage"
    result = s1.stage(load_handoff(run), out, tmp_path / "work", 1, {})
    assert result["figures"] == ["supp_figure_1"] and result["datasets"] == ["platform_examples"]
    target = out / "platform_examples"
    meta = json.loads((target / "metadata.json").read_text())
    ids = [e["id"] for e in meta["examples"]]
    assert ids == ["nuclei", *s1.STRUCTURES, "restoration_raw"]
    assert meta["examples"][0] == base_metadata["examples"][0]
    assert meta["examples"][-1] == base_metadata["examples"][-1]
    assert meta["restoration_recipe"] == {"x": 1}
    entries = {e["id"]: e for e in meta["examples"]}
    for key in s1.STRUCTURES:
        entry = entries[key]
        assert "old" not in entry and entry["scene"] == SCENE
        keys = list(entry)
        assert keys.index("asset_sha256") == keys.index("overview") - 1
        assert entry["asset_sha256"] == sha(target / entry["asset"])
        for view in ("overview", "detail"):
            asset = entry[view].get("asset") or entry[view]["surface_asset"]
            assert (target / asset).is_file()
    label_free = json.loads((target / "tom20_label_free.json").read_text())
    assert label_free["scene"] == SCENE and label_free["receipt_run_id"] == "run_20260920"
    assert label_free["detail_crop_zyx"] == entries["tom20_denoised"]["detail"]["source_crop_zyx"]
    for row in label_free["rows"]:
        for key, digest in row["asset_hashes"].items():
            assert sha(target / row[key]) == digest
    assert any("2 Figure 1 entries kept" in n for n in result["notes"])


def test_receipt_is_the_newest_successful_one_naming_t0001(tmp_path, base_metadata):
    run = build_run(tmp_path / "run", receipts=3)
    folder = run / "s1_tom20/performance_reports/provenance_run" / SCENE
    newest = folder / "provenance_segmentation_run_20260922_000000_x.json"
    failed = json.loads(newest.read_text())
    failed["success"] = False
    newest.write_text(json.dumps(failed))
    other = json.loads((folder / "provenance_segmentation_run_20260920_000000_x.json").read_text())
    other["request_params"]["nuclei_input_override"] = f"{SCENE}_C2_T0002.tif"
    (folder / "provenance_segmentation_run_20260929_000000_x.json").write_text(json.dumps(other))
    project = load_handoff(run)[1].project
    path, notes = s1.segmentation_receipt(project, SCENE)
    assert path.name == "provenance_segmentation_run_20260921_000000_x.json"
    assert notes and "2 receipts" in notes[0]
    for p in folder.iterdir():
        p.unlink()
    with pytest.raises(BfsRunError, match="no successful segmentation receipt"):
        s1.segmentation_receipt(project, SCENE)


def test_receipt_must_name_the_label_free_chain_not_only_the_file_names(tmp_path, base_metadata):
    run = build_run(tmp_path / "run")
    folder = run / "s1_tom20/performance_reports/provenance_run" / SCENE
    path = next(folder.iterdir())
    receipt = json.loads(path.read_text())
    override = receipt["request_params"]["cyto_input_override"]
    receipt["request_params"]["cyto_input_override"] = override.replace(
        "LabelFree_Crop", "Raw_Crop"
    )
    path.write_text(json.dumps(receipt))
    with pytest.raises(BfsRunError, match="no successful segmentation receipt"):
        s1.segmentation_receipt(load_handoff(run)[1].project, SCENE)


def test_label_free_masks_must_be_segmented_from_the_preprocess_projects_images(
    tmp_path, base_metadata
):
    run = build_run(tmp_path / "run")
    seg = run / "s1_seg"
    pre = run / "s1_tom20"
    seg.mkdir()
    for sub in ("configs", "paths_csv", "segmented", "performance_reports"):
        (seg / sub).symlink_to(pre / sub)
    for channel in (2, 3):
        name = f"preprocessed/LabelFree_Crop/{SCENE}/{SCENE}_C{channel}_T0001.tif"
        write(seg / name, tifffile.imread(pre / name))
    handoff = run / "handoff.csv"
    handoff.write_text(handoff.read_text().replace("label_free,s1_tom20", "label_free,s1_seg"))
    s1.stage(load_handoff(run), tmp_path / "stage", tmp_path / "work", 1, {})
    write(
        seg / f"preprocessed/LabelFree_Crop/{SCENE}/{SCENE}_C3_T0001.tif", np.ones(SHAPE, np.uint16)
    )
    with pytest.raises(BfsRunError, match="not segmented from s1_tom20's LabelFree_Crop C3"):
        s1.stage(load_handoff(run), tmp_path / "stage2", tmp_path / "work", 1, {})


def test_megaseg_must_have_run_on_the_preprocess_projects_denoised_stack(tmp_path, base_metadata):
    run = build_run(tmp_path / "run")
    image = run / "s1_tom20/preprocessed" / DEN / SCENE / f"{SCENE}_C1_T0001.tif"
    write(image, np.ones(SHAPE, np.uint16))
    with pytest.raises(BfsRunError, match="MegaSeg did not run"):
        s1.stage(load_handoff(run), tmp_path / "stage", tmp_path / "work", 1, {})


def test_label_free_masks_must_come_from_the_label_free_chain(tmp_path, base_metadata):
    run = build_run(tmp_path / "run")
    seg = run / "s1_tom20/segmented"
    (seg / "LabelFree_Crop_3d_flows").rename(seg / "Raw_Crop_3d_flows")
    with pytest.raises(BfsRunError, match="not LabelFree_Crop_3d_flows"):
        s1.stage(load_handoff(run), tmp_path / "stage", tmp_path / "work", 1, {})


def test_merge_metadata_refuses_a_base_without_the_structure_entries():
    base = dict(examples=[{"id": "nuclei"}, {"id": "megaseg"}])
    with pytest.raises(BfsRunError, match="tom20_denoised"):
        s1.merge_metadata(base, [{"id": "tom20_denoised"}, {"id": "megaseg"}])
    merged, kept = s1.merge_metadata(base, [{"id": "megaseg", "new": 1}])
    assert merged["examples"] == [{"id": "nuclei"}, {"id": "megaseg", "new": 1}]
    assert kept == ["nuclei"] and base["examples"][1] == {"id": "megaseg"}


def test_stage_from_run_registers_the_s1_stager():
    import stage_from_run

    assert stage_from_run.STAGERS["supp_figure_1"] == "stage_s1_from_run"


def test_a_copy_of_the_crops_table_is_recorded_under_the_path_it_copies(
    tmp_path, base_metadata, monkeypatch
):
    import functools

    import stage_tom20_label_free

    run = build_run(tmp_path / "run")
    recorded = tmp_path / "project/configs/detected_crops.csv"
    staged = functools.partial(stage_tom20_label_free.stage_label_free, crops_recorded=recorded)
    monkeypatch.setattr(s1, "stage_label_free", staged)
    s1.stage(load_handoff(run), tmp_path / "stage", tmp_path / "work", 1, {})
    label_free = json.loads(
        (tmp_path / "stage/platform_examples/tom20_label_free.json").read_text()
    )
    (crops,) = label_free["sources"]
    assert crops["path"] == str(recorded)
    assert crops["sha256"] == sha(run / "s1_tom20/configs/detected_crops.csv")
