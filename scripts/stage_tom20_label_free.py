"""Freeze matched label-free/TOM20 views from one native acquisition.

The source project is read-only. This stages native planes and meshes, not new
predictions. Run with ``uv run --extra images python scripts/stage_tom20_label_free.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from stage_figure1_examples import DEST, digest, recorded_as, source, stage_instance_surfaces

from bfs_figures.library.data_locations import archive_path, workstation_path

PROJECT = archive_path(
    "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str"
)
SCENE = "3500008832_20260623_F7_10_S0"
CROPS = PROJECT / "configs/detected_crops.csv"
# The project's configs/detected_crops.csv was not archived with it. The S1 regeneration of the
# same acquisition ran from a copy of these configs, and its detected_crops.csv is this file
# byte for byte (the sha256 the committed tom20_label_free.json records), so it is read there.
CROPS_COPY = archive_path(
    "Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/"
    "republish_v5/s1/project/configs/detected_crops.csv"
)
CROPS_SHA256 = "3ea69332854b760efc980f09d03566f465bc419c6e02472b591b30ec1d7fd0ef"


CHANNELS = (
    ("brightfield", 0, "Raw_Crop", None),
    ("nuclei", 2, "LabelFree_Crop", "nuclei"),
    ("cells", 3, "LabelFree_Crop", "cell"),
)
"""Row, channel, preprocessed folder and segmentation compartment of each S1 row."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST, help="where to write the views")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    examples = {e["id"]: e for e in json.loads((DEST / "metadata.json").read_text())["examples"]}
    receipt_path = (
        PROJECT
        / "performance_reports/provenance_run"
        / SCENE
        / ("provenance_segmentation_run_20260924_132653_79cd0e1d.json")
    )
    images = {
        key: PROJECT / "preprocessed" / folder / SCENE / f"{SCENE}_C{channel}_T0001.tif"
        for key, channel, folder, _ in CHANNELS
    }
    masks = {
        key: PROJECT
        / "segmented/LabelFree_Crop_3d_flows"
        / SCENE
        / (f"{SCENE}_C{channel}_T0001_cp_masks.tif")
        for key, channel, _, compartment in CHANNELS
        if compartment
    }
    params = json.loads(receipt_path.read_text())["request_params"]
    for key, override in (("nuclei", "nuclei_input_override"), ("cells", "cyto_input_override")):
        assert recorded_as(params[override], images[key], PROJECT)
    crops = CROPS if CROPS.is_file() else CROPS_COPY
    if digest(crops) != CROPS_SHA256:
        raise SystemExit(f"{crops} is not the project's detected_crops.csv (sha256 {CROPS_SHA256})")
    stage_label_free(
        examples["tom20_denoised"],
        scene=SCENE,
        images=images,
        masks=masks,
        receipt_path=receipt_path,
        crops_path=crops,
        crops_recorded=CROPS,
        destination=out,
    )
    print("Staged paired Tom20 label-free views:", SCENE, flush=True)


def stage_label_free(
    structure: dict,
    *,
    scene: str,
    images: dict[str, Path],
    masks: dict[str, Path],
    receipt_path: Path,
    crops_path: Path,
    crops_recorded: Path | None = None,
    destination: Path | None = None,
) -> dict:
    """Write tom20_label_free.json and its assets to destination (default DEST); return it.

    ``structure`` is the ``tom20_denoised`` metadata entry (shape, cameras and detail crop),
    ``images`` the brightfield/nuclei/cells T0001 stacks and ``masks`` the nuclei/cells masks.
    The receipt must name the nuclei and cells stacks as its input overrides.
    ``crops_recorded`` is the path to record for ``crops_path`` when that is a copy of it.
    """
    destination = destination or DEST
    receipt = json.loads(receipt_path.read_text())
    params = receipt["request_params"]
    extra = params["extra_params"]
    assert receipt["success"]
    spacing = [float(extra["voxel_z_um"]), *[float(extra["voxel_xy_um"])] * 2]
    bounds = [0, 71, 0, 741, 0, 701]
    region = tuple(slice(a, b) for a, b in zip(bounds[::2], bounds[1::2], strict=True))
    plane = 45
    camera = dict(
        structure["overview"]["camera"],
        vector_annotations=True,
        roi_bounds_zyx=structure["detail"]["source_crop_zyx"],
    )
    rows = []
    for key, channel, _, compartment in CHANNELS:
        image_path = images[key]
        image = tifffile.imread(image_path)
        assert list(image.shape) == structure["volume_shape_zyx"]
        sources = [source(image_path), source(receipt_path)]
        asset = "tom20_label_free_" + key
        info = dict(
            id=key,
            channel=channel,
            camera=camera,
            xy_um=spacing[2],
            plane_asset=asset + "_xy.npz",
            volume_asset=asset + "_volume.npz",
        )
        data = dict(image=image[plane, region[1], region[2]])
        if compartment:
            np.savez_compressed(
                destination / info["volume_asset"], image=image[region], spacing_zyx_um=spacing
            )
        info["display_limits"] = [float(v) for v in np.percentile(image[region], (1, 99.5))]
        info["transfer_function"] = dict(
            step_um=0.3, density_per_um=0.2, opacity_exponent=2, colour_exponent=0.5
        )
        if compartment:
            override = "nuclei_input_override" if compartment == "nuclei" else "cyto_input_override"
            if Path(params[override].replace("\\", "/")).name != image_path.name:
                raise ValueError(
                    f"{receipt_path.name}: {override} is {params[override]}, not {image_path.name}"
                )
            mask_path = masks[key]
            labels = tifffile.imread(mask_path)
            assert labels.shape == image.shape
            data["labels"] = labels[plane, region[1], region[2]]
            info.update(
                stage_instance_surfaces(
                    labels[region], spacing, asset + "_3d.npz", destination=destination
                )
            )
            info["camera"] = camera
            info["model"] = params["model_nuc" if compartment == "nuclei" else "model_cyto"]
            info["cell_probability"] = params[compartment + "_cellprob_threshold"]
            sources.append(source(mask_path))
        np.savez_compressed(destination / info["plane_asset"], **data)
        info["sources"] = sources
        if not compartment:
            del info["volume_asset"]
        info["asset_hashes"] = {
            k: digest(destination / info[k])
            for k in ("plane_asset", "volume_asset", "surface_asset")
            if k in info
        }
        rows.append(info)
    # Both saved image channels use the identical acquisition crop, not a registration.
    metadata = dict(
        scene=scene,
        timepoint=1,
        native_shape_zyx=structure["volume_shape_zyx"],
        spacing_zyx_um=spacing,
        z_index=plane,
        crop_zyx=bounds,
        detail_crop_zyx=structure["detail"]["source_crop_zyx"],
        label_free_model=extra["lf_model_variant"],
        harmonization=params["relabel_mode"],
        boundary_mode=params["boundary_mode"],
        receipt_run_id=receipt["run_id"],
        sources=[
            source(crops_path)
            | ({"path": workstation_path(crops_recorded)} if crops_recorded else {})
        ],
        provenance_note="Saved input overrides, native shape and output timestamps match "
        "the successful receipt. Historical output hashes were not recorded; current "
        "source hashes are frozen here. Native label IDs and the complete saved "
        "XY field are retained. Plane 45 shows broader cell cross-sections than plane 35; "
        "no labels were repaired or regenerated. XY masks use alpha 0.5.",
        rows=rows,
    )
    (destination / "tom20_label_free.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    main()
