"""Stage native sections for Figure 1C without rerunning inference.

Fluorescence channels and masks share one verified field and native plane.
Label-free inputs/outputs share their own field. The TOM20 semantic and instance
examples share the same denoised image, native plane and central crop.
The full source masks remain unmodified; no z projection or label reassignment.
Nellie is displayed as native-resolution surfaces of all labels in the full volume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bfs_figures.library.data_locations import archive_path, workstation_path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/platform_examples"
STACK = "3500008832_20260623_F7_10_S0"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(path: Path) -> dict:
    # an archive copy is recorded as the workstation path the committed metadata always named
    location = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else workstation_path(path)
    return {"path": location, "sha256": digest(path), "bytes": path.stat().st_size}


def recorded_as(recorded: str, path: Path, project: Path) -> bool:
    """True when a receipt's recorded input is this file of the project, wherever it is read now.

    Receipts record the workstation path; the project may since be read from the archive.
    """
    relative = f"{project.name}/{path.relative_to(project).as_posix()}"
    return recorded.replace("\\", "/").endswith("/" + relative)


def stage_fluorescence(project: Path) -> list[dict]:
    """Reuse paired H2B/CAAX channels and native masks from one acquisition."""
    import tifffile

    scene = "3500008161_20251118_Nikon1_25.23_40.6_S0"
    folder = project / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / scene
    h2b_path = folder / f"{scene}_C1_T0001.tif"
    caax_path = folder / f"{scene}_C0_T0001.tif"
    nuclei_path = project / (
        f"segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/{scene}/"
        f"{scene}_C1_T0001_cp_masks.tif"
    )
    cells_path = project / (
        "training/training/CAAX_eval_cpdinoGT_high/preprocessed/model_cpsam/eval_masks/"
        f"{scene}_C0_T0001_cp_masks.tif"
    )
    receipt_path = project / (
        f"performance_reports/provenance_run/{scene}/provenance_run_20260809_184915_ed95be99.json"
    )
    receipt = json.loads(receipt_path.read_text())
    if not receipt["success"]:
        raise ValueError("The paired nuclear segmentation receipt must be successful")
    params = receipt["request_params"]
    for key, expected in (("nuclei_input_override", h2b_path), ("cyto_input_override", caax_path)):
        if not recorded_as(params[key], expected, project):
            raise ValueError("Paired channels differ from the saved segmentation input")
    z = 30
    arrays = []
    shapes = []
    for path in (h2b_path, caax_path, nuclei_path, cells_path):
        with tifffile.TiffFile(path) as tif:
            shapes.append(tif.series[0].shape)
            arrays.append(tif.pages[z].asarray())
    if len(set(shapes)) != 1 or shapes[0] != (305, 994, 916):
        raise ValueError("Paired channels and both masks must share native ZYX dimensions")
    h2b, caax, nuclei, cells = arrays
    spacing = [
        float(params["extra_params"]["voxel_z_um"]),
        float(params["extra_params"]["voxel_xy_um"]),
    ]
    np.savez_compressed(DEST / "fluorescence_channels.npz", h2b=h2b, caax=caax)
    np.savez_compressed(DEST / "nuclei.npz", image=h2b, labels=nuclei)
    np.savez_compressed(DEST / "cells.npz", image=caax, labels=cells)
    common = dict(
        xy_um=spacing[1],
        scale_bar_um=20,
        z_index=z,
        z_um=z * spacing[0],
        scene=scene,
        timepoint=1,
        volume_shape_zyx=list(shapes[0]),
        selection="Same native XY plane and field for the two-colour input and both masks",
    )
    return [
        dict(
            common,
            id="fluorescence_channels",
            title="H2B + CAAX",
            kind="multichannel",
            asset="fluorescence_channels.npz",
            channels={"h2b": 1, "caax": 0},
            colours={"h2b": "magenta", "caax": "cyan"},
            display_normalization="Each full native plane: percentiles 1 and 99.5; additive RGB",
            sources=[source(h2b_path), source(caax_path), source(receipt_path)],
        ),
        dict(
            common,
            id="nuclei",
            title="Cellpose: nuclei",
            kind="instance",
            asset="nuclei.npz",
            model=params["model_nuc"],
            run_id=receipt["run_id"],
            processing=dict(
                cellprob=params["nuclei_cellprob_threshold"],
                anisotropy=params["anisotropy"],
                downsample=params["downsample"],
                harmonization=params["relabel_mode"],
                boundary_mode=params["boundary_mode"],
            ),
            provenance_note=(
                "Successful saved run and matching output timestamp; current hashes captured, "
                "historical output checksum unavailable."
            ),
            sources=[source(h2b_path), source(nuclei_path), source(receipt_path)],
        ),
        dict(
            common,
            id="cells",
            title="Cellpose: cells",
            kind="instance",
            asset="cells.npz",
            model="Fine-tuned CPSAM, historical Figure 3 evaluation",
            sources=[
                source(caax_path),
                source(cells_path),
                source(ROOT / "data/figure3_colonies/metadata.json"),
            ],
        ),
    ]


def set_shared_display_crops(examples: list[dict]) -> None:
    """Bound all positive XY labels, with a 5% margin, without deleting any labels."""
    by_id = {e["id"]: e for e in examples}
    for input_key, keys in (
        ("fluorescence_channels", ("nuclei", "cells")),
        ("label_free_brightfield", ("label_free_nuclei", "label_free_cells")),
    ):
        foreground = None
        for key in keys:
            with np.load(DEST / by_id[key]["asset"]) as data:
                mask = data["labels"] > 0
            foreground = mask if foreground is None else foreground | mask
        yy, xx = np.where(foreground)
        if not len(yy):
            raise ValueError("Cannot frame an empty example")
        pad = int(np.ceil(max(np.ptp(yy) + 1, np.ptp(xx) + 1) * 0.05))
        y0, y1 = max(0, int(yy.min()) - pad), min(foreground.shape[0], int(yy.max()) + pad + 1)
        x0, x1 = max(0, int(xx.min()) - pad), min(foreground.shape[1], int(xx.max()) + pad + 1)
        assert foreground[y0:y1, x0:x1].sum() == foreground.sum()
        for key in (input_key, *keys):
            by_id[key]["display_crop_yx"] = [y0, y1, x0, x1]
            by_id[key]["display_crop_rule"] = (
                "Union of all positive nuclei and cell mask pixels, plus 5% margin; "
                "identical crop within column; full native arrays retained"
            )


def stage_label_free(project: Path) -> list[dict]:
    """Reuse the verified saved label-free virtual channels and native mask planes."""
    import tifffile

    scene = "3500008816_20260624_B2_1_S0"
    receipt_path = project / (
        "performance_reports/provenance_run/"
        + scene
        + "/provenance_run_20260828_070953_ec97a823.json"
    )
    receipt = json.loads(receipt_path.read_text())
    if not receipt["success"]:
        raise ValueError("The label-free segmentation run did not complete successfully")
    params = receipt["request_params"]
    extra = params["extra_params"]
    spacing = [float(extra["voxel_z_um"]), float(extra["voxel_xy_um"])]
    examples = []
    for compartment, channel, model_key, override in (
        ("nuclei", 4, "model_nuc", "nuclei_input_override"),
        ("cells", 5, "model_cyto", "cyto_input_override"),
    ):
        stem = f"{scene}_C{channel}_T0001"
        image_path = project / "preprocessed/LabelFree_Crop" / scene / f"{stem}.tif"
        mask_path = project / "segmented/LabelFree_Crop_3d_flows" / scene / f"{stem}_cp_masks.tif"
        if not recorded_as(params[override], image_path, project):
            raise ValueError(
                "Selected virtual channel differs from the recorded segmentation input"
            )
        with tifffile.TiffFile(image_path) as image_tif, tifffile.TiffFile(mask_path) as mask_tif:
            shape = image_tif.series[0].shape
            if shape != mask_tif.series[0].shape or len(shape) != 3:
                raise ValueError("Label-free image and mask native dimensions do not agree")
            z = shape[0] // 2
            image = image_tif.pages[z].asarray()
            labels = mask_tif.pages[z].asarray()
            if image.shape != shape[1:] or labels.shape != shape[1:]:
                raise ValueError("Expected one native XY plane per TIFF page")
        key = "label_free_" + compartment
        parameter_prefix = "nuclei" if compartment == "nuclei" else "cell"
        np.savez_compressed(DEST / f"{key}.npz", image=image, labels=labels)
        examples.append(
            dict(
                id=key,
                title="Nuclei" if compartment == "nuclei" else "Cells",
                kind="instance",
                asset=f"{key}.npz",
                column="label_free",
                xy_um=spacing[1],
                scale_bar_um=20,
                z_index=z,
                z_um=z * spacing[0],
                scene=scene,
                channel=channel,
                timepoint=1,
                selection=(
                    "Middle native z plane and full saved XY field, shared by virtual nuclei/cells"
                ),
                model=params[model_key],
                virtual_channel_model=extra["lf_model_variant"],
                processing=dict(
                    cellprob=params[f"{parameter_prefix}_cellprob_threshold"],
                    anisotropy=params["anisotropy"],
                    downsample=params["downsample"],
                    flow_smooth_z=params[f"{parameter_prefix}_flow3d_smooth_z"],
                    flow_smooth_xy=params[f"{parameter_prefix}_flow3d_smooth_xy"],
                    harmonization=params["relabel_mode"],
                    boundary_mode=params["boundary_mode"],
                    keep_unmatched=params["keep_unmatched"],
                ),
                sources=[source(image_path), source(mask_path), source(receipt_path)],
                run_id=receipt["run_id"],
                provenance_note=(
                    "Saved paths, input overrides, shapes and file timestamps agree "
                    "with the successful "
                    "2026-08-28 receipt. That historical receipt did not store output checksums; "
                    "current source SHA-256 hashes are captured here."
                ),
            )
        )
    bf_channel = int(extra["bf_channel_index"])
    bf_path = project / "preprocessed/Raw_Crop" / scene / f"{scene}_C{bf_channel}_T0001.tif"
    with tifffile.TiffFile(bf_path) as bf_tif:
        if bf_tif.series[0].shape != shape:
            raise ValueError("Brightfield and virtual channels must share the saved native field")
        brightfield = bf_tif.pages[z].asarray()
    bf_asset = "label_free_brightfield.npz"
    np.savez_compressed(DEST / bf_asset, image=brightfield)
    bf_example = dict(
        id="label_free_brightfield",
        title="Brightfield input",
        kind="intensity",
        asset=bf_asset,
        column="label_free",
        xy_um=spacing[1],
        scale_bar_um=20,
        z_index=z,
        z_um=z * spacing[0],
        scene=scene,
        channel=bf_channel,
        timepoint=1,
        volume_shape_zyx=list(shape),
        selection="Same native midpoint plane and full saved XY field as virtual channels",
        sources=[source(bf_path), source(receipt_path)],
        run_id=receipt["run_id"],
        channel_name=json.loads(extra["channel_name_map"])[f"C{bf_channel}"],
        provenance_note=(
            "Saved raw transmitted-light channel identified by the recorded bf_channel_index; "
            "scene, timepoint, native shape, crop and z plane match virtual C4/C5. "
            "Current source hashes are recorded; no historical input checksum was saved."
        ),
    )
    return [bf_example, *examples]


def stage_instance_surfaces(
    labels: np.ndarray,
    spacing: list[float],
    asset_name: str = "nellie_3d.npz",
    *,
    step_size: int = 1,
    destination: Path | None = None,
) -> dict:
    """Extract every native label's 0.5 isosurface without smoothing or decimation.

    The asset is written to ``destination`` (default ``DEST``, read when called).
    """
    from scipy.ndimage import find_objects
    from skimage.measure import marching_cubes

    vertices, faces, face_ids = [], [], []
    offset = 0
    voxel_size = np.asarray(spacing)
    for label_id, region in enumerate(find_objects(labels), start=1):
        if region is None:
            continue
        binary = np.pad(labels[region] == label_id, 1)
        try:
            verts, tris, _, _ = marching_cubes(
                binary,
                level=0.5,
                spacing=tuple(spacing),
                step_size=step_size,
                allow_degenerate=False,
            )
        except (RuntimeError, ValueError):
            if step_size == 1:
                raise
            verts, tris, _, _ = marching_cubes(
                binary,
                level=0.5,
                spacing=tuple(spacing),
                step_size=1,
                allow_degenerate=False,
            )
        verts += (np.asarray([part.start for part in region]) - 1) * voxel_size
        vertices.append(verts[:, ::-1])
        faces.append(tris + offset)
        face_ids.append(np.full(len(tris), label_id, dtype=np.int32))
        offset += len(verts)
    ids, counts = np.unique(labels, return_counts=True)
    foreground = ids > 0
    triangle_ids = np.concatenate(face_ids)
    if not np.array_equal(np.unique(triangle_ids), ids[foreground]):
        raise ValueError("The surface asset must retain every original positive label ID")
    asset = (destination or DEST) / asset_name
    np.savez_compressed(
        asset,
        vertices_xyz_um=np.concatenate(vertices).astype(np.float32),
        faces=np.concatenate(faces).astype(np.int32),
        face_label_ids=triangle_ids,
        label_ids=ids[foreground],
        label_voxel_counts=counts[foreground],
        shape_zyx=np.asarray(labels.shape),
        spacing_zyx_um=voxel_size,
    )
    return dict(
        render_mode="instance_surface_3d",
        surface_asset=asset.name,
        surface_asset_sha256=digest(asset),
        volume_shape_zyx=list(labels.shape),
        instance_count=int(foreground.sum()),
        foreground_voxels=int(counts[foreground].sum()),
        camera=dict(elevation_deg=27, azimuth_deg=-54, projection="orthographic"),
        surface_method=(
            "Per-label marching cubes at 0.5; native voxel grid; no smoothing, "
            "decimation, downsampling or removal of labels. Zero padding closes "
            "surfaces at saved-volume boundaries. Coordinates use physical voxel sizes."
            if step_size == 1
            else f"Display-only marching cubes at 0.5 with step {step_size}; native fallback for "
            "thin objects. Every positive label retained; source masks unchanged. "
            "Physical coordinates and zero-padded volume boundaries."
        ),
        colour_mapping="Deterministic hue = (label ID * golden-ratio conjugate) mod 1",
    )


def stage_structures(
    project: Path, *, destination: Path | None = None, stack: str = STACK
) -> list[dict]:
    """TOM20 denoised, MegaSeg and Nellie entries of ``stack``; assets go to ``destination``."""
    import tifffile

    destination = destination or DEST
    stem = f"{stack}_C1_T0001"
    folder = project / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / stack
    image_path = folder / f"{stem}.tif"
    nellie_path = (
        folder
        / "nellie_output/nellie_necessities"
        / (f"{stem}-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif")
    )
    output = project / "segmented/structure_megaseg_denoised" / stack
    megaseg_path = output / f"{stem}_megaseg_masks.tif"
    receipt_path = output / "first_timepoint_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "complete" and receipt["nellie_unchanged"]
    assert digest(image_path) == receipt["input"]["sha256"]
    assert digest(megaseg_path) == receipt["output"]["sha256"]
    assert digest(nellie_path) == receipt["nellie_reference"]["sha256"]
    image = tifffile.imread(image_path)
    megaseg = tifffile.imread(megaseg_path)
    nellie = tifffile.imread(nellie_path)
    if image.ndim != 3 or image.shape != megaseg.shape or image.shape != nellie.shape:
        raise ValueError("TOM20 image, MegaSeg and Nellie must share native ZYX dimensions")
    z = image.shape[0] // 2
    side = min(512, image.shape[1], image.shape[2])
    y0, x0 = (image.shape[1] - side) // 2, (image.shape[2] - side) // 2
    region = (z, slice(y0, y0 + side), slice(x0, x0 + side))
    low, high = (float(x) for x in np.percentile(image[region], (1, 99.5)))
    examples = []
    for key, title, kind, labels, path in (
        ("megaseg", "MegaSeg: semantic", "semantic", megaseg, megaseg_path),
        ("nellie", "Nellie: instances", "instance", nellie, nellie_path),
    ):
        np.savez_compressed(destination / f"{key}.npz", image=image[region], labels=labels[region])
        examples.append(
            dict(
                id=key,
                title=title,
                kind=kind,
                asset=f"{key}.npz",
                xy_um=receipt["spacing_zyx_um"][2],
                scale_bar_um=10,
                z_index=z,
                z_um=z * receipt["spacing_zyx_um"][0],
                crop_yx=[y0, y0 + side, x0, x0 + side],
                scene=stack,
                timepoint=1,
                channel=1,
                display_limits=[low, high],
                selection=(
                    "Middle native z plane and centered 512-pixel XY crop; identical "
                    "for both methods, independent of predictions"
                ),
                model=(
                    "BFS MegaSeg DynUNet, epoch 750, sigmoid > 0.5"
                    if key == "megaseg"
                    else "Nellie mitochondria instance labels; 0.16 um XY/0.3 um Z run"
                ),
                sources=[source(image_path), source(path), source(receipt_path)],
                inference_provenance=receipt,
            )
        )
    spacing = receipt["spacing_zyx_um"]
    examples[0].update(
        stage_instance_surfaces(megaseg, spacing, "megaseg_3d.npz", destination=destination)
    )
    examples[0]["render_mode"] = "semantic_surface_3d"
    examples[0]["title"] = "MegaSeg: 3D semantic"
    examples[0]["colour_mapping"] = "Single gold foreground class"
    examples[0]["foreground_class_count"] = examples[0].pop("instance_count")
    examples[-1].update(stage_instance_surfaces(nellie, spacing, destination=destination))
    examples[-1]["title"] = "Nellie: 3D instances"
    for example in examples:
        example["selection"] = (
            "Full native volume for 3D rendering; z_index and crop_yx describe "
            "the retained native XY companion asset"
        )
    volume_asset = destination / "tom20_denoised_volume.npz"
    np.savez_compressed(volume_asset, image=image, spacing_zyx_um=spacing)
    denoised = dict(
        id="tom20_denoised",
        title="Denoised TOM20",
        kind="intensity",
        asset=volume_asset.name,
        render_mode="intensity_volume_3d",
        volume_shape_zyx=list(image.shape),
        xy_um=spacing[2],
        scale_bar_um=10,
        scene=stack,
        timepoint=1,
        channel=1,
        camera=examples[-1]["camera"],
        display_limits=[0.0, float(np.percentile(image, 99.5))],
        transfer_function=dict(
            step_um=0.3, density_per_um=1.0, opacity_exponent=2.0, colour_exponent=0.5
        ),
        selection="Full native denoised volume, matching both segmentation views",
        sources=[source(image_path), source(receipt_path)],
    )
    result = [denoised, *examples]
    stage_structure_details(result, image, megaseg, nellie, spacing, destination=destination)
    return result


def stage_structure_details(examples, image, megaseg, nellie, spacing, *, destination=None):
    """Save matching native 3D overview crops and a spatially selected detail."""
    destination = destination or DEST
    from scipy import ndimage

    target = np.asarray(nellie.shape) * [0.5, 0.5, 0.35]
    objects = ndimage.find_objects(nellie)
    ids = np.unique(nellie)
    ids = ids[ids > 0]
    centers = np.asarray([[(sl.start + sl.stop - 1) / 2 for sl in objects[i - 1]] for i in ids])
    index = np.argmin(np.linalg.norm((centers - target) * spacing, axis=1))
    center = np.rint(centers[index]).astype(int)
    half_size = np.array([15, 37, 37])
    lower = np.maximum(0, center - half_size)
    upper = np.minimum(nellie.shape, center + half_size)
    detail_bounds = np.column_stack((lower, upper)).ravel().tolist()
    y0, x0 = (np.asarray(image.shape[1:]) - 512) // 2
    overview_bounds = [0, image.shape[0], int(y0), int(y0 + 512), int(x0), int(x0 + 512)]
    overview_origin = np.asarray(overview_bounds)[::2]
    marker = (np.asarray(detail_bounds).reshape(3, 2) - overview_origin[:, None]).ravel()
    for name, bounds in (("overview", overview_bounds), ("detail", detail_bounds)):
        region = tuple(slice(bounds[i], bounds[i + 1]) for i in (0, 2, 4))
        cropped = image[region]
        asset = destination / f"tom20_{name}_volume.npz"
        np.savez_compressed(asset, image=cropped, spacing_zyx_um=spacing)
        camera = dict(
            elevation_deg=30,
            azimuth_deg=-60,
            roll_deg=12,
            projection="orthographic",
            scale_bar_um=10 if name == "overview" else 2,
            scale_fontsize_pt=28,
        )
        if name == "overview":
            camera["roi_bounds_zyx"] = marker.tolist()
        else:
            camera["scale_fontsize_pt"] = 64
            camera["scale_bar_start_xyz_um"] = [1, -1, -0.5]
            camera["scale_text_offset_xyz_um"] = [0, -0.6, -0.9]
        common = dict(
            source_crop_zyx=bounds,
            volume_shape_zyx=list(cropped.shape),
            camera=camera,
            selection=(
                "Centered 512x512 XY overview, all native Z planes"
                if name == "overview"
                else "30x74x74 native ROI at the instance bounding-box center nearest fixed "
                "50% Z, 50% Y, 35% X location; all labels in the region retained"
            ),
            boundary_note="Labels intersecting the crop edge are clipped to the shown region",
        )
        examples[0][name] = dict(
            common,
            asset=asset.name,
            asset_sha256=digest(asset),
            render_mode="intensity_volume_3d",
        )
        for e, labels, key in zip(
            examples[1:], (megaseg, nellie), ("megaseg", "nellie"), strict=True
        ):
            surface = stage_instance_surfaces(
                labels[region], spacing, f"{key}_{name}_3d.npz", destination=destination
            )
            surface.update(common)
            e[name] = surface
            if key == "megaseg":
                surface["render_mode"] = "semantic_surface_3d"
                surface["foreground_class_count"] = surface.pop("instance_count")
        for e in examples:
            e[name]["anchor_label_id"] = int(ids[index])
            e[name]["physical_size_zyx_um"] = (np.asarray(cropped.shape) * spacing).tolist()


def stage_restoration(project: Path) -> list[dict]:
    """Use the approved two-channel restoration recipe and verify its source hashes."""
    from stage_figure1_restoration import stage_restoration as stage_approved

    return stage_approved(project, destination=DEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restoration-project",
        type=Path,
        required=True,
        help="single_tp_3500008568_20260501_25_5 (archived across figure folders: "
        "see release/vast_path_map.tsv)",
    )
    parser.add_argument(
        "--fluorescence-project",
        type=Path,
        required=True,
        help="CAAX_FineTuning (archived across figure folders: see release/vast_path_map.tsv)",
    )
    parser.add_argument(
        "--tom20-project",
        type=Path,
        default=archive_path(
            "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/Tom20_str"
        ),
    )
    parser.add_argument(
        "--label-free-project",
        type=Path,
        default=archive_path(
            "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/"
            "published_run_records/bfs_3.14t_ProcessingTest"
        ),
    )
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    examples = [
        *stage_fluorescence(args.fluorescence_project),
        *stage_label_free(args.label_free_project),
        *stage_structures(args.tom20_project),
        *stage_restoration(args.restoration_project),
    ]
    set_shared_display_crops(examples)
    for row in examples:
        row["asset_sha256"] = digest(DEST / row["asset"])
    payload = dict(
        schema_version=10,
        view="Input images above fluorescence, label-free and structure segmentation outputs",
        examples=examples,
        pending=[],
    )
    (DEST / "metadata.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Staged {len(examples)} verified examples in {DEST}")


if __name__ == "__main__":
    main()
