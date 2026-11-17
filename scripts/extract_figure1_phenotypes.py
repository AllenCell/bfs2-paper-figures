"""Freeze a real classified XY plane, checking label identity against saved features.

Source files are read only. The figure itself uses the resulting small NPZ and CSV.
Run from the repository root with
``uv run python scripts/extract_figure1_phenotypes.py <February lattice project>``.
That project (``Lattice_20260220_AICS61_H2B``) is not in the VAST paper archive.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

SCENE = "20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399_S0"
OUT = Path("data/platform_examples")


def sources(root: Path) -> dict[str, Path]:
    """The saved masks, image, features, predictions and configuration the plane comes from."""
    return {
        "masks": root
        / "segmented/FixedOffsetCorrected_Denoised_Crop_3d_flows"
        / SCENE
        / f"{SCENE}_C1_T0001_cp_masks.tif",
        "image": root
        / "preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
        / SCENE
        / f"{SCENE}_C1_T0001.tif",
        "features": root
        / "features"
        / "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_features_20260613_205538.csv",
        "predictions": root
        / "classifier_predictions/random_forest_classifier_20260615_111705/predictions.csv",
        "configuration": root / "features/processing_parameters_20260613_205537.csv",
    }


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="the February lattice BFS project")
    paths = sources(parser.parse_args().project)
    predictions = pd.read_csv(paths["predictions"]).query("timepoint == 1")
    features = pd.read_csv(paths["features"]).query("timepoint == 1").set_index("object_id")
    masks = tifffile.imread(paths["masks"])
    ids, counts = np.unique(masks, return_counts=True)
    assert set(ids) - {0} == set(predictions.object_id) == set(features.index)
    config = pd.read_csv(paths["configuration"])
    settings = dict(zip(config.iloc[:, 0], config.iloc[:, 1], strict=True))
    xy, dz = float(settings["voxel_xy_um"]), float(settings["voxel_z_um"])
    volumes = dict(zip(ids, counts * xy * xy * dz, strict=True))
    column = next(c for c in features if "gpu_volume_um3_C1" in c)
    error = max(abs(volumes[i] - row[column]) for i, row in features.iterrows())
    assert error < 0.001, "Mask labels must reproduce archived feature volumes."
    # Illustrate class variety, not agreement: most distinct predicted phases,
    # then most intersected labels; retain first plane in a tie.
    lookup = dict(zip(predictions.object_id, predictions.predicted_class, strict=True))

    def plane_rank(i, volume=masks):
        labels = set(np.unique(volume[i])) - {0}
        return len({lookup[k] for k in labels} - {"uncertain"}), len(labels)

    z = max(range(masks.shape[0]), key=plane_rank)
    plane = masks[z].copy()
    del masks
    with tifffile.TiffFile(paths["image"]) as source:
        image = source.pages[z].asarray() if len(source.pages) > z else source.asarray()[z]
    assert image.shape == plane.shape
    yy, xx = np.where(plane > 0)
    crop = [
        max(0, int(yy.min()) - 35),
        min(plane.shape[0], int(yy.max()) + 36),
        max(0, int(xx.min()) - 35),
        min(plane.shape[1], int(xx.max()) + 36),
    ]
    y0, y1, x0, x1 = crop
    np.savez_compressed(
        OUT / "phenotype_plane.npz", intensity=image[y0:y1, x0:x1], labels=plane[y0:y1, x0:x1]
    )
    predictions.to_csv(OUT / "phenotype_T0001.csv", index=False)
    receipt = {
        "sources": {kind: {"path": str(path), "sha256": sha(path)} for kind, path in paths.items()},
        "selection": (
            "T1; XY plane with most distinct predicted phases, "
            "then most object labels, first in tie"
        ),
        "z_index": z,
        "crop_yx": crop,
        "xy_um": xy,
        "z_um": dz,
        "max_feature_volume_error_um3": error,
        "purpose": (
            "saved predictions, not curated accuracy; spacing from archived feature configuration"
        ),
    }
    (OUT / "phenotype_source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({"z": z, "xy_um": xy, "volume_error": error, "objects": len(predictions)})


if __name__ == "__main__":
    main()
