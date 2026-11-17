"""Stage the approved Figure 1B recipe as lossless, portable measured volumes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/platform_examples"
RECIPE = ROOT / "reviews/figure1-dual-channel/2026-09-23/provenance.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(path):
    return dict(
        path=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        sha256=digest(path),
        bytes=path.stat().st_size,
    )


def stage_restoration(project=None, *, destination=DEST, recipe=RECIPE):
    """Re-extract the exact approved display grids; verify full source identities."""
    approved = json.loads(recipe.read_text())
    destination.mkdir(parents=True, exist_ok=True)
    examples = []
    for record in approved["native_sources_and_verification"]:
        for row in record["records"]:
            original = Path(row["source"]["path"])
            path = (
                project
                / "preprocessed"
                / Path(*original.parts[original.parts.index("preprocessed") + 1 :])
                if project
                else original
            )
            if digest(path) != row["source"]["sha256"]:
                raise ValueError(f"Source changed from the approved volume: {path}")
            with tifffile.TiffFile(path) as tif:
                shape = tif.series[0].shape
                if list(shape) != row["native_shape_zyx"]:
                    raise ValueError(f"Native shape changed: {path}")
                image = np.stack([tif.pages[z].asarray()[::2, ::2] for z in range(0, shape[0], 2)])
            spacing = np.asarray(row["native_spacing_zyx_um"]) * row["display_stride_zyx"]
            prefix = "restoration_" if record["name"] == "H2B" else "restoration_caax_"
            asset = destination / f"{prefix}{row['key']}_volume.npz"
            reuse = False
            if asset.exists():
                with np.load(asset) as saved:
                    reuse = np.array_equal(saved["image"], image) and np.array_equal(
                        saved["spacing_zyx_um"], spacing
                    )
            if not reuse:
                np.savez_compressed(asset, image=image, spacing_zyx_um=spacing)
            with np.load(asset) as saved:
                if not np.array_equal(saved["image"], image):
                    raise ValueError("Lossless portable asset verification failed")
            entry = dict(
                id=prefix + row["key"],
                key=row["key"],
                title=row["title"],
                kind="intensity",
                asset=asset.name,
                asset_sha256=digest(asset),
                render_mode="oblique_maximum_intensity_3d",
                scene=record["scene"],
                channel=record["channel"],
                channel_name=record["name"],
                wavelength_nm=record["wavelength_nm"],
                timepoint=record["timepoint"],
                volume_shape_zyx=list(image.shape),
                scale_bar_um=20,
                sampling="Common 2x native point sampling in Z/Y/X; no averaging or smoothing",
                selection="Approved complete S21 field, first timepoint; co-acquired H2B/CAAX",
                photobleaching="Not demonstrated: single-timepoint acquisition",
                sources=[source(path)],
                display_rule="Approved channel/stage-specific window and gamma; fixed over depth",
            )
            for key in (
                "native_shape_zyx",
                "native_spacing_zyx_um",
                "display_stride_zyx",
                "camera",
                "display_limits",
                "transfer_function",
            ):
                entry[key] = copy.deepcopy(row[key])
            entry["display_gamma"] = row.get("display_gamma", 1.0)
            if record["name"] == "H2B":
                entry["irradiance_mW_cm2"] = 224
            for evidence in [record["black_reference_projection"], *record["diagnostics"]]:
                entry["sources"].append(copy.deepcopy(evidence))
            settings = path.parents[3] / "configs/processing_parameters.csv"
            entry["sources"].append(source(settings))
            examples.append(entry)
            print(
                f"{entry['id']}: verified {image.shape}, {asset.stat().st_size / 1e6:.1f} MB",
                flush=True,
            )
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    args = parser.parse_args()
    metadata_path = DEST / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    examples = stage_restoration(args.project, recipe=args.recipe)
    metadata["examples"] = [
        e for e in metadata["examples"] if not e["id"].startswith("restoration_")
    ] + examples
    metadata["schema_version"] = 10
    metadata["restoration_recipe"] = source(args.recipe)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
