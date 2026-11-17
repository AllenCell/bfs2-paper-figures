"""Freeze a completed native-Windows scaling receipt without editing producer data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_run(run_dir, volume_metadata, destination, snapshot):
    """Copy one completed run's evidence under ``destination``; return (run entry, file records).

    ``volume_metadata`` (the input volume's own shape/voxel record) may be None, as for the
    first Windows runs, which were imported without one.
    """
    receipt = json.loads((run_dir / "result.json").read_text())
    _, series, point, variant = receipt["arm"].split("__")
    if receipt["state"] != "complete" or variant != "OOC" or receipt["platform"] != "win32":
        raise ValueError("Only a completed native-Windows OOC run can be imported")
    mask = run_dir / "masks/nuclei_cp_masks.tif"
    before = mask.stat()
    with tifffile.TiffFile(mask) as image:
        shape = list(image.series[0].shape)
        dtype = image.series[0].dtype
        if shape != receipt["output_shape"] or np.prod(shape) != receipt["input_voxels"]:
            raise ValueError("Saved output dimensions disagree with receipt")
        if np.iinfo(dtype).max < receipt["n_nuclei"]:
            raise ValueError("Output dtype cannot represent the recorded label count")
        output = dict(
            source=str(mask),
            shape=shape,
            dtype=str(dtype),
            pages=len(image.pages),
            compression=image.pages[0].compression.name,
            bytes=before.st_size,
            sha256=digest(mask),
        )
    if (before.st_size, before.st_mtime_ns) != (mask.stat().st_size, mask.stat().st_mtime_ns):
        raise ValueError("Saved output changed during verification")
    if volume_metadata is not None:
        volume = json.loads(volume_metadata.read_text())
        if volume["shape"] != shape or volume["voxels"] != receipt["input_voxels"]:
            raise ValueError("Independent input-volume metadata disagree with receipt")
    records, files = [], {}
    sources = {
        name: run_dir / name for name in ("result.json", "memory.tsv", "counters.csv", "run.log")
    }
    sources["metadata.json"] = (
        run_dir / f"volumes/PreprocessCrops/{point}_nuclei_3d_flows_masks_metadata.json"
    )
    if volume_metadata is not None:
        sources["input_volume.json"] = volume_metadata
    for name, source in sources.items():
        before = source.stat()
        content = source.read_bytes()
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Run evidence changed during import")
        target = destination / "raw/windows" / receipt["arm"] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        files[name] = target.relative_to(destination).as_posix()
        records.append(
            dict(
                file=f"data/{snapshot}/{files[name]}",
                source=str(source),
                sha256=hashlib.sha256(content).hexdigest(),
                bytes=len(content),
            )
        )
    run = dict(
        arm=receipt["arm"],
        point=point,
        series=series,
        variant=variant,
        platform="win32",
        files=files,
        output_mask=output,
        count_method="compact nuclear label count from completed receipt",
        validation=(
            "Saved mask shape/dtype and full file hash verified; "
            "input-volume metadata independently checked"
        ),
    )
    return run, records, receipt


def stage(run_dir, volume_metadata, snapshot, snapshot_date):
    destination = ROOT / "data" / snapshot
    if destination.exists():
        raise ValueError("Refusing to overwrite a frozen snapshot")
    run, records, receipt = import_run(run_dir, volume_metadata, destination, snapshot)
    manifest = dict(
        snapshot_date=snapshot_date,
        previous_snapshot="segmentation_scaling_2026-10-06_windows",
        scope="Completed 353.52225792 Gvox native-Windows OOC addendum; prior snapshots unchanged",
        runs=[run],
        files=records,
    )
    (destination / "source_index.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Imported {receipt['input_voxels'] / 1e9:.8f} Gvox / "
        f"{receipt['n_nuclei']:,} nuclei into {destination}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--volume-metadata", type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--snapshot-date", required=True)
    args = parser.parse_args()
    if Path(args.snapshot).name != args.snapshot:
        parser.error("Snapshot must be one directory name inside data/")
    stage(args.run_dir, args.volume_metadata, args.snapshot, args.snapshot_date)


if __name__ == "__main__":
    main()
