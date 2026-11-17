"""Freeze a completed Beaker (Linux H200) out-of-core scaling receipt; producer data unchanged."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
DONE = re.compile(
    r"out-of-core segmentation done in (?P<seconds>[\d.]+)s: nuclei (?P<nuclei>\d+), cells \S+, "
    r"scratch (?P<scratch>[\d.]+) GiB, RAM budget (?P<budget>[\d.]+) GiB"
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def portable(path, run_dir, job_dir):
    """Name a source by the input folder it came from, never by this machine's absolute path."""
    for label, root in (("run-dir", run_dir), ("job-dir", job_dir)):
        if path.is_relative_to(root):
            return f"{label}/{path.relative_to(root).as_posix()}"
    return path.name


def stage(run_dir, volume_metadata, job_dir, snapshot, snapshot_date, previous_snapshot, data=None):
    """Write ``<data>/<snapshot>/`` (default: this repository's ``data/``)."""
    run_dir, volume_metadata, job_dir = (p.resolve() for p in (run_dir, volume_metadata, job_dir))
    data = Path(data) if data is not None else ROOT / "data"
    destination = data / snapshot
    if destination.exists():
        raise ValueError("Refusing to overwrite a frozen snapshot")
    receipt = json.loads((run_dir / "result.json").read_text())
    _, series, point, variant = receipt["arm"].split("__")[:4]
    if (
        receipt["state"] != "complete"
        or not variant.startswith("OOC")
        or "H200" not in receipt["gpu"]
    ):
        raise ValueError("Only a completed Beaker H200 OOC run can be imported")
    done = [m for m in map(DONE.search, (run_dir / "run.log").read_text().splitlines()) if m]
    if len(done) != 1 or int(done[0]["nuclei"]) != receipt["n_nuclei"]:
        raise ValueError("The run log's completion line disagrees with the receipt")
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
            source=portable(mask, run_dir, job_dir),
            shape=shape,
            dtype=str(dtype),
            pages=len(image.pages),
            compression=image.pages[0].compression.name,
            bigtiff=image.is_bigtiff,
            bytes=before.st_size,
            sha256=digest(mask),
        )
    if (before.st_size, before.st_mtime_ns) != (mask.stat().st_size, mask.stat().st_mtime_ns):
        raise ValueError("Saved output changed during verification")
    volume = json.loads(volume_metadata.read_text())
    if volume["shape"] != shape or volume["voxels"] != receipt["input_voxels"]:
        raise ValueError("Independent input-volume metadata disagree with receipt")
    spec = json.loads((job_dir / f"spec_h200_{variant.split('_', 1)[-1].lower()}.json").read_text())
    records, files = [], {}
    sources = {
        name: run_dir / name
        for name in (
            "result.json",
            "monitor.tsv",
            "run.log",
            "beaker_workload.json",
            "beaker_job.log",
        )
    }
    sources["metadata.json"] = (
        run_dir / f"volumes/PreprocessCrops/{point}_nuclei_3d_flows_masks_metadata.json"
    )
    sources["input_volume.json"] = volume_metadata
    # what the job ran: driver, job spec and the parameter set it named
    sources["job/tvox_seg_job.py"] = job_dir / "code/tvox_seg_job.py"
    sources["job/spec.json"] = job_dir / f"spec_h200_{variant.split('_', 1)[-1].lower()}.json"
    sources["job/params.json"] = job_dir / "code" / Path(spec["params_json"]).name
    # Assemble the snapshot beside its destination and rename it into place last, so a failed
    # import leaves nothing behind for the overwrite guard to refuse on the next attempt.
    staging = Path(tempfile.mkdtemp(prefix=f".{snapshot}.", dir=destination.parent))
    try:
        for name, source in sources.items():
            before = source.stat()
            content = source.read_bytes()
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Run evidence changed during import")
            files[name] = f"raw/beaker/{receipt['arm']}/{name}"
            target = staging / files[name]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            records.append(
                dict(
                    file=f"data/{snapshot}/{files[name]}",
                    source=portable(source, run_dir, job_dir),
                    sha256=hashlib.sha256(content).hexdigest(),
                    bytes=len(content),
                )
            )
        manifest = dict(
            snapshot_date=snapshot_date,
            previous_snapshot=previous_snapshot,
            scope=(
                f"Completed {receipt['input_voxels'] / 1e9:.8f} Gvox Beaker H200 OOC point; "
                "prior snapshots unchanged"
            ),
            runs=[
                dict(
                    arm=receipt["arm"],
                    point=point,
                    series=series,
                    variant=variant,
                    platform="linux_beaker",
                    files=files,
                    output_mask=output,
                    log_completion=dict(
                        segmentation_seconds=float(done[0]["seconds"]),
                        n_nuclei=int(done[0]["nuclei"]),
                        scratch_gib=float(done[0]["scratch"]),
                        ram_budget_gib=float(done[0]["budget"]),
                    ),
                    count_method="compact nuclear label count from completed receipt",
                    validation=(
                        "Saved mask shape/dtype/BigTIFF and full file hash verified; input-volume "
                        "metadata independently checked; receipt count matches the run log"
                    ),
                )
            ],
            files=records,
        )
        (staging / "source_index.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(
        f"Imported {receipt['input_voxels'] / 1e9:.8f} Gvox / "
        f"{receipt['n_nuclei']:,} nuclei into {destination}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--volume-metadata", type=Path, required=True)
    parser.add_argument(
        "--job-dir", type=Path, required=True, help="the job folder (holds code/ and spec_*.json)"
    )
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--snapshot-date", required=True)
    parser.add_argument("--previous-snapshot", required=True)
    args = parser.parse_args()
    if Path(args.snapshot).name != args.snapshot:
        parser.error("Snapshot must be one directory name inside data/")
    stage(
        args.run_dir,
        args.volume_metadata,
        args.job_dir,
        args.snapshot,
        args.snapshot_date,
        args.previous_snapshot,
    )


if __name__ == "__main__":
    main()
