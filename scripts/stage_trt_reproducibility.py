"""Compare saved TensorRT rebuild outputs without modifying source projects.

Writes comparisons.csv (committed) into --out and its source audit (not committed) into
--audit, under results/ by default.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from bfs_figures.library.data_locations import archive_path, workstation_path

ROOT = archive_path(
    "Fig6_S1_S8-S11_TableS4_organoid_and_scaling/"
    "published_run_records/BFS2_Projects/Project_Liberali_Organoid/sweeps"
)
REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "data/trt_reproducibility_2026-10-22"
AUDIT = REPO / "results/trt_reproducibility_2026-10-22"
STUDY = [
    (
        "denoise",
        "repro_dntest",
        [
            ("a", "b", "Same saved engine"),
            ("a", "c", "Fresh engine"),
            ("c", "d", "Fresh engine"),
            ("d", "e", "Timing-cache replay"),
            ("d", "f", "Timing-cache replay"),
            ("d", "g", "Strict cache replay"),
        ],
    ),
    (
        "segmentation",
        "repro_segtest",
        [
            ("s1", "s2", "Fresh engine"),
            ("s2", "s3", "Timing-cache replay"),
            ("s2", "s4", "Strict cache replay"),
        ],
    ),
]
"""(stage, sweep folder, [(baseline arm, arm, condition)])."""
CHAINS = {
    "denoise": "preprocessed/FixedOffsetCorrected_Denoised_Crop",
    "segmentation": "segmented/FixedOffsetCorrected_Crop_3d_flows",
}
"""Where each stage's arm project holds its three frames, under ``<chain>/<scene>/``."""
SCENE = "fused.ome_S0"


def arms(comparisons: list[tuple[str, str, str]]) -> list[str]:
    return sorted({a for pair in comparisons for a in pair[:2]})


def compare(
    frames: dict[str, dict[str, tuple[list[Path], Path]]],
) -> tuple[pd.DataFrame, list[dict]]:
    """The comparison table and the source list, from {stage: {arm: (frames, run.log)}}."""
    sources = []
    rows = []
    for stage, _, comparisons in STUDY:
        arrays = {}
        for arm in arms(comparisons):
            files, run_log = frames[stage][arm]
            assert len(files) == 3
            arrays[arm] = [tifffile.imread(p) for p in files]
            for path in [*files, run_log]:
                raw = path.read_bytes()
                sources.append(
                    dict(
                        path=workstation_path(path),
                        sha256=hashlib.sha256(raw).hexdigest(),
                        bytes=len(raw),
                    )
                )
            log = run_log.read_text()
            if arm in ("s3", "s4"):
                assert "saved TensorRT timing cache" in log
            for i, array in enumerate(arrays[arm]):
                rows.append(
                    dict(
                        stage=stage,
                        kind="output",
                        arm=arm,
                        baseline="",
                        condition="",
                        timepoint=i + 1,
                        array_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                        objects=int(np.count_nonzero(np.unique(array)))
                        if stage == "segmentation"
                        else None,
                    )
                )
        for baseline, arm, condition in comparisons:
            for i, (a, b) in enumerate(zip(arrays[baseline], arrays[arm], strict=True)):
                assert a.shape == b.shape and a.dtype == b.dtype
                result = dict(
                    stage=stage,
                    kind="comparison",
                    arm=arm,
                    baseline=baseline,
                    condition=condition,
                    timepoint=i + 1,
                    changed_voxels=int(np.count_nonzero(a != b)),
                    voxels=int(a.size),
                    changed_percent=100 * float(np.mean(a != b)),
                )
                if stage == "denoise":
                    result["max_abs_difference"] = int(
                        np.abs(a.astype("int64") - b.astype("int64")).max()
                    )
                else:
                    result["foreground_changed_voxels"] = int(np.count_nonzero((a > 0) != (b > 0)))
                    result["baseline_objects"] = int(np.count_nonzero(np.unique(a)))
                    result["objects"] = int(np.count_nonzero(np.unique(b)))
                rows.append(result)
    return pd.DataFrame(rows), sources


def write(table: pd.DataFrame, sources: list[dict], dest: Path, audit: Path) -> None:
    table.to_csv(dest / "comparisons.csv", index=False)
    assert (
        table[
            table.condition.isin(
                ["Same saved engine", "Timing-cache replay", "Strict cache replay"]
            )
        ].changed_voxels
        == 0
    ).all()
    audit.mkdir(parents=True, exist_ok=True)
    (audit / "source_audit.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                evidence=(
                    "BFS PR 834 and saved output arrays; rebuilt-engine repeatability "
                    "only. No PyTorch comparison in these arms."
                ),
                limitations=(
                    "Three early Liberali frames. Segmentation label mismatch can "
                    "include ID permutation; it is not an instance accuracy score."
                ),
                resolution="Native arrays compared voxelwise without resizing or relabeling.",
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = {
        stage: {
            arm: (
                sorted((ROOT / folder / arm / CHAINS[stage] / SCENE).glob("*.tif")),
                ROOT / folder / arm / "run.log",
            )
            for arm in arms(comparisons)
        }
        for stage, folder, comparisons in STUDY
    }
    table, sources = compare(frames)
    write(table, sources, args.out, args.audit)
    print(table[table.kind == "comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
