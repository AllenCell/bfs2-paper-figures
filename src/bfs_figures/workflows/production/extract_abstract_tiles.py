"""Extract the nine image tiles of the graphical abstract from the BFS2 summary renders.

The graphical abstract shows one column per imaging modality. Its tiles are
crops of the rendered BFS2 summary movies and stills, taken at fixed times and
fixed crop boxes. This workflow copies those source pixels without resampling
and without any brightness, contrast or colour change, and records the source
file hashes, frame times, crop boxes and the length of each source's own 20 µm
scale bar. Display mapping is applied later, by the figure workflow, where the
legend describes it.

The source folder is not part of this repository. Its copy on the VAST archive is
read by default; point ``BFS_ABSTRACT_RENDERS`` at another copy. ``ffmpeg`` must be
on the path to decode the movie frames.

#production

## Example usage

```bash
GROUP=$BFS_REPRO_VAST_MOUNT/BFS_paper_2026/Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks
BFS_ABSTRACT_RENDERS=$GROUP/published_run_records/bfs_movies bfs-figures extract-abstract-tiles
```
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.data_locations import archive_path

OUTPUT = DATA_DIR / "abstract_modalities"
SOURCE_ENV = "BFS_ABSTRACT_RENDERS"
ARCHIVED_RENDERS = archive_path(
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/published_run_records/bfs_movies"
)
"""The renders' archive copy, read when ``BFS_ABSTRACT_RENDERS`` is unset."""

ASPECT = 382 / 287
"""Tile width over height in the abstract; every crop box has this shape."""

SCALE_BAR_PX = {
    "ref_lumenoid_S21_16x9.mp4": 85,
    "rotation_S21_still.png": 101,
    "lattice_tracks_1x1_still.png": 105,
    "labelfree_tom20_16x9.mp4": 121,
}
"""Measured length, in source pixels, of the 20 µm bar each render draws."""

# name: (source, frame time in seconds or None for a still, x offset of the view
# inside the frame, crop centre x, crop centre y, crop half-height) in source pixels.
# The spinning-disk movie shows membrane (left half) and nuclei (right half) from
# one camera, so a view is addressed by its half and the same in-view coordinates.
TILES = {
    "spinning_membrane": ("ref_lumenoid_S21_16x9.mp4", 1.4, 0, 492, 588, 262),
    "spinning_nuclei": ("ref_lumenoid_S21_16x9.mp4", 1.4, 960, 492, 588, 262),
    "spinning_cell_masks": ("ref_lumenoid_S21_16x9.mp4", 7.42, 0, 500, 500, 250),
    "spinning_nuclear_masks": ("ref_lumenoid_S21_16x9.mp4", 10.55, 960, 455, 552, 264),
    "lowlight_raw": ("rotation_S21_still.png", None, 0, 482, 626, 300),
    "lowlight_restored": ("rotation_S21_still.png", None, 0, 1465, 626, 284),
    "tracked": ("lattice_tracks_1x1_still.png", None, 0, 986, 842, 284),
    "labelfree_brightfield": ("labelfree_tom20_16x9.mp4", 1.5, 0, 959, 581, 320),
    "labelfree_virtual": ("labelfree_tom20_16x9.mp4", 5.5, 0, 948, 574, 256),
    "labelfree_masks": ("labelfree_tom20_16x9.mp4", 15.0, 0, 952, 552, 232),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _frame(path: Path, seconds: float | None) -> np.ndarray:
    from PIL import Image

    if seconds is None:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))
    with tempfile.TemporaryDirectory() as scratch:
        png = Path(scratch) / "frame.png"
        command = ["ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(path)]
        subprocess.run(
            [*command, "-frames:v", "1", "-y", str(png)],
            check=True,
        )
        with Image.open(png) as im:
            return np.asarray(im.convert("RGB"))


def main(output: Path = OUTPUT) -> str:
    """Write ``tiles.npz`` and ``metadata.json`` under ``data/abstract_modalities``."""
    folder = Path(os.environ.get(SOURCE_ENV) or ARCHIVED_RENDERS)
    if not folder.is_dir():
        raise SystemExit(
            f"{folder} is not a folder. Set {SOURCE_ENV} to the folder holding the BFS2 summary "
            "renders, or mount the VAST archive (BFS_REPRO_VAST_MOUNT) to read its copy."
        )
    if shutil.which("ffmpeg") is None:
        raise SystemExit(
            "ffmpeg is not on the PATH, and it decodes the summary movies. Install ffmpeg "
            "(apt install ffmpeg, brew install ffmpeg or conda install -c conda-forge ffmpeg) "
            "and rerun."
        )
    source = folder
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    tiles: dict[str, dict] = {}
    frames: dict[tuple[str, float | None], np.ndarray] = {}
    for name, (filename, seconds, x_offset, cx, cy, half_height) in TILES.items():
        key = (filename, seconds)
        if key not in frames:
            frames[key] = _frame(source / filename, seconds)
        half_width = half_height * ASPECT
        x0, x1 = int(x_offset + cx - half_width), int(x_offset + cx + half_width)
        y0, y1 = int(cy - half_height), int(cy + half_height)
        frame = frames[key]
        if x0 < 0 or y0 < 0 or x1 > frame.shape[1] or y1 > frame.shape[0]:
            raise ValueError(f"{name}: crop {x0, y0, x1, y1} leaves the {filename} frame")
        arrays[name] = np.ascontiguousarray(frame[y0:y1, x0:x1])
        tiles[name] = {
            "source": filename,
            "frame_time_s": seconds,
            "crop_x0_y0_x1_y1": [x0, y0, x1, y1],
            "source_px_per_20um": SCALE_BAR_PX[filename],
        }
    asset = directory / "tiles.npz"
    np.savez_compressed(asset, **arrays)
    metadata = {
        "asset": asset.name,
        "asset_sha256": _sha256(asset),
        "sources": {name: _sha256(source / name) for name in sorted(SCALE_BAR_PX)},
        "tiles": tiles,
        "note": (
            "Source pixels copied without resampling or display adjustment. "
            "Scale-bar lengths are those drawn by each source render."
        ),
    }
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return f"wrote {len(arrays)} tiles to {asset}"
