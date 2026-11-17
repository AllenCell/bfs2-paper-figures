"""Surface-area-to-volume of every predicted object, against its own ellipsoid.

For Figures S7/S8. Each object's surface area is measured on its smoothed
surface (marching cubes on the mask blurred by one voxel), not on the voxel
staircase: at 0.5 x 0.16 um voxels the staircase over-states the area of a
sphere by roughly half. Its volume is the voxel count. The object's semi-axes
come from its second moments (a uniform ellipsoid has variance a^2/5 along
each axis), and the reference is the ellipsoid with those axis ratios scaled to
the object's volume; its area uses Thomsen's formula (error < 1.1%).

* ``sa_v_um`` -- measured surface area / volume (1/um).
* ``sa_v_ellipsoid_um`` -- the same for the volume-matched ellipsoid.
* ``sa_v_ratio`` -- their ratio: 1 for a smooth ellipsoid, above 1 for a rougher
  or more irregular boundary. Scale-free, so objects of any size compare.
* ``axis_c_over_a``, ``axis_b_over_a`` -- shortest and middle over longest
  semi-axis; an oblate object has b/a near 1 and c/a well below it.
* ``roughness`` -- the surface area over the area of the same mask smoothed at
  ROUGHNESS_SCALE_UM (an isotropic Gaussian in physical units): about 1 for any
  shape that is smooth at that scale, convex or not, and higher for boundary
  irregularity finer than it. Used for cells, which are neither ellipsoids nor
  convex. (A convex-hull ratio was tried first and rejected: a concave body can
  have less surface than its hull, so it mixed concavity with roughness.)
* ``touches_border`` -- the object reaches the edge of the stack, where the mask
  is cut; its SA:V describes the cut, not the object.

Validated on voxelised ellipsoids at these spacings (sphere, oblate, prolate,
triaxial): ``sa_v_ratio`` 1.004-1.017, and 1.035 / 1.145 once the boundary is
roughened by 5% / 15% (``tests/test_boundary_alignment.py``).

Everything is read from the saved Figure 2/3 masks; nothing is re-segmented.

#production #vast

## Example usage

```bash
bfs-figures boundary-alignment-shape
```
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bfs_figures.library.data_locations import archive_path, readable
from bfs_figures.workflows.production.boundary_alignment import FULL_TABLES

MANIFEST = archive_path(
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
    "regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5/optimized/manifest.json"
)
SPACING = {"H": (0.5, 0.161888, 0.161888), "L": (0.5, 0.1625, 0.1625)}
THOMSEN_P = 1.6075
MIN_VOXELS = 100
ROUGHNESS_SCALE_UM = 0.4  # shape-insensitive to ~0.02 on ellipsoid, cube and concave test shapes


def _smoothed_area(binary, spacing, sigma_um):
    """Surface area (um^2) of the mask after an isotropic Gaussian of sigma_um."""
    from scipy import ndimage
    from skimage.measure import marching_cubes, mesh_surface_area

    sigma = tuple(sigma_um / s for s in spacing)
    pad = [int(np.ceil(4 * g)) + 1 for g in sigma]
    vol = np.pad(binary, [(q, q) for q in pad]).astype(np.float32)
    smooth = ndimage.gaussian_filter(vol, sigma=sigma, mode="constant")
    if smooth.max() <= 0.5:
        return np.nan
    verts, faces, _, _ = marching_cubes(smooth, level=0.5, spacing=tuple(spacing))
    return float(mesh_surface_area(verts, faces))


def ellipsoid_area(a, b, c):
    """Surface area of an ellipsoid with semi-axes a, b, c (Thomsen, error < 1.1%)."""
    p = THOMSEN_P
    return 4 * np.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)


def object_shape(binary: np.ndarray, spacing) -> dict:
    """Volume, smoothed surface area, moment axes and SA:V against the volume-matched ellipsoid."""
    from scipy import ndimage
    from skimage.measure import marching_cubes, mesh_surface_area

    spacing = np.asarray(spacing, dtype=np.float64)
    volume = float(binary.sum()) * float(np.prod(spacing))
    smooth = ndimage.gaussian_filter(
        np.pad(binary, 2).astype(np.float32), sigma=1.0, mode="constant"
    )
    if smooth.max() > 0.5:
        verts, faces, _, _ = marching_cubes(smooth, level=0.5, spacing=tuple(spacing))
        area = float(mesh_surface_area(verts, faces))
        coarse_area = _smoothed_area(binary, spacing, ROUGHNESS_SCALE_UM)
    else:  # too thin (e.g. one z plane) to keep a surface at this blur: no area
        area = coarse_area = np.nan
    coords = np.argwhere(binary) * spacing
    eig = np.sort(np.clip(np.linalg.eigvalsh(np.cov(coords.T)), 0, None))[::-1]
    a, b, c = np.sqrt(5 * eig)
    scale = (volume / (4 / 3 * np.pi * a * b * c)) ** (1 / 3) if a * b * c > 0 else np.nan
    area_ell = ellipsoid_area(a * scale, b * scale, c * scale)
    return {
        "volume_um3": volume,
        "surface_area_um2": area,
        "sa_v_um": area / volume,
        "sa_v_ellipsoid_um": area_ell / volume,
        "sa_v_ratio": area / area_ell,
        "roughness": area / coarse_area,
        "axis_b_over_a": b / a,
        "axis_c_over_a": c / a,
    }


def mask_shapes(mask_path, spacing) -> pd.DataFrame:
    """object_shape for every object of one saved mask (bounding-box crops)."""
    import tifffile
    from scipy import ndimage

    mask = tifffile.imread(readable(mask_path))  # a recorded workstation path: its archive copy
    rows = []
    for i, sl in enumerate(ndimage.find_objects(mask)):
        if sl is None:
            continue
        label = i + 1
        binary = mask[sl] == label
        if binary.sum() < MIN_VOXELS:
            continue
        # an object cut by the stack edge gets a flat face that is not its surface
        border = any(s.start == 0 or s.stop == n for s, n in zip(sl, mask.shape, strict=True))
        rows.append({"label_id": label, "touches_border": border, **object_shape(binary, spacing)})
    return pd.DataFrame(rows)


def main(n_jobs: int = 8) -> str:
    """Shape table for every saved prediction (and pre-harmonisation CAAX mask)."""
    from concurrent.futures import ProcessPoolExecutor

    manifest = json.loads(MANIFEST.read_text())
    jobs = []
    for e in manifest:
        spacing = SPACING[e["group"].split("-")[1]]
        for key, path in e["predictions"].items():
            model, inp = key.rsplit("_", 1)
            jobs.append((e, model, inp, "saved", path, spacing))
            if e["channel"] == "membrane":
                pre = str(Path(path).parent / "cell_before_harmonization.tif")
                jobs.append((e, model, inp, "pre_harmonization", pre, spacing))
    with ProcessPoolExecutor(n_jobs) as pool:
        frames = list(
            pool.map(mask_shapes, [j[4] for j in jobs], [j[5] for j in jobs], chunksize=1)
        )
    written = []
    for number, figure in ((2, "nuclei"), (3, "membrane")):
        out = [
            f.assign(stack=e["stack"], model=model, input=inp, masks=kind)
            for (e, model, inp, kind, _, _), f in zip(jobs, frames, strict=True)
            if e["channel"] == figure
        ]
        table = pd.concat(out, ignore_index=True)
        FULL_TABLES.mkdir(parents=True, exist_ok=True)
        table.to_csv(FULL_TABLES / f"figure{number}_shape.csv.gz", index=False)
        written.append(f"figure{number}: {len(table):,} objects")
    return "wrote " + "; ".join(written) + f" into {FULL_TABLES}"


if __name__ == "__main__":
    print(main())
