# Small membrane-boundary annotation pilot

> Superseded for new annotation by the [24-site shared-boundary review](../s5-membrane-review-2026-10-23/README.md). Use that launcher and one anatomical point per site. This page preserves the original pilot instructions.

## Open the prepared review

Double-click `F:\BFS_membrane_boundary_review_20261022\START_MEMBRANE_REVIEW.cmd`.
It uses the existing BFS Windows Python environment with napari 0.9.1.
The folder contains all eight losslessly compressed 3D crops, the viewer, and the CSV.
It does not need to read the full stacks while reviewing. Source images and masks are read-only.

Your working annotations are saved to:
`F:\BFS_membrane_boundary_review_20261022\ANNOTATE_MEMBRANES.csv`.
The CSV in this repository is an empty **template**, not completed human annotation.
Do not replace the working CSV with the template after reviewing.

## Quick instructions

1. Review the membrane crossed by the cyan line. **Click the centre of the visible membrane
   band**, not a model outline. This records one 3D point. Another click replaces that point.
2. Press **F2** to swap restored/raw. Each has its own point and verdict. If raw does not reveal
   a boundary, use **F7**; do not copy the restored point into raw merely to complete the row.
3. Press **N** for the next site, **Shift+N** for the previous site. Changes save immediately.
   Put the pointer/focus back in the image after typing notes to use letter shortcuts.
4. **F6** marks ambiguous (a provisional point can remain); **F7** marks no visible boundary
   (clears the point); **Alt+Delete** resets the current image's point/verdict.
5. Scroll through Z for context. **F9** cycles XY/XZ/YZ; **F8** returns to the requested XY plane.
   Mark the requested crossing in that plane where possible. Off-guide clicks are retained and
   flagged, never snapped onto a peak or silently discarded.

Optional: **F3** toggles model outlines; **F4** switches fine-tuned CPSAM/cpdino;
**F5** toggles the selected cell versus neighboring labels. Both raw/restored prediction masks
are present. Masks are not editable. Showing outlines is recorded in the CSV for both conditions.
Outlines start hidden at each site, and algorithm-selected peaks are not displayed.
Confidence and notes are optional. A `located` verdict is set automatically when you click.
The viewer resumes at the first row with an unreviewed condition.

The first case is the **upper arc Derek circled** in the high-irradiance CPSAM screenshot,
at source XY z=28.5 µm. Napari's default Y direction flips it vertically compared with the
previous plot: it appears toward the bottom of the cell in napari. The cyan line marks
the same anatomical arc. The earlier plotted profile was on the right wall, not this arc.

## Eight sites, with a small review burden

| Case | Acquisition | Cell centroid depth (µm) | Raw local membrane CNR | Purpose |
|---|---|---:|---:|---|
| MB01 / ref 68 | High S00 | 26.61 | 7.358 | User-circled missed membrane arc |
| MB02 / ref 225 | Low S00 | 25.92 | 3.972 | Previously displayed shallow ambiguity |
| MB03 / ref 105 | High S00 | 37.19 | 4.617 | Middle-depth, median-CNR control |
| MB04 / ref 284 | Low S00 | 36.22 | 2.784 | Middle-depth, median-CNR control |
| MB05 / ref 198 | High S00 | 72.61 | 3.121 | Previously displayed deep ambiguity |
| MB06 / ref 536 | Low S00 | 70.51 | 1.301 | Previously displayed deep ambiguity |
| MB07 / ref 58 | High S00 | 22.46 | 5.504 | Lower CNR within the shallow band |
| MB08 / ref 690 | Low S00 | 72.15 | 2.747 | Higher CNR within the deep band |

Depth above is the cell centroid, not necessarily the displayed XY plane. CNR is the saved
local raw membrane CNR from the audited table, not recomputed after image contrast adjustment.
The eight sites yield up to sixteen image-specific judgments. You can stop at any point;
unreviewed rows are not treated as failures or correct boundaries. If time is very limited,
MB01, MB02, MB05 and MB06 address the existing examples first; the other sites provide controls.

![Review sites](review_sites.png)

## Interpretation and validation plan

These are **calibration examples**, not an independent validation set or an unbiased sample.
Four cases are targeted from the previous diagnostic/user screenshot. Four are selected by
depth and within-band CNR, without consulting boundary offsets, with a deterministic right-wall
crossing. Only two acquisitions and cell-centroid depths approximately 22–73 µm are covered;
this does not certify performance at every depth, all stacks, or every type of membrane.

The selected cells are shared between raw/restored and the two models. Guides are fixed XY
transects extending ±4 µm about their anchors. The previously sampled 3D normals were projected
into XY so a single-plane click has an unambiguous interpretation. These guides are therefore
**new sampling geometries**, not exact replicas of the previous 3D profile rays. This also allows
the reviewer to identify a membrane outside the metric's original ±1.5 µm search window.

Each click records full-source voxel ZYX, physical ZYX in µm, signed displacement along the guide,
and perpendicular distance to the guide. The displacement is relative to the fixed guide anchor,
**not a final mask error**. Physical coordinates use the recorded anisotropic voxel spacing and
ROI origin. Coordinates are image-local physical coordinates, not a microscope stage origin.
No snapping, interpolation toward a peak, mask editing, or segmentation inference occurs.

After review:

1. Keep clear points, ambiguous points and invisible boundaries separate. Inspect any off-guide
   point before evaluating a profile; do not silently exclude it.
2. Sample both images and both model masks at the same accepted anatomical crossing. Compare
   signed under/overextension and absolute distance to the human membrane centre.
3. Evaluate nearest/strongest/prominence-based candidates against the human point and record
   wrong-neighbor selection, missing peak, search-window failure and broad/ambiguous bands.
4. Use these annotations to repair/calibrate the rule. Reserve new sites or leave-site-out checks
   for subsequent testing; do not tune and report independent accuracy on these same eight sites.
5. Keep Supplement 5 unchanged until that comparison supports its interpretation. A human centre
   of a fluorescent band is an optical boundary reference, not proof of exact biological membrane
   position below the resolution of the image.

## Reproducibility and safeguards

- `manifest.json` records every source path, ROI, array/asset SHA256, physical spacing, label mapping,
  sampling direction, source-table checksum and case-selection rule. The 86 MB of crop data stay
  in the prepared F: folder rather than bloating Git history.
- Data source: `data/boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz` and the saved
  images/masks listed in the manifest. The prior audit's four padded crops are reused unchanged.
- New code: `scripts/build_membrane_review.py`, `scripts/membrane_review_data.py`,
  `scripts/view_membrane_review.py`, `scripts/launch_membrane_review.cmd`.
- The viewer uses native napari [Points layers](https://napari.org/stable/howtos/layers/points.html)
  and [key bindings](https://napari.org/dev/api/napari.Viewer.html).
- CSV writes are atomic, preserve a before-review backup and reject conflicting external edits.
  If Excel locks the CSV, close Excel and retry. Do not run two reviewers on the same CSV.
- Coordinate round-trip, anisotropy, independent raw/restored verdicts, notes, invalid points and
  external-edit protection have automated tests. The Windows GUI smoke test uses a disposable CSV,
  never the human annotation sheet.

Rebuild into a **new** directory from the previous diagnostic intermediates:

```bash
uv run python scripts/build_membrane_review.py \
  --diagnostic results/boundary-depth-diagnostic \
  --output /mnt/f/BFS_membrane_boundary_review_new
```

The diagnostic intermediates were made with the boundary-depth audit of 22 October 2026, which is
not kept in this repository; [the validation report](../s5-membrane-validation-2026-10-23/README.md)
supersedes it.
Copy the two viewer/data scripts into the generated folder and copy the launcher there as
`START_MEMBRANE_REVIEW.cmd`. No new GPU evaluations are needed.
