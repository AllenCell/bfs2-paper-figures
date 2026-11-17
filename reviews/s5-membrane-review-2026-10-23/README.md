# Shared membrane review: 24 sites across irradiance, depth and CNR

> The completed human review is now analyzed in [the 24-site validation report](../s5-membrane-validation-2026-10-23/README.md). Both the current rule and tested replacement need revision; Supplement 5 remains unchanged. This page preserves the earlier preparation/audit record.

## Open this version

Double-click **`F:\BFS_membrane_boundary_review_20261023\START_MEMBRANE_REVIEW.cmd`**.
The working sheet is **`F:\BFS_membrane_boundary_review_20261023\ANNOTATE_MEMBRANES.csv`**.
Use this new folder rather than the 22 October version or the intermediate `_round2` folder.

There are **24 total sites, with 21 awaiting a point/verdict**. MB02, MB04 and MB07 have been
carried forward and need no repeat annotation. The viewer opens on a pending site; completed
sites are placed last. Their original physical coordinates and confidence are unchanged.
Your first eight annotations, including the incorrect boundaries and comments, are archived
byte-for-byte in `round1_archive/ANNOTATE_MEMBRANES.csv`. Nothing was overwritten on F:.

## One point per site

Click the **centre of the real membrane band where it crosses the cyan guide**. That is now
one shared anatomical reference for both raw/restored images and both fine-tuned models.
**F2 only swaps images; it does not require a second annotation or change your point.**
Use either image and adjacent planes to identify the membrane; restored is not automatically
truth. If neither image supports a confident location, use the ambiguous/unlocatable verdict.
Do not choose a location merely because a model outline agrees with it.

| Action | Shortcut |
|---|---|
| Next / previous site | N / Shift+N |
| Raw / restored image | F2 |
| Show / hide model outlines | F3 |
| CPSAM / cpdino outlines | F4 |
| Selected cell / neighboring labels | F5 |
| Ambiguous shared boundary | F6 |
| Cannot locate the anatomical boundary | F7 |
| Return to requested XY plane | F8 |
| XY / XZ / YZ context | F9 |
| Clear shared point/verdict | Alt+Delete |

All changes save immediately. A new click replaces the point for that site. Confidence and notes
are optional. When the guide is not on the appropriate membrane, explain the problem in notes;
an off-guide click is retained and flagged, not snapped or discarded. Normal letter navigation
requires focus in the image rather than the notes text box. Point markers persist when swapping
images. Showing model outlines is recorded as exposure even after hiding them again.

## What changed in response to the notes

Directions below follow napari's Y-down view, not the vertically flipped earlier static plot.

| Original site | Follow-up | Action |
|---|---|---|
| MB01, ref 68 | MB01R | Move guide to the right wall; keep the annotated missed arc as an error example |
| MB03, ref 105 | MB03R | Move guide to the top wall |
| MB05, ref 198 | MB05R | Move guide to the bottom wall |
| MB06, ref 536 | MB06R, ref 549 | Replace with a different deep low-irradiance cell |
| MB08, ref 690 | MB08R | Lower the XY plane from 89 to 87 µm |
| MB02, MB04, MB07 | Same IDs | Keep completed high-confidence points unchanged |

The relocated guides are **candidate correct-edge controls**, not certified correct boundaries.
The old erroneous interfaces remain separate observations. Moving a guide must not erase an error
or make a whole-cell score appear better. `review_actions.json` links every refinement to its
original note and records which original poor/ambiguous sites need special interpretation.

`ORIGINAL_SHARED_BOUNDARIES.csv` converts all eight original **restored** annotations to shared
points, without averaging the raw/restored MB01 clicks or choosing whichever best fits a model.
The complete original CSV preserves both MB01 clicks. Original MB06 and MB08 remain flagged in
the action log as poor/ambiguous sites; their replacement does not make those original points valid.

## Sampling and the development/test split

| Cell-centroid depth band | High irradiance | Low irradiance |
|---|---:|---:|
| 0–30 µm | 3 | 3 |
| 30–60 µm | 3 | 3 |
| 60–90 µm | 3 | 3 |
| 90–150 µm | 3 | 3 |
| Total | 12 | 12 |

- Six stacks: high S00/S07/S13; low S00/S08/S12.
- Actual selected cell centroids span 17.35–103.10 µm; local raw membrane CNR spans 0.7486–7.358.
  Band membership does not claim coverage out to 150 µm. The current XY plane may differ from
  the cell-centroid depth shown in the table and interface.
- Existing ten sites form part of the calibration set. Fourteen additions are selected by
  depth and within-band CNR quantiles, with deterministic wall/plane choices and complete crop
  support. Selection does not use boundary-offset values or agreement with a peak selector.
- **Sixteen active sites are for calibration. Eight are held out**, one per depth band and
  irradiance, from different stacks (high S13 and low S12). The assignments are fixed before
  receiving the new human points and appear in `site_inventory.csv` and `manifest.json`.
- **Do not use held-out annotation errors to select thresholds, choose a peak rule, or tune the
  metric. Freeze the candidate first, then evaluate those eight sites once.** If that evaluation
  drives another repair, new independent sites are required for subsequent validation.

This is a small diagnostic sample with targeted cases, not an unbiased population estimate.
The paired-mask eligibility requirement does not assess detection misses. Some deep sites may
be unresolvable; keep and report those outcomes instead of replacing them with easy examples.
Correct-looking controls and original misplaced interfaces are both necessary to test whether
the metric distinguishes good from bad boundaries. No Supplement 5 plot or benchmark score has
been changed at this stage.

![High irradiance review sites](review_sites_H.png)

![Low irradiance review sites](review_sites_L.png)

## Provenance and reproduction

All source images/masks are reused from disk; no inference was run. Crop data are losslessly
compressed in the F: review folder. Original source paths, label mapping, physical voxel spacing,
ROI origins, array/crop SHA256 checksums and sampling rules are in `manifest.json`. The published
reference-object table remains the source of depth and local CNR. These are not viewport CNRs.

Guides are fixed XY transects (±4 µm); annotations store physical source-volume positions, not
only distances from the guide. The guide anchor is not ground truth. Subsequent evaluation should
compare both models and conditions against the same accepted anatomical point, distinguish
signed under/overextension from absolute error, and track wrong-neighbor peaks, broad bands,
search-window failures and missing signal separately. Unresolved sites stay visible in coverage.

The viewer retains legacy support for the original separate raw/restored CSV; manifests declaring
`annotation_mode: shared` use only shared fields. The repository's `ANNOTATE_MEMBRANES.starting.csv`
contains the three imported annotations and 21 blank rows. **Do not copy it over a completed
working sheet.** The viewer uses atomic writes, backups and external-edit protection.

From the figures repository, with the source datasets available:

```bash
uv run python scripts/refine_membrane_review.py \
  --source /mnt/f/BFS_membrane_boundary_review_20261022 \
  --output /mnt/f/BFS_membrane_boundary_review_new_round2
uv run python scripts/expand_membrane_review.py \
  --source /mnt/f/BFS_membrane_boundary_review_new_round2 \
  --output /mnt/f/BFS_membrane_boundary_review_new
```

Copy the current `view_membrane_review.py` and `membrane_review_data.py` scripts into the new folder,
with `launch_membrane_review.cmd` renamed `START_MEMBRANE_REVIEW.cmd`. The launcher uses the
existing Windows BFS napari environment. Each build refuses to overwrite an existing output
directory. The original human sheet's checksum is recorded and rechecked before completion.
