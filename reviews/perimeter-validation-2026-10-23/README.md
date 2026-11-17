# Perimeter annotation validation, 23 October 2026

**Decision: the frozen automatic membrane locator is not ready to replace the
population measurements in Supplement 5.** The new annotations reveal incorrect
accepted ridges and strong loss of coverage in low-irradiance deep planes. The
original two-page Supplement 5 remains a labelled review draft. This report is
separate from that figure; no Supplement 5 scores or masks were changed.

## Completed review

The untouched annotation CSV contains 550 located boundaries, two ambiguous
boundaries, one invisible boundary and 23 unreviewed guides, out of 576 guides.
Locations cover 23 cell planes from six stacks, three per irradiance. The 24th
plane, `MB24_F3-L-S08_ref804`, has one invisible and 23 unreviewed guides; the
unreviewed guides are not assumed to be invisible. Both irradiances and all four
depth bands have human locations. No additional annotation round is needed to
diagnose the failures below.

All located points have finite coordinates, consistent voxel/physical units,
and the intended XY plane. No annotation was snapped or edited. The maximum
off-guide distance is approximately 0.126 µm. `ANNOTATE_PERIMETERS.csv` is the
finished user file, not the initial empty sheet. Its SHA-256 is
`2473b196d1e472ec3d74c8c1369aa2584d2fe7355449721e4b4124ee7030cf75`.

## Frozen locator versus the new points

The parameters, reference-derived anchors and ray directions were fixed before
this annotation round. Localization runs before accessing the human point. No
human point, verdict or desired error is used to choose or accept a ridge.

| Irradiance | Located edges | Returned | Coverage | Median returned error | Returned errors >1 µm |
| --- | ---: | ---: | ---: | ---: | ---: |
| High | 287 | 185 | 64.5% | 0.091 µm | 9 |
| Low | 263 | 82 | 31.2% | 0.088 µm | 4 |

Across the 267 returned edges, 204 are within one native lateral pixel of the
human mark; 13 are more than 1 µm away, with a maximum of 4.411 µm. These are
point-location disagreements, not optical-resolution estimates. Interpolated
positions can disagree by less than the 0.161888–0.1625 µm pixel spacing without
demonstrating subpixel imaging accuracy.

The native image examples show accepted bright neighboring structures in place
of the intended membrane. The spatial stability test can consistently select the
wrong ridge. For 12 of the 13 errors over 1 µm, no generated candidate lies within
one lateral pixel of the human position. Changing only the final candidate rank
therefore cannot solve the observed failures. The prominence/candidate stage
must retain weak target boundaries in the presence of bright neighbors, with
connected membrane context to disambiguate them. The small reported spatial
scatter does not cover these errors and is not a calibrated confidence interval.

Coverage is particularly problematic at low irradiance: only 5/71 located edges
in the 60–90 µm centroid band are returned, and 0/48 located edges in the deepest
band are returned. An error plot containing only accepted measurements would
condition on the easier remaining boundaries. This demonstrates a selection
problem in this proposed metric; it does not by itself prove the cause of every
trend in the archived, different whole-mask metric. Depth and CNR trends must
not be imposed on the results.

Neither ambiguous point nor the invisible guide was accepted. That is only
three reviewed unresolved locations, not a large specificity evaluation. The
23 unreviewed guides are excluded from that statement.

## Direct mask comparison against the same human boundary

Both fine-tuned CPSAM and cpdino raw/restored masks use each shared human point.
The comparison is a **radial crossing error**, not a surface-normal distance.
Missing or multiple exits are not zero-error observations. The initial scorer
export is preserved in `scoring/`; `mask_measurements_with_coverage.csv` adds the
conservative requirement that the selected label owns the reference-derived ray
origin. Otherwise a displaced fragment can masquerade as a large boundary shift.

Two model/plane combinations fail that origin check: raw CPSAM in
`MB20_F3-L-S12_ref842` and restored CPSAM in `MB08R_F3-L-S00_ref690`.
This is an identity/geometry review flag, not proof that the model is wrong.
Both cases remain in the coverage tables; they are absent from paired radial
error summaries. After all coverage checks, CPSAM has paired errors in 12 high
and nine low cell planes, and cpdino in 12 high and 11 low planes. Each cell is
summarized first, then cells are averaged within each stack. There are only three
stacks per irradiance, and these were targeted development examples. There is
no population-level significance claim.

Within these available pairs, all three low-irradiance stack means favor
restoration for both models, with different magnitudes. High-irradiance results
are mixed. The H-S07 cpdino mean worsens, driven by the `MB15` plane, so a blanket
claim that every boundary improves would be unsupported. Your note
**“mask fragmented”** is preserved at `MB15_F3-H-S07_ref336_A180`, with a native
image example in the report. At that exact ray, all four masks end approximately
0.444 µm inside your mark; other rays around that cell differ. A single XY plane
does not establish whether a label is disconnected in 3D.

## Membrane CNR and angular geometry

The new per-edge CNR uses the same raw membrane band and two local flanks for
both raw and restored masks. It is distinct from the earlier whole-cell
intrinsic CNR. Of 550 marked edges, 415 have no CNR warning; 133 have a contrast
or flank warning and two lack crop context. Warnings are retained, not used to
select the desired trend.

As an orientation sensitivity check only, the adjacent HUMAN points define a
local chord normal at 546 sites. Median radial-to-normal angle is 15.9 degrees,
and the maximum is 56.8 degrees. Using that normal gives 422 unflagged CNR
measurements, but still leaves substantial flank/contrast problems. These human
normals are unavailable to an automatic population scorer, so this diagnostic
is not a validated automatic correction. A local background method must also
handle neighboring membranes and junctions; rotating the sampling strip alone
does not resolve the metric.

## Files and reproduction

- `perimeter_validation.pdf`: summary and nine native image/profile examples.
  Examples include the worst returned edge in each irradiance/depth stratum;
  where no location was returned, the first guide is shown. The noted fragment
  is also included. This is an explicit failure review, not representative
  sampling for an accuracy claim.
- `frozen_locator/measurements.csv`: all 576 decisions, errors and reasons.
- `frozen_locator/by_cell.csv`, `by_stack.csv`, `by_depth.csv`: coverage and
  error summaries with cell/stack counts.
- `accepted_errors_over_one_um.csv`: all 13 large accepted errors, including
  whether an alternative candidate was near the human point.
- `paired_mask_edges.csv`, `paired_mask_cells.csv`, `paired_mask_stacks.csv`:
  the exact matched sets and their aggregates.
- `mask_coverage.csv`: missingness, multiple crossings and origin flags.
- `cnr_orientation_diagnostic.csv`: radial and human-normal CNR, with flags.
- `plan.json` and receipts: source and implementation hashes. Source assets are
  lossless native crops in `F:\BFS_membrane_perimeter_review_20261023\crops`.

From the figure repository, with the F: dataset available (use fresh output
folders for a replay):

```bash
uv run python scripts/score_perimeter_review.py \
  --manifest /mnt/f/BFS_membrane_perimeter_review_20261023/manifest.json \
  --csv reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
  --out /tmp/perimeter-replay/scoring
uv run python scripts/validate_perimeter_annotations.py \
  --manifest /mnt/f/BFS_membrane_perimeter_review_20261023/manifest.json \
  --csv reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
  --out /tmp/perimeter-replay/frozen_locator
```

The report builder reads those tables plus the frozen annotation CSV and
manifest in its `--review` folder, and the original crops from `--source`:

```bash
uv run python scripts/report_perimeter_validation.py \
  --review reviews/perimeter-validation-2026-10-23 \
  --source /mnt/f/BFS_membrane_perimeter_review_20261023
```

The new edges test rules frozen before this round, but the cells themselves were
previously inspected during development. They are not independent held-out
cells, and 550 perimeter points are not 550 independent biological samples.
