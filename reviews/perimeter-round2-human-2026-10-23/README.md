# Added human perimeter measurements

The second annotation round is now included in the human-comparison plots and
Supplement 5 page 3 (F/G). No automatic membrane locator is used to measure or
select these mask-to-human error pairs. Population panels A–E remain archived
review curves, pending successful automatic locator validation and rescoring.

The new round contains 768 guides, including 664 human-marked boundaries across
28 cell planes; 104 guides are unreviewed. Together with the original review,
there are 1,214 marked boundaries across 51 cell planes on eight stacks.
No new annotation notes were present. Both frozen CSVs matched their live sheets
when checked for this update.

One previously human-flagged fragmented cell remains excluded as an entire cell
from the conditional boundary plots for both models/inputs. Its measurements
remain in the full-data tables. The conditional view contains 50 cell planes:
27 high-irradiance planes for each model, and 23 low-irradiance cpdino / 21 CPSAM
planes. The two additional CPSAM omissions have no eligible raw/restored paired
edge, rather than zero boundary error. All 28 new marked cell planes contribute.

For each model, raw/restored errors use the identical human-marked edges with
one outward target-label crossing and the ray origin inside the target label.
The new round has 16–21 multiple-exit edges per model/input; these remain
coverage outcomes. See `coverage.csv`. No automatic locator acceptance or
mask-error magnitude is used to remove human-marked edges. Distances are radial
in a single native XY plane, not shortest 3D surface distances. A finer ray
sampling grid does not establish optical resolution.

The membrane CNR is measured at each human point in the raw image, using a
normal derived from its two adjacent human perimeter points. Of the 768 guides,
465 have an unflagged positive CNR band; unavailable normals or ambiguous flank
contrast exclude a point only from CNR summaries, not from depth plots.
Fixed-bin summaries average paired edges within cells, cells within stacks,
then equally across stacks. These annotations informed method development;
they are not an independent locator validation set.

The existing eight native image examples remain from the original review.
Diamonds identify added cells in the paired and depth plots. Circle markers
in the CNR plots represent combined binned means, not individual cells.

## Reproduce

From the figure repository, with the native crops available at the source path:

```bash
uv run python scripts/score_perimeter_human.py \
  --manifest reviews/perimeter-round2-validation-2026-10-23/manifest.json.gz \
  --csv reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
  --source /mnt/f/BFS_membrane_perimeter_round2_20261023 \
  --out reviews/perimeter-round2-human-2026-10-23
uv run python scripts/stage_perimeter_human_review.py
uv run bfs-figures membrane-perimeter-review
uv run bfs-figures supp-figure-5
```

The standard figure commands use the committed tables and staged examples; they
do not need the native source drive. Scoring verifies crop checksums and human
voxel/physical coordinates and reads all source data without modification.
`receipt.json` records source and implementation fingerprints.

The direct scorer was also run against the entire original annotation round.
All 2,304 mask rows reproduce its recorded statuses and numerical offsets, and
all 576 CNR guides reproduce the existing human-normal CNR values/statuses
(numerical agreement within 1e-12). The original measurements are reused in the
combined staging tables, not replaced with a different method.

## Verification

- 50 focused perimeter, publication-guard and CRM/PDF tests pass.
- Repository lint and whitespace checks pass.
- Both three-page documents and each separate page pass CRM export checks;
  there are no detected text collisions. Visual inspection confirms clear
  axes, visible markers, the PSF line, and the new-round diamond key.
- Supplement 5 pages 1 and 2 render pixel-for-pixel identically to their
  previously published versions at 2× scale. Only the human-comparison page
  was added; no automatic population score was replaced.

`figure_verification.json` records the verified PDF hashes and build revision.
