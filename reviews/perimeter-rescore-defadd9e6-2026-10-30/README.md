# Human perimeter review, rescored on the regenerated masks (2026-10-30)

The two perimeter review rounds (`reviews/perimeter-validation-2026-10-23`,
`reviews/perimeter-round2-validation-2026-10-23`) compared fine-tuned CPSAM and cpdino masks with
human-marked membrane points. Those masks came from TensorRT 10 FP16 engines with numerical errors;
Figure 3's masks were regenerated on BFS main `defadd9e6` (BFS #864), so the review is rescored on
them. The human points, radial guides, crop boxes, raw and restored images and every human status
are unchanged.

## What changed and what did not

- Each plane's reference and four predictions are cut from the regenerated volumes at the original
  crop box. The reference cell is the new label that best matches the original one; all 56 match
  mutually, with IoU 0.994 or higher, and three were renumbered (P2_F3-H-S00_70-80 214 -> 215,
  P2_F3-L-S18_70-80 416 -> 415, P2_F3-L-S18_80-90 431 -> 430).
- Each prediction's target is the reference cell's best-overlap prediction in the regenerated
  boundary-alignment table (restored-image scoring). That rule reproduces all 224 original targets
  from the table they were drawn from. Targets changed on 6 of 24 round-1 and 13 of 32 round-2 planes.
- The strict offset changed on 170 of 2,304 round-1 and 162 of 3,072 round-2 edge rows.
  The CNR orientation and human metadata are byte-identical to the published round-2 files.
- The fragment flag for MB15 (F3-H-S07, reference 336) is carried over from the original review.

## Validation of the tool

`scripts/rescore_perimeter_human_masks.py --check`, given the published Figure 3 scores and the
published S5 boundary-alignment table, rebuilt every original crop array and target label and
reproduced every published mask status; offsets agree to 4.4e-16 um (round 1 was exported by an
earlier scorer revision whose last bit differs on 6 rows).

## Contents

- `round1/`: `manifest.json` (cases with new crop hashes, labels and `rescored_from`),
  `mask_measurements_with_coverage.csv` in the published round-1 layout (mask-dependent columns
  replaced), and the scorer's own export in `scoring/`.
- `round2/`: `manifest.json` and the scorer output, in the published round-2 layout.
- The regenerated crops are in `D:/BFS_repro_main_20261027/republish_v5/s5_perimeter/v5_round{1,2}`;
  every manifest case records each crop's sha256.

## Reproduce

```bash
for r in 1 2; do
  uv run python scripts/rescore_perimeter_human_masks.py --round $r \
    --scores data/figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv \
    --table data/boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz \
    --crops /mnt/d/BFS_repro_main_20261027/republish_v5/s5_perimeter/v5_round$r \
    --out results/perimeter-rescore/round$r
done
uv run python scripts/stage_perimeter_human_review.py \
  --round1 reviews/perimeter-rescore-defadd9e6-2026-10-30/round1 \
  --round2 reviews/perimeter-rescore-defadd9e6-2026-10-30/round2 \
  --crops /mnt/d/BFS_repro_main_20261027/republish_v5/s5_perimeter/v5_round1
```

The rescore writes its crops under `results/perimeter-rescore/round$r/crops/` and reads every
recorded `D:`/`F:` path through its VAST copy; compare its output with `round1/` and `round2/`. It
also reads the original review's eight reference masks (`cell.tif` under
`F:\BFS_final_figures_20260921\jobs\F3_cpdino_restored_*` and
`F:\BFS_CAAX_z_smoothing_20260919\restored`), which are not on VAST, so it does not run from the
archive and `scripts/rebuild_from_vast.py` does not cover it.
