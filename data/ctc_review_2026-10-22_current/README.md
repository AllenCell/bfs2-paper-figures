# Supplement 7: validated post-fix CTC results

BFS commit `2f8bea617d60d9cad425818932c9198cdb52d9f1` was run on all 38
public CTC sequences using the existing detections, images and division models.
No segmentation was rerun. All benchmark settings, voxel scales and model hashes
match the archived 13 October run. The GPU was not used.

37 exported result sets (every mask TIFF and lineage text file) are byte-identical
to the archive. Their scores were reused only after verifying the corresponding
ground-truth files against the archived SHA256 manifest. PSC-01 changed and was
freshly scored with py-ctcmetrics 1.3.3. `hash_receipts.json.gz` preserves every
output and ground-truth hash; `score_reuse_audit.csv` records the mode per sequence.
`source_scores/` contains the four scoring tables before figure aggregation.

The full-precision mean CLB is 0.9357056575 for BFS and 0.9320196083 for HOCT.
At four-decimal precision BFS wins 19 sequences, ties 13, and loses 6. The changed
PSC-01 CLB is 0.9221656506 (previously 0.9218212013). These public development
sequences are not an official hidden-test ranking. HOCT scores and separate
published hidden-test context have not been rerun or replaced.

## Reproduction

The standard `bfs-figures supp-figure-7` command uses these frozen tables; no
benchmark data or GPU is required to regenerate the figure. `run.sh` is the
workstation-specific execution record, kept as run with its workstation paths; nothing in this
repository runs it. To repeat tracking elsewhere, adapt its
BFS checkout, data and reproduction-package locations first. The postprocessing
scripts in this repository are:

1. `scripts/score_ctc_reusing_identical.py`: exact output/GT checks and changed-case scoring.
2. `scripts/audit_ctc_validation.py`: settings, model, frame and score coverage audit.
3. `scripts/stage_current_ctc_review.py`: preserve HOCT, replace BFS scores and compute means.

The receipts record the original source locations and hashes. The earlier
`data/ctc_review_2026-10-22/` snapshot remains unchanged for comparison.
