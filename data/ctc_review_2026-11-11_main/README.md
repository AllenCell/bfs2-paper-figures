# Supplement 7: the CTC validation on BFS main

BFS main `1f79d49aa3301921c4e1a6a9ee975bec94a20df1` was run on all 38 public CTC sequences with the existing
detections, images and division models, the same harness (sha256 `e8d1c047…`) and the same bfs2 environment as the
2026-10-22 run in `../ctc_review_2026-10-22_current/` (BFS `2f8bea617`). No segmentation was rerun. The GPU was not
used. `run.sh` is the workstation record, kept as run with its workstation paths; nothing in this repository runs it.

34 exported result sets (every mask TIFF and lineage text file) are byte-identical to the 2026-10-22 run. Their
scores were reused only after the ground truth was checked against the archived SHA256 manifest. Four changed and
were scored fresh with py-ctcmetrics 1.3.3: Fluo-N2DL-HeLa 02, Fluo-N3DH-CE 01, PhC-C2DL-PSC 01 and 02, the same
four, with the same CLB, as a rerun on BFS main `df2b8ce56` on 2026-10-30. `hash_receipts.json.gz` keeps every
output and ground-truth hash, `score_reuse_audit.csv` the mode per sequence and `source_scores/` the four scoring
tables.

**Settings.** Main's defaults differ from `2f8bea617`'s by 59 settings, the same in every sequence
(`settings_changes.json`): 58 settings main added and one changed default (`seg_use_bfloat16`, which tracking does
not read). Two of the tracking settings it added switch on new steps: `track_sister_refusion_max_frames` = 1
(BFS #849, which drops a division whose daughter re-fuses into its sister, the likely cause of the four changes;
no run with it off isolates that) and `track_merge_hidden_max_frames` = 2 (a nucleus hidden inside a neighbour for
up to two frames gets its old id back). The other new tracking settings are off. `audit_ctc_validation.py
--accept-settings-change` accepts a change only when every sequence shares it; models, inputs, voxel scales and
frame coverage still have to match.

**What changes in S7.** The BFS means move by at most 3.2e-4 (`changes_vs_previous.csv`). The full-precision mean
CLB is 0.9357010 for BFS (0.9357057 at `2f8bea617`) and 0.9320196 for HOCT, and CLB still wins 19, ties 13 and
loses 6 at four decimals. BIO goes from 17/15/6 to 18/14/6 over all 38 sequences and from 7/8/5 to 8/7/5 over the
20 two-dimensional ones. In panel E only the three BC(0) BFS means change at four decimals, and no bold changes.
These public development sequences are not an official hidden-test ranking. HOCT scores and the published
hidden-test context are unchanged.

## Reproduction

`bfs-figures supp-figure-7` uses these frozen tables. To repeat the run, adapt `run.sh`'s BFS checkout, data and
package locations, then:

1. `scripts/score_ctc_reusing_identical.py` (called by `run.sh`): exact output and ground-truth checks, changed
   sequences scored fresh.
2. `scripts/audit_ctc_validation.py --accept-settings-change` with `--previous` the 2026-10-22 run's `bfs_ctc`
   and `--previous-code` a checkout of `2f8bea617`.
3. `scripts/stage_current_ctc_review.py --code-commit 1f79d49aa --previous
   data/ctc_review_2026-10-22_current/paired_scores.csv --validated-receipt validation_receipt.json`.

The 2026-10-22 run was on `D:\BFS_tracking_figure`, which is now on the VAST archive under
`\\allen\aics\bfs\BFS_paper_2026\CTC_Tracking_Data\BFS_tracking_figure`; `run.sh` reads local copies of the two
folders it needs.
