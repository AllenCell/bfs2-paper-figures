# Figure 6 methods companion: preprocessing, division calling and lineage reconstruction in a mouse organoid

## Design

A 2 × 2 comparison on one single-cell-derived mouse organoid (Liberali lab, W1-P11 roi00, T1–T600): raw versus denoised z stacks, tracked by BFS or by HOCT. Both inputs come from one `bfs batch` preprocessing run each, starting from the raw OME-Zarr (crop z 24–92, y 0–448, x 32–480). Preprocessing is a fixed black-reference offset and the crop; the denoised arm adds Cellpose 3 `denoise_cyto3` with constant normalisation (C0 raw maximum 3200, C1 raw maximum 16000). Both inputs are segmented by the same fine-tuned Cellpose-SAM model (`liberali_cpsam_v5_epoch_0070`: cpsam fine-tuned on 18 hand-corrected whole frames, epoch-70 checkpoint), 3-D flows, TensorRT FP16, followed by BFS's mitotic mask correction (`seg_mitotic_correction`; its membrane image is the run's own C1, raw in the raw arm). BFS tracks each arm's masks with the `mouse_organoid_mitotic` profile and `track_merge_split_backward`. HOCT tracks the same images and masks (default model `general_v1`, SCIP solver). Code: preprocessing at BFS `e0babdffa` plus the membrane-folder change committed unchanged in `172e3ef74` (PR #848; `bfs2/preprocessing` is identical between the two); segmentation of those images on BFS main `df2b8ce56` (TensorRT engine built by PR #864's export, TensorRT 11.4); tracking at BFS `f75a19f2c` (PR #903). Reproduction from the raw OME-Zarr, headless or in the GUI: BFS `reproducibility/fig6_liberali/`.

## References

Every main panel is scored against hand annotation:

- **Gold masks**, T12–T262 (251 frames, 3,591 nuclei summed over frames), painted by hand starting from the denoised fine-tuned masks. Where a nucleus was not repainted its boundary is that arm's, so segmentation overlap (SEG) favours that arm; panel c therefore reports centroid detection, and SEG is given only in the tables below.
- **Gold divisions**, T13–T400: each division clicked as a mother and two daughters. T13–T272 is the interval with complete gold masks. T273–T400 is held out from the fine-tuning (the tracking settings were chosen against all of T13–T400); divisions born within 2 frames of the fine-tune's training frames (T316, T323, T350) are left out of it.
- **Gold lineage**, T12–T262: the gold masks linked frame to frame by mask overlap, with the gold divisions as the only mother–daughter links (56 tracks, all 26 gold divisions of the interval). Every link the rule could have made differently is listed in `data/gold_lineage_flags.csv`; founders come from matching the four T12 gold nuclei to the four T7 founders.
- **Reviewed founders at T300**: a reviewer resolved, from the images and the gold masks, every T300 nucleus where the fine-tuned BFS denoised tracking and the earlier curated lineage gave different founders (14 founders corrected, none pending). Nuclei on which the two agreed were not reviewed.

The **curated reference lineage** (`sweeps/seg/B4_op/lineage_edits/final/`: 391 tracks and 162 divisions over T1–T600) was built earlier from stock-model denoised BFS tracking plus reviewer edits. No main panel uses it; it remains in the supplementary tables below, the stability and continuity tables, and as the T7 founder anchors and the shared T1–T7 display context. B7 reproduces it through lineage override as a consistency check.

## Panels

(a) The 2 × 2 design. (b) Paired XY/XZ segmentation examples from the fine-tuned model; display contrast is normalised separately for raw and denoised images, and outline colours identify masks. (c) Detection F1 of each arm's tracked output against the gold masks as a trailing 10-frame mean (axis from 90%), the CTC metrics against the gold lineage, and precision, recall and F1 against the gold masks, all over T12–T262. (d) Division F1 against the gold divisions (strict reading) in four windows, T13–T100, T101–T200, T201–T272 and the held-out T273–T400, each dot labelled with its false calls; founder accuracy against the gold lineage (T100, T200, T262) and the reviewed founders (T300). (e) Full lineage trees: the gold lineage (hand-annotated T12–T262; after T262, shaded, the BFS denoised tracking of the matched gold nuclei, a visual reference that is neither hand-corrected nor scored), then each arm's own tracking (T1–T600), BFS above and HOCT below, with predicted divisions that match a gold division filled and false divisions open. Founder families keep a common order and band sizes. The grey T1–T7 segment is the same starting topology in every tree, for alignment only. (f) Cumulative orphan starts and the fraction of tracks lasting at most 10 frames, by the 100-frame window each track starts in (tracks starting after T590 left out); short tracks are not necessarily errors. (g) Tracking time, peak RAM and GPU memory above idle (peak device memory during tracking minus the memory in use just before it) over the full 600-frame timelapse, each run under the same resource monitor; BFS built large frames' overlap costs on the GPU and solved assignments on the CPU, HOCT ran on the GPU.

T1–T6 is a separate acquisition block with unknown z spacing and interval; it supplies display context only. These results describe one organoid.

## Scoring

Voxel sizes are (2, 0.26, 0.26) µm in z/y/x; voxel volume is 0.1352 µm³. BFS same-frame pieces are folded by summed volume and volume-weighted centroids; HOCT single-child CTC gap links are merged into persistent tracks.

**Detection** matches centroids one to one (Hungarian) within 4 µm, with objects below 100 µm³ removed on both sides. Precision is TP/(TP+FP), recall TP/(TP+FN), F1 2TP/(2TP+FP+FN); pooled scores sum the counts over frames before applying these formulas. Each arm is scored on the masks its tracking wrote (BFS tracked masks, HOCT RES masks).

**Gold divisions** (strict reading) count a predicted division only when both predicted daughters lie within 6 µm of the gold daughters (read at the gold frame, or at the prediction's own first frame when later), its birth is within 3 frames of the gold birth, and the predicted mother is the object nearest the gold mother click. Assignment is one to one (Hungarian). False calls are predicted divisions born inside the window that match no gold division. The hidden-daughter reading, a sensitivity check, reads a daughter missing at the gold frame at her first detection within the next 10 frames.

**Founder accuracy** at T300 requires that the matched predicted nucleus descends through the arm's own parent links from the arm track matched to the same reference T7 founder. The denominator holds only nuclei with a known reference founder; unmatched nuclei in it count as incorrect.

**CTC metrics** (panel c against the gold lineage; supplementary against the curated reference) use the uncensored observation graphs with >50% reference-mask overlap (traccuracy 0.4.3). Strict skip-edge scoring is retained. CT, TF, BC and CCA use pinned, unmodified CellTrackingChallenge Python functions. The curated reference's boundaries are BFS-derived, so its SEG is mask concordance, not boundary accuracy.

## Results

### Against the gold annotation (main panels)

| Arm | Detection F1 vs gold masks | Gold SEG (favours BFS DN) | Divisions T13–T272 found / gold, false, F1 | Held out T273–T400 | Founders at T300 |
|---|---:|---:|---|---|---:|
| BFS denoised | 0.995 | 0.982 | 24/27, 5, 0.86 | 14/15, 10, 0.72 | 20/27 |
| BFS raw | 0.989 | 0.894 | 20/27, 12, 0.68 | 13/15, 15, 0.60 | 10/27 |
| HOCT denoised | 0.992 | 0.978 | 19/27, 11, 0.67 | 7/15, 14, 0.39 | 9/27 |
| HOCT raw | 0.985 | 0.890 | 15/27, 28, 0.43 | 7/15, 18, 0.35 | 8/27 |

Hidden-daughter reading, division F1 (T13–T272 / held out): BFS denoised 0.89 / 0.72; BFS raw 0.68 / 0.60; HOCT denoised 0.67 / 0.39; HOCT raw 0.43 / 0.35.

### Against the curated reference (supplementary)

| Arm | Detection F1 | TRA | CT | BC(2) | Division F1 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| BFS denoised | 0.965 | 0.9374 | 0.037 | 0.354 | 0.340 | 49 / 80 / 110 |
| BFS raw | 0.963 | 0.9421 | 0.037 | 0.370 | 0.350 | 53 / 91 / 106 |
| HOCT denoised | 0.964 | 0.9359 | 0.005 | 0.230 | 0.266 | 37 / 82 / 122 |
| HOCT raw | 0.963 | 0.9397 | 0.007 | 0.238 | 0.264 | 40 / 104 / 119 |

### Founder ancestry against the curated reference

| Arm | T100 | T200 | T300 | T400 | T600 |
|---|---:|---:|---:|---:|---:|
| Curated | 8/8 | 16/16 | 27/27 | 47/47 | 82/82 |
| BFS denoised | 7/8 | 9/16 | 7/27 | 12/47 | 18/82 |
| BFS raw | 4/8 | 7/16 | 10/27 | 10/47 | 16/82 |
| HOCT denoised | 5/8 | 6/16 | 11/27 | 10/47 | 4/82 |
| HOCT raw | 2/8 | 2/16 | 5/27 | 8/47 | 1/82 |

### Reference reproduction

- B7 masks identical: 600/600.
- B7 GEFF parent links: 330/330.
- B7 LUT differences: 0.
- B7 parent differences: 0.
- B7 raw frame-list matches (diagnostic): 367/391.

Definitions: [CTC evaluation methodology](https://celltrackingchallenge.net/evaluation-methodology/). Biological routines: [CellTrackingChallenge/py-ctcmetrics](https://github.com/CellTrackingChallenge/py-ctcmetrics); pinned revision and licence are in vendor/ctc_reference. Every number above is read from the scored CSVs at build time. No source image or existing run was modified.

### Against the gold lineage (panels c and d)

| Arm | DET | TRA | LNK | CT | TF | BC(2) | CCA | Founders T100 | Founders T200 | Founders T262 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BFS denoised | 0.9944 | 0.9911 | 0.9695 | 0.3932 | 0.9196 | 0.7925 | 0.7826 | 8/8 | 16/16 | 25/30 |
| BFS raw | 0.9905 | 0.9854 | 0.9516 | 0.2466 | 0.8838 | 0.6316 | 0.5000 | 5/8 | 7/16 | 11/30 |
| HOCT denoised | 0.9918 | 0.9859 | 0.9470 | 0.1951 | 0.8508 | 0.5357 | 0.7600 | 6/8 | 6/16 | 10/30 |
| HOCT raw | 0.9872 | 0.9789 | 0.9235 | 0.1879 | 0.8060 | 0.3768 | 0.2895 | 3/8 | 6/16 | 10/30 |
