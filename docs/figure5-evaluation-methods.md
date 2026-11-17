# Figure 5 evaluation methods

## Acquisition and archived tracking runs

The comparison uses one H2B-labelled AICS61 hiPSC colony from 26 June 2026,
timepoints T100–T299 (200 frames, 5-min intervals; 16 h 35 min elapsed).
BFS uses the validated PR777 two-pass run, commit
96dde40f8aedabc74df395177074455c30c81aec, with 9.5 µm search radius,
1.8 maximum-jump factor, gap closing, merge/split handling, continuation
merging, division recovery and fiducial filtering. The archived BFS and
HOCT tracking records and masks are unchanged. Supplied correction IDs in
annotation notes are preserved but are not applied as graph repairs.

## Review set and annotation handling

The final review combines the 76-case BFS sheet, 96-case HOCT sheet, eight
earlier HOCT start reviews, 28 HOCT link reviews and six BFS terminal-track
reviews. Full tables preserve direct verdicts, earlier scored confirmations,
biological-label transfers, notes and correction fields. A biological-label
transfer certifies an object's class, not an unreviewed lineage relationship.
Good division verdicts confirm displayed identities and timing under the
agreed abbreviated protocol. Bad verdicts with notes but no class remain
rejections without an invented biological class.

The common positive reference contains 106 unique confirmed divisions
(105 BFS-confirmed proposals plus one confirmed HOCT proposal).
The negative set comprises 89 windows: 14 earlier reviewed windows and
75 explicitly rejected HOCT calls. Seventeen separate follow-up cases assess
identity continuity, transient merges, bead separation and segmentation
changes. The reference is selected from tracker proposals and cannot measure
divisions missed by both trackers. Development annotations informed tracker
refinement; this is not a held-out evaluation.

## Event matching and metric definitions

Reference locations are archived mother centroids immediately before daughter
birth. Predicted birth must occur within one frame of the reference birth,
with a predicted mother or daughter within 8 µm. The same rule applies to
both trackers. Each prediction is assigned at most once. Confirmed positive
matches are assigned first and cannot also become false predictions in
neighboring rejected-event windows. Earlier broad negative timing bounds
are retained.

This measures nearby linked division occurrence, not independently matched
daughter identities or mother-mask overlap. Every archived binary prediction
is resolved. The counts for the original PR777 run were as follows; the current
Figure 5 uses the corrected 22 October run, whose counts are given
[below](#restored-author-selected-layout-and-corrected-full-run-22-october-2026):

| Tracker | Predictions | TP | FN | FP | TN |
| --- | ---: | ---: | ---: | ---: | ---: |
| BFS | 106 | 105 | 1 | 1 | 88 |
| HOCT | 157 | 75 | 31 | 82 | 7 |

TN denotes a reviewed negative window without an unmatched false prediction,
not all non-dividing cells. HOCT false predictions comprise 75 direct
rejections and seven matches to earlier non-division windows.

$$P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad
F_1=\frac{2TP}{2TP+FP+FN}.$$

In the original run, BFS precision, recall and F1 are each 0.990566 because FP
and FN both equal one. HOCT values are 0.477707, 0.707547 and 0.570342.
Precision covers all binary predictions; recall and F1 use the joint reviewed
reference. These are division-event metrics, not whole-movie TRA, DET, CLB or
general link accuracy. Historical 39-event CTC marker results and the original July
300-frame dataset remain separate. The current unmatched BFS event is not
a CTC exclusion. Exact event IDs and matching evidence are retained in the
[final review audit](figure5-final-review-2026-10-09.md).

## Noncell filtering and lineage accounting

Cumulative IDs count trajectory segments, not distinct biological cells.
In the original run, BFS writes 372 IDs. Five fiducial drift-reference IDs and
16 reviewed noncell later-start tracks (11 beads, five apoptotic debris) are
excluded: 372 − 5 − 16 = 351. Archived HOCT output already excludes fiducials;
39 reviewed noncell later-start tracks (20 beads, 19 debris) are excluded
from 516 IDs, leaving 477. Whole-track exclusions require no descendants
and no mixed-cell history. Noncell-classified tracks with descendants or
mixed history remain; their removal would erase viable or unresolved history.
Other false splits, fragments and identity discontinuities are not repaired.

The 131 starting cells and 106 confirmed divisions define the budgets:

$$N_{\mathrm{IDs}}^{\mathrm{expected}}(t)=131+2D(t),$$
$$N_{\mathrm{cells}}^{\mathrm{expected}}(t)=131+D(t)-A(t).$$

At T299 these are 343 cumulative IDs and 235 viable cells after two
distinct annotated apoptotic deaths; the unadjusted cell budget is 237.
This assumes no other entry or exit and is based on reviewed events,
not an independent census. Apoptosis does not remove already-created IDs.
The loss is applied at each cell's first absent frame, T176 or T179,
rather than claiming an exact death-onset time. Debris fragments are
not independently counted as deaths.

The filtered graph identity is:

$$N_{\mathrm{final}}=N_{\mathrm{start}}+D_{\mathrm{predicted}}
+N_{\mathrm{later\ parentless}}-N_{\mathrm{terminal}}.$$

For the original run it yields BFS 131 + 106 + 2 − 6 = 233 and HOCT
131 + 157 + 32 − 86 = 234. Single-child continuations make no net cell
contribution. Predicted divisions include false calls; terminal ends include
both confirmed apoptosis and mask/identity errors and are not a death count.
Relative to 235 expected viable cells, signed differences are −0.851064%
and −0.425532%, respectively. Endpoint agreement does not establish correct
lineage reconstruction.

## Annotation tables, audit and reproduction

The [final review audit](figure5-final-review-2026-10-09.md) links the frozen
full annotation tables for both trackers and describes individual disagreements,
apoptotic cells, terminal artifacts and historical matching results. The
[pre-shortening caption archive](figure45-caption-detail-archive-2026-10-12.md)
preserves the complete earlier explanatory record.

Run bfs-figures figure-5 to calculate tables and redraw the current panels
from archived source data and annotations. Run bfs-figures publish-figures
figure-5 to publish artwork and the concise caption from the workflow docstring.

## Paired BFS rerun and amended reference, 21 October 2026

The standard figure command now also evaluates the archived BFS rerun in
`data/lattice_tracking_2026-10-06/review_update_2026-10-21/`.
Its uncompressed JSON SHA-256 is
`1f05b908f7432c59fa6ef5ba82cc48046b03d20763c87c7be1047efa1f21ddab`.
The original BFS and HOCT JSON archives are unchanged. The rerun archive, saved
human verdicts, track correspondence and exclusion transfers are committed, so
reproduction does not depend on access to the original workstation images.

The author moved the reviewed division associated with original parent 136 from
T210 to T211. Its temporal matching window is consequently T210–T212, retaining
the reviewed mother location and 8-µm tolerance. The biological event is retained,
not counted twice or converted into a non-division because a daughter link is
wrong. Both BFS runs still match that window. The original and rerun each have
105 matched events, one missed event, and one unmatched false prediction;
precision, recall and F1 are all 105/106 = 0.990566. HOCT has TP=75, FN=31, FP=82
and TN=7, giving precision 0.477707, recall 0.707547 and F1 0.570342.
Every unmatched binary prediction must match a reviewed negative window; the
comparison raises an error if this coverage accounting fails.

The shared biological exclusion policy removes only confirmed noncells. Original
BFS removes its five fiducials and 16 reviewed noncell tracks. The corresponding
rerun excludes 20 whole tracks, including newly confirmed bead 490, and the three
confirmed bead observations of mixed track 334 at T202–T204. Its later nuclear
history remains. Reviewed nucleus 407 is retained. Historical debris 204 has no
matched rerun track, and is not transferred to the nearest unrelated nucleus.
HOCT retains its previously reviewed 39-track exclusion set.

The resulting original/rerun totals are 351/353 trajectory IDs, 36,982/36,989
object-frame observations and 233/233 final cells. The rerun endpoint accounting
is 131 + 106 + 4 − 8 = 233. HOCT remains 477 IDs and 234 final cells. The two
extra rerun IDs are nucleus 407 and the nuclear portion of mixed track 334.
Neither trajectory-ID totals nor event proximity establish correct lineage links.
Panel B now shows the three paired-run review outcomes; the older 17-case
follow-up scores remain historical tables and are not transferred to the rerun.

### Label349 traced in the moved run

The author was correct: label349 exists in the **T210** tracked TIFF. The earlier
full-volume check at T211 could not resolve the screenshot because the screenshot
was displaying T210. The D: copy has the same tracking JSON SHA-256 as the WSL
archive, so this is not a different run.

T210 label349 contains 132,552 voxels, exactly overlapping segmentation object208.
It is absent from both the final JSON and object-to-track mapping. At T211 it is
absent from the mask too; 87,904 of its previous voxels (66.3%) overlap label353.
T211 label353 also overlaps 158,096 voxels of the separate T210 label353. Thus the
next segmentation combines spatial evidence from both prior objects; this is not
merely a napari color or label-display artifact. The frame trace and temporal
intersection counts are archived in `label349_frame_trace.json`.

BFS v2.37.2 (`3775e399ad1a437f3ac160075dbed3600a2d1fb7`),
`bfs2/tracking/orchestrator.py` lines 2009–2051, applies quality filters after
writing per-timepoint tracked TIFFs and explicitly does not retroactively filter
those TIFFs. This run sets `track_min_length=3`; its log reports 90 short and 24 gappy
tracks removed before the final JSON is saved. Label349 is an isolated T210
identity in the inspected T209–T212 frames, consistent with short-track removal.
There is no per-ID removal receipt, so its specific filter reason is not claimed
as independently logged. No prediction or mask has been changed.

The saved human correction is retained in its observed mask-label namespace:
349/350 are the author-identified daughters at the T210 view, with annotated
division time T211. Event-window scores remain valid as event-proximity scores;
they do not certify daughter links or count every label in the unfiltered TIFFs.
The complete curated frame-to-frame daughter lineage still requires a separate
repair rather than substituting353 for349 globally.

## Restored author-selected layout and corrected full run, 22 October 2026

The author selected `figure_5_update_this_one.pdf` (SHA-256
`031edd07682d029b855c834b3ad8477434d799a26ae7281ccbc01e0fdf94f99d`)
as the layout reference. The six-panel arrangement, two-tracker comparison,
end-count table and editable budget equations are restored from the workflow
before the three-run redesign (source revision `697f379`). Numerical values are
recomputed, not copied from the supplied PDF. Historical paired-run audit tables
remain in the repository.

The standard `bfs-figures figure-5` command now uses the complete corrected BFS
run in `rejoin_fix_full_2026-10-22`. It was first run at
`8ec5ffe7531d538c0e854ba8fa830ca4bab93acb` (BFS PR #842, merged to main as
`2f8bea617d60d9cad425818932c9198cdb52d9f1`) and republished on 11 November 2026 from
BFS main `1f79d49aa3301921c4e1a6a9ee975bec94a20df1` (v2.41.0) with the same masks and
parameters. Every score is unchanged; six track records differ and retained
object-frame observations fall from 36,992 to 36,990. The figure verifies the run/archive and frozen reference
hashes, transfers exclusions by unchanged segmentation observation, recalculates
the census and scores, and requires the reviewed daughter links to be correct.
No original microscopy drive is needed to regenerate the plots.

Current BFS totals are 374 raw IDs and 354 retained IDs. Twenty whole noncell IDs
are removed and confirmed bead observations in mixed tracks are also excluded;
their nuclear observations remain. The endpoint balance is
$131+107+6-11=233$. HOCT remains $131+157+32-86=234$, with 477 retained IDs.
BFS has TP=106, FN=0, FP=1 and TN=88; HOCT has TP=75, FN=31, FP=82 and TN=7.
The single BFS false positive remains the reviewed T278 event. All 107 BFS and
157 HOCT predicted divisions are covered by the fixed 106-positive/89-negative
review windows. These are development-reference event scores, not independent
whole-lineage accuracy.

Panel B's 17 follow-up tests are now replayed rather than inherited. The frozen
`followup_reference.csv` contains the original scorer's query timepoints and
positions from `REVIEW2_FULL` and `FOLLOWUP3_FULL`, with source hashes in its
receipt. The original 4-µm nearest-observation rule checks same-ID continuity or
presence/absence of a division. Replaying the unfiltered original archives
reproduces 17/17 BFS and 7/17 HOCT. Applying the same noncell exclusions as the
current figure gives 17/17 BFS and 6/17 HOCT: the previous HOCT continuity success
for “137's bead-fused daughter carries on as 343 at T202” followed track 369,
which was subsequently annotated and excluded as a noncell. The denominator and
reference queries remain unchanged. These mixed follow-up checks are distinct
from the 106-event recall calculation.

The corrected T210 daughter retains all 132,552 voxels as track 336, linked with
sister 337 to parent 321. T211 remains a fused segmentation; the fix does not
infer a separate hidden mask or trajectory. The confirmed-event budget remains
343 IDs and 235 viable cells after two confirmed apoptotic deaths. Neither
predicted divisions nor extra IDs redefine that reference budget.
