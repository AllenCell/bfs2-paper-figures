# Lattice division and parent-link annotation queues

Two editable annotation sheets are provided, one per tracker:

| Sheet | Division calls needing review | Later IDs without a parent | Total rows |
|---|---:|---:|---:|
| BFS | 58 | 18 | 76 |
| HOCT | 79 | 71 | 150 |

The two `ANNOTATE_*_DIVISIONS_AND_PARENTLESS.csv` files are the annotation
sheets. Use the napari loader in this repository to navigate and annotate them.

## Completed joint BFS/HOCT review, 7 October 2026

The standard Figure 5 build now uses `data/lattice_tracking_2026-10-06/completed_hoct_review/` alongside the
unchanged `data/lattice_tracking_2026-10-06/completed_bfs_review/` evidence. The remaining 96 HOCT cases are
complete: one good division, 47 rejected division calls, and 48 rejected
parentless starts. Eight earlier HOCT start verdicts are included. The CSVs,
templates, biological-transfer ledger and hashes are frozen byte-for-byte.

The joint reference has **106 confirmed divisions and 61 non-division windows**.
The additional HOCT-confirmed T120 division is not matched by BFS under the fixed
8 µm / three-frame rule. Recall is BFS **105/106**, HOCT **75/106**. Reviewed-set
precision/recall/F1 are **0.990566/0.990566/0.990566** for BFS and
**0.581395/0.707547/0.638298** for HOCT. TP/FN/FP/TN are 105/1/1/60 versus
75/31/54/7. All five author-corrected later division times match later BFS
events; the rejected earlier splits remain errors.

A/D remove 16 BFS and 39 HOCT explicitly reviewed later-start noncell tracks.
HOCT exclusions comprise 20 beads and 19 debris tracks, including four
unambiguous reciprocal biological-label transfers. Three further noncell
candidates are retained because of descendants or mixed-cell history. Fragments,
false splits and identity breaks are not repaired. Outputs end at BFS **351 IDs /
233 objects** and HOCT **477 IDs / 234 objects**. The joint confirmed-division
budgets are **343 IDs / 237 cells**; final count differences are −1.69% and −1.27%.

The full 157-event HOCT audit separates 75 confirmed-event matches, 47 directly
rejected events, seven earlier reviewed negative-window matches, and **28 links
whose outcomes are not certified by biological/context reviews alone**. Those
28 are not declared false. HOCT precision/F1 cover the scored windows; these
prediction-selected development reviews are not exhaustive independent movie
truth. The completed 96-case sheet is distinct from that limitation. Earlier
BFS-only and partial-CTC tables are preserved separately.

## Focused remaining-link review, 9 October 2026

All 28 unresolved HOCT division links now have a dedicated CSV with prior human
notes and BFS event context: [remaining-link queue](../hoct-link-review-2026-10-09/README.md).
Use `scripts/launch_HOCT_link_review.cmd`; it preserves all completed sheets.
These rows ask about the current HOCT mother/daughter links, not for another
classification of already-reviewed nuclei. The broader
tracking annotator setup guide (not kept in this repository) explains
CSV fields, track/display-label mapping and the difference from BFS's native
classification and segmentation review interfaces.

## Historical BFS review and reduced HOCT queue

All 76 BFS cases are completed and frozen, byte-for-byte, under
`data/lattice_tracking_2026-10-06/completed_bfs_review/`. Good division verdicts
confirm the displayed IDs and timing; a blank class is inferred as real_division.
Corrected identity fields are needed only for bad/uncertain cases. Parentless
starts still require a biological class. The original working CSV is untouched.

The remaining 58 BFS division candidates contain 57 genuine divisions and one
segmentation-induced false division (T278, parent347, children468/469). Together
with the 48 previously confirmed distinct predictions, the complete prediction
review gives 105/106 division precision (99.06%). The 6 October main figure used all 105 unique confirmed events for both trackers:
BFS matches 105/105 and HOCT 74/105. Its review-set F1 includes 14 negative
windows (13 original plus the newly rejected split): BFS 0.995261; HOCT 0.795699.
The older paired partial-reference scores remain archived separately. The positive
reference is BFS-selected and cannot establish exhaustive whole-movie recall/F1;
HOCT precision/F1 cover reviewed windows only at that review cutoff.
The 18 later starts are 11 beads, five apoptotic-debris tracks and two fragments.
Only the 16 explicitly noncell later-start tracks are excluded from Figure 5
counts. Fragment/identity errors remain; masks and lineage are not repaired.

The HOCT launcher now uses `ANNOTATE_HOCT_UNREVIEWED_AFTER_BFS.csv`: 96 cases,
48 division candidates and 48 later starts, at the saved review cutoff. It removes
46 confident matches to already-reviewed BFS objects plus eight saved HOCT
reviews. `hoct-deduplicated-review/HOCT_unreviewed_labels.csv` lists timepoints,
track IDs and display labels. The original 150-case HOCT template and working CSV
are retained. The saved HOCT work is also frozen by hash in that audit directory.

Close the old HOCT viewer to save its current row, then reopen the HOCT launcher.
On each reduced-queue launch, any additional good/bad cases saved in the old CSV
are omitted if their reduced-queue rows are still untouched. A backup preserves
the queue before this synchronization. Rows with new edits in the reduced working
CSV are always preserved. No original CSV is overwritten or edited by filtering.

Shared biological review requires a unique same-frame match within 2 µm and
at least 2 µm separation from the next nearest object, in both directions.
Division reuse is constrained to the event window; an unrelated later split of
the same cell is retained. Bead/debris and fragment identities use reviewed track
records, including original fiducial beads. Ambiguous or unmatched cases remain.
This reuses biological classification without assigning a HOCT lineage verdict.
`case_dispositions.csv` records each retained/excluded row and its evidence.
The portable filter is `scripts/filter_hoct_completed_bfs_reviews.py`; it refuses
to replace an existing reduced queue, protecting annotations.

## Open the annotator on this workstation

Double-click either launcher in `scripts/`:

- `launch_BFS_lattice_annotations.cmd`
- `launch_HOCT_lattice_annotations.cmd`

They use `C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe` and open
`scripts/view_tracking.py` with the matching masks, denoised H2B image, source
segmentation layer and current lineage JSON. First launch creates an editable
CSV under `reviews/lattice-annotations-2026-10-06/user_annotations/`.
Subsequent launches reopen that file and preserve your work. Return those CSVs
when the review is complete. The source templates and original F-drive annotations
are preserved. Set `BFS_TRACK_REVIEW_PYTHON` to use another compatible environment.

| Key | Action |
|---|---|
| N or Alt+Right | Save and advance to the next case |
| Alt+Left | Save and return to the previous case |
| G / X / C | Set verdict good / bad / clear |
| Alt+U | Set verdict unsure |
| Shift+S | Toggle selected-label-only display on the active labels layer |
| Alt+O | Toggle between the case frame and its comparison frame |
| Ctrl+S | Save verdict, classification, notes and corrected identity fields |

Use the dock to enter the annotation class, notes and corrected parent/daughter
IDs. Letters typed in those fields stay text; they do not trigger shortcuts.
Navigation and closing the viewer save edits. The first save makes a backup.
If a CSV is locked in another application, the viewer saves an `_autosave.csv`
and reopens it next time. Masks are read-only in this annotator.

The original command interface is also supported, replacing only the script path:

```powershell
& 'C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe' `
  'C:\Users\derekt\Documents\GitHub\bfs-paper-figures\scripts\view_tracking.py' `
  --run CORRECT_FULL --csv ANNOTATE_REVIEW_CORRECT.csv --segmentation
```

For the current queues, use `--tracker BFS --segmentation` or
`--tracker HOCT --segmentation`. `--csv` accepts an explicit alternative CSV,
`--row` resumes at a zero-based row, `--compare` adds another tracked run,
and `--dry-run` validates paths, positions and frame alignment without opening napari.

## What is missing, and what is already annotated

These are unreviewed **predicted division calls**, together with later unlinked
starts that could expose an additional missing division link or identity error.
They are not a list of confirmed biological divisions missed by the trackers.
Divisions entirely absent from both predicted calls and unlinked starts require
independent review of the movie to establish exhaustive recall.

The 52 positive development checks correspond to 47 distinct BFS predicted events.
Those 47 events, 36 already-scored HOCT events, and a further 1 BFS / 3 HOCT events
matched to the existing 39-event annotated reference are excluded from the queues.
A further 39 HOCT division candidates are removed because their nuclei already
have BFS human annotations. The source notes and unique nucleus matches are
preserved in `shared_bfs_annotations.csv`. This reuses the biological review,
without certifying the HOCT lineage link.

The HOCT exclusions include already-reviewed false division calls. Its known
missed reference events already have biological annotations and are not new
annotation requests. The two strict-CTC BFS rejections also already have annotations.

All 18 BFS and 71 HOCT later parentless starts remain as current-link review cases.
The 131 initial cells at T100 are excluded. A parentless start can itself divide
later: its birth and later division are separate questions and have separate rows.

`coverage_audit.csv` accounts for every predicted division and later parentless
start, including exclusions. Original tracking results and annotations are unchanged.
No Figure 5 score was recalculated from these blank sheets.

## Existing annotations checked

The live `ANNOTATE*.csv` files, annotated bead CSV and `parentless_tracks.xlsx`
were read from the original F-drive testing folder. `annotation_sources.json`
records their hashes. `prior_annotations.csv` preserves reviewed rows and the
parentless workbook categories; `prior_annotation_matches.csv` shows every
spatial association to current candidates.

Matching uses mother/daughter/start coordinates within 8 um and within 2 frames.
This broad matching supplies context only. For HOCT divisions, a separate stricter
match removes duplicate human review: the nearest nucleus at the exact annotation
frame must be the proposed mother or a daughter, within 2 um, with at least 2 um
separation from the next nearest nucleus. The annotation must fall between
birth-3 and birth+2 frames. All 39 removed cases have a match within 0.1 um.
The four remaining divisions with possible prior context are marked
`uncertain prior nucleus match`; other nearby nuclei do not justify removing them.
No current-tracker good/bad verdict is transferred between runs.
`prior_match_strength` separates close context (<=2 um), possible neighboring
context (2–8 um), and no context. Read `prior_notes` before annotating.

The workbook category `C. genuinely new object` is particularly misleading:
9 of its 19 rows have written notes identifying a division daughter, and another
has a bead note. The other 9 have no written comment. Categories alone are not
counted as human annotations. Three human comments lack navigation coordinates
and are preserved separately in `unlocated_prior_comments.csv`.

Five current BFS parentless starts have no nearby human review:
T202 ID331, T217 ID360, T231 ID414, T233 ID419, T250 ID440.
Several other BFS starts have close prior bead/debris notes. These remain available
for verification of the current object; they must not be labeled missed divisions
solely because they lack parents.

## Completing the sheets

Use the napari annotation fields, saved into the CSV:

- `annotation_class`: real_division, missing_parent_link, continuation_relabel,
  dropout_recovery, segmentation_fragment, merged_nuclei_split, bead,
  apoptotic_debris, genuinely_new_nucleus, or unsure.
- `verdict`: good, bad, or unsure for the current tracking result.
- `notes`: the biological interpretation and frames inspected.
- Where possible, the confirmed current parent/daughter IDs or previous identity,
  and the actual division timepoint. Use notes if an object has no current ID.

Division rows open the last mother frame before daughter birth; `compare_with`
opens the birth frame. Parentless rows open the new object's first frame and
compare with the preceding frame. Examine additional earlier/later frames as needed.
Distances and volumes are diagnostic context, not annotations.

## Image IDs and navigation

Coordinates `z,y,x` are voxels, at 0.14499219272808386 um per axis.
`napari_frame = timepoint - 100`; acquisition timepoints run T100–T299.
Use `track_ids` for the current lineage IDs and `mask_label`/`label` for the
selected display label. They can differ for HOCT after a continuation merge.

BFS images are the latest PR777 tracked masks:
`D:\BFS_tracking_figure\exp\pr777_lattice\stitched_with_metadata_S0`.

HOCT images are the original masks:
`D:\BFS_tracking_figure\lattice_hoct\hoct\RES\mask000.tif` through `mask199.tif`.
The original masks preserve the per-record `mask_label`. The bead-filtered CTC
export renumbers labels and cannot be selected directly using the original IDs.
Current bead-filtered lineage IDs and graph decisions are still used in the sheet;
original image context can show beads excluded from the scored lineage.

The repository loader supports both BFS `*_tracked.tif` and HOCT `maskNNN.tif`
filenames and selects the correct per-frame `mask_label`. Source segmentation
IDs are selected by their actual overlap with the tracked mask. HOCT's
`seg_label` starts blank because its tracking IDs do not identify source
segmentation objects; the annotator records the observed source label when you save.
TIFF data are read in z blocks on demand; an XY view does not load an entire movie.

## Reproduction

From the figure repository:

```bash
uv run python scripts/build_lattice_annotation_sheets.py --output results/new-annotation-queues
```

The generator reads the frozen Figure 5 records and the frozen prior-annotation
snapshot. It refuses to overwrite files containing human edits, including older workbook
annotations. The current generator outputs CSV sheets only.
`receipt.json` records source hashes, matching rules and coverage counts;
`navigation_validation.csv` records checks against actual image planes. All 226 remaining
rows retain the verified navigation evidence from the original 265-row check: each coordinate is in bounds and its display label is present.
Repeat that workstation check with
`uv run python scripts/verify_lattice_annotation_sheets.py`.

## Verified implementation

Adapted from Derek's lattice `testing/validation_scripts/view_tracking.py`.
The original script and its input annotations were not modified. The source
hash and validation environment are recorded in `annotator_validation.json`.

Tested in the specified BFS Windows environment with napari 0.9.1:

- Both current CSV queues and the original `CORRECT_FULL` example pass dry runs.
- Both Windows launchers pass dry runs.
- A hidden real napari/Qt test exercises key events, frame and display-label
  selection, source-label overlap, notes typing, selected-only, and CSV saving.
- A real HOCT XY slice is decoded lazily and its selected display label verified.

Repeat the interface check with `python scripts/view_tracking.py --smoke-test`.
For napari's keyboard customization background, see its official
[custom keybindings documentation](https://napari.org/stable/tutorials/fundamentals/viewer.html#custom-keybinding).
