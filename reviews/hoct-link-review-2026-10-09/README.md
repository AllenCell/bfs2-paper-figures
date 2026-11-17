# Remaining HOCT division links

This queue contains all **28** division calls marked `link_outcome_not_certified`
in the Figure 5 v27 audit. It asks about the current HOCT mother/daughter links,
not for another biological classification of nuclei already reviewed for BFS.
Completed annotation sheets, source masks, archived lineage and figure scores
are unchanged. Every new verdict is blank.

## Why a second link check is needed

The previous deduplication removed cases when a HOCT mother **or one daughter**
matched a human-reviewed BFS nucleus. That establishes useful biological context,
but does not verify the entire HOCT mother-to-two-daughters event. A real nucleus
can still have an incorrect parent, split prematurely, or produce a false division.
The 96-case HOCT queue was completed, but its completion did not cover all 157
archived HOCT division calls. This gap should have been identified when the queue
was filtered.

The remaining cases come from 19 earlier nucleus-review transfers, seven later
BFS biological-review transfers, and two earlier curated event matches. The two
curated matches are T166 parent43 daughters259/260 and T190 parent327
daughters334/337. Earlier scoring matched them to reviewed events, but the
current fixed windows do not reproduce those matches. Their identity and timing
need reconciliation, not an automatic false verdict or a wider scoring tolerance.

The read-only **Previous human notes** field includes earlier source rows,
biological interpretations, BFS case IDs where available, and curated-check IDs.
Read these before deciding whether the **displayed HOCT links** are correct.
Nearby notes can refer to a neighbor; proximity is context, not a verdict.

## Open and annotate

Double-click `scripts/launch_HOCT_link_review.cmd` in the figure repository.
It now opens these 28 HOCT cases **together with six BFS terminal/apoptosis
cases** in one session. The editable combined sheet imports saved standalone
annotations without replacing existing combined edits. Masks and lineage switch
to the tracker named in each row; denoised H2B and source segmentation are shared.
See the [combined review instructions](../lattice-remaining-review-2026-10-09/README.md)
for the working CSV location and the terminal-case verdict meanings.

- **Alt+O** switches between the last mother frame and daughter birth frame.
  Inspect additional neighboring timepoints with napari's time slider.
- **G** confirms the displayed mother, both daughters and timing; leave class
  and corrected identities blank when they are already right.
- **X** rejects the current division. Enter a class or explanatory notes. If
  this is a real division at another time or with different IDs, enter the
  corrected parent/daughters and `actual_division_timepoint` where known.
- **N** saves and advances; **Alt+Left** saves and goes back. **Shift+S** toggles
  selected-label-only display. **Ctrl+S** saves without moving.

For a path/layer check without opening the viewer:

```powershell
& 'C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe' `
  'C:\Users\derekt\Documents\GitHub\bfs-paper-figures\scripts\view_tracking.py' `
  --tracker HOCT --segmentation `
  --csv 'C:\Users\derekt\Documents\GitHub\bfs-paper-figures\reviews\hoct-link-review-2026-10-09\ANNOTATE_HOCT_LINK_OUTCOMES.csv' `
  --dry-run
```

The generator is `scripts/build_hoct_link_review.py`; its invocation is in its
module help. `receipt.json` records all input hashes and the template hash.
Regeneration refuses to overwrite an existing queue. Figure 5 does not ingest
blank or live annotations automatically. Completed verdicts must be validated,
frozen, and incorporated into the joint event audit before new scores are published.

## What completion can establish

Completing the remaining link verdicts closes the HOCT prediction-coverage gap
and allows precision to cover all its predicted division calls. It does **not**
by itself prove exhaustive whole-movie recall: the current positive reference is
assembled from reviewed events proposed by either tracker. A division missed by
both may be absent. Establishing exhaustive movie recall/F1 requires an independent
timepoint-by-timepoint division census. The current F1 is a division-event score
on reviewed windows, not an overall score for all tracking links or trajectories.
