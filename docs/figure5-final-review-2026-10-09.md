# Figure 5: final combined annotations, 9 October 2026

The completed 34-row combined sheet contains six BFS terminal outcomes and 28
HOCT link rejections. Its original bytes and template are frozen in
`data/lattice_tracking_2026-10-06/completed_remaining_review/` with source and
tracking-archive hashes. Earlier frozen reviews and raw lineages are preserved.
The working annotation CSV is not modified by the figure build.

## Complete annotation tables

The same folder contains:

- `full_bfs_annotation_table.csv`: 130 cases, comprising 106 divisions,
  18 later parentless starts and six terminal outcomes.
- `full_hoct_annotation_table.csv`: 228 cases, comprising 157 divisions and
  71 later parentless starts.
- `full_annotation_table.csv`: all 358 cases, keyed by tracker and case ID.

These tables preserve actual `verdict`, class, notes and correction fields.
`effective_verdict`, `effective_class`, `review_basis` and `review_status` describe
how earlier explicit reviews, previously scored division events and biological
transfers complete coverage. A blank direct human-verdict field on a previously
scored or transferred case does not mean it needs another annotation. It also
does not pretend that a new direct verdict was entered. Biological transfers
certify an object's class, not a new mother/daughter relationship. Supplied BFS
correction IDs in HOCT notes are retained without being applied to HOCT's graph.

## Recomputed division results

| Tracker | Predictions | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BFS | 106 | 105 | 1 | 1 | 0.990566 | 0.990566 | 0.990566 |
| HOCT | 157 | 75 | 82 | 31 | 0.477707 | 0.707547 | 0.570342 |

All predictions reconcile as TP + FP; no HOCT outcomes remain uncertified.
Recall uses 106 jointly confirmed events. There are 89 rejected-event windows:
14 earlier windows plus 75 directly rejected HOCT calls. The four newly reviewed
HOCT links near genuine BFS divisions cannot make those same confirmed BFS
predictions false as well. Positive assignments are made first; their parent IDs
are excluded from subsequent false-prediction assignments. The four neighboring
matches remain recorded in the audit. This implements unique assignment across
the full positive/negative reference rather than counting one prediction twice.

The 89-window negative results are BFS88/89 and HOCT7/89. The 17 existing
follow-up checks remain BFS17/17 and HOCT7/17. Historical CTC marker results are
preserved. These are division-event results on a reviewed development reference,
not independent exhaustive movie ground truth or general tracking-link metrics.

## Division calls versus matched events in panel C

Panel C adds a pale-blue **106 recorded BFS calls** bar alongside the existing
105/106 BFS and 75/106 HOCT matched-event results. A count axis makes the three
bars comparable, with a horizontal line at the 106 confirmed reference events.
The call count is not 100% validated recall: the T278 parent347 → daughters468/469
prediction is explicitly rejected as `segmentation_fragment` in the frozen BFS
review. Its note says the split persists until T287 before merging as one nucleus.

The unmatched confirmed reference is HOCT T120 parent110 → daughters177/178.
At the archived mother position, BFS108 ends at T119 and has only one linked
child, BFS165 starting at T120. The graph does not contain a binary division
there. HOCT110/BFS108 at T119 and HOCT177/BFS165 at T120 have coincident
centroids; HOCT178's nearest BFS nucleus at T120 is 8.9378 µm away, beyond the
fixed 8 µm matching radius. This current result uses event-window matching,
not CTC exclusion. The historical 39-event comparison (37/39 strict CTC versus
39/39 by the original event rule) is a different reference and is preserved.

## Full population accounting in panel F

| Tracker | Starting cells | Predicted divisions | Later starts without parents | Ends without successors | Final cells |
|---|---:|---:|---:|---:|---:|
| BFS | 131 | +106 | +2 | −6 | 233 |
| HOCT | 131 | +157 | +32 | −86 | 234 |

The standard generator calculates this table from the same filtered census as
panels A/D and verifies each balance. Single-child continuations have no net
cell contribution. Predicted divisions include false calls; terminal ends are
not a death count. The table separates endpoint agreement from lineage accuracy.
The page is 174 × 258 mm to accommodate F and the equations at readable sizes.

## Apoptosis-adjusted count budget

The author confirms two distinct dying daughters, BFS218 and BFS219, from
parent207's T161 division. Their original `good` terminal verdicts and
`apoptotic_debris` classes are preserved; explicit notes distinguish whole-cell
apoptosis from simply observing debris fragments. No prior viable history is
removed. The graph's first absent frames, T176/T179, index the count correction;
these are not exact biological death-onset annotations. The supplied T161
correction fields describe their preceding division, not death timing.

The other endings are bead/mask/identity artifacts: BFS69 is a bead-related split
from nucleus70, BFS128 a mitotic fragment, and BFS440/469 merges into neighbors.
Whole mixed-history trajectories are retained, not silently deleted.

$$N_{\mathrm{IDs}}^{\mathrm{expected}}=131+2(106)=343$$

$$N_{\mathrm{viable}}^{\mathrm{expected}}=131+106-2=235$$

| Tracker | Output IDs | Final objects | Difference from 235 | Signed difference |
|---|---:|---:|---:|---:|
| BFS | 351 | 233 | −2 | −0.851064% |
| HOCT | 477 | 234 | −1 | −0.425532% |

Panel A lists Expected (343 IDs / 237 cells), followed immediately by
Expected − apoptosis (343 IDs / 235 cells). Apoptosis removes two cells from
the expectation, not already-created IDs. BFS233 remains two cells below235;
that residual is separate from the two confirmed deaths.

Existing fiducial/later-start noncell exclusions remain unchanged. The unadjusted
237-cell division-only budget remains in the tables. Count agreement is separate
from correct tracking relationships. No inference or tracking rerun is required.

## Reproduction

`bfs-figures figure-5` calculates all numerical tables and builds current panels
A–F from archived source data and frozen annotations. `bfs-figures publish-figures
figure-5` updates the PDF, AI, preview, shared legend and versioned provenance.
`python scripts/verify_figure5_reproduction.py` rebuilt from an isolated source
and data copy with acquisition-drive reads forbidden, checking exact PDF bytes
and rendered pixels in the runtime of the time (that script is not in this repository).
