# Apoptosis and other terminal-track outcomes

The six BFS trajectories below end before T299 without a successor in the archived
PR777 graph, after the existing fiducial and reviewed later-start noncell exclusions.
An ending is a candidate for review, not by itself a biological cell-death event.

| Current BFS ID | Last frame | Existing evidence |
|---|---:|---|
| 69 | T119 | No close prior human annotation found |
| 128 | T171 | Current T171 fragment244 review supplies previous identity128; check mask splitting and identity continuity |
| 218 | T175 | Prior human annotation identifies this nucleus as apoptotic debris merging into a neighboring mask |
| 219 | T178 | Prior human annotation identifies this nucleus as apoptotic debris merging into a neighboring mask |
| 440 | T266 | Already classified as a segmentation fragment in the completed BFS sheet |
| 469 | T285 | Daughter of the rejected T278 false split; prior notes describe mask merging/relabeling |

## Reusing existing apoptosis annotations

The T175 and T178 observations from `ANNOTATE_FOLLOWUP3.csv` use legacy IDs219 and
220. Exact-frame spatial correspondence identifies them as current BFS IDs218
and219, respectively: distances 0.006875 and 0.008753 µm; the next nearest nuclei
are more than 8 µm away. Old ID numbers must not be transferred directly.
The two current tracks originate from the confirmed T161 division of parent207.
The observations support two distinct apoptotic-nucleus candidates. Confirming
that each is a separate viable-cell loss, rather than a debris fragment, gives
$A=2$ for these events. It does not establish an exhaustive apoptosis census.

If these are the only two deaths, the expected final viable-cell count is
$131+106-2=235$. BFS233 and HOCT234 would then be two and one objects below that
expectation. Figure5 continues to show the explicitly labeled **division-only**
budget237 until distinct apoptosis events are resolved. Its legend now defines
$N_{\mathrm{viable}}^{\mathrm{expected}}=N_0+D-A$. Published percentages remain
comparisons to237, not an apoptosis-adjusted tracking miss rate.

A dying cell can leave several debris tracks, and a tracking merger or identity
break can also end a track. Count each dying biological cell once. Neither all
six endings nor the five BFS debris exclusions can be substituted for $A$.
BFS provides the primary review queue to avoid duplicating the same biological
review across HOCT's many more broken trajectories. Any deaths confirmed here
must be matched to the same nuclei for comparisons between trackers.

## Proximity-based review priority

`apoptosis_association_rank.csv` applies the requested spatial/temporal criterion.
The ranking is 218,219,69,128,440,469. Unique prior human apoptosis observations
come first; known mask/identity-artifact cases come last. Within those groups,
smaller 3D centroid distance to reviewed debris increases priority.

Distances use a +/-3-frame window (15 min on either side), with +/-1 and +/-5
frame sensitivity columns. Debris trajectories come from the five BFS and 19
HOCT applied apoptotic-debris exclusions. Mixed-history HOCT track196 is excluded
from this association evidence. Source trackers are retained in every ID field;
matching IDs across trackers does not establish correspondence.

| Terminal BFS ID | Nearest reviewed debris | Frame difference | Distance (µm) |
|---|---|---:|---:|
| 218 | HOCT296 at T175 | 0 | 7.47 |
| 219 | HOCT296 at T175 | -3 | 20.79 |
| 69 | HOCT172 at T116 | -3 | 58.26 |
| 128 | HOCT286 at T173 | +2 | 35.91 |
| 440 | None within the selected time window | | |
| 469 | None within the selected time window | | |

This shared nearest debris does not establish that either dying cell produced
HOCT296. Another BFS nucleus, ID82, is slightly closer to HOCT296 (7.33 µm) than
terminal218. Inspect the image sequence and competing nuclei before assigning
a debris origin. The direct human annotations on terminal218/219 are stronger
than these indirect proximity associations. Distance is not a calibrated
probability, and multiple debris pieces do not count as multiple deaths.

The read-only `ANNOTATE_BFS_TERMINAL_TRACKS_PRIORITIZED.csv` template includes the
ranking and competing-neighbor information in the viewer's **Previous human
notes** field. The launcher uses it when first creating the editable sheet.
Existing editable sheets keep their saved order and annotations; no existing
working sheet is overwritten. The original chronological template is preserved.

Reproduce the ranking after `bfs-figures figure-5` using:

```bash
python scripts/rank_lattice_terminal_review.py --results results/2026-10-09/figure_5
```

Use `--output <new-folder>` to regenerate without replacing the existing audit.
`association_receipt.json` records source/output hashes, windows and the absence
of an assigned death count or calibrated probability. Figure5 scores are unchanged.

## Open the six cases

To review these endings alongside the remaining 28 HOCT links, use
`scripts/launch_HOCT_link_review.cmd`. The [combined review sheet](../lattice-remaining-review-2026-10-09/README.md)
preserves the priority and evidence below and switches masks automatically.
The standalone launcher remains available.

Double-click `scripts/launch_BFS_terminal_review.cmd`. It creates and reopens
an editable copy under this folder's ignored `user_annotations/`; it preserves
all previous annotation sheets. The **Previous human notes** field includes the
saved apoptosis or segmentation context. Known fragment cases are retained as
context so the full six-ending accounting remains inspectable.

**Alt+O** switches between the last observed frame and the next frame. Use the
napari time slider for earlier/later history. When the label disappears, disable
selected-only view with **Shift+S** to see neighboring labels.

Use **G** for a justified biological ending (apoptosis or leaving the field),
**X** for a tracking/segmentation ending, and **Alt+U** if unresolved. Enter a
class and notes identifying the cell, frames and interpretation. Classes can be
typed freely, for example `apoptosis`, `left_field_of_view`, `continuation_relabel`,
`segmentation_fragment` or `merged_into_neighbor`. For apoptosis, record the
transition/death frame and identify any corresponding debris without counting
its fragments again. **N** saves and advances; **Alt+Left** saves and goes back.
Masks and lineage are read-only. This queue does not change figure scores.

To reproduce the blank queue, use
`python scripts/build_lattice_terminal_review.py` in the figure environment.
The generator refuses to overwrite an existing queue. `receipt.json` records
input hashes, the queue hash and the absence of an assigned death count.
