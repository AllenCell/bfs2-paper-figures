# Figure 4 and 5 caption detail archive, 12 October 2026

This preserves the pre-shortening captions verbatim for provenance. It is not the
submission legend or a second active protocol. Current reader-facing captions live
in the figure workflow docstrings and `figures/LEGENDS.md`. Methods are maintained in
[Figure 4 evaluation methods](figure4-evaluation-methods.md) and
[Figure 5 evaluation methods](figure5-evaluation-methods.md).

## Figure 4

**A, B:** H2B nuclear AP versus IoU threshold at high and low irradiance, respectively.
**C, D:** CAAX cell AP versus IoU threshold at high and low irradiance, respectively.
Fine-tuned CPSAM and cpdino checkpoints trained on restored inputs are used unchanged
across four cumulative stages: raw; black-reference subtraction; black-reference
subtraction plus z-attenuation correction; and those stages plus denoising.
Each completed comparison includes the same 25 scenes. Lines show scene means;
shading is one standard error across scenes. AP is TP/(TP+FP+FN), using one-to-one
instance matching at each IoU threshold. Grid spacing is 0.1. The grey dotted
0.743 line is published human inter-annotator agreement on a different 2D dataset,
retained for visual consistency with Figures 2 and 3; it is contextual rather than
a direct accuracy benchmark for these 3D acquisitions.

The reference for every stage and model is the completed restored fine-tuned
cpdino prediction for that scene, as in Figures 2 and 3. The restored cpdino curve
is predominantly a self-comparison; references remain fixed for every stage,
including the full-field crop control described in the evaluation methods.
This figure measures agreement with a model-derived reference, not accuracy
against independent human annotations. All 25 scenes remain in every comparison.
The same scoring filter retains labels with at least 2,000 native-resolution
voxels whose XY extent stays outside an eight-pixel image-edge margin, for both
reference and prediction masks.

**E:** Percentage of retained reference objects without a prediction having best
IoU at least 0.5, versus reference-object z-centroid. Nuclear results are above
cell results; high irradiance is left and low irradiance is right. Each depth bin
is 10 µm wide and contains at least 30 reference objects. This object-wise detection
measure differs from the one-to-one matching used to compute AP.

**F:** Mean full predicted-object volume divided by the corresponding reference
volume, expressed as a percentage, among reference objects with best IoU at least
0.5. A depth bin must contain at least 30 such detected reference objects. Values
above 100% are valid: the best-overlap prediction is larger than the reference.
This ratio is not the fraction of reference voxels recovered. Undetected reference
objects remain in panel E's denominator and are excluded from F's conditional
volume summary. The dotted 100% line indicates equal volumes.

All inference uses TensorRT, anisotropy 3.09 and 2× downsampling. Nuclear inference
uses cell-probability threshold 0, z-flow smoothing 2 and xy smoothing 0, without
cell-guided nuclear harmonization. Cell inference uses composite CAAX and H2B
inputs at the same preprocessing stage, cell-probability threshold −6, z-flow
smoothing 2 and xy smoothing 0, followed by cells-by-nuclei harmonization with cell
boundary expansion to cover protruding nuclei. Its guiding nuclear model is the
same fine-tuned cpdino checkpoint used in the completed Figure 3 benchmark, at
nuclear cell-probability threshold −3 and z-flow smoothing 1. Unmatched cell labels
are retained; experimental fragment merging is disabled. The recorded source
settings and verified ROI/normalization corrections are held consistent across
the preprocessing stages. Saved masks use lossless compression. Detailed input
receipts and the full-field crop control are retained in the evaluation methods
and provenance.


H2B irradiance is 1,820 versus 224 mW/cm² at 640 nm (November 2025 and May 2026
acquisitions). CAAX irradiance is 1,120 versus 140 mW/cm² at 488 nm (two November
2025 acquisitions). Thus the two low-irradiance cohorts are different acquisitions.
Physical volume and depth use the recorded voxel spacing for each scene.

**G, H:** Image counterparts of the low-irradiance AP plots B and D. Four cumulative preprocessing stages for the low-irradiance H2B
nuclei (F2-L-S21, z=85 µm) and CAAX cells (F3-L-S00, z=95 µm), respectively.
These are the same scenes and deep planes used in Figures 2 and 3. Stage columns
are raw, black-reference subtraction, plus z-attenuation correction, and plus
denoising. Each column displays its actual stage image and fine-tuned CPSAM
prediction (yellow), against the fixed restored fine-tuned cpdino reference
(magenta); white is coincident contours. Nuclear masks use CP 0 and cell masks
CP −6. The plots include both evaluated models; the image comparisons show
CPSAM against the shared cpdino reference.

Whole-colony XY sections have native XZ/YZ details beside them. All four stages
share physical coordinates, crop bounds and scale. Cyan boxes and crosshairs
locate the detail sections. No image or contour is projected through a z slab. Label interfaces are drawn as
continuous vector pixel-edge paths so reduction to print size does not discard
one-pixel contour samples; no mask geometry is smoothed or changed.
Reference and prediction labels are filtered in full 3D using the same size and
border rules as the plots before slicing. The display limits are the 1st/99.5th
(H2B) or 1st/99.7th (CAAX) percentiles over the two saved shallow/deep XY planes,
computed separately for each stage and shared with its orthogonal views. These
contrast adjustments support boundary inspection and do not measure intensity
gain. XY bars are 20 µm for H2B and 40 µm for CAAX; XZ/YZ bars are 10 µm.
The enlarged companion includes the corresponding high-irradiance examples
F2-H-S24 and F3-H-S00 at the same depths, showing all four stages for each cohort.
Scenes and section positions were carried forward from Figures 2 and 3 without
ranking their stage-specific scores. Source hashes bind every displayed mask to
the complete numerical tables.

The separately identified classifier-audit companion retains historical shared
masks and the same restored-trained random forest across stages. It distinguishes
exact mitotic-phase agreement from binary mitotic retention. Those calls have not
been regenerated on these new stage-specific segmentation masks and are not an
end-to-end accuracy estimate or a numerical lower bound on it.

See also Figure S3 for the separate depth/radial attenuation analysis.

## Figure 5

**Figure 5. Lattice light-sheet tracking assessed through complete prediction review.**
An H2B-labelled AICS61 hiPSC colony was tracked over timepoints 100–299 of the
26 June 2026 acquisition (200 frames, 5 min between frames, 16 h 35 min span).
BFS used the validated PR777 two-pass run at commit
96dde40f8aedabc74df395177074455c30c81aec, with 9.5 µm search radius,
1.8 maximum-jump factor, gap closing, merge/split handling, continuation merging,
division recovery and fiducial filtering. Archived tracking records and masks
are unchanged. The final review incorporates the earlier 76-case BFS sheet,
96-case HOCT sheet, eight earlier HOCT start reviews, 28 completed HOCT link
reviews and six BFS terminal-track outcomes. Every binary division prediction
is now resolved: 105/106 BFS calls and 75/157 HOCT calls correspond to confirmed
divisions. Good division verdicts confirm displayed identities and timing;
blank good-division classes follow the agreed abbreviated annotation protocol.
Bad verdicts with notes but no class retain their rejection without inventing
a biological class. Full per-tracker CSV tables preserve direct human verdicts,
earlier scored event confirmations, biological-label transfers, original notes
and supplied corrected IDs. Supplied BFS IDs in HOCT notes are not applied as
HOCT graph edits.

**(A)** Cumulative distinct output IDs end at BFS 351 and HOCT 477. The endpoint
table reports final IDs and cells separately. The Expected row gives the
division-only budget, 343 IDs / 237 cells; the row immediately below it,
Expected − apoptosis, gives 343 IDs / 235 viable cells after the two confirmed
cell deaths. Observed counts are BFS 351 IDs / 233 cells and HOCT 477 IDs / 234 cells. IDs represent trajectory
segments, not necessarily distinct cells, so the two counts have no fixed conversion.
BFS writes 372 IDs. Five fiducial beads retained as drift references (IDs 1–4 and
20) are excluded, along with 11 reviewed bead and five apoptotic-debris later-start
tracks, most shorter than the automatic filter's 10-frame minimum:
$372-5-16=351$. Archived HOCT output is already bead-filtered and holds 516 IDs;
review excludes 20 bead and 19 debris later-start tracks: $516-39=477$.
The existing whole-track exclusions require no descendants and no mixed-cell
history. Three noncell-classified HOCT tracks with descendants or mixed history
remain counted. The new terminal review identifies BFS69 as a bead-related split
from nucleus70, BFS128 as a mitotic segmentation fragment, and BFS440/469 as
merges into neighbors. These terminal errors do not justify deleting entire
mixed-history trajectories and are not counted as apoptosis.

Expected counts use $N_0=131$ starting cells, $D(t)$ cumulative confirmed divisions
and $t_f=299$ as the final timepoint. Each division creates two daughter IDs and
adds one cell:

$$
N_{\mathrm{IDs}}^{\mathrm{expected}}(t)=N_0+2D(t),\qquad
N_{\mathrm{IDs}}^{\mathrm{expected}}(t_f)=131+2\times106=343.
$$

The division-only cell budget is $131+106=237$. The terminal annotations confirm
two distinct apoptotic daughter cells, BFS218 and BFS219, originating from the
confirmed T161 division of parent207. Their original `apoptotic_debris` classes,
good terminal verdicts and notes explicitly describing apoptosis are preserved;
they represent two dying cells, not a count of debris fragments. Their last
observed frames are T175 and T178. The census uses the first absent frame,
T176 and T179, to apply the loss; these are not claimed as exact death-onset times.
Assuming no other cell entry or exit, the reviewed viable-cell expectation is

$$
N_{\mathrm{viable}}^{\mathrm{expected}}(t)=N_0+D(t)-A(t),\qquad
N_{\mathrm{viable}}^{\mathrm{expected}}(t_f)=131+106-2=235.
$$

Apoptosis does not remove already-created IDs from the cumulative ID budget.
Final BFS233 and HOCT234 are two and one objects below the apoptosis-adjusted
expectation. The signed differences are

$$
\Delta_{\mathrm{cells}}(\%)=100\,\frac{N_{\mathrm{final}}-235}{235},
$$

or −0.85% and −0.43%, respectively. Count agreement does not establish correct
lineages. The expectation is derived from the reviewed events and terminal
outcomes, rather than an independent whole-movie cell census.

**(B)** Both trackers use 106 unique confirmed division events, 17 existing
follow-up cases and 89 reviewed rejected-event windows. BFS passes 105/106,
17/17 and 88/89; HOCT passes 75/106, 7/17 and 7/89. The positive set consists
of 105 BFS-confirmed events plus the confirmed HOCT T120 event (parent110,
children177/178), which BFS misses under the fixed event rule. The negative set
contains the 14 earlier windows plus 75 explicitly rejected HOCT calls, including
all 28 newly completed links. A rejected HOCT relationship can lie near a real
BFS division. Confirmed positive matches are assigned first and cannot also count
as false predictions in neighboring rejected-link windows. This resolves four
such BFS overlaps while preserving both the genuine division and rejected HOCT
case. Earlier broad negative timing bounds remain unchanged. The follow-up set
covers identity continuity, transient merges, bead separation and segmentation
changes; it is unchanged. Development annotations informed tracker refinement.

**(C)** The additional pale-blue bar shows all 106 recorded BFS binary calls,
including the author-rejected T278 parent347 split into labels468/469. It is a
prediction count, not 106/106 correct detections. The solid bars show matched
confirmed events: BFS105/106 (99.06%) and HOCT75/106 (70.75%). The current BFS
unmatched event is the confirmed HOCT T120 parent110 division into177/178.
At that position, BFS108 terminates at T119 with only one linked child, BFS165,
starting at T120; the archived graph does not record a binary division there.
This event is unmatched by the current fixed event rule, not excluded by CTC.
The horizontal line marks 106 confirmed reference events on a count axis.
Reference positions are archived mother centroids just before daughter birth. Predicted birth must lie within one frame before or after
that birth, with a predicted mother or daughter within 8 µm. The rule is identical
for both trackers and every prediction can be assigned only once. This measures
nearby linked division occurrence, not independently matched daughter identities
or mother-mask overlap. Historical 39-event CTC scores remain separate: BFS37/39
and HOCT24/39 by strict marker matching, versus 39/39 and 27/39 by the original
event rule. The joint reference is assembled from reviewed tracker proposals;
it does not establish recall of divisions missed by both trackers.

**(D)** Expected IDs comprise 131 initial IDs and 212 confirmed daughter IDs.
After the exclusions in A, BFS contains 131 initial, 212 predicted daughter,
six continuation and two later parentless fragment IDs. HOCT contains 131 initial,
314 predicted daughter and 32 later parentless IDs. False splits, segmentation
fragments and identity discontinuities remain in the archived graphs. Endpoint
accounting is BFS $131+106+2-6=233$ and HOCT $131+157+32-86=234$: initial objects
+ predicted divisions + later parentless starts − ends without children.
Predicted divisions include false calls and therefore differ from the confirmed
biological division budget. No lineage repair is applied.

**(E)** All binary predictions are resolved: BFS105 true positives plus one false
positive, and HOCT75 true positives plus 82 false positives. The shared confirmed
division reference yields one BFS and 31 HOCT false negatives. Thus
$P=TP/(TP+FP)$, $R=TP/(TP+FN)$ and $F_1=2TP/(2TP+FP+FN)$ give BFS0.990566,
0.990566 and 0.990566, versus HOCT0.477707, 0.707547 and 0.570342. The table shows
TP/FN/FP/TN as 105/1/1/88 for BFS and 75/31/82/7 for HOCT; TN denotes a reviewed
negative window without an unmatched false prediction, not the number of all
non-dividing cells. HOCT's 82 false predictions comprise 75 direct rejections and
seven matches to earlier reviewed non-division windows. The other 75 comprise
74 matches to the confirmed joint reference and one directly confirmed HOCT event.
No HOCT link outcomes remain uncertified. Precision now covers every archived
binary prediction. Recall and F1 use the joint reviewed division reference; these
are division-event metrics, not independent whole-movie TRA, DET, CLB or general
tracking-link accuracy. Original July 300-frame data remain separate.

**(F)** Full endpoint accounting uses the same review-filtered graphs as A/D.
BFS has 131 starting cells, 106 predicted divisions, two later parentless starts
and six tracks ending without successors: $131+106+2-6=233$.
HOCT has 131 starting cells, 157 predicted divisions, 32 later parentless starts
and 86 ends without successors: $131+157+32-86=234$.
The terminal-end column includes confirmed apoptosis and mask/identity errors;
it is not a count of cell deaths. Single-child continuations have zero net cell
contribution. Predicted divisions include false calls, unlike the 106 confirmed
biological events used in the expected-cell budget. The separate table exposes
how similar final counts can coexist with different lineage accuracy.
