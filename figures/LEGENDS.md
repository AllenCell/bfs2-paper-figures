# Figure legends

Every legend below is the docstring of the workflow that draws the figure, extracted by
`bfs-figures publish-figures`. There is one copy of each legend and it lives beside the code,
so a legend cannot drift from the panels it describes. To read one at the terminal:

```bash
bfs-figures figure-3 --help
```

## Figure 1. BFS2 platform workflow, segmentation examples and measured throughput

<img src="preview/figure_1.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Pipeline stages and shared execution interfaces | order verified against BFS code |
| B | H2B and CAAX raw through saved restoration stages | matched two-row 3D volume views |
| C | Fluorescence segmentation, classification and tracking | real saved predictions and trajectories |
| D | Like-for-like TensorRT speedup, with ROI and downsampling settings as context | timing benchmark |

**Figure 1. BFS2 workflow, segmentation examples and measured throughput.**
**(A)** Shared project settings, base or fine-tuned model checkpoints and recorded workflow provenance connect GUI, headless and Docker GPU-cluster processing. The pipeline comprises preprocessing, segmentation, feature extraction, multiclass phenotypic classification, tracking, extensible analyses and export. Preprocessing includes black-reference subtraction, depth-attenuation correction, photobleaching compensation and denoising.

**(B)** Matched oblique 3D views of co-acquired H2B (upper) and CAAX (lower) through raw input, black-reference subtraction, depth-attenuation correction (Z-attenuation correction in the panel) and denoising. H2B is the low-irradiance Figure 2 example (640 nm, 224 mW/cm²). Black-reference subtraction removes camera pattern and offset; depth-attenuation correction compensates signal loss with depth (Figure S13); denoising suppresses noise. Scale bars, 20 µm.

**(C)** Native XY sections and oblique 3D views from Nikon acquisitions in the Figure 2 dataset. Fluorescence uses scene S0 at z = 50 µm: H2B (magenta), CAAX (cyan), nuclear and cell instances. Classification uses scene S8 at z = 38 µm, selected to display prophase, metaphase and telophase predictions. The right column shows the selected neighbourhood of the retained Figure 5 BFS lineages, with the selected family highlighted in orange, followed by an enlarged 11 → 147/148 division and matching native-plane parent/daughter crops (yellow outlines). Scale bars, 20 µm for fluorescence/classification and 5 µm for division crops. Label-free and TOM20 examples are in Figure S1.

**(D)** Nuclear-plus-cell segmentation time on one 197 × 810 × 803-voxel stack and one NVIDIA RTX PRO 5000 Blackwell. Left, the like-for-like backend comparison: with ROI cropping and 2× downsampling fixed, TensorRT inference took 54.301 s against 172.478 s for PyTorch (3.18-fold faster) and total wall time 78.15 s against 192.30 s (2.46-fold; means of two runs per backend), and all 181 nuclear and 198 cell labels matched at IoU 0.5. Right, the overall gain when the optimisations are chained: PyTorch inference at full resolution (1,542.2 s), with ROI cropping, with 2× downsampling and with both, then with TensorRT added (54.3 s), a 28.4-fold decrease; values beside the bars are fold changes against full-resolution PyTorch. ROI cropping and downsampling reduce the voxels processed, and the saved object counts go from 193 to 181 nuclei and from 238 to 198 cells. All seven configurations are in Figure S10; see STAR Methods and Table S4.

Rebuild with `bfs-figures figure-1`. Files: [`figure_1.pdf`](figure_1.pdf).

---

## Figure 2. Nuclear segmentation agreement with a matched cpdino reference

<img src="preview/figure_2.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A, B | AP against IoU threshold | high irradiance left, low right; 25 scenes each |
| C | Reference recall and mean best-overlap IoU against depth | both irradiances |
| D | The same metrics against local intrinsic CNR on raw H2B | high 0–13, low 0–6 |
| E, F | Whole-colony XY and native XZ/YZ sections | high S24 and low S21; 25 and 85 µm |

**Figure 2. Nuclear segmentation agreement across irradiance, depth and local contrast.**
Four fine-tuned models use the same restored-trained checkpoints on raw and
restored inputs in 25 scenes per irradiance (640 nm; 1,820 and 224 mW/cm²). Each scene's restored cpdino mask is the fixed
reference. Restored cpdino scores 1 by construction.

**(A, B)** Mean whole-volume AP versus IoU threshold, high irradiance left and
low right, using one-to-one instance matching. Colour, model; solid,
restored input; dashed, raw. The grey dotted 0.743 line
is published 2D inter-annotator AP@0.5.

**(C)** Reference recall at best-overlap IoU ≥0.5 and mean best-overlap IoU
versus nuclear depth. Mean overlap includes misses and zero overlaps.
**(D)** The same metrics versus local intrinsic CNR of the common raw H2B image.
Bins require at least 30 references.

**(E, F)** High- and low-irradiance examples at 25 and 85 µm.
Magenta, restored fine-tuned cpdino reference masks; yellow, fine-tuned
CPSAM on the displayed input; white, coincidence.
Raw/restored views share native XY/XZ/YZ coordinates.
Cyan marks orthogonal details; contours are single-plane sections. Scale bars: XY, 20 µm; XZ/YZ, 10 µm. Nuclear montage and
image-edge validation: Figures S2 and S3.

Rebuild with `bfs-figures figure-2`. Files: [`figure_2.pdf`](figure_2.pdf).

---

## Figure 3. Cell segmentation agreement with a matched cpdino reference

<img src="preview/figure_3.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A, B | AP against IoU threshold | high irradiance left, low right; 25 scenes each |
| C | Reference recall and mean best-overlap IoU against depth | both irradiances |
| D | The same metrics against local intrinsic CNR on raw CAAX | CNR axes 0–8 (high) and 0–7 (low) |
| E, F | Whole-colony XY and native XZ/YZ sections | high and low S00; 15 and 95 µm |

**Figure 3. Whole-cell segmentation agreement across irradiance, depth and local contrast.**
Four fine-tuned models use fixed restored-trained checkpoints on composite
H2B and CAAX inputs, with 25 scenes per irradiance (488 nm; 1,120 and
140 mW/cm²).
Each scene's restored cpdino mask is the fixed reference; its self-comparison
scores 1.

**(A, B)** Mean whole-volume AP versus IoU threshold, high irradiance left and
low right, using one-to-one matching. Colour, model; solid/dashed,
restored/raw input. The grey dotted 0.743 line is published 2D
inter-annotator AP@0.5.
**(C)** Reference recall at best-overlap IoU ≥0.5 and mean best-overlap IoU
versus cell depth, including misses and zeros.
**(D)** The same metrics versus local intrinsic CNR of the common raw CAAX
image, using the Figure 2 definition with cell regions. Bins require at least 30 references.

**(E, F)** High- and low-irradiance colonies at 15 and 95 µm, with native
XZ/YZ details beside each XY section. Magenta, restored cpdino reference;
yellow, CPSAM on the displayed input; white, coincidence. Raw/restored views share section
coordinates and colony crops, which do not affect scores. Cyan marks detail
locations.
Scale bars: XY, 40 µm; XZ/YZ, 10 µm.
Full montage, Figure S4; cell-boundary and shape analysis, Figure S5.

Rebuild with `bfs-figures figure-3`. Files: [`figure_3.pdf`](figure_3.pdf).

---

## Figure 3E/F enlarged companion. Matched cell masks at all four depths

<img src="preview/figure_3_montage.png" width="100%">

**Enlarged companion to Figure 3E/F.** The same high- and low-irradiance S00
colonies are shown at z=15,45,75,95 µm. High irradiance (1120 mW/cm² at 488 nm)
is above low irradiance (140 mW/cm²); each has raw/restored rows. XY sections
show the complete main colony, with native XZ/YZ detail views beside each image.
Magenta is restored fine-tuned cpdino CP −6, held fixed as the scoring reference;
yellow is fine-tuned CPSAM CP −6 on the row's input. White denotes coincident
contours and cyan denotes shared section guides. No contours are projected
through a depth slab. Both models use anisotropy 3.09, 2× downsampling, Z/XY
flow smoothing 2/0 and cells-by-nuclei harmonization with boundary expansion.
Restored cpdino is a self-comparison; this is model agreement, not independent
human-annotated accuracy. The same image limits, spatial selection, native
coordinates and crop rules as Figure 3 apply. XY scale bars are 40 µm; XZ/YZ
bars are 10 µm. See the Figure 3 legend and committed section metadata for
full definitions. This enlarged montage is a companion, not an additional
numbered main figure. Historical montages remain in the versioned review archive.

Rebuild with `bfs-figures figure-3-montage`. Files: [`figure_3_montage.pdf`](figure_3_montage.pdf).

---

## Figure 4. Matched preprocessing-stage comparisons for nuclear and cell segmentation

<img src="preview/figure_4.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A, B | Nuclear AP versus IoU threshold | high and low irradiance |
| C, D | Cell AP versus IoU threshold | high and low irradiance |
| E | Reference objects missed versus depth | nuclei above cells |
| F | Predicted/reference volume versus depth | detected references |
| G, H | Four-stage native XY/XZ/YZ overlays | low-irradiance H2B and CAAX |

**Figure 4. Contributions of preprocessing to nuclear and cell segmentation.**
Fine-tuned CPSAM and cpdino models trained on restored inputs were evaluated
across four cumulative stages: raw, then adding black-reference subtraction,
depth-attenuation correction (+ Z attenuation in the key) and denoising. Each comparison includes
25 paired scenes per compartment and irradiance: H2B at 1,820 and
224 mW/cm² (640 nm), CAAX at 1,120 and 140 mW/cm² (488 nm).

**(A to D)** Nuclear (A, B) and cell (C, D) AP versus IoU threshold, with high
irradiance left and low right. Lines, scene means; shading, SEM. AP uses one-to-one instance matching. The fixed reference is
each scene's restored fine-tuned cpdino output; restored cpdino is predominantly
a self-comparison. The grey dotted line is published 2D
inter-annotator AP@0.5 (0.743).

**(E)** Percentage of reference objects lacking a prediction with best-overlap
IoU ≥0.5 versus depth. **(F)** Mean predicted/reference object-volume ratio
among detected references only. Values above 100% indicate larger predicted
objects, not recovery of more than 100% of reference voxels. Missed references
contribute to E but are excluded from F. Depth bins are 10 µm with at least
30 eligible references each; nuclei are above cells.

**(G, H)** Low-irradiance H2B and CAAX examples corresponding to B and D.
Yellow, stage-specific CPSAM predictions; magenta, fixed restored cpdino
reference; white, coincident contours. All stages share
native XY/XZ/YZ section coordinates; cyan marks locate orthogonal details in
single sections, not slab projections.
XY scale bars: 20 µm (H2B) and 40 µm (CAAX); XZ/YZ: 10 µm. See also Figure S6.

Rebuild with `bfs-figures figure-4`. Files: [`figure_4.pdf`](figure_4.pdf).

---

## Figure 4G/H enlarged companion. Native four-stage overlays at both irradiances

<img src="preview/figure_4_montage.png" width="100%">

Four cumulative preprocessing stages are shown for the same H2B and CAAX examples
as Figures 2–4. Rows show high-irradiance H2B F2-H-S24 (1820 mW/cm², z=85 µm),
low-irradiance H2B F2-L-S21 (224 mW/cm², z=85 µm), high-irradiance CAAX F3-H-S00
(1120 mW/cm², z=95 µm), and low-irradiance CAAX F3-L-S00 (140 mW/cm², z=95 µm).
Columns show raw, black-reference subtraction, plus z-attenuation correction,
and plus denoising. Magenta is the fixed restored fine-tuned cpdino reference;
yellow is fine-tuned CPSAM evaluated on that stage; white is coincident contours.
Nuclear CP is 0 and cell CP is −6. Contours are unsmoothed vector paths on native pixel interfaces. Native single-plane XY views show the whole
colony, with XZ/YZ details at the same marked coordinates in every stage. Cyan
marks section locations. Eligibility is applied to full 3D labels before slicing.
Scale bars: H2B XY 20 µm; CAAX XY 40 µm; all XZ/YZ 10 µm. Stage-specific contrast
windows are the same as Figure 4 and support boundary inspection rather than
quantifying intensity gain. The comparisons measure agreement with model-derived
references. See the [Figure 4 methods](https://github.com/AllenCell/bfs2-paper-figures/blob/main/docs/figure4-evaluation-methods.md)
for the full protocol, scoring definitions, spatial selection and source bindings. The enlarged companion preserves all four
irradiance/compartment examples without shrinking the main-page images.

Rebuild with `bfs-figures figure-4-montage`. Files: [`figure_4_montage.pdf`](figure_4_montage.pdf).

---

## Figure 5. Lattice tracking: joint division review and lineage accounting

<img src="preview/figure_5.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Cumulative output IDs, final cell counts and confirmed-division baseline | Conservative noncell filtering applied to both trackers |
| B | Joint division, follow-up and non-division checks | 106 confirmed events, 17 follow-up cases, 89 negative windows |
| C | Recorded BFS calls and matched confirmed division events | Total predictions are distinguished from validated recall |
| D | Track identifiers by lineage origin | Fragment and identity errors remain counted |
| E | Reviewed-set precision, recall, F1 and confusion counts | All division predictions resolved |
| F | Complete endpoint population accounting | Starting cells + predicted divisions + later starts − terminal ends |

**Figure 5. Lattice light-sheet tracking assessed by human review and lineage accounting.**
BFS and HOCT were evaluated on one H2B-labelled AICS-0061 hiPSC colony (T100 to
T299; 200 frames configured at 5-min intervals, measured mean 309.5 s). The
joint reference contains 106 confirmed divisions and 89 reviewed non-division
windows.

**(A)** Cumulative output IDs and final cell counts after confirmed noncell
exclusions: BFS retains 354 IDs and HOCT 477. IDs represent trajectory segments,
not necessarily distinct cells. The reviewed-event budgets are
$131+2\times106=343$ IDs and $131+106=237$ cells; subtracting two confirmed
apoptotic deaths gives $131+106-2=235$ viable cells.

**(B)** Passed division, identity/follow-up and non-division checks (106, 17 and
89 cases). Follow-up checks are replayed after noncell exclusions: BFS passes
17/17 and HOCT 6/17. **(C)** BFS division calls (pale blue) and matched reference
events. BFS makes 107 calls, including one false positive, and matches 106/106
events; HOCT matches 75/106. The horizontal line marks the reference total.

**(D)** IDs grouped by lineage origin; fragmentation and identity errors remain
counted. **(E)** Division-event precision, recall and F1 with confusion counts:
BFS, 0.9907/1.0000/0.9953; HOCT, 0.4777/0.7075/0.5703.

**(F)** Endpoint accounting: starting cells, predicted divisions and later
parentless starts, minus ends without successors. BFS gives $131+107+6-11=233$;
HOCT gives $131+157+32-86=234$. Terminal ends include apoptosis and tracking or
segmentation errors, so similar final counts need not imply similar lineages.

Rebuild with `bfs-figures figure-5`. Files: [`figure_5.pdf`](figure_5.pdf).

---

## Figure 6. Preprocessing, division calling and lineage reconstruction in a mouse organoid

<img src="preview/figure_6.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | The 2 × 2 comparison | raw or denoised input, BFS or HOCT tracking |
| B | Paired XY/XZ segmentation examples | T12–T14 and T416, native pixels |
| C | Detection F1 per frame; CTC and detection scores | gold masks and gold lineage, T12–T262 |
| D | Division F1 per window; founder accuracy | gold divisions, gold lineage, reviewed T300 founders |
| E | Lineage trees | gold lineage and the four arms, shared axes |
| F | Orphan starts and short tracks | descriptive, no reference |
| G | Tracking time, peak RAM, GPU memory above idle | full 600-frame timelapse |

**Figure 6. Preprocessing, division calling and lineage reconstruction in a single-cell-derived mouse organoid.**
Raw and denoised z stacks of one organoid were segmented by one fine-tuned Cellpose-SAM model with mitotic mask correction and tracked with BFS or HOCT. Panels C to E are scored against hand annotation: gold masks (T12–T262), gold divisions (T13–T400), the gold lineage linking them, and founders reviewed at T300. **(A)** The 2 × 2 comparison. **(B)** Paired XY slices and XZ reslices of the raw and denoised inputs with mask outlines, during a mitosis (T12–T14) and late in the movie (T416). Scale bar, 10 µm; all views share it. **(C)** Left, detection F1 against the gold masks per frame (trailing 10-frame mean; the axis starts at 90%). Right, CTC metrics against the gold lineage and detection precision, recall and F1 against the gold masks, T12–T262, in per cent; darker cells are higher scores. **(D)** Left, division F1 at the midpoint of each window (T13–T100, T101–T200, T201–T272 and T273–T400), each point labelled with its number of false calls; the shaded T273–T400 window was held out from segmentation fine-tuning. Right, founder accuracy against the gold lineage at T100, T200 and T262 and against the reviewed T300 founders, with the number of reference nuclei under each frame. **(E)** Lineage trees on a shared time axis and shared founder-family bands: the gold lineage, then each arm's own tracking. Filled marks match a gold division, open marks are false calls and crosses are gold divisions the arm missed (scored T13–T400); line colour is the founder at T7. After T262 (shaded) the gold tree continues with BFS denoised tracking, not hand-corrected and not scored; T1 to T7 (grey) is shared display context. **(F)** Cumulative orphan starts, and the fraction of tracks lasting at most 10 frames by the 100-frame window in which the track starts. **(G)** Tracking time, peak RAM and GPU memory above idle for the full 600-frame timelapse. In C, D, F and G, BFS is blue and HOCT orange; raw-input arms are lighter and dashed.

Rebuild with `bfs-figures figure-6`. Files: [`figure_6.pdf`](figure_6.pdf).

---

## Figure 7. Denoising improves mitotic-phase classification on fixed masks

<img src="preview/figure_7.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Mitotic AUROC per stage | all features versus intensity and texture only |
| B | Mitotic miss rate versus z depth | intensity and texture only, Wilson 95% CI |
| C | Standardized partial AUROC (FPR ≤ 2%) within each depth bin | intensity and texture only |
| D | Share of importance by feature family | all features |
| E | Miss rate pooled and in 20 µm depth bands | intensity and texture only, Wilson 95% CI, McNemar |
| F | Learning curve, held-out AUROC | default versus constrained forest, shuffled labels |
| G | Learning curve, held-out mitotic recall | same models |
| H | Phase-group recall by depth, <40 and ≥40 µm | Raw vs + Denoise, Wilson 95% CI, McNemar |

**Figure 7. Denoising improves mitotic-phase classification on fixed masks.**
One random forest per cumulative preprocessing stage (raw; + BR, black-reference subtraction; + Z-atten., depth-attenuation correction; + Denoise, denoising)
was trained on the same 1,890 nuclei of plate 3500008816 (502 mitotic, prophase to telophase) and scored by
scene-grouped fivefold cross-validation repeated five times. All stages are measured in masks segmented from the
denoised stage; features of mask size, shape, position and edge intensity were removed in B, C and E to H.
**(A)** Mitotic AUROC per stage, all features and intensity and texture only, with 95% bootstrap intervals over objects.
**(B)** Fraction of mitoses missed in 10 µm depth bins at each stage's 2% false-positive threshold, with 95% Wilson
intervals. **(C)** Standardised partial AUROC (false-positive rates
up to 2%) within each depth bin, with 95% bootstrap intervals; chance is 0.5. **(D)** Random-forest importance by
feature family for the all-feature models, with 95% intervals over 30 bootstrap refits. **(E)** Miss rate pooled over depth and in 20 µm depth bands at the threshold of B, with 95% Wilson intervals; n is the number of mitotic objects per band. Brackets compare each stage with + Denoise on the same mitoses (object-level exact McNemar test, Holm-adjusted; *** p < 0.001, ** p < 0.01, ns p ≥ 0.05). **(F, G)** Held-out AUROC and mitotic recall against the number
of mitotic training objects, raw and + Denoise, default forest (solid) and `min_samples_leaf=3` (dashed); shading is
an approximate 95% interval and the shuffled-label control is printed in F. **(H)** Recall per phase group shallower
and deeper than 40 µm, raw and + Denoise, with 95% Wilson intervals and object-level Holm-adjusted exact McNemar tests (* p < 0.05).
Apoptotic objects are excluded from B, C and E. Intervals and tests are object-level; nuclei cluster within scenes, and scene-level bootstrap intervals are reported in the text and STAR Methods.

Rebuild with `bfs-figures figure-7`. Files: [`figure_7.pdf`](figure_7.pdf).

---

## Membrane perimeter review. Human mask errors and local membrane contrast

<img src="preview/membrane_perimeter_review.png" width="100%">

**Membrane perimeter review.** (A) Mean absolute radial mask-to-human boundary
error for paired raw/restored inputs, measured against the same human points.
Each line is one reviewed cell plane; only edges measurable in both inputs are
paired within a model. This conditional boundary-placement view excludes one
human-flagged fragmented cell (F3-H-S07, reference 336) from both models and
inputs; its full-data scores and native-mask audit are retained separately.
(B) The same mask errors versus reference cell centroid
depth and local raw membrane CNR. Depth points represent cells. CNR points use
fixed bins, averaging edges within cells, then cells within stacks and equally
across stacks; connecting lines guide the eye. Open markers: raw; filled:
restored. Diamonds identify cells from the second annotation round (50–90 µm); circles
show the first round in A and the depth plots. CPSAM, blue; cpdino, magenta. The membrane CNR samples native pixels
around human-located walls, oriented using adjacent human points; it differs
from whole-cell intrinsic CNR. Bands with ambiguous flank contrast or unavailable
normals are retained in depth plots but excluded from CNR bins. (C, following
pages) Eight examples, one per irradiance/depth stratum, chosen by depth rather
than error. Blue dots: human locations; yellow: CPSAM; magenta: cpdino. Both
models are fine-tuned. Raw/restored crops share a plane and field, with separate
intensity display windows. The eight image examples are retained from the
original review. Scale bars, 2 µm. The combined review contains 1,214 located
edges across 51 cell planes and eight stacks (four per irradiance), including
664 newly marked edges across 28 planes. There are 50 cell
planes in the conditional boundary view; these repeated
samples informed development and are not an independent accuracy test. Missing
or multiple mask crossings remain coverage outcomes, not zero errors. Gray bands
mark one lateral pixel (~0.162 µm), not optical resolution. Dashed gray lines in
A and B mark the theoretical lateral PSF FWHM (0.208 µm), an optical scale
reference, not a minimum measurable boundary displacement. These annotations do
not validate the automated ridge measure of Figure S5A–E; the third page of
Figure S5 includes these direct human comparisons as panels F and G.

Rebuild with `bfs-figures membrane-perimeter-review`. Files: [`membrane_perimeter_review.pdf`](membrane_perimeter_review.pdf).

---

## Graphical abstract. One pipeline, multiple modalities supported

<img src="preview/graphical_abstract.png" width="100%">

BFS 2 restores, segments and tracks living cells in 3D across imaging
modalities. Each column is one modality and reads from top to bottom.
Spinning disk: membrane (magenta) and nuclei (cyan) of a live hiPSC lumenoid,
the 3D cell masks cut away to show the lumen, and the 3D nuclear masks. Light-sheet: a low-light nuclear volume as
acquired, the same volume after BFS 2 restoration, and tracked nuclear masks
colored by lineage, with white rings marking divisions. Label-free: a
brightfield volume, the nuclear (cyan) and cell-boundary (magenta) channels
predicted from it by BFS 2, and instance masks of cells, nuclei and mitochondria.
Mask colors distinguish instances and do not represent cell classes. The
lower icons are schematics of the reported outputs, not measurements.

Every tile is a fixed crop of a rendered BFS 2 summary movie or still; source
files, frame times, crop boxes and hashes are recorded in
`data/abstract_modalities/metadata.json`. Scale bars: 20 µm, redrawn at the
length each source render drew; in the perspective 3D views the bar applies at
the render's reference plane only. Display processing is programmatic, applied
to the whole tile, and limited to the following. Crops are resampled to the
tile size with a Lanczos filter. The spinning-disk input merges the movie's two
grayscale views as magenta and cyan. The nuclear view is multiplied by 2.2.
The membrane view is multiplied by 3.0 and raised to a gamma of 0.6 so that
the fainter cell edges are visible. The brightfield
tile is stretched linearly between the 1st and 99th percentiles of the rendered
volume, excluding the black surround, then raised to a gamma of 0.7 to show the
dark interior. The predicted cell-boundary channel, taken as the magenta
component of the rendered composite (the smaller of red and blue, minus
green), is multiplied by 3.5 and raised to a gamma of 0.65 so that the fainter
boundaries at the edge of the lumenoid are visible; the predicted nuclear
channel is unchanged. The label-free instance masks are multiplied by 1.4.
No local or object-specific adjustment is applied, values are clipped at white,
and the remaining tiles are shown as rendered. Brightness is not a calibrated intensity
comparison between tiles. These are model outputs, not independent
ground-truth accuracy. The export is a 1200 × 1200-pixel, 300 dpi RGB image
with 12–13 pt text.

Rebuild with `bfs-figures graphical-abstract`. Files: [`graphical_abstract.pdf`](graphical_abstract.pdf).

---

## Figure S1. Label-free and structure-segmentation workflows

<img src="preview/supp_figure_1.png" width="100%">

**Figure S1. Label-free and structure-segmentation workflows, related to Figure 1.**
Brightfield input, label-free nuclear and cell instances, and TOM20 structure segmentation show the same acquisition and timepoint. The complete saved XY field is shown at z = 13.5 µm (left), with instance masks at 50% opacity over their predicted fluorescence channels. The centre shows tilted predicted nuclear (blue) and cell (gold) fluorescence above the nuclear and cell instance volumes. Masks were generated with cpdino at cell probability 0 and nuclei-by-cell harmonisation. Cyan boxes locate the shared mitochondrial detail within the larger fields; the right column shows TOM20 overviews and enlarged details. MegaSeg shows semantic mitochondrial masks; Nellie and label-free instance colours identify labels. Scale bars, 10 µm in overviews and 2 µm in mitochondrial details. These are workflow examples, not a paired accuracy comparison. Model, rendering and source procedures are in STAR Methods.

Rebuild with `bfs-figures supp-figure-1`. Files: [`supp_figure_1.pdf`](supp_figure_1.pdf).

---

## Figure S10. Throughput and TensorRT rebuild reproducibility

<img src="preview/supp_figure_10.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Inference time per stack by configuration, without causal interpretation of counts | log-scaled time axis |
| B | Denoising phase time by backend | 2 channels, one stack |
| C | Saved-array TensorRT rebuild and cache-replay checks | three frames; not a PyTorch comparison |

**Figure S10. Throughput and TensorRT rebuild reproducibility, related to Figure 1.**
**(A)** Nuclear-plus-cell inference on one 197 × 810 × 803-voxel stack,
BFS commit 2f8bea617 (22 October 2026), one NVIDIA RTX PRO 5000 Blackwell.
Bars show the seven configurations named on the axis: the mean of two runs for the
four fp32 PyTorch and TensorRT configurations with ROI and downsampling both on
or both off, and one run for the bf16, ROI-only and downsampling-only PyTorch
configurations; engine-build runs are excluded. Fold values are relative to the
slowest configuration (PyTorch, fp32, ROI off, full resolution), so the 28.4-fold
value combines ROI cropping, 2× downsampling and TensorRT, and cropping and
downsampling change the masks. With ROI and 2× downsampling fixed, PyTorch and TensorRT take 172.48 and 54.30 s for inference
and 192.30 and 78.15 s wall time (3.18-fold and 2.46-fold speedups). Their
181 nuclear and 198 cell labels all match at IoU > 0.5; mean matched IoU is
0.9995 and 0.9992, respectively. These are prediction-agreement measurements,
not independent accuracy. The complete saved-mask comparisons, including
full-resolution results and repeat hashes, accompany the source data.

**(B)** Two-channel Cellpose 3 denoising on the same stack: cold fp32, warm fp32
and bf16 PyTorch runs (one each) and the mean of two cached TensorRT fp16 runs. Warm PyTorch and TensorRT phase times are 69.51 and 30.34 s
(2.29-fold); corresponding wall times are 75.10 and 35.70 s (2.10-fold).

**(C)** Independent output-array checks on three early Liberali frames compare
reusing a saved engine, rebuilding a fresh engine without a shared timing cache,
and replaying the timing cache in its standard and strict modes. Points show the fraction of denoised voxels that change. The table reports
changed segmentation-label voxels at each frame; label changes can include ID
permutations. Both replay modes give identical arrays in these tests. The segmentation
frames contain 1, 1 and 3 instances, so this is a small reproducibility check,
not an accuracy benchmark. The matched post-repair PyTorch/TensorRT comparison
in A uses a separate stack and does not imply array equality between backends.

Rebuild with `bfs-figures supp-figure-10`. Files: [`supp_figure_10.pdf`](supp_figure_10.pdf).

---

## Figure S11. The natural-language assistant

<img src="preview/supp_figure_11.png" width="100%">

**Figure S11. The natural-language assistant, related to Figure 1.**
**(A)** Components and data flow. The assistant runs through the user's own Claude Code program and acts only through 23 BFS2 tools served on the local machine. Text, file metadata, parameter values and summary statistics are sent to the model service. Image pixels are not sent. **(B)** With no saved project, notes or recipes, a plain-language request creates a project for the Figure 5 lattice series. The reply summarizes the file metadata, and the expanded steps list the BFS2 tools it called. **(C, second page)** The Track page lists each setting the assistant changed, with the previous and new value, the reason and the evidence. Selected rows can be undone, and the page's widgets show the new values. **(D)** A parameters file from another project was imported and the input set to a single timepoint file. Start-of-stage checks found one blocking error, BFS2 derived and applied the fix, and the assistant listed the imported values it left for the user to decide. **(E, third page)** A user correction is saved as a note for all projects. A second project lists the note under "Notes Claude keeps", and its setup reply applies the note without asking. Panels are excerpts of one session, shown in full in Video S1. Screenshots were taken at BFS2 commit 4b66ae47c (version 2.37.2) with Claude Code 2.1.312 and model alias opus (Opus 5.5, high effort) on 27 October 2026. The figure shows capabilities and contains no measurements.

## Video S1

The manuscript's legend for the session video in `data/assistant_screenshots_2026-10-27/`.

**Video S1. A recorded assistant session, related to Figure 1.**
The session behind Figure S11 at 1920 × 1080: project setup by plain-language request, the Track page's list of changed settings, start-of-stage checks after importing another project's settings, a correction saved for all projects, and its use in a second project. Actions play in real time. The assistant's four waits play at 8× speed with an on-screen label, and idle stretches are cut. A red ring marks the pointer. One attempt with an OME-Zarr organoid dataset is omitted because BFS2 2.37.2 does not read the OME-Zarr time axis; the receipt records it. Software and model as in Figure S11.

Rebuild with `bfs-figures supp-figure-11`. Files: [`supp_figure_11.pdf`](supp_figure_11.pdf).

---

## Figure S12. The Data Viewer links measurements, lineages and selections

<img src="preview/supp_figure_12.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Control rail, main chart of all 374 tracks and summary cards | Two crops of one window |
| B | Lineage panel after clicking the node of track 147 | Mother 11, daughters 472 and 475 highlighted |
| C | Main chart for the four selected tracks | Nuclear volume against time in hours |
| D | Main chart maximized, linear fit to a box selection | Slope in µm³ per hour, second page |
| E | Table panel for the selected objects | Rows across the division of track 11 |

**Figure S12. The Data Viewer links measurements, lineages and selections, related to Figure 1.**
Screenshots of the BFS2 Data Viewer (version 2.41.0, commit 1f79d49aa) displaying the tracks that BFS2 wrote for the Figure 5 lattice light-sheet series (H2B-labelled AICS61 hiPSC colony, T100–T299, 5 min per frame). The viewer shows the tracker's output as written: 38,143 objects in 374 tracks, including the 20 tracks that Figure 5 removes after review as not being cells. Volumes and positions are those of the released tracking records, placed in the project's feature table under BFS2's column names. The images and the feature table of this acquisition are not in the released data, so no intensity or texture feature appears. **(A)** The Chart section of the control rail beside the main chart. Chart type, X axis, Y features and colour are picked from the columns of the project's tables. Here nuclear volume (gpu_volume_um3_C1, in µm³) is plotted against time for all 374 tracks. The cards beneath summarize the view: 38,141 objects, 374 tracks and 200 timepoints. The viewer's default outlier rule leaves out two objects above 2.5 times the median volume. **(B)** The lineage panel, with time running downwards. Clicking the node of track 147, a daughter of the track 11 division shown in Figure 1C, with "Parent → daughters" chosen loads that cell, its mother (11) and its daughters (472 and 475) into every panel and highlights them in orange. **(C)** The main chart after that click: the five frames of the mother before it divides, one complete cell cycle of track 147 (15.4 h) and the first frames of its daughters. **(D, second page)** The main chart maximized and drawn with markers. A box selection of track 147 from 9.0 to 23.4 h (174 points) followed by "Fit linear" overlays the regression and reports its slope in physical units, 35.38 µm³ per hour (R² = 0.949). The selection outline clears when the fit is drawn. **(E)** A table panel added from the panel menu lists the 210 selected objects and has an "Export CSV" button. The rows shown span the division: track 11 ends at T104 and track 147 starts at T105 with about half the volume. Panels are parts of viewer windows, cropped so that the viewer's smallest type prints at 7 pt. The light theme was chosen in the viewer, and its charts keep a dark plot style. The viewer's "Visualize in napari" button and a double-click on a data point send tracks to a paired napari window that shows the images. That window is not shown because the image volumes are not on the capture workstation. Screenshots were taken on 12 November 2026. The figure shows capabilities and reports no new measurement: the card values and the fitted slope illustrate what the viewer displays for these tracks.

Rebuild with `bfs-figures supp-figure-12`. Files: [`supp_figure_12.pdf`](supp_figure_12.pdf).

---

## Figure S13. Depth-attenuation exponential fits

<img src="preview/supp_figure_13.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | H2B signal statistic, saved exponential fit and resulting gain against depth | one low-irradiance scene, measured from released voxels |
| B | CAAX signal statistic, saved exponential fit and resulting gain against depth | same scene |
| C | Fitted decay of every scene, relative to its first fitted plane | 100 saved fits, models only |
| D | Fitted half-depth by channel and irradiance | 25 scenes per group |

**Figure S13. Depth-attenuation exponential fits, related to Figures 1 and 4.**
**(A, B)** Signal against depth in one low-irradiance scene (scene S21 of acquisition 3500008568, the volume shown in Figure 1B), for H2B at 640 nm (A) and CAAX at 488 nm (B). Upper plots: circles show the signal statistic that BFS2 fits, the 99.5th minus the 10th percentile of each black-reference-subtracted plane, recomputed from the released volume, which keeps every second plane and every second pixel (111 planes). The coloured line is the exponential that BFS2 saved for that scene and channel, I(z) ∝ exp(−αz); on the logarithmic axis it is a straight line. It runs from the first fitted plane (dotted line), where the signal peaks, to the last plane of the stack. The dashed line is the target, the 60th percentile of the statistic. Over the fitted planes the saved fit accounts for 96% of the variance of the log statistic in both channels (R² 0.962 for H2B, 0.960 for CAAX), with half-depths of 82.6 and 34.3 µm. Lower plots: the resulting gain. The line is the gain the fit implies, the target divided by the fitted signal and never less than 1, so amplification begins where the fit falls below the target (48.7 µm for H2B, 42.6 µm for CAAX). Circles are the gain that was applied, recovered from the released voxels before and after correction and drawn every 4 µm. The implied gain lies within the recovered bounds in all 111 planes of both channels and reaches 1.67-fold (H2B) and 3.90-fold (CAAX) at the deepest plane. **(C)** The fitted decay of every scene. Each line is one saved fit relative to its value at the first fitted plane, drawn to the last plane of its stack, for 25 high-irradiance scenes (acquisition 3500008161) and 25 low-irradiance scenes (acquisition 3500008568) per channel, 100 fits in all. The dotted line marks one half. **(D)** Half-depth, ln 2/α, of the same 100 fits. Bars and numbers are medians of 25 scenes: 28.0 µm for CAAX and 38.1 µm for H2B at high irradiance, and 31.0 and 68.7 µm at low irradiance. Depth is the plane index multiplied by the 0.5 µm axial step. Measured points exist for the one scene whose voxels are released; C and D show fitted models only. The fits describe the pipeline's background-subtracted intensity statistic, which also falls where the specimen thins, and are not optical attenuation coefficients.

Rebuild with `bfs-figures supp-figure-13`. Files: [`supp_figure_13.pdf`](supp_figure_13.pdf).

---

## Figure S14. Segmentation and tracking capacity at a glance

<img src="preview/supp_figure_14.png" width="100%">

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Segmentation input volume completed: in-memory baseline, streamed execution, one H200 GPU | log-scaled volume axis; tiled real image |
| B | Tracked nuclei per frame completed: BFS2 against HOCT | log-scaled count axis; synthetic nuclei |

**Figure S14. Segmentation and tracking capacity at a glance, related to Figures 2, 3 and 5.**
Filled markers are completed runs, joined by a line within each configuration; crosses are runs that reached a configured resource limit. Both axes are logarithmic. **(A)** Input volume of nuclear segmentation at twofold downsampling, in gigavoxels (Gvox, $10^9$ voxels). Inputs are XY-tiled copies of one restored lattice light-sheet H2B timepoint. On one workstation (one 48 GB GPU, 256 GB host memory), the in-memory baseline completed 5.5 Gvox (8 copies; 1,606 nuclei in 6.6 min, whole-device GPU peak 37.59 GiB) and reached the 90% GPU allocation cap at 11.0 Gvox and the 150 GiB host-memory cap at 22.1 Gvox. Streamed (out-of-core) execution on the same workstation completed inputs from 0.7 to 353.5 Gvox, under WSL up to 44.2 Gvox and under native Windows from 5.5 to 353.5 Gvox. The largest (512 copies, 64 times the largest input the baseline completed) saved a mask of 103,044 nuclei in 10 h 45 min with a GPU peak of 8.87 GiB. One NVIDIA H200 GPU in a cluster job completed 1,060.6 Gvox (1.06 teravoxels; 1,536 copies) with ROI detection off, saving 300,945 nuclei in 44 h 41 min with a GPU peak of 3.28 GiB. Both times include mask saving. The H200 run differs from the workstation runs in hardware and settings, so it is a separate capacity point and its nuclear count is not comparable with theirs. **(B)** Nuclei per frame in GPU tracking of synthetic ten-frame series on one workstation GPU under a 90% allocation cap, plotted at the largest frame of each series. BFS2 completed five series that start with 50,000 to 1,000,000 nuclei and reach 53,656 to 1,064,500 through division. The largest took 895 s per frame with a whole-device GPU peak of 6.77 GiB and scored TRA 1.000 against the generated lineages. HOCT, given the smallest series, ran out of GPU memory at the cap (whole-device peak 43.2 GiB) and failed again in a validation run without the cap, so no HOCT run completed and larger series were not attempted. Segmentation inputs are tiled copies of a real image and tracking inputs are synthetic nuclei: these runs establish processing capacity, not biological accuracy in an intact organism. In 149 smaller matched comparisons covering 46 distinct mask files, streamed masks were byte-identical to their in-memory counterparts (`data/performance_scaling_2026-10-05/raw/segmentation/compare.csv`). Runtime, memory and scratch use for every point are in Figures S8 and S9 and Table S4.

Rebuild with `bfs-figures supp-figure-14`. Files: [`supp_figure_14.pdf`](supp_figure_14.pdf).

---

## Figure S2. Nuclear segmentation montage

<img src="preview/supp_figure_2.png" width="100%">

**Figure S2. Nuclear segmentation montage, related to Figure 2.**
High (A; 1,820 mW/cm²) and low (B; 224 mW/cm²) 640-nm acquisitions are shown at 25 and 85 µm. Four pages show fine-tuned CPSAM, CPSAM v2, cpdino and cpdino-ViT-B on the same fields and native XY/XZ/YZ sections as Figure 2. Each page pairs raw and restored inputs against the fixed restored fine-tuned cpdino reference. Magenta: reference; yellow: the model named on the page, evaluated on the displayed input; white: coincident contours. On the cpdino page, the raw row compares raw-input predictions with restored-input reference masks; only the restored row is an identical-mask self-comparison, not independent accuracy. Reference and predictions share cell probability 0, without cell-guided nuclear harmonisation; original mask IDs and the Figure 2 eligibility rules are retained. Cyan marks orthogonal details. Contours are native single-plane sections. Scale bars: XY 20 µm; XZ/YZ 10 µm. Separate raw/restored display windows support boundary inspection, not intensity-gain measurement. Model-derived reference agreement is not independent accuracy.

Rebuild with `bfs-figures supp-figure-2`. Files: [`supp_figure_2.pdf`](supp_figure_2.pdf).

---

## Figure S3. Image-edge validation of nuclear boundaries

<img src="preview/supp_figure_3.png" width="100%">

**Figure S3. Image-edge validation of nuclear boundaries, related to Figure 2.**
Four high- and four low-irradiance stacks are evaluated using saved masks from four fine-tuned models. Raw- and restored-input masks are scored against the same restored H2B edge map. (A, B) Per-object alignment and lateral absolute offset versus depth and local raw-image CNR. (C) Signed offset versus CNR; positive values place the image edge outside the mask. (D, second page) Alignment versus surface-area/volume ratio relative to an ellipsoid. (E, second page) Lateral/axial offsets and shape distributions. The dark curve is the empirical best alignment among the eight masks and their ±1/±2-pixel XY perturbations, not a theoretical accuracy bound. Lines are binned medians, with interquartile intervals where shown (at least 30 objects). Grey references mark theoretical PSF widths. Human-confirmed debris is excluded. Reference labels still define pairing and background sampling; the edge score does not establish independent biological correctness. The nearest-peak edge selector used here also sets the CAAX alignment and offsets in Figure S5 (A to C, and the shared-wall offsets in E), which are not interpreted as boundary accuracy; it has not been separately audited against human-marked nuclear edges. See STAR Methods for sampling, resolvability and selection.

Rebuild with `bfs-figures supp-figure-3`. Files: [`supp_figure_3.pdf`](supp_figure_3.pdf).

---

## Figure S4. Cell segmentation montage across four depths

<img src="preview/supp_figure_4.png" width="100%">

**Figure S4. Cell segmentation montage across four depths, related to Figure 3.**
High (A; 1,120 mW/cm²) and low (B; 140 mW/cm²) 488-nm acquisitions are shown at 15, 45, 75 and 95 µm. Four pages show fine-tuned CPSAM, CPSAM v2, cpdino and cpdino-ViT-B on the same fields and native XY/XZ/YZ sections as Figure 3. Each page pairs raw and restored inputs against the fixed restored fine-tuned cpdino reference. Magenta: reference; yellow: the model named on the page, evaluated on the displayed input; white: coincident contours. On the cpdino page, the raw row compares raw-input predictions with restored-input reference masks; only the restored row is an identical-mask self-comparison, not independent accuracy. Reference and predictions share cell probability −6 and cells-by-nuclei harmonisation with boundary expansion; original mask IDs and the Figure 3 eligibility rules are retained. Cyan marks shared section guides; outlines are not projected through slabs. Scale bars: XY 40 µm; XZ/YZ 10 µm. Image contrast and coordinates match Figure 3. Model-derived reference agreement is not independent accuracy.

Rebuild with `bfs-figures supp-figure-4`. Files: [`supp_figure_4.pdf`](supp_figure_4.pdf).

---

## Figure S5. Cell-boundary and shape analysis

<img src="preview/supp_figure_5.png" width="100%">

**Figure S5. Cell-boundary and shape analysis, related to Figure 3.**
All panels use the Figure 3 masks regenerated at BFS `defadd9e6`. Panels A to E are automated measurements of mask placement against a ridge map of the restored CAAX image; panels F and G compare the same masks with human-marked membrane edges.

(A to E) Saved masks from four fine-tuned models, for raw and restored input, in four stacks at each irradiance (1,734 high- and 2,851 low-irradiance reference cells detected in both inputs of at least one model) are scored against the same restored-image CAAX ridge map (Meijering bright-ridge response at scales of 1–3 voxels). At up to 2,000 sampled boundary points per cell, the ridge map is profiled along the surface normal over ±1.5 µm; the automated membrane estimate is the significant ridge maximum nearest the mask surface (at least 3 noise SD above the profile minimum), and points without one are not scored. Alignment is the ridge response at the mask surface divided by the response at that maximum, and offset is the distance between the two; each cell contributes its median over scored points. (A) Per-cell alignment and lateral absolute offset versus cell z-centroid. (B) The same measures versus cell-wide membrane-shell CNR of the raw image, which samples each whole boundary shell and differs from the per-edge membrane CNR in G. (C) Signed normal offset in nanometres versus the same CNR; positive values place the ridge outside the mask (200 nm = 0.2 µm). Lines are medians in 10-µm depth or unit-CNR bins of at least 30 cells, solid for restored and dashed for raw input, with interquartile ranges. In the alignment rows the dark curve is the empirical best placement among each cell's saved masks and their ±1- and ±2-pixel XY shifts; grey dashed lines mark the theoretical lateral PSF FWHM (0.21 µm). The nearest-maximum rule has not been validated against human-marked membrane edges: it can select a minor ridge beside the dominant membrane signal, and in an audit of the original masks all 32 restored stack-and-model depth correlations reversed direction under a strongest-peak rule. Panels A to C and the shared-wall offsets in E therefore describe placement relative to this automated ridge estimate and are not interpreted as boundary accuracy. (D, second page) Within-object change in surface roughness, restored minus raw; negative values indicate smoother surfaces. Open circles are the four stack medians; diamonds are their median. Roughness is computed from mask geometry alone, independent of any edge selector; every stack and model is smoother after preprocessing, by a median-of-stack −0.0095 to −0.0115 at low irradiance and −0.002 to −0.003 at high. Paired changes in edge alignment and shared-wall offset are released in the tables but not drawn: they depend on the automated ridge estimate, under which the low-irradiance shared-wall improvement is about 20 nm, against 250–280 nm in the human comparison in F. (E) Paired-object distributions of shared-wall absolute offset and roughness; dots and bars mark medians and interquartile ranges. Human-confirmed debris and fragments (128 cells) are excluded. Objects are paired by detection in both inputs. The within-object changes in D need finite values in both, but each distribution in E uses its own input's finite values, so a pair can enter one violin and not the other. Shape measurements exclude field-edge objects, and missed detections are outside this conditional analysis. Model-derived matching and restored-image scoring limit independence.

(F, third page) Mean absolute radial mask-to-human boundary errors for fine-tuned CPSAM and cpdino, pairing the same human-marked edges in raw and restored inputs within each model. Each line is one cell plane. (G) The same paired errors versus reference cell centroid depth and local raw membrane CNR. Depth points are cell means. CNR points use fixed bins, averaging edges within cells, cells within stacks, then equally across stacks; connecting lines are not fitted trends. Open markers, raw; filled markers, restored; CPSAM, blue; cpdino, magenta. Diamonds in F and the depth plots identify cells from the second annotation round. The comparison comprises 1,214 human-marked edges across 51 cell planes and eight stacks; the second round contributes 664 edges across 28 planes at 50–90 µm. One human-flagged fragmented cell is excluded as a whole from both models and inputs in this conditional boundary view, leaving 50 planes, with full-data scores retained in the tables. Missing or multiple mask crossings are coverage outcomes, not zero errors. Per-edge membrane CNR uses native raw-image pixels around human-marked boundaries and normals from adjacent human points; it differs from the cell-wide membrane-shell CNR in B and C. Invalid CNR bands remain in the depth plots. Grey bands mark one lateral pixel (approximately 0.162 µm); dashed lines mark the theoretical lateral PSF FWHM (0.208 µm). Subpixel disagreement is not optical resolution. The annotations are sampled native XY planes from development examples: they measure boundary placement in the regenerated masks and are neither a held-out test nor independent whole-volume instance ground truth, and they do not validate the automated ridge estimate of A to E.

Rebuild with `bfs-figures supp-figure-5`. Files: [`supp_figure_5.pdf`](supp_figure_5.pdf).

---

## Figure S6. Four-stage preprocessing overlays

<img src="preview/supp_figure_6.png" width="100%">

**Figure S6. Four-stage preprocessing overlays, related to Figure 4.**
Rows show high/low-irradiance H2B (A/B; 1,820/224 mW/cm², z=85 µm) and CAAX (C/D; 1,120/140 mW/cm², z=95 µm). Columns show raw, black-reference subtraction, axial correction and denoising. Magenta: fixed restored fine-tuned cpdino; yellow: fine-tuned CPSAM evaluated at each stage; white: coincidence. Nuclear/cell probabilities are 0/−6. Native XY/XZ/YZ sections retain matched coordinates and whole-colony XY views. Scale bars: H2B XY 20 µm, CAAX XY 40 µm, orthogonal 10 µm. Stage-specific display windows aid boundary inspection. These examples measure agreement with model-derived references.

Rebuild with `bfs-figures supp-figure-6`. Files: [`supp_figure_6.pdf`](supp_figure_6.pdf).

---

## Figure S7. Local CTC tracking comparison and published context

<img src="preview/supp_figure_7.png" width="100%">

**Figure S7. Local CTC tracking comparison and published context, related to Figure 5.**
(A, B) Per-sequence CLB scores on 18 three-dimensional and 20 two-dimensional public CTC training sequences, with identical silver-truth or marker detections and a leave-one-dataset-out BFS division veto. BFS uses a run of BFS main (1f79d49aa), validated on all 38 sequences with hash-matched division models; its settings differ from the earlier 2f8bea617 run only by the defaults main added or changed, alike for every sequence. HOCT links the same detections. Dagger marks a HOCT training dataset. (C, D) Published hidden-test CLB scores for HOCT, Trackastra and ByoTrack, shown separately by dataset; these are different movies and cannot be pooled with A and B. Missing published results are not imputed. (E) All nine metrics, averaged over defined pairs, with sample counts. CLB averages linking accuracy (LNK) and the biological score BIO(0); CT, complete tracks; TF, track fraction; BC(0), exact-frame division F1; CCA, cell-cycle accuracy; TRA, tracking accuracy; DET, detection accuracy. Bold indicates the higher mean at four-decimal precision. Ultrack's separate CTB endpoint remains in the comparison workbook and is not substituted for CLB. The accompanying audit records frame coverage, input configuration, model hashes and valid scores for every sequence.

Rebuild with `bfs-figures supp-figure-7`. Files: [`supp_figure_7.pdf`](supp_figure_7.pdf).

---

## Figure S8. Tracking runtime and memory scaling

<img src="preview/supp_figure_8.png" width="100%">

**Figure S8. Tracking runtime and memory scaling, related to Figure 5.**
**(A to I)** Three dataset rows show CE at 10 and 40 frames and TRIF at 20 frames; columns show wall time, host memory and GPU allocation. Lower axes report input Gvox/frame, upper axes calibrated objects/frame; panel headers give mean objects per frame, whereas the Results quote per-frame maxima. Filled markers identify completed runs, open markers timeout incumbents and crosses limit attempts. Only completed measurements are connected. All axes are linear; low-volume insets repeat measured points without jitter. BFS and HOCT use matched inputs; HOCT uses its SCIP fallback without a Gurobi licence. On the 40-frame CE series at 10,824 objects per frame, HOCT reached its 7,200 s solver limit and returned an incumbent solution after 9,013 s at 54.9 GiB peak host memory, where BFS took 313 s and 5.8 GiB. At 19,243 objects per frame (40 frames) and 80,910 per frame (10 frames), HOCT returned no usable solution, with 0 links. On TRIF at 14.2 Gvox per frame, HOCT exceeded the 150 GiB host-memory cap, whereas BFS completed in 1,856 s at 4.4 GiB. These limits describe HOCT with SCIP under this protocol, not HOCT with a commercial solver. Tiling tests preserve ground-truth correspondence but do not independently validate biological accuracy. Whole-movie volumes, exact object counts, fit uncertainty and resource definitions are in Table S4. The largest completed point is a measured bound, not a proven algorithmic limit.

**(J, K)** Masks-only CPU tests compare in-memory and out-of-core tracking of five-frame synthetic tiled sequences. Voxel repetition increases the volume at a fixed 2,400 to 2,464 objects per frame; axes show tracking runtime and peak process RSS. At 2.43 Gvox per frame, in-memory tracking took 237.7 s and 22.58 GiB peak RSS; out-of-core tracking took 39.3 s and 1.94 GiB. Out-of-core peak RSS stayed at or below 2.52 GiB up to 46.0 Gvox per frame. **(L)** Two three-frame synthetic demonstrations: on four CPU threads, 155.3 Gvox and up to 155,648 objects per frame, tracked in 1,757 s at 3.77 GiB peak RSS; with GPU linking and a 16 GiB slab budget, 1,001.1 Gvox (one teravoxel) and up to 1,003,200 objects per frame, tracked in 14,424 s at 43.37 GiB peak RSS and 1.9 GiB of device memory, yielding 1,016,400 track identifiers. Both runs average 308 tracks and 8 parent links per tile, the same as the tile tracked alone; CTC export took a further 1,434 and 8,135 s. These are completed measurements, not algorithmic ceilings. The CPU tests are not runtime comparisons with the image-aware GPU tests in A to I.

**(M to O)** GPU tracking of synthetic ten-frame series with nominally 50,000 to 1,000,000 nuclei per frame (53,656 to 1,064,500 generated, panel P; radius 3.5 µm; 0.70–0.79% of nuclei divide per frame in each series, of 4.5% attempted, because the generator cancels divisions whose daughters would overlap a neighbour) on one GPU under a 90% allocator cap: wall time per frame, peak host memory and whole-device GPU memory against objects per frame. Power-law exponents fit wall time and host memory across five completed BFS points; panel O shows whole-device GPU memory without a fitted exponent. The open marker is a control of 125,000 nuclei of twice the radius in the same 4.27 Gvox volume as the 1,000,000 point. The cross marks HOCT at 50,000 objects per frame, which exceeded the cap and, in a validation run without it, the 47.8 GiB device. **(P)** Exact CTC scores (TRA, LNK, BIO(0), OP_CLB(0)) of every completed point against the generator's ground truth. Synthetic series test capacity under known lineages, not biological accuracy.

Rebuild with `bfs-figures supp-figure-8`. Files: [`supp_figure_8.pdf`](supp_figure_8.pdf).

---

## Figure S9. Segmentation runtime and memory scaling

<img src="preview/supp_figure_9.png" width="100%">

**Figure S9. Segmentation runtime and memory scaling, related to Figures 2 and 3.**
Rows show nuclear segmentation at 2× downsampling, full-resolution nuclei, and two-compartment segmentation; columns show wall time, host memory and whole-device GPU memory. Input Gvox precedes cropping/downsampling; processed Cellpose voxels are recorded separately. C0 is the baseline Cellpose implementation; OOC is the final out-of-core implementation, with intermediates mapped to disk. Intermediate development variants are retained in the source tables but omitted from this before/after comparison. Windows and WSL series remain separate, with superseded/contaminated attempts excluded. Filled markers are completed runs; crosses are limit attempts. The largest retained Windows run processes 353.522 input Gvox and saves 103,044 nuclei in a losslessly compressed full-resolution mask. The star is one out-of-core run on a single NVIDIA H200 GPU (Beaker) that processes 1,060.567 input Gvox (1.06 teravoxels) and saves 300,945 nuclei in a losslessly compressed full-resolution mask. That run had ROI detection off. The H200 point is outside workstation scaling fits and documents capacity rather than matched accuracy. Small-control mask exactness and large-run completion are distinct findings. Linear axes and repeated low-volume insets preserve the measured ranges; no larger volume is extrapolated into an observation.

Rebuild with `bfs-figures supp-figure-9`. Files: [`supp_figure_9.pdf`](supp_figure_9.pdf).

---
