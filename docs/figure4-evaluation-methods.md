# Figure 4 evaluation methods

## Experimental design and inference

The benchmark comprises 800 cases: two compartments, two irradiances, 25 scenes
per compartment and irradiance, two fine-tuned models, and four cumulative
preprocessing stages. CPSAM and cpdino checkpoints trained on restored inputs
are held fixed across raw, black-reference-subtracted, additionally
z-attenuation-corrected, and additionally denoised inputs. The comparisons use
the same 25 scenes at every stage; neither scenes nor reference labels are
removed to improve scores.

Inference uses TensorRT, anisotropy 3.09 and 2× downsampling. Nuclear inference
uses cell-probability threshold 0, Z/XY flow smoothing 2/0 and no cell-guided
nuclear harmonization. Cell inference uses composite CAAX and H2B inputs at
the same preprocessing stage, threshold −6 and Z/XY flow smoothing 2/0.
Cells-by-nuclei harmonization expands cell boundaries to cover protruding
nuclei. The guiding fine-tuned cpdino nuclear model uses threshold −3 and
Z-flow smoothing 1, as in the completed Figure 3 benchmark. Unmatched cell
labels are retained and experimental fragment merging is disabled. Masks
are stored losslessly.

H2B irradiances are 1,820 and 224 mW/cm² at 640 nm (November 2025 and May 2026);
CAAX irradiances are 1,120 and 140 mW/cm² at 488 nm (two November 2025
acquisitions). Thus the low-irradiance nuclear and cell cohorts are different
acquisitions. Physical depths and volumes use each scene's recorded voxel
spacing. Checkpoints, source settings and input corrections are recorded in
the [run audit](figure4-ablation-run-2026-09-23.md) and
[inference receipts](../data/figure4_ablation_2026-09-23/inference_receipts.json).

## References, eligibility and scoring

Each scene's completed restored fine-tuned cpdino prediction is the fixed
reference for all stages and both models. This is model agreement, not
independent human-validated segmentation accuracy. Restored cpdino is a
self-comparison except where a corrected prediction is compared with the
unchanged original reference, as described below.

Both reference and prediction masks are filtered in full 3D: retained objects
have at least 2,000 native-resolution voxels and do not intersect the excluded
eight-pixel XY image-edge margin. AP at each IoU threshold uses one-to-one
instance assignment:

$$AP=\frac{TP}{TP+FP+FN}.$$

Each scene is the unit of the AP summary; curves show scene means and SEM
across 25 scenes. The contextual 0.743 inter-annotator AP@0.5 comes from a
separate 2D dataset and is not a matched human benchmark for these volumes.

For a retained reference object, best-overlap IoU is the maximum IoU with any
eligible prediction. Panel E counts references with best-overlap IoU below
0.5, including zero overlaps. This per-reference rule differs from AP's
one-to-one assignment. Panel F averages the full volume of the best-overlap
predicted object divided by reference-object volume, expressed as a percentage,
only for references with best-overlap IoU at least 0.5. Ratios above 100% are
valid and do not denote recovered reference-voxel fractions. Undetected
references are included in E but excluded from F. Depth is the reference
z-centroid; bins are 10 µm and require at least 30 eligible references for E
or 30 detected references for F. These denominators must remain distinct.

## Fixed references and crop control

Automatic z ROI selection for high-irradiance CAAX F3-H-S10 after black-reference
subtraction and z-attenuation correction selected 77–152.5 µm. All 170 retained
reference centroids lay at 9.09–68.44 µm. The crop excluded 99.9927% of reference
foreground and yielded empty predictions for both models. Geometry, rather
than an AP target, determined the correction.

Full-field evaluation was registered for both models at all four stages.
All eight corrected predictions were scored against the unchanged original
reference; the other 792 cases are unchanged. Original masks and superseded
scores remain archived. See the
[correction receipts](../data/figure4_ablation_2026-09-23/crop_corrections.json),
[mask inventory](../data/figure4_ablation_2026-09-23/mask_manifest.csv) and
[complete scores](../data/figure4_ablation_2026-09-23/stack_scores.csv).

## Image selection and display

Main-page examples are low-irradiance H2B F2-L-S21 at z=85 µm and CAAX
F3-L-S00 at z=95 µm. The enlarged companion adds F2-H-S24 and F3-H-S00 at
the same depths. These scenes and coordinates were carried forward from
Figures 2 and 3 without ranking their stage-specific scores.

All stages use their own image and CPSAM prediction against the fixed restored
cpdino reference, sharing physical coordinates, crop bounds and scale.
Eligibility is applied to full 3D labels before slicing. Native XY, XZ and
YZ sections are used without slab projection. Label interfaces are continuous
vector paths on pixel edges; mask geometry is not smoothed or modified.
Magenta denotes reference, yellow prediction, white coincident contours and
cyan section locations.

Display windows are the pooled shallow/deep XY-plane 1st/99.5th percentiles
for H2B and 1st/99.7th for CAAX, calculated separately for each stage and
shared with its orthogonal views. They support boundary inspection, not
quantification of intensity gain. XY scale bars are 20 µm for H2B and
40 µm for CAAX; orthogonal bars are 10 µm.
[Image metadata](../data/figure4_overlays/metadata.json) records coordinates,
limits, eligible labels and image/mask SHA256 identities.

## Separate classifier analysis and audit

The classifier-audit companion uses historical shared masks and the same
restored-trained random forest across stages. Exact mitotic-phase agreement
is distinguished from binary mitotic retention. These calls were not
regenerated on the new stage-specific masks and do not estimate end-to-end
accuracy or a numerical lower bound on it. Figure S3 separately examines
depth/radial attenuation.

The [archived detailed captions](figure45-caption-detail-archive-2026-10-12.md)
preserve the earlier explanatory record. The active concise caption is
generated from the Figure 4 workflow docstring into figures/LEGENDS.md.
