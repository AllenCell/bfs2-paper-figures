# Supplement 5: completed human membrane validation

**Decision: needs revision. Do not promote the current offset rule or the tested replacement into Supplement 5.**

The 24-site annotation audit and fixed-XY diagnostic are complete. Validation of a replacement
whole-volume 3D metric is **not** complete. No numbered figure, manuscript claim, source image,
segmentation mask or human annotation was changed. No inference was run.

## What Derek annotated and what his notes mean

- All 24 sites have verdicts: **17 located, six ambiguous, one no visible boundary**.
- Calibration: 13 located + two ambiguous + one invisible, across 16 sites.
- Held-out: four located + four ambiguous, across eight sites in separate stacks.
- The new written note is at **MB11, high S13, ref 110**: “pick a different boundary location
  this is literally the worst place compared to the other edges”. Its verdict is ambiguous,
  without a point. It remains an abstention control, not an accuracy label. Moving it to an
  easier interface after inspecting the test set would invalidate the held-out comparison.
- The previous five notes are preserved in `ORIGINAL_SHARED_BOUNDARIES.csv`. MB01/03/05 now
  have relocated controls, while their original incorrect interfaces remain separate error
  examples. MB06 and MB08 remain documented replacements, not retrospective corrections of
  the original verdicts.
- Located points have maximum off-guide displacement **0.041752 µm**, below one lateral pixel.
  Every finite point agrees with its saved source-volume and physical coordinates, including
  anisotropy and crop origin. All located points are on the requested XY plane.
- Confidence was left blank on one located site, MB05R; it is included because the verdict is
  located. The other blank confidence belongs to the invisible site. No thresholds were tuned
  to confidence. Outline-exposure flags are blank on all 24 rows; that is a logging observation,
  **not proof of blinding**, because prior figures and mask-based guides were already available.

The full CSV is frozen byte-for-byte here. The working F: sheet was only read, never overwritten.

## Test design and frozen choice

The plan was written before numerical error analysis. All methods use the same fixed XY guide,
physical coordinates and saved masks. One human anatomical point is shared across raw/restored
inputs and both models. Four model/input results at one point are **not four independent human
annotations**.

1. Replay the nearest significant ridge peak rule on each mask's local ±1.5 µm window.
2. Compare its strongest-peak counterpart within the same window.
3. Test a dominant ridge peak on the common ±4 µm guide.
4. Test a dominant restored-intensity peak on that common guide, with one lateral-pixel Gaussian
   smoothing (0.1625 µm). The two common-guide methods require local prominence ≥25% of the
   profile range and strongest prominence >2× the second peak; otherwise they abstain.

The candidate selected from calibration alone was **dominant intensity on the shared guide**.
Its code, calibration table and plan hashes were frozen before held-out error inspection.
No parameters were retuned after that inspection. The other held-out selectors are descriptive
comparisons, not a second opportunity to choose a winner.

Predeclared pilot gates: ≥75% output coverage on located sites; ≥80% of located sites with all
returned estimates within 0.5 µm; no returned error >1 µm; and ≤25% output on ambiguous/invisible
sites. These are engineering screening criteria, not an established biological tolerance.
Passing a tiny test would still not establish population accuracy.

## Results against the human points

Errors below measure **membrane localization**, not mask quality. We first average the four
available model/input localization errors within a site, then summarize sites. Missing outputs
remain missing and appear in coverage. Shared-guide methods have a single estimate reused across
models, so that duplication does not increase the sample size.

| Set and method | Located sites | Mean error (µm) | Median error (µm) | Largest error (µm) | Located output coverage | Output on unresolved sites |
|---|---:|---:|---:|---:|---:|---:|
| Calibration: current nearest ridge | 13 | 0.169 | 0.098 | 1.365 | 92.3% | 91.7% |
| Calibration: frozen intensity candidate | 13 | 0.110 | 0.052 | 0.438 | 100% | 66.7% |
| Held-out: current nearest ridge | 4 | 0.296 | 0.063 | 1.027 | 93.8% | 25% |
| Held-out: frozen intensity candidate | 4 | 0.209 | 0.079 | 0.677 | 100% | 25% |

Coverage percentages for mask-dependent rules are site-weighted fractions of the four
model/input outputs, not counts of independent labels. For example 91.7% is 11 of 12
model/input outputs over three unresolved calibration sites. The candidate returned a location
at two of those three sites. Full results for all four rules are in `candidate_gate_results.csv`.
**None meets every pilot gate on calibration and held-out data.**

Both current and candidate methods localize **three of four** clearly located held-out sites
within 0.5 µm. At **MB19, low S12, ref 426**, the annotated interface lies on a broad, spatially
complex signal band: the nearest ridge is **1.027 µm** from the human point and the intensity
candidate is **0.677 µm** away. This is a mismatch needing spatial context or adjudication, not
permission to move the human point to the brightest voxel. The candidate also returns a location
at ambiguous MB21; the nearest rule returns one at ambiguous MB13. The human ambiguity label
means the location is uncertified, not proof that an automatic estimate is anatomically false.

![Mean and worst error, coverage and unresolved-site calls](validation_summary.png)

[All 24 sites, raw/restored images and profiles](annotated_profiles.pdf).
Each point is shown on a single XY plane. Human provisional points at ambiguous sites are
visible for interpretation but are excluded from accuracy calculations. Intensity contrast is
independently scaled for display only. Profiles show normalized signals, not a CNR comparison.

## Why the original incorrect edges must be retained

These are targeted error controls, outside the frozen 24-site holdout reduction. Distances below
refer to the restored CPSAM mask and the original human point on the fixed guide.

| Original site | Human-to-mask distance (µm) | Nearest-rule reported distance (µm) | Failure |
|---|---:|---:|---|
| MB01, high S00, ref 68 | 1.958 | No accepted peak | True interface is outside ±1.5 µm search; this must not become a zero or disappear from coverage |
| MB03, high S00, ref 105 | 2.566 | 0.200 | Nearer wrong feature yields an artificially small distance |
| MB05, high S00, ref 198 | 0.735 | 0.148 | Nearby ripple underestimates distance; signed direction also disagrees |

![Original error controls and human points](original_error_examples.png)

The three relocated interfaces do not erase these errors. Shared failure across models is not
evidence of a correct boundary. The first error is recovered near the human point with the
wider shared-guide search, but simply enlarging every search would also admit neighboring
membranes. A wider search alone is not a validated repair.

## Does this demonstrate preprocessing improves boundary placement?

This targeted sample does **not** establish a consistent population-wide boundary improvement.
Direct human-to-mask distances are available independently of automatic peak selection.
Compare only sites with a mask crossing in both conditions; absence of a selected mask crossing
within the guide is not assigned zero error and is not automatically a whole-cell detection miss.

| Irradiance / model | Paired sites | Improved after preprocessing | Worse | Unchanged | Raw median absolute error (µm) | Restored median absolute error (µm) |
|---|---:|---:|---:|---:|---:|---:|
| High / CPSAM | 9 | 3 | 0 | 6 | 0.406 | 0.347 |
| High / cpdino | 8 | 3 | 1 | 4 | 0.553 | 0.391 |
| Low / CPSAM | 7 | 2 | 2 | 3 | 0.348 | 0.550 |
| Low / cpdino | 7 | 1 | 3 | 3 | 0.348 | 0.426 |

The **median paired change is zero in all four groups**. A difference between the two marginal
medians is not the median paired change. These sites include intentionally moved correct-edge
controls, selected failures and model-based eligibility; this is not an unbiased test of overall
preprocessing efficacy. It does not negate gains in detection or recall measured elsewhere.

Four model/site combinations lack a selected-mask exit in the guide: raw CPSAM, raw cpdino and
restored cpdino at MB08R, plus restored cpdino at MB15. They are retained in the coverage table.

All **three deepest low-irradiance sites** are ambiguous/invisible. There is no accepted human
boundary in that stratum, so this sample cannot validate improved boundary accuracy at the
highest depths. The earlier depth/CNR trend must stay on hold. Confidently scoring only the
remaining easier sites would further change the population.

## Required next repair before Supplement 5

1. Use one common anatomical interface for comparisons, not a separately selected feature for
   each mask. Record both signed under/overextension and absolute displacement.
2. Detect unresolved interfaces using spatial membrane continuity, competing junctions and
   uncertainty across neighboring planes. Local peak dominance alone did not suffice here.
3. Treat interfaces outside the search window and absent mask crossings as explicit failures
   or censored observations; report them with the scored fraction by depth and irradiance.
4. Develop the repair using the now-inspected sites. The eight held-out sites are consumed as
   a test set; if their failures guide another repair, a new independent test set is required.
5. Validate transfer from fixed XY guides to full 3D surface normals and whole-volume filtering
   before recomputing published aggregate curves from existing masks. No new inference is needed.

The human points can support a small explicitly labeled reviewed-interface comparison now, but
must not be used to relabel the current automatic metric as validated.

## Scope and verification

Totals below are scoped inventory counts, not a completeness claim for all original S5 data.

| Presentation quality | Observed defects | Assessment |
|---|---|---|
| Required evidence outputs | 0 / 3 | Annotation inventory, numerical validation and image/profile review all delivered |
| Interpretation | 0 / 3 | Separate localization error, mask error and unresolved coverage; no accuracy-gain claim |
| Rendered review surfaces | 0 / 3 | Summary, original-error sheet and held-out failure page visually checked; remaining pages generated by same path, not individually certified |

| Analytical correctness and robustness | Observed defects | Assessment |
|---|---|---|
| Annotation coordinate records | 0 / 24 | Finite coordinates checked; ambiguous and invisible outcomes retained |
| Source snapshots | 0 / 2 | Human CSV and manifest checksums match the read-only working sources |
| Automatic selectors | 4 / 4 | Every tested selector fails at least one predeclared gate; no promotion |
| Independent aggregate checks | 0 / 2 | Calibration and held-out numerical reductions agree with a separate implementation |
| Depth-accuracy conclusion | 1 / 1 | Unsupported: unresolved deepest low-irradiance stratum and demonstrated selector failures |
| Cross-format results | 0 / 3 | CSVs, review text and review figures derive from the same frozen measurements |

This is a **local CPU ROI diagnostic**, not exact replay of production GPU whole-volume scores.
Meijering scale normalization and background MAD depend on ROI support; 61/96 local model/site
noise estimates are zero. That count is not an estimate of the full-volume failure frequency.
The guides are fixed XY lines, not each mask's 3D surface normal. Human clicks identify apparent
optical membrane bands, not sub-resolution biological ground truth. Pixel interpolation and
three-decimal reporting do not imply nanometre-level annotation accuracy. The point sample does
not validate axial offsets, roughness, surface-to-volume metrics or all models in S5.

## Reproduce

Source crops remain in `F:\BFS_membrane_boundary_review_20261023`; original inputs are read-only.
The completed human CSV, manifest, frozen plan, selection and measured profiles are versioned.
Only recomputable large ridge caches are excluded from Git. Use the repository's image extras.

```bash
uv sync --extra images
uv run python scripts/validate_membrane_annotations.py profiles --partition calibration
uv run python scripts/validate_membrane_annotations.py summarize --partition calibration
uv run python scripts/validate_membrane_annotations.py profiles --partition holdout
uv run python scripts/validate_membrane_annotations.py summarize --partition holdout
uv run python scripts/validate_membrane_annotations.py profiles --partition calibration \
  --output reviews/s5-membrane-validation-2026-10-23/original_failure_controls
uv run python scripts/summarize_membrane_validation.py
uv run python scripts/render_membrane_validation.py
```

The existing frozen selection cannot silently change on rerun. This is a record of an already
completed test, not a fresh independent holdout each time the scripts run.
