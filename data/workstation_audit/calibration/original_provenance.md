# Data provenance for the CNR / segmentability figure

Every number and every pixel in `cnr_segmentability.pdf`, traced back to the acquisition
that produced it and the script that transformed it. Read `README.md` first for what the
figure argues; this file answers "where did that come from, and how would I redo it".

Paths are written as the workstation sees them (`F:\...`). Under WSL the same volume is
`/mnt/f`; `extract_from_vast.py` resolves this per-OS, everything else is a literal here.

---

## 1. The acquisitions

One plate, one session, one microscope. **Barcode 3500008161, imaged 2025-11-18 on
Nikon1** (spinning-disk confocal, 40× water-immersion, 0.1625 µm/px, 0.5 µm z-step),
live epithelial spheroids expressing CAAX-mGreenLantern (488 nm, C0, plasma membrane)
and H2B-miRFP670nano3 (640 nm, C1, nuclei). Four acquisitions differing **only** in the
488 nm setting; 640 nm held at 40.6% throughout; 25 scenes each.

| Figure label | Setting in the acquisition's own name | Irradiance | Project root on `F:` |
| --- | --- | --- | --- |
| 3.15% | `3.15` | 140 mW/cm² | `Project_3.13_single tp_3.15%_488_40.7%_640` |
| 6.3% | `6.307` | 280 mW/cm² | `Project_3.13_single tp_6.3%_488_40.7%_640` |
| 12.6% | `12.61` | 559 mW/cm² | `Project_3.13_single tp_12.6%_488_40.7%_640` |
| 25.2% | `25.23` | 1118 mW/cm² | `Project_3.13_single tp_25%_488_40.6%_640` |

The figure rounds the settings; the acquisitions say 3.15 / 6.307 / 12.61 / 25.23, so the
true dose span is **8.01×**, not exactly 8. That is inside the power meter's own 10% and
nothing turns on it, but the exact values are here rather than only the rounded ones.

The originals are FMS files on the Allen network, not on `F:` — the `F:` projects are BFS
outputs derived from them. From each project's `paths_csv/file_list_*.csv`:

```
\\allen\programs\allencell\data\proj0\886\6e2\b76\915\116\2eb\d4f\b9c\1e4\967\0f\3500008161_20251118_Nikon1_3.15_40.6.nd2
\\allen\programs\allencell\data\proj0\143\adf\637\171\5db\3f9\c49\3b7\5ba\350\23\3500008161_20251118_Nikon1_6.307_40.6.nd2
\\allen\programs\allencell\data\proj0\090\05f\95b\91c\17e\24b\f49\ecd\5d8\91c\d6\3500008161_20251118_Nikon1_12.61_40.6.nd2
\\allen\programs\allencell\data\proj0\643\9cb\7ac\168\b52\9f8\64e\c91\a26\bb3\f9\3500008161_20251118_Nikon1_25.23_40.6.nd2
```

Black references: `br_20251119_Nikon1.nd2` for the first three, `br_20251118_Nikon1.nd2`
for the 25.23 arm.

**`F:\CAAX_FineTuning` is the 25.23% acquisition again** — same ND2, reached over S3
rather than the share — set up as the fine-tuning and evaluation project. Where this
document says "the high-power arm", both roots are the same imaging.

**The four arms are different specimens.** Same plate, different wells: the 3.15% arm is
well **F10** and the 25.23% arm is well **B10**, at different stage positions. The
comparison across irradiance therefore carries specimen-to-specimen variation. This is
stated in the legend and the caveats and must not be dropped.

---

## 2. Panel by panel

### Panel A — the two fields

| | |
| --- | --- |
| Drawn by | `make_figure.py` → `panel_a()` |
| Reads | `panel_a_irradiance.npz` (committed here) |
| Written by | `extract_from_vast.py panel-a` |
| Low source | `F:\Project_3.13_single tp_3.15%_488_40.7%_640\preprocessed\Raw_Crop\3500008161_20251118_Nikon1_3.15_40.6_S0\3500008161_20251118_Nikon1_3.15_40.6_S0_C0_T0001.tif` |
| High source | `F:\CAAX_FineTuning\preprocessed\Raw_Crop\3500008161_20251118_Nikon1_25.23_40.6_S0\3500008161_20251118_Nikon1_25.23_40.6_S0_C0_T0001.tif` |

Scene 0 of each arm, **raw** (no black-reference, attenuation or denoising), plane 70 of
305 — 35 µm at the 0.5 µm z-step read from each project's own `processing_parameters.csv`
— centre-cropped to 620 × 620 px, then both normalised on **one shared display range**
(1st–99.7th percentile of the two planes pooled: 94–679 counts). A per-panel stretch
would erase the very thing the panel shows. Scale bar 20 µm from `voxel_xy_um`
(0.1625 low / 0.161888 high; the bar uses the low arm's, a 0.4% difference that is under
half a pixel over the bar).

### Panel B — median CNR against depth

| | |
| --- | --- |
| Drawn by | `make_figure.py` → `panel_b()` |
| Reads | `bfs-paper-figures/data/cnr/cnr_binned.csv`, filtered to `channel == "C0"`, `stage_label == "Black Ref"`, `n >= 30` |
| Reduced by | `bfs-paper-figures/src/bfs_figures/workflows/production/reduce_cnr_master.py` |
| From | `F:\bfs_figure3\cnr_output_v3\cnr_master.csv` — 239,688 rows, 100 scenes, 4 powers × 3 stages × 2 channels |
| Produced by | `F:\bfs_figure3\batch_cnr_extract_v3.py --power-dirs <the four roots in §1> --power-labels 25.2% 12.6% 6.3% 3.15% --power-values 25.2 12.6 6.3 3.15 --output-dir cnr_output_v3 --pixel-size-z 0.5` |
| Manifest | `bfs-paper-figures/src/bfs_figures/manifests/cnr_master.yaml` |

CNR per object is `(signal_mean − bg_mean) / bg_std` measured at the object's centroid
plane; background is every voxel outside both the cell and nuclei masks in that plane.
C0 takes its signal from an edge-based mean (a membrane marker has no bright interior).
`cnr_master.csv` is 55 MB and is not committed anywhere; `cnr_binned.csv` is its exact
per-(channel, power, stage, 5 µm depth bin) summary and drives the panel with no loss.

### Panels C and D — accuracy against global and local CNR

| | |
| --- | --- |
| Drawn by | `make_figure.py` → `panel_cd()`, filtered to `power == "high"`, `condition == "raw"` |
| Reads | `bfs-paper-figures/data/caax/intrinsic_cnr_accuracy_depth_matched.csv` (C) and `local_cnr_accuracy_depth_matched.csv` (D) |
| Produced by | `scripts/eval_models.py` **in this repo** (not in bfs-paper-figures, despite how the manifest writes the command) — full argument line in the manifest |
| Output root | `F:\CAAX_FineTuning\training\training\CAAX_figures_cpdinoGT` — holds both CSVs, and a `.png` of each, as originally rendered |
| Image data | `F:\CAAX_FineTuning\preprocessed\{Raw_Crop,BROffsetCorrected_AttenuationCorrected_Denoised_Crop}` (high) and the same two under `F:\Project_3.13_single tp_3.15%_488_40.7%_640` (low) |
| Reference masks | `F:\CAAX_FineTuning\training\training\CAAX_gt_cpdino_{high,low}` |
| Per-object tables | `F:\CAAX_FineTuning\training\training\CAAX_eval_cpdinoGT_{high,low}` |
| Manifest | `bfs-paper-figures/src/bfs_figures/manifests/caax_eval.yaml` |

Three fine-tuned Cellpose backbones (`cpsam`, `cpsam_v2`, `cpdino-vitb`) each score every
object, so the `n` column counts each object three times; the figure divides by three
when it reports object counts. The reference standard is a fourth, fine-tuned cpdino
model and is **excluded** from the scored models — scoring a model against itself measures
nothing. Bins were floored upstream at `--eval-min-bin-n 30` per model; `make_figure.py`
applies no second threshold, deliberately, so the code and the legend describe one rule.

### The irradiance labels on A and B

| | |
| --- | --- |
| Held as literals in | `make_figure.py` → `POWER_MW` |
| Regenerated by | `power_calibration/fit_power_calibration.py` |
| Reads | `power_calibration/Nikon1_ArgoPower_SLPM115_20250923.csv` (committed here) |
| Copied from | `F:\single_tp_3500008568_20260501_25_5\Training\H2B_3D_compare_models_200_epoch_eval_preview8_corrected\powermeasurements\Nikon1_Argo_Power_10X_SLPM_115_20250923_2025_09_23 at 13_30_48.csv` |
| Also on `F:` | `F:\irradiance\files\` — the derived conversion table and the fitting/GUI code that produced it |

An Argolight SLPM-115 power meter at the sample plane, 0–100% in steps of 10 for
405 / 488 / 561 / 640 nm, measured **2025-09-23** — about eight weeks *before* the
imaging (2025-11-18), with no re-measurement in between, which is the honest statement of
it. Fitted through the origin over 0–50%, the linear
range: 488 nm `P = 0.0898 x` mW (R² = 0.9994), 640 nm `P = 0.0908 x` mW (R² = 0.9992),
six points each. Irradiance is `E = P / 0.2025 mm²`.

The fit reproduces the BFS poster's power table to the last digit including its ±, which
is how we know the poster and this figure are labelled from one measurement rather than
two. Its three known weaknesses are in `README.md` under *Open items* and in the
manuscript caveats: 3.15% and 6.3% are extrapolated below the lowest setting the meter
sampled, and the meter's own per-reading uncertainty is 10%.

The area is **not** one of them. `A = 0.2025 mm²` (450 × 450 µm) is the illuminated field
at the sample plane, confirmed by DT on 2026-09-09 for these 40× acquisitions. It is a
separate quantity from anything in this export — a power meter measures $P$, not $A$ —
and note that the export's filename carries a `10X` label, which describes the file, not
the field used here.

### The background-against-depth numbers

| | |
| --- | --- |
| Run by | `extract_from_vast.py background` |
| Reads | `F:\bfs_figure3\cnr_output_v3\cnr_master.csv` (the same table panel B reduces) and the per-object eval tables below |
| Outputs | `background_sd_by_depth.csv`, `cnr_by_depth_band.csv` (both committed here) |

Median `bg_std` per (channel, 488 nm setting, 5 µm depth bin), bins of at least 30
objects, black-reference-corrected stage — **camera counts on a 16-bit detector**, which
is the unit the manuscript text had been missing. Plus median global and local CNR per
the figure's four depth bands, which is what the "varies Nx across depth" sentence has to
be computed from. Neither number feeds the figure; both appear in the deep-dive box.

### The local-versus-global head-to-head

| | |
| --- | --- |
| Run by | `extract_from_vast.py headtohead` |
| Reads | `F:\CAAX_FineTuning\training\training\CAAX_eval_cpdinoGT_{high,low}\{raw,preprocessed}\model_{cpdino-vitb,cpsam,cpsam_v2}\volumetric_object_eval.csv` |
| Output | `cnr_headtohead.csv` (committed here) |

Twelve tables, one per (power, condition, model). Every object carries `cnr`,
`intrinsic_cnr` and `local_cnr` at once, which is why this needs the per-object rows and
cannot be answered from the binned summaries. It does not feed the figure; it decides how
strongly the local-CNR claim may be worded, and the answer was "keep the weaker wording".

---

## 3. Redoing it

Nothing below needs the acquisition drive. `panel_a_irradiance.npz`,
`power_calibration/` and `cnr_headtohead.csv` are committed precisely so this holds.

```bash
git clone https://github.com/derekthirstrup/bfs-paper-figures
python docs/quarep_irradiance/make_figure.py --repo <that clone> --out docs/quarep_irradiance
python docs/quarep_irradiance/power_calibration/fit_power_calibration.py
```

The build prints the statistics the legend quotes, denominators included — currently
`global: coverage(4 bands) = 0.000, shallowest/deepest shared bins = 0 of 18, objects = 8634`
and `local: coverage(4 bands) = 0.683, shallowest/deepest shared bins = 5 of 14, objects = 8703`.
If those move, the legend and `TEXT_FOR_MANUSCRIPT.md` move with them.

To redo the parts that do need `F:` (only if the source data changes):

```bash
python docs/quarep_irradiance/extract_from_vast.py panel-a    --out docs/quarep_irradiance
python docs/quarep_irradiance/extract_from_vast.py headtohead --out docs/quarep_irradiance
python docs/quarep_irradiance/extract_from_vast.py background --out docs/quarep_irradiance
```

`background` reports the 5–10 µm and 90–95 µm bins by their fixed centres rather than
"the shallowest bin present" and "whichever is nearest 95 µm" — those follow the data,
so a thinner dataset would move them and the printed number would quietly stop describing
the depths the manuscript names. It says a bin is short of objects instead of substituting
one.

## 4. Two other documents on `F:` that are NOT this figure

Easy to reach for by mistake, so: neither describes `cnr_segmentability.pdf`.

* `F:\CAAX_FineTuning\training\training\CAAX_figures_cpdinoGT\BFS2_figure_legends_and_findings.docx`
  — legends, metric definitions and findings for the **BFS2 preprocessing-evaluation**
  figures (the Nature Methods manuscript). It shares the underlying evaluation with
  panels C and D, which is exactly why it is confusable.
* `F:\irradiance\Irradiance-guidelines_UPDATED_05-2026.docx` — the QUAREP-LiMi draft
  this contribution slots **into**, not a description of it.

The legend for this figure is section **C** of `TEXT_FOR_MANUSCRIPT.md`, beside it.

## 5. What is NOT established here

* The **5% 640 nm poster arm** is an 8-stack preview (1,107 nuclei) flagged PRELIMINARY
  upstream, and two other sources quote numbers for it that match no CSV on disk. It is
  not used in this figure; do not quote those numbers.
