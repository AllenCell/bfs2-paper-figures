# Completed perimeter review: frozen metric validation

**Result: FAILED. The original full-mask Supplement 5 has not been regenerated.**
This is a diagnostic report, not a replacement population figure or a new
raw-versus-restored effect estimate. No segmentation inference was rerun.

[Validation report with six native image examples](report/boundary_metric_validation_round2.pdf)
· [Summary image](report/validation_summary.png)
· [All measurements](results/all_measurements.csv)
· [Exact pass/fail checks](results/gates.json)

## What was reviewed

The new CSV contains **664 located boundary marks on 28 cells**, from eight
stacks. Four complete cells and eight individual guides remain `unreviewed`
(104 guides); no missing point was converted into a negative or a zero error.
The four unmarked cells are low-irradiance S08 and S12 at 60–70 and 80–90 µm.
The new CSV's notes column is empty. This is the only active annotation CSV in
`F:\BFS_membrane_perimeter_round2_20261023`; its exact bytes are preserved here.

`note_audit.json` records the two nonblank notes in the earlier active reviews:

- **MB15, H-S07 reference 336, “mask fragmented”:** retained in locator validation.
  Its prior native mask audit identified a real split. It has not been removed
  from the validation population to improve the result.
- **MB11, H-S13 reference 110, request for a different edge:** its saved status is
  ambiguous and the locator withheld it. It remains an unresolved reviewed
  site, not a located boundary. The later perimeter review supplies other edges.

All **1,371 active guides / 1,234 located boundaries** were evaluated or reused
from fingerprint-matching results: 550 earlier perimeter marks, 17 earlier
single-edge marks, three original failure controls, and 664 new marks.
Superseded annotation versions remain archived and are not double-counted as
independent current truth. Rays within a cell are correlated observations.

## Frozen candidate and reserved stacks

`frozen_candidate.json` records context08 code hashes, parameters, original gates,
and new source fingerprints at **2026-10-23 22:29:33 UTC**, before opening new
annotation contents or errors. Context09 was a previously failed experiment and
was not promoted. The current locator was not tuned during this check.

H-S17 and L-S18 were previously reserved stacks: 190 marked edges on eight cells.
They were evaluated separately from the 474 new development marks. Future
refinement must treat these now-inspected cases as development evidence, not
claim them again as an untouched holdout. Coordinates, physical units and crop
checksums were verified. Anisotropic Z spacing was not substituted for XY spacing.

| Review set | Irradiance | Accepted / marked | Median accepted error (µm) | Within 2 pixels | Errors >1 µm |
|---|---|---:|---:|---:|---:|
| Earlier perimeter | High | 58/287 (20.2%) | 0.069 | 96.6% | 0 |
| Earlier perimeter | Low | 62/263 (23.6%) | 0.099 | 85.5% | 1 |
| New development | High | 63/286 (22.0%) | 0.111 | 81.0% | 2 |
| New development | Low | 19/188 (10.1%) | 0.651 | 31.6% | 4 |
| Reserved stacks | High | 13/94 (13.8%) | 0.094 | 69.2% | 0 |
| Reserved stacks | Low | 17/96 (17.7%) | 0.117 | 70.6% | 2 |

Across the new set, **112/664 (16.9%)** were accepted. **78/112 (69.6%)** were
within two native pixels, and eight accepted errors exceeded 1 µm; the maximum
was **2.318 µm**. The reserved stacks alone returned 30/190 (15.8%), with two
errors above 1 µm. The previous single-edge regression checks were retained:
five of 17 returned, maximum error 0.108 µm; all three original failure controls
were withheld. There are nine accepted errors above 1 µm across all active sets.

The prespecified gates require median error ≤1 pixel, ≥90% of accepted errors
within two pixels, no accepted errors above 1 µm, ≥70% coverage per irradiance,
≥50% coverage in each irradiance/depth band, and no accepted invisible site.
The prior set, new development set and new reserved set all fail. A good median
among the few accepted edges cannot override failures or missing coverage.

## What the examples reveal

`failure_context_audit.csv` records all eight new large errors. Every one has
spatially coherent intensity and ridge candidates displaced from the human wall.
The four context checks can agree on a different local feature. The criterion
is agreement of each secondary candidate with the primary intensity candidate;
it is not a pairwise bound among every context. Consensus is not wall identity.

Of the 552 withheld new marked edges, 404 were rejected for competing spatial
membranes and 148 for lack of consensus. Only three human marks lie outside the
±4 µm search corridor, so the finite corridor alone cannot explain poor coverage.
No low-irradiance boundary at 80–90 µm was accepted (0/48 marked edges).
Selective acceptance could therefore make a depth/CNR curve look artificially
good. This does not establish that preprocessing worsens boundaries.

All accepted marks lie less than one native XY pixel off their saved guide
(maximum 0.148 µm), so the large errors are not caused by small off-guide clicks.
Euclidean errors are also retained. Subpixel numerical distances reflect
interpolation and cursor positions, not subpixel optical resolving power.
The plots report locator-to-human error, not mask-to-human error. Native raw
and restored crops use the same plane and field; contrast is set separately
for visibility. Line profiles are separately normalized and are diagnostic,
not CNR estimates. The six image examples intentionally illustrate failures
and abstentions; they are not representative effect-size samples.

The next development issue is following the intended connected membrane,
including junctions and weak/deep walls, before applying uncertainty rejection.
The present annotations already expose this failure; additional marking is
not needed to demonstrate it. Full-mask S5 rescoring remains gated. XY marks
do not independently validate an axial boundary metric or compel a depth trend.

## Reproduce

From the figure repository, with the F: source drive mounted:

```bash
uv run python scripts/validate_perimeter_round2.py \
  --review reviews/perimeter-round2-validation-2026-10-23 \
  --assets /mnt/f/BFS_membrane_perimeter_round2_20261023 \
  --prior /mnt/f/BFS_membrane_context_trials_20261023/trials/context08_reproduction \
  --out /tmp/perimeter-round2-reproduction
uv run python scripts/report_perimeter_round2.py \
  --review reviews/perimeter-round2-validation-2026-10-23 \
  --assets /mnt/f/BFS_membrane_perimeter_round2_20261023 \
  --results /tmp/perimeter-round2-reproduction \
  --out /tmp/perimeter-round2-report
```

The scorer refuses changed code, parameters, source annotations, manifests,
or crop checksums. It reuses prior results only when their code and source
fingerprints match. The first run and the run adding coordinate-consistency
checks remain archived under `F:\BFS_membrane_context_trials_20261023\trials`;
the verified run is copied into `results/`. No rules were loosened after results.

`verification.json` records the unchanged Supplement 5 PDF fingerprint and all
report outputs. Targeted tests cover physical-coordinate errors, missingness,
empty strata, rare large errors hidden by a good median, and low coverage.
