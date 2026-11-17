# Acceptance checks

**PASS — Resolved truth: daughter multiplicity.** 0 mothers with >2 daughters; no family exclusions

**PASS — Resolved truth: birth order.** 0 daughters born on/before mother last frame

**PASS — CTC truth self-test.** DET, TRA and LNK equal 1 on the full uncensored curated graph

**PASS — Division truth self-test.** 159 scored divisions; precision=1, recall=1

**PASS — Founder/generation self-test.** Founder-eligible accuracy 1.00000000; all-nucleus accuracy 0.90999161. 2253 founder-5 observations remain in the all-nucleus denominator.

**PASS — Centroid identity self-test.** All 594 frames reproduce every object eligible for the predicted-volume gate; 0 reference observations below that gate

**EXPLAINED — Continuity self-test.** 68 reference tracks contain observation gaps; identity switches=0. Missing observations are not filled.

**PASS — CTC round trip.** 600 frames; max centroid error 1.74e-14 µm; original/readback/matched divisions 145/145/145

**PASS — Live reference scorer parity.** 14 BFS window comparisons match sweeps/divfix/score_div.py within rounding; exact TP/FP/FN and founder-tree counts also checked

**PASS — Source freshness.** Truth, override, arm JSON/CTC lineage, configurations and resources still match load-time SHA256 hashes

**PASS — Unit tests.** 13 passed, 17 warnings in 3.57s

**PASS — B7 LUT reproduction.** 25362/25362 rows; unmatched=0; track differences=0

**PASS — B7 parent reproduction.** CSV parent differences=0/391; JSON parent differences=0; tracks=391/391

**PASS — B7 mask reproduction.** 600/600 masks identical

**PASS — B7 GEFF reproduction.** 330/330 parent links; missing=0; extra=0

**EXPLAINED — B7 raw detection-frame lists.** 367/391 match unique override frame sets in the supplied checker. Multiple fragments can produce multiple detections in one track/frame; this diagnostic is not a reproduction failure.

**PASS — determinism.csv.** 16/16 repeated metric CSVs are byte-identical

**PASS — ctc_determinism.csv.** 1/1 repeated metric CSVs are byte-identical

**PASS — Measured preprocessing sample.** 6 retained successful measured samples

**PASS — Runtime comparability.** Every tracking step was timed with its GPU idle at the start (4/4 from idle-GPU reruns of the scored steps, which shared the GPUs with other jobs). The retained 40-frame preprocessing samples used idle checks; no full-pipeline total is extrapolated.


## Biological scores and rendering

- PASS: 2,376 output-detection rows satisfy TP + FN = reference count and TP + FP = predicted count.
- PASS: every one of the 16 eligible early divisions is retained in the event CSV for each of the 4 arms.
- PASS: CT, BC(0/1/2) and CCA self-scores equal 1.
- EXPLAINED: TF self-score is 0.942968, because persistent curated tracks can contain missing-frame gaps; no observations are invented.
- PASS: main and supplemental numbers are read from generated CSVs. Source counts are never asserted against a fixed biological total.


## Layout verification

- PASS: every scoring-source SHA256 remains unchanged.
- PASS: conditional founder self-accuracy is 100%; every arm shares the same known-reference denominator.
- PASS: panel C holds the CTC metrics against the gold lineage and the gold-mask precision, recall and F1 over the gold-mask frames; its detection F1 axis runs 90-100%. Panel D holds gold-division F1 per window with one false-call label per dot, and founder accuracy against the gold lineage and the reviewed T300 founders.
- PASS: six trees in two rows (the gold lineage, then two arms) use common founder bands and exactly the same frame spacing.
- PASS: orphan ticks every 25; main cost panels contain full-run tracking only.
- PASS: all main-panel non-tick text is at least 7 pt and lies within its panel canvas.
- PASS: figure width 180 mm; tick text 6 pt; axes 0.5 pt; Arial when installed.
