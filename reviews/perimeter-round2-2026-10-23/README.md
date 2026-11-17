# Prospective perimeter review: 32 additional cells

> The review package as prepared on 23 October 2026, kept as a record. The `F:\` folder, its
> launcher and the image crops are not in this repository; the measurements from this round are in
> [`../perimeter-round2-human-2026-10-23/`](../perimeter-round2-human-2026-10-23/).

Open `F:\BFS_membrane_perimeter_round2_20261023\START_PERIMETER_REVIEW.cmd`.
The editable sheet is `ANNOTATE_PERIMETERS.csv` in that folder. Existing completed
annotations under `BFS_membrane_perimeter_review_20261023` are preserved.

There are 16 cells per irradiance: one per stack in each centroid-depth band
50–60, 60–70, 70–80 and 80–90 µm. All 32 reference labels are new to this review.
Each cell has 24 guides; one human point serves both inputs and both models.
Annotate only visible boundaries, distinguish ambiguous/invisible from unreviewed,
and leave notes for split cells or incorrect correspondences. Alt+N advances a cell.

Selection uses reference centroid depth and label ID, without using error, IoU,
model ranking or CNR. Eligibility requires corresponding positive mask labels and
a reference bounding box inside the acquisition. Consequently this is a targeted
boundary review, not an unbiased estimate of cell detection. `selection_skips.csv`
retains rejected candidates and reasons. Eight cells from previously unannotated
H-S17 and L-S18 are reserved for a prospective check after freezing the locator;
do not use their annotation errors to tune it.

`manifest.json.gz` and the initial blank CSV freeze the requested coordinates and
source hashes. Image crops are lossless NPZ files on F: (310 MB), not duplicated
in Git. `scripts/build_perimeter_round2.py` recreates the package in a fresh folder
from existing masks. There were no new inference evaluations.

Validation: 768 guides, 32 crop sets; no previous cells reused. Windows napari
smoke test exercised real canvas clicks, N / Shift+N, Alt+N / Alt+Shift+N, image
switching, model visibility and saving to a disposable CSV. The human sheet
remained entirely unreviewed after tests.

This sample can test the proposed depth/CNR trend. It is not selected to make
preprocessing or one model rank better. Edges must be summarized by cell and stack.
