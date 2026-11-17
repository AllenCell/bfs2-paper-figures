# Completed combined link and terminal review

`annotations.csv` preserves the author's completed 34-row napari CSV.
`template.csv` preserves its original navigation identities and blank fields.
`receipt.json` identifies sources and hashes the immutable input snapshots,
tracking archives and derived tables. Live annotations are never ingested during
a standard figure build.

The 358-row `full_annotation_table.csv` combines both trackers; the per-tracker
CSVs contain 130 BFS and 228 HOCT cases. Original direct human fields remain
separate from effective interpretations and prior scored/biological-transfer
evidence. Six BFS terminal rows include two distinct confirmed apoptotic cells.
`terminal_outcome_audit.csv`, `apoptosis_event_audit.csv`,
`apoptosis_adjusted_cell_counts.csv`, `hoct_division_prediction_audit.csv` and
`joint_review_metrics.csv` provide the corresponding calculations.

These derived CSVs are reproduced in the Figure 5 results folder by
`bfs-figures figure-5`. See
[the final review audit](../../../docs/figure5-final-review-2026-10-09.md)
for definitions, original/effective field distinctions and numerical results.

## Superseding review, 21 October 2026

The current annotation ledger is in
[`../review_update_2026-10-21/`](../review_update_2026-10-21/README.md).
It preserves this historical release and corrects the T210 daughter-link verdict
using a new direct author review. Scores in this directory predate that correction.
