# Current author-reviewed annotation amendment

This is the current Figure 5 annotation ledger, incorporating Derek's three-case
napari comparison on 21 October 2026. `annotations.csv` preserves his saved fields
verbatim. `full_annotation_table.csv` retains all 358 earlier BFS/HOCT rows,
supersedes the historical T210 parent136 daughter-link verdict, and appends six
run-specific review records for the three comparisons. These records are not six
new biological events. Do not count ledger rows as divisions.

- Division: both runs partly correct; neither preferred. Confirmed **rerun**
  parent 334, daughters 349 and 350, actual division T211. Author reports that both
  predictions linked a bead instead of the correct daughter. The previous
  Figure 5 T210 parent136 -> 347,351 true-positive assignment requires rescoring.
  The biological division remains confirmed; daughter-link correctness differs
  from recognizing an event within a time window.
- Rerun 407: correct separate nucleus; Figure 5 is incorrect (`merged_nuclei`).
  Keep 407 in the rerun's biological objects, rather than excluding it as a fragment.
- Rerun 490: bead; exclude this entire rerun track from biological counts. Author
  marked both interpretations correct/equivalent. No corresponding old ID is invented.

IDs are specific to each run. The corrected daughter 349 was not in the previous
centroid-correspondence table, so no old-run daughter identity is inferred for it.
The subsequent full TIFF trace found label349 in T210 (object208), with its
footprint merged into353 at T211. See `label349_frame_trace.json`.
The mixed bead/nucleus track 334 must not be excluded wholesale. Its previously
identified bead observations and its later nuclear identity are distinct.

This folder was written by `python scripts/update_lattice_comparison_reference.py`, which read
the workstation run and is not in this repository; the files are kept as written.
The receipt hashes both source tables and records the correction. Historical
annotations, masks, prediction lineage JSON and published Figure 5 scores remain
unchanged. Existing figure scores predate this correction and must be recalculated
before representing them as scores against this updated reference. This is a
human-reviewed annotation amendment, not a fully corrected voxel-mask dataset or
an independently exhaustive gold standard.

## Recalculated comparison

The standard `bfs-figures figure-5` now recalculates the three-run comparison.
`comparison_metrics.csv` and `comparison_population_balance.csv` contain the
current results; `corrected_reference_windows.csv` records the T211 amendment.
The earlier `receipt.json` describes annotation-ledger creation, before this
rescoring. See `docs/figure5-evaluation-methods.md` for the resolved mask-versus-filtered-JSON discrepancy: daughter349 exists in the T210
TIFF although it was removed from final tracking metadata.
Event-window scoring is independent of exact daughter correspondence.
