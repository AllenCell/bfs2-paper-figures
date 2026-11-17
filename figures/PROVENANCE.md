# Figure provenance

Written by `bfs-figures publish-figures`. Every figure carries a record of what it was
built from: the tables it read and their checksums, the commit of this repository that
drew it, the release of BFS2 that produced the data, and where the primary data sits on
the acquisition drive.

A version is cut only when a figure's output actually changes, so these numbers track
changes rather than rebuilds. Full history, including every input checksum, is in
`provenance/<figure>.json`.

| Figure | Version | Built | Figure repo | BFS2 | Data |
| --- | --- | --- | --- | --- | --- |
| figure_1 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, lattice_tracking_current, performance_benchmark |
| figure_2 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure2_matched |
| figure_3 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure3_matched_review |
| figure_3_montage | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure3_matched_review |
| figure_4 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure4_matched_ablation |
| figure_4_montage | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure4_matched_ablation |
| figure_5 | v1 | 2026-11-17 | `6ecee65` | — | lattice_tracking_current |
| figure_6 | v1 | 2026-11-17 | `6ecee65` | — | liberali_organoid_draft |
| figure_7 | v1 | 2026-11-17 | `6ecee65` | 2.39.0 | mitotic_phase_ablation |
| graphical_abstract | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | abstract_modalities |
| membrane_perimeter_review | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | boundary_alignment, perimeter_human |
| supp_figure_1 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements |
| supp_figure_10 | v1 | 2026-11-17 | `6ecee65` | — | performance_benchmark |
| supp_figure_11 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | assistant_screenshots |
| supp_figure_12 | v1 | 2026-11-17 | `6ecee65` | — | data_viewer_screenshots, lattice_tracking_current |
| supp_figure_13 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | attenuation_fits, current_related_supplements |
| supp_figure_14 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | capacity_scaling |
| supp_figure_2 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure2_matched |
| supp_figure_3 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | boundary_alignment, current_related_supplements |
| supp_figure_4 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure3_matched_review |
| supp_figure_5 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | boundary_alignment, current_related_supplements, perimeter_human, supplement_validation_2026_10_22 |
| supp_figure_6 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | current_related_supplements, figure4_matched_ablation |
| supp_figure_7 | v1 | 2026-11-17 | `6ecee65` | — | ctc_review_bfs_main_2026_11_11, current_related_supplements |
| supp_figure_8 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | capacity_scaling |
| supp_figure_9 | v1 | 2026-11-17 | `6ecee65` | 2.41.0 | capacity_scaling |
