# Circled cpdino point: a split anatomical cell

The human note on MB15_F3-H-S07_ref336_A180 says “mask fragmented.” Native z=60
(30 µm) confirms two restored cpdino labels, 336 and 62, inside the human-marked
anatomical cell. The selected reference is correctly label 336 and is identical
to the staged cpdino-restored array. It is a single connected fragment, not an
accidental mask-file swap or a projection artifact. The plot's depth 35.02 µm is
the reference-label centroid, distinct from the viewed plane.

Raw cpdino covers nearly the whole reviewed cell; restored cpdino label 336 only
covers one part. Consequently its paired mean error is 1.696 µm and some radial
errors exceed 6 µm. These are real fragmentation consequences, not invalid human
points. `cpdino_fragment_audit.png` shows the image, four selected masks and
neighboring restored labels. JSON retains native label/volume checks.

The user-requested conditional boundary view now separates this cell as a
fragmentation failure. It excludes the entire cell from BOTH models and BOTH
inputs; it does not delete only cpdino's adverse restored scores. Complete
`paired_edges.csv`, `cells.csv` and CNR tables remain unchanged. The previous
full-data plot is preserved in `full_data_comparison_before_split_separation.pdf`.
`fragment_sensitivity.csv` reports both views using cell means followed by equal
stack means. The revised legend and figure footer state the exclusion. This
conditional analysis must not be presented as overall segmentation quality.

The additional 32-cell set supplies new examples independently of their errors.
It is unannotated and therefore cannot replace the excluded cell numerically yet.
The original whole-mask Supplement 5 is unchanged until locator validation passes.
