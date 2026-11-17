# Paired cell-boundary changes for Supplement 5

Derived from the existing reviewed Figure 3 boundary table; no segmentation or
image-edge measurement was rerun. The original absolute distributions remain in
panel E. Panel D now asks whether each matched cell's boundary changed, instead
of correlating two largely overlapping pooled distributions.

Pair raw/restored by stack, model and reference-cell label. Compute restored
minus raw before taking each stack's median. The four stack medians per irradiance
are shown individually; their median gives each stack equal weight. No pooled-cell
p value or claim of statistical equivalence is made. Each metric requires two
finite values; paired counts differ by metric. Missing detections are outside this
conditional boundary analysis. A predicted object can overlap multiple reference
labels, so these are reference-object pairs rather than independent nuclei.

At low irradiance, median-of-stack changes across models are +0.0162 to +0.0193
in edge alignment, -0.0174 to -0.0209 micrometres in shared-wall absolute offset,
and -0.0095 to -0.0115 in roughness (masks regenerated at BFS `defadd9e6`,
`stack_summary.csv`). All four low-irradiance stacks have the same
favourable direction for every model and metric. High-irradiance changes are much
smaller; edge alignment is not favourable in every high-irradiance stack.

Signed offset and paired shared-wall changes are displayed in nanometres for
legibility: 1000 nm = 1 micrometre. This conversion does not imply nanometre
optical resolution. Aggregates can shift by less than a voxel or the profile
sampling step. Restored-image scoring and model-derived matching limit independent
accuracy claims. These effects are modest and do not establish that all masks are
correct or that raw/restored segmentations are equivalent.

Rebuild tables: `uv run python scripts/stage_boundary_paired.py`.
Rebuild figure: `uv run bfs-figures supp-figure-5`.
