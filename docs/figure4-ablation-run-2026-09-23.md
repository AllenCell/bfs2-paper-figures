# Figure 4: both nuclear and cell ablations

> Run record of 23 September 2026, kept as written. The `F:\` and `/mnt/f` paths are where the
> run happened; the files the figure reads are archived under
> `\\allen\aics\bfs\BFS_paper_2026\Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks\inputs\BFS_figure4_ablation_20260923`
> (see [`docs/data_provenance.md`](data_provenance.md)). `scripts/render_figure4_ablation.py` ran
> there and is not in this repository. The published legends are in
> [`figures/LEGENDS.md`](../figures/LEGENDS.md).

Derek authorized both compartments on 23 September. The separate workstation
project is `F:\BFS_figure4_ablation_20260923`. Its 40 resumable GPU jobs produce
400 missing-stage prediction cases. Another 400 completed raw/restored cases are
initially reused from the matched Figure 2/3 benchmark. The final 800-case table
includes a matched full-field correction for one CAAX scene across both models
and all four stages, leaving 396 endpoint predictions reused. Original masks and
superseded scores are preserved.

| Compartment | Acquisitions | Models | Additional stages | New cases |
| --- | --- | --- | --- | --- |
| H2B nuclei | 25 high + 25 low | Fine-tuned CPSAM, cpdino | BR; BR + attenuation | 200 |
| CAAX cells | 25 high + 25 low | Fine-tuned CPSAM, cpdino | BR; BR + attenuation | 200 |

Both GPU schedulers have one inference slot. TensorRT and the existing engine
cache are retained. All masks are losslessly compressed and verified by exact
roundtrip. The cell branch uses both CAAX and H2B images from the same stage,
including stage-specific nuclear guidance. Primary nuclear evaluation retains
CP 0 without cell harmonization; cell evaluation retains CP −6 and cells-by-nuclei
harmonization with boundary expansion. Both use anisotropy 3.09 and 2× downsampling.
The exact source CSV settings and registered scene corrections are preserved.

Preflight inspected all 300 intermediate image files (83.46 GB), verified their
shapes and SHA256 hashes, and checked 450 channel/plane pairs. For unclipped
pixels, raw-minus-BR was the same camera-offset pattern at all three sampled z
planes per channel. This direct check distinguishes actual coordinate shifts from
low raw/BR correlation caused by removing structured camera noise. BR-to-attenuated
plane correlations were at least 0.9918. Raw/restored endpoint segmentation
settings matched for all 200 scene/model pairs. Frozen worker snapshots, source
hashes, input manifests, checkpoint hashes and endpoint receipts are in the new
project's `provenance` directory.

## Run and resume

These commands require the archived workstation benchmark and source inputs;
this evaluation is not a download-free example. The existing public figure-build
command `bfs-figures figure-4` now redraws the completed tables without the
acquisition drive or new GPU inference.

```bash
# WSL, figure repository, fresh output directory only:
python scripts/prepare_figure4_ablation.py \
  --source /mnt/f/BFS_final_figures_20260921 \
  --destination /mnt/f/BFS_figure4_ablation_20260923
```

```powershell
# Windows: starts one resumable scheduler per GPU.
C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe `
  F:\BFS_figure4_ablation_20260923\run_final_benchmark.py supervise `
  --root F:\BFS_figure4_ablation_20260923
```

```bash
# WSL, figure repository: CPU scoring and final export.
python scripts/score_figure4_ablation.py \
  --root /mnt/f/BFS_figure4_ablation_20260923 --watch --workers 2
python scripts/render_figure4_ablation.py \
  --root /mnt/f/BFS_figure4_ablation_20260923 --wait
```

Do not start duplicate schedulers or scorers while the recorded PIDs are alive.
After a failed worker, inspect its log and preserve partial results; release only
that failed job's claim after confirming its process has exited. Completed mask
receipts are reused on restart. Never clear all claims while another GPU is active.
GPU workers verify the isolated BFS source hashes before evaluating a job.

The scorer checks endpoint mask hashes and reference identities, preserves all
reference objects when a prediction is empty, and writes per-case AP, per-reference
best-overlap, miss and physical-volume tables. Final rendering requires all 800
cases, the same 25 scenes in each corresponding group, and no unresolved empty
outputs. Partial layouts have an explicit incomplete banner and a separate output
folder. Classification remains the separately labelled historical audit; its
calls have not been regenerated on these stage-specific masks.

## Figure 2 status

Changing to the fixed matched restored cpdino reference increased restored CPSAM
mean AP@0.5 from 0.913675 to 0.960204 at high irradiance and from 0.862100 to 0.949563
at low irradiance. The prediction masks did not change. Restored cpdino's own AP
is 1 by construction. These are changes in agreement with the scoring reference,
not demonstrated improvements in independent segmentation accuracy. All four
models' complete before/after tables remain available in the repository.

The Figure 4 and Figure 2 matched-reference legend drafts this record pointed to were superseded
by the published legends in [`figures/LEGENDS.md`](../figures/LEGENDS.md) and are not kept.


## Final crop correction and portable build

Automatic z ROI selection on F3-H-S10 after BR+attenuation selected 77–152.5 µm,
while all 170 retained reference centroids were at 9.09–68.44 µm. It excluded
99.9927% of reference foreground and gave empty predictions for both models.
This geometrical failure determined the repair, rather than a score target.
Full-field evaluation was registered for both models at all four stages. The
original reference remains fixed, so corrected restored cpdino for this one
scene is not a self-comparison. The other 792 predictions are unchanged.

Reproduce the repair only on the completed archived study: prepare it with
`scripts/prepare_figure4_roi_repair.py --root <study>`, resume the existing
one-slot-per-GPU scheduler, then run `scripts/finalize_figure4_roi_repair.py
--root <study>` and `scripts/stage_figure4_ablation.py --root <study>`.
The finalizer requires all eight receipts, verifies that automatic ROI enablement
is the sole changed scientific parameter, scores against the unchanged reference,
and preserves original tables. It does not select results based on AP.

For the publication artwork, run `bfs-figures figure-4` and then
`bfs-figures publish-figures figure-4`. The source tables, per-object scores,
checkpoint hashes, inference receipts, corrected-mask inventory and superseded
scores are under `data/figure4_ablation_2026-09-23/`.
