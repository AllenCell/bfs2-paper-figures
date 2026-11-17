"""**Figure S8**. Tracking runtime and memory scaling

#supp-figure

Related to Figure 5.

## Legend

**Figure S8. Tracking runtime and memory scaling, related to Figure 5.**
**(A to I)** Three dataset rows show CE at 10 and 40 frames and TRIF at 20 frames; columns show wall time, host memory and GPU allocation. Lower axes report input Gvox/frame, upper axes calibrated objects/frame; panel headers give mean objects per frame, whereas the Results quote per-frame maxima. Filled markers identify completed runs, open markers timeout incumbents and crosses limit attempts. Only completed measurements are connected. All axes are linear; low-volume insets repeat measured points without jitter. BFS and HOCT use matched inputs; HOCT uses its SCIP fallback without a Gurobi licence. On the 40-frame CE series at 10,824 objects per frame, HOCT reached its 7,200 s solver limit and returned an incumbent solution after 9,013 s at 54.9 GiB peak host memory, where BFS took 313 s and 5.8 GiB. At 19,243 objects per frame (40 frames) and 80,910 per frame (10 frames), HOCT returned no usable solution, with 0 links. On TRIF at 14.2 Gvox per frame, HOCT exceeded the 150 GiB host-memory cap, whereas BFS completed in 1,856 s at 4.4 GiB. These limits describe HOCT with SCIP under this protocol, not HOCT with a commercial solver. Tiling tests preserve ground-truth correspondence but do not independently validate biological accuracy. Whole-movie volumes, exact object counts, fit uncertainty and resource definitions are in Table S4. The largest completed point is a measured bound, not a proven algorithmic limit.

**(J, K)** Masks-only CPU tests compare in-memory and out-of-core tracking of five-frame synthetic tiled sequences. Voxel repetition increases the volume at a fixed 2,400 to 2,464 objects per frame; axes show tracking runtime and peak process RSS. At 2.43 Gvox per frame, in-memory tracking took 237.7 s and 22.58 GiB peak RSS; out-of-core tracking took 39.3 s and 1.94 GiB. Out-of-core peak RSS stayed at or below 2.52 GiB up to 46.0 Gvox per frame. **(L)** Two three-frame synthetic demonstrations: on four CPU threads, 155.3 Gvox and up to 155,648 objects per frame, tracked in 1,757 s at 3.77 GiB peak RSS; with GPU linking and a 16 GiB slab budget, 1,001.1 Gvox (one teravoxel) and up to 1,003,200 objects per frame, tracked in 14,424 s at 43.37 GiB peak RSS and 1.9 GiB of device memory, yielding 1,016,400 track identifiers. Both runs average 308 tracks and 8 parent links per tile, the same as the tile tracked alone; CTC export took a further 1,434 and 8,135 s. These are completed measurements, not algorithmic ceilings. The CPU tests are not runtime comparisons with the image-aware GPU tests in A to I.

**(M to O)** GPU tracking of synthetic ten-frame series with nominally 50,000 to 1,000,000 nuclei per frame (53,656 to 1,064,500 generated, panel P; radius 3.5 µm; 0.70–0.79% of nuclei divide per frame in each series, of 4.5% attempted, because the generator cancels divisions whose daughters would overlap a neighbour) on one GPU under a 90% allocator cap: wall time per frame, peak host memory and whole-device GPU memory against objects per frame. Power-law exponents fit wall time and host memory across five completed BFS points; panel O shows whole-device GPU memory without a fitted exponent. The open marker is a control of 125,000 nuclei of twice the radius in the same 4.27 Gvox volume as the 1,000,000 point. The cross marks HOCT at 50,000 objects per frame, which exceeded the cap and, in a validation run without it, the 47.8 GiB device. **(P)** Exact CTC scores (TRA, LNK, BIO(0), OP_CLB(0)) of every completed point against the generator's ground truth. Synthetic series test capacity under known lineages, not biological accuracy.

## Example usage

```bash
bfs-figures supp-figure-8
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(8, __file__))
