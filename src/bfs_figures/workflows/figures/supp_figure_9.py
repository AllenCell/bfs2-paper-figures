"""**Figure S9**. Segmentation runtime and memory scaling

#supp-figure

Related to Figure 2 and 3.

## Legend

**Figure S9. Segmentation runtime and memory scaling, related to Figures 2 and 3.**
Rows show nuclear segmentation at 2× downsampling, full-resolution nuclei, and two-compartment segmentation; columns show wall time, host memory and whole-device GPU memory. Input Gvox precedes cropping/downsampling; processed Cellpose voxels are recorded separately. C0 is the baseline Cellpose implementation; OOC is the final out-of-core implementation, with intermediates mapped to disk. Intermediate development variants are retained in the source tables but omitted from this before/after comparison. Windows and WSL series remain separate, with superseded/contaminated attempts excluded. Filled markers are completed runs; crosses are limit attempts. The largest retained Windows run processes 353.522 input Gvox and saves 103,044 nuclei in a losslessly compressed full-resolution mask. The star is one out-of-core run on a single NVIDIA H200 GPU (Beaker) that processes 1,060.567 input Gvox (1.06 teravoxels) and saves 300,945 nuclei in a losslessly compressed full-resolution mask. That run had ROI detection off. The H200 point is outside workstation scaling fits and documents capacity rather than matched accuracy. Small-control mask exactness and large-run completion are distinct findings. Linear axes and repeated low-volume insets preserve the measured ranges; no larger volume is extrapolated into an observation.

## Example usage

```bash
bfs-figures supp-figure-9
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(9, __file__))
