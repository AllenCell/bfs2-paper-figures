"""**Figure S3**. Image-edge validation of nuclear boundaries

#supp-figure

Related to Figure 2.

## Legend

**Figure S3. Image-edge validation of nuclear boundaries, related to Figure 2.**
Four high- and four low-irradiance stacks are evaluated using saved masks from four fine-tuned models. Raw- and restored-input masks are scored against the same restored H2B edge map. (A, B) Per-object alignment and lateral absolute offset versus depth and local raw-image CNR. (C) Signed offset versus CNR; positive values place the image edge outside the mask. (D, second page) Alignment versus surface-area/volume ratio relative to an ellipsoid. (E, second page) Lateral/axial offsets and shape distributions. The dark curve is the empirical best alignment among the eight masks and their ±1/±2-pixel XY perturbations, not a theoretical accuracy bound. Lines are binned medians, with interquartile intervals where shown (at least 30 objects). Grey references mark theoretical PSF widths. Human-confirmed debris is excluded. Reference labels still define pairing and background sampling; the edge score does not establish independent biological correctness. The nearest-peak edge selector used here also sets the CAAX alignment and offsets in Figure S5 (A to C, and the shared-wall offsets in E), which are not interpreted as boundary accuracy; it has not been separately audited against human-marked nuclear edges. See STAR Methods for sampling, resolvability and selection.

## Example usage

```bash
bfs-figures supp-figure-3
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(3, __file__))
