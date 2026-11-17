"""**Figure 3E/F enlarged companion**. Matched cell masks at all four depths

#review-companion #caax #microscopy

## Legend

**Enlarged companion to Figure 3E/F.** The same high- and low-irradiance S00
colonies are shown at z=15,45,75,95 µm. High irradiance (1120 mW/cm² at 488 nm)
is above low irradiance (140 mW/cm²); each has raw/restored rows. XY sections
show the complete main colony, with native XZ/YZ detail views beside each image.
Magenta is restored fine-tuned cpdino CP −6, held fixed as the scoring reference;
yellow is fine-tuned CPSAM CP −6 on the row's input. White denotes coincident
contours and cyan denotes shared section guides. No contours are projected
through a depth slab. Both models use anisotropy 3.09, 2× downsampling, Z/XY
flow smoothing 2/0 and cells-by-nuclei harmonization with boundary expansion.
Restored cpdino is a self-comparison; this is model agreement, not independent
human-annotated accuracy. The same image limits, spatial selection, native
coordinates and crop rules as Figure 3 apply. XY scale bars are 40 µm; XZ/YZ
bars are 10 µm. See the Figure 3 legend and committed section metadata for
full definitions. This enlarged montage is a companion, not an additional
numbered main figure. Historical montages remain in the versioned review archive.

## Example usage

```bash
bfs-figures figure-3-montage
bfs-figures publish-figures figure-3-montage
```
"""

from __future__ import annotations


def main() -> str:
    import matplotlib

    matplotlib.use("Agg")
    from bfs_figures.library.visualize.matched_reference import render_cell_montage
    from bfs_figures.settings.panels import get_output_path

    output = get_output_path(__file__)
    written = render_cell_montage(output)
    return "wrote " + ", ".join(str(path) for path in written.values())


if __name__ == "__main__":
    print(main())
