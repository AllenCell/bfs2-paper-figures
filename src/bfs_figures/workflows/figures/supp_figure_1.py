"""**Figure S1**. Label-free and structure-segmentation workflows

#supp-figure

Related to Figure 1.

## Legend

**Figure S1. Label-free and structure-segmentation workflows, related to Figure 1.**
Brightfield input, label-free nuclear and cell instances, and TOM20 structure segmentation show the same acquisition and timepoint. The complete saved XY field is shown at z = 13.5 µm (left), with instance masks at 50% opacity over their predicted fluorescence channels. The centre shows tilted predicted nuclear (blue) and cell (gold) fluorescence above the nuclear and cell instance volumes. Masks were generated with cpdino at cell probability 0 and nuclei-by-cell harmonisation. Cyan boxes locate the shared mitochondrial detail within the larger fields; the right column shows TOM20 overviews and enlarged details. MegaSeg shows semantic mitochondrial masks; Nellie and label-free instance colours identify labels. Scale bars, 10 µm in overviews and 2 µm in mitochondrial details. These are workflow examples, not a paired accuracy comparison. Model, rendering and source procedures are in STAR Methods.

## Example usage

```bash
bfs-figures supp-figure-1
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(1, __file__))
