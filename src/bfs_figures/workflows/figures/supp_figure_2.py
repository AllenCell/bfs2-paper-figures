"""**Figure S2**. Nuclear segmentation montage

#supp-figure

Related to Figure 2.

## Legend

**Figure S2. Nuclear segmentation montage, related to Figure 2.**
High (A; 1,820 mW/cm²) and low (B; 224 mW/cm²) 640-nm acquisitions are shown at 25 and 85 µm. Four pages show fine-tuned CPSAM, CPSAM v2, cpdino and cpdino-ViT-B on the same fields and native XY/XZ/YZ sections as Figure 2. Each page pairs raw and restored inputs against the fixed restored fine-tuned cpdino reference. Magenta: reference; yellow: the model named on the page, evaluated on the displayed input; white: coincident contours. On the cpdino page, the raw row compares raw-input predictions with restored-input reference masks; only the restored row is an identical-mask self-comparison, not independent accuracy. Reference and predictions share cell probability 0, without cell-guided nuclear harmonisation; original mask IDs and the Figure 2 eligibility rules are retained. Cyan marks orthogonal details. Contours are native single-plane sections. Scale bars: XY 20 µm; XZ/YZ 10 µm. Separate raw/restored display windows support boundary inspection, not intensity-gain measurement. Model-derived reference agreement is not independent accuracy.

## Example usage

```bash
bfs-figures supp-figure-2
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(2, __file__))
