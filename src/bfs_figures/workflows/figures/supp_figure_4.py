"""**Figure S4**. Cell segmentation montage across four depths

#supp-figure

Related to Figure 3.

## Legend

**Figure S4. Cell segmentation montage across four depths, related to Figure 3.**
High (A; 1,120 mW/cm²) and low (B; 140 mW/cm²) 488-nm acquisitions are shown at 15, 45, 75 and 95 µm. Four pages show fine-tuned CPSAM, CPSAM v2, cpdino and cpdino-ViT-B on the same fields and native XY/XZ/YZ sections as Figure 3. Each page pairs raw and restored inputs against the fixed restored fine-tuned cpdino reference. Magenta: reference; yellow: the model named on the page, evaluated on the displayed input; white: coincident contours. On the cpdino page, the raw row compares raw-input predictions with restored-input reference masks; only the restored row is an identical-mask self-comparison, not independent accuracy. Reference and predictions share cell probability −6 and cells-by-nuclei harmonisation with boundary expansion; original mask IDs and the Figure 3 eligibility rules are retained. Cyan marks shared section guides; outlines are not projected through slabs. Scale bars: XY 40 µm; XZ/YZ 10 µm. Image contrast and coordinates match Figure 3. Model-derived reference agreement is not independent accuracy.

## Example usage

```bash
bfs-figures supp-figure-4
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(4, __file__))
