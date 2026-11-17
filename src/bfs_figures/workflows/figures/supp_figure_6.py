"""**Figure S6**. Four-stage preprocessing overlays

#supp-figure

Related to Figure 4.

## Legend

**Figure S6. Four-stage preprocessing overlays, related to Figure 4.**
Rows show high/low-irradiance H2B (A/B; 1,820/224 mW/cm², z=85 µm) and CAAX (C/D; 1,120/140 mW/cm², z=95 µm). Columns show raw, black-reference subtraction, axial correction and denoising. Magenta: fixed restored fine-tuned cpdino; yellow: fine-tuned CPSAM evaluated at each stage; white: coincidence. Nuclear/cell probabilities are 0/−6. Native XY/XZ/YZ sections retain matched coordinates and whole-colony XY views. Scale bars: H2B XY 20 µm, CAAX XY 40 µm, orthogonal 10 µm. Stage-specific display windows aid boundary inspection. These examples measure agreement with model-derived references.

## Example usage

```bash
bfs-figures supp-figure-6
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(6, __file__))
