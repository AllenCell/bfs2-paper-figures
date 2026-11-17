"""**Figure 4**. Matched preprocessing-stage comparisons for nuclear and cell segmentation

#main-figure #ablation #h2b #caax

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A, B | Nuclear AP versus IoU threshold | high and low irradiance |
| C, D | Cell AP versus IoU threshold | high and low irradiance |
| E | Reference objects missed versus depth | nuclei above cells |
| F | Predicted/reference volume versus depth | detected references |
| G, H | Four-stage native XY/XZ/YZ overlays | low-irradiance H2B and CAAX |

## Legend

**Figure 4. Contributions of preprocessing to nuclear and cell segmentation.**
Fine-tuned CPSAM and cpdino models trained on restored inputs were evaluated
across four cumulative stages: raw, then adding black-reference subtraction,
depth-attenuation correction (+ Z attenuation in the key) and denoising. Each comparison includes
25 paired scenes per compartment and irradiance: H2B at 1,820 and
224 mW/cm² (640 nm), CAAX at 1,120 and 140 mW/cm² (488 nm).

**(A to D)** Nuclear (A, B) and cell (C, D) AP versus IoU threshold, with high
irradiance left and low right. Lines, scene means; shading, SEM. AP uses one-to-one instance matching. The fixed reference is
each scene's restored fine-tuned cpdino output; restored cpdino is predominantly
a self-comparison. The grey dotted line is published 2D
inter-annotator AP@0.5 (0.743).

**(E)** Percentage of reference objects lacking a prediction with best-overlap
IoU ≥0.5 versus depth. **(F)** Mean predicted/reference object-volume ratio
among detected references only. Values above 100% indicate larger predicted
objects, not recovery of more than 100% of reference voxels. Missed references
contribute to E but are excluded from F. Depth bins are 10 µm with at least
30 eligible references each; nuclei are above cells.

**(G, H)** Low-irradiance H2B and CAAX examples corresponding to B and D.
Yellow, stage-specific CPSAM predictions; magenta, fixed restored cpdino
reference; white, coincident contours. All stages share
native XY/XZ/YZ section coordinates; cyan marks locate orthogonal details in
single sections, not slab projections.
XY scale bars: 20 µm (H2B) and 40 µm (CAAX); XZ/YZ: 10 µm. See also Figure S6.

## Example usage

```bash
bfs-figures figure-4
bfs-figures figure-4-montage
bfs-figures publish-figures figure-4 figure-4-montage
```

The standard command redraws committed scoring tables and lossless native sections without GPU inference
or access to the acquisition drive. The separately released provenance and mask
inventories describe the full segmentation experiment.
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E", "F", "G", "H")


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build matched H2B/CAAX ablation from complete portable inputs."""
    from bfs_figures.library.data import read_csv
    from bfs_figures.library.visualize.matched_ablation import render_tables
    from bfs_figures.settings.panels import get_output_path, parse_placeholder_panels

    output = get_output_path(__file__)
    flags = parse_placeholder_panels(include_panels, PANELS)
    base = "figure4_ablation_2026-09-23"
    tables = [
        read_csv(f"{base}/{name}.csv")
        for name in ("stack_scores", "ap_per_stack", "miss_volume_by_depth")
    ]
    files = render_tables(*tables, output, flags=flags)
    return "wrote " + ", ".join(str(p) for p in files.values())


if __name__ == "__main__":
    print(main())
