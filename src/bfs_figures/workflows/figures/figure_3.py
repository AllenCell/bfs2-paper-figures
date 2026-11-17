"""**Figure 3**. Cell segmentation agreement with a matched cpdino reference

#main-figure #caax #segmentation

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A, B | AP against IoU threshold | high irradiance left, low right; 25 scenes each |
| C | Reference recall and mean best-overlap IoU against depth | both irradiances |
| D | The same metrics against local intrinsic CNR on raw CAAX | CNR axes 0–8 (high) and 0–7 (low) |
| E, F | Whole-colony XY and native XZ/YZ sections | high and low S00; 15 and 95 µm |

## Legend

**Figure 3. Whole-cell segmentation agreement across irradiance, depth and local contrast.**
Four fine-tuned models use fixed restored-trained checkpoints on composite
H2B and CAAX inputs, with 25 scenes per irradiance (488 nm; 1,120 and
140 mW/cm²).
Each scene's restored cpdino mask is the fixed reference; its self-comparison
scores 1.

**(A, B)** Mean whole-volume AP versus IoU threshold, high irradiance left and
low right, using one-to-one matching. Colour, model; solid/dashed,
restored/raw input. The grey dotted 0.743 line is published 2D
inter-annotator AP@0.5.
**(C)** Reference recall at best-overlap IoU ≥0.5 and mean best-overlap IoU
versus cell depth, including misses and zeros.
**(D)** The same metrics versus local intrinsic CNR of the common raw CAAX
image, using the Figure 2 definition with cell regions. Bins require at least 30 references.

**(E, F)** High- and low-irradiance colonies at 15 and 95 µm, with native
XZ/YZ details beside each XY section. Magenta, restored cpdino reference;
yellow, CPSAM on the displayed input; white, coincidence. Raw/restored views share section
coordinates and colony crops, which do not affect scores. Cyan marks detail
locations.
Scale bars: XY, 40 µm; XZ/YZ, 10 µm.
Full montage, Figure S4; cell-boundary and shape analysis, Figure S5.

## Example usage

```bash
bfs-figures figure-3
bfs-figures publish-figures figure-3
```

The standard command builds the current submission page from committed tables and lossless native sections. No acquisition drive or GPU inference is needed. Exact byte/pixel reproduction requires the recorded runtime and fonts. Full-volume segmentation requires the separately manifested images, checkpoints, settings and run receipts.
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E", "F")


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build the submission Figure 3 from the matched-cpdino reference tables."""
    import matplotlib

    matplotlib.use("Agg")
    from bfs_figures.library.visualize.matched_reference import render
    from bfs_figures.settings.panels import get_output_path

    output = get_output_path(__file__)
    written = render(3, output, include_panels)
    return "wrote " + ", ".join(str(path) for path in written.values())


if __name__ == "__main__":
    print(main())
