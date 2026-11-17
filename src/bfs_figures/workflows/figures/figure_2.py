"""**Figure 2**. Nuclear segmentation agreement with a matched cpdino reference

#main-figure #h2b #segmentation

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A, B | AP against IoU threshold | high irradiance left, low right; 25 scenes each |
| C | Reference recall and mean best-overlap IoU against depth | both irradiances |
| D | The same metrics against local intrinsic CNR on raw H2B | high 0–13, low 0–6 |
| E, F | Whole-colony XY and native XZ/YZ sections | high S24 and low S21; 25 and 85 µm |

## Legend

**Figure 2. Nuclear segmentation agreement across irradiance, depth and local contrast.**
Four fine-tuned models use the same restored-trained checkpoints on raw and
restored inputs in 25 scenes per irradiance (640 nm; 1,820 and 224 mW/cm²). Each scene's restored cpdino mask is the fixed
reference. Restored cpdino scores 1 by construction.

**(A, B)** Mean whole-volume AP versus IoU threshold, high irradiance left and
low right, using one-to-one instance matching. Colour, model; solid,
restored input; dashed, raw. The grey dotted 0.743 line
is published 2D inter-annotator AP@0.5.

**(C)** Reference recall at best-overlap IoU ≥0.5 and mean best-overlap IoU
versus nuclear depth. Mean overlap includes misses and zero overlaps.
**(D)** The same metrics versus local intrinsic CNR of the common raw H2B image.
Bins require at least 30 references.

**(E, F)** High- and low-irradiance examples at 25 and 85 µm.
Magenta, restored fine-tuned cpdino reference masks; yellow, fine-tuned
CPSAM on the displayed input; white, coincidence.
Raw/restored views share native XY/XZ/YZ coordinates.
Cyan marks orthogonal details; contours are single-plane sections. Scale bars: XY, 20 µm; XZ/YZ, 10 µm. Nuclear montage and
image-edge validation: Figures S2 and S3.

## Example usage

```bash
bfs-figures figure-2
bfs-figures publish-figures figure-2
```

The standard command builds the current submission page from committed tables and lossless native sections. No acquisition drive or GPU inference is needed. Exact byte/pixel reproduction requires the recorded runtime and fonts. Full-volume segmentation requires the separately manifested images, checkpoints, settings and run receipts.
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E", "F")

# Retain these public constants for the archived review renderer.
DEPTH_ROWS = ("accuracy_vs_z_centroid_um", "mean_iou_vs_z_centroid_um")
CNR_ROWS = ("accuracy_vs_local_cnr", "mean_iou_vs_local_cnr")
ROW_LABELS = dict(
    zip(DEPTH_ROWS + CNR_ROWS, ["Recall at IoU ≥ 0.5", "Mean best-overlap IoU"] * 2, strict=True)
)


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build the submission Figure 2 from the matched-cpdino reference tables."""
    import matplotlib

    matplotlib.use("Agg")
    from bfs_figures.library.visualize.matched_reference import render
    from bfs_figures.settings.panels import get_output_path

    output = get_output_path(__file__)
    written = render(2, output, include_panels)
    return "wrote " + ", ".join(str(path) for path in written.values())


if __name__ == "__main__":
    print(main())
