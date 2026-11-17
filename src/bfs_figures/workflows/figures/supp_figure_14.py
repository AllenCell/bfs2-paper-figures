"""**Figure S14**. Segmentation and tracking capacity at a glance

#supp-figure #performance

Related to Figures 2, 3 and 5.

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Segmentation input volume completed: in-memory baseline, streamed execution, one H200 GPU | log-scaled volume axis; tiled real image |
| B | Tracked nuclei per frame completed: BFS2 against HOCT | log-scaled count axis; synthetic nuclei |

## Legend

**Figure S14. Segmentation and tracking capacity at a glance, related to Figures 2, 3 and 5.**
Filled markers are completed runs, joined by a line within each configuration; crosses are runs that reached a configured resource limit. Both axes are logarithmic. **(A)** Input volume of nuclear segmentation at twofold downsampling, in gigavoxels (Gvox, $10^9$ voxels). Inputs are XY-tiled copies of one restored lattice light-sheet H2B timepoint. On one workstation (one 48 GB GPU, 256 GB host memory), the in-memory baseline completed 5.5 Gvox (8 copies; 1,606 nuclei in 6.6 min, whole-device GPU peak 37.59 GiB) and reached the 90% GPU allocation cap at 11.0 Gvox and the 150 GiB host-memory cap at 22.1 Gvox. Streamed (out-of-core) execution on the same workstation completed inputs from 0.7 to 353.5 Gvox, under WSL up to 44.2 Gvox and under native Windows from 5.5 to 353.5 Gvox. The largest (512 copies, 64 times the largest input the baseline completed) saved a mask of 103,044 nuclei in 10 h 45 min with a GPU peak of 8.87 GiB. One NVIDIA H200 GPU in a cluster job completed 1,060.6 Gvox (1.06 teravoxels; 1,536 copies) with ROI detection off, saving 300,945 nuclei in 44 h 41 min with a GPU peak of 3.28 GiB. Both times include mask saving. The H200 run differs from the workstation runs in hardware and settings, so it is a separate capacity point and its nuclear count is not comparable with theirs. **(B)** Nuclei per frame in GPU tracking of synthetic ten-frame series on one workstation GPU under a 90% allocation cap, plotted at the largest frame of each series. BFS2 completed five series that start with 50,000 to 1,000,000 nuclei and reach 53,656 to 1,064,500 through division. The largest took 895 s per frame with a whole-device GPU peak of 6.77 GiB and scored TRA 1.000 against the generated lineages. HOCT, given the smallest series, ran out of GPU memory at the cap (whole-device peak 43.2 GiB) and failed again in a validation run without the cap, so no HOCT run completed and larger series were not attempted. Segmentation inputs are tiled copies of a real image and tracking inputs are synthetic nuclei: these runs establish processing capacity, not biological accuracy in an intact organism. In 149 smaller matched comparisons covering 46 distinct mask files, streamed masks were byte-identical to their in-memory counterparts (`data/performance_scaling_2026-10-05/raw/segmentation/compare.csv`). Runtime, memory and scratch use for every point are in Figures S8 and S9 and Table S4.

## Example usage

```bash
bfs-figures supp-figure-14
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B")
STEM = "supp_figure_14"
WIDTH_MM = 170.0
HEIGHT_A_MM, HEIGHT_B_MM, GAP_MM = 60.0, 46.0, 3.0


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build Figure S14 from the audited scaling tables behind Figures S8 and S9."""
    import matplotlib

    matplotlib.use("Agg")

    from bfs_figures.library.capacity_summary import (
        exactness,
        segmentation_capacity,
        tracking_capacity,
    )
    from bfs_figures.library.visualize.capacity_panels import segmentation_panel, tracking_panel
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_figure_from_panels,
        get_output_path,
        parse_placeholder_panels,
    )
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    output_path = get_output_path(__file__)
    flags = parse_placeholder_panels(include_panels, PANELS)
    mm = spec.mm_to_in
    # The legend's exactness statement is read with the figure, so a changed
    # comparison table stops the build rather than leaving the sentence standing.
    exactness()
    panels = [
        FigurePanel(
            "A",
            segmentation_panel(
                output_path,
                None if flags["A"]["placeholder"] else segmentation_capacity(),
                figure_size=(mm(WIDTH_MM), mm(HEIGHT_A_MM)),
                name="panel_a",
                **flags["A"],
            ),
            2.0,
            2.0,
        ),
        FigurePanel(
            "B",
            tracking_panel(
                output_path,
                None if flags["B"]["placeholder"] else tracking_capacity(),
                figure_size=(mm(WIDTH_MM), mm(HEIGHT_B_MM)),
                name="panel_b",
                **flags["B"],
            ),
            2.0,
            2.0 + HEIGHT_A_MM + GAP_MM,
        ),
    ]
    figure = build_figure_from_panels(
        panels,
        output_path / STEM,
        width="full",
        height_mm=2.0 + HEIGHT_A_MM + GAP_MM + HEIGHT_B_MM + 2.0,
    )
    return f"wrote {', '.join(sorted(figure))} into {output_path}"


if __name__ == "__main__":
    print(main())
