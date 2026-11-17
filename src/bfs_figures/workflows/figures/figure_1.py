"""**Figure 1**. BFS2 platform workflow, segmentation examples and measured throughput

#main-figure #schematic #performance

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Pipeline stages and shared execution interfaces | order verified against BFS code |
| B | H2B and CAAX raw through saved restoration stages | matched two-row 3D volume views |
| C | Fluorescence segmentation, classification and tracking | real saved predictions and trajectories |
| D | Like-for-like TensorRT speedup, with ROI and downsampling settings as context | timing benchmark |

## Legend

**Figure 1. BFS2 workflow, segmentation examples and measured throughput.**
**(A)** Shared project settings, base or fine-tuned model checkpoints and recorded workflow provenance connect GUI, headless and Docker GPU-cluster processing. The pipeline comprises preprocessing, segmentation, feature extraction, multiclass phenotypic classification, tracking, extensible analyses and export. Preprocessing includes black-reference subtraction, depth-attenuation correction, photobleaching compensation and denoising.

**(B)** Matched oblique 3D views of co-acquired H2B (upper) and CAAX (lower) through raw input, black-reference subtraction, depth-attenuation correction (Z-attenuation correction in the panel) and denoising. H2B is the low-irradiance Figure 2 example (640 nm, 224 mW/cm²). Black-reference subtraction removes camera pattern and offset; depth-attenuation correction compensates signal loss with depth (Figure S13); denoising suppresses noise. Scale bars, 20 µm.

**(C)** Native XY sections and oblique 3D views from Nikon acquisitions in the Figure 2 dataset. Fluorescence uses scene S0 at z = 50 µm: H2B (magenta), CAAX (cyan), nuclear and cell instances. Classification uses scene S8 at z = 38 µm, selected to display prophase, metaphase and telophase predictions. The right column shows the selected neighbourhood of the retained Figure 5 BFS lineages, with the selected family highlighted in orange, followed by an enlarged 11 → 147/148 division and matching native-plane parent/daughter crops (yellow outlines). Scale bars, 20 µm for fluorescence/classification and 5 µm for division crops. Label-free and TOM20 examples are in Figure S1.

**(D)** Nuclear-plus-cell segmentation time on one 197 × 810 × 803-voxel stack and one NVIDIA RTX PRO 5000 Blackwell. Left, the like-for-like backend comparison: with ROI cropping and 2× downsampling fixed, TensorRT inference took 54.301 s against 172.478 s for PyTorch (3.18-fold faster) and total wall time 78.15 s against 192.30 s (2.46-fold; means of two runs per backend), and all 181 nuclear and 198 cell labels matched at IoU 0.5. Right, the overall gain when the optimisations are chained: PyTorch inference at full resolution (1,542.2 s), with ROI cropping, with 2× downsampling and with both, then with TensorRT added (54.3 s), a 28.4-fold decrease; values beside the bars are fold changes against full-resolution PyTorch. ROI cropping and downsampling reduce the voxels processed, and the saved object counts go from 193 to 181 nuclei and from 238 to 198 cells. All seven configurations are in Figure S10; see STAR Methods and Table S4.

## Example usage

```bash
bfs-figures figure-1
bfs-figures figure-1 D
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D")


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build Figure 1."""
    import matplotlib

    matplotlib.use("Agg")

    from bfs_figures.library.data import read_csv
    from bfs_figures.library.visualize.platform_outputs import platform_outputs
    from bfs_figures.library.visualize.platform_panels import (
        pipeline_overview,
        restoration_detail,
        throughput_comparison,
    )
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
    panel_a = pipeline_overview(
        output_path, figure_size=(mm(170.0), mm(32.0)), name="panel_a", **flags["A"]
    )
    panel_b = restoration_detail(
        output_path, figure_size=(mm(170.0), mm(72.0)), name="panel_b", **flags["B"]
    )
    panel_c = platform_outputs(
        output_path,
        figure_size=(mm(170.0), mm(134.0)),
        name="panel_c",
        tile_size_mm=40,
        row_gap_mm=3,
        title_pad_pt=1.5,
        header_offset_mm=3.5,
        **flags["C"],
    )
    panel_d = throughput_comparison(
        output_path,
        read_csv("performance/results.csv"),
        read_csv("performance/october_2026/results/comparisons.csv"),
        figure_size=(mm(168.0), mm(32.0)),
        name="panel_d",
        **flags["D"],
    )

    figure = build_figure_from_panels(
        [
            FigurePanel("A", panel_a, 2.0, 2.0),
            FigurePanel("B", panel_b, 2.0, 35.0),
            FigurePanel("C", panel_c, 2.0, 108.0),
            FigurePanel("D", panel_d, 2.0, 243.0),
        ],
        output_path / "figure_1",
        width="full",
        height_mm=279.0,
    )
    listing = ", ".join(f"{ext} {path.name}" for ext, path in sorted(figure.items()))
    return f"wrote {listing} into {output_path}"


if __name__ == "__main__":
    print(main())
