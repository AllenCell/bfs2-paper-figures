"""**Figure S13**. Depth-attenuation exponential fits

#supp-figure

Related to Figures 1 and 4.

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | H2B signal statistic, saved exponential fit and resulting gain against depth | one low-irradiance scene, measured from released voxels |
| B | CAAX signal statistic, saved exponential fit and resulting gain against depth | same scene |
| C | Fitted decay of every scene, relative to its first fitted plane | 100 saved fits, models only |
| D | Fitted half-depth by channel and irradiance | 25 scenes per group |

## Legend

**Figure S13. Depth-attenuation exponential fits, related to Figures 1 and 4.**
**(A, B)** Signal against depth in one low-irradiance scene (scene S21 of acquisition 3500008568, the volume shown in Figure 1B), for H2B at 640 nm (A) and CAAX at 488 nm (B). Upper plots: circles show the signal statistic that BFS2 fits, the 99.5th minus the 10th percentile of each black-reference-subtracted plane, recomputed from the released volume, which keeps every second plane and every second pixel (111 planes). The coloured line is the exponential that BFS2 saved for that scene and channel, I(z) ∝ exp(−αz); on the logarithmic axis it is a straight line. It runs from the first fitted plane (dotted line), where the signal peaks, to the last plane of the stack. The dashed line is the target, the 60th percentile of the statistic. Over the fitted planes the saved fit accounts for 96% of the variance of the log statistic in both channels (R² 0.962 for H2B, 0.960 for CAAX), with half-depths of 82.6 and 34.3 µm. Lower plots: the resulting gain. The line is the gain the fit implies, the target divided by the fitted signal and never less than 1, so amplification begins where the fit falls below the target (48.7 µm for H2B, 42.6 µm for CAAX). Circles are the gain that was applied, recovered from the released voxels before and after correction and drawn every 4 µm. The implied gain lies within the recovered bounds in all 111 planes of both channels and reaches 1.67-fold (H2B) and 3.90-fold (CAAX) at the deepest plane. **(C)** The fitted decay of every scene. Each line is one saved fit relative to its value at the first fitted plane, drawn to the last plane of its stack, for 25 high-irradiance scenes (acquisition 3500008161) and 25 low-irradiance scenes (acquisition 3500008568) per channel, 100 fits in all. The dotted line marks one half. **(D)** Half-depth, ln 2/α, of the same 100 fits. Bars and numbers are medians of 25 scenes: 28.0 µm for CAAX and 38.1 µm for H2B at high irradiance, and 31.0 and 68.7 µm at low irradiance. Depth is the plane index multiplied by the 0.5 µm axial step. Measured points exist for the one scene whose voxels are released; C and D show fitted models only. The fits describe the pipeline's background-subtracted intensity statistic, which also falls where the specimen thins, and are not optical attenuation coefficients.

## Example usage

```bash
bfs-figures supp-figure-13
bfs-figures supp-figure-13 C D   # the saved fits alone, without reading the volumes
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D")
STEM = "supp_figure_13"
EXAMPLE_CHANNELS = {"A": "C1", "B": "C0"}
ROW_1_MM, ROW_2_MM = 2.0, 80.0
EXAMPLE_SIZE_MM = (85.0, 76.0)
DECAY_SIZE_MM = (100.0, 62.0)
HALF_DEPTH_SIZE_MM = (70.0, 62.0)
HEIGHT_MM = 144.0


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build Figure S13 from the saved fits and the one scene released as voxels."""
    import matplotlib

    matplotlib.use("Agg")

    from bfs_figures.library.attenuation_fits import example_profile, load_fits
    from bfs_figures.library.visualize.attenuation_panels import (
        decay_panel,
        example_panel,
        half_depth_panel,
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
    fits = load_fits()
    panels = []
    for column, (letter, channel) in enumerate(EXAMPLE_CHANNELS.items()):
        placeholder = flags[letter]["placeholder"]
        panels.append(
            FigurePanel(
                letter,
                example_panel(
                    output_path,
                    None if placeholder else example_profile(fits, channel),
                    channel=channel,
                    figure_size=(mm(EXAMPLE_SIZE_MM[0]), mm(EXAMPLE_SIZE_MM[1])),
                    name=f"panel_{letter.lower()}",
                    placeholder=placeholder,
                ),
                2.0 + column * (EXAMPLE_SIZE_MM[0] + 1.0),
                ROW_1_MM,
            )
        )
    panels.append(
        FigurePanel(
            "C",
            decay_panel(
                output_path,
                fits,
                figure_size=(mm(DECAY_SIZE_MM[0]), mm(DECAY_SIZE_MM[1])),
                name="panel_c",
                **flags["C"],
            ),
            2.0,
            ROW_2_MM,
        )
    )
    panels.append(
        FigurePanel(
            "D",
            half_depth_panel(
                output_path,
                fits,
                figure_size=(mm(HALF_DEPTH_SIZE_MM[0]), mm(HALF_DEPTH_SIZE_MM[1])),
                name="panel_d",
                **flags["D"],
            ),
            2.0 + DECAY_SIZE_MM[0],
            ROW_2_MM,
        )
    )
    figure = build_figure_from_panels(panels, output_path / STEM, width="full", height_mm=HEIGHT_MM)
    return f"wrote {', '.join(sorted(figure))} into {output_path}"


if __name__ == "__main__":
    print(main())
