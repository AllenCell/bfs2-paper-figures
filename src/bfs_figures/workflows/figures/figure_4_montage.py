"""**Figure 4G/H enlarged companion**. Native four-stage overlays at both irradiances

#review-companion #ablation #h2b #caax

## Legend

Four cumulative preprocessing stages are shown for the same H2B and CAAX examples
as Figures 2–4. Rows show high-irradiance H2B F2-H-S24 (1820 mW/cm², z=85 µm),
low-irradiance H2B F2-L-S21 (224 mW/cm², z=85 µm), high-irradiance CAAX F3-H-S00
(1120 mW/cm², z=95 µm), and low-irradiance CAAX F3-L-S00 (140 mW/cm², z=95 µm).
Columns show raw, black-reference subtraction, plus z-attenuation correction,
and plus denoising. Magenta is the fixed restored fine-tuned cpdino reference;
yellow is fine-tuned CPSAM evaluated on that stage; white is coincident contours.
Nuclear CP is 0 and cell CP is −6. Contours are unsmoothed vector paths on native pixel interfaces. Native single-plane XY views show the whole
colony, with XZ/YZ details at the same marked coordinates in every stage. Cyan
marks section locations. Eligibility is applied to full 3D labels before slicing.
Scale bars: H2B XY 20 µm; CAAX XY 40 µm; all XZ/YZ 10 µm. Stage-specific contrast
windows are the same as Figure 4 and support boundary inspection rather than
quantifying intensity gain. The comparisons measure agreement with model-derived
references. See the [Figure 4 methods](https://github.com/AllenCell/bfs2-paper-figures/blob/main/docs/figure4-evaluation-methods.md)
for the full protocol, scoring definitions, spatial selection and source bindings. The enlarged companion preserves all four
irradiance/compartment examples without shrinking the main-page images.

## Example usage

```bash
bfs-figures figure-4-montage
bfs-figures publish-figures figure-4-montage
```
"""

from __future__ import annotations


def main() -> str:
    import matplotlib

    matplotlib.use("Agg")
    from bfs_figures.library.data import read_csv
    from bfs_figures.library.visualize.ablation_overlays import caption, load_example, stage_panel
    from bfs_figures.library.visualize.matched_ablation import check_coverage
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_figure_from_panels,
        get_output_path,
        parse_placeholder_panels,
    )
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    parse_placeholder_panels(None, ("A", "B", "C", "D"))
    out = get_output_path(__file__)
    scores = read_csv("figure4_ablation_2026-09-23/stack_scores.csv")
    check_coverage(scores)
    panels = []
    for letter, figure, power, y in [
        ("A", 2, "high", 2),
        ("B", 2, "low", 58),
        ("C", 3, "high", 114),
        ("D", 3, "low", 170),
    ]:
        views, info = load_example(figure, power, scores)
        path = stage_panel(out / "panels", views, info, "panel_" + letter.lower(), enlarged=True)
        panels.append(FigurePanel(letter, path, 2, y))
    panels.append(FigurePanel(None, caption(out / "panels", width=250), 2, 227))
    files = build_figure_from_panels(
        panels, out / "figure_4_montage", width=254, height_mm=237, artwork_profile="review"
    )
    return "wrote " + ", ".join(str(p) for p in files.values())


if __name__ == "__main__":
    print(main())
