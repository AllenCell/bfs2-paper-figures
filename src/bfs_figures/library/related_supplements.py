"""Journal-numbered companions linked to the current main figures."""

import shutil

import matplotlib

matplotlib.use("Agg")

from bfs_figures.library.data import read_csv
from bfs_figures.library.provenance import reset_reads, write_record
from bfs_figures.settings.panels import (
    FigurePanel,
    build_figure_from_panels,
    get_output_path,
    parse_placeholder_panels,
)
from bfs_figures.settings.style import use_crm_style


def render(number, workflow_file):
    use_crm_style(strict=True)
    reset_reads()
    out = get_output_path(workflow_file)
    stem = f"supp_figure_{number}"
    if number in (2, 4):
        from bfs_figures.library.visualize.alternative_model_montages import render as render_models

        return render_models(2 if number == 2 else 3, out, stem)
    if number in (3, 5):
        from bfs_figures.library.visualize.boundary_alignment_panels import render_v2

        outputs = render_v2(2 if number == 3 else 3, out, panel_d="offset", output_stem=stem)
        if number == 5:
            from bfs_figures.library.visualize.perimeter_human_panels import append_human_page

            return append_human_page(out, stem, outputs)
        return outputs
    if number in (8, 9):
        from bfs_figures.library.visualize.scaling_panels import (
            segmentation_scaling,
            tracking_scaling,
        )

        method, old = (
            (tracking_scaling, "tracking_scaling")
            if number == 8
            else (segmentation_scaling, "segmentation_scaling")
        )
        method(workflow_file)
        files = {}
        for suffix in (".pdf", ".svg", ".png"):
            source = out / (old + suffix)
            if source.exists():
                target = out / (stem + suffix)
                shutil.copy2(source, target)
                files[suffix] = target
        shutil.copy2(files[".pdf"], out / (stem + ".ai"))
        files[".ai"] = out / (stem + ".ai")
        if number == 8:
            from bfs_figures.library.visualize.tracking_ooc import append_cpu_page

            return append_cpu_page(out, stem)
        write_record(stem, out, files)
        return files
    if number == 7:
        return tracking_comparison(out, stem)
    panels = []
    if number == 1:
        from bfs_figures.library.visualize.label_free_structure import matched_views

        parse_placeholder_panels(None, ("A",))
        p = matched_views(out, figure_size=(170 / 25.4, 226 / 25.4))
        panels = [FigurePanel("A", p, 2, 5)]
        height = 234
    elif number == 6:
        from bfs_figures.library.visualize.ablation_overlays import load_example, stage_panel
        from bfs_figures.library.visualize.matched_ablation import check_coverage

        parse_placeholder_panels(None, ("A", "B", "C", "D"))
        scores = read_csv("figure4_ablation_2026-09-23/stack_scores.csv")
        check_coverage(scores)
        for i, (figure, power) in enumerate(((2, "high"), (2, "low"), (3, "high"), (3, "low"))):
            views, info = load_example(figure, power, scores)
            p = stage_panel(out, views, info, "panel_" + chr(97 + i), main_panel_label=False)
            panels.append(FigurePanel(chr(65 + i), p, 2, 3 + 43 * i))
        height = 176
    else:
        raise ValueError(number)
    if number == 6:
        import matplotlib.pyplot as plt

        from bfs_figures.settings.panels import save_panel

        fig = plt.figure(figsize=(168 / 25.4, 9 / 25.4))
        line1 = (
            "Magenta: restored fine-tuned cpdino; yellow: fine-tuned CPSAM "
            "at shown input. CP 0 nuclei / −6 cells."
        )
        line2 = (
            "White: coincidence; cyan: section guides. Bars: XY H2B 20 / CAAX 40 µm; XZ/YZ 10 µm."
        )
        fig.text(0.5, 0.72, line1, ha="center", fontsize=7)
        fig.text(0.5, 0.25, line2, ha="center", fontsize=7)
        foot = save_panel(fig, out, "caption_key")
        plt.close(fig)
        panels.append(FigurePanel("", foot, 2, height))
        height += 11
    return build_figure_from_panels(panels, out / stem, width="full", height_mm=height)


def tracking_comparison(out, stem):
    from bfs_figures.library.visualize.ctc_detail import render

    return render(out, stem)
