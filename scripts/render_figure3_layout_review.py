"""Render two Figure 3 layout choices and native membrane comparison companions.

Uses committed scoring tables and lossless sections; no acquisition drive or inference.
The canonical Figure 3 is preserved until the author selects a layout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pypdfium2 as pdfium

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import reset_reads
from bfs_figures.library.visualize.caax_panels import accuracy_vs_cnr_by_power
from bfs_figures.library.visualize.cell_orthogonal import image_panel, load_views, shared_caption
from bfs_figures.library.visualize.finetune_panels import (
    _model_legend,
    ap_vs_iou,
    metric_vs_x_by_power,
)
from bfs_figures.library.visualize.nuclear_orthogonal import extent, overlay
from bfs_figures.library.visualize.segmentation_labels import irradiance_title
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import (
    PT_PER_MM,
    FigurePanel,
    _assemble_pdf,
    build_figure_from_panels,
    save_panel,
)
from bfs_figures.settings.style import use_crm_style

MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
BASE = "matched_benchmark_complete_2026-09-22"
ROWS = {
    "accuracy_vs_z_centroid_um": "Recall at IoU ≥ 0.5",
    "mean_iou_vs_z_centroid_um": "Mean best-overlap IoU",
    "accuracy_vs_local_cnr": "Recall at IoU ≥ 0.5",
    "mean_iou_vs_local_cnr": "Mean best-overlap IoU",
}


def assemble_review(panels, output, *, width, height_mm):
    """Compose a taller diagnostic PDF without changing journal-export constraints."""
    if height_mm <= spec.MAX_PAGE_IN[1] * spec.MM_PER_INCH:
        return build_figure_from_panels(panels, output, width=width, height_mm=height_mm)
    from pypdf import PdfReader

    width_mm = spec.COLUMN_WIDTHS_MM[width] if isinstance(width, str) else float(width)
    panels = list(panels)
    for panel in panels:
        page = PdfReader(panel.path.with_suffix(".pdf")).pages[0]
        right = panel.x_mm + float(page.mediabox.width) / PT_PER_MM
        bottom = panel.y_mm + float(page.mediabox.height) / PT_PER_MM
        if min(panel.x_mm, panel.y_mm) < 0 or right > width_mm + 0.1 or bottom > height_mm + 0.1:
            raise ValueError(f"Review panel extends beyond the page: {panel.path.name}")
    pdf = _assemble_pdf(
        panels,
        output.with_suffix(".pdf"),
        page_w_pt=width_mm * PT_PER_MM,
        page_h_pt=height_mm * PT_PER_MM,
    )
    return {"pdf": pdf}


def preview(path):
    with pdfium.PdfDocument(path) as doc:
        page = doc[0]
        im = page.render(scale=1400 / page.get_width()).to_pil().convert("RGB")
        im.save(path.with_suffix(".png"))


def compare_reference(views, info, out):
    dz, dy, dx = info["spacing_zyx_um"]
    for index in (0, 3):
        s = info["sections"][index]
        z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
        extents = {
            "xy": extent(x0, x1, y0, y1, dx, dy),
            "xz": extent(x0, x1, z0, z1, dx, dz),
            "yz": extent(y0, y1, z0, z1, dy, dz),
        }
        fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
        columns = [
            ("image", "Restored CAAX"),
            ("comparison", "Fixed cpdino reference\nHistorical CP unrecorded"),
            ("new_cpdino", "New fine-tuned cpdino\nCP −6; harmonized"),
            ("restored_pred", "New fine-tuned CPSAM\nCP −6; harmonized"),
        ]
        for row, view in enumerate(("xy", "xz", "yz")):
            image = views["restored"][index][view]
            if view == "xy":
                image = image[y0:y1, x0:x1]
            for col, (key, title) in enumerate(columns):
                masks = (
                    np.zeros_like(image, dtype=np.uint16)
                    if key == "image"
                    else views[key][index][view]
                )
                if view == "xy" and key != "image":
                    masks = masks[y0:y1, x0:x1]
                zero = np.zeros_like(masks)
                rgb = overlay(
                    image,
                    masks if key == "comparison" else zero,
                    masks if key != "comparison" else zero,
                    info["image_limits"]["restored"],
                )
                ax = axes[row, col]
                ax.imshow(rgb, extent=extents[view], interpolation="nearest")
                ax.set_aspect("equal")
                if row == 0:
                    ax.set_title(title, fontsize=9)
                if col == 0:
                    ax.set_ylabel(view + " (µm)", fontsize=9)
                ax.tick_params(labelsize=7)
        fig.suptitle(
            f"{info['scene']} · 488 nm: {info['irradiance_mW_cm2']} mW/cm² · "
            f"same cell at z={s['z'] * dz:g} µm",
            fontsize=11,
        )
        fig.text(
            0.5,
            0.015,
            "Native single planes. Same image, coordinates and contrast in every column. "
            "Selection uses reference location, not model agreement.",
            ha="center",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.955))
        target = out / f"reference_comparison_{info['scene']}_z{s['z'] * dz:g}.pdf"
        fig.savefig(target, dpi=350, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
        preview(target)


def reference_strip(
    out, reference, *, width=168, name="reference_strip", short=False, historical_cp=None
):
    if reference == "historical":
        text = "Reference: historical fine-tuned cpdino (original settings)"
        if short:
            text = "Historical cpdino reference"
        if historical_cp is not None:
            text = (
                f"Historical cpdino; CP {historical_cp:g} reconstructed"
                if short
                else f"Reference: historical fine-tuned cpdino, CP {historical_cp:g} "
                "(reconstructed from archived code)."
            )
    else:
        text = "Reference: matched restored cpdino, CP −6. Restored cpdino = self-comparison (1.0)."
        if short:
            text = "New cpdino reference; restored cpdino = self-comparison"
    protocol = "Predictions: 2× downsampled; CP −6; anisotropy 3.09"
    if not short:
        protocol += "; Z/XY smoothing 2/0"
    fig = plt.figure(figsize=(spec.mm_to_in(width), spec.mm_to_in(6)))
    fig.text(0.5, 0.74, text, ha="center", va="center", fontsize=6)
    fig.text(0.5, 0.24, protocol, ha="center", va="center", fontsize=6)
    path = save_panel(fig, out, name)
    plt.close(fig)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("reviews/figure3-layout/2026-09-23"))
    p.add_argument("--reference", choices=("historical", "matched_cpdino"), default="historical")
    p.add_argument("--tables", default=BASE)
    p.add_argument("--axis-domains", type=Path)
    p.add_argument("--label-reference", action="store_true")
    p.add_argument("--individual-plots", action="store_true")
    p.add_argument("--skip-reference-comparisons", action="store_true")
    args = p.parse_args(argv)
    if args.reference == "matched_cpdino":
        assert args.tables != BASE, "New-reference plots require their separately scored tables"
        assert args.label_reference, "Self-reference must be labeled on the figure"
        assert args.output != Path("reviews/figure3-layout/2026-09-23")
    domains = json.loads(args.axis_domains.read_text()) if args.axis_domains else {}
    historical_cp = None
    if args.reference == "historical" and args.label_reference:
        evidence = json.loads(
            (DATA_DIR / "figure3_cp_provenance_2026-09-23/code_default_evidence.json").read_text()
        )
        historical_cp = evidence["historical_cp_reconstructed"]
        assert evidence["archived_eval_script_matches_commit"]
    offset = 6 if args.label_reference else 0
    columns = domains.get("depth_band_power_columns", False)
    band_height = 120 if columns else 64
    detail_height = 144 if columns else 100
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    use_crm_style()
    reset_reads()
    a = read_csv(f"{args.tables}/figure_3_cell_by_nuclei_expand_ap.csv")
    curves = read_csv(f"{args.tables}/figure_3_cell_by_nuclei_expand_depth_and_cnr.csv")
    facets = read_csv(f"{args.tables}/figure_3_cell_by_nuclei_expand_cnr_depth_facets.csv")
    mm = spec.mm_to_in
    panels = out / "panels"
    paths = {}
    for letter, power, irradiance in [("A", "high", 1120), ("B", "low", 140)]:
        paths[letter] = ap_vs_iou(
            panels,
            a[a.power == power],
            figure_size=(mm(84), mm(70)),
            letter=None,
            name="panel_" + letter.lower(),
            title=irradiance_title(power, irradiance, 488),
            show_reference=True,
            show_legend=letter == "A",
            raw_markers=True,
            score_grid_step=0.1,
        )
    for letter, rows, label, limits in [
        (
            "C",
            ("accuracy_vs_z_centroid_um", "mean_iou_vs_z_centroid_um"),
            "Cell z-centroid (µm)",
            domains.get("depth", (0, 130)),
        ),
        (
            "D",
            ("accuracy_vs_local_cnr", "mean_iou_vs_local_cnr"),
            "Local intrinsic CNR (raw image)",
            domains.get("cnr_by_reference", {}).get(args.reference, domains.get("cnr", (0, 9))),
        ),
    ]:
        paths[letter] = metric_vs_x_by_power(
            panels,
            curves,
            figure_size=(mm(168), mm(64)),
            rows=rows,
            row_labels=ROWS,
            x_label=label,
            name="panel_" + letter.lower(),
            x_limits=limits,
            x_tick_step=domains.get("cnr_tick_step") if letter == "D" else None,
            show_legend=letter == "C",
            score_grid_step=0.1,
            power_titles={
                "high": "High irradiance: 1120 mW/cm²",
                "low": "Low irradiance: 140 mW/cm²",
            },
        )
    band_limits = {
        band: (0, float(df.bin_center.max()) + 0.25) for band, df in facets.groupby("depth_band_um")
    }
    band_limits = domains.get("depth_bands", band_limits)
    split = accuracy_vs_cnr_by_power(
        panels,
        facets,
        figure_size=(mm(168), mm(band_height)),
        power_columns=columns,
        x_tick_step=domains.get("cnr_tick_step"),
        name="panel_d_depth_bands",
        models=MODELS,
        x_limits_by_band=band_limits,
        score_grid_step=0.1,
        power_labels={"high": "High irradiance: 1120 mW/cm²", "low": "Low irradiance: 140 mW/cm²"},
    )
    enlarged = []
    for letter, power in [("E", "high"), ("F", "low")]:
        views, info = load_views(power)
        if not args.skip_reference_comparisons:
            compare_reference(views, info, out)
        if args.reference == "matched_cpdino":
            views = dict(views, comparison=views["new_cpdino"])
            scores = read_csv(f"{args.tables}/stack_scores.csv")
            current = scores[scores["stack"] == info["scene"]]
            assert len(current) == 8
            assert current.reference_sha256.eq(info["sources"]["new_cpdino"]["sha256"]).all()
        paths[letter] = image_panel(views, info, panels, "panel_" + letter.lower())
        enlarged.append(image_panel(views, info, panels, "enlarged_" + power, enlarged=True))
    caption = shared_caption(panels, reference=args.reference, historical_cp=historical_cp)
    for option, d in [("option_a_figure2_layout", paths["D"]), ("option_b_depth_bands", split)]:
        chosen = paths | {"D": d}
        extra_height = band_height - 64 if option == "option_b_depth_bands" else 0
        compact_gaps = 1 if args.label_reference else 0
        page = [
            FigurePanel(k, chosen[k], x, y + offset)
            for k, x, y in [
                ("A", 2, 2),
                ("B", 88, 2),
                ("C", 2, 74 - compact_gaps),
                ("D", 2, 140 - 2 * compact_gaps),
                ("E", 2, 206 - 3 * compact_gaps + extra_height),
                ("F", 88, 206 - 3 * compact_gaps + extra_height),
            ]
        ]
        page.append(FigurePanel(None, caption, 2, 270 - 3 * compact_gaps + offset + extra_height))
        if offset:
            page.append(
                FigurePanel(
                    None, reference_strip(panels, args.reference, historical_cp=historical_cp), 2, 0
                )
            )
        files = assemble_review(
            page,
            out / f"figure_3_{option}",
            width="full",
            height_mm=276 - 3 * compact_gaps + offset + extra_height,
        )
        preview(files["pdf"])
    files = build_figure_from_panels(
        [
            FigurePanel("E", enlarged[0], 2, 2 + offset),
            FigurePanel("F", enlarged[1], 2, 104 + offset),
            FigurePanel(
                None,
                shared_caption(
                    panels,
                    width_mm=250,
                    font_size=8,
                    name="enlarged_caption",
                    reference=args.reference,
                    historical_cp=historical_cp,
                ),
                2,
                206 + offset,
            ),
            *(
                [
                    FigurePanel(
                        None,
                        reference_strip(
                            panels,
                            args.reference,
                            width=250,
                            name="large_reference_strip",
                            historical_cp=historical_cp,
                        ),
                        2,
                        0,
                    )
                ]
                if offset
                else []
            ),
        ],
        out / "figure_3_all_depths_orthogonal",
        width=254,
        height_mm=214 + offset,
    )
    preview(files["pdf"])
    detail = accuracy_vs_cnr_by_power(
        panels,
        facets,
        figure_size=(mm(168), mm(detail_height)),
        power_columns=columns,
        x_tick_step=domains.get("cnr_tick_step"),
        name="depth_band_companion",
        models=MODELS,
        x_limits_by_band=band_limits,
        score_grid_step=0.1,
        power_labels={"high": "High irradiance: 1120 mW/cm²", "low": "Low irradiance: 140 mW/cm²"},
    )
    legend_fig, legend_ax = plt.subplots(figsize=(mm(168), mm(18)))
    legend_ax.set_axis_off()
    _model_legend(legend_ax, models=MODELS, loc="center", ncols=2, columnspacing=1.5)
    legend_path = save_panel(legend_fig, panels, "depth_companion_legend")
    plt.close(legend_fig)
    files = build_figure_from_panels(
        [
            FigurePanel("D", detail, 2, 2 + offset),
            FigurePanel(None, legend_path, 2, detail_height + 4 + offset),
            *(
                [
                    FigurePanel(
                        None,
                        reference_strip(panels, args.reference, historical_cp=historical_cp),
                        2,
                        0,
                    )
                ]
                if offset
                else []
            ),
        ],
        out / "figure_3_depth_band_companion",
        width="full",
        height_mm=detail_height + 24 + offset,
    )
    preview(files["pdf"])
    if args.individual_plots:
        individual = out / "individual_plots"
        individual.mkdir(exist_ok=True)
        for letter, name, path, width, height in [
            ("A", "A_high_AP", paths["A"], 84, 70),
            ("B", "B_low_AP", paths["B"], 84, 70),
            ("C", "C_depth_recall_IoU", paths["C"], 168, 64),
            ("D", "D_pooled_CNR_recall_IoU", paths["D"], 168, 64),
            ("D", "D_four_depth_CNR_bands", split, 168, band_height),
        ]:
            parts = [FigurePanel(letter, path, 2, 8)]
            strip = reference_strip(
                panels,
                args.reference,
                width=width,
                name=name + "_reference",
                short=width == 84,
                historical_cp=historical_cp,
            )
            parts.append(FigurePanel(None, strip, 2, 0))
            add_legend = letter in ("B", "D")
            if add_legend:
                fig, ax = plt.subplots(figsize=(mm(width), mm(20)))
                ax.set_axis_off()
                _model_legend(ax, models=MODELS, loc="center", ncols=2, columnspacing=1.2)
                key = save_panel(fig, panels, name + "_legend")
                plt.close(fig)
                parts.append(FigurePanel(None, key, 2, height + 9))
            files = build_figure_from_panels(
                parts,
                individual / name,
                width=width + 4,
                height_mm=height + 10 + (20 if add_legend else 0),
            )
            preview(files["pdf"])
    record = dict(
        quantitative_variant="cell_by_nuclei_expand",
        inference_run=False,
        reference_changed=args.reference == "matched_cpdino",
        reference_option=args.reference,
        historical_cp_reconstructed=historical_cp,
        historical_cp_provenance_sha256=(
            hashlib.sha256(
                (
                    DATA_DIR / "figure3_cp_provenance_2026-09-23/code_default_evidence.json"
                ).read_bytes()
            ).hexdigest()
            if historical_cp is not None
            else None
        ),
        reference_labels_and_cnr_recomputed=args.reference == "matched_cpdino",
        axis_domains=domains,
        depth_band_power_columns=columns,
        depth_band_height_mm=band_height,
        predictions_downsample=2,
        native_resolution_controls_included=False,
        self_comparison=("cpdino restored" if args.reference == "matched_cpdino" else None),
        pooled_cnr_limits=domains.get("cnr_by_reference", {}).get(
            args.reference, domains.get("cnr", [0, 9])
        ),
        inter_annotator_ap50=0.743,
        inter_annotator_scope=(
            "Context from separate 2D Cellpose-SAM benchmark; not matched 3D human accuracy"
        ),
        score_grid=0.1,
        score_limits=[0, 1],
        main_xy_depths_um=[15, 95],
        companion_xy_depths_um=[15, 45, 75, 95],
        current_canonical_unchanged=True,
        portable_metadata_sha256=hashlib.sha256(
            Path("data/figure3_matched_review/metadata.json").read_bytes()
        ).hexdigest(),
        source_code_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path("scripts/render_figure3_layout_review.py"),
                *Path("src/bfs_figures/library/visualize").glob("*orthogonal.py"),
                Path("src/bfs_figures/library/visualize/finetune_panels.py"),
                Path("src/bfs_figures/library/visualize/caax_panels.py"),
                Path("src/bfs_figures/library/visualize/segmentation_labels.py"),
            ]
        },
        input_tables={
            str(x): hashlib.sha256(x.read_bytes()).hexdigest()
            for x in Path("data", args.tables).glob("figure_3_cell_by_nuclei_expand_*.csv")
        },
        outputs={
            str(x.relative_to(out)): hashlib.sha256(x.read_bytes()).hexdigest()
            for x in list(out.glob("*.pdf")) + list((out / "individual_plots").glob("*.pdf"))
        },
    )
    (out / "review_provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Rendered both layouts, orthogonal montage, depth-band panel and requested comparisons.")


if __name__ == "__main__":
    main()
