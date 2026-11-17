"""Submission Figure 2/3 pages from complete matched-cpdino reference tables.

Uses the same plotting primitives, native sections and geometry as the selected
23 September review pages. No acquisition files, masks or inference are rerun.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from bfs_figures.library.data import read_csv
from bfs_figures.library.visualize import cell_orthogonal, nuclear_orthogonal
from bfs_figures.library.visualize.finetune_panels import ap_vs_iou, metric_vs_x_by_power
from bfs_figures.library.visualize.segmentation_labels import (
    caption_lines,
    irradiance_title,
    save_caption,
)
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import (
    FigurePanel,
    build_empty_panel,
    build_figure_from_panels,
    parse_placeholder_panels,
    save_panel,
)
from bfs_figures.settings.style import use_crm_style

PANELS = ("A", "B", "C", "D", "E", "F")
MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
BASES = {
    2: "figure2_reference_options_2026-09-23/matched_cpdino",
    3: "figure3_reference_options_2026-09-23/matched_cpdino",
}
CNR_LIMITS = {2: {"high": (0, 13), "low": (0, 5)}, 3: {"high": (0, 8), "low": (0, 7)}}
DEPTH_ROWS = ("accuracy_vs_z_centroid_um", "mean_iou_vs_z_centroid_um")
CNR_ROWS = ("accuracy_vs_local_cnr", "mean_iou_vs_local_cnr")
ROW_LABELS = dict(
    zip(DEPTH_ROWS + CNR_ROWS, ["Recall at IoU ≥ 0.5", "Mean best-overlap IoU"] * 2, strict=True)
)


def load_scores(number):
    """Reject incomplete cohorts or an accidentally substituted scoring reference."""
    scores = read_csv(f"{BASES[number]}/stack_scores.csv")
    assert len(scores) == 400 and scores.figure.eq(number).all()
    assert scores.reference_option.eq("matched_cpdino").all()
    assert not scores.duplicated(["stack", "model", "input"]).any()
    assert set(scores.model) == set(MODELS)
    assert set(scores.power) == {"high", "low"}
    assert set(scores.input) == {"raw", "restored"}
    assert scores.groupby(["power", "model", "input"]).size().eq(25).all()
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    controls = scores[(scores.model == "cpdino") & (scores.input == "restored")]
    assert len(controls) == 50 and controls.self_reference.all()
    assert controls.reference_sha256.eq(controls.prediction_sha256).all()
    assert controls[["ap50", "recall05", "mean_best_iou"]].eq(1).all().all()
    return scores


def verify_image_identity(scores, info, reference_key):
    """Bind displayed reference and both CPSAM masks to the plotted comparisons."""
    rows = scores[scores["stack"] == info["scene"]]
    assert len(rows) == 8
    assert rows.reference_sha256.eq(info["sources"][reference_key]["sha256"]).all()
    for condition in ("raw", "restored"):
        row = rows[(rows.model == "cpsam") & (rows.input == condition)].iloc[0]
        assert row.prediction_sha256 == info["sources"][condition + "_pred"]["sha256"]


def reference_strip(out, number, *, width=168, name="reference_strip"):
    cp = "0" if number == 2 else "−6"
    text = f"Reference: matched restored cpdino, CP {cp}. Restored cpdino = self-comparison (1.0)."
    protocol = f"Predictions: 2× downsampled; CP {cp}; anisotropy 3.09; Z/XY smoothing 2/0"
    protocol += "; no cell-guided harmonization." if number == 2 else ""
    fig = plt.figure(figsize=(spec.mm_to_in(width), spec.mm_to_in(6)))
    for y, line in [(0.74, text), (0.24, protocol)]:
        fig.text(0.5, y, line, ha="center", va="center", fontsize=spec.FONTSIZE_MIN)
    path = save_panel(fig, out, name)
    plt.close(fig)
    return path


def render(number, out, include_panels=None):
    """Rebuild the selected pooled-CNR page under the standard figure filename."""
    use_crm_style()
    flags = parse_placeholder_panels(include_panels, PANELS)
    base = BASES[number]
    stem = "figure_2_nuclei" if number == 2 else "figure_3_cell_by_nuclei_expand"
    ap = read_csv(f"{base}/{stem}_ap.csv")
    curves = read_csv(f"{base}/{stem}_depth_and_cnr.csv")
    scores = load_scores(number)
    powers = {"high": 1820, "low": 224} if number == 2 else {"high": 1120, "low": 140}
    wavelength = 640 if number == 2 else 488
    cnr_limits = CNR_LIMITS[number]
    for power in powers:
        limits = cnr_limits[power] if isinstance(cnr_limits, dict) else cnr_limits
        displayed = curves[(curves.power == power) & curves.row.isin(CNR_ROWS)]
        assert displayed.x.between(*limits).all(), "CNR domain would hide plotted data"
    titles = {power: irradiance_title(power, value) for power, value in powers.items()}
    mm = spec.mm_to_in
    paths = {}
    for letter, power in [("A", "high"), ("B", "low")]:
        paths[letter] = ap_vs_iou(
            out,
            ap[ap.power == power],
            figure_size=(mm(84), mm(70)),
            letter=None,
            name="panel_" + letter.lower(),
            title=irradiance_title(power, powers[power], wavelength),
            show_reference=True,
            raw_markers=True,
            show_legend=letter == "A",
            score_grid_step=0.1,
            **flags[letter],
        )
    for letter, rows, xlabel in [
        ("C", DEPTH_ROWS, "Nuclear z-centroid (µm)" if number == 2 else "Cell z-centroid (µm)"),
        ("D", CNR_ROWS, "Local intrinsic CNR (raw image)"),
    ]:
        paths[letter] = metric_vs_x_by_power(
            out,
            curves,
            figure_size=(mm(168), mm(64)),
            rows=rows,
            row_labels=ROW_LABELS,
            x_label=xlabel,
            name="panel_" + letter.lower(),
            show_legend=letter == "C",
            score_grid_step=0.1,
            x_limits=cnr_limits if letter == "D" else (0, 110 if number == 2 else 130),
            x_tick_step=1 if letter == "D" else None,
            power_titles=titles,
            **flags[letter],
        )
    for letter, power in [("E", "high"), ("F", "low")]:
        name = "panel_" + letter.lower()
        if flags[letter]["placeholder"]:
            paths[letter] = build_empty_panel(
                out, name, "Whole-colony XY with native XZ/YZ sections", (mm(84), mm(64))
            )
        elif number == 2:
            views, info = nuclear_orthogonal.load_views(power)
            verify_image_identity(scores, info, "comparison")
            paths[letter], _ = nuclear_orthogonal.compact_panel(views, info, out, name)
        else:
            views, info = cell_orthogonal.load_views(power)
            verify_image_identity(scores, info, "new_cpdino")
            views = dict(views, comparison=views["new_cpdino"])
            paths[letter] = cell_orthogonal.image_panel(views, info, out, name)
    if number == 2:
        caption = save_caption(
            out,
            caption_lines(
                comparison="fine-tuned cpdino (restored, CP 0)",
                prediction_cp="0",
                xy_bar=20,
                processing="no cell-guided harmonization",
                plot_reference="magenta reference",
            ),
            name="shared_caption",
        )
    else:
        caption = cell_orthogonal.shared_caption(out, reference="matched_cpdino")
    strip = reference_strip(out, number)
    page = [
        FigurePanel(letter, paths[letter], x, y)
        for letter, x, y in [
            ("A", 2, 8),
            ("B", 88, 8),
            ("C", 2, 79),
            ("D", 2, 144),
            ("E", 2, 209),
            ("F", 88, 209),
        ]
    ]
    notes = [FigurePanel(None, strip, 2, 0), FigurePanel(None, caption, 2, 273)]
    page += notes if number == 2 else notes[::-1]
    return build_figure_from_panels(page, out / f"figure_{number}", width="full", height_mm=279)


def render_cell_montage(out):
    """Rebuild the matched Figure 3 E/F companion at all four saved depths."""
    use_crm_style()
    parse_placeholder_panels(None, ("E", "F"))
    scores = load_scores(3)
    panels = []
    for letter, power, y in [("E", "high", 8), ("F", "low", 110)]:
        views, info = cell_orthogonal.load_views(power)
        verify_image_identity(scores, info, "new_cpdino")
        views = dict(views, comparison=views["new_cpdino"])
        image = cell_orthogonal.image_panel(views, info, out, "enlarged_" + power, enlarged=True)
        panels.append(FigurePanel(letter, image, 2, y))
    caption = cell_orthogonal.shared_caption(
        out, width_mm=250, font_size=8, name="enlarged_caption", reference="matched_cpdino"
    )
    panels += [
        FigurePanel(None, caption, 2, 212),
        FigurePanel(None, reference_strip(out, 3, width=250, name="large_reference_strip"), 2, 0),
    ]
    return build_figure_from_panels(
        panels, out / "figure_3_montage", width=254, height_mm=220, artwork_profile="review"
    )
