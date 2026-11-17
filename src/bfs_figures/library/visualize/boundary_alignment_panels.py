"""Figures S7/S8: reference-free boundary validation on the matched subset.

Panels A and B reuse ``metric_vs_x_by_power`` with the x variables, limits, bins
and tick steps of Figures 2C/2D and 3C/3D, so each curve can be read against the
matching accuracy curve without the axes changing; panel D's scatter uses the same
CNR limits.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.finetune_panels import (
    CONDITION_LINESTYLES,
    CONDITIONS,
    MODEL_ORDER,
    _tidy,
    margin_label,
    metric_vs_x_by_power,
)
from bfs_figures.library.visualize.matched_reference import CNR_LIMITS
from bfs_figures.library.visualize.segmentation_labels import irradiance_title
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import GRID, INK, MODEL_COLORS, MUTED
from bfs_figures.settings.panels import (
    FigurePanel,
    build_figure_from_panels,
    figure_panel,
    parse_placeholder_panels,
    save_panel,
)
from bfs_figures.settings.style import use_crm_style

PANELS = ("A", "B", "C", "D", "E")
BASE = "boundary_alignment_2026-09-28/figure{number}"
ROW_LABELS = {
    "alignment_vs_z_centroid_um": "Alignment score\n(own input)",
    "alignment_vs_local_cnr": "Alignment score\n(own input)",
    "abs_offset_lateral_vs_z_centroid_um": "Lateral |offset|\nto edge (µm)",
    "abs_offset_lateral_vs_local_cnr": "Lateral |offset|\nto edge (µm)",
    "alignment_vs_sa_v_ratio": "Alignment score\n(own input)",
}
# rows scored on each mask's own input image (raw masks on the raw image) versus rows
# scored on the restored-image gradient (placement against the best available edges)
OWN_INPUT_ROWS = (
    "alignment_vs_z_centroid_um",
    "alignment_vs_local_cnr",
    "alignment_vs_sa_v_ratio",
)
# The same values Figures 2 and 3 pass (library/visualize/matched_reference.render)
POWERS = {2: {"high": 1820, "low": 224}, 3: {"high": 1120, "low": 140}}
WAVELENGTH = {2: 640, 3: 488}
DEPTH_LIMITS = {2: (0, 110), 3: (0, 130)}
DEPTH_LABEL = {2: "Nuclear z-centroid (µm)", 3: "Cell z-centroid (µm)"}
OBJECT = {2: "nucleus", 3: "cell"}
HEIGHTS_MM = {"A": 50, "B": 50, "C": 30, "D": 56, "E": 78}
SA_V_LIMITS = (1.0, 1.6)  # x of panel C; SA:V bins run 0.95-1.6
# y ranges sized to each figure's data so raw and restored separate: they hold every
# bin median and the medians' interquartile bands except the top of two CAAX bands
ALIGNMENT_Y = {2: (0.0, 3.0, 0.5), 3: (0.0, 4.0, 1.0)}
SCATTER_Y = {2: (0.0, 3.5, 0.5), 3: (0.0, 5.0, 1.0)}  # ~99th percentile of objects
CUBE_SA_V = 1.24  # a cube's area over that of the sphere of its volume


def psf_lines(number):
    """Lateral and axial FWHM (um) recorded with the tables."""
    path = DATA_DIR / BASE.format(number=number) / "provenance.json"
    record_read(path)
    psf = json.loads(path.read_text())["psf_fwhm_um"]
    return psf["lateral"], psf["axial"]


def y_axes(number):
    lateral, _ = psf_lines(number)
    alignment = (*ALIGNMENT_Y[number], 1.0)
    offset = (0.0, 0.6, 0.1, [(lateral, None)])
    return {
        "alignment_vs_z_centroid_um": alignment,
        "alignment_vs_local_cnr": alignment,
        "alignment_vs_sa_v_ratio": alignment,
        "abs_offset_lateral_vs_z_centroid_um": offset,
        "abs_offset_lateral_vs_local_cnr": offset,
    }


def violin_rows(number):
    lateral, axial = psf_lines(number)
    obj = OBJECT[number]
    lat = [(lateral, None)]
    sa_v_label = f"SA:V / own ellipsoid\nper {obj}"
    if number == 2:
        return [
            (
                "no_abs_offset_lateral_median_um",
                f"Lateral |offset|\nper {obj} (µm)",
                (0.0, 0.6, 0.1),
                lat,
            ),
            (
                "no_abs_offset_axial_median_um",
                f"Axial |offset|\nper {obj} (µm)",
                (0.0, 1.25, 0.25),
                [(axial, None)],
            ),
            ("sa_v_ratio", sa_v_label, (1.0, 2.4, 0.2), []),  # clips 1.5% of low-irradiance raw
        ]
    return [
        (
            "no_abs_offset_shared_median_um",
            "Shared-wall\n|offset| (µm)",
            (0.0, 0.6, 0.1),
            lat,
        ),
        (
            "no_offset_exterior_median_um",
            "Exterior-face\nsigned offset (µm)",
            (-1.25, 0.5, 0.25),
            [],
        ),
        ("sa_v_ratio", sa_v_label, (1.0, 1.6, 0.1), [(CUBE_SA_V, "dotted")]),
    ]


def select_rows(curves):
    """Alignment rows from own-input scoring; offset rows from the restored image.

    No fallback: plotting restored-image scores under an "own input" label would
    silently change what the panel means.
    """
    missing = {"own_input", "restored_image"} - set(curves.scoring)
    if missing:
        raise SystemExit(
            f"curves.csv lacks {sorted(missing)} scoring; rerun `bfs-figures boundary-alignment`"
        )
    is_own_row = curves.row.isin(OWN_INPUT_ROWS)
    return curves[
        (is_own_row & (curves.scoring == "own_input"))
        | (~is_own_row & (curves.scoring == "restored_image"))
    ]


@figure_panel("Per-object boundary offsets by model and input")
def object_distributions(
    output_path,
    objects,
    *,
    figure_size,
    name,
    titles,
    rows,
    fwhm,
    ref_style=None,
    allow_clipping=False,
):
    """Violin of every object's value per model; open = raw, filled = restored input.

    ``rows`` is a sequence of (object column, y label, (low, high, step), [(y, label)]);
    a reference labelled ``"dotted"`` is drawn dotted and unlabelled (the legend
    explains it).
    Each object contributes its own per-object median; the bar marks the interquartile
    range and the dot the median over objects. Only paired objects (scored on both
    inputs) are shown, so raw and restored describe the same objects.
    """
    fig, axes = plt.subplots(len(rows), 2, figsize=figure_size, sharey="row", squeeze=False)
    for ri, (column, ylabel, (low, high, step), refs) in enumerate(rows):
        for col, (power, title) in enumerate(titles.items()):
            ax = axes[ri, col]
            for i, model in enumerate(MODEL_ORDER):
                for j, condition in enumerate(CONDITIONS[::-1]):  # raw left, restored right
                    values = objects.loc[
                        (objects.power == power)
                        & (objects.model == model)
                        & (objects.condition == condition),
                        column,
                    ].dropna()
                    if len(values) < 2:
                        continue
                    if not allow_clipping and (values.min() < low or values.max() > high):
                        raise ValueError(
                            f"Distribution would be clipped: {column}, {power}, {model}"
                        )
                    x = i + (j - 0.5) * 0.36
                    raw = condition == "raw"
                    parts = ax.violinplot(values, positions=[x], widths=0.32, showextrema=False)
                    for body in parts["bodies"]:
                        body.set_zorder(2)  # above the reference lines
                        body.set_facecolor("white" if raw else MODEL_COLORS[model])
                        body.set_edgecolor(MODEL_COLORS[model])
                        body.set_linewidth(0.6)
                        body.set_alpha(1.0 if raw else 0.55)
                    q1, med, q3 = np.percentile(values, [25, 50, 75])
                    ax.plot(
                        [x, x], [q1, q3], color=INK, linewidth=1.0, solid_capstyle="butt", zorder=3
                    )
                    ax.plot(
                        x,
                        med,
                        marker="o",
                        markersize=2.5,
                        color="white",
                        markeredgecolor=INK,
                        markeredgewidth=0.6,
                        linestyle="none",
                        zorder=4,
                    )
            if low < 0:
                ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
            for level, label in refs:
                dotted = label == "dotted"
                ax.axhline(
                    level,
                    **(
                        {
                            "color": MUTED,
                            "linewidth": 0.8,
                            "linestyle": (0, (0.5, 1.5)),
                            "zorder": 0,
                        }
                        if dotted
                        else (
                            ref_style
                            or {
                                "color": GRID,
                                "linewidth": 0.8,
                                "linestyle": (0, (2, 2)),
                                "zorder": 0,
                            }
                        )
                    ),
                )
                if label and not dotted and ref_style:
                    if col == 1:  # right margin, off the violins
                        margin_label(ax, level, label, ref_style["color"])
                elif label and not dotted and col == 1:
                    ax.text(
                        0.99,
                        level,
                        label,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="bottom",
                        color=MUTED,
                        fontsize=spec.FONTSIZE_MIN,
                        zorder=5,
                    )
            ax.set_xticks(range(len(MODEL_ORDER)), MODEL_ORDER)
            ax.set_xlim(-0.5, len(MODEL_ORDER) - 0.5)
            ax.set_ylim(low, high)
            ax.set_yticks(np.round(np.arange(low, high + 1e-9, step), 3))
            if ri == 0:
                ax.set_title(title)
            if ri < len(rows) - 1:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(ylabel)
            _tidy(ax)
    handles = [Line2D([], [], color=MODEL_COLORS[m], linewidth=1.2, label=m) for m in MODEL_ORDER]
    handles += [
        Line2D(
            [],
            [],
            color=INK,
            linestyle="-",
            marker="s",
            markerfacecolor=INK,
            label="Restored input",
        ),
        Line2D(
            [],
            [],
            color=INK,
            linestyle="--",
            marker="s",
            markerfacecolor="white",
            label="Raw input",
        ),
    ]
    if not ref_style:  # version 1 explains the line in the legend; version 2 labels it on the axes
        handles.append(
            Line2D(
                [],
                [],
                color=GRID,
                linestyle=(0, (2, 2)),
                linewidth=0.8,
                label=f"PSF FWHM {fwhm[0]:.2f} / {fwhm[1]:.2f} µm (lat / ax)",
            )
        )
    # in its own strip under the model labels, so no entry sits on a violin or gridline
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncols=7,
        columnspacing=0.9,
        handlelength=1.6,
        frameon=False,
    )
    fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.4, rect=(0, 0.07, 1, 1))
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def ols_fit(x, y):
    """Least-squares line through the finite pairs: (slope, intercept, R², n)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), float(np.corrcoef(x, y)[0, 1] ** 2), int(ok.sum())


@figure_panel("Per-object alignment against local CNR, with least-squares fits")
def cnr_alignment_scatter(
    output_path,
    objects,
    *,
    figure_size,
    name,
    powers,
    cnr_limits,
    y_limits,
    x_label,
    y_label="alignment (own input)",
    titles=None,
    column="alignment_score",
    trend="ols",
):
    """One axis per irradiance (rows) and model (columns); grey = raw, colour = restored.

    With ``titles`` ({power: title}) the irradiances sit side by side in ONE row
    instead, each half under its title like the other panels' columns: the four
    models at the first irradiance on the left, at the second on the right.
    ``trend="median"`` draws each input's median in unit CNR bins (n >= MIN_TREND_N)
    instead of the least-squares line, with no slope annotation.

    Every paired object inside the Figure 2D/3D CNR range is a point and enters its
    input's least-squares line (dashed raw, solid restored); the annotation is the
    slope per CNR unit and R². Points above the y range are not drawn but are fitted.
    """
    low, high, step = y_limits
    n = len(MODEL_ORDER)
    if titles:
        fig = plt.figure(figsize=figure_size)
        # a narrow empty column separates the two irradiances
        grid = fig.add_gridspec(1, 2 * n + 1, width_ratios=[1] * n + [0.04] + [1] * n)
        first = fig.add_subplot(grid[0, 0])
        cells = [first] + [
            fig.add_subplot(grid[0, c], sharey=first)
            for c in [*range(1, n), *range(n + 1, 2 * n + 1)]
        ]
        axes = np.array(cells).reshape(len(powers), n)
    else:
        fig, axes = plt.subplots(len(powers), n, figsize=figure_size, sharey=True, squeeze=False)
    for ri, (power, label) in enumerate(powers.items()):
        limits = cnr_limits[power] if isinstance(cnr_limits, dict) else cnr_limits
        for ci, model in enumerate(MODEL_ORDER):
            ax = axes[ri, ci]
            notes = []
            for condition in CONDITIONS[::-1]:  # raw underneath
                raw = condition == "raw"
                d = objects[
                    (objects.power == power)
                    & (objects.model == model)
                    & (objects.condition == condition)
                    & objects.local_cnr.between(*limits)
                ]
                color = MUTED if raw else MODEL_COLORS[model]
                ax.scatter(
                    d.local_cnr,
                    d[column],
                    s=0.8,
                    color=color,
                    alpha=0.35,
                    linewidths=0,
                    rasterized=True,
                )
                if trend == "median":
                    b = d.groupby(np.floor(d.local_cnr) + 0.5)[column].agg(["median", "size"])
                    b = b[b["size"] >= MIN_TREND_N]
                    ax.plot(
                        b.index,
                        b["median"],
                        color=INK if raw else color,
                        linestyle=CONDITION_LINESTYLES[condition],
                        linewidth=1.1,
                        marker="o",
                        markersize=1.6,
                    )
                    continue
                slope, intercept, r2, _ = ols_fit(d.local_cnr, d[column])
                xs = np.asarray(limits, dtype=float)
                ax.plot(
                    xs,
                    intercept + slope * xs,
                    color=INK if raw else color,
                    linestyle=CONDITION_LINESTYLES[condition],
                    linewidth=0.9,
                )
                notes.append(
                    f"{'raw' if raw else 'rest.'} {slope + 0.0:.2f} ({r2:.2f})".replace(
                        "-0.00", "0.00"
                    )
                    if titles
                    else f"{'raw' if raw else 'restored'} {slope:.2f}, R² {r2:.2f}"
                )
            if titles and notes:  # above the axis, between the model name and the data
                ax.text(
                    0.5,
                    1.02,
                    "\n".join(notes),
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=spec.FONTSIZE_MIN,
                    color=INK,
                    linespacing=1.1,
                )
            else:
                ax.text(
                    0.03,
                    0.97,
                    "\n".join(notes),
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=spec.FONTSIZE_MIN,
                    color=INK,
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6},
                )
            ax.set_xlim(*limits)
            ax.set_ylim(low, high)
            ax.set_yticks(np.round(np.arange(low, high + 1e-9, step), 3))
            if titles:
                ax.set_title(
                    model,
                    color=MODEL_COLORS[model],
                    fontsize=spec.FONTSIZE_MIN,
                    pad=18 if notes else 3,
                )
                if ri == 0 and ci == 0:
                    ax.set_ylabel(y_label)
                elif ci > 0 or ri > 0:
                    ax.tick_params(labelleft=False)
            else:
                if ri == 0:
                    ax.set_title(model, color=MODEL_COLORS[model])
                if ci == 0:
                    ax.set_ylabel(f"{label}\n{y_label}")
                if ri == len(powers) - 1:
                    ax.set_xlabel(x_label)
            _tidy(ax)
    if titles:
        fig.tight_layout(pad=0.2, w_pad=0.1, rect=(0, 0.07, 1, 0.92))
        for ri, power in enumerate(powers):
            left, right = axes[ri, 0].get_position(), axes[ri, -1].get_position()
            fig.text((left.x0 + right.x1) / 2, 0.0, x_label, ha="center", va="bottom")
            fig.text(
                (left.x0 + right.x1) / 2,
                1.0,
                titles[power],
                ha="center",
                va="top",
                fontsize=plt.rcParams["axes.titlesize"],
                fontweight=plt.rcParams["axes.titleweight"],
            )
    else:
        fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.5)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def render(number: int, out, include_panels=None, output_stem=None):
    """Build Figure S7 (number=2, H2B) or S8 (number=3, CAAX) from committed tables."""
    use_crm_style()
    flags = parse_placeholder_panels(include_panels, PANELS)
    base = BASE.format(number=number)
    curves = select_rows(read_csv(f"{base}/curves.csv"))
    table = read_csv(f"{base}/reference_objects.csv.gz")
    objects = table[(table.scoring == "restored_image") & table.paired]
    own_input = table[(table.scoring == "own_input") & table.paired]
    titles = {
        power: irradiance_title(power, value, WAVELENGTH[number])
        for power, value in POWERS[number].items()
    }
    for power in POWERS[number]:
        limits = (
            CNR_LIMITS[number][power]
            if isinstance(CNR_LIMITS[number], dict)
            else CNR_LIMITS[number]
        )
        shown = curves[(curves.power == power) & curves.row.str.endswith("_vs_local_cnr")]
        assert shown.x.between(*limits).all(), "CNR domain would hide plotted data"
    mm = spec.mm_to_in
    common = dict(
        power_titles=titles,
        score_grid_step=0.1,
        y_axes=y_axes(number),
        bands=True,
        row_labels=ROW_LABELS,
    )
    size = {letter: (mm(168), mm(height)) for letter, height in HEIGHTS_MM.items()}
    paths = {
        "A": metric_vs_x_by_power(
            out,
            curves,
            rows=("alignment_vs_z_centroid_um", "abs_offset_lateral_vs_z_centroid_um"),
            x_label=DEPTH_LABEL[number],
            name="panel_a",
            x_limits=DEPTH_LIMITS[number],
            figure_size=size["A"],
            **common,
            **flags["A"],
        ),
        "B": metric_vs_x_by_power(
            out,
            curves,
            rows=("alignment_vs_local_cnr", "abs_offset_lateral_vs_local_cnr"),
            x_label="Local intrinsic CNR (raw image)",
            name="panel_b",
            x_limits=CNR_LIMITS[number],
            x_tick_step=1,
            figure_size=size["B"],
            **common,
            **flags["B"],
        ),
        "C": metric_vs_x_by_power(
            out,
            curves,
            rows=("alignment_vs_sa_v_ratio",),
            x_label=f"Surface area / volume, relative to the {OBJECT[number]}'s own ellipsoid",
            name="panel_c",
            x_limits=SA_V_LIMITS,
            x_tick_step=0.1,
            figure_size=size["C"],
            **common,
            **flags["C"],
        ),
        "D": cnr_alignment_scatter(
            out,
            own_input,
            figure_size=size["D"],
            name="panel_d",
            powers={power: f"{power.capitalize()} irradiance" for power in POWERS[number]},
            cnr_limits=CNR_LIMITS[number],
            y_limits=SCATTER_Y[number],
            x_label="Local intrinsic CNR (raw image)",
            **flags["D"],
        ),
        "E": object_distributions(
            out,
            objects,
            figure_size=size["E"],
            name="panel_e",
            titles=titles,
            rows=violin_rows(number),
            fwhm=psf_lines(number),
            allow_clipping=True,  # version 1 crops its violins by design (see violin_rows)
            **flags["E"],
        ),
    }
    page, y = [], 2
    for letter in PANELS:
        page.append(FigurePanel(letter, paths[letter], 2, y))
        y += HEIGHTS_MM[letter] + 2
    return build_figure_from_panels(
        page, out / (output_stem or f"supp_figure_{number + 5}"), width="full", height_mm=y
    )


# ---------------------------------------------------------------------------
# Crop montage (companion to Figures S7/S8)
# ---------------------------------------------------------------------------
CNR_BINS = ("low CNR", "middle CNR", "high CNR")
DEPTH_BINS = ("shallow", "middle", "deep")
XY_UM_PER_PX = 0.162
SCALE_BAR_UM = 5
GRADIENT_NAME = {
    2: "restored-image gradient (Sobel)",
    3: "restored-image ridge response (Meijering)",
}
OBJECT_NAME = {2: "nucleus", 3: "cell"}
SHORT_REASON = {
    "merge": "merge",
    "leak": "leak into background",
    "fit": "too large for the crop",
    "absent": "mask absent from the plane",
    "border": "at the image border",
}
KEY_HEIGHT_MM = 24
GRID_HEIGHT_MM = 108


def _contrast(img, lo=1, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img.astype(np.float32) - a) / max(b - a, 1e-6), 0, 1)


def _contours(ax, mask, color):
    import matplotlib.patheffects as pe
    from skimage.measure import find_contours

    for c in find_contours(mask.astype(float), 0.5):
        ax.plot(
            c[:, 1],
            c[:, 0],
            color=color,
            linewidth=0.7,
            path_effects=[pe.Stroke(linewidth=1.4, foreground="white"), pe.Normal()],
        )


def _scores(objects, meta):
    """Alignment (each mask on its own input) and offset (restored image), raw and restored."""
    rows = objects[
        (objects["stack"] == meta["stack"])
        & (objects.gt_label == meta["gt_label"])
        & (objects.model == "cpsam")
    ]

    def value(scoring, inp, column):
        r = rows[(rows.scoring == scoring) & (rows.input == inp)]
        return float(r[column].iloc[0]) if len(r) else np.nan

    return {
        inp: (
            value("own_input", inp, "alignment_score"),
            value("restored_image", inp, "no_abs_offset_median_um"),
        )
        for inp in ("raw", "restored")
    }


def _short_reason(reason):
    for key, text in SHORT_REASON.items():
        if key in reason:
            return (
                f"{reason.split()[0]}-mask {text}"
                if reason.split()[0] in ("raw", "restored")
                else text
            )
    return reason


@figure_panel("Montage key")
def montage_key(output_path, *, figure_size, name, number):
    """Outline colours, scale bar, tile order and what each label means."""
    from bfs_figures.settings.colors import CONDITION_COLORS

    fig = plt.figure(figsize=figure_size)
    items = [
        (CONDITION_COLORS["raw"], "CPSAM mask, raw input"),
        (CONDITION_COLORS["preprocessed"], "CPSAM mask, restored input"),
        (INK, f"scale bar {SCALE_BAR_UM} µm"),
    ]
    x = 0.01
    for color, text in items:
        fig.add_artist(
            Line2D(
                [x, x + 0.035],
                [0.86, 0.86],
                transform=fig.transFigure,
                color=color,
                linewidth=1.4,
                solid_capstyle="butt",
            )
        )
        fig.text(x + 0.042, 0.86, text, va="center", fontsize=spec.FONTSIZE_MIN, color=INK)
        x += 0.25
    obj = OBJECT_NAME[number]
    lines = [
        f"Each cell, left to right: raw image, restored image, {GRADIENT_NAME[number]}; "
        "one XY plane through the object's z-centroid.",
        f"Top line: stack · #id of the reference {obj} (restored-cpdino reference mask) · "
        f"z-centroid · local intrinsic CNR of the {obj} (raw image; Figure {number} axes).",
        "Alignment: per-object alignment score, raw / restored mask, each scored on the image "
        "it was segmented from.",
        "Offset: median distance from the mask surface to the nearest edge, raw / restored "
        "mask, on the restored image.",
    ]
    for i, line in enumerate(lines):
        fig.text(0.01, 0.64 - i * 0.19, line, va="center", fontsize=spec.FONTSIZE_MIN, color=INK)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Representative CPSAM boundaries over CNR and depth")
def crop_grid(output_path, crops, meta, objects, *, figure_size, name, power, title):
    """3 x 3 (CNR x depth) cells of raw / restored / gradient tiles for one irradiance."""
    import matplotlib.patheffects as pe

    from bfs_figures.settings.colors import CONDITION_COLORS

    cells = {(m["cnr_bin"], m["depth_bin"]): m for m in meta if m["power"] == power}
    fig = plt.figure(figsize=figure_size)
    outer = fig.add_gridspec(
        3, 3, left=0.06, right=0.995, top=0.92, bottom=0.08, wspace=0.08, hspace=0.62
    )
    fig.suptitle(title, fontsize=spec.FONTSIZE_TITLE, y=0.995)
    for r, cb in enumerate(CNR_BINS[::-1]):  # high CNR on top
        for c, db in enumerate(DEPTH_BINS):
            m = cells.get((cb, db))
            inner = outer[r, c].subgridspec(1, 3, wspace=0.03)
            axes = [fig.add_subplot(inner[0, k]) for k in range(3)]
            for ax in axes:
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
            if c == 0:
                axes[0].set_ylabel(cb, fontsize=spec.FONTSIZE_MIN)
            if r == 0:
                axes[1].set_title(db, fontsize=spec.FONTSIZE_MIN, pad=2)
            if m is None:
                continue
            if m["key"] is None:  # no candidate in this cell passed the checks
                for ax in axes:
                    ax.patch.set_visible(False)
                reasons = sorted({_short_reason(s["reason"]) for s in m["skipped"]})
                n = m["n_candidates"]
                plural = "s" if n != 1 else ""
                axes[1].text(
                    0.5,
                    0.5,
                    f"No qualifying object\n{n} candidate{plural}:\n{', '.join(reasons)}",
                    ha="center",
                    va="center",
                    transform=axes[1].transAxes,
                    fontsize=spec.FONTSIZE_MIN,
                    color=MUTED,
                    clip_on=False,
                )
                continue
            k = m["key"]
            axes[0].imshow(_contrast(crops[f"{k}_raw"]), cmap="gray", interpolation="nearest")
            axes[1].imshow(_contrast(crops[f"{k}_restored"]), cmap="gray", interpolation="nearest")
            axes[2].imshow(
                _contrast(crops[f"{k}_gradient"], 0, 99.7), cmap="magma", interpolation="nearest"
            )
            _contours(axes[0], crops[f"{k}_mask_raw"], CONDITION_COLORS["raw"])
            _contours(axes[1], crops[f"{k}_mask_restored"], CONDITION_COLORS["preprocessed"])
            _contours(axes[2], crops[f"{k}_mask_raw"], CONDITION_COLORS["raw"])
            _contours(axes[2], crops[f"{k}_mask_restored"], CONDITION_COLORS["preprocessed"])
            h, w = crops[f"{k}_raw"].shape
            px = SCALE_BAR_UM / XY_UM_PER_PX
            x0, y0 = w * 0.06, h * 0.93
            axes[0].plot(
                [x0, x0 + px], [y0, y0], color="white", linewidth=1.2, solid_capstyle="butt"
            )
            axes[0].text(
                x0 + px / 2,
                y0 - h * 0.04,
                f"{SCALE_BAR_UM} µm",
                ha="center",
                va="bottom",
                color="white",
                fontsize=spec.FONTSIZE_MIN,
                path_effects=[pe.Stroke(linewidth=1.0, foreground="black"), pe.Normal()],
            )
            s = _scores(objects, m)
            axes[1].set_xlabel(
                f"{m['stack']} #{m['gt_label']} · z {m['z_um']:.0f} µm · CNR {m['local_cnr']:.1f}\n"
                f"Alignment  raw {s['raw'][0]:.2f} · restored {s['restored'][0]:.2f}\n"
                f"Offset  raw {s['raw'][1]:.2f} · restored {s['restored'][1]:.2f} µm",
                fontsize=spec.FONTSIZE_MIN,
                labelpad=1,
            )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def render_montage(number: int, out, include_panels=None):
    """Companion page: representative crops for Figure S7 (2) or S8 (3)."""
    use_crm_style()
    flags = parse_placeholder_panels(include_panels, ("A", "B"))
    base = BASE.format(number=number)
    for name in ("crops.npz", "crops.json"):
        record_read(DATA_DIR / base / name)
    crops = np.load(DATA_DIR / base / "crops.npz")
    meta = json.loads((DATA_DIR / base / "crops.json").read_text())["objects"]
    objects = read_csv(f"{base}/reference_objects.csv.gz")
    mm = spec.mm_to_in
    key = montage_key(out, figure_size=(mm(170), mm(KEY_HEIGHT_MM)), name="key", number=number)
    paths = {}
    for letter, power in (("A", "high"), ("B", "low")):
        paths[letter] = crop_grid(
            out,
            crops,
            meta,
            objects,
            figure_size=(mm(170), mm(GRID_HEIGHT_MM)),
            name=f"panel_{letter.lower()}",
            power=power,
            title=irradiance_title(power, POWERS[number][power], WAVELENGTH[number]),
            **flags[letter],
        )
    top_a = 2 + KEY_HEIGHT_MM + 2
    top_b = top_a + GRID_HEIGHT_MM + 2
    page = [
        FigurePanel(None, key, 2, 2),
        FigurePanel("A", paths["A"], 2, top_a),
        FigurePanel("B", paths["B"], 2, top_b),
    ]
    return build_figure_from_panels(
        page,
        out / f"supp_figure_{number + 5}_montage",
        width="full",
        height_mm=top_b + GRID_HEIGHT_MM + 2,
    )


# ---------------------------------------------------------------------------
# Version 2 (2026-10-15): restored-image scoring, achievable-edge ceiling,
# hand-reviewed debris left out. Built next to version 1, which is unchanged.
# ---------------------------------------------------------------------------
BASE_V2 = "boundary_alignment_2026-10-15/figure{number}"
HEIGHTS_MM_V2 = {"A": 50, "B": 42, "C": 26, "D": 44, "E": 70}
ROW_LABELS_V2 = {
    "alignment_vs_z_centroid_um": "Alignment\n(restored)",
    "alignment_vs_local_cnr": "Alignment\n(restored)",
    "ridge_vs_z_centroid_um": "Alignment\n(mask / own edge)",
    "ridge_vs_local_cnr": "Alignment\n(mask / own edge)",
    "ridge_vs_sa_v_ratio": "Alignment\n(mask / own edge)",
    "ridge_vs_roughness": "Alignment\n(mask / own edge)",
    "abs_offset_lateral_vs_z_centroid_um": "Lateral\n|offset| (µm)",
    "abs_offset_lateral_vs_local_cnr": "Lateral\n|offset| (µm)",
    "signed_offset_vs_local_cnr": "Signed offset\n(µm; < 0: mask\ntoo large)",
    "alignment_vs_sa_v_ratio": "Alignment\n(restored)",
    "alignment_vs_roughness": "Alignment\n(restored)",
}
# visible but behind the data: drawn first, darker and heavier than the grid
PSF_STYLE = {"color": "#5f6670", "linewidth": 1.1, "linestyle": (0, (4, 2)), "zorder": 0.5}
SHAPE_V2 = {
    2: ("sa_v_ratio", "Surface area / volume, relative to the nucleus's own ellipsoid"),
    3: ("roughness", "Surface roughness: area / area smoothed at 0.4 µm (cell)"),
}


# version-2 axis ranges, sized to each figure's data (bin medians and their
# interquartile bands; violins p1-p99), always keeping the PSF lines in view
LIMITS_V2 = {
    2: dict(
        alignment=(0.0, 3.0, 0.5),
        ridge=(0.6, 0.92, 0.05),  # medians 0.62-0.90 (ceiling)
        lateral=(0.1, 0.65, 0.1),
        v_lateral=(0.0, 1.1, 0.2),
        v_axial=(0.0, 1.5, 0.25),
        v_shape=(1.0, 3.4, 0.4),
        signed=(-0.3, 0.3, 0.1),  # bin medians -0.27 to 0.26 um
    ),
    3: dict(
        alignment=(0.0, 4.5, 1.0),
        ridge=(0.65, 0.9, 0.05),  # medians 0.68-0.83, below the ceiling
        signed=(-0.25, 0.05, 0.05),  # bin medians -0.19 to -0.01 um
        lateral=(0.15, 0.5, 0.05),
        v_shared=(0.0, 0.8, 0.2),
        v_shape=(1.0, 1.8, 0.2),
    ),
}


# Empirical edge ceiling: per object, the best fraction any of its masks reaches as
# saved or moved in/out by 1-2 px (scripts/boundary_alignment_shift_ceiling.py); the
# ``perfect_mask`` rows of curves.csv, binned like the data.
CEILING_STYLE = {
    "color": "#3a3f47",
    "linewidth": 1.3,
    "linestyle": "-",
    "zorder": 0.8,
    "label": "best placement\n(masks moved\n±2 px)",
}
# CAAX cells carry their signal in the membrane only: S8 v2 uses the membrane CNR
CNR_LABEL_V2 = {2: "Local intrinsic CNR (raw image)", 3: "Local membrane CNR (raw image)"}
MIN_TREND_N = 20  # objects per unit CNR bin for a scatter's median line
# per-object alignment (mask edge / own edge), 1st-99th percentile: H2B 0.56-0.92,
# CAAX 0.56-0.87
SCATTER_Y_V2 = {2: (0.55, 0.95, 0.1), 3: (0.5, 0.9, 0.1)}
# bin widths of curves.csv, for x ranges cut to the bins that hold data
BIN_WIDTH = {"z_centroid_um": 10, "local_cnr": 1, "sa_v_ratio": 0.05, "roughness": 0.02}


def line_style_key():
    """What each line style in panels A-C means, drawn under panel A."""
    from matplotlib.patches import Patch

    return [
        Line2D([], [], color=INK, linewidth=0.9, linestyle="-", label="median, restored input"),
        Line2D(
            [],
            [],
            color=INK,
            linewidth=0.9,
            linestyle=CONDITION_LINESTYLES["raw"],
            label="median, raw input",
        ),
        Patch(facecolor=INK, alpha=0.15, linewidth=0, label="interquartile range, restored"),
        Line2D(
            [],
            [],
            color=INK,
            linewidth=0.4,
            linestyle=(0, (1, 1.5)),
            label="interquartile range, raw",
        ),
        Line2D(
            [],
            [],
            color=CEILING_STYLE["color"],
            linewidth=CEILING_STYLE["linewidth"],
            label="best placement",
        ),
        Line2D(
            [],
            [],
            color=PSF_STYLE["color"],
            linewidth=PSF_STYLE["linewidth"],
            linestyle=PSF_STYLE["linestyle"],
            label="reference level",
        ),
    ]


def tight_limits(curves, axis):
    """Per irradiance: the x range of the bins with data on ``axis``, edge to edge."""
    width = BIN_WIDTH[axis]
    out = {}
    for power, c in curves[curves.row.str.endswith(f"_vs_{axis}")].groupby("power"):
        out[power] = (c.x.min() - width / 2, c.x.max() + width / 2)
    return out


def psf_labels(number):
    lateral, axial = psf_lines(number)
    return (lateral, f"lateral PSF\nFWHM {lateral:.2f} µm"), (
        axial,
        f"axial PSF\nFWHM {axial:.2f} µm",
    )


def y_axes_v2(number):
    lim = LIMITS_V2[number]
    lat, _ = psf_labels(number)
    alignment = (*lim["alignment"], [(1.0, "stack-mean\nedge (1.0)")])
    ridge = (*lim["ridge"], None)
    offset = (*lim["lateral"], [lat])
    return {
        "alignment_vs_z_centroid_um": alignment,
        "alignment_vs_local_cnr": alignment,
        "alignment_vs_sa_v_ratio": alignment,
        "alignment_vs_roughness": alignment,
        "ridge_vs_z_centroid_um": ridge,
        "ridge_vs_local_cnr": ridge,
        "ridge_vs_sa_v_ratio": ridge,
        "ridge_vs_roughness": ridge,
        "abs_offset_lateral_vs_z_centroid_um": offset,
        "abs_offset_lateral_vs_local_cnr": offset,
        "signed_offset_vs_local_cnr": (*lim["signed"], [(0.0, "edge on the\nmask surface")]),
    }


def violin_rows_v2(number):
    lim = LIMITS_V2[number]
    lat, ax = psf_labels(number)
    obj = OBJECT[number]
    if number == 2:
        return [
            (
                "no_abs_offset_lateral_median_um",
                f"Lateral |offset|\nper {obj} (µm)",
                lim["v_lateral"],
                [lat],
            ),
            (
                "no_abs_offset_axial_median_um",
                f"Axial |offset|\nper {obj} (µm)",
                lim["v_axial"],
                [ax],
            ),
            ("sa_v_ratio", f"SA:V / own ellipsoid\nper {obj}", lim["v_shape"], []),
        ]
    return [
        ("no_abs_offset_shared_median_um", "Shared-wall\n|offset| (µm)", lim["v_shared"], [lat]),
        # no exterior-face signed offset: identical across models and inputs
        (
            "roughness",
            "Roughness\n(0.4 µm)",
            lim["v_shape"],
            [],
        ),  # cells are neither ellipsoids nor convex
    ]


def render_v2(number: int, out, include_panels=None, panel_d="offset", output_stem=None):
    """Figure S7/S8 version 2 from the hand-reviewed tables (BASE_V2).

    ``panel_d``: ``"offset"`` plots the signed offset against CNR (binned medians,
    both inputs); ``"scatter"`` the per-object alignment with binned medians.
    """
    use_crm_style()
    flags = parse_placeholder_panels(include_panels, PANELS)
    base = BASE_V2.format(number=number)
    curves = read_csv(f"{base}/curves.csv")
    curves = curves[curves.scoring == "restored_image"]
    table = read_csv(f"{base}/reference_objects.csv.gz")
    objects = table[(table.scoring == "restored_image") & table.paired]
    titles = {
        power: irradiance_title(power, value, WAVELENGTH[number])
        for power, value in POWERS[number].items()
    }
    mm = spec.mm_to_in
    common = dict(
        power_titles=titles,
        score_grid_step=0.1,
        y_axes=y_axes_v2(number),
        # no per-model bands on the edge-fraction rows: the models sit within a few
        # hundredths of each other there, and the bands hide which is which
        bands={row for row in ROW_LABELS_V2 if not row.startswith("ridge_vs_")},
        row_labels=ROW_LABELS_V2,
        reference_style=PSF_STYLE,
        ceiling_style=CEILING_STYLE,
    )
    heights = {"A": 80, "B": 80, "C": 70, "D": 60, "E": 156}
    if number == 3:
        # Display offsets in nm to distinguish the submicrometre effect size.
        selected = curves.row.eq("signed_offset_vs_local_cnr")
        curves.loc[selected, ["y", "y_lo", "y_hi"]] *= 1000
        common["y_axes"] = dict(common["y_axes"])
        common["y_axes"]["signed_offset_vs_local_cnr"] = (-250, 50, 50, None)
        common["row_labels"] = dict(
            common["row_labels"],
            signed_offset_vs_local_cnr="Signed offset (nm)\n< 0: ridge inside mask",
        )
        heights["C"] = 45  # roughness change only
        heights["E"] = 110  # shared-wall |offset| and roughness
    size = {letter: (mm(168), mm(height)) for letter, height in heights.items()}
    shape_col, shape_label = SHAPE_V2[number]
    cnr_limits = tight_limits(curves, "local_cnr")
    paths = {
        "A": metric_vs_x_by_power(
            out,
            curves,
            rows=("ridge_vs_z_centroid_um", "abs_offset_lateral_vs_z_centroid_um"),
            x_label=DEPTH_LABEL[number],
            name="panel_a",
            x_limits=tight_limits(curves, "z_centroid_um"),
            style_key=line_style_key(),
            figure_size=size["A"],
            **common,
            **flags["A"],
        ),
        "B": metric_vs_x_by_power(
            out,
            curves,
            rows=("ridge_vs_local_cnr", "abs_offset_lateral_vs_local_cnr"),
            x_label=CNR_LABEL_V2[number],
            name="panel_b",
            x_limits=cnr_limits,
            x_tick_step=1,
            figure_size=size["B"],
            **common,
            **flags["B"],
        ),
        "C": metric_vs_x_by_power(
            out,
            curves,
            rows=(f"ridge_vs_{shape_col}",),
            x_label=shape_label,
            name="panel_c",
            x_limits=tight_limits(curves, shape_col),
            x_tick_step=0.05 if shape_col == "roughness" else 0.1,
            figure_size=size["C"],
            **common,
            **flags["C"],
        ),
        "D": metric_vs_x_by_power(
            out,
            curves,
            rows=("signed_offset_vs_local_cnr",),
            x_label=CNR_LABEL_V2[number],
            name="panel_d",
            x_limits=cnr_limits,
            x_tick_step=1,
            figure_size=size["D"],
            **common,
            **flags["D"],
        )
        if panel_d == "offset"
        else cnr_alignment_scatter(
            out,
            objects,
            figure_size=size["D"],
            name="panel_d",
            powers={power: f"{power.capitalize()} irradiance" for power in POWERS[number]},
            cnr_limits=cnr_limits,
            y_limits=SCATTER_Y_V2[number],
            x_label=CNR_LABEL_V2[number],
            y_label="Alignment (mask edge / own edge)",
            titles=titles,
            column="no_ridge_fraction_median",
            trend="median",
            **flags["D"],
        ),
        "E": object_distributions(
            out,
            objects,
            figure_size=size["E"],
            name="panel_e",
            titles=titles,
            rows=violin_rows_v2(number),
            fwhm=psf_lines(number),
            ref_style=PSF_STYLE,
            **flags["E"],
        ),
    }
    if number == 3:
        from bfs_figures.library.visualize.boundary_paired import paired_panel

        paths["C"] = paired_panel(
            out, figure_size=size["C"], name="panel_paired", titles=titles, **flags["C"]
        )

    from shutil import copy2

    from pypdf import PdfWriter

    from bfs_figures.library.provenance import write_record

    stem = output_stem or f"supp_figure_{number + 5}_v2"
    page_files = []
    # Relabel old A/B/D as A/B/C, then old C/E as D/E on the continuation page.
    for page_index, labels in enumerate(
        ((("A", "A"), ("B", "B"), ("D", "C")), (("C", "D"), ("E", "E"))), start=1
    ):
        page, y = [], 2
        for old, new in labels:
            page.append(FigurePanel(new, paths[old], 2, y))
            y += heights[old] + 5
        if page_index == 1:
            legend_fig = plt.figure(figsize=(mm(168), mm(8)))
            legend_fig.legend(
                handles=[Line2D([], [], color=MODEL_COLORS[m], label=m) for m in MODEL_ORDER],
                loc="center",
                ncol=4,
                frameon=False,
                fontsize=spec.FONTSIZE_MIN,
            )
            legend_path = save_panel(legend_fig, out, "model_key")
            plt.close(legend_fig)
            page.append(FigurePanel("", legend_path, 2, y))
            y += 9
        page_files.append(
            build_figure_from_panels(
                page, out / f"{stem}_page{page_index}", width="full", height_mm=y
            )
        )
    writer = PdfWriter()
    for files in page_files:
        writer.append(files["pdf"])
    pdf = out / f"{stem}.pdf"
    with pdf.open("wb") as stream:
        writer.write(stream)
    writer.close()
    ai = out / f"{stem}.ai"
    copy2(pdf, ai)
    svg = out / f"{stem}.svg"
    copy2(page_files[0]["svg"], svg)
    outputs = {
        ".pdf": pdf,
        ".ai": ai,
        ".svg": svg,
        "_page2.svg": page_files[1]["svg"],
        "_page1.pdf": page_files[0]["pdf"],
        "_page2.pdf": page_files[1]["pdf"],
    }
    write_record(stem, out, outputs)
    return outputs
