"""Human boundary comparison, deliberately separate from automatic validation."""

import json
from shutil import copy2

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from pypdf import PdfWriter
from skimage.measure import find_contours

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import record_read, write_record
from bfs_figures.library.visualize.boundary_alignment_panels import psf_lines
from bfs_figures.settings.panels import FigurePanel, build_figure_from_panels, save_panel

BASE = "perimeter_human_2026-10-23"
COLORS = {"cpsam": "#0072B2", "cpdino": "#CC79A7"}
NAMES = {"cpsam": "CPSAM", "cpdino": "cpdino"}


def load_tables():
    record_read(DATA_DIR / BASE / "provenance.json")
    cells = read_csv(f"{BASE}/boundary_cells.csv")
    cnr = read_csv(f"{BASE}/boundary_cnr_bins.csv")
    pairs = read_csv(f"{BASE}/paired_edges.csv")
    all_edges = read_csv(f"{BASE}/all_edges.csv")
    rounds = all_edges[["plane_id", "review_round"]].drop_duplicates()
    cells = cells.merge(rounds, on="plane_id", validate="many_to_one")
    if (
        cells.duplicated(["plane_id", "model"]).any()
        or pairs.duplicated(["case_id", "model"]).any()
    ):
        raise ValueError("Duplicate paired units")
    return cells, cnr, pairs, all_edges


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)


def save(fig, out, stem):
    panel = save_panel(fig, out, stem)
    plt.close(fig)
    return panel


def paired_panel(out, cells):
    fig, axes = plt.subplots(1, 4, figsize=(168 / 25.4, 69 / 25.4), sharey=True)
    ymax = np.ceil(cells[["raw_um", "restored_um"]].max().max() * 2) / 2
    for ax, (power, model) in zip(
        axes, [("H", "cpsam"), ("H", "cpdino"), ("L", "cpsam"), ("L", "cpdino")], strict=True
    ):
        d = cells[(cells.power == power) & (cells.model == model)].sort_values("plane_id")
        color = COLORS[model]
        for j, row in enumerate(d.itertuples()):
            x = np.array([0, 1]) + (j - (len(d) - 1) / 2) * 0.014
            ax.plot(x, [row.raw_um, row.restored_um], color=color, alpha=0.6, lw=0.6)
            ax.scatter(
                x,
                [row.raw_um, row.restored_um],
                s=17,
                facecolors=["white", color],
                edgecolors=color,
                marker="D" if row.review_round == 2 else "o",
                zorder=3,
            )
        ax.axhspan(0, 0.1625, color="0.94", zorder=0)
        ax.axhline(psf_lines(3)[0], color="0.35", ls="--", lw=0.8, zorder=2)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Raw", "Restored"],
            xlim=(-0.3, 1.3),
            ylim=(-0.03, ymax + 0.1),
            yticks=np.arange(0, ymax + 0.1, 0.5),
            title=f"{NAMES[model]} · {len(d)} cells",
        )
        tidy(ax)
    axes[0].set_ylabel("Mean mask-to-human error (µm)")
    fig.text(0.28, 0.965, "High irradiance", ha="center", weight="bold")
    fig.text(0.76, 0.965, "Low irradiance", ha="center", weight="bold")
    fig.text(
        0.5,
        0.025,
        "Each line: one cell. Dashed gray: theoretical XY PSF FWHM (0.208 µm).",
        ha="center",
        fontsize=7,
    )
    fig.tight_layout(pad=0.5, rect=(0, 0.09, 1, 0.87))
    return save(fig, out, "paired_human_cell_errors")


def effect_panel(out, cells, cnr):
    fig, axes = plt.subplots(2, 2, figsize=(168 / 25.4, 132 / 25.4))
    for i, power in enumerate(["H", "L"]):
        d = cells[cells.power == power]
        b = cnr[cnr.power == power]
        for model, color in COLORS.items():
            sub = d[d.model == model]
            for row in sub.itertuples():
                axes[i, 0].plot(
                    [row.depth_um] * 2,
                    [row.raw_um, row.restored_um],
                    color=color,
                    lw=0.6,
                    alpha=0.5,
                )
                axes[i, 0].scatter(
                    [row.depth_um] * 2,
                    [row.raw_um, row.restored_um],
                    s=19,
                    edgecolors=color,
                    facecolors=["white", color],
                    marker="D" if row.review_round == 2 else "o",
                    zorder=3,
                )
            sub = b[b.model == model].sort_values("bin")
            for condition, style, face in [("raw", "--", "white"), ("restored", "-", color)]:
                axes[i, 1].plot(
                    sub.cnr,
                    sub[f"{condition}_um"],
                    ls=style,
                    lw=0.8,
                    marker="o",
                    ms=4,
                    color=color,
                    mfc=face,
                    mec=color,
                )
        ymax = (
            np.ceil(
                max(
                    d[["raw_um", "restored_um"]].max().max(),
                    b[["raw_um", "restored_um"]].max().max(),
                )
                * 2
            )
            / 2
        )
        for ax in axes[i]:
            ax.axhspan(0, 0.1625, color="0.94", zorder=0)
            ax.axhline(psf_lines(3)[0], color="0.35", ls="--", lw=0.8, zorder=2)
            ax.set(ylim=(-0.03, ymax + 0.1), yticks=np.arange(0, ymax + 0.1, 0.5))
            tidy(ax)
        axes[i, 0].set(
            xlabel="Reference cell centroid depth (µm)",
            xlim=(0, 100),
            xticks=np.arange(0, 101, 20),
            ylabel="Mean mask-to-human error (µm)",
            title=f"{'High' if power == 'H' else 'Low'} irradiance · individual cells",
        )
        xmax = max(2, np.ceil(b.cnr.max() / 2) * 2)
        axes[i, 1].set(
            xlabel="Local raw membrane CNR",
            xlim=(0, xmax + 0.15),
            xticks=np.arange(0, xmax + 0.1, 2),
            title=f"{'High' if power == 'H' else 'Low'} irradiance · CNR bins",
        )
    handles = [Line2D([], [], color=COLORS[m], lw=1.4, label=NAMES[m]) for m in COLORS]
    handles += [
        Line2D([], [], color="0.2", marker="o", mfc=face, ls=ls, label=name)
        for name, face, ls in [("Raw", "white", "--"), ("Restored", "0.2", "-")]
    ]
    fig.legend(
        handles=handles, loc="lower center", ncols=4, frameon=False, bbox_to_anchor=(0.5, 0.025)
    )
    fig.text(
        0.5,
        0.004,
        "CNR bins: cell means, then equal stack means; connected points are not fitted trends.",
        ha="center",
        fontsize=7,
    )
    fig.tight_layout(pad=0.6, h_pad=1.2, rect=(0, 0.105, 1, 1))
    return save(fig, out, "human_error_depth_membrane_cnr")


def examples_panel(out, examples, arrays, page):
    fig = plt.figure(figsize=(168 / 25.4, 229 / 25.4))
    for row, info in enumerate(examples):
        slot = info["slot"]
        y = 0.76 - row * 0.242
        power = "High" if info["power"] == "H" else "Low"
        fig.text(
            0.04,
            y + 0.215,
            f"{power} irradiance · {info['stack']} · cell depth {info['depth_um']:.1f} µm · "
            f"plane z {info['plane_depth_um']:.1f} µm",
            fontsize=8,
        )
        for column, condition in enumerate(["raw", "restored"]):
            ax = fig.add_axes([0.04 + column * 0.48, y, 0.44, 0.197])
            image = arrays[f"e{slot}_{condition}"]
            vmin, vmax = np.percentile(image, [1, 99.5])
            ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
            for model, color in [("cpsam", "#ffe600"), ("cpdino", "#e85ce8")]:
                for curve in find_contours(
                    arrays[f"e{slot}_{model}_{condition}"].astype(float), 0.5
                ):
                    ax.plot(curve[:, 1], curve[:, 0], color=color, lw=0.5)
            points = arrays[f"e{slot}_points"]
            ax.scatter(
                points[:, 1], points[:, 0], s=7, color="#56B4E9", edgecolors="none", zorder=4
            )
            length = 2 / info["xy_um"]
            h, w = image.shape
            ax.plot([w - 5 - length, w - 5], [h - 7, h - 7], lw=2, color="white")
            ax.text(w - 5 - length / 2, h - 10, "2 µm", ha="center", color="white", fontsize=7)
            ax.text(
                0.02,
                0.97,
                condition.capitalize(),
                transform=ax.transAxes,
                va="top",
                color="white",
                fontsize=8,
                bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"),
            )
            ax.set_xlim(-0.5, w - 0.5)
            ax.set_ylim(h - 0.5, -0.5)
            ax.set_axis_off()
    fig.text(
        0.5,
        0.012,
        "Blue dots: human membrane · Yellow: CPSAM · Magenta: cpdino · "
        "Same plane/crop for raw and restored",
        ha="center",
        fontsize=7,
    )
    return save(fig, out, f"human_perimeter_examples_{page}")


def summary_page(out, stem, page=1, labels=("A", "B")):
    """The human measurements are usable regardless of automatic locator coverage."""
    cells, cnr, _pairs, _all_edges = load_tables()
    info = json.loads((DATA_DIR / BASE / "provenance.json").read_text())
    statuses = info["human_status_counts"]
    fig = plt.figure(figsize=(168 / 25.4, 23 / 25.4))
    lines = [
        f"{cells.plane_id.nunique()} cell planes shown · 1 fragmented cell reported separately · "
        f"{info['stacks']} stacks · Diamonds: second annotation round.",
        f"Unresolved: {statuses['ambiguous']} ambiguous, "
        f"{statuses['no_visible_boundary']} invisible, "
        f"{statuses['unreviewed']} not marked. "
        "Missing/multiple mask exits stay in coverage tables.",
        "Gray band: <1 native XY pixel (~0.162 µm). "
        "Subpixel disagreement is not optical resolution.",
        "CNR uses raw membrane-band contrast at human points; "
        "invalid CNR bands remain in depth plots.",
        f"{info['located']:,} human-marked edges from development examples; "
        "not a held-out test of the masks or of the automated ridge measure.",
    ]
    for y, line in zip([0.88, 0.69, 0.50, 0.31, 0.12], lines, strict=True):
        fig.text(0.5, y, line, ha="center", fontsize=7)
    foot = save(fig, out, "human_perimeter_scope")
    return build_figure_from_panels(
        [
            FigurePanel(labels[0], paired_panel(out, cells), 2, 3),
            FigurePanel(labels[1], effect_panel(out, cells, cnr), 2, 79),
            FigurePanel("", foot, 2, 218),
        ],
        out / f"{stem}_page{page}",
        width="full",
        height_mm=245,
    )


def append_human_page(out, stem, outputs):
    """Keep archived population pages, append direct human measurements as F/G."""
    page = summary_page(out, stem, page=3, labels=("F", "G"))
    writer = PdfWriter()
    writer.append(outputs[".pdf"])
    writer.append(page["pdf"])
    with outputs[".pdf"].open("wb") as stream:
        writer.write(stream)
    writer.close()
    copy2(outputs[".pdf"], outputs[".ai"])
    for ext in ["pdf", "svg"]:
        outputs[f"_page3.{ext}"] = page[ext]
    write_record(stem, out, outputs)
    return outputs


def render(out, stem):
    record_read(DATA_DIR / BASE / "examples.json")
    record_read(DATA_DIR / BASE / "examples.npz")
    examples = json.loads((DATA_DIR / BASE / "examples.json").read_text())
    with np.load(DATA_DIR / BASE / "examples.npz") as a:
        arrays = {k: a[k] for k in a.files}
    pages = [summary_page(out, stem)]
    for page, indices in enumerate(np.array_split(np.arange(len(examples)), 2), 2):
        pages.append(
            build_figure_from_panels(
                [
                    FigurePanel(
                        "C" if page == 2 else "",
                        examples_panel(out, [examples[i] for i in indices], arrays, page),
                        2,
                        3,
                    )
                ],
                out / f"{stem}_page{page}",
                width="full",
                height_mm=238,
            )
        )
    pdf = out / f"{stem}.pdf"
    writer = PdfWriter()
    for p in pages:
        writer.append(p["pdf"])
    with pdf.open("wb") as stream:
        writer.write(stream)
    writer.close()
    ai = out / f"{stem}.ai"
    copy2(pdf, ai)
    svg = out / f"{stem}.svg"
    copy2(pages[0]["svg"], svg)
    outputs = {".pdf": pdf, ".ai": ai, ".svg": svg}
    for page, p in enumerate(pages, 1):
        for ext in ["pdf", "svg"]:
            outputs[f"_page{page}.{ext}"] = p[ext]
    write_record(stem, out, outputs)
    return outputs
