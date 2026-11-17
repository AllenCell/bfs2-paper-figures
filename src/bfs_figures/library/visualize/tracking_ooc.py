"""Separate masks-only CPU tracking measurements from image-aware GPU comparisons."""

import json
from shutil import copy2

import matplotlib.pyplot as plt
import pandas as pd
from pypdf import PdfWriter

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.performance_scaling import audited_path
from bfs_figures.library.provenance import record_read, write_record
from bfs_figures.settings.export import prepare_figure

GRID = "#dce1e5"
BFS, HOCT, RAM = "#146a96", "#ca732c", "#68737d"


def _style(ax, letter, xlabel, ylabel, xlim, xticks):
    ax.set(xlim=xlim, ylim=(0, None), xlabel=xlabel, ylabel=ylabel)
    ax.set_xticks(xticks)
    ax.grid(visible=True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.19, 1.06, letter, transform=ax.transAxes, fontsize=8, weight="bold")


def _table(ax, rows, labels, bbox):
    table = ax.table(cellText=rows, colLabels=labels, bbox=bbox, cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if row == 0:
            cell.set_facecolor("#e8f1f6")
    return table


def cpu_page(path_pdf, path_svg):
    points = read_csv("tracking_ooc_2026-10-22/points.csv")
    fresh = read_csv("tracking_fresh_2026-10-24/points.csv")
    ladder = points[points.series == "fixed_objects"]
    assert ladder.objects_max.nunique() == 1
    fig, axes = plt.subplots(1, 2, figsize=(174 / 25.4, 166 / 25.4))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.80, bottom=0.44, wspace=0.38)
    fig.text(
        0.035,
        0.97,
        "Out-of-core tracking: measured CPU volume scaling",
        weight="bold",
        fontsize=10,
        va="top",
    )
    fig.text(
        0.035,
        0.93,
        "Masks only · four CPU threads · five frames · 2,400–2,464 objects/frame",
        fontsize=7,
    )
    fig.text(
        0.035,
        0.90,
        "Repeated voxels increase image size while preserving the physical objects.",
        fontsize=7,
    )
    for backend, colour, marker in [("In RAM", RAM, "o"), ("OOC", BFS, "D")]:
        rows = ladder[ladder.backend == backend].sort_values("gvox_frame")
        for ax, field, factor in zip(axes, ["wall_s", "rss_gib"], [1 / 60, 1], strict=True):
            ax.plot(
                rows.gvox_frame,
                rows[field] * factor,
                color=colour,
                marker=marker,
                ms=4,
                lw=0.9,
                label=backend,
            )
    for ax, letter, ylabel in zip(
        axes, ["J", "K"], ["Tracking time (min)", "Peak process RSS (GiB)"], strict=True
    ):
        _style(ax, letter, "Input per frame (Gvox)", ylabel, (0, 50), range(0, 51, 10))
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    ax = fig.add_axes((0.035, 0.17, 0.93, 0.21))
    ax.axis("off")
    ax.text(
        0,
        1,
        "L   Larger object-count demonstrations (three frames each)",
        weight="bold",
        fontsize=8,
    )
    cpu = points[points.arm == "big155_ooc"].iloc[0]
    gpu = fresh[fresh.arm == "tvox_ooc"].iloc[0]
    assert gpu.per_tile_matches_reference and gpu.tracks == 3300 * gpu.tracks_per_tile
    # the caption states one per-tile figure for both rows, so both rows must carry it
    per_tile = {(row.tracks_per_tile, row.parent_links_per_tile) for row in (cpu, gpu)}
    assert len(per_tile) == 1, f"CPU and GPU per-tile counts differ: {per_tile}"
    tracks_per_tile, links_per_tile = per_tile.pop()
    _table(
        ax,
        [
            [
                "CPU, 4 threads",
                f"{cpu.gvox_frame:.1f}",
                f"{cpu.objects_max:,.0f}",
                f"{cpu.wall_s / 60:.1f}",
                f"{cpu.rss_gib:.2f}",
                f"{cpu.tracks:,.0f}",
            ],
            [
                "GPU linking",
                f"{gpu.gvox_frame:,.1f}",
                f"{gpu.objects_max:,.0f}",
                f"{gpu.wall_s / 60:.1f}",
                f"{gpu.rss_gib:.2f}",
                f"{gpu.tracks:,.0f}",
            ],
        ],
        [
            "Linking",
            "Gvox/frame",
            "Objects/frame\n(maximum)",
            "Tracking\n(min)",
            "Peak RSS\n(GiB)",
            "Track IDs",
        ],
        [0, 0.0, 1, 0.76],
    )
    fig.text(
        0.035,
        0.105,
        (
            "Completed measurements, not an established maximum. Both rows average "
            f"{tracks_per_tile:.0f} tracks and {links_per_tile:.0f} parent links per tile, "
            "as the tile tracked alone."
        ),
        fontsize=7,
    )
    fig.text(
        0.035,
        0.073,
        (
            f"Tracking excludes CTC export ({cpu.export_s / 60:.1f} and "
            f"{gpu.export_s / 60:.1f} min). The GPU row scanned slabs within a "
            f"{gpu.slab_budget_gib:.0f} GiB budget and peaked at "
            f"{gpu.gpu_peak_mib / 1024:.1f} GiB of device memory."
        ),
        fontsize=7,
    )
    fig.text(
        0.035,
        0.041,
        (
            "Gvox = 10⁹ voxels; GiB = 1024³ bytes. Code versions and per-tile "
            "links are in the source tables."
        ),
        fontsize=7,
    )
    prepare_figure(fig)
    fig.savefig(path_pdf, dpi=300, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(path_svg, dpi=300, metadata={"Date": None})
    plt.close(fig)


def division_rates(datasets):
    """Return the generator's attempted rate and the realised per-series range.

    The generator attempts divisions at a fixed rate per nucleus and frame and
    cancels the crowded ones, so the realised rate is far lower. Each series' rate
    is its divisions over parent nuclei, pooled across its frame transitions.
    """
    attempted, realised = set(), []
    for name in datasets:
        path = DATA_DIR / f"tracking_fresh_2026-10-24/job5/synth_{name}.json"
        record_read(path)
        synth = json.loads(path.read_text(encoding="utf-8"))
        attempted.add(synth["args"]["div_rate"])
        frames = synth["frames"]
        divisions = sum(frame["divisions"] for frame in frames[1:])
        realised.append(divisions / sum(frame["objects"] for frame in frames[:-1]))
    assert len(attempted) == 1, f"series use different attempted rates: {attempted}"
    return attempted.pop(), min(realised), max(realised)


def gpu_ladder_page(path_pdf, path_svg):
    ladder = pd.read_csv(audited_path("tracking_fresh_2026-10-24/ladder.csv"))
    fits = pd.read_csv(audited_path("tracking_fresh_2026-10-24/fits.csv")).set_index("metric")
    bfs = ladder[(ladder.tracker == "bfs") & (ladder.series == "syn")].sort_values("objects_max")
    control = ladder[ladder.arm == "bfs_ctl1000k_r7"].iloc[0]
    hoct = ladder[ladder.arm == "hoct_syn50k"].iloc[0]
    assert (bfs.status == "ok").all() and bfs.clean.all() and len(bfs) == 5
    assert hoct.status.startswith("GPU limit")
    attempted, low, high = division_rates([*bfs.dataset, control.dataset])
    fig, axes = plt.subplots(1, 3, figsize=(174 / 25.4, 166 / 25.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.50, wspace=0.50)
    fig.text(
        0.035,
        0.97,
        "GPU tracking: 50,000 to 1,000,000 objects per frame",
        weight="bold",
        fontsize=10,
        va="top",
    )
    fig.text(
        0.035,
        0.93,
        f"Synthetic nuclei, radius 3.5 µm, {100 * low:.2f}–{100 * high:.2f}% dividing per frame "
        f"({attempted:.1%} attempted) · ten frames · one GPU under a 90% allocator cap",
        fontsize=7,
    )
    fig.text(
        0.035,
        0.90,
        "Open marker: control of 125,000 nuclei of twice the radius in the same volume as the "
        "1,000,000 point.",
        fontsize=7,
    )
    x = bfs.objects_mean / 1000
    columns = [
        ("M", "s_per_frame", 1, "Wall time per frame (s)", "s_per_frame"),
        ("N", "peak_ram_gb", 1, "Peak host memory (GiB)", "peak_ram_gb"),
        ("O", "gpu_device_gb", 1, "GPU memory, whole device (GiB)", None),
    ]
    for ax, (letter, field, factor, ylabel, fit) in zip(axes, columns, strict=True):
        ax.plot(x, bfs[field] * factor, color=BFS, marker="o", ms=4, lw=0.9, label="BFS")
        ax.plot(
            control.objects_mean / 1000,
            control[field] * factor,
            color=BFS,
            marker="o",
            ms=4,
            mfc="white",
            ls="none",
            label="BFS control",
        )
        ax.scatter(
            hoct.objects_mean / 1000,
            hoct[field] * factor,
            color=HOCT,
            marker="x",
            s=28,
            linewidths=1,
            zorder=5,
            label="HOCT limit",
        )
        _style(ax, letter, "Objects per frame (thousands)", ylabel, (0, 1100), range(0, 1101, 250))
        if fit:
            row = fits.loc[fit]
            ax.text(
                0.04,
                0.96,
                f"exponent {row.b:.2f} ± {row.ci95:.2f}",
                transform=ax.transAxes,
                fontsize=7,
                va="top",
            )
    axes[2].set_ylim(0, 50)
    axes[2].axhline(43.0, color="#555555", lw=0.6, ls="--")
    axes[2].text(1080, 44.5, "90% cap", fontsize=7, color="#555555", ha="right")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    ax = fig.add_axes((0.035, 0.14, 0.93, 0.27))
    ax.axis("off")
    ax.text(
        0, 1, "P   Exact CTC scores against the generator ground truth", weight="bold", fontsize=8
    )
    rows = []
    for _, r in [*bfs.iterrows(), (None, control)]:
        rows.append(
            [
                "BFS" if r.series == "syn" else "BFS control",
                f"{r.objects_max:,.0f}",
                f"{r.gvox_per_frame:.2f}",
                f"{r.s_per_frame:,.0f}",
                f"{r.peak_ram_gb:.1f}",
                f"{r.gpu_device_gb:.2f}",
                f"{r.TRA:.4f}",
                f"{r.LNK:.4f}",
                f"{r['BIO(0)']:.3f}",
                f"{r['OP_CLB(0)']:.3f}",
            ]
        )
    rows.append(
        [
            "HOCT",
            f"{hoct.objects_max:,.0f}",
            f"{hoct.gvox_per_frame:.2f}",
            "limit",
            f"{hoct.peak_ram_gb:.1f}",
            f"{hoct.gpu_device_gb:.1f}",
            "–",
            "–",
            "–",
            "–",
        ]
    )
    _table(
        ax,
        rows,
        [
            "Tracker",
            "Objects/frame\n(maximum)",
            "Gvox/\nframe",
            "s/frame",
            "Host\n(GiB)",
            "GPU\n(GiB)",
            "TRA",
            "LNK",
            "BIO(0)",
            "OP_CLB(0)",
        ],
        [0, 0.0, 1, 0.84],
    )
    fig.text(
        0.035,
        0.105,
        (
            "HOCT at 50,000 objects/frame requested 13.05 GiB with 30.55 GiB allocated against the "
            "43.0 GiB cap; without the cap it exhausted the 47.8 GiB device."
        ),
        fontsize=7,
    )
    time_fit, host_fit, gpu_fit = (
        fits.loc[m] for m in ("s_per_frame", "peak_ram_gb", "gpu_alloc_gb")
    )
    fig.text(
        0.035,
        0.073,
        (
            f"Exponents fit the five BFS points (R² {time_fit.r2:.4f} time, "
            f"{host_fit.r2:.3f} host); BFS's own GPU allocation, not plotted, gives "
            f"{gpu_fit.b:.2f} ± {gpu_fit.ci95:.2f}, unresolved."
        ),
        fontsize=7,
    )
    fig.text(
        0.035,
        0.041,
        (
            "In-memory GPU path on BFS2 2f8bea617; wall time includes the CTC export. Scores are "
            "py-ctcmetrics on exact generator counts (Table S4)."
        ),
        fontsize=7,
    )
    prepare_figure(fig)
    fig.savefig(path_pdf, dpi=300, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(path_svg, dpi=300, metadata={"Date": None})
    plt.close(fig)


def append_cpu_page(out, stem):
    """Append the CPU out-of-core page and the GPU object ladder page to page 1."""
    page1 = out / f"{stem}_page1.pdf"
    copy2(out / f"{stem}.pdf", page1)
    pages = {1: page1}
    for number, draw in ((2, cpu_page), (3, gpu_ladder_page)):
        pages[number] = out / f"{stem}_page{number}.pdf"
        draw(pages[number], out / f"{stem}_page{number}.svg")
    writer = PdfWriter()
    for number in sorted(pages):
        writer.append(pages[number])
    writer.write(out / f"{stem}.pdf")
    writer.close()
    copy2(out / f"{stem}.pdf", out / f"{stem}.ai")
    outputs = {ext: out / f"{stem}.{ext}" for ext in ("pdf", "ai", "svg")}
    for number, path in pages.items():
        outputs[f"page{number}.pdf"] = path
        if number > 1:
            outputs[f"page{number}.svg"] = out / f"{stem}_page{number}.svg"
    write_record(stem, out, outputs)
    return outputs
