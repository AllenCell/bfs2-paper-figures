"""**Graphical abstract**. One pipeline, multiple modalities supported

#graphical-abstract

## Legend

BFS 2 restores, segments and tracks living cells in 3D across imaging
modalities. Each column is one modality and reads from top to bottom.
Spinning disk: membrane (magenta) and nuclei (cyan) of a live hiPSC lumenoid,
the 3D cell masks cut away to show the lumen, and the 3D nuclear masks. Light-sheet: a low-light nuclear volume as
acquired, the same volume after BFS 2 restoration, and tracked nuclear masks
colored by lineage, with white rings marking divisions. Label-free: a
brightfield volume, the nuclear (cyan) and cell-boundary (magenta) channels
predicted from it by BFS 2, and instance masks of cells, nuclei and mitochondria.
Mask colors distinguish instances and do not represent cell classes. The
lower icons are schematics of the reported outputs, not measurements.

Every tile is a fixed crop of a rendered BFS 2 summary movie or still; source
files, frame times, crop boxes and hashes are recorded in
`data/abstract_modalities/metadata.json`. Scale bars: 20 µm, redrawn at the
length each source render drew; in the perspective 3D views the bar applies at
the render's reference plane only. Display processing is programmatic, applied
to the whole tile, and limited to the following. Crops are resampled to the
tile size with a Lanczos filter. The spinning-disk input merges the movie's two
grayscale views as magenta and cyan. The nuclear view is multiplied by 2.2.
The membrane view is multiplied by 3.0 and raised to a gamma of 0.6 so that
the fainter cell edges are visible. The brightfield
tile is stretched linearly between the 1st and 99th percentiles of the rendered
volume, excluding the black surround, then raised to a gamma of 0.7 to show the
dark interior. The predicted cell-boundary channel, taken as the magenta
component of the rendered composite (the smaller of red and blue, minus
green), is multiplied by 3.5 and raised to a gamma of 0.65 so that the fainter
boundaries at the edge of the lumenoid are visible; the predicted nuclear
channel is unchanged. The label-free instance masks are multiplied by 1.4.
No local or object-specific adjustment is applied, values are clipped at white,
and the remaining tiles are shown as rendered. Brightness is not a calibrated intensity
comparison between tiles. These are model outputs, not independent
ground-truth accuracy. The export is a 1200 × 1200-pixel, 300 dpi RGB image
with 12–13 pt text.

## Example usage

```bash
bfs-figures graphical-abstract
```
"""

from __future__ import annotations

PX = 1200
DPI = 300

MARGIN, GUTTER = 14, 12
TILE_W = (PX - 2 * MARGIN - 2 * GUTTER) // 3
TILE_H = 287
ROW_TOP = 68
ROW_GAP = 62
"""Pixels from the top edge; the step labels sit wholly inside the row gaps."""

SPINNING_GAIN = 2.2
MEMBRANE_GAIN = 3.0
MEMBRANE_GAMMA = 0.6
BOUNDARY_GAIN = 3.5
BOUNDARY_GAMMA = 0.65
BRIGHTFIELD_PERCENTILES = (1, 99)
BRIGHTFIELD_GAMMA = 0.7
MASK_GAIN = 1.4
"""Linear display multipliers, uniform over a tile. The legend states each one."""

COLUMNS = [
    ("Spinning disk", ["spinning_input", "spinning_cell_masks", "spinning_nuclear_masks"]),
    ("Light-sheet", ["lowlight_raw", "lowlight_restored", "tracked"]),
    ("Label-free", ["labelfree_brightfield", "labelfree_virtual", "labelfree_masks"]),
]
STEPS = [["Cell masks", "Nuclear masks"], ["Restore", "Track"], ["Nuclei + cells", "Segment"]]
"""The step that produces the tile below each label."""


def main() -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
    from PIL import Image

    from bfs_figures.library.data import load_abstract_tiles
    from bfs_figures.library.pdf_spec import require_abstract_tiff, require_pdf_spec
    from bfs_figures.library.provenance import reset_reads, write_record
    from bfs_figures.settings.export import prepare_figure
    from bfs_figures.settings.panels import get_output_path
    from bfs_figures.settings.style import use_crm_style
    from bfs_figures.workflows.testing.check_figure_layout import check_pdf

    reset_reads()
    use_crm_style(strict=True)
    out = get_output_path(__file__)
    tiles, saved = load_abstract_tiles()

    def gain(rgb, factor):
        return np.clip(rgb.astype(float) * factor, 0, 255)

    membrane = tiles["spinning_membrane"].max(axis=2).astype(float)
    nuclei = tiles["spinning_nuclei"].max(axis=2).astype(float)
    magenta, cyan = np.array([1.0, 0.36, 0.9]), np.array([0.35, 0.86, 1.0])
    views = {name: array.astype(float) for name, array in tiles.items()}
    views["spinning_input"] = np.maximum(
        (255 * (gain(membrane, MEMBRANE_GAIN) / 255) ** MEMBRANE_GAMMA)[..., None] * magenta,
        gain(nuclei, SPINNING_GAIN)[..., None] * cyan,
    )
    # The cell-boundary prediction is the magenta part of the rendered composite. It fades
    # toward the edge of the lumenoid, so it is lifted with a gain and a gamma below one.
    virtual = tiles["labelfree_virtual"].astype(float) / 255
    boundary = np.clip(np.minimum(virtual[..., 0], virtual[..., 2]) - virtual[..., 1], 0, 1)
    lifted = np.clip(boundary * BOUNDARY_GAIN, 0, 1) ** BOUNDARY_GAMMA
    views["labelfree_virtual"] = 255 * np.maximum(virtual, lifted[..., None] * [1, 0.25, 1])
    # Brightfield: stretch between percentiles of the rendered volume, ignoring the black
    # surround, then brighten the dark interior with a gamma below one.
    brightfield = tiles["labelfree_brightfield"].astype(float)
    inside = brightfield.max(axis=2) > 8
    low, high = np.percentile(brightfield.max(axis=2)[inside], BRIGHTFIELD_PERCENTILES)
    stretched = np.clip((brightfield - low) / (high - low), 0, 1) ** BRIGHTFIELD_GAMMA
    views["labelfree_brightfield"] = 255 * stretched
    views["labelfree_masks"] = gain(tiles["labelfree_masks"], MASK_GAIN)
    scale_source = {"spinning_input": "spinning_membrane"}

    ink, teal, panel = "#102936", "#008D8B", "#EAF6F4"
    fig = plt.figure(figsize=(PX / DPI, PX / DPI), dpi=DPI, facecolor="white")

    def fx(x):
        return x / PX

    def fy(y):
        return 1 - y / PX

    def text(x, y, words, size=12, color=ink, **kw):
        return fig.text(
            fx(x), fy(y), words, ha="center", va="center", fontsize=size, color=color, **kw
        )

    def box(x0, y0, x1, y1, color, radius=14, zorder=1):
        fig.add_artist(
            FancyBboxPatch(
                (fx(x0 + radius), fy(y1 - radius)),
                fx(x1 - x0 - 2 * radius),
                (y1 - y0 - 2 * radius) / PX,
                boxstyle=f"round,pad={radius / PX},rounding_size={radius / PX}",
                transform=fig.transFigure,
                facecolor=color,
                linewidth=0,
                zorder=zorder,
            )
        )

    def chip(cx, cy, words, fill, color):
        label = text(cx, cy + 1, words, 12, color, weight="bold")
        half_width = label.get_window_extent(fig.canvas.get_renderer()).width / 2 + 12
        if half_width > TILE_W / 2:
            raise ValueError(f"{words!r} is wider than its column at 12 pt")
        box(cx - half_width, cy - 27, cx + half_width, cy + 27, fill, radius=22)

    row_y = [ROW_TOP + k * (TILE_H + ROW_GAP) for k in range(3)]
    for column, (title, names) in enumerate(COLUMNS):
        x0 = MARGIN + column * (TILE_W + GUTTER)
        cx = x0 + TILE_W / 2
        chip(cx, 34, title, panel, ink)
        for row, name in enumerate(names):
            rgb = np.clip(views[name], 0, 255).astype(np.uint8)
            source_width = rgb.shape[1]
            shown = Image.fromarray(rgb).resize((TILE_W, TILE_H), Image.Resampling.LANCZOS)
            ax = fig.add_axes((fx(x0), fy(row_y[row] + TILE_H), TILE_W / PX, TILE_H / PX))
            ax.imshow(np.asarray(shown), extent=(0, TILE_W, TILE_H, 0), interpolation="nearest")
            ax.set(xlim=(0, TILE_W), ylim=(TILE_H, 0))
            ax.set_axis_off()
            record = saved["tiles"][scale_source.get(name, name)]
            bar = record["source_px_per_20um"] * TILE_W / source_width
            ax.plot(
                [TILE_W - 16 - bar, TILE_W - 16],
                [TILE_H - 16, TILE_H - 16],
                color="white",
                lw=1.5,
                solid_capstyle="butt",
            )
            if row < 2:
                chip(cx, row_y[row] + TILE_H + ROW_GAP / 2, STEPS[column][row], teal, "white")
    # Deliberately schematic icons: no synthetic data are presented as measurements.
    band_top, band_bottom = row_y[2] + TILE_H + 10, row_y[2] + TILE_H + 70
    box(MARGIN, band_top, PX - MARGIN, band_bottom, panel, zorder=-1)
    palette = ["#3ACEBF", "#FBBF51", "#9479D9", "#6CB3F0"]
    for center, title in [(200, "Lineages"), (600, "3D shape"), (1000, "Organelles")]:
        size = 46
        left = center - 160
        ax = fig.add_axes((fx(left), fy(band_bottom - 7), size / PX, size / PX))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        if title == "Lineages":
            for end in (0.12, 0.88):
                ax.plot([0.5, 0.5, end, end], [0.95, 0.55, 0.55, 0.1], color=ink, lw=1.0)
            for (x, y), color in zip(
                [(0.5, 0.9), (0.12, 0.12), (0.88, 0.12)], palette, strict=False
            ):
                ax.add_patch(Circle((x, y), 0.12, facecolor=color, linewidth=0, zorder=3))
        elif title == "3D shape":
            for (x, y), color in zip(
                [(0.27, 0.68), (0.73, 0.68), (0.5, 0.27)], palette, strict=False
            ):
                angles = np.pi / 3 * np.arange(6) + 0.2
                points = np.column_stack([x + 0.26 * np.cos(angles), y + 0.26 * np.sin(angles)])
                ax.add_patch(Polygon(points, facecolor=color, linewidth=0))
        else:
            ax.add_patch(Rectangle((0.02, 0.12), 0.96, 0.76, facecolor="white", linewidth=0))
            for x, y, phase in [
                (0.2, 0.68, 0.0),
                (0.58, 0.72, 1.4),
                (0.24, 0.3, 0.7),
                (0.6, 0.3, 2.2),
            ]:
                t = np.linspace(0, 1, 24)
                ax.plot(x + 0.22 * t, y + 0.07 * np.sin(9 * t + phase), color=palette[2], lw=1.2)
        fig.text(
            fx(left + size + 12),
            fy((band_top + band_bottom) / 2 - 1),
            title,
            ha="left",
            va="center",
            fontsize=12,
            color=ink,
            weight="bold",
        )
    text(PX / 2, 1164, "One pipeline, multiple modalities supported", 13, weight="bold")

    prepare_figure(fig, minimum_font=12)
    pdf = out / "graphical_abstract.pdf"
    tif = out / "graphical_abstract.tif"
    png = out / "graphical_abstract.png"
    fig.savefig(pdf, dpi=DPI, facecolor="white", metadata={"CreationDate": None})
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(tif, dpi=DPI, format="tiff", facecolor="white")
    plt.close(fig)
    with Image.open(tif) as im:
        rgb = im.convert("RGB")
    rgb.save(tif, compression="tiff_lzw", dpi=(DPI, DPI))
    require_pdf_spec(pdf, graphical_abstract=True)
    require_abstract_tiff(tif)
    collisions, _ = check_pdf(pdf)
    if collisions:
        raise ValueError(f"Graphical abstract text collisions: {collisions}")
    write_record("graphical_abstract", out, {".pdf": pdf, ".tif": tif, ".png": png})
    return f"wrote {pdf} and {PX} × {PX} RGB TIFF/PNG at {DPI} dpi"
