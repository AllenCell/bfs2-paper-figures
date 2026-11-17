"""Panel primitives and page assembly.

Figures are composed, not plotted. Each panel is drawn by its own function into
its own SVG at an explicit size; the figure module then places those SVGs on a
page at explicit millimetre coordinates. Two things fall out of that:

* a panel can be regenerated on its own (``bfs-figures figure-4 A``) while the
  rest of the page is filled with correctly-sized grey placeholders, so the
  layout is always reviewable even mid-build;
* hand-drawn panels -- the Figure 1 schematic -- drop into the same page as any
  other SVG, with no special case.

Coordinates are millimetres throughout, because that is the unit Cell Reports
Methods states its column widths in. They are converted to points only at the
SVG boundary.
"""

from __future__ import annotations

import textwrap
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import INK, MUTED

__all__ = [
    "PANEL_FORMATS",
    "FigurePanel",
    "build_figure_from_panels",
    "figure_panel",
    "get_output_path",
    "panel_label",
    "parse_placeholder_panels",
    "save_panel",
    "scale_bar",
]

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
PT_PER_IN = 72.0
PT_PER_MM = PT_PER_IN / spec.MM_PER_INCH

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


# --------------------------------------------------------------------------
# Output location
# --------------------------------------------------------------------------


def repo_root() -> Path:
    """The repository root, found by walking up from this file."""
    return Path(__file__).resolve().parents[3]


def get_output_path(
    workflow_file: str | Path,
    *subdirs: str,
    include_date: bool = True,
    create: bool = True,
) -> Path:
    """Return ``results/YYYY-MM-DD/<workflow-stem>/<subdirs...>`` and create it.

    Every workflow calls this with ``__file__``, so outputs are namespaced by the
    thing that produced them and by the day it ran. Nothing overwrites a previous
    day's build, which matters when a figure is being iterated with a co-author.
    """
    stem = Path(workflow_file).stem
    parts: list[str] = []
    if include_date:
        parts.append(date.today().isoformat())
    parts.append(stem)
    parts.extend(subdirs)
    path = repo_root().joinpath("results", *parts)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# In-panel annotation
# --------------------------------------------------------------------------


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.06) -> None:
    """Draw a panel letter in CRM's uppercase convention.

    Cell Reports Methods uses capitals (A, B, C), not Nature's lowercase. The
    letter is uppercased here rather than trusted to the caller, so a stray
    lowercase argument cannot reach the page.
    """
    ax.text(
        x,
        y,
        letter.upper(),
        transform=ax.transAxes,
        fontsize=spec.FONTSIZE_PANEL_LABEL,
        fontweight="bold",
        color=INK,
        ha="left",
        va="baseline",
    )


def scale_bar(
    ax,
    length_um: float,
    um_per_px: float,
    *,
    location: str = "lower right",
    color: str = spec.SCALE_BAR_COLOR,
    pad_px: float = 8.0,
    label: bool = False,
) -> None:
    """Draw a scale bar on a micrograph panel.

    CRM requires a scale bar -- not a magnification value -- on every micrograph,
    with its length stated in the legend. ``label=False`` is therefore the
    default: the number belongs in the legend, not burned into the panel.

    Assumes ``ax`` is showing an image in pixel coordinates (the matplotlib
    default for ``imshow``).
    """
    length_px = length_um / um_per_px
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    x_start = x1 - pad_px - length_px if "right" in location else x0 + pad_px
    y = y1 - pad_px if "lower" in location else y0 + pad_px

    ax.plot(
        [x_start, x_start + length_px],
        [y, y],
        color=color,
        linewidth=spec.SCALE_BAR_LINEWIDTH_PT,
        solid_capstyle="butt",
        zorder=10,
    )
    if label:
        ax.text(
            x_start + length_px / 2,
            y - pad_px * 0.4,
            f"{length_um:g} µm",
            color=color,
            fontsize=spec.FONTSIZE_TICK,
            ha="center",
            va="bottom",
            zorder=10,
        )


# --------------------------------------------------------------------------
# Saving a single panel
# --------------------------------------------------------------------------


PANEL_FORMATS: tuple[str, ...] = ("svg", "pdf")
"""Every panel is written in both, because the page is assembled twice.

The SVG page is composed by nesting elements; the PDF page is composed by
transforming page objects. Both are lossless and neither resamples, so a panel
has to exist in both formats for the two assemblies to agree.
"""


def save_panel(
    fig,
    output_path: Path,
    name: str,
    *,
    dpi: int | None = None,
    formats: Sequence[str] = PANEL_FORMATS,
) -> Path:
    """Write one panel in each vector format and return the SVG path.

    ``bbox_inches=None`` is deliberate: the panel must come out at exactly the
    figure size it was created with, or it cannot be placed at a known
    millimetre coordinate on the page.
    """
    from bfs_figures.settings.export import prepare_figure

    prepare_figure(fig)
    output_path.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(
            output_path / f"{name}.{fmt}",
            format=fmt,
            dpi=dpi or spec.FIGURE_SAVE_DPI,
            bbox_inches=None,
            # A build timestamp would make every rebuild differ; provenance records the date.
            metadata={"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(fmt),
        )
    return output_path / f"{name}.svg"


# --------------------------------------------------------------------------
# Placeholders, so a partial rebuild still lays out
# --------------------------------------------------------------------------


def parse_placeholder_panels(
    include_panels: Sequence[str] | None,
    all_panels: Sequence[str],
) -> dict[str, dict[str, bool]]:
    """Map every panel letter to ``{"placeholder": bool}``.

    ``include_panels=None`` builds everything. Otherwise the named panels are
    built and the rest become placeholders. Letters are matched case-insensitively
    so ``figure-4 a`` and ``figure-4 A`` behave the same.
    """
    # Every figure workflow calls this once, before it reads anything, so it is
    # the natural place to start a fresh provenance record. _READS is
    # process-global, and without this a second figure built in the same process
    # would inherit the first one's inputs.
    from bfs_figures.library.provenance import reset_reads

    reset_reads(
        complete_figure=include_panels is None
        or {p.upper() for p in include_panels} == {p.upper() for p in all_panels}
    )

    if include_panels is None:
        return {p: {"placeholder": False} for p in all_panels}

    requested = {p.upper() for p in include_panels}
    unknown = requested - {p.upper() for p in all_panels}
    if unknown:
        raise ValueError(f"unknown panel(s) {sorted(unknown)}; this figure has {list(all_panels)}")
    return {p: {"placeholder": p.upper() not in requested} for p in all_panels}


def build_empty_panel(
    output_path: Path,
    name: str,
    description: str,
    figure_size: tuple[float, float],
) -> Path:
    """Write a correctly-sized grey box carrying the panel's description.

    The description comes from the ``@figure_panel`` decorator, so a placeholder
    page still reads as a plan of the figure rather than as a page of blanks.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figure_size)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.add_patch(
        plt.Rectangle(
            (0.01, 0.01),
            0.98,
            0.98,
            facecolor="#F2F4F6",
            edgecolor="#C3CAD2",
            linewidth=0.6,
            linestyle=(0, (3, 2)),
        )
    )
    ax.text(
        0.5,
        0.5,
        textwrap.fill(description, width=44),
        ha="center",
        va="center",
        fontsize=spec.FONTSIZE_TICK,
        color=MUTED,
    )
    target = save_panel(fig, output_path, name)
    plt.close(fig)
    return target


def figure_panel(description: str) -> Callable:
    """Mark a function as a figure panel and give it placeholder behaviour.

    The wrapped function must accept ``output_path`` and ``figure_size`` and
    return the ``Path`` of the SVG it wrote. When called with
    ``placeholder=True`` it is not run at all; a grey box of the same size is
    written instead, labelled with ``description``.
    """

    def decorate(func: Callable) -> Callable:
        def wrapper(
            output_path: Path,
            *args,
            figure_size: tuple[float, float],
            placeholder: bool = False,
            **kwargs,
        ) -> Path:
            # Honour an explicit `name=` so two placeholders drawn by the same
            # panel function cannot collide on one filename.
            name = kwargs.get("name", func.__name__)
            if placeholder:
                return build_empty_panel(output_path, name, description, figure_size)
            return func(output_path, *args, figure_size=figure_size, **kwargs)

        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        wrapper.panel_description = description  # type: ignore[attr-defined]
        return wrapper

    return decorate


# --------------------------------------------------------------------------
# Page assembly
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FigurePanel:
    """One panel placed on the page.

    ``x_mm``/``y_mm`` are the panel's top-left corner measured from the page's
    top-left. ``letter`` is drawn at that corner, offset by
    ``label_dx_mm``/``label_dy_mm``; pass ``letter=None`` for a panel that is
    part of a lettered group rather than lettered itself.
    """

    letter: str | None
    path: Path
    x_mm: float
    y_mm: float
    label_dx_mm: float = 0.0
    label_dy_mm: float = 3.2


def _panel_size_pt(root: ET.Element) -> tuple[float, float]:
    """Read a panel SVG's intrinsic size in points, preferring the viewBox."""
    view_box = root.get("viewBox")
    if view_box:
        _, _, width, height = (float(v) for v in view_box.replace(",", " ").split())
        return width, height

    def parse(value: str | None) -> float:
        if value is None:
            raise ValueError("panel SVG has neither a viewBox nor width/height")
        return float(value.rstrip("pt").rstrip("px"))

    return parse(root.get("width")), parse(root.get("height"))


def _assemble_svg(
    panels: Iterable[FigurePanel],
    output_file: Path,
    *,
    width: spec.ColumnWidth | float = "full",
    height_mm: float,
) -> Path:
    """Compose panel SVGs onto one page and write the assembled figure.

    Each panel is nested as a child ``<svg>`` with its own ``x``/``y``, which
    preserves the panel's internal coordinate system exactly -- no rescaling, no
    resampling of anything it embeds.

    Raises if a panel would run off the page, because a figure that overflows its
    column is a figure the journal will reject or silently reflow.
    """
    width_mm = spec.COLUMN_WIDTHS_MM[width] if isinstance(width, str) else float(width)
    page_w_pt = width_mm * PT_PER_MM
    page_h_pt = height_mm * PT_PER_MM

    if height_mm > spec.MAX_PAGE_IN[1] * spec.MM_PER_INCH:
        raise ValueError(
            f"page height {height_mm} mm exceeds the single-page limit "
            f"({spec.MAX_PAGE_IN[1] * spec.MM_PER_INCH:.0f} mm)"
        )

    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "width": f"{page_w_pt:.3f}pt",
            "height": f"{page_h_pt:.3f}pt",
            "viewBox": f"0 0 {page_w_pt:.3f} {page_h_pt:.3f}",
            "version": "1.1",
        },
    )
    ET.SubElement(
        root,
        f"{{{SVG_NS}}}rect",
        {"x": "0", "y": "0", "width": "100%", "height": "100%", "fill": "#FFFFFF"},
    )

    overflow: list[str] = []
    for panel in panels:
        child = ET.parse(panel.path).getroot()
        w_pt, h_pt = _panel_size_pt(child)
        x_pt = panel.x_mm * PT_PER_MM
        y_pt = panel.y_mm * PT_PER_MM

        if x_pt + w_pt > page_w_pt + 0.5 or y_pt + h_pt > page_h_pt + 0.5:
            overflow.append(
                f"{panel.letter or panel.path.stem}: extends to "
                f"({(x_pt + w_pt) / PT_PER_MM:.1f}, {(y_pt + h_pt) / PT_PER_MM:.1f}) mm"
            )

        child.set("x", f"{x_pt:.3f}")
        child.set("y", f"{y_pt:.3f}")
        child.set("width", f"{w_pt:.3f}")
        child.set("height", f"{h_pt:.3f}")
        root.append(child)

        if panel.letter:
            label = ET.SubElement(
                root,
                f"{{{SVG_NS}}}text",
                {
                    "x": f"{x_pt + panel.label_dx_mm * PT_PER_MM:.3f}",
                    "y": f"{y_pt + panel.label_dy_mm * PT_PER_MM:.3f}",
                    "font-family": ", ".join(spec.FONT_STACK),
                    "font-size": f"{spec.FONTSIZE_PANEL_LABEL}",
                    "font-weight": "bold",
                    "fill": INK,
                },
            )
            label.text = panel.letter.upper()

    if overflow:
        raise ValueError(
            f"panels overflow the {width_mm:.0f} x {height_mm:.0f} mm page:\n  "
            + "\n  ".join(overflow)
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output_file, encoding="utf-8", xml_declaration=True)
    return output_file


def _assemble_pdf(
    panels: Sequence[FigurePanel],
    output_file: Path,
    *,
    page_w_pt: float,
    page_h_pt: float,
) -> Path:
    """Compose the panels' PDF siblings onto one PDF page.

    Built by transforming page objects rather than by converting the SVG, so the
    result is the vector content matplotlib emitted -- curves stay curves and
    text stays text. With ``pdf.fonttype 42`` the fonts are embedded as TrueType
    subsets, which is what makes every label selectable and editable once the
    file is opened in Illustrator.

    PDF's origin is bottom-left while :class:`FigurePanel` measures from the
    top-left, so each panel's y is flipped here rather than in the caller.
    """
    from pypdf import PageObject, PdfReader, PdfWriter, Transformation

    page = PageObject.create_blank_page(width=page_w_pt, height=page_h_pt)

    for panel in panels:
        panel_pdf = panel.path.with_suffix(".pdf")
        if not panel_pdf.exists():
            raise FileNotFoundError(
                f"{panel_pdf.name} is missing. Panels must be saved with "
                f"save_panel(), which writes {', '.join(PANEL_FORMATS)}."
            )
        source = PdfReader(panel_pdf).pages[0]
        height_pt = float(source.mediabox.height)
        page.merge_transformed_page(
            source,
            Transformation().translate(
                panel.x_mm * PT_PER_MM,
                page_h_pt - panel.y_mm * PT_PER_MM - height_pt,
            ),
        )

    overlay = _letter_overlay(panels, page_w_pt, page_h_pt, output_file.parent)
    if overlay is not None:
        page.merge_page(PdfReader(overlay).pages[0])

    writer = PdfWriter()
    writer.add_page(page)
    # Lossless compression of the assembled vector stream; no rasterization.
    for assembled in writer.pages:
        assembled.compress_content_streams(level=9)
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("wb") as handle:
        writer.write(handle)
    return output_file


def _letter_overlay(
    panels: Sequence[FigurePanel],
    page_w_pt: float,
    page_h_pt: float,
    scratch_dir: Path,
) -> Path | None:
    """Draw the panel letters as a transparent, page-sized PDF layer.

    Typesetting them through matplotlib rather than emitting raw PDF operators
    keeps them in the same embedded font as every other label on the page, so a
    letter and an axis label are the same object to Illustrator.
    """
    lettered = [p for p in panels if p.letter]
    if not lettered:
        return None

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(page_w_pt / PT_PER_IN, page_h_pt / PT_PER_IN))
    for panel in lettered:
        x_pt = (panel.x_mm + panel.label_dx_mm) * PT_PER_MM
        y_pt = (panel.y_mm + panel.label_dy_mm) * PT_PER_MM
        fig.text(
            x_pt / page_w_pt,
            1.0 - y_pt / page_h_pt,
            panel.letter.upper(),
            fontsize=spec.FONTSIZE_PANEL_LABEL,
            fontweight="bold",
            color=INK,
            ha="left",
            va="baseline",
        )
    target = scratch_dir / "_panel_letters.pdf"
    fig.savefig(
        target,
        format="pdf",
        transparent=True,
        bbox_inches=None,
        metadata={"CreationDate": None},
    )
    plt.close(fig)
    return target


def build_figure_from_panels(
    panels: Iterable[FigurePanel],
    output_file: Path,
    *,
    width: spec.ColumnWidth | float = "full",
    height_mm: float,
    formats: Sequence[str] = ("svg", "pdf", "ai"),
    artwork_profile: str = "initial",
) -> dict[str, Path]:
    """Compose panels onto one page and write it in every requested format.

    Returns a mapping of extension to path.

    ``ai`` is a PDF-compatible Illustrator file: byte-identical to the PDF, with
    the extension Illustrator associates with itself. That is the same thing
    Illustrator writes when "Create PDF Compatible File" is ticked, which is its
    default -- so the file opens natively, with every panel as an editable
    vector group. It is not a round-tripped native ``.ai``, because writing one
    of those requires Illustrator itself.
    """
    panels = list(panels)
    width_mm = spec.COLUMN_WIDTHS_MM[width] if isinstance(width, str) else float(width)
    written: dict[str, Path] = {}

    # The SVG assembler carries the geometry checks, so run it first whatever
    # was asked for: an overflowing page must fail before anything is written.
    svg_path = _assemble_svg(
        panels, output_file.with_suffix(".svg"), width=width, height_mm=height_mm
    )
    if "svg" in formats:
        written["svg"] = svg_path
    else:
        svg_path.unlink()

    if {"pdf", "ai"} & set(formats):
        pdf_path = _assemble_pdf(
            panels,
            output_file.with_suffix(".pdf"),
            page_w_pt=width_mm * PT_PER_MM,
            page_h_pt=height_mm * PT_PER_MM,
        )
        from bfs_figures.library.pdf_spec import require_pdf_spec

        require_pdf_spec(pdf_path, profile=artwork_profile)
        if "ai" in formats:
            ai_path = output_file.with_suffix(".ai")
            ai_path.write_bytes(pdf_path.read_bytes())
            written["ai"] = ai_path
        if "pdf" in formats:
            written["pdf"] = pdf_path
        else:
            pdf_path.unlink()

        scratch = output_file.parent / "_panel_letters.pdf"
        scratch.unlink(missing_ok=True)

    # Every figure passes through here, so this is where the account of how it
    # was built gets written, beside the files it describes.
    from bfs_figures.library.provenance import write_record

    write_record(output_file.stem, output_file.parent, written)

    return written
