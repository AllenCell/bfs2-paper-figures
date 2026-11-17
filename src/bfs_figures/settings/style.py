"""Applying the figure style, and making sure the right font is actually used.

Cell Reports Methods asks for Avenir, or Arial where Avenir is unavailable, and
separately requires that fonts always be embedded. Naming a font in the style
file satisfies neither on its own: if matplotlib cannot find the family it falls
back silently, embeds the fallback, and the figure ships in the wrong typeface
with nothing in the output to say so.

So every figure calls :func:`use_crm_style` instead of ``plt.style.use``. It
registers whatever acceptable font it can find -- including Arial from a Windows
installation, which is how this reaches a WSL checkout -- applies the style, and
says out loud which family the figure will actually be set in.
"""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path

from bfs_figures.settings import figures as spec

__all__ = ["ACCEPTABLE_FAMILIES", "register_fonts", "resolved_family", "use_crm_style"]

STYLE_NAME = "bfs_figures.figure"

FONT_DIRECTORIES: tuple[Path, ...] = (
    Path("/mnt/c/Windows/Fonts"),  # WSL, reaching the Windows font store
    Path("C:/Windows/Fonts"),
    Path("/Library/Fonts"),  # macOS
    Path("/System/Library/Fonts"),
    Path.home() / "Library" / "Fonts",
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".fonts",
)

WANTED_FILES: tuple[str, ...] = (
    "avenir.ttc",
    "avenir.ttf",
    "avenirnext.ttc",
    "arial.ttf",
    "arialbd.ttf",
    "ariali.ttf",
    "arialbi.ttf",
)

ACCEPTABLE_FAMILIES: tuple[str, ...] = (
    "Avenir",
    "Avenir Next",
    "Arial",
    # Metrically identical to Arial: same advance widths, so a layout set in one
    # is identical in the other. Acceptable when Arial itself is absent.
    "Liberation Sans",
    "Helvetica",
    "Nimbus Sans",
)


@cache
def register_fonts() -> tuple[str, ...]:
    """Add any Avenir or Arial files found on this machine to matplotlib.

    Returns the families that became available as a result. Cached, because
    scanning the font directories is slow and the answer cannot change within a
    run.
    """
    from matplotlib import font_manager

    added: set[str] = set()
    for directory in FONT_DIRECTORIES:
        if not directory.is_dir():
            continue
        for filename in WANTED_FILES:
            path = directory / filename
            if not path.is_file():
                continue
            try:
                font_manager.fontManager.addfont(str(path))
                added.add(font_manager.FontProperties(fname=str(path)).get_name())
            except (RuntimeError, OSError):
                # A font file the platform will not parse is not worth failing a
                # figure build over; the caller is told what was resolved anyway.
                continue
    return tuple(sorted(added))


def available_families() -> set[str]:
    from matplotlib import font_manager

    return {f.name for f in font_manager.fontManager.ttflist}


def resolved_family() -> str:
    """The best available font the journal would accept, or DejaVu as a last resort.

    The configured stack ends in DejaVu Sans so that matplotlib always has
    something to draw with, but DejaVu is not a face the journal accepts. Walking
    the stack in order would therefore pick it the moment Arial is absent and
    never reach a metric-compatible substitute like Liberation Sans, which is
    exactly what happens on a CI runner. Acceptable faces are considered first,
    and the unacceptable fallback only if nothing else exists.
    """
    available = available_families()
    for family in spec.FONT_STACK:
        if family in available and family in ACCEPTABLE_FAMILIES:
            return family
    for family in ACCEPTABLE_FAMILIES:
        if family in available:
            return family
    for family in spec.FONT_STACK:
        if family in available:
            return family
    return "DejaVu Sans"


def use_crm_style(*, strict: bool = False) -> str:
    """Apply the figure style and return the font family it resolved to.

    Warns when the resolved family is not one CRM accepts. Pass ``strict=True``
    to raise instead -- worth doing on the machine that builds the files actually
    going to the journal, where a silent fallback is a submission defect rather
    than an inconvenience.
    """
    import matplotlib.pyplot as plt

    register_fonts()
    plt.style.use(STYLE_NAME)

    family = resolved_family()
    if family not in ACCEPTABLE_FAMILIES:
        message = (
            f"Figures will be set in {family!r}, which Cell Reports Methods does not "
            f"accept. Install Avenir or Arial, or a metric-compatible substitute "
            f"such as Liberation Sans. Searched: "
            f"{', '.join(str(d) for d in FONT_DIRECTORIES if d.is_dir())}."
        )
        if strict:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    # Pin the resolved family so every text object embeds the same face, rather
    # than letting per-artist fallback pick a different one.
    plt.rcParams["font.sans-serif"] = [family, *spec.FONT_STACK]
    return family
