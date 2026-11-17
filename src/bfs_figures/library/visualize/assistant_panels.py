"""Panels for Supplementary Figure S11: the assistant's architecture and its screenshots.

Panel A states only what BFS2's assistant code does (bfs2/ui/assistant/ on BFS main,
checked 2026-10-26): router.py starts the user's ``claude -p`` with built-in shell,
file, web and subagent tools blocked by name, hooks and slash commands disabled, and
Claude Code's auto-memory and CLAUDE.md loading switched off; it serves the 23
``bfs_*`` tools (tools.py) from a streamable-HTTP MCP endpoint on 127.0.0.1 behind a
per-session bearer token; notes.py keeps project notes and notes for all projects.
Re-check those files if the assistant changes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from bfs_figures.library.visualize.schematic import arrow, blank_canvas, rounded_box, text_line
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import MUTED
from bfs_figures.settings.panels import save_panel

SIZE = spec.FONTSIZE_BASE  # 7 pt: the smallest text the journal accepts


def architecture_panel(output_path: Path, *, figure_size, name: str = "panel_a") -> Path:
    """Components and what crosses between them; no pixel data reaches the model."""
    fig, ax = blank_canvas(figure_size)
    top, low, h = 0.46, 0.02, 0.32  # two rows of boxes; the band above carries labels
    app = rounded_box(ax, 0.01, top, 0.27, h)
    text_line(ax, app.center[0], top + 0.23, "BFS2 app", size=SIZE, weight="bold")
    text_line(
        ax, app.center[0], top + 0.10, "on the user's computer;\nruns the pipeline", size=SIZE
    )
    cli = rounded_box(ax, 0.37, top, 0.27, h)
    text_line(ax, cli.center[0], top + 0.23, "Claude Code (claude -p)", size=SIZE, weight="bold")
    text_line(ax, cli.center[0], top + 0.10, "the user's own program\nand sign-in", size=SIZE)
    model = rounded_box(ax, 0.73, top, 0.26, h)
    text_line(ax, model.center[0], top + 0.23, "Model service", size=SIZE, weight="bold")
    text_line(ax, model.center[0], top + 0.10, "Claude", size=SIZE)
    tools = rounded_box(ax, 0.37, low, 0.27, h)
    text_line(ax, tools.center[0], low + 0.23, "MCP endpoint", size=SIZE, weight="bold")
    text_line(
        ax,
        tools.center[0],
        low + 0.10,
        "127.0.0.1, per-session token;\n23 bfs_* tools only",
        size=SIZE,
    )
    notes = rounded_box(ax, 0.01, low, 0.27, h)
    text_line(ax, notes.center[0], low + 0.23, "Notes", size=SIZE, weight="bold")
    text_line(ax, notes.center[0], low + 0.10, "this project;\nall projects", size=SIZE)
    blocked = rounded_box(ax, 0.73, low, 0.26, h, edgecolor=MUTED, facecolor="#F4F5F6")
    text_line(ax, blocked.center[0], low + 0.23, "Blocked", size=SIZE, weight="bold")
    text_line(
        ax,
        blocked.center[0],
        low + 0.09,
        "shell, file and web tools,\nsubagents, hooks,\nauto-memory, CLAUDE.md",
        size=SIZE,
    )
    arrow(ax, app.right, cli.left)
    text_line(ax, 0.325, top + h / 2 + 0.07, "starts", size=SIZE, color=MUTED)
    y = top + h / 2
    arrow(ax, (cli.x + cli.width, y + 0.04), (model.x, y + 0.04))
    arrow(ax, (model.x, y - 0.04), (cli.x + cli.width, y - 0.04))
    text_line(
        ax,
        0.685,
        top + h + 0.02,
        "text, paths, metadata, parameters,\nstatistics, log excerpts; no pixels",
        size=SIZE,
        color=MUTED,
        va="bottom",
    )
    arrow(ax, cli.bottom, tools.top)
    text_line(
        ax,
        cli.center[0] + 0.015,
        (low + h + top) / 2,
        "tool calls",
        size=SIZE,
        color=MUTED,
        ha="left",
    )
    arrow(ax, (tools.x, low + h - 0.04), (app.x + app.width - 0.04, top))
    text_line(ax, 0.22, (low + h + top) / 2, "acts in the app", size=SIZE, color=MUTED, ha="right")
    arrow(ax, (tools.x, low + 0.08), (notes.x + notes.width, low + 0.08))
    text_line(ax, 0.325, low + 0.035, "save, forget", size=SIZE, color=MUTED)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


def screenshot_panel(output_path: Path, png: Path, *, width_mm: float, name: str) -> Path:
    """Place one verified screenshot at its full captured resolution, unscaled in aspect."""
    from PIL import Image

    with Image.open(png) as image:
        pixels = image.convert("RGB")
        width_px, height_px = pixels.size
    width_in = spec.mm_to_in(width_mm)
    fig = plt.figure(figsize=(width_in, width_in * height_px / width_px))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(pixels, interpolation="none")
    ax.set_axis_off()
    # one image pixel per output pixel: never resample a screenshot below its capture
    path = save_panel(fig, output_path, name, dpi=max(spec.DPI_COLOR, round(width_px / width_in)))
    plt.close(fig)
    return path
