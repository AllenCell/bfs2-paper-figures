"""Checksum-verified import of the Supplementary Figure S12 Data Viewer screenshots.

The screenshots are crops of BFS2's Data Viewer running on the released Figure 5 tracks
(``scripts/build_data_viewer_project.py`` lays the tracks out as the project the viewer
opens, ``scripts/capture_data_viewer.py`` drives the viewer and cuts the crops). They live
in ``data/data_viewer_screenshots_YYYY-MM-DD/`` beside a ``receipt.json`` that records the
BFS2 commit, the input checksums, every action taken in the window and, per crop, its
SHA-256, the frame and box it was cut from, its smallest type and its placed width.
Nothing here edits an image: a crop that does not match its receipt, or that would be
illegible once placed, stops the build.
"""

from __future__ import annotations

import json
from pathlib import Path

from bfs_figures.library.assistant_screenshots import MIN_PPI, MIN_TEXT_MM, _sha256
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import repo_root

# Crop -> (page, panel letter). A1 and A2 stack down the full width, B and C share a row.
SLOTS: dict[str, tuple[int, str]] = {
    "A1": (1, "A"),
    "A2": (1, "A"),
    "B": (1, "B"),
    "C": (1, "C"),
    "D": (2, "D"),
    "E": (2, "E"),
}
TITLES: dict[str, str] = {
    "A": "Control rail, main chart and summary cards: nuclear volume of every track",
    "B": "Lineage panel: track 147 clicked",
    "C": "Main chart: the cell, its mother and its daughters",
    "D": "Main chart, maximized: linear fit to a box selection",
    "E": "Table panel: the selected objects",
}
"""One line above each panel, naming the part of the viewer it shows."""
RECEIPT_FIELDS = (
    "figure",
    "date",
    "route",
    "bfs2_sha",
    "bfs2_dirty",
    "bfs_version",
    "browser",
    "packages",
    "os",
    "theme",
    "zoom",
    "commands",
    "dataset",
    "project",
    "napari",
    "family",
    "on_screen",
    "panels",
    "capture",
)
PANEL_FIELDS = (
    "file",
    "sha256",
    "shows",
    "frame",
    "frame_sha256",
    "window_css_px",
    "box_css_px",
    "device_pixel_ratio",
    "css_width_px",
    "font_css_px",
    "width_mm",
    "redactions",
    "actions",
)
DATASET_FIELDS = ("path", "sha256_gz", "sha256_json")
BAND_MM = 5.0
"""Height of the line that carries a panel's letter and title."""
GAP_MM = 4.0
"""Space between panels, and between the two crops of the B and C row."""
STACK_MM = 2.0
"""Space between the two crops of panel A."""
CAPTURE_SCRIPT = "scripts/capture_data_viewer.py"


def latest_directory() -> Path:
    """The newest ``data/data_viewer_screenshots_*`` folder; stops if none exists yet."""
    folders = sorted((repo_root() / "data").glob("data_viewer_screenshots_*"))
    if not folders:
        raise SystemExit(
            "Figure S12 has no screenshots yet: every panel is a capture of BFS2's Data "
            f"Viewer. Run {CAPTURE_SCRIPT} (its docstring gives the commands)."
        )
    return folders[-1]


def snapshot(directory: Path) -> dict:
    """Return the receipt after checking every field, hash, source and placed size."""
    from PIL import Image

    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    missing = [f for f in RECEIPT_FIELDS if f not in receipt]
    missing += [f"dataset.{f}" for f in DATASET_FIELDS if f not in receipt.get("dataset", {})]
    if missing:
        raise ValueError(f"S12 receipt lacks {missing}")
    if receipt["bfs2_dirty"]:
        raise ValueError("S12 screenshots must come from an unmodified BFS2 checkout")
    source = repo_root() / receipt["dataset"]["path"]
    if not source.is_file() or _sha256(source) != receipt["dataset"]["sha256_gz"]:
        raise ValueError(
            f"S12 screenshots were not taken from the released {receipt['dataset']['path']}"
        )
    panels = receipt["panels"]
    for slot in SLOTS:
        if slot not in panels:
            raise ValueError(f"S12 receipt has no screenshot for {slot}")
        entry = panels[slot]
        lacking = [f for f in PANEL_FIELDS if f not in entry]
        if lacking:
            raise ValueError(f"S12 screenshot {slot} lacks {lacking}")
        path = directory / entry["file"]
        if Path(entry["file"]).name != entry["file"] or not path.is_file():
            raise ValueError(f"Missing S12 screenshot {slot}: {entry['file']}")
        if _sha256(path) != entry["sha256"]:
            raise ValueError(f"S12 screenshot {slot} does not match its receipt: {entry['file']}")
        with Image.open(path) as image:
            width_px = image.size[0]
        if width_px != entry["css_width_px"] * entry["device_pixel_ratio"]:
            raise ValueError(f"S12 screenshot {slot} was resampled after it was cut")
        width_mm = float(entry["width_mm"])
        ppi = width_px / (width_mm / 25.4)
        if ppi < MIN_PPI:
            raise ValueError(
                f"S12 screenshot {slot} would print at {ppi:.0f} ppi (< {MIN_PPI}); capture "
                "it at a higher device pixel ratio"
            )
        # text height once placed: smallest CSS type in the crop times placed mm per CSS px
        text_mm = entry["font_css_px"] * width_mm / entry["css_width_px"]
        if text_mm < MIN_TEXT_MM:
            widest = entry["font_css_px"] * width_mm / MIN_TEXT_MM
            raise ValueError(
                f"S12 screenshot {slot} text would be {text_mm:.2f} mm (< 7 pt); crop it to at "
                f"most {widest:.0f} CSS px wide"
            )
    row = float(panels["B"]["width_mm"]) + GAP_MM + float(panels["C"]["width_mm"])
    widest = max(float(panels[slot]["width_mm"]) for slot in SLOTS)
    if max(row, widest) > spec.COLUMN_FULL_MM + 1e-6:
        raise ValueError(
            f"S12 screenshots need {max(row, widest):.1f} mm; the page is "
            f"{spec.COLUMN_FULL_MM:.0f} mm wide"
        )
    return receipt


def layout(sizes: dict[str, tuple[float, float]]) -> dict[int, dict]:
    """Place the crops on their pages from their placed ``(width, height)`` in mm.

    Returns, per page, its height, the ``(slot, x, y)`` of each crop and the
    ``(letter, x, y, width)`` of each title line. Panel A's two crops stack; B and C sit
    side by side under one row of titles; D and E stack on the second page.
    """
    right = spec.COLUMN_FULL_MM - sizes["C"][0]
    y_a1 = BAND_MM
    y_a2 = y_a1 + sizes["A1"][1] + STACK_MM
    y_row = y_a2 + sizes["A2"][1] + GAP_MM
    row_bottom = y_row + BAND_MM + max(sizes["B"][1], sizes["C"][1])
    y_e = BAND_MM + sizes["D"][1] + GAP_MM
    return {
        1: {
            "height_mm": row_bottom,
            "crops": [
                ("A1", 0.0, y_a1),
                ("A2", 0.0, y_a2),
                ("B", 0.0, y_row + BAND_MM),
                ("C", right, y_row + BAND_MM),
            ],
            "titles": [
                ("A", 0.0, 0.0, spec.COLUMN_FULL_MM),
                ("B", 0.0, y_row, sizes["B"][0]),
                ("C", right, y_row, sizes["C"][0]),
            ],
        },
        2: {
            "height_mm": y_e + BAND_MM + sizes["E"][1],
            "crops": [("D", 0.0, BAND_MM), ("E", 0.0, y_e + BAND_MM)],
            "titles": [
                ("D", 0.0, 0.0, spec.COLUMN_FULL_MM),
                ("E", 0.0, y_e, spec.COLUMN_FULL_MM),
            ],
        },
    }
