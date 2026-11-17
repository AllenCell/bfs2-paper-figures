"""Checksum-verified import of the Supplementary Figure S11 assistant screenshots.

The screenshots come from one recorded BFS2 assistant session
(docs/supp-figure-11-capture-plan.md). They live in
``data/assistant_screenshots_YYYY-MM-DD/`` next to a ``receipt.json`` that records
the software, the session settings and, for every screenshot, its SHA-256, the page
it shows and what was redacted, and next to the session's video (Video S1). Nothing
here edits an image: a screenshot or video that does not match its receipt, or a
screenshot that would be illegible once placed, stops the build.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bfs_figures.settings.panels import repo_root

# Screenshot slots: the page each sits on and its placed width (mm). A slot's letter
# is its panel; full-width crops keep 12 px text at 7 pt from a 1000 px window.
SLOTS: dict[str, tuple[int, float]] = {
    "B1": (1, 174.0),
    "B2": (1, 174.0),
    "C1": (2, 174.0),
    "C2": (2, 90.0),
    "D1": (2, 174.0),
    "D2": (2, 174.0),
    "E1": (3, 174.0),
    "E2": (3, 174.0),
    "E3": (3, 174.0),
    "E4": (3, 174.0),
    "E5": (3, 174.0),
}
RECEIPT_FIELDS = (
    "bfs2_sha",
    "bfs_version",
    "claude_version",
    "model_alias",
    "resolved_models",
    "effort",
    "date",
    "timezone",
    "os",
    "browser",
    "zoom",
    "runs_mode",
    "apply_as_it_goes",
    "dataset",
    "panels",
    "check_setup",
    "note_json",
    "video",
)
PANEL_FIELDS = (
    "file",
    "sha256",
    "page",
    "tab",
    "redactions",
    "css_width_px",
    "font_css_px",
)
DATASET_FIELDS = ("receipt_path", "input_sha256", "timepoints")
VIDEO_FIELDS = ("file", "sha256")
MIN_PPI = 300
MIN_TEXT_MM = 7 * 25.4 / 72  # 7 pt
CAPTURE_PLAN = "docs/supp-figure-11-capture-plan.md"


def latest_directory() -> Path:
    """The newest ``data/assistant_screenshots_*`` folder; stops if none exists yet."""
    folders = sorted((repo_root() / "data").glob("assistant_screenshots_*"))
    if not folders:
        raise SystemExit(
            "Figure S11 has no screenshots yet: panels B-E come from a recorded assistant "
            f"session. Follow {CAPTURE_PLAN}; `bfs-figures supp-figure-11 A` builds panel A."
        )
    return folders[-1]


def snapshot(directory: Path) -> dict:
    """Return the receipt after checking every field, hash and placed resolution."""
    from PIL import Image

    receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    missing = [f for f in RECEIPT_FIELDS if f not in receipt]
    missing += [f"dataset.{f}" for f in DATASET_FIELDS if f not in receipt.get("dataset", {})]
    missing += [f"video.{f}" for f in VIDEO_FIELDS if f not in receipt.get("video", {})]
    if missing:
        raise ValueError(f"S11 receipt lacks {missing}")
    name = receipt["video"]["file"]
    video = directory / name
    if (
        Path(name).name != name
        or not video.is_file()
        or _sha256(video) != receipt["video"]["sha256"]
    ):
        raise ValueError(f"S11 video does not match its receipt: {receipt['video']['file']}")
    panels = receipt["panels"]
    for slot, (_page, width_mm) in SLOTS.items():
        if slot not in panels:
            raise ValueError(f"S11 receipt has no screenshot for {slot}")
        entry = panels[slot]
        lacking = [f for f in PANEL_FIELDS if f not in entry]
        if lacking:
            raise ValueError(f"S11 screenshot {slot} lacks {lacking}")
        path = directory / entry["file"]
        if Path(entry["file"]).name != entry["file"] or not path.is_file():
            raise ValueError(f"Missing S11 screenshot {slot}: {entry['file']}")
        if _sha256(path) != entry["sha256"]:
            raise ValueError(f"S11 screenshot {slot} does not match its receipt: {entry['file']}")
        with Image.open(path) as image:
            width_px = image.size[0]
        ppi = width_px / (width_mm / 25.4)
        if ppi < MIN_PPI:
            raise ValueError(
                f"S11 screenshot {slot} would print at {ppi:.0f} ppi (< {MIN_PPI}); capture "
                "at a higher device pixel ratio (3 for a 1000 px wide window)"
            )
        # text height once placed: CSS font size times the placed mm per CSS pixel
        text_mm = entry["font_css_px"] * width_mm / entry["css_width_px"]
        if text_mm < MIN_TEXT_MM:
            widest = entry["font_css_px"] * width_mm / MIN_TEXT_MM
            raise ValueError(
                f"S11 screenshot {slot} text would be {text_mm:.2f} mm (< 7 pt); crop it to at "
                f"most {widest:.0f} CSS px wide"
            )
    return receipt


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
