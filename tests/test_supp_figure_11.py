"""S11 screenshots cannot enter the figure unverified, illegible or unrecorded."""

import hashlib
import json

import pytest

from bfs_figures.library import assistant_screenshots as shots


def _receipt(folder, *, width_px=2600, css_width_px=None, font_css_px=12):
    from PIL import Image

    panels = {}
    for slot, (_page, width_mm) in shots.SLOTS.items():
        path = folder / f"{slot}.png"
        Image.new("RGB", (width_px, 400), "white").save(path)
        panels[slot] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "page": "Home",
            "tab": "",
            "redactions": ["account name"],
            # the widest crop that keeps this font at 7 pt, unless a test asks for wider
            "css_width_px": css_width_px or int(font_css_px * width_mm / shots.MIN_TEXT_MM),
            "font_css_px": font_css_px,
        }
    video = folder / "video_s1.mp4"
    video.write_bytes(b"recorded session")
    receipt: dict[str, object] = {field: "x" for field in shots.RECEIPT_FIELDS}
    receipt["dataset"] = {"receipt_path": "x", "input_sha256": "x", "timepoints": "T100-T299"}
    receipt["video"] = {
        "file": video.name,
        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
    }
    receipt["panels"] = panels
    (folder / "receipt.json").write_text(json.dumps(receipt))
    return receipt


def test_a_complete_legible_capture_is_accepted(tmp_path):
    _receipt(tmp_path)
    assert set(shots.snapshot(tmp_path)["panels"]) == set(shots.SLOTS)


def test_a_missing_receipt_field_stops_the_build(tmp_path):
    receipt = _receipt(tmp_path)
    del receipt["model_alias"]
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="model_alias"):
        shots.snapshot(tmp_path)


def test_an_edited_screenshot_no_longer_matches_its_receipt(tmp_path):
    from PIL import Image

    _receipt(tmp_path)
    Image.new("RGB", (2600, 400), "black").save(tmp_path / "C1.png")
    with pytest.raises(ValueError, match="C1 does not match its receipt"):
        shots.snapshot(tmp_path)


def test_an_edited_video_no_longer_matches_its_receipt(tmp_path):
    _receipt(tmp_path)
    (tmp_path / "video_s1.mp4").write_bytes(b"re-encoded")
    with pytest.raises(ValueError, match="video does not match its receipt"):
        shots.snapshot(tmp_path)


def test_a_video_outside_the_capture_folder_is_refused(tmp_path):
    receipt = _receipt(tmp_path)
    (tmp_path / "outside").mkdir()
    moved = tmp_path / "outside" / "video_s1.mp4"
    (tmp_path / "video_s1.mp4").rename(moved)
    receipt["video"]["file"] = "outside/video_s1.mp4"  # same bytes, same hash
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="video does not match its receipt"):
        shots.snapshot(tmp_path)


def test_a_capture_below_300_ppi_is_refused(tmp_path):
    _receipt(tmp_path, width_px=2000)  # 174 mm wide needs >= 2055 px
    with pytest.raises(ValueError, match="ppi"):
        shots.snapshot(tmp_path)


def test_a_crop_too_wide_for_7_pt_text_names_the_widest_legible_crop(tmp_path):
    _receipt(tmp_path, css_width_px=1000, font_css_px=12)  # 12 px over 1000 px -> 2.1 mm
    with pytest.raises(ValueError, match="at most 846 CSS px"):
        shots.snapshot(tmp_path)


def test_no_screenshots_yet_points_at_the_capture_plan(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(shots, "repo_root", lambda: tmp_path)
    with pytest.raises(SystemExit, match="capture-plan"):
        shots.latest_directory()


def test_architecture_panel_draws_at_the_journal_minimum_type(tmp_path):
    from bfs_figures.library.visualize import assistant_panels

    assert assistant_panels.SIZE >= 7
    path = assistant_panels.architecture_panel(tmp_path, figure_size=(6.85, 2.44))
    assert path.is_file() and path.with_suffix(".pdf").is_file()


def test_every_screenshot_page_fits_one_journal_page():
    """The crops stack down a page at their captured aspect, so their heights must fit."""
    import json

    from PIL import Image

    from bfs_figures.settings.panels import repo_root

    folder = repo_root() / "data" / "assistant_screenshots_2026-10-27"
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    heights: dict[int, float] = {1: 62.0}
    for slot, (page, width_mm) in shots.SLOTS.items():
        with Image.open(folder / receipt["panels"][slot]["file"]) as image:
            heights[page] = heights.get(page, -4.0) + 4.0 + width_mm * image.size[1] / image.size[0]
    assert set(heights) == {1, 2, 3}
    assert max(heights.values()) <= 279.4  # 11 in
