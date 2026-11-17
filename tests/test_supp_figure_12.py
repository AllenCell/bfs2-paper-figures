"""S12 screenshots: verified, legible, and showing what the released tracks say."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library import data_viewer_screenshots as shots
from bfs_figures.settings import figures as spec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_data_viewer_project as project  # noqa: E402

FOLDER = ROOT / "data" / "data_viewer_screenshots_2026-11-12"
WIDTHS = {"A1": 174.0, "A2": 174.0, "B": 81.0, "C": 88.5, "D": 174.0, "E": 174.0}


def _receipt(folder, monkeypatch, *, ratio=3, font_css_px=12, css_width_px=None):
    """A synthetic capture in ``folder`` whose crops are just legible at their widths."""
    from PIL import Image

    monkeypatch.setattr(shots, "repo_root", lambda: folder)
    source = folder / "tracks.json.gz"
    source.write_bytes(b"released tracks")
    panels = {}
    for slot, width_mm in WIDTHS.items():
        # the widest crop that keeps this font at 7 pt, unless a test asks for wider
        css = css_width_px or int(font_css_px * width_mm / shots.MIN_TEXT_MM)
        path = folder / f"{slot}.png"
        Image.new("RGB", (css * ratio, 300), "white").save(path)
        panels[slot] = {field: "x" for field in shots.PANEL_FIELDS}
        panels[slot] |= {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "device_pixel_ratio": ratio,
            "css_width_px": css,
            "font_css_px": font_css_px,
            "width_mm": width_mm,
        }
    receipt: dict[str, object] = {field: "x" for field in shots.RECEIPT_FIELDS}
    receipt["bfs2_dirty"] = False
    receipt["dataset"] = {
        "path": source.name,
        "sha256_gz": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sha256_json": "x",
    }
    receipt["panels"] = panels
    (folder / "receipt.json").write_text(json.dumps(receipt))
    return receipt


def _rewrite(folder, receipt):
    (folder / "receipt.json").write_text(json.dumps(receipt))


def test_a_complete_legible_capture_is_accepted(tmp_path, monkeypatch):
    _receipt(tmp_path, monkeypatch)
    assert set(shots.snapshot(tmp_path)["panels"]) == set(shots.SLOTS)


def test_a_missing_receipt_field_stops_the_build(tmp_path, monkeypatch):
    receipt = _receipt(tmp_path, monkeypatch)
    del receipt["bfs2_sha"]
    _rewrite(tmp_path, receipt)
    with pytest.raises(ValueError, match="bfs2_sha"):
        shots.snapshot(tmp_path)


def test_a_modified_bfs2_checkout_is_refused(tmp_path, monkeypatch):
    receipt = _receipt(tmp_path, monkeypatch)
    receipt["bfs2_dirty"] = True
    _rewrite(tmp_path, receipt)
    with pytest.raises(ValueError, match="unmodified BFS2"):
        shots.snapshot(tmp_path)


def test_screenshots_of_other_tracks_are_refused(tmp_path, monkeypatch):
    _receipt(tmp_path, monkeypatch)
    (tmp_path / "tracks.json.gz").write_bytes(b"a different run")
    with pytest.raises(ValueError, match="not taken from the released"):
        shots.snapshot(tmp_path)


def test_an_edited_screenshot_no_longer_matches_its_receipt(tmp_path, monkeypatch):
    from PIL import Image

    _receipt(tmp_path, monkeypatch)
    Image.new("RGB", (2538, 300), "black").save(tmp_path / "D.png")
    with pytest.raises(ValueError, match="D does not match its receipt"):
        shots.snapshot(tmp_path)


def test_a_resampled_screenshot_is_refused(tmp_path, monkeypatch):
    from PIL import Image

    receipt = _receipt(tmp_path, monkeypatch)
    Image.new("RGB", (2000, 300), "white").save(tmp_path / "E.png")
    receipt["panels"]["E"]["sha256"] = hashlib.sha256((tmp_path / "E.png").read_bytes()).hexdigest()
    _rewrite(tmp_path, receipt)
    with pytest.raises(ValueError, match="E was resampled"):
        shots.snapshot(tmp_path)


def test_a_capture_below_300_ppi_is_refused(tmp_path, monkeypatch):
    _receipt(tmp_path, monkeypatch, ratio=2)  # 846 CSS px at ratio 2 is 247 ppi at 174 mm
    with pytest.raises(ValueError, match="ppi"):
        shots.snapshot(tmp_path)


def test_a_crop_too_wide_for_7_pt_text_names_the_widest_legible_crop(tmp_path, monkeypatch):
    _receipt(tmp_path, monkeypatch, css_width_px=1000, font_css_px=12)
    with pytest.raises(ValueError, match="at most 846 CSS px"):
        shots.snapshot(tmp_path)


def test_a_row_wider_than_the_page_is_refused(tmp_path, monkeypatch):
    receipt = _receipt(tmp_path, monkeypatch, font_css_px=14)
    receipt["panels"]["C"]["width_mm"] = 95.0  # 81 + 4 + 95 > 174
    _rewrite(tmp_path, receipt)
    with pytest.raises(ValueError, match="the page is 174 mm wide"):
        shots.snapshot(tmp_path)


def test_no_screenshots_yet_points_at_the_capture_script(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(shots, "repo_root", lambda: tmp_path)
    with pytest.raises(SystemExit, match="capture_data_viewer"):
        shots.latest_directory()


def test_a_title_that_overruns_its_panel_is_refused(tmp_path):
    from bfs_figures.library.visualize import data_viewer_panels as panels

    assert panels.SIZE >= spec.FONTSIZE_MIN
    for letter, (_page, x) in {"B": (1, 81.0), "C": (1, 88.5), "A": (1, 174.0)}.items():
        path = panels.title_panel(
            tmp_path, shots.TITLES[letter], width_mm=x, height_mm=shots.BAND_MM, name=letter
        )
        assert path.is_file() and path.with_suffix(".pdf").is_file()
    with pytest.raises(ValueError, match="does not fit"):
        panels.title_panel(tmp_path, "x" * 200, width_mm=81.0, height_mm=5.0, name="long")


# ---------------------------------------------------------------- the committed capture


@pytest.fixture(scope="module")
def receipt():
    assert shots.latest_directory() == FOLDER
    return shots.snapshot(FOLDER)


@pytest.fixture(scope="module")
def tracks():
    """One row per object of the released Figure 5 BFS tracks."""
    raw = gzip.decompress((ROOT / project.TRACKING).read_bytes())
    rows = [
        {
            "track_id": int(key),
            "timepoint": int(record["timepoint"]),
            "object_id": int(record["object_id"]),
            "volume": float(record["volume_um3"]),
            "parent_id": record["parent_id"],
            "children": tuple(record["children_ids"]),
        }
        for key, records in json.loads(raw)["tracks"].items()
        for record in records
    ]
    return pd.DataFrame(rows)


def _cards(frame: pd.DataFrame) -> dict[str, str]:
    """The five KPI cards as the viewer formats them."""
    return {
        "Objects": f"{len(frame):,}",
        "Tracks": f"{frame.track_id.nunique():,}",
        "Timepoints": f"{frame.timepoint.nunique():,}",
        "Mean gpu_volume_um3_C1": f"{frame.volume.mean():,.3f}",
        "Median gpu_volume_um3_C1": f"{frame.volume.median():,.3f}",
    }


def test_every_page_fits_one_journal_page(receipt):
    from PIL import Image

    sizes = {}
    for slot in shots.SLOTS:
        entry = receipt["panels"][slot]
        with Image.open(FOLDER / entry["file"]) as image:
            sizes[slot] = (entry["width_mm"], entry["width_mm"] * image.size[1] / image.size[0])
    pages = shots.layout(sizes)
    assert set(pages) == {1, 2} == set(page for page, _ in shots.SLOTS.values())
    assert spec.PAGE_COUNTS["supp_figure_12"] == len(pages)
    for page in pages.values():
        assert page["height_mm"] <= spec.MAX_PAGE_IN[1] * spec.MM_PER_INCH
        for slot, x, _y in page["crops"]:
            assert x + sizes[slot][0] <= spec.COLUMN_FULL_MM + 1e-6


def test_every_crop_prints_at_7_pt_and_300_ppi(receipt):
    for slot, entry in receipt["panels"].items():
        text_pt = entry["font_css_px"] * entry["width_mm"] / entry["css_width_px"] * 72 / 25.4
        assert text_pt >= spec.FONTSIZE_MIN, slot
        assert entry["size_px"][0] / (entry["width_mm"] / 25.4) >= spec.DPI_COLOR, slot
        assert entry["redactions"] == []


def test_the_viewer_and_the_tracks_come_from_the_same_bfs_commit(receipt):
    run = json.loads(
        (ROOT / project.DATASET / "rejoin_fix_full_2026-10-22/run_receipt.json").read_text()
    )
    assert receipt["bfs2_sha"] == run["code_sha"]
    assert receipt["bfs_version"] == run["bfs2_version"] == "2.41.0"
    assert receipt["date"] == "2026-11-12"
    assert receipt["route"].startswith("window capture")


def test_the_viewer_project_is_the_released_tracks_and_nothing_else(receipt, tmp_path, tracks):
    built = project.build(tmp_path / "project")
    assert built["files"] == receipt["project"]["files"]
    assert built["source"] == receipt["dataset"]
    counts = receipt["project"]["counts"]
    assert counts["objects"] == len(tracks) == 38143
    assert counts["tracks"] == tracks.track_id.nunique() == 374
    assert (counts["first_timepoint"], counts["last_timepoint"]) == (100, 299)
    # Figure 5: the corrected BFS run makes 107 division calls and has 374 raw identifiers
    comparison = json.loads(
        (ROOT / project.DATASET / "rejoin_fix_full_2026-10-22/comparison_receipt.json").read_text()
    )
    assert comparison["raw_track_ids"] == 374 and comparison["retained_track_ids"] == 354
    assert counts["two_daughter_divisions"] == 107
    features = pd.read_csv(tmp_path / "project/features/features.csv")
    merged = features.merge(tracks, on=["timepoint", "object_id"], validate="one_to_one")
    assert np.allclose(merged.gpu_volume_um3_C1, merged.volume, rtol=0, atol=1e-9)
    lookup = pd.read_csv(next((tmp_path / "project/tracked").rglob("object_id_to_track_id.csv")))
    assert list(lookup.columns) == ["scene_id", "timepoint", "object_id", "track_id", "parent_id"]


def test_the_cards_in_panel_a_are_the_released_tracks_under_the_default_outlier_rule(
    receipt, tracks
):
    shown = receipt["on_screen"]["A"]
    rule = shown["quality_control"]
    assert (rule["outlier_factor"], rule["outlier_direction"]) == ("2.5", "above")
    outliers = tracks[tracks.volume > float(rule["outlier_factor"]) * tracks.volume.median()]
    assert outliers[["track_id", "timepoint"]].values.tolist() == [[96, 137], [96, 138]]
    assert shown["kpi"] == _cards(tracks.drop(outliers.index))
    assert shown["kpi"]["Objects"] == "38,141"
    assert shown["chart_traces"] == 374
    assert shown["track_badge"].upper() == "SHOWING 374 OF 374 TRACKS"
    assert (shown["x_title"], shown["y_title"]) == ("Time (h)", "gpu_volume_um3_C1")
    assert shown["rail"] == {
        "type": "line",
        "x": "timepoint",
        "color_by": "track_id",
        "max_tracks": "374",
    }


def test_the_lineage_click_selects_the_cell_its_mother_and_its_daughters(receipt, tracks):
    cell = receipt["family"]["clicked_track"]
    records = tracks[tracks.track_id == cell]
    mother = int(records.parent_id.iloc[0])
    daughters = sorted({child for children in records.children for child in children})
    family = sorted([mother, cell, *daughters])
    assert family == [11, 147, 472, 475] == receipt["family"]["tracks"]
    # track 147 is a daughter of the 11 -> 147/148 division of Figure 1C
    assert sorted({c for row in tracks[tracks.track_id == 11].children for c in row}) == [147, 148]
    for panel in ("B", "C", "D"):
        assert receipt["on_screen"][panel]["tracks_field"] == family
    assert sorted(receipt["on_screen"]["B"]["lineage_nodes"]["highlighted"]) == family
    selected = tracks[tracks.track_id.isin(family)]
    assert receipt["on_screen"]["C"]["kpi"] == _cards(selected)
    assert receipt["on_screen"]["C"]["chart_traces"] == [f"track_id {t}" for t in family]
    assert receipt["on_screen"]["E"]["rows_total"] == f"1 to 100 of {len(selected)}"


def test_the_fit_in_panel_d_is_the_least_squares_line_through_the_selected_points(receipt, tracks):
    shown = receipt["on_screen"]["D"]
    lo, hi = receipt["family"]["fit_box_hours"]
    interval = receipt["project"]["counts"]["frame_interval_min"]
    family = tracks[tracks.track_id.isin(receipt["family"]["tracks"])]
    first, last = shown["selected_timepoints"]
    # the box edges fall within one frame of the first and last selected timepoint
    assert abs(first * interval / 60 - lo) < interval / 60
    assert abs(last * interval / 60 - hi) < interval / 60
    inside = family[family.timepoint.between(first, last)]
    assert shown["selected_tracks"] == sorted(inside.track_id.unique()) == [147]
    assert shown["selected_points"] == len(inside) == 174
    x = inside.timepoint * interval / 60
    slope, intercept = np.polyfit(x, inside.volume, 1)
    residual = inside.volume - (slope * x + intercept)
    r2 = 1 - (residual**2).sum() / ((inside.volume - inside.volume.mean()) ** 2).sum()
    (annotation,) = shown["fit_annotation"]
    assert f"R²={r2:.4f}" in annotation
    assert f"y = {slope:.4g} * x + {intercept:.4g}  [slope: um^3/h]" in annotation
    assert f"slope={slope:.4g} um^3/h" in annotation


def test_the_table_rows_in_panel_e_are_the_released_records(receipt, tracks):
    rows = receipt["on_screen"]["E"]["rows"]
    assert [int(row["timepoint"]) for row in rows] == [102, 103, 104, 105, 106, 107]
    assert [int(row["track_id"]) for row in rows] == [11, 11, 11, 147, 147, 147]
    indexed = tracks.set_index(["track_id", "timepoint"])
    for row in rows:
        record = indexed.loc[(int(row["track_id"]), int(row["timepoint"]))]
        assert int(row["object_id"]) == record.object_id
        assert float(row["gpu_volume_um3_C1"]) == pytest.approx(record.volume, rel=1e-12)
        assert row["scene_key"] == "S0" and row["predicted_class"] == ""


def test_the_legend_states_what_the_screenshots_show(receipt, tracks):
    from bfs_figures.workflows.figures import supp_figure_12

    legend = supp_figure_12.__doc__.split("## Legend")[1].split("## Example usage")[0]
    cards = receipt["on_screen"]["A"]["kpi"]
    (annotation,) = receipt["on_screen"]["D"]["fit_annotation"]
    slope = re.search(r"slope=([0-9.]+) um\^3/h", annotation).group(1)
    r2 = float(re.search(r"R²=([0-9.]+)", annotation).group(1))
    cell = tracks[tracks.track_id == 147]
    cycle_h = (cell.timepoint.max() + 1 - cell.timepoint.min()) * 5 / 60
    first, last = receipt["on_screen"]["D"]["selected_timepoints"]
    for claim in (
        f"version {receipt['bfs_version']}, commit {receipt['bfs2_sha'][:9]}",
        f"{len(tracks):,} objects in {tracks.track_id.nunique()} tracks",
        f"{cards['Objects']} objects, {cards['Tracks']} tracks "
        f"and {cards['Timepoints']} timepoints",
        f"one complete cell cycle of track 147 ({cycle_h:.1f} h)",
        f"from {first * 5 / 60:.1f} to {last * 5 / 60:.1f} h "
        f"({receipt['on_screen']['D']['selected_points']} points)",
        f"{slope} µm³ per hour (R² = {r2:.3f})",
        f"lists the {len(tracks[tracks.track_id.isin([11, 147, 472, 475])])} selected objects",
        "track 11 ends at T104 and track 147 starts at T105",
        "12 November 2026",
        "shows capabilities and reports no new measurement",
        "related to Figure 1",
    ):
        assert claim in legend, claim
    assert "—" not in legend and " – " not in legend
    assert cell.volume.iloc[0] / tracks[tracks.track_id == 11].volume.iloc[-1] == pytest.approx(
        0.5, abs=0.05
    )


import capture_data_viewer as capture  # noqa: E402


def _viewer_project(root):
    (root / "features").mkdir(parents=True)
    (root / "features" / "features.csv").write_text("a,1")
    entry = {"sha256": hashlib.sha256(b"a,1").hexdigest(), "bytes": 3}
    (root / "project_receipt.json").write_text(
        json.dumps({"source": {}, "files": {"features/features.csv": entry}})
    )
    return root


def test_a_project_changed_after_it_was_built_is_not_captured(tmp_path):
    project_dir = _viewer_project(tmp_path / "project")
    assert capture.verified_project_receipt(project_dir)["files"]
    (project_dir / "features" / "features.csv").write_text("a,2")
    with pytest.raises(RuntimeError, match=r"changed since project_receipt\.json"):
        capture.verified_project_receipt(project_dir)
    (project_dir / "features" / "features.csv").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        capture.verified_project_receipt(project_dir)


def test_a_finished_capture_replaces_the_previous_one_whole(tmp_path):
    out, staging = tmp_path / "out", tmp_path / "staging"
    out.mkdir()
    staging.mkdir()
    for name in ("A1.png", "Z_retired.png", "receipt.json"):
        (out / name).write_text("old")
    for name in ("A1.png", "receipt.json"):
        (staging / name).write_text("new")
    capture.publish_capture(staging, out)
    assert sorted(p.name for p in out.iterdir()) == ["A1.png", "receipt.json"]
    assert {p.read_text() for p in out.iterdir()} == {"new"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def _two_captures(tmp_path):
    out, staging = tmp_path / "out", tmp_path / "staging"
    out.mkdir()
    staging.mkdir()
    for name in ("A1.png", "Z_retired.png", "receipt.json"):
        (out / name).write_text("old")
    for name in ("A1.png", "B.png", "receipt.json"):
        (staging / name).write_text("new")
    return out, staging


def _assert_old_capture_intact(tmp_path, out):
    assert sorted(p.name for p in out.iterdir()) == ["A1.png", "Z_retired.png", "receipt.json"]
    assert {p.read_text() for p in out.iterdir()} == {"old"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "staging"]


def test_a_copy_that_fails_part_way_leaves_the_previous_capture_whole(tmp_path, monkeypatch):
    """Staging may be on another drive, so a copy can stop half-way through a file."""
    out, staging = _two_captures(tmp_path)

    def copytree(src, dst):
        Path(dst).mkdir()
        (Path(dst) / "A1.png").write_text("new")
        (Path(dst) / "B.png").write_text("ne")  # cut short
        raise OSError("disk full")

    monkeypatch.setattr(capture.shutil, "copytree", copytree)
    with pytest.raises(OSError, match="disk full"):
        capture.publish_capture(staging, out)
    _assert_old_capture_intact(tmp_path, out)


def test_a_failed_swap_puts_the_previous_capture_back(tmp_path, monkeypatch):
    out, staging = _two_captures(tmp_path)
    real_replace = capture.os.replace

    def replace(src, dst):
        if Path(src).name.endswith(".incoming"):
            raise OSError("access denied")
        return real_replace(src, dst)

    monkeypatch.setattr(capture.os, "replace", replace)
    with pytest.raises(OSError, match="access denied"):
        capture.publish_capture(staging, out)
    _assert_old_capture_intact(tmp_path, out)


def test_a_capture_left_aside_by_a_stopped_run_is_recovered(tmp_path):
    """A run stopped between the two renames leaves only the previous folder."""
    out, staging = _two_captures(tmp_path)
    out.rename(tmp_path / ".out.previous")
    capture.publish_capture(staging, out)
    assert sorted(p.name for p in out.iterdir()) == ["A1.png", "B.png", "receipt.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]
