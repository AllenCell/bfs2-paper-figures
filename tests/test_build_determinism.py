"""An unchanged checkout must rebuild to the same bytes, wherever the build is run from."""

from __future__ import annotations

import subprocess
import zipfile
from datetime import UTC, datetime, timezone
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from bfs_figures.library import provenance
from bfs_figures.settings.panels import save_panel
from bfs_figures.workflows.production.build_supp_tables import freeze_zip


def _panel(tmp_path, name):
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1], [0, 1])
    path = save_panel(fig, tmp_path, name, formats=("svg",))
    plt.close(fig)
    return path


def test_a_panel_svg_repeats_byte_for_byte_and_carries_no_date(tmp_path):
    matplotlib.rcParams["svg.hashsalt"] = None  # what a fresh interpreter starts with
    first = _panel(tmp_path / "a", "p").read_bytes()
    second = _panel(tmp_path / "b", "p").read_bytes()
    assert first == second
    assert b"dc:date" not in first


def test_a_workbook_repeats_byte_for_byte(tmp_path, monkeypatch):
    import openpyxl.writer.excel as excel

    when = datetime(2026, 11, 17, 4, 19)
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    copies = []
    for name, year in (("one.xlsx", 2026), ("two.xlsx", 2027)):
        # openpyxl stamps the save time into docProps/core.xml; save a year apart
        saved = datetime(year, 1, 1, tzinfo=UTC)
        clock = SimpleNamespace(
            datetime=SimpleNamespace(now=lambda tz=None, at=saved: at), timezone=timezone
        )
        monkeypatch.setattr(excel, "datetime", clock)
        path = tmp_path / name
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            frame.to_excel(writer, sheet_name="S1", index=False)
        monkeypatch.undo()
        with zipfile.ZipFile(path) as archive:
            assert f"{year}-01-01T00:00:00Z" in archive.read("docProps/core.xml").decode()
        freeze_zip(path, when)
        copies.append(path.read_bytes())
    assert copies[0] == copies[1]
    with zipfile.ZipFile(tmp_path / "one.xlsx") as archive:
        assert {i.date_time for i in archive.infolist()} == {when.timetuple()[:6]}
        core = archive.read("docProps/core.xml").decode()
    assert "2026-11-17T04:19:00Z" in core
    assert pd.read_excel(tmp_path / "one.xlsx", sheet_name="S1").equals(frame)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")
    (repo / "src/a.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "sources")
    source = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo, source


def test_the_recorded_commit_is_the_last_one_that_changed_a_source(checkout):
    repo, source = checkout
    (repo / "figures").mkdir()
    (repo / "figures/figure_1.pdf").write_text("built")
    (repo / "docs").mkdir()
    (repo / "docs/data_provenance.md").write_text("built")
    assert provenance._repo_state(repo)["dirty"] is False  # outputs alone are not a dirty tree
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "build")
    state = provenance._repo_state(repo)
    assert state["commit"] == source
    assert state["dirty"] is False
    assert provenance.source_commit(repo, full=True).startswith(source)
    (repo / "src/a.py").write_text("x = 2\n")
    assert provenance._repo_state(repo)["dirty"] is True


def test_abstract_tiles_ask_for_ffmpeg_when_it_is_missing(monkeypatch, tmp_path):
    from bfs_figures.workflows.production import extract_abstract_tiles as tiles

    monkeypatch.setenv(tiles.SOURCE_ENV, str(tmp_path))
    monkeypatch.setattr(tiles.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="Install ffmpeg"):
        tiles.main(output=tmp_path / "out")
    assert not (tmp_path / "out").exists()
