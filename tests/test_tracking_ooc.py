"""The S8 ladder legend states the division rate the synthetic series actually realised."""

import json

import pytest

from bfs_figures.library.visualize import tracking_ooc


def _synth(root, name, div_rate, objects, divisions):
    path = root / "tracking_fresh_2026-10-24/job5" / f"synth_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [
        {"t": t, "objects": n, "divisions": d}
        for t, (n, d) in enumerate(zip(objects, divisions, strict=True))
    ]
    path.write_text(json.dumps({"args": {"div_rate": div_rate}, "frames": frames}))


def test_division_rates_pool_each_series_over_its_parent_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_ooc, "DATA_DIR", tmp_path)
    _synth(tmp_path, "a", 0.045, [1000, 1010, 1020], [0, 10, 10])
    _synth(tmp_path, "b", 0.045, [100, 102], [0, 2])
    attempted, low, high = tracking_ooc.division_rates(["a", "b"])
    assert attempted == 0.045
    assert low == pytest.approx(20 / 2010)
    assert high == pytest.approx(2 / 100)


def test_division_rates_reject_series_with_different_attempted_rates(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_ooc, "DATA_DIR", tmp_path)
    _synth(tmp_path, "a", 0.045, [100, 101], [0, 1])
    _synth(tmp_path, "b", 0.015, [100, 101], [0, 1])
    with pytest.raises(AssertionError, match="different attempted rates"):
        tracking_ooc.division_rates(["a", "b"])


def test_s8_legend_states_the_frozen_ladders_attempted_and_realised_rates():
    from bfs_figures.library.data import read_csv
    from bfs_figures.workflows.figures import supp_figure_8

    ladder = read_csv("tracking_fresh_2026-10-24/ladder.csv")
    datasets = ladder[ladder.tracker.eq("bfs") & ladder.series.isin(["syn", "ctl"])].dataset
    assert len(datasets) == 6
    attempted, low, high = tracking_ooc.division_rates(datasets)
    assert f"{100 * low:.2f}–{100 * high:.2f}%" == "0.70–0.79%"
    assert f"{attempted:.1%}" == "4.5%"
    assert "0.70–0.79% of nuclei divide per frame" in supp_figure_8.__doc__
    assert "4.5% attempted" in supp_figure_8.__doc__
