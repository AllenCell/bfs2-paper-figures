"""Both acquisitions must reach nuclear/cell plots without pooling or losing curves."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.visualize import finetune_panels as panels

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "rows,limits",
    [
        (("accuracy_vs_z_centroid_um", "mean_iou_vs_z_centroid_um"), (0, 110)),
        (
            ("accuracy_vs_local_cnr", "mean_iou_vs_local_cnr"),
            {"high": (0, 13.05), "low": (0, 6)},
        ),
    ],
)
@pytest.mark.parametrize("dataset", ["figure_2_nuclei", "figure_3_cell_by_nuclei_expand"])
def test_displayed_lines_match_each_power_and_keep_low_cnr_bin(
    monkeypatch, tmp_path, rows, limits, dataset
):
    frame = pd.read_csv(
        ROOT / f"data/matched_benchmark_complete_2026-09-22/{dataset}_depth_and_cnr.csv"
    )
    titles = None
    if dataset.startswith("figure_3"):
        limits = (0, 9) if "cnr" in rows[0] else (0, 130)
        titles = {"high": "High: 1120 mW/cm²", "low": "Low: 140 mW/cm²"}
    captured = []
    monkeypatch.setattr(
        panels, "save_panel", lambda fig, *_: captured.append(fig) or tmp_path / "panel.svg"
    )
    panels.metric_vs_x_by_power(
        tmp_path,
        frame,
        figure_size=(6.6, 2.5),
        rows=rows,
        row_labels=dict(zip(rows, ["Recall", "Mean IoU"], strict=True)),
        x_label="Depth or CNR",
        name="panel",
        x_limits=limits,
        power_titles=titles,
        score_grid_step=0.1,
    )
    axes = np.array(captured[0].axes).reshape(2, 2)
    for ri, metric in enumerate(rows):
        for ci, power in enumerate(("high", "low")):
            axis = axes[ri, ci]
            assert len(axis.lines) == 8
            expected_limits = limits[power] if isinstance(limits, dict) else limits
            assert axis.get_xlim() == expected_limits
            assert axis.get_ylim() == (0, 1)
            if titles and ri == 0:
                assert axis.get_title() == titles[power]
            ticks = sorted(set(axis.get_yticks()) | set(axis.get_yticks(minor=True)))
            np.testing.assert_allclose([t for t in ticks if 0 <= t <= 1], np.linspace(0, 1, 11))
            np.testing.assert_allclose(axis.get_yticks(), np.linspace(0, 1, 6))
            for line, (model, condition) in zip(
                axis.lines,
                [(m, c) for m in panels.MODEL_ORDER for c in panels.CONDITIONS],
                strict=True,
            ):
                source = frame[
                    (frame.power == power)
                    & (frame.row == metric)
                    & (frame.model == model)
                    & (frame.condition == condition)
                ].sort_values("x")
                np.testing.assert_allclose(line.get_xdata(), source.x)
                np.testing.assert_allclose(line.get_ydata(), source.y)
                assert min(line.get_xdata()) >= axis.get_xlim()[0]
                assert max(line.get_xdata()) <= axis.get_xlim()[1]
