"""Pairing, units and stack-level summaries for the CAAX boundary supplement."""

import numpy as np
import pandas as pd
import pytest

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.visualize.boundary_paired import paired_changes, stack_summary


def toy():
    rows = []
    for obj, raw, restored in [(1, 0.1, 0.4), (2, 0.5, 0.6), (3, 0.9, 0.7)]:
        for inp, value in [("raw", raw), ("restored", restored)]:
            rows.append(
                dict(
                    scoring="restored_image",
                    paired=True,
                    stack="S0",
                    power="low",
                    model="cpsam",
                    gt_label=obj,
                    input=inp,
                    no_ridge_fraction_median=value,
                    no_abs_offset_shared_median_um=value,
                    roughness=value,
                )
            )
    return pd.DataFrame(rows)


def test_changes_are_paired_before_stack_median():
    pairs = paired_changes(toy())
    np.testing.assert_allclose(pairs.loc[pairs.metric.eq("roughness"), "delta"], [0.3, 0.1, -0.2])
    stats = stack_summary(pairs)
    np.testing.assert_allclose(stats.delta_median, 0.1)
    assert stats.n_pairs.eq(3).all()


def test_duplicate_or_missing_partner_fails():
    data = toy()
    with pytest.raises(ValueError, match="once"):
        paired_changes(pd.concat([data, data.iloc[[0]]]))
    with pytest.raises(ValueError, match="same reference"):
        paired_changes(data.iloc[1:])


def test_missing_value_drops_only_its_metric_pair():
    data = toy()
    data.loc[0, "roughness"] = np.nan
    pairs = paired_changes(data)
    assert pairs.groupby("metric").size().to_dict() == {
        "roughness": 2,
        "no_ridge_fraction_median": 3,
        "no_abs_offset_shared_median_um": 3,
    }


def test_frozen_summary_reproduces_reviewed_source():
    source = pd.read_csv(
        DATA_DIR / "boundary_alignment_2026-10-15/figure3/reference_objects.csv.gz"
    )
    actual = stack_summary(paired_changes(source))
    saved = pd.read_csv(DATA_DIR / "boundary_paired_2026-10-22/stack_summary.csv")
    pd.testing.assert_frame_equal(actual, saved)
    assert saved.groupby(["metric", "power", "model"]).size().eq(4).all()
