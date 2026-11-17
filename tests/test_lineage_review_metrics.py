"""Recall comparisons and review F1 must not change their reference populations."""

import pandas as pd
import pytest

from bfs_figures.library.lineage_review_metrics import event_window_recall, review_check_metrics


def records():
    return {
        "tracks": {
            "1": [dict(timepoint=10, centroid=[0, 0, 0], children_ids=[2, 3])],
            "2": [dict(timepoint=11, centroid=[0, 1, 0], children_ids=[])],
            "3": [dict(timepoint=11, centroid=[0, -1, 0], children_ids=[])],
        }
    }


def event(label=1, t=10, position=None):
    return dict(
        kind="division",
        t=t,
        mc=[0, 0, 0] if position is None else position,
        gt_labels=[label, label + 1, label + 2],
    )


def test_event_window_keeps_fixed_space_time_limits():
    score, details = event_window_recall(
        records(), [event(), event(4, 5), event(7, position=[1000, 0, 0])]
    )
    assert (score["passed"], score["total"]) == (1, 3)
    assert details.matched.tolist() == [True, False, False]


def test_one_prediction_cannot_count_as_two_reference_events():
    with pytest.raises(ValueError, match="two reference divisions"):
        event_window_recall(records(), [event(), event(4)])


def test_check_f1_uses_reviewed_negatives_and_does_not_count_true_negatives_in_f1():
    def score(tn):
        checks = pd.DataFrame(
            [
                dict(tracker="HOCT", check="Reviewed division checks", passed=34, total=52),
                dict(tracker="HOCT", check="False-division checks", passed=tn, total=tn + 6),
            ]
        )
        return review_check_metrics(checks).iloc[0]

    result = score(7)
    assert result.precision == 34 / 40
    assert result.recall == 34 / 52
    assert result.f1 == 68 / 92
    assert score(100).f1 == result.f1
    assert result.false_positive_checks == 6
