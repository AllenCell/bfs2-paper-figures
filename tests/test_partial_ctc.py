"""Partial division recall must preserve CTC overlap and child-count rules."""

import pandas as pd

from bfs_figures.library.partial_ctc import division_scores


def overlaps(mother=123):
    return pd.DataFrame(
        [
            dict(
                frame=0,
                reference_label=1,
                result_label=10,
                overlap_voxels=mother,
                reference_voxels=123,
            ),
            dict(
                frame=0,
                reference_label=1,
                result_label=0,
                overlap_voxels=123 - mother,
                reference_voxels=123,
            ),
            dict(
                frame=1,
                reference_label=2,
                result_label=20,
                overlap_voxels=123,
                reference_voxels=123,
            ),
            dict(
                frame=1,
                reference_label=3,
                result_label=30,
                overlap_voxels=123,
                reference_voxels=123,
            ),
        ]
    )


REF = [(1, 0, 0, 0), (2, 1, 1, 1), (3, 1, 1, 1)]
PRED = [(10, 0, 0, 0), (20, 1, 8, 10), (30, 1, 8, 10)]


def test_first_frame_parent_can_match_and_overlap_requires_strict_majority():
    accepted, _ = division_scores(overlaps(62), REF, PRED)
    rejected, _ = division_scores(overlaps(61), REF, PRED)
    assert accepted.passed.tolist() == [1, 1, 1, 1]
    assert rejected.passed.tolist() == [0, 0, 0, 0]


def test_later_third_child_rejects_division_even_if_expected_pair_matches():
    score, _ = division_scores(overlaps(), REF, [*PRED, (40, 4, 5, 10)])
    assert score.missed.tolist() == [1, 1, 1, 1]


def test_nonunique_parent_mapping_is_rejected():
    duplicate = pd.DataFrame(
        [
            dict(
                frame=0,
                reference_label=4,
                result_label=10,
                overlap_voxels=123,
                reference_voxels=123,
            )
        ]
    )
    score, _ = division_scores(pd.concat([overlaps(), duplicate]), [*REF, (4, 0, 0, 0)], PRED)
    assert score.passed.tolist() == [0, 0, 0, 0]
