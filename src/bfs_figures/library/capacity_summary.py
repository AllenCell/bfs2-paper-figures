"""The largest completed runs, and the limits reached, from the scaling receipts.

Figures S8 and S9 plot runtime and memory for every scaling point. This module reduces
the same audited tables to the two questions a reader asks first: how large an input
did each configuration finish, and where did it stop. It adds no measurement; a run
counts as completed or as a limit exactly as it does in those figures.
"""

from __future__ import annotations

import json

import pandas as pd

from bfs_figures.library.performance_scaling import (
    audited_path,
    exactness_summary,
    segmentation_points,
)
from bfs_figures.library.provenance import record_data_producer

SEGMENTATION_SERIES = "s1_ds2"
SEGMENTATION_LANES = {
    "baseline": ("C0",),
    "streamed": ("OOC", "OOC_WIN"),
    "h200": ("OOC_BEAKER",),
}
"""Lane to the plotted variants of Figure S9 that it gathers."""

LIMIT_KINDS = {"GPU limit": "GPU cap", "host-RAM cap": "host-memory cap"}
TRACKING_LADDER = "tracking_fresh_2026-10-24/ladder.csv"
EXACTNESS_SOURCE = "data/performance_scaling_2026-10-05/raw/segmentation/compare.csv"


def _limit_kind(status: str) -> str:
    kinds = [label for marker, label in LIMIT_KINDS.items() if marker in status]
    if len(kinds) != 1:
        raise ValueError(f"Unrecognised limit: {status}")
    return kinds[0]


def segmentation_capacity() -> pd.DataFrame:
    """One row per input volume and lane of the twofold-downsampled nuclear series."""
    points = segmentation_points()
    points = points[points.plot_eligible & points.series.eq(SEGMENTATION_SERIES)]
    rows = []
    for lane, variants in SEGMENTATION_LANES.items():
        selected = points[points.plot_variant.isin(variants)]
        if not selected.completion.isin(["complete", "limit"]).all():
            raise ValueError(f"Unexpected completion state in lane {lane}")
        # No one release ran every point, so each lane names the code its receipts name.
        for platform, group in selected.groupby("platform"):
            for commit in sorted(set(group.code_sha.dropna()) - {""}):
                record_data_producer(
                    commit=commit, ref=f"{lane} receipts", panel=f"A {lane} ({platform})"
                )
        for row in selected.itertuples():
            rows.append(
                {
                    "lane": lane,
                    "input_gvox": row.input_gvox,
                    "copies": int(row.point.rsplit("x", 1)[-1].removeprefix("y")),
                    "completion": row.completion,
                    "limit": _limit_kind(row.status) if row.completion == "limit" else "",
                    "platform": row.platform,
                    "wall_s": row.wall_s,
                    "gpu_gib": row.gpu_gb,
                    # a limit attempt has no saved mask, so it reports no nuclei
                    "n_nuclei": row.n_nuclei if row.completion == "complete" else float("nan"),
                }
            )
    frame = pd.DataFrame(rows).sort_values(["lane", "input_gvox", "platform"])
    return frame.reset_index(drop=True)


def largest_completed(frame: pd.DataFrame, lane: str) -> pd.Series:
    """The completed run with the most input (or most objects) in one lane."""
    done = frame[(frame.lane == lane) & (frame.completion == "complete")]
    size = "input_gvox" if "input_gvox" in frame else "objects_max"
    return done.sort_values(size).iloc[-1]


def tracking_capacity() -> pd.DataFrame:
    """The synthetic object ladder: one row per tracker and ten-frame series.

    Validation attempts (the uncapped HOCT rerun) and the larger-radius control are
    not capacity points and are left out. Each series' frame counts are checked
    against the generator's own record.
    """
    ladder = pd.read_csv(audited_path(TRACKING_LADDER))
    ladder = ladder[ladder.series.eq("syn")]
    (commit,) = set(ladder.code_sha)
    record_data_producer(commit=commit, ref="synthetic tracking ladder", panel="B")
    rows = []
    for row in ladder.itertuples():
        path = audited_path(f"tracking_fresh_2026-10-24/job5/synth_{row.dataset}.json")
        counts = [frame["objects"] for frame in json.loads(path.read_text())["frames"]]
        if (
            len(counts) != row.frames
            or min(counts) != row.objects_min
            or max(counts) != row.objects_max
        ):
            raise ValueError(f"Ladder counts disagree with the generator: {row.dataset}")
        if row.status == "ok" and row.clean:
            completion = "complete"
        elif row.status.startswith("GPU limit"):
            completion = "limit"
        else:
            raise ValueError(f"Unexpected tracking status: {row.arm}: {row.status}")
        rows.append(
            {
                "lane": row.tracker,
                "series_start": row.objects_min,
                "objects_max": row.objects_max,
                "frames": row.frames,
                "completion": completion,
                "limit": "GPU cap" if completion == "limit" else "",
                "s_per_frame": row.s_per_frame,
                "gpu_gib": row.gpu_device_gb,
                "tra": row.TRA,
            }
        )
    frame = pd.DataFrame(rows).sort_values(["lane", "objects_max"]).reset_index(drop=True)
    for lane in frame.lane.unique():
        if frame[frame.lane == lane].duplicated("objects_max").any():
            raise ValueError(f"Duplicated tracking series: {lane}")
    return frame


def exactness() -> dict:
    """Matched in-memory against streamed mask comparisons, all of which must agree."""
    summary = exactness_summary()
    if not (
        summary["comparisons"] == summary["byte_identical"] == summary["array_identical"]
        and summary["changed_voxels"] == 0
    ):
        raise ValueError(f"Streamed and in-memory masks differ: {summary}")
    return summary


def duration(seconds: float) -> str:
    """Whole hours and minutes for long runs, minutes to one decimal for short ones."""
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60} min"
