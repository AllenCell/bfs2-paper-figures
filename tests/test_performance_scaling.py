"""Guard the scientific distinctions that can invalidate a scaling comparison."""

import numpy as np
import pytest

from bfs_figures.library.performance_scaling import (
    exactness_summary,
    fitted_slopes,
    segmentation_points,
    tracking_points,
)


@pytest.fixture(scope="module")
def tracking():
    return tracking_points()


@pytest.fixture(scope="module")
def segmentation():
    return segmentation_points()


def test_movie_volume_is_not_single_frame_volume(tracking):
    row = tracking[tracking.arm == "bfs_trif_t8"].iloc[0]
    assert row.completion == "complete"
    assert row.input_gvox_frame == pytest.approx(14.196)
    assert row.movie_gvox == pytest.approx(283.92)
    assert row.objects_frame == 2176


def test_solver_incumbent_and_gpu_spill_are_not_uncapped_completions(tracking):
    assert tracking[tracking.status.str.contains("suboptimal")].completion.eq("incumbent").all()
    assert tracking[tracking.status.str.contains("label-wrapped")].plot_eligible.eq(False).all()
    assert tracking[tracking.arm == "bfs_ce576_f10_u32"].completion.eq("limit").all()
    assert (tracking[tracking.plot_eligible].exclusion_reason == "").all()


def test_out_of_core_volume_uses_uncropped_input(segmentation):
    same_stack = segmentation[
        (segmentation.series == "s1_ds2")
        & (segmentation.point == "lat_T0200_xy64")
        & segmentation.plot_eligible
    ]
    assert np.allclose(same_stack.input_gvox, 44.19028224)
    ooc = same_stack[same_stack.variant == "OOC"].iloc[0]
    assert ooc.reported_x_gvox == pytest.approx(44.19028224)
    assert ooc.n_nuclei == 12857
    assert not ooc.volume_corrected
    assert ooc.cellpose_gvox == pytest.approx(5.399329104)
    assert not segmentation[segmentation.superseded].plot_eligible.any()
    assert (
        segmentation[segmentation.plot_eligible & segmentation.platform.eq("wsl")].input_gvox.max()
        < 100
    )


def test_exactness_rows_are_not_distinct_mask_files():
    summary = exactness_summary()
    assert summary == {
        "comparisons": 149,
        "distinct_output_files": 46,
        "byte_identical": 149,
        "array_identical": 149,
        "changed_voxels": 0,
    }


def test_exponent_does_not_fit_failed_attempt_time(tracking):
    points = tracking[tracking.plot_eligible]
    fits = fitted_slopes(points, "input_gvox_frame", "wall_s", ["tracker", "series"])
    ce10 = fits[(fits.tracker == "BFS") & (fits.series == "ce10")].iloc[0]
    assert ce10.n == 5
    assert ce10.exponent == pytest.approx(1.05749, abs=0.00002)
    assert ce10.max_x < 7


def test_completed_native_windows_point_is_separate_from_wsl(segmentation):
    native = segmentation[segmentation.plot_variant.eq("OOC_WIN")]
    assert len(native) == 4
    largest = native.sort_values("input_gvox").iloc[-1]
    assert largest.input_gvox == pytest.approx(353.52225792)
    assert largest.n_nuclei == 103044
    assert largest.wall_s == 38719.5
    assert largest.ram_gb == 34.7
    assert largest.ram_tree_gb == 41.36
    assert largest.gpu_gb == 8.87
    assert largest.completion == "complete"
    assert largest.source_snapshot == "segmentation_scaling_2026-10-08_windows"
    assert np.isnan(largest.reported_x_gvox)  # Producer table has not imported this run.
    previous = native[native.point.eq("lat_T0200_xy256")].iloc[0]
    assert previous.input_gvox == pytest.approx(176.76112896)
    assert previous.n_nuclei == 51514
    assert previous.wall_s == 17709.5
    assert largest.n_nuclei > np.iinfo(np.uint16).max
    fits = fitted_slopes(
        segmentation[segmentation.plot_eligible],
        "input_gvox",
        "wall_s",
        ["series", "variant", "platform"],
    )
    windows_fit = fits[
        (fits.series == "s1_ds2") & (fits.variant == "OOC") & (fits.platform == "win32")
    ].iloc[0]
    wsl_fit = fits[
        (fits.series == "s1_ds2") & (fits.variant == "OOC") & (fits.platform == "wsl")
    ].iloc[0]
    assert windows_fit.n == 4 and windows_fit.max_x == pytest.approx(353.52225792)
    assert wsl_fit.n == 6 and wsl_fit.max_x < 100


def test_beaker_teravoxel_point_is_separate_and_flagged_roi_off(segmentation):
    beaker = segmentation[segmentation.plot_variant.eq("OOC_BEAKER")]
    assert len(beaker) == 1
    row = beaker.iloc[0]
    assert row.platform == "linux_beaker" and row.gpu_model == "NVIDIA H200"
    assert row.input_gvox == pytest.approx(1060.56677376)
    assert row.cellpose_gvox == pytest.approx(351 * 15520 * 24336 / 1e9)  # whole volume, no ROI
    assert row.n_nuclei == 300945
    assert row.wall_s == 160834.8
    assert (row.ram_gb, row.ram_tree_gb, row.gpu_gb, row.scratch_gb) == (18.97, 248.7, 3.28, 2716.3)
    assert row.completion == "complete" and row.plot_eligible
    assert not row.roi_detection  # its stretch spans the whole volume: counts are not comparable
    assert row.source_snapshot == "segmentation_scaling_2026-10-29_beaker"
    fits = fitted_slopes(
        segmentation[segmentation.plot_eligible],
        "input_gvox",
        "wall_s",
        ["series", "variant", "platform"],
    )
    assert not fits.platform.eq("linux_beaker").any()  # one point on other hardware: never fitted
    assert fits[fits.platform.eq("win32")].max_x.max() == pytest.approx(353.52225792)


def test_beaker_point_has_a_same_code_roi_on_control():
    import json
    import re

    from bfs_figures.library.performance_scaling import BEAKER_SNAPSHOT, frozen_path, snapshot_root

    index = json.loads((snapshot_root(BEAKER_SNAPSHOT) / "source_index.json").read_text())
    (control,) = index["controls"]
    log = frozen_path(control["files"]["run.log"], snapshot=BEAKER_SNAPSHOT).read_text()
    done = re.findall(r"out-of-core segmentation done in [\d.]+s: nuclei (\d+)", log)
    assert done == ["309175"] and control["log_completion"]["n_nuclei"] == 309175
    assert control["roi"] is not None  # ROI on, unlike the plotted point
    receipt = json.loads(
        frozen_path(control["files"]["result.json"], snapshot=BEAKER_SNAPSHOT).read_text()
    )
    assert receipt["state"].startswith("failed")  # it has no mask, so it is never plotted


def test_roi_off_beaker_count_feeds_no_count_curve_or_count_axis(segmentation):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs_figures.library.visualize.scaling_panels import _count_scale, _count_values

    assert segmentation.loc[segmentation.count_comparable, "roi_detection"].ne(False).all()
    assert not segmentation[segmentation.plot_variant.eq("OOC_BEAKER")].count_comparable.any()
    plotted = segmentation[segmentation.plot_eligible & segmentation.series.eq("s1_ds2")]
    assert plotted.plot_variant.eq("OOC_BEAKER").any()  # still on the runtime/memory axes
    counts = _count_values(plotted, "input_gvox", "n_nuclei")
    assert counts.input_gvox.max() == pytest.approx(353.52225792)
    assert not counts.n_nuclei.eq(300945).any()
    fig, ax = plt.subplots()
    ax.set_xlim(0, plotted.input_gvox.max() * 1.05)
    ticks = _count_scale(ax, plotted, "input_gvox", "n_nuclei", "Output nuclei (k)").get_xticks()
    plt.close(fig)
    # The top axis stops at the largest comparable count, with ticks thinned to fit its span.
    assert ticks.tolist() == [0, 50, 100]


def test_superseded_attempts_are_retained_without_duplicate_current_points(segmentation):
    assert len(segmentation) == 79
    assert segmentation.superseded.sum() == 18
    assert segmentation.plot_eligible.sum() == 59
    assert not segmentation[segmentation.superseded].plot_eligible.any()
    assert segmentation[segmentation.superseded].completion.eq("excluded").all()
    assert segmentation[segmentation.plot_eligible].input_gvox.gt(0).all()
    control = segmentation[
        segmentation.source_variant.eq("C0-win") & ~segmentation.superseded
    ].iloc[0]
    assert not control.plot_eligible
    assert "exactness control" in control.exclusion_reason
    limit = segmentation[
        segmentation.series.eq("s1_ds1")
        & segmentation.point.eq("lat_T0200_x4")
        & segmentation.variant.eq("C0")
    ].iloc[0]
    assert limit.completion == "limit"
    assert limit.input_gvox == pytest.approx(2.76189264)
