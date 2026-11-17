"""Figure S14 restates scaling results; every stated value is read back from the receipts."""

import re

import pytest

from bfs_figures.cli import discover_workflows
from bfs_figures.library import capacity_summary as cs
from bfs_figures.library.data import load_manifest, read_csv
from bfs_figures.workflows.figures import supp_figure_14

LEGEND = supp_figure_14.__doc__


@pytest.fixture(scope="module")
def segmentation():
    return cs.segmentation_capacity()


@pytest.fixture(scope="module")
def tracking():
    return cs.tracking_capacity()


def test_baseline_completes_8_copies_and_reaches_both_caps(segmentation):
    baseline = segmentation[segmentation.lane == "baseline"]
    done = cs.largest_completed(segmentation, "baseline")
    assert done.copies == 8 and done.n_nuclei == 1606 and done.platform == "wsl"
    assert f"completed {done.input_gvox:.1f} Gvox (8 copies; 1,606 nuclei" in LEGEND
    assert f"in {cs.duration(done.wall_s)}, whole-device GPU peak {done.gpu_gib:.2f} GiB" in LEGEND
    limits = baseline[baseline.completion == "limit"].sort_values("input_gvox")
    assert list(limits.limit) == ["GPU cap", "host-memory cap"]
    stated = [f"{value:.1f}" for value in limits.input_gvox]
    assert stated == ["11.0", "22.1"]
    assert "GPU allocation cap at 11.0 Gvox" in LEGEND and "cap at 22.1 Gvox" in LEGEND
    # no completed baseline run lies beyond the first limit, and a limit saves no mask
    assert done.input_gvox < limits.input_gvox.min()
    assert limits.n_nuclei.isna().all()


def test_streamed_workstation_runs_reach_353_gvox(segmentation):
    streamed = segmentation[segmentation.lane == "streamed"]
    assert streamed.completion.eq("complete").all()
    done = cs.largest_completed(segmentation, "streamed")
    baseline = cs.largest_completed(segmentation, "baseline")
    assert f"{done.input_gvox:.2f}" == "353.52" and done.platform == "win32"
    assert done.n_nuclei == 103044 and cs.duration(done.wall_s) == "10 h 45 min"
    assert done.gpu_gib == 8.87 and done.copies == 512
    assert done.input_gvox / baseline.input_gvox == pytest.approx(64)
    assert "512 copies, 64 times the largest input the baseline completed" in LEGEND
    assert "103,044 nuclei in 10 h 45 min with a GPU peak of 8.87 GiB" in LEGEND
    wsl, windows = (streamed[streamed.platform == name].input_gvox for name in ("wsl", "win32"))
    spans = f"inputs from {streamed.input_gvox.min():.1f} to {done.input_gvox:.1f} Gvox, "
    spans += f"under WSL up to {wsl.max():.1f} Gvox and under native Windows from "
    spans += f"{windows.min():.1f} to {windows.max():.1f} Gvox"
    assert spans in LEGEND


def test_the_h200_run_is_one_completed_teravoxel_point(segmentation):
    h200 = segmentation[segmentation.lane == "h200"]
    assert len(h200) == 1
    done = h200.iloc[0]
    assert done.completion == "complete" and done.platform == "linux_beaker"
    assert f"{done.input_gvox:,.2f}" == "1,060.57" and done.copies == 1536
    assert done.n_nuclei == 300945 and cs.duration(done.wall_s) == "44 h 41 min"
    assert "1,060.6 Gvox (1.06 teravoxels; 1,536 copies) with ROI detection off" in LEGEND
    assert f"300,945 nuclei in 44 h 41 min with a GPU peak of {done.gpu_gib:.2f} GiB" in LEGEND
    points = cs.segmentation_points()
    receipt = points[points.plot_variant == "OOC_BEAKER"].iloc[0]
    assert not receipt.roi_detection and receipt.gpu_model == "NVIDIA H200"


def test_tracking_ladder_reaches_a_million_nuclei_and_hoct_completes_nothing(tracking):
    bfs = tracking[tracking.lane == "bfs"]
    assert bfs.completion.eq("complete").all() and bfs.frames.eq(10).all()
    assert list(bfs.series_start) == [50_000, 100_000, 250_000, 500_000, 1_000_000]
    assert list(bfs.objects_max) == [53_656, 106_929, 266_985, 532_506, 1_064_500]
    assert "start with 50,000 to 1,000,000 nuclei and reach 53,656 to 1,064,500" in LEGEND
    done = cs.largest_completed(tracking, "bfs")
    stated = f"{done.s_per_frame:.0f} s per frame with a whole-device GPU peak of "
    stated += f"{done.gpu_gib:.2f} GiB and scored TRA {done.tra:.3f}"
    assert stated in LEGEND and stated.endswith("6.77 GiB and scored TRA 1.000")
    hoct = tracking[tracking.lane == "hoct"]
    assert len(hoct) == 1 and hoct.completion.eq("limit").all()
    assert hoct.series_start.iloc[0] == 50_000
    assert f"whole-device peak {hoct.gpu_gib.iloc[0]:.1f} GiB" in LEGEND
    # the uncapped validation run is not a capacity point, and it did not complete either
    ladder = read_csv(cs.TRACKING_LADDER)
    uncapped = ladder[ladder.arm == "hoct_syn50k_nocap"].iloc[0]
    assert uncapped.status.startswith("crash") and "no cap: validation" in uncapped.status
    assert set(ladder[ladder.tracker == "hoct"].dataset) == {"syn50k"}


def test_each_lane_records_the_code_its_receipts_name(segmentation, tracking):
    from bfs_figures.library import provenance

    provenance.reset_reads()
    cs.segmentation_capacity()
    cs.tracking_capacity()
    producers = dict(provenance._PANEL_PRODUCERS)
    provenance.reset_reads()
    assert set(producers) == {
        "A baseline (wsl)",
        "A streamed (wsl)",
        "A streamed (win32)",
        "A h200 (linux_beaker)",
        "B",
    }
    assert producers["A h200 (linux_beaker)"]["commit"] == "4b66ae47c"
    assert producers["A streamed (win32)"]["commit"].startswith("7285986cf")
    assert producers["B"]["commit"] == "2f8bea617"


def test_exactness_statement_matches_the_comparison_table():
    summary = cs.exactness()
    assert summary["comparisons"] == summary["byte_identical"] == 149
    assert summary["distinct_output_files"] == 46 and summary["changed_voxels"] == 0
    assert "149 smaller matched comparisons covering 46 distinct mask files" in LEGEND
    assert cs.EXACTNESS_SOURCE in LEGEND
    compare = read_csv(cs.EXACTNESS_SOURCE.removeprefix("data/"))
    # every comparison sets a streamed mask against an in-memory one
    assert compare.arm.str.startswith("ooc__").all()
    assert not compare.reference.str.startswith("ooc__").any()


def test_a_differing_mask_stops_the_build(monkeypatch):
    summary = cs.exactness_summary() | {"byte_identical": 148}
    monkeypatch.setattr(cs, "exactness_summary", lambda: summary)
    with pytest.raises(ValueError, match="masks differ"):
        cs.exactness()


def test_an_unrecognised_limit_is_not_drawn_as_a_known_one():
    assert cs._limit_kind("GPU limit (90% cap, WDDM spill)") == "GPU cap"
    with pytest.raises(ValueError, match="Unrecognised limit"):
        cs._limit_kind("stopped")


def test_durations_round_to_whole_minutes():
    assert cs.duration(397.4) == "6.6 min"
    assert cs.duration(38719.5) == "10 h 45 min"
    assert cs.duration(160834.8) == "44 h 41 min"
    assert cs.duration(7199.9) == "2 h 0 min"


def test_panels_build_with_plain_log_labels(tmp_path, segmentation, tracking):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs_figures.library.visualize import capacity_panels as panels
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    size = (6.7, 2.3)
    assert panels.segmentation_panel(tmp_path, segmentation, figure_size=size, name="a").is_file()
    assert panels.tracking_panel(tmp_path, tracking, figure_size=size, name="b").is_file()
    fig, ax = plt.subplots()
    panels._plain_log_x(ax, (1, 10, 100, 1000), (0.45, 2600), {1000: "1 teravoxel"})
    fig.canvas.draw()
    labels = [label.get_text() for label in ax.get_xticklabels()]
    assert labels == ["1", "10", "100", "1,000\n(1 teravoxel)"]
    assert not any(label.get_text() for label in ax.xaxis.get_minorticklabels())
    plt.close(fig)


def test_workflow_manifest_and_legend_are_registered():
    workflow = discover_workflows()["supp-figure-14"]
    assert "supp-figure" in workflow.tags
    title = "**Figure S14. Segmentation and tracking capacity at a glance, related to Figures 2, 3"
    assert title + " and 5.**" in workflow.docstring
    manifest = load_manifest("capacity_scaling")
    assert "supp_figure_14" in manifest["related_figures"]
    assert f"data/{cs.TRACKING_LADDER.split('/')[0]}" in manifest["local_paths"]
    assert "not biological accuracy in an intact organism" in LEGEND
    assert "—" not in LEGEND
    assert all(re.search(r"\d–\d", LEGEND[i - 1 : i + 2]) for i, c in enumerate(LEGEND) if c == "–")


def test_tracking_ladder_files_carry_their_audited_bytes():
    """ladder.csv and fits.csv lost their CRLF once on commit and stopped matching the audit."""
    from bfs_figures.library.performance_scaling import audited_path

    for name in ("ladder.csv", "fits.csv", "job5/ladder.csv", "job5/fits.csv"):
        audited_path(f"tracking_fresh_2026-10-24/{name}")


def test_a_changed_ladder_value_stops_the_build(tmp_path, monkeypatch):
    """Matching object counts are not enough: any other edited ladder value is refused."""
    import shutil

    from bfs_figures.library import performance_scaling as ps
    from bfs_figures.settings.panels import repo_root

    snapshot = tmp_path / "data" / "tracking_fresh_2026-10-24"
    shutil.copytree(repo_root() / "data" / "tracking_fresh_2026-10-24", snapshot)
    monkeypatch.setattr(ps, "repo_root", lambda: tmp_path)
    ladder = snapshot / "ladder.csv"
    # s_per_frame of the million-nucleus point; the object counts stay as they were
    ladder.write_bytes(ladder.read_bytes().replace(b",895.305,", b",795.305,", 1))
    with pytest.raises(
        ValueError, match=r"Audited source changed: data/tracking_fresh_2026-10-24/ladder\.csv"
    ):
        cs.tracking_capacity()
