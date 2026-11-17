"""Figure 1D's headline is the like-for-like backend comparison the manuscript claims."""

import pytest

from bfs_figures.library.data import read_csv
from bfs_figures.library.visualize import platform_panels as pp


def test_like_for_like_numbers_come_from_the_released_tables():
    segment = read_csv("performance/results.csv")
    segment = segment[segment["stage"] == "segment"].set_index("variant")
    pytorch, tensorrt = segment.loc["E"], segment.loc["F"]
    assert (pytorch["backend"], tensorrt["backend"]) == ("PyTorch", "TensorRT")
    for column in ("roi_crop", "downsample", "dims_processed"):
        assert pytorch[column] == tensorrt[column]
    assert pytorch["inference_total_s"] == pytest.approx(172.478, abs=5e-4)
    assert tensorrt["inference_total_s"] == pytest.approx(54.301, abs=5e-4)
    assert f"{pytorch['inference_total_s'] / tensorrt['inference_total_s']:.2f}" == "3.18"
    assert (pytorch["wall_s"], tensorrt["wall_s"]) == pytest.approx((192.30, 78.15))
    assert f"{pytorch['wall_s'] / tensorrt['wall_s']:.2f}" == "2.46"


def test_every_object_keeps_a_match_in_the_backend_pair():
    comparisons = read_csv("performance/october_2026/results/comparisons.csv")
    pair = comparisons[comparisons["kind"] == pp.BACKEND_COMPARISON].set_index("compartment")
    assert (pair.loc["nuclei", "tp_0_5"], pair.loc["nuclei", "n_a"]) == (181, 181)
    assert (pair.loc["cell", "tp_0_5"], pair.loc["cell", "n_a"]) == (198, 198)
    assert (pair["n_a"] == pair["n_b"]).all()


def test_context_settings_change_the_object_counts():
    segment = read_csv("performance/results.csv")
    segment = segment[segment["stage"] == "segment"].set_index("variant")
    full, both = segment.loc["A"], segment.loc["E"]
    assert (full["nuclei_objects"], full["cyto_objects"]) == (193, 238)
    assert (both["nuclei_objects"], both["cyto_objects"]) == (181, 198)


def test_panel_refuses_a_pair_that_is_not_like_for_like(tmp_path):
    frame = read_csv("performance/results.csv")
    comparisons = read_csv("performance/october_2026/results/comparisons.csv")
    frame.loc[frame["variant"] == "F", "downsample"] = 1
    with pytest.raises(ValueError, match="not like-for-like"):
        pp.throughput_comparison(tmp_path, frame, comparisons, figure_size=(6.6, 1.26))


def test_panel_refuses_a_tensorrt_count_the_comparison_does_not_hold(tmp_path):
    """F's own count must match n_b, not only E's count and n_a."""
    frame = read_csv("performance/results.csv")
    comparisons = read_csv("performance/october_2026/results/comparisons.csv")
    frame.loc[(frame["variant"] == "F") & (frame["stage"] == "segment"), "nuclei_objects"] += 1
    with pytest.raises(
        ValueError, match=r"nuclei: comparisons\.csv and results\.csv counts disagree"
    ):
        pp.throughput_comparison(tmp_path, frame, comparisons, figure_size=(6.6, 1.26))


def test_chained_gain_is_the_full_resolution_pytorch_to_tensorrt_ratio():
    segment = read_csv("performance/results.csv")
    segment = segment[segment["stage"] == "segment"].set_index("variant")
    full, chained = segment.loc["A"], segment.loc["F"]
    assert (full["backend"], full["roi_crop"], str(full["downsample"])) == ("PyTorch", "off", "1")
    assert (chained["backend"], chained["roi_crop"], str(chained["downsample"])) == (
        "TensorRT",
        "on",
        "2",
    )
    assert f"{full['inference_total_s']:,.1f}" == "1,542.2"
    assert f"{full['inference_total_s'] / chained['inference_total_s']:.1f}" == "28.4"
