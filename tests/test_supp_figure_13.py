"""Figure S13 states numbers; each one is recomputed here from the released files."""

import re

import numpy as np
import pytest

from bfs_figures.cli import discover_workflows
from bfs_figures.library import attenuation_fits as af
from bfs_figures.library.data import load_manifest
from bfs_figures.workflows.figures import supp_figure_13

LEGEND = supp_figure_13.__doc__


@pytest.fixture(scope="module")
def fits():
    return af.load_fits()


@pytest.fixture(scope="module")
def profiles(fits):
    return {channel: af.example_profile(fits, channel) for channel in af.CHANNELS}


def test_every_group_has_25_scenes_and_the_legend_medians(fits):
    summary = af.half_depth_summary(fits).set_index(["project", "channel"])
    assert len(fits) == 100 and summary.n.eq(25).all()
    high = f"{summary.loc[('high', 'C0'), 'median']:.1f} µm for CAAX and "
    high += f"{summary.loc[('high', 'C1'), 'median']:.1f} µm for H2B at high irradiance"
    low = f"{summary.loc[('low', 'C0'), 'median']:.1f} and "
    low += f"{summary.loc[('low', 'C1'), 'median']:.1f} µm at low irradiance"
    assert high == "28.0 µm for CAAX and 38.1 µm for H2B at high irradiance" and high in LEGEND
    assert low == "31.0 and 68.7 µm at low irradiance" and low in LEGEND
    assert "25 high-irradiance scenes (acquisition 3500008161)" in LEGEND
    assert fits[fits.project == "high"].scene.str.startswith("3500008161_").all()
    assert fits[fits.project == "low"].scene.str.startswith("3500008568_").all()


def test_slope_is_per_plane_and_intercept_is_the_log_signal_at_the_fit_start(fits):
    fit = af.example_fit(fits, "C1")
    assert af.model_signal(fit, np.array([fit.z_fit_start]))[0] == pytest.approx(
        np.exp(fit.z_exp_a)
    )
    half_depth_planes = np.log(2) / -fit.z_exp_b
    start = af.model_signal(fit, np.array([fit.z_fit_start]))[0]
    half = af.model_signal(fit, np.array([fit.z_fit_start + half_depth_planes]))[0]
    assert half == pytest.approx(start / 2)
    assert half_depth_planes * af.Z_STEP_UM == pytest.approx(fit.half_depth_um)


def test_the_saved_fit_gives_the_gain_that_was_applied_to_the_released_voxels(profiles):
    for profile in profiles.values():
        assert len(profile["z_index"]) == 111 and profile["stride"] == 2
        inside = (profile["gain_model"] >= profile["gain_low"] - 1e-6) & (
            profile["gain_model"] < profile["gain_high"] + 1e-6
        )
        assert inside.all()
        # the bracket is tight enough for its midpoint to stand for the applied gain
        assert (profile["gain_high"] - profile["gain_low"]).max() < 0.025
        assert profile["deepest_gain"] == pytest.approx(profile["deepest_saved_gain"], rel=1e-6)
        # nothing before the first fitted plane is amplified
        before = profile["z_index"] < profile["fit"].z_fit_start
        assert np.all(profile["gain_high"][before] > 1) and np.all(profile["gain_low"][before] <= 1)
    assert "all 111 planes of both channels" in LEGEND
    from bfs_figures.library.visualize.attenuation_panels import GAIN_MARKER_STEP

    spacing = GAIN_MARKER_STEP * profiles["C1"]["stride"] * af.Z_STEP_UM
    assert f"drawn every {spacing:g} µm" in LEGEND


def test_the_measured_statistic_reproduces_the_saved_fit(profiles):
    for channel, profile in profiles.items():
        fit, fitted = profile["fit"], profile["fitted"]
        # the fit starts where the recomputed statistic peaks ...
        assert profile["z_index"][np.argmax(profile["signal"])] == fit.z_fit_start
        # ... and refitting the recomputed points returns the saved slope within 2%
        slope = np.polyfit(profile["z_index"][fitted], np.log(profile["signal"][fitted]), 1)[0]
        assert slope == pytest.approx(fit.z_exp_b, rel=0.02), channel
        # the 60th-percentile target is recovered from the sampled volume within 2%
        assert np.percentile(profile["signal"], 60) == pytest.approx(fit.target_value, rel=0.02)


def test_example_numbers_in_the_legend_come_from_the_released_scene(profiles):
    h2b, caax = profiles["C1"], profiles["C0"]
    assert f"R² {h2b['r_squared']:.3f} for H2B, {caax['r_squared']:.3f} for CAAX" in LEGEND
    assert round(h2b["r_squared"], 2) == round(caax["r_squared"], 2) == 0.96
    assert "accounts for 96% of the variance" in LEGEND
    depths = f"half-depths of {h2b['fit'].half_depth_um:.1f} and {caax['fit'].half_depth_um:.1f} µm"
    assert depths in LEGEND

    def crossing(profile):
        fit = profile["fit"]
        planes = fit.z_fit_start + (fit.z_exp_a - np.log(fit.target_value)) / -fit.z_exp_b
        return planes * af.Z_STEP_UM

    assert f"({crossing(h2b):.1f} µm for H2B, {crossing(caax):.1f} µm for CAAX)" in LEGEND
    for profile in (h2b, caax):
        # the first released plane with a gain above 1 is the first beyond the crossing
        assert 0 <= profile["first_boosted_um"] - crossing(profile) < 2 * af.Z_STEP_UM
    gains = f"{h2b['deepest_gain']:.2f}-fold (H2B) and {caax['deepest_gain']:.2f}-fold (CAAX)"
    assert gains in LEGEND
    assert af.EXAMPLE_SCENE.endswith("3500008568_20260501_25_5_S21")
    assert "scene S21 of acquisition 3500008568" in LEGEND


def test_a_fit_that_does_not_decay_is_refused(monkeypatch, fits):
    broken = fits.copy()
    broken.loc[0, "z_exp_b"] = 0.001
    monkeypatch.setattr(af, "read_csv", lambda _: broken)
    with pytest.raises(ValueError, match="does not decay"):
        af.load_fits()


def test_a_missing_scene_is_refused(monkeypatch, fits):
    monkeypatch.setattr(af, "read_csv", lambda _: fits.iloc[2:])
    with pytest.raises(ValueError, match="25 scenes"):
        af.load_fits()


def test_fitted_panels_build_with_plain_log_labels(tmp_path, fits):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs_figures.library.visualize import attenuation_panels as panels
    from bfs_figures.settings.colors import assert_crm_safe
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    assert_crm_safe(panels.IRRADIANCE_COLORS)
    for draw, name in ((panels.decay_panel, "c"), (panels.half_depth_panel, "d")):
        assert draw(tmp_path, fits, figure_size=(3.9, 2.4), name=name).is_file()
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(0.009, 1.15)
    panels._plain_log_axis(ax.yaxis, (0.01, 0.1, 1))
    fig.canvas.draw()
    assert [label.get_text() for label in ax.get_yticklabels()] == ["0.01", "0.1", "1"]
    assert not any(label.get_text() for label in ax.yaxis.get_minorticklabels())
    plt.close(fig)


def test_workflow_manifest_and_legend_are_registered():
    workflow = discover_workflows()["supp-figure-13"]
    assert "supp-figure" in workflow.tags
    assert "**Figure S13. Depth-attenuation exponential fits, related to Figures 1 and 4.**" in (
        workflow.docstring
    )
    assert "supp_figure_13" in load_manifest("attenuation_fits")["related_figures"]
    assert "supp_figure_13" in load_manifest("platform_examples")["related_figures"]
    assert load_manifest("attenuation_fits")["n_rows"] == 100
    # dashes are ranges between numbers, never punctuation
    assert "—" not in LEGEND
    assert all(re.search(r"\d–\d", LEGEND[i - 1 : i + 2]) for i, c in enumerate(LEGEND) if c == "–")


def test_every_build_records_the_example_recipe():
    """The parse is cached, but a second build in one process must still list the recipe."""
    from bfs_figures.library import provenance

    for _ in range(2):
        provenance.reset_reads()
        af._example_record("C1")
        assert any(
            read["path"].endswith(af.EXAMPLE_RECIPE.rsplit("/", 1)[-1])
            for read in provenance.reads()
        )
