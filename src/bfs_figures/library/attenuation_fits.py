"""Released depth-attenuation fits, and the one released scene they can be checked against.

BFS2 saves one row per channel and scene in ``QC_Diagnostics/z_fit_params.csv``. Its
exponential model of the per-plane signal statistic is::

    signal(z) = exp(z_exp_a + z_exp_b * (z - z_fit_start))        for z >= z_fit_start

with ``z`` a plane index, so ``z_exp_a`` is the natural logarithm of the fitted signal
at the first fitted plane (camera counts after black-reference subtraction) and
``z_exp_b`` is the slope per plane. In boost-only mode the applied gain is
``max(1, target_value / signal(z))`` from the first fitted plane on, and 1 before it.

``attenuation_fits.csv`` collects those rows for the 25 scenes of each Nikon benchmark
acquisition. The acquisition drive is not needed to draw them, but a fitted line says
nothing about how well it fits. One scene of the low-irradiance acquisition is released
as voxels, before and after the correction, for the Figure 1B volume views; everything
here that is called measured comes from those two volumes per channel.
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np
import pandas as pd

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

FITS = "workstation_audit/attenuation_fits.csv"
Z_STEP_UM = 0.5
"""Axial sampling of both acquisitions, which converts a slope per plane to depth."""

SCENES_PER_GROUP = 25
PROJECTS = ("high", "low")
CHANNELS = ("C0", "C1")
"""C0 is CAAX at 488 nm and C1 is H2B at 640 nm, as in ``settings.colors``."""

SIGNAL_PERCENTILE = 99.5
BACKGROUND_PERCENTILE = 10.0
"""The per-plane statistic BFS2 fits is the difference of these two percentiles."""

EXAMPLE_PROJECT = "low"
EXAMPLE_SCENE = "3500008568_20260501_25_5_S21"
EXAMPLE_RECIPE = "reviews/figure1-dual-channel/2026-09-23/provenance.json"
EXAMPLE_VOLUMES = {
    "C1": ("restoration_blackref_volume.npz", "restoration_depth_volume.npz"),
    "C0": ("restoration_caax_blackref_volume.npz", "restoration_caax_depth_volume.npz"),
}
"""Black-reference-subtracted and attenuation-corrected voxels of the example scene."""


def load_fits() -> pd.DataFrame:
    """The 100 saved fits, refused if they are not what the figure says they are."""
    fits = read_csv(FITS)
    groups = fits.groupby(["project", "channel"]).scene.nunique()
    expected = {(project, channel) for project in PROJECTS for channel in CHANNELS}
    if set(groups.index) != expected or not groups.eq(SCENES_PER_GROUP).all():
        raise ValueError(f"Expected {SCENES_PER_GROUP} scenes per acquisition and channel")
    if fits.duplicated(["project", "scene", "channel"]).any():
        raise ValueError("More than one fit for a scene and channel")
    if not fits.z_model_used.eq("exp").all() or not fits.boost_only_z.eq(1).all():
        raise ValueError("A saved fit is not a boost-only exponential")
    if not (fits.z_exp_b < 0).all():
        raise ValueError("A saved fit does not decay with depth")
    half_depth = Z_STEP_UM * np.log(2) / -fits.z_exp_b
    if not np.allclose(fits.half_depth_um, half_depth, rtol=1e-12):
        raise ValueError("Released half-depths disagree with the saved slopes")
    return fits


def half_depth_summary(fits: pd.DataFrame) -> pd.DataFrame:
    """Scenes and half-depth quartiles for each acquisition and channel."""
    summary = fits.groupby(["project", "channel"]).half_depth_um.agg(
        n="count", median="median", minimum="min", maximum="max"
    )
    return summary.reset_index()


def model_signal(fit, z_index: np.ndarray) -> np.ndarray:
    """The fitted signal statistic at plane indices at or beyond the first fitted plane."""
    return np.exp(fit.z_exp_a + fit.z_exp_b * (np.asarray(z_index, float) - fit.z_fit_start))


def model_gain(fit, z_index: np.ndarray) -> np.ndarray:
    """Boost-only gain implied by a saved fit; no plane before the fit start is changed."""
    z_index = np.asarray(z_index, float)
    gain = np.maximum(1.0, fit.target_value / model_signal(fit, z_index))
    return np.where(z_index >= fit.z_fit_start, gain, 1.0)


def example_fit(fits: pd.DataFrame, channel: str):
    """The saved fit of the example scene, checked against the record of its voxels."""
    rows = fits[
        (fits.project == EXAMPLE_PROJECT)
        & (fits.scene == EXAMPLE_SCENE)
        & (fits.channel == channel)
    ]
    if len(rows) != 1:
        raise ValueError(f"No single fit for {EXAMPLE_SCENE} {channel}")
    return rows.iloc[0]


def _example_record(channel: str) -> dict:
    """What the staging script recorded when it sampled the example scene's volumes.

    The parse is cached; the read is recorded on every call, because each build resets the
    provenance record and a cached call would otherwise leave the recipe out of it.
    """
    record_read(repo_root() / EXAMPLE_RECIPE)
    return _parsed_example_record(channel)


@cache
def _parsed_example_record(channel: str) -> dict:
    path = repo_root() / EXAMPLE_RECIPE
    sources = json.loads(path.read_text(encoding="utf-8"))["native_sources_and_verification"]
    (source,) = [s for s in sources if s["fit"]["channel"] == channel]
    return source


def example_profile(fits: pd.DataFrame, channel: str) -> dict:
    """Measured signal and applied gain against depth for one released scene.

    The signal statistic is recomputed from the released black-reference-subtracted
    volume. BFS2 saves the corrected plane as ``uint16(plane * gain)``, which
    truncates, so every voxel pair brackets the gain that was applied to its plane:
    it is at least ``after / before`` and below ``(after + 1) / before``. The
    intersection over a plane is narrow, and the gain the saved fit implies has to
    fall inside it.
    """
    fit = example_fit(fits, channel)
    record = _example_record(channel)
    stages = {item["key"]: item for item in record["records"]}
    strides = {tuple(stages[key]["display_stride_zyx"]) for key in ("blackref", "depth")}
    if (
        record["scene"] != EXAMPLE_SCENE
        or stages["blackref"]["native_shape_zyx"][0] != fit.z_len
        or len(strides) != 1
        or any(not np.isclose(record["fit"][key], fit[key]) for key in ("z_exp_a", "z_exp_b"))
        or record["fit"]["z_fit_start"] != fit.z_fit_start
        or record["native_verification"]["attenuation_mismatches"] != 0
    ):
        raise ValueError(f"The released {channel} volumes are not the fitted scene")
    stride = strides.pop()[0]
    before_name, after_name = EXAMPLE_VOLUMES[channel]
    volumes = []
    for name in (before_name, after_name):
        path = DATA_DIR / "platform_examples" / name
        record_read(path)
        with np.load(path) as archive:
            volumes.append(archive["image"].astype(np.float64))
    before, after = volumes
    z_index = np.arange(before.shape[0]) * stride
    if before.shape != after.shape or z_index[-1] > fit.z_len - 1:
        raise ValueError(f"The released {channel} volumes do not span the fitted stack")
    high, low = np.percentile(before, [SIGNAL_PERCENTILE, BACKGROUND_PERCENTILE], axis=(1, 2))
    signal = high - low
    gain_low, gain_high = np.empty(len(z_index)), np.empty(len(z_index))
    for plane in range(len(z_index)):
        lit = before[plane] > 0
        gain_low[plane] = (after[plane][lit] / before[plane][lit]).max()
        gain_high[plane] = ((after[plane][lit] + 1) / before[plane][lit]).min()
    gain = model_gain(fit, z_index)
    if not np.all((gain >= gain_low - 1e-6) & (gain < gain_high + 1e-6)):
        raise ValueError(f"The saved {channel} fit does not give the gain that was applied")
    fitted = z_index >= fit.z_fit_start
    residual = np.log(signal[fitted]) - np.log(model_signal(fit, z_index[fitted]))
    total = np.log(signal[fitted]) - np.log(signal[fitted]).mean()
    return {
        "fit": fit,
        "stride": int(stride),
        "z_index": z_index,
        "depth_um": z_index * Z_STEP_UM,
        "signal": signal,
        "gain_low": gain_low,
        "gain_high": gain_high,
        "gain_measured": (gain_low + gain_high) / 2,
        "gain_model": gain,
        "fitted": fitted,
        "r_squared": float(1 - np.sum(residual**2) / np.sum(total**2)),
        "first_boosted_um": float(z_index[gain > 1][0] * Z_STEP_UM),
        "deepest_gain": float(model_gain(fit, np.array([fit.z_len - 1]))[0]),
        "deepest_saved_gain": float(record["deepest_saved_gain"]),
    }
