"""Panels for the depth-attenuation supplement: one measured scene, then every saved fit."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from bfs_figures.library.attenuation_fits import CHANNELS, PROJECTS, Z_STEP_UM, model_signal
from bfs_figures.settings.colors import (
    CHANNEL_LABELS,
    GRID,
    INK,
    MUTED,
    assert_crm_safe,
)
from bfs_figures.settings.panels import figure_panel, save_panel

IRRADIANCE_COLORS = {"high": "#1F6FB4", "low": "#C86A22"}
"""Blue and orange: no red-green pair, and separable under colour-vision deficiency."""

IRRADIANCE_LABELS = {"high": "High irradiance", "low": "Low irradiance"}
CHANNEL_NAMES = {
    channel: CHANNEL_LABELS[channel].replace(" (", ", ").rstrip(")") for channel in CHANNELS
}
SIGNAL_TICKS = {"C1": (20, 30, 40, 60), "C0": (50, 100, 200, 400)}
SIGNAL_LIMITS = {"C1": (18, 72), "C0": (38, 640)}
GAIN_TICKS = {"C1": (1.0, 1.25, 1.5, 1.75), "C0": (1, 2, 3, 4)}
GAIN_LIMITS = {"C1": (0.93, 1.82), "C0": (0.7, 4.3)}
GAIN_MARKER_STEP = 4
"""Released planes between gain markers; the legend states the resulting 4 µm spacing."""

assert_crm_safe(IRRADIANCE_COLORS, "irradiance colours")


def _plain_log_axis(axis, ticks) -> None:
    """Major ticks at stated values with plain numerals; nothing at the minor ticks."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())


@figure_panel("Measured signal, saved fit and gain against depth in one scene")
def example_panel(output_path, profile, *, channel, figure_size, name):
    """Signal statistic with its saved fit above, and the gain that results below."""
    fit = profile["fit"]
    colour = IRRADIANCE_COLORS[fit.project]
    depth = profile["depth_um"]
    fitted_depth = np.linspace(fit.z_fit_start, fit.z_len - 1, 200)
    fig = plt.figure(figsize=figure_size)
    signal_ax = fig.add_axes((0.17, 0.44, 0.79, 0.40))
    gain_ax = fig.add_axes((0.17, 0.12, 0.79, 0.23), sharex=signal_ax)
    fig.text(
        0.17,
        0.955,
        f"{CHANNEL_NAMES[channel]}: one low-irradiance scene",
        weight="bold",
        color=INK,
        va="center",
    )
    measured = dict(ls="none", marker="o", ms=2.6, mfc="white", mec=MUTED, mew=0.6)
    signal_ax.plot(depth, profile["signal"], **measured)
    signal_ax.plot(fitted_depth * Z_STEP_UM, model_signal(fit, fitted_depth), color=colour, lw=1.3)
    signal_ax.axhline(fit.target_value, color=INK, lw=0.6, ls=(0, (4, 2)))
    signal_ax.axvline(fit.z_fit_start * Z_STEP_UM, color=INK, lw=0.6, ls=":")
    signal_ax.set_yscale("log")
    _plain_log_axis(signal_ax.yaxis, SIGNAL_TICKS[channel])
    signal_ax.set_ylim(*SIGNAL_LIMITS[channel])
    signal_ax.set_ylabel("Signal (counts, log scale)")
    signal_ax.tick_params(labelbottom=False)
    signal_ax.text(
        0.985,
        0.95,
        f"Half-depth {fit.half_depth_um:.1f} µm\nR² {profile['r_squared']:.2f}",
        transform=signal_ax.transAxes,
        ha="right",
        va="top",
        color=INK,
        linespacing=1.35,
    )
    signal_ax.legend(
        handles=[
            Line2D([], [], label="Measured", **measured),
            Line2D([], [], color=colour, lw=1.3, label="Saved fit"),
            Line2D([], [], color=INK, lw=0.6, ls=(0, (4, 2)), label="Target"),
            Line2D([], [], color=INK, lw=0.6, ls=":", label="Fit start"),
        ],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=4,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.5,
    )
    # The implied gain passes through every recovered value, so drawing all of them
    # would hide the line: every GAIN_MARKER_STEP-th released plane is marked.
    gain_ax.plot(depth, profile["gain_model"], color=colour, lw=1.3)
    shown = slice(None, None, GAIN_MARKER_STEP)
    gain_ax.plot(depth[shown], profile["gain_measured"][shown], **measured)
    gain_ax.set_ylim(*GAIN_LIMITS[channel])
    gain_ax.set_yticks(GAIN_TICKS[channel])
    gain_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    gain_ax.set_ylabel("Gain (fold)")
    gain_ax.set_xlabel("Depth in stack (µm)")
    gain_ax.set_xlim(-3, 114)
    gain_ax.set_xticks(range(0, 101, 25))
    for ax in (signal_ax, gain_ax):
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Fitted exponential decay of every scene, by channel and irradiance")
def decay_panel(output_path, fits, *, figure_size, name):
    """Each saved fit relative to its first fitted plane, over the planes it covers."""
    fig, axes = plt.subplots(1, 2, figsize=figure_size, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.17, top=0.80, wspace=0.10)
    for ax, channel in zip(axes, CHANNELS, strict=True):
        for project in PROJECTS:
            rows = fits[(fits.project == project) & (fits.channel == channel)]
            for fit in rows.itertuples():
                planes = np.array([0.0, fit.z_len - 1 - fit.z_fit_start])
                ax.plot(
                    planes * Z_STEP_UM,
                    np.exp(fit.z_exp_b * planes),
                    color=IRRADIANCE_COLORS[project],
                    lw=0.5,
                    alpha=0.75,
                )
        ax.axhline(0.5, color=INK, lw=0.6, ls=":")
        ax.set_title(CHANNEL_NAMES[channel])
        ax.set_xlim(0, 135)
        ax.set_xticks(range(0, 126, 25))
        ax.set_xlabel("Depth below fit start (µm)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yscale("log")
    _plain_log_axis(axes[0].yaxis, (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1))
    axes[0].set_ylim(0.009, 1.15)
    axes[0].set_ylabel("Fitted signal relative to fit start (log scale)")
    fig.legend(
        handles=[
            Line2D([], [], color=IRRADIANCE_COLORS[p], lw=1.3, label=IRRADIANCE_LABELS[p])
            for p in PROJECTS
        ],
        loc="upper left",
        bbox_to_anchor=(0.12, 1.0),
        ncol=2,
        frameon=False,
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path


@figure_panel("Fitted half-depth of every scene, by channel and irradiance")
def half_depth_panel(output_path, fits, *, figure_size, name):
    """One point per saved fit, with the median of each group drawn and written."""
    fig, ax = plt.subplots(figsize=figure_size)
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.23, top=0.92)
    rng = np.random.default_rng(13)
    position = 0.0
    centres = {}
    for channel in CHANNELS:
        for project in PROJECTS:
            values = fits[(fits.project == project) & (fits.channel == channel)].half_depth_um
            values = np.sort(values.to_numpy())
            ax.plot(
                position + rng.uniform(-0.2, 0.2, len(values)),
                values,
                ls="none",
                marker="o",
                ms=2.8,
                mfc=IRRADIANCE_COLORS[project],
                mec="white",
                mew=0.5,
                alpha=0.9,
            )
            median = float(np.median(values))
            ax.plot([position - 0.33, position + 0.33], [median, median], color=INK, lw=1.2)
            ax.text(position, values.max() + 4, f"{median:.1f}", ha="center", color=INK)
            centres[(channel, project)] = position
            position += 1
        position += 0.5
    ax.set_xticks(list(centres.values()))
    ax.set_xticklabels([IRRADIANCE_LABELS[p].split()[0] for _, p in centres])
    for channel in CHANNELS:
        middle = np.mean([centres[(channel, project)] for project in PROJECTS])
        ax.text(
            middle,
            -0.19,
            CHANNEL_NAMES[channel],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            color=INK,
        )
    ax.set_xlim(-0.6, position - 0.9)
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Fitted half-depth (µm)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
