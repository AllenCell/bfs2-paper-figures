"""Figure palette, and the check that keeps it Cell Reports Methods-legal.

CRM's accessibility rule is narrow and specific: *red and green should not be
used together*. It bans the **pair**, not either colour on its own -- so a red is
perfectly legal in a palette that contains no green, and vice versa. Rather than
banning red globally and losing the one colour that reads as "bad" without a
legend, every palette here is checked by :func:`assert_crm_safe`, and the tests
run that check over each palette the figures actually use.

This directly replaces the palette in the old ``build_full_manuscript_figures.py``,
which paired ``#2A9D55`` green with ``#C83E4D`` red as adjacent series colours.
"""

from __future__ import annotations

import colorsys
from typing import Final

__all__ = [
    "CHANNEL_COLORS",
    "CNR_ZONE_COLORS",
    "CONDITION_COLORS",
    "GRID",
    "INK",
    "MODEL_COLORS",
    "MUTED",
    "POWER_COLORS",
    "STAGE_COLORS",
    "assert_crm_safe",
    "is_green",
    "is_red",
]

# --------------------------------------------------------------------------
# Neutrals
# --------------------------------------------------------------------------

INK: Final = "#17212B"
"""Body text, axis labels, panel letters. Softer than pure black in print."""

MUTED: Final = "#66727F"
"""Secondary annotation, n-counts, reference-line labels."""

GRID: Final = "#D9DEE4"
"""Grid lines, when a grid earns its place at all."""

FAINT: Final = "#EDF0F3"
"""Band shading behind a highlighted region."""


# --------------------------------------------------------------------------
# Categorical: the four Cellpose base checkpoints
# --------------------------------------------------------------------------
# Blue / amber / purple / teal. No green, so a red stays available elsewhere.
# Distinguishable under deuteranopia and protanopia, and in grayscale the
# lightness order is teal < blue < purple < amber.

MODEL_COLORS: Final[dict[str, str]] = {
    "cpsam": "#1F6FB4",
    "cpsam_v2": "#E69F00",
    "cpdino": "#7356A6",
    "cpdino-vitb": "#0E7C7B",
}


# --------------------------------------------------------------------------
# Categorical: imaging / processing condition
# --------------------------------------------------------------------------
# Convention across every figure: preprocessed is solid, raw is dashed. Colour
# carries the model; linestyle carries the condition. These two are for the
# panels where condition is the only variable.

CONDITION_COLORS: Final[dict[str, str]] = {
    "preprocessed": "#1F6FB4",
    "raw": "#C86A22",
}

CONDITION_LINESTYLES: Final[dict[str, str]] = {
    "preprocessed": "-",
    "raw": "--",
}


# --------------------------------------------------------------------------
# Sequential: preprocessing stage
# --------------------------------------------------------------------------
# Ordered, so a single-hue ramp reads as progression rather than as categories.
# Keys match the `stage_label` column in cnr_master.csv plus the raw arm.

STAGE_COLORS: Final[dict[str, str]] = {
    "Raw": "#C7D6E5",
    "Black Ref": "#8AB0D0",
    "+ Attenuation": "#4A87BA",
    "+ Denoising": "#12456E",
}

STAGE_ORDER: Final = ("Raw", "Black Ref", "+ Attenuation", "+ Denoising")


# --------------------------------------------------------------------------
# Sequential: 488 nm laser power
# --------------------------------------------------------------------------
# Keys are the `laser_power_pct` values in cnr_master.csv. Dark = more light.

POWER_COLORS: Final[dict[float, str]] = {
    25.2: "#0D1B2A",
    12.6: "#1B4965",
    6.3: "#5FA8C7",
    3.15: "#A9D6E5",
}

POWER_ORDER: Final = (25.2, 12.6, 6.3, 3.15)


# --------------------------------------------------------------------------
# Micrograph channel LUTs
# --------------------------------------------------------------------------
# Cyan/magenta, not green/magenta and emphatically not green/red: it is the
# standard colourblind-safe two-channel pair and it satisfies the CRM rule
# without argument.

CHANNEL_COLORS: Final[dict[str, str]] = {
    "C0": "#00B7C7",  # 488 nm, CAAX-mGreenLantern membrane
    "C1": "#D63FB0",  # 640 nm, H2B-miRFP670nano3 nuclei
}

CHANNEL_LABELS: Final[dict[str, str]] = {
    "C0": "CAAX (488 nm)",
    "C1": "H2B (640 nm)",
}


# --------------------------------------------------------------------------
# CNR reliability zones
# --------------------------------------------------------------------------
# The old Figure 3 used green / orange / red, which is exactly the pair CRM
# prohibits. Blue / amber / red preserves the intuitive "good to bad" reading
# and contains no green, so the pair rule is satisfied.

CNR_ZONE_COLORS: Final[dict[str, str]] = {
    "reliable": "#1F6FB4",  # CNR >= 5
    "marginal": "#E69F00",  # 3 <= CNR < 5
    "unreliable": "#C0392B",  # CNR < 3
}

CNR_ZONE_THRESHOLDS: Final = {"marginal": 3.0, "reliable": 5.0}


# --------------------------------------------------------------------------
# The rule, as code
# --------------------------------------------------------------------------

_RED_HUES: Final = ((340.0, 360.0), (0.0, 20.0))
_GREEN_HUES: Final = ((80.0, 160.0),)

_MIN_SATURATION: Final = 0.25
_LIGHTNESS_RANGE: Final = (0.15, 0.85)


def _to_hls(hex_color: str) -> tuple[float, float, float]:
    """Return (hue in degrees, lightness, saturation) for a ``#rrggbb`` string."""
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"expected a #rrggbb colour, got {hex_color!r}")
    r, g, b = (int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))
    hue, lightness, saturation = colorsys.rgb_to_hls(r, g, b)
    return hue * 360.0, lightness, saturation


def _in_bands(hue: float, bands: tuple[tuple[float, float], ...]) -> bool:
    return any(low <= hue < high for low, high in bands)


def _is_chromatic(lightness: float, saturation: float) -> bool:
    """Near-black, near-white and near-grey colours carry no hue signal."""
    return saturation >= _MIN_SATURATION and _LIGHTNESS_RANGE[0] <= lightness <= _LIGHTNESS_RANGE[1]


def is_red(hex_color: str) -> bool:
    """True when the colour reads as red rather than orange, pink or brown."""
    hue, lightness, saturation = _to_hls(hex_color)
    return _is_chromatic(lightness, saturation) and _in_bands(hue, _RED_HUES)


def is_green(hex_color: str) -> bool:
    """True when the colour reads as green rather than teal or yellow."""
    hue, lightness, saturation = _to_hls(hex_color)
    return _is_chromatic(lightness, saturation) and _in_bands(hue, _GREEN_HUES)


def assert_crm_safe(palette: dict[str, str] | list[str], name: str = "palette") -> None:
    """Raise if a palette uses red and green together.

    Cell Reports Methods prohibits the pair, not either colour alone, so this
    only fires when both are present among the same set of colours.
    """
    colors = list(palette.values()) if isinstance(palette, dict) else list(palette)
    reds = [c for c in colors if is_red(c)]
    greens = [c for c in colors if is_green(c)]
    if reds and greens:
        raise ValueError(
            f"{name} uses red and green together, which Cell Reports Methods "
            f"prohibits: reds={reds}, greens={greens}. Recolour one side -- "
            f"amber, teal or purple all keep the pair legal."
        )
