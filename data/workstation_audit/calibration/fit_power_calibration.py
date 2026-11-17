r"""Turn the ArgoPower export into the irradiances the figure is labelled with.

The guidelines manuscript's whole argument is that a percent setting is not a
reportable quantity, so every power on the figure has to trace back to a meter
reading. This is that trace, end to end and in one file:

    Nikon1_ArgoPower_SLPM115_20250923.csv   the instrument's own export
        -> through-origin linear fit, 0-50 % (the linear regime)
        -> P(setting) in mW
        -> E = P / A in mW/cm^2, the unit of the manuscript's section 1.1

Run it to regenerate every number in `POWER_MW` in ../make_figure.py:

    python fit_power_calibration.py

Standard library plus nothing. The values it prints are pasted into `POWER_MW`
as literals rather than imported, so `make_figure.py` keeps its "numpy, pandas
and matplotlib only" dependency; running this after any edit is what keeps the
two in step.

Provenance and its limits
-------------------------
* The export is a single ramp of the Nikon1 (AICS) spinning-disk illuminator
  measured with an Argolight SLPM-115 power meter at the sample plane on
  2025-09-23, 0 to 100 % in steps of 10 for 405 / 488 / 561 / 640 nm.
* The meter's own per-reading uncertainty is 10 % of the reading (the `_error`
  columns are exactly that), and it dominates: the fit standard error below is
  under 1 %. Quote the 10 % when the absolute irradiance matters; the RATIOS
  between settings on one line are far better determined than that, because
  they come from one calibration on one instrument in one sitting.
* Readings above 50 % roll off (100 % of 488 nm is 8.62 mW where the fit
  predicts 8.98), so the fit window stops at 50 %. Every setting the figure
  uses is inside it.
* ILLUMINATED_AREA_MM2 is the illuminated field, a separate quantity that this
  export does not measure -- see the note on it below.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

EXPORT = Path(__file__).with_name("Nikon1_ArgoPower_SLPM115_20250923.csv")

INPUT_UNIT_MW = 1e-3
"""ArgoPower exports microwatts; the manuscript works in milliwatts."""

FIT_MAX_PCT = 50.0
"""Upper edge of the linear regime. Above it the illuminator rolls off."""

MEASUREMENT_RELATIVE_ERROR = 0.10
"""The meter's stated per-reading uncertainty, and the dominant term."""

ILLUMINATED_AREA_MM2 = 0.2025
"""Illuminated field at the sample plane, 450 x 450 um.

Confirmed by DT on 2026-09-09 for these 40x acquisitions. It is not measured by
this export, which measures P alone -- so the two 640 nm irradiances the BFS
poster quotes agree on it because both were divided by it, which is arithmetic
rather than a second check. E = P / A, and the same A applies to every row.
"""

# Settings the figure and the manuscript text name, per laser line.
REPORTED: dict[str, tuple[float, ...]] = {
    "488": (3.15, 6.3, 12.6, 25.0, 25.2),
    "640": (5.0, 40.0, 40.6),
}


def read_export(path: Path) -> dict[str, list[tuple[float, float]]]:
    """`{wavelength: [(setting %, power mW), ...]}` from the result-table block."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    head = next(
        (i for i, ln in enumerate(lines) if "power_instruction" in [t.strip() for t in ln.split(";")]),
        None,
    )
    if head is None:
        raise SystemExit(f"{path.name}: no result-table header (no 'power_instruction' column)")
    cols = {name.strip(): i for i, name in enumerate(lines[head].split(";"))}
    wavelengths = {m.group(1): i for name, i in cols.items() if (m := re.fullmatch(r"(\d+)_power", name))}

    data: dict[str, list[tuple[float, float]]] = {nm: [] for nm in wavelengths}
    for ln in lines[head + 1 :]:
        parts = ln.split(";")
        try:
            setting = float(parts[cols["power_instruction"]])
        except (IndexError, ValueError):
            break  # the next block ('time;...') ends the table
        for nm, col in wavelengths.items():
            data[nm].append((setting, float(parts[col]) * INPUT_UNIT_MW))
    return data


def fit_through_origin(points: list[tuple[float, float]]) -> tuple[float, float, float, int]:
    """`(slope mW/%, standard error, R^2, n)` for P = m * setting.

    Through the origin because 0 % is 0 mW physically; a free intercept on six
    points fits the meter's own noise and invents a nonzero power at zero.
    """
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    n = len(points)
    if n < 3:
        raise SystemExit(f"need at least 3 points inside 0-{FIT_MAX_PCT:g} %, got {n}")
    sxx = sum(x * x for x in xs)
    slope = sum(x * y for x, y in points) / sxx
    residuals = [y - slope * x for x, y in points]
    se = math.sqrt(sum(r * r for r in residuals) / (n - 1) / sxx)
    mean_y = sum(ys) / n
    r2 = 1 - sum(r * r for r in residuals) / sum((y - mean_y) ** 2 for y in ys)
    return slope, se, r2, n


def main() -> None:
    """Print the fit for every line and the irradiance at every reported setting."""
    export = read_export(EXPORT)
    print(f"{EXPORT.name}\n  area A = {ILLUMINATED_AREA_MM2} mm^2 (450 x 450 um illuminated field)\n")

    for nm, settings in REPORTED.items():
        if nm not in export:
            raise SystemExit(f"{EXPORT.name} has no {nm} nm column")
        window = [p for p in export[nm] if p[0] <= FIT_MAX_PCT]
        slope, se, r2, n = fit_through_origin(window)
        print(
            f"{nm} nm:  P = ({slope:.4f} +/- {se:.4f}) * setting mW   R^2 = {r2:.4f}   n = {n} over 0-{FIT_MAX_PCT:g} %"
        )
        print("  setting      P (mW)        E (mW/mm^2)      E (mW/cm^2)")
        for setting in settings:
            power = slope * setting
            # The fit error and the meter's 10 % are independent; the meter wins
            # by more than an order of magnitude, so quote it rather than a sum.
            irradiance = power / ILLUMINATED_AREA_MM2
            print(
                f"  {setting:6.2f} %   {power:7.4f} +/- {se * setting:.4f}"
                f"   {irradiance:8.3f}      {irradiance * 100:9.1f}"
                f"   (+/- {MEASUREMENT_RELATIVE_ERROR:.0%} meter)"
            )
        print()


if __name__ == "__main__":
    main()
