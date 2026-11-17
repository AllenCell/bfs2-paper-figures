"""Scored object-level examples for the Figure 4 miss and volume plots."""

from __future__ import annotations

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.native_contours import draw_overlay
from bfs_figures.library.visualize.nuclear_orthogonal import GUIDE, extent
from bfs_figures.settings import figures as spec
from bfs_figures.settings.panels import save_panel

# The final plotted low-CAAX depth bin of Figure 4E/F (at least 30 detected references).
CELL_BIN_UM = (120, 130)


def select_cell_examples(objects):
    """(stack, reference label) of the two cell examples, by rule, from the Figure 4 object table.

    Both use CPSAM's retained low-irradiance CAAX references in the final plotted depth bin.
    cell_excess: the restored-input detection whose volume ratio is nearest the bin median.
    cell_miss: the highest-IoU restored-input miss that a raw prediction also overlaps, so the
    example shows both contours; the highest-IoU restored miss when no miss overlaps one.
    Applied to the originally published table, the rules return the original 1132 and 899.
    """
    lo, hi = CELL_BIN_UM
    rows = objects[
        objects.figure.eq(3)
        & objects.power.eq("low")
        & objects.model.eq("cpsam")
        & objects.retained
        & objects.z_um.ge(lo)
        & objects.z_um.lt(hi)
    ]
    detected = rows[rows.input.eq("restored") & rows.detected_at_05]
    gap = (detected.relative_volume_pct - detected.relative_volume_pct.median()).abs()
    excess = detected.loc[gap.idxmin()]
    iou = rows.pivot_table(index=["stack", "gt_label"], columns="input", values="best_iou")
    missed = iou[iou.restored < 0.5]
    overlapping = missed[missed.raw > 0]
    miss = (overlapping if len(overlapping) else missed).restored.idxmax()
    return {
        "cell_excess": (excess["stack"], int(excess.gt_label)),
        "cell_miss": (miss[0], int(miss[1])),
    }


def load_cases():
    root = DATA_DIR / "figure4_object_examples"
    p = root / "metadata.json"
    record_read(p)
    m = json.loads(p.read_text())
    result = {}
    table = DATA_DIR / "figure4_ablation_2026-09-23/reference_object_scores.csv.gz"
    assert hashlib.sha256(table.read_bytes()).hexdigest() == m["object_table_sha256"]
    record_read(table)
    for info in m["cases"]:
        p = root / info["asset"]
        record_read(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["asset_sha256"]
        with np.load(p, allow_pickle=False) as a:
            arrays = dict(a)
        result[info["key"]] = (arrays, info)
    return result


def panel(out, arrays, info, *, compact=False):
    width, height = (84, 38) if compact else (250, 53)
    fig = plt.figure(figsize=(spec.mm_to_in(width), spec.mm_to_in(height)))
    title = info["title"]
    if compact:
        title = (
            "Nuclei: miss → recovery (E/F)"
            if info["key"] == "nuclear_recovery"
            else "Cell volume excess (F)"
        )
    fig.text(
        0.5, 0.99, title, ha="center", va="top", fontsize=spec.FONTSIZE_TITLE, fontweight="bold"
    )
    dz, dy, dx = info["spacing_zyx_um"]
    z, y, x = info["center_zyx"]
    z0, z1, y0, y1, x0, x1 = info["crop_zyx"]
    stride = width / 2
    for j, stage in enumerate(["raw", "restored"]):
        m = info["metrics"][stage]
        ratio = f"volume {m['ratio_pct']:.1f}%" if m["ratio_pct"] is not None else "miss: IoU < 0.5"
        fig.text(
            (j + 0.5) / 2,
            1 - 7 / height,
            f"{stage.title()} · IoU {m['best_iou']:.2f}",
            ha="center",
            va="center",
            fontsize=spec.FONTSIZE_MIN,
        )
        fig.text(
            (j + 0.5) / 2,
            1 - 11 / height,
            ratio,
            ha="center",
            va="center",
            fontsize=spec.FONTSIZE_MIN,
        )
        for k, view in enumerate(["xy", "xz", "yz"]):
            if compact:
                size = 18 if k == 0 else 10
                ox = j * stride + [1, 21, 32][k]
                oy = 18 if k == 0 else 20
            else:
                size = 33 if k == 0 else 29
                ox = j * stride + [8, 47, 82][k]
                oy = 18
            ax = fig.add_axes(
                [ox / width, (height - oy - size) / height, size / width, size / height]
            )
            ex = (
                extent(x0, x1, y0, y1, dx, dy)
                if view == "xy"
                else (
                    extent(x0, x1, z0, z1, dx, dz)
                    if view == "xz"
                    else extent(y0, y1, z0, z1, dy, dz)
                )
            )
            draw_overlay(
                ax,
                arrays[f"{stage}_image_{view}"],
                arrays[f"{stage}_ref_{view}"],
                arrays[f"{stage}_pred_{view}"],
                info["limits"][stage],
                ex,
            )
            ax.set_axis_off()
            ax.set_title(view.upper(), fontsize=spec.FONTSIZE_MIN, pad=0.4)
            # Coordinate marker for the scored reference object, consistent across views.
            cx = x * dx if view != "yz" else y * dy
            cy = y * dy if view == "xy" else z * dz
            ax.plot(cx, cy, marker="+", color=GUIDE, ms=3, mew=0.55)
            right, bottom = ex[1], ex[2]
            w = ex[1] - ex[0]
            h = ex[2] - ex[3]
            bx = right - 0.08 * w
            by = bottom - 0.08 * h
            ax.plot([bx - 5, bx], [by, by], color="white", lw=0.7)
    p = save_panel(fig, out, info["key"] + ("_compact" if compact else ""))
    plt.close(fig)
    return p
