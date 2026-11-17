"""Matched native XY and physical 3D views of one label-free/TOM20 acquisition."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Rectangle

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.instance_volume import (
    draw_volume_view,
    render_instance_volume,
    render_intensity_volume,
)
from bfs_figures.settings.panels import figure_panel, save_panel, scale_bar


@figure_panel("Matched label-free XY/3D and TOM20 structure segmentation")
def matched_views(output_path, *, figure_size, name="panel_a"):
    root = DATA_DIR / "platform_examples"
    record_read(root / "tom20_label_free.json")
    record_read(root / "metadata.json")
    info = json.loads((root / "tom20_label_free.json").read_text())
    examples = {e["id"]: e for e in json.loads((root / "metadata.json").read_text())["examples"]}
    if any(
        examples[k]["scene"] != info["scene"] or examples[k]["timepoint"] != info["timepoint"]
        for k in ("tom20_denoised", "megaseg", "nellie")
    ):
        raise ValueError("Label-free and structure views must show the same scene/timepoint")
    fig = plt.figure(figsize=figure_size)

    def axes(x, y, w=51, h=55):
        ax = fig.add_axes((x / 170, (226 - y - h) / 226, w / 170, h / 226))
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax

    for x, title in zip(
        (28, 85, 142), ("Label-free: XY plane", "Label-free: 3D", "TOM20: 3D"), strict=True
    ):
        fig.text(x / 170, 218 / 226, title, ha="center", fontsize=10, fontweight="bold")
    fig.text(
        0.5,
        211 / 226,
        "Same specimen and timepoint; cyan boxes locate the shared detail",
        ha="center",
        fontsize=7,
    )
    for row, entry in enumerate(info["rows"]):
        y = 25 + 64 * row
        ax = axes(2.5, y)
        path = root / entry["plane_asset"]
        record_read(path)
        with np.load(path) as data:
            raw = data["image"]
            low, high = entry["display_limits"]
            ax.imshow(raw, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            if "labels" in data:
                labels = data["labels"]
                rgb = hsv_to_rgb(
                    np.stack(
                        (
                            0.075 + 0.795 * ((labels * 0.618033988749895) % 1),
                            np.full(labels.shape, 0.65),
                            np.full(labels.shape, 0.95),
                        ),
                        axis=-1,
                    )
                )
                ax.imshow(
                    np.dstack((rgb, (labels > 0).astype(float) * 0.5)), interpolation="nearest"
                )
        z0, z1, y0, y1, x0, x1 = info["detail_crop_zyx"]
        crop = info["crop_zyx"]
        assert z0 <= info["z_index"] < z1
        ax.add_patch(
            Rectangle(
                (x0 - crop[4] - 0.5, y0 - crop[2] - 0.5),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="#70DDE0",
                linewidth=0.8,
            )
        )
        scale_bar(ax, 10, entry["xy_um"], label=True, pad_px=25)
        ax.set_title(
            ("Brightfield input", "Predicted nuclei + 50% masks", "Predicted cells + 50% masks")[
                row
            ],
            fontsize=7,
            pad=4,
        )
        mid = axes(59.5, y)
        if row == 0:
            rendered = []
            for channel_entry in info["rows"][1:]:
                vol = dict(channel_entry)
                rendered.append(
                    render_intensity_volume(root / vol["volume_asset"], vol, pixels=800)
                )
            # Co-registered predicted fluorescence, identical physical camera.
            nuc, cell = [v[0][:, :, 0].astype(float) / 255 for v in rendered]
            rgb = np.clip(
                nuc[:, :, None] * np.array([0.1, 0.45, 1.0])
                + cell[:, :, None] * np.array([1.0, 0.55, 0.05]),
                0,
                1,
            )
            rgba = np.concatenate(
                (
                    np.round(rgb * 255).astype(np.uint8),
                    np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8),
                ),
                axis=2,
            )
            view = rgba, rendered[0][1]
        else:
            view = render_instance_volume(
                root / entry["surface_asset"], entry["camera"], pixels=800
            )
        draw_volume_view(mid, view, square=True, scale_location="lower right")
        mid.set_title(
            ("Predicted fluorescence: 3D", "Nuclear instances", "Cell instances")[row],
            fontsize=7,
            pad=4,
        )
        key = ("tom20_denoised", "megaseg", "nellie")[row]
        example = examples[key]
        right = axes(116.5, y)
        right.imshow(np.zeros((55, 51, 3)), aspect="auto")
        for region, bounds in (("overview", (0, 0.40, 1, 0.60)), ("detail", (0.36, 0, 0.64, 0.44))):
            sub = {**example, **example[region]}
            sub["camera"] = dict(sub["camera"], vector_annotations=True)
            if key == "tom20_denoised":
                view = render_intensity_volume(root / sub["asset"], sub, pixels=800)
            else:
                view = render_instance_volume(
                    root / sub["surface_asset"],
                    sub["camera"],
                    pixels=800,
                    semantic_colour="#E69F00" if key == "megaseg" else None,
                )
            inset = right.inset_axes(bounds)
            draw_volume_view(inset, view, scale_location="lower right")
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_visible(region == "detail")
                spine.set_color("#70DDE0")
                spine.set_linewidth(0.6)
        right.text(0.04, 0.18, "3D\ndetail", transform=right.transAxes, color="#70DDE0", fontsize=7)
        right.set_title(
            (
                "Denoised TOM20",
                "MegaSeg semantic\nmitochondria masks",
                "Nellie instance\nmitochondria masks",
            )[row],
            fontsize=7,
            pad=4,
        )
    fig.text(
        0.5,
        12 / 226,
        "Blue: predicted nuclei; gold: predicted cell fluorescence (3D).",
        ha="center",
        fontsize=7,
    )
    fig.text(
        0.5,
        6 / 226,
        "XY: z = 13.5 µm. Instance masks: cpdino, CP = 0; colours identify labels.",
        ha="center",
        fontsize=7,
    )
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
