"""Matched Nikon XY/3D outputs and complete current lattice lineages for Figure 1C."""

import gzip
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb, to_rgba
from matplotlib.patches import Patch
from skimage.segmentation import find_boundaries

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.library.provenance import record_read
from bfs_figures.library.visualize.instance_volume import (
    draw_volume_view,
    render_instance_volume,
    render_intensity_volume,
)
from bfs_figures.settings.panels import figure_panel, save_panel, scale_bar

PHASE_COLORS = {
    "interphase": "#A9BACB",
    "prophase": "#4E9ED5",
    "prometaphase": "#E69F00",
    "metaphase": "#CC79A7",
    "anaphase": "#009E73",
    "telophase": "#D55E00",
    "apoptotic": "#F0E442",
}
PHASE_ORDER = tuple(PHASE_COLORS)


def load_npz(path):
    record_read(path)
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def load_json(path):
    record_read(path)
    return json.loads(path.read_text())


def label_rgb(labels):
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
    rgb[labels == 0] = 0
    return rgb


def descendants(children, root):
    """All members of the highlighted family, including later divisions."""
    result, active = set(), [root]
    while active:
        node = active.pop()
        if node in result:
            raise ValueError("Repeated child or cycle in lineage")
        result.add(node)
        active.extend(children[node])
    return result


@figure_panel("Fluorescence XY/3D, Nikon phenotype predictions and complete lineages")
def platform_outputs(output_path, *, figure_size, name="panel_c", **_):
    root = DATA_DIR / "platform_examples"
    info = load_json(root / "nikon_platform.json")
    plane = load_npz(root / "nikon_platform_xy.npz")
    layers = info["layers"]
    class_info = load_json(root / "nikon_classifier.json")
    class_plane = load_npz(root / "nikon_classifier_xy.npz")
    class_layers = class_info["layers"]
    predictions = read_csv("platform_examples/nikon_classifier_phenotypes.csv")
    class_colours = {
        int(r.object_id): PHASE_COLORS[r.predicted_class] for r in predictions.itertuples()
    }
    fig = plt.figure(figsize=figure_size)
    for x, title in zip(
        (0.165, 0.5, 0.835), ("Fluorescence", "Classification", "Tracking"), strict=True
    ):
        fig.text(x, 0.985, title, ha="center", va="top", fontweight="bold", fontsize=8)

    def axis(x, y, w=0.145, h=0.26):
        ax = fig.add_axes((x, y, w, h))
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax

    def gray(key):
        a = plane[key].astype(float)
        lo, hi = layers[key]["display_limits"]
        return np.clip((a - lo) / max(hi - lo, 1), 0, 1)

    volume = {}
    for key in ("h2b", "caax"):
        layer = layers[key]
        volume[key] = render_intensity_volume(root / layer["asset"], layer, pixels=800)
    rgb = volume["h2b"][0].copy()
    h, c = volume["h2b"][0][:, :, 0], volume["caax"][0][:, :, 0]
    rgb[:, :, :3] = np.stack((h, c, np.maximum(h, c)), axis=-1)
    volume["combined"] = (rgb, volume["h2b"][1])
    h, c = gray("h2b"), gray("caax")
    xyinput = np.stack((h, c, np.clip(h + c, 0, 1)), axis=-1)
    for row, key in enumerate(("combined", "nuclei", "cells")):
        y = 0.66 - 0.31 * row
        fig.text(
            0.165,
            y + 0.268,
            ("H2B + CAAX", "Nuclear instances", "Cell instances")[row],
            ha="center",
            fontsize=7,
        )
        left, right = axis(0.012, y), axis(0.172, y)
        left.imshow(xyinput if row == 0 else label_rgb(plane[key]), interpolation="nearest")
        scale_bar(left, 20, info["spacing_zyx_um"][2], pad_px=30)
        if row:
            volume[key] = render_instance_volume(
                root / layers[key]["surface_asset"], layers[key]["camera"], pixels=800
            )
        draw_volume_view(right, volume[key], square=True)
        for ax, label in ((left, "XY"), (right, "3D")):
            ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", fontsize=7, color="white")
    labels = class_plane["nuclei"]
    lo, hi = class_layers["h2b"]["display_limits"]
    class_gray = np.clip((class_plane["h2b"].astype(float) - lo) / (hi - lo), 0, 1)
    class_volume = render_intensity_volume(
        root / class_layers["h2b"]["asset"], class_layers["h2b"], pixels=800
    )
    lut = np.zeros((max(int(labels.max()), max(class_colours)) + 1, 4))
    for i, color in class_colours.items():
        lut[i] = to_rgba(color)
    for row in (0, 1):
        y = 0.66 - 0.31 * row
        fig.text(
            0.5,
            y + 0.268,
            ("Restored H2B", "Nikon mitotic classifier")[row],
            ha="center",
            fontsize=7,
        )
        left, right = axis(0.347, y), axis(0.507, y)
        left.imshow(class_gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if row:
            left.imshow(lut[labels], interpolation="nearest")
        scale_bar(left, 20, info["spacing_zyx_um"][2], pad_px=30)
        view = (
            class_volume
            if row == 0
            else render_instance_volume(
                root / class_layers["nuclei"]["surface_asset"],
                class_layers["nuclei"]["camera"],
                pixels=800,
                label_colours=class_colours,
            )
        )
        draw_volume_view(right, view, square=True)
        for ax, label in ((left, "XY"), (right, "3D")):
            ax.text(0.04, 0.95, label, transform=ax.transAxes, va="top", fontsize=7, color="white")
    key = fig.add_axes((0.34, 0.035, 0.32, 0.25))
    key.axis("off")
    key.legend(
        handles=[
            Patch(facecolor=PHASE_COLORS[p], label=p.capitalize())
            for p in PHASE_ORDER
            if p != "uncertain"
        ],
        loc="upper center",
        ncols=2,
        frameon=False,
        fontsize=7,
        handlelength=0.8,
        columnspacing=0.6,
    )
    key.text(0.5, 0.03, "S8, z = 38 µm; predicted classes", ha="center", fontsize=7)
    base = DATA_DIR / "lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22"
    path = base / "candidate_tracking_data.json.gz"
    record_read(path)
    with gzip.open(path, "rt") as f:
        tracks = json.load(f)["tracks"]
    excluded = read_csv(
        "lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22/exclusion_transfer.csv"
    ).query("applied == True")
    remove = set(zip(excluded.candidate_track_id, excluded.timepoint, strict=True))
    tracks = {
        int(k): [o for o in obs if (int(k), o["timepoint"]) not in remove]
        for k, obs in tracks.items()
    }
    tracks = {k: obs for k, obs in tracks.items() if obs}
    children = {k: [] for k in tracks}
    parents = {}
    for k, obs in tracks.items():
        parent = next((o.get("parent_id") for o in obs if o.get("parent_id") is not None), None)
        if parent in tracks and parent != k:
            parents[k] = parent
            children[parent].append(k)
    xs = {}
    counter = [0]

    def place(k, ancestors):
        if k in ancestors:
            raise ValueError("Cycle in displayed lineage")
        c = sorted(children[k])
        if c:
            xs[k] = float(np.mean([place(v, ancestors | {k}) for v in c]))
        else:
            xs[k] = counter[0]
            counter[0] += 1
        return xs[k]

    for k in sorted(set(tracks) - set(parents)):
        place(k, set())
    assert len(xs) == len(tracks)
    division = load_json(root / "platform_division.json")
    chosen = {division["parent"], *division["children"]}
    family = descendants(children, division["parent"])
    ax = fig.add_axes((0.725, 0.69, 0.26, 0.23))
    for k, obs in sorted(tracks.items(), key=lambda kv: kv[0] in family):
        start, stop = min(o["timepoint"] for o in obs), max(o["timepoint"] for o in obs)
        color = "#D47E35" if k in family else "#ABB5C0"
        ax.plot([xs[k]] * 2, [start, stop], color=color, lw=1.1 if k in family else 0.35)
        if k in parents:
            p = parents[k]
            end = max(o["timepoint"] for o in tracks[p])
            ax.plot([xs[p], xs[k]], [end, start], color=color, lw=1.1 if k in family else 0.35)
    ax.set(
        title="Selected lineage neighborhood",
        ylabel="Frame",
        xticks=[],
        ylim=(299, 100),
        yticks=[100, 200, 299],
    )
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    bounds = [min(xs[k] for k in family) - 1, max(xs[k] for k in family) + 1]
    # Keep complete time histories, but expand the chosen family horizontally.
    # Horizontal position is a layout coordinate, not a measured quantity.
    ax.set_xlim(bounds[0] - 5, bounds[1] + 5)
    ax.axvspan(*bounds, facecolor="#D47E35", alpha=0.15, edgecolor="none", zorder=0)
    fig.text(0.84, 0.642, "Orange: selected lineage", ha="center", fontsize=7)
    # Event-scale view: the same unaltered IDs and frames as the image crops.
    ax = fig.add_axes((0.745, 0.388, 0.22, 0.195))
    parent, daughters = division["parent"], division["children"]
    start = min(o["timepoint"] for o in tracks[parent])
    end = max(o["timepoint"] for o in tracks[parent])
    finish = end + 8
    positions = {parent: 0.5, daughters[0]: 0, daughters[1]: 1}
    for k in chosen:
        first = min(o["timepoint"] for o in tracks[k])
        last = min(finish, max(o["timepoint"] for o in tracks[k]))
        x = positions[k]
        ax.plot([x, x], [first, last], color="#D47E35", lw=1.8)
        if k != parent:
            ax.plot([0.5, x], [end, first], color="#D47E35", lw=1.8)
        ax.text(
            x + (0.12 if k == parent else 0),
            first + 1.0,
            str(k),
            ha="left" if k == parent else "center",
            va="top",
            fontsize=7,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
        )
    ax.scatter([0.5, 0, 1], [end, end + 1, end + 1], color="#D47E35", s=14, zorder=4)
    ax.set(
        title=f"Division detail: parent {parent}",
        ylabel="Frame",
        xticks=[],
        xlim=(-0.35, 1.35),
        ylim=(finish, start - 1),
        yticks=[100, 105, 110],
    )
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.text(0.84, 0.335, "Matched parent / daughter images", ha="center", fontsize=7)
    data = load_npz(root / "platform_division.npz")
    low, high = np.percentile(
        np.concatenate([data[f"image_{i}"].ravel() for i in range(3)]), (1, 99.5)
    )
    for i, entry in enumerate(division["rows"]):
        ax = axis(0.69 + i * 0.102, 0.13, 0.096, 0.18)
        image = data[f"image_{i}"]
        mask = data[f"labels_{i}"] == entry["track_id"]
        gray_image = np.clip((image.astype(float) - low) / (high - low), 0, 1)
        rgb = np.repeat(gray_image[..., None], 3, -1)
        rgb[find_boundaries(mask, mode="inner")] = (1, 0.8, 0)
        ax.imshow(rgb, interpolation="nearest")
        scale_bar(ax, 5, division["xy_um"], pad_px=25)
        ax.set_title(
            f"ID {entry['track_id']}\nT{entry['timepoint']}",
            fontsize=7,
            pad=3,
        )
    fig.text(0.84, 0.075, "Native planes; yellow: tracked masks", ha="center", fontsize=7)
    path = save_panel(fig, output_path, name)
    plt.close(fig)
    return path
