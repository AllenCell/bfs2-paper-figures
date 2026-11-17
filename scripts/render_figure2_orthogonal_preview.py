"""Render enlarged Figure 2 E/F previews with native XZ/YZ detail insets.

Whole-colony XY fields and the existing model overlays remain unchanged. Insets
use the same native image/mask volumes and coordinates for raw/restored inputs.
No projection, inference, mask editing or rescoring is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import ndimage

from bfs_figures.library.data_locations import readable
from bfs_figures.library.visualize.nuclear_orthogonal import extent, overlay

GUIDE = "#24c9ed"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(path):
    value = str(path).replace("\\", "/")
    if len(value) > 1 and value[1] == ":":
        return Path("/mnt/" + value[0].lower() + value[2:])
    return Path(value)


def window(center, half, length):
    size = min(2 * half + 1, length)
    start = max(0, min(center - half, length - size))
    return start, start + size


def select_sections(root, rid, shape, spacing):
    case = root / "analysis/cases" / rid / "cpdino/restored/nuclei"
    with np.load(case / "planes.npz") as cache:
        masks = cache["prediction"][[1, 4]]
    return select_sections_from_planes(masks, rid, shape, spacing)


def select_sections_from_planes(masks, rid, shape, spacing):
    """The section rule on the restored cpdino reference's planes z=50 and z=170."""
    specs = []
    for plane, z in zip(masks, [50, 170], strict=True):
        if rid == "F2-L-S21" and z == 50:
            y, x = 180, 430
            reason = "User-circled junction, identical to the preceding 3D diagnostic"
        else:
            ids, areas = np.unique(plane, return_counts=True)
            ids = ids[(ids > 0) & (areas >= 80)]
            centers = ndimage.center_of_mass(plane > 0, labels=plane, index=ids)
            centers = np.asarray(centers)
            target = np.array([shape[1] * 0.25, shape[2] * 0.47])
            y, x = np.rint(centers[np.argmin(((centers - target) ** 2).sum(axis=1))]).astype(int)
            reason = (
                "Centroid of the restored cpdino XY label nearest the fixed upper-central "
                "field location (25% height, 47% width), among labels with >=80 plane pixels; "
                "chosen by position without using CPSAM agreement"
            )
        z0, z1 = window(z, round(25 / spacing[0]), shape[0])
        y0, y1 = window(int(y), round(25 / spacing[1]), shape[1])
        x0, x1 = window(int(x), round(25 / spacing[2]), shape[2])
        specs.append(
            dict(
                z=z,
                y=int(y),
                x=int(x),
                crop_zyx=[z0, z1, y0, y1, x0, x1],
                selection=reason,
            )
        )
    return specs


def read_sections(path, specs, shape):
    """Read each TIFF plane once and extract native sections without resampling."""
    result = [dict(xy=None, xz=[], yz=[]) for _ in specs]
    with tifffile.TiffFile(readable(path)) as tif:
        assert len(tif.pages) == shape[0]
        for z, page in enumerate(tif.pages):
            if not any(s["crop_zyx"][0] <= z < s["crop_zyx"][1] for s in specs):
                continue
            plane = page.asarray()
            assert plane.shape == tuple(shape[1:])
            for s, views in zip(specs, result, strict=True):
                z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
                if z == s["z"]:
                    views["xy"] = plane.copy()
                if z0 <= z < z1:
                    views["xz"].append(plane[s["y"], x0:x1].copy())
                    views["yz"].append(plane[y0:y1, s["x"]].copy())
    for spec, views in zip(specs, result, strict=True):
        assert views["xy"] is not None
        for name in ["xz", "yz"]:
            views[name] = np.stack(views[name])
        z0, _, y0, y1, x0, x1 = spec["crop_zyx"]
        assert np.array_equal(views["xz"][spec["z"] - z0], views["xy"][spec["y"], x0:x1])
        assert np.array_equal(views["yz"][spec["z"] - z0], views["xy"][y0:y1, spec["x"]])
        assert np.array_equal(views["xz"][:, spec["x"] - x0], views["yz"][:, spec["y"] - y0])
    return result


def bar(ax, ext, length=20):
    left, right, bottom, top = ext
    x = right - 0.05 * (right - left)
    y = bottom - 0.055 * (bottom - top)
    ax.plot([x - length, x], [y, y], color="white", lw=2.4, solid_capstyle="butt")
    ax.text(
        x - length / 2,
        y - (bottom - top) * 0.02,
        f"{length} µm",
        color="white",
        ha="center",
        va="bottom",
        fontsize=8,
    )


def load_panel_data(root, record):
    rid = record["id"]
    letter = "E" if record["power"] == "high" else "F"
    shape, spacing = record["shape_zyx"], record["spacing_zyx_um"]
    specs = select_sections(root, rid, shape, spacing)
    sources, views = {}, {}
    for condition, layer in [("raw", "raw_image"), ("restored", "h2b_denoised")]:
        path = local(record["layers"][layer]["path"])
        sources[condition] = dict(path=str(path), sha256=digest(path))
        views[condition] = read_sections(path, specs, shape)
    for name, model, condition in [
        ("comparison", "cpdino", "restored"),
        ("raw_pred", "cpsam", "raw"),
        ("restored_pred", "cpsam", "restored"),
    ]:
        case = root / "analysis/cases" / rid / model / condition / "nuclei"
        receipt = json.loads((case / "complete.json").read_text())
        path = Path(receipt["prediction_path"])
        assert digest(path) == receipt["prediction_sha256"]
        assert receipt["protocol"]["harmonization"] == "none; nucleus-only benchmark"
        views[name] = read_sections(path, specs, shape)
        with np.load(case / "planes.npz") as cache:
            for k, i in enumerate([1, 4]):
                assert np.array_equal(views[name][k]["xy"], cache["prediction"][i])
        sources[name] = dict(
            path=str(path),
            sha256=receipt["prediction_sha256"],
            scoring_receipt=str(case / "complete.json"),
            model=model,
            input=condition,
            nuclear_cellprob=0,
        )
    reference_cache = root / "analysis/reference" / rid / "planes.npz"
    with np.load(reference_cache) as cache:
        for condition in ["raw", "restored"]:
            for k, i in enumerate([1, 4]):
                assert np.array_equal(views[condition][k]["xy"], cache[condition][i])
    limits = {
        c: np.percentile(np.stack([s["xy"] for s in views[c]]), [1, 99.5])
        for c in ["raw", "restored"]
    }
    info = dict(
        scene=rid,
        irradiance_mW_cm2=record["irradiance_mW_cm2"],
        panel=letter,
        spacing_zyx_um=spacing,
        shape_zyx=shape,
        sections=specs,
        sources=sources,
        image_limits={c: v.tolist() for c, v in limits.items()},
        xy_matches_existing_main_panels=True,
        contours="2D boundaries of native mask sections; no projection",
        all_inputs_share_section_coordinates=True,
    )

    return views, info


def render_panel(root, record, out):
    views, info = load_panel_data(root, record)
    rid, letter = info["scene"], info["panel"]
    shape, spacing = info["shape_zyx"], info["spacing_zyx_um"]
    dz, dy, dx = spacing
    specs, limits = info["sections"], info["image_limits"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(17.2, 11.3), facecolor="white")
    outer = fig.add_gridspec(
        2, 2, left=0.03, right=0.985, bottom=0.13, top=0.895, wspace=0.12, hspace=0.16
    )
    for row, condition in enumerate(["raw", "restored"]):
        for col, s in enumerate(specs):
            grid = outer[row, col].subgridspec(
                2, 2, width_ratios=[2.05, 1], wspace=0.08, hspace=0.28
            )
            axxy = fig.add_subplot(grid[:, 0])
            axxz = fig.add_subplot(grid[0, 1])
            axyz = fig.add_subplot(grid[1, 1])
            image, comparison = views[condition][col], views["comparison"][col]
            prediction = views[condition + "_pred"][col]
            xyext = extent(0, shape[2], 0, shape[1], dx, dy)
            axxy.imshow(
                overlay(image["xy"], comparison["xy"], prediction["xy"], limits[condition]),
                extent=xyext,
                interpolation="nearest",
            )
            axxy.set_aspect("equal")
            axxy.set_axis_off()
            axxy.set_title(
                f"{'Raw' if row == 0 else 'Restored'} · XY at z = {s['z'] * dz:g} µm",
                fontsize=13,
                pad=7,
            )
            z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
            bounds = extent(x0, x1, y0, y1, dx, dy)
            axxy.add_patch(
                Rectangle(
                    (bounds[0], bounds[3]),
                    bounds[1] - bounds[0],
                    bounds[2] - bounds[3],
                    fill=False,
                    edgecolor=GUIDE,
                    linewidth=0.9,
                    linestyle=(0, (4, 3)),
                )
            )
            axxy.plot(
                [bounds[0], bounds[1]],
                [s["y"] * dy] * 2,
                color=GUIDE,
                lw=0.7,
                ls=(0, (3, 3)),
                alpha=0.85,
            )
            axxy.plot(
                [s["x"] * dx] * 2,
                [bounds[3], bounds[2]],
                color=GUIDE,
                lw=0.7,
                ls=(0, (3, 3)),
                alpha=0.85,
            )
            bar(axxy, xyext)
            for axis, name, label, fixed, ex, center in [
                (axxz, "xz", "XZ", s["y"] * dy, extent(x0, x1, z0, z1, dx, dz), s["x"] * dx),
                (axyz, "yz", "YZ", s["x"] * dx, extent(y0, y1, z0, z1, dy, dz), s["y"] * dy),
            ]:
                axis.imshow(
                    overlay(image[name], comparison[name], prediction[name], limits[condition]),
                    extent=ex,
                    interpolation="nearest",
                )
                axis.set_aspect("equal")
                axis.axhline(s["z"] * dz, color=GUIDE, lw=0.7, ls=(0, (3, 3)))
                axis.axvline(center, color=GUIDE, lw=0.7, ls=(0, (3, 3)))
                axis.set_title(
                    f"{label} · {'y' if name == 'xz' else 'x'} = {fixed:.1f} µm", fontsize=9, pad=4
                )
                axis.set_ylabel("z (µm)", fontsize=8, labelpad=1)
                axis.set_xlabel("x (µm)" if name == "xz" else "y (µm)", fontsize=8, labelpad=1)
                axis.tick_params(labelsize=7, length=2, pad=2)
    power = "High" if letter == "E" else "Low"
    fig.suptitle(
        f"{letter}   {power} power · 640 nm: {record['irradiance_mW_cm2']} mW/cm²",
        fontsize=19,
        fontweight="bold",
        y=0.977,
    )
    fig.text(
        0.5,
        0.944,
        f"{rid} · whole-colony XY with matching XZ and YZ detail sections",
        ha="center",
        fontsize=12,
    )
    handles = [
        Line2D([0], [0], color="#ff00ff", lw=2, label="cpdino, restored (comparison)"),
        Line2D([0], [0], color="#e1ba00", lw=2, label="CPSAM, displayed input"),
        Line2D([0], [0], color="#777777", lw=2, label="White in images: coincident contours"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.058),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.045,
        "Both models fine-tuned · CP 0 · no cell-guided nuclear harmonization",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.025,
        "Cyan box: inset field; cyan crosshairs: section intersections. "
        "Every view is a single native section, with physical aspect preserved.",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.008,
        "Raw/restored share section coordinates; display contrast matches E/F "
        "and is adjusted separately by input. Insets show local regions, not complete volumes.",
        ha="center",
        fontsize=9,
    )
    target = out / f"figure_2_panel_{letter.lower()}_orthogonal"
    fig.savefig(target.with_suffix(".png"), dpi=180, facecolor="white")
    fig.savefig(target.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    return info


def compact_panel(root, record, out, name):
    from bfs_figures.library.visualize.nuclear_orthogonal import compact_panel as draw_panel

    views, info = load_panel_data(root, record)
    return draw_panel(views, info, out, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = json.loads((args.root / "study.json").read_text())
    checks = []
    for rid in ["F2-H-S24", "F2-L-S21"]:
        record = next(r for r in study["figure2"]["records"] if r["id"] == rid)
        checks.append(render_panel(args.root, record, args.output))
        print(f"Rendered {rid}", flush=True)
    receipt = dict(
        scope="Enlarged E/F orthogonal preview; no change to main Figure 2 or scores",
        panels=checks,
        renderer_sha256=digest(Path(__file__)),
        files={p.name: digest(p) for p in args.output.iterdir() if p.suffix in [".png", ".pdf"]},
    )
    (args.output / "orthogonal_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
