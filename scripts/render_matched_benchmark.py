"""Matched Figure 2 and Figure 3 review legends.

A complete benchmark includes 25 high-power and 25 low-power scenes, four fine-tuned
models, and raw/restored inputs (400 predictions per figure). Partial pages report
the available coverage. The same restored-trained checkpoint is used across inputs
and powers. Original model-assisted references remain fixed; no independently
validated gold standard or winning model has been selected.

Figure 2 uses nuclear probability 0, anisotropy 3.09, downsampling 2, and flow
smoothing z=2/XY=0. Both acquisitions use the recorded high-power nuclear parameter
baseline. Current nuclear predictions are generated without cell-mask-guided
nuclei-by-cells harmonization; cell segmentation is disabled in these runs.
Irradiance at 640 nm is approximately 1820 mW/cm² high and 224 mW/cm² low.
Twenty-three high-power volumes supplied training slices; low-power data are a
separate acquisition. The low-power reference is CPSAM-derived. The dotted gray
0.743 line is inter-annotator AP@0.5 from the separate 2D Cellpose-SAM benchmark;
it is contextual, not a human-accuracy bound for these 3D data.

Figure 3 uses cell probability -6, anisotropy 3.09, downsampling 2, and cell flow
smoothing z=2/XY=0. Input is the two-channel H2B/CAAX composite. Fixed fine-tuned
cpdino guiding nuclei use probability -3 and smoothing z=1/XY=0. Separate pages
show masks before harmonization and after cell-by-nuclei plus nuclear-boundary
expansion. No membrane-aware fragment repair was added. Irradiance at 488 nm is
approximately 1120 and 140 mW/cm². References derive from cpdino, so new cpdino
scores measure parameter-sensitive agreement, not independent accuracy. Exact
historical cpdino reference predictions are excluded from self-scoring.

All new and historical masks use common scoring filters: at least 2000 native-grid
voxels and exclusion within eight pixels of an XY border. AP is TP/(TP+FP+FN) with
one-to-one whole-volume IoU matching, averaged over scenes. Reference recall uses
best IoU >=0.5. Mean best IoU averages each retained reference object's largest
IoU, including misses and zeros; extra predictions are penalized by AP, not directly
by this mean. These review curves include all retained reference objects, without
the earlier H2B object-curve apoptosis exclusion. That historical exclusion did not
apply to AP, and the CAAX evaluation did not request phenotype exclusions.
Local intrinsic CNR uses the common raw image:
object mean minus mean unlabelled background over its z-span, divided by population
background SD. The window expands to 20000 background voxels or the saved-volume
boundary. Undefined CNR remains missing. Depth bins are 10 µm; CNR bins are 1 unit
for H2B and 0.5 for CAAX, with at least 30 references per plotted bin. Depth starts
at the saved stack origin. Different specimens prevent a causal irradiance-only
interpretation of between-power differences.

Figure 2 A/B show high-/low-power AP side by side. E/F show the corresponding
high-/low-power paired images along the bottom row. C shows depth recall and IoU; D shows the
same metrics versus local raw CNR. In both C and D, high irradiance is the left
column and low irradiance is the right column; recall is above mean best-overlap
IoU. All four fine-tuned models and raw/restored inputs appear in every subplot.
Figure 3 A shows AP, B recall, C mean IoU, D eight
depth/CNR facets, and E
the 16 colony images. Score axes use 0–1. Figure 2 gridlines are every 0.1
(with tick labels every 0.2 to keep short facets readable); Figure 3 uses 0.2.
The AP legend in Figure 2 A applies to both A and B. Raw AP curves also use
model-specific markers at alternating thresholds to reveal near-overlap; no
plotted coordinates are offset. All four raw curves are present in both powers.
CNR domains are 0–13.05 for high-power H2B and 0–6 for low-power H2B,
so the two columns use different horizontal scales. CAAX depth columns retain
0–8, 0–5.5, 0–4.5 and 0–4. Larger quantitative companions use the same scales and data. During
scoring, curves use only completed raw/restored scene pairs within each model and
power; cross-model coverage can differ until the benchmark finishes. The review
status strip is outside the original Figure 3 panel area. Figure 2 omits internal
completion/repair text; those counts remain in the accompanying provenance.

Images show the stated actual XY planes. Main Figure 2 shows the complete saved
XY fields at 25 and 85 µm (S24 high, S21 low), with no additional display crop.
Raw/restored images and every model alternative use the same full field per power.
In the CPSAM image version, magenta compares fine-tuned cpdino on restored input
(CP=0) against fine-tuned CPSAM predictions (yellow, CP=0) on each row's input.
The restored cpdino comparison masks stay fixed between raw and restored rows.
In this primary CPSAM version, E and F include XZ above YZ beside every XY image.
Cyan boxes mark approximately 50 µm local inset fields and cyan crosshairs identify
section intersections. XZ/YZ use the same native volumes, mask identities, display
limits and section coordinates across raw/restored views, with physical aspect
preserved; there is no projection. The low-power 25 µm inset crosses the previously
reviewed pair at native y=180, x=430. Other inset centers use the restored cpdino
XY-label centroid nearest 25% field height/47% width (minimum 80 plane pixels),
without CPSAM-agreement selection. Main XY bars are 20 µm, orthogonal bars 10 µm.
A shared two-line description spans E/F. Enlarged orthogonal companions retain
physical axes and full section coordinates for detailed inspection.
This visual model comparison does not replace the fixed CPSAM-derived references
used to score the plots. Other image-model alternatives and all-scene contact
sheets retain their stated historical scoring-reference overlays.
Main Figure 3 retains
the original complete-colony crops for S00 of both powers at 15,45,75,95 µm.
These coordinates are identical across processing conditions and model alternatives.
Figure 3 miss counts use whole-volume best IoU of references visible in each crop;
white triangles mark up to three raw misses recovered after restoration, chosen
by largest visible area at 75 µm with label-ID tie breaking. Contact sheets retain
the complete reference-field bounding box with margin. Magenta denotes reference
contours, yellow predictions, and white coincident contours. Labels are filtered
in 3D before slicing. H2B scale bars are 20 µm; CAAX scale bars are 40 µm. Display
ranges use 1st/99.5th percentiles for main nuclear panels and 1st/99.7th for
CAAX, pooled across displayed depths (and both powers for CAAX) separately for raw and
restored, so these views do not measure intensity gain. Companion sheets contain
all four models at identical planes with each raw/restored pair. Small nucleus-free
labels and volumes are review proxies relative to fixed nuclear anchors and the
per-scene median reference cell volume, not confirmed segmentation errors.
Montage labels identify reference/evaluation models and CP (Cellpose cell-probability
threshold). Both nuclear reference cohorts derive from fine-tuned CPSAM
cpsam_20250926_160202 with nuclear CP=0, followed by historical harmonization.
The CAAX references are byte-identical to saved fine-tuned cpdino evaluation masks;
the original inference receipts do not record their CP, so it is labeled "not recorded".
New evaluation CP is 0 for H2B and -6 for CAAX; guiding cpdino nuclei use CP=-3.
All montage evaluation models are fine-tuned; their weights differ from the older
nuclear reference checkpoint. Labels do not imply an independent gold standard.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import ndimage
from skimage.segmentation import find_boundaries

from bfs_figures.library.data import DATA_DIR, read_csv
from bfs_figures.settings import figures as spec
from bfs_figures.settings.style import use_crm_style

MODELS = ["cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"]
LABELS = {
    "cpsam": "CPSAM",
    "cpsam_v2": "CPSAM v2",
    "cpdino": "cpdino",
    "cpdino-vitb": "cpdino ViT-B",
}
COLORS = dict(zip(MODELS, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"], strict=True))
VARIANT = {2: "nuclei", 3: "cell_by_nuclei_expand"}


CONTACT_RENDER_VERSION = 2
REFERENCE_LABEL_PATH = DATA_DIR / "matched_montage_labels_2026-09-22/reference_settings.json"


def montage_annotations(number, model, variant=None):
    """Reference provenance is separate from newly evaluated settings."""
    meta = json.loads(REFERENCE_LABEL_PATH.read_text())[f"figure{number}"]
    value = meta["reference_cellprob"]
    cp = "not recorded" if value is None else f"{value:g}"
    lines = [
        f"Reference (magenta): {meta['reference_model']}, CP {cp}",
        f"Evaluation (yellow): fine-tuned {LABELS.get(model, model)}, "
        f"CP {0 if number == 2 else -6}",
    ]
    if number == 3:
        stage = "before harmonization" if variant == "before" else "cells by nuclei + expansion"
        lines.append(f"Guiding nuclei: fine-tuned cpdino, CP -3 | {stage}")
    return lines


def csv(path):
    return read_csv(str(path))


def case(root, rid, model, condition, variant):
    return root / "analysis/cases" / rid / model / condition / variant


def image_data(root, rid, model, variant):
    refdir = root / "analysis/reference" / rid
    if not (refdir / "metadata.json").exists():
        return None
    meta = json.loads((refdir / "metadata.json").read_text())
    with np.load(refdir / "planes.npz") as z:
        data = {k: z[k] for k in z.files}
    for cond in ["raw", "restored"]:
        p = case(root, rid, model, cond, variant) / "planes.npz"
        if not p.exists():
            return None
        with np.load(p) as z:
            data[cond + "_pred"] = z["prediction"]
    return data, meta


def draw_image(ax, data, meta, condition, index, bar=40, contours=True):
    y0, y1, x0, x1 = meta["crop"]
    img = data[condition][index, y0:y1, x0:x1]
    lo, hi = np.percentile(data[condition], [1, 99.7])
    gray = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.repeat(gray[:, :, None], 3, axis=-1)
    if contours:
        rb = find_boundaries(data["reference"][index, y0:y1, x0:x1], mode="inner")
        pb = find_boundaries(data[condition + "_pred"][index, y0:y1, x0:x1], mode="inner")
        if max(img.shape) > 1200:
            rb = ndimage.binary_dilation(rb)
            pb = ndimage.binary_dilation(pb)
        rgb[rb] = [1, 0, 1]
        rgb[pb] = [1, 0.9, 0]
        rgb[rb & pb] = [1, 1, 1]
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    length = bar / meta["spacing"][2]
    height, width = img.shape
    pad = 0.07 * width
    ax.plot(
        [width - pad - length, width - pad], [height - 0.075 * height] * 2, color="white", lw=1.6
    )
    ax.text(
        width - pad - length / 2,
        height - 0.11 * height,
        f"{bar} µm",
        color="white",
        ha="center",
        va="bottom",
        fontsize=spec.FONTSIZE_MIN,
    )


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".png"), dpi=220, facecolor="white")
    plt.close(fig)


def paired_inputs(frame):
    """Exclude incomplete raw/restored pairs from interim quantitative comparisons."""
    keys = ["figure", "stack", "power", "model", "variant"]
    present = frame[[*keys, "input"]].drop_duplicates()
    counts = present.groupby(keys)["input"].nunique()
    pairs = counts[counts == 2].reset_index()[keys]
    return frame.merge(pairs, on=keys, how="inner", validate="many_to_one")


def panel_tables(ap, objects):
    """Adapt newly scored cases to the established figure panel table contracts."""
    a = paired_inputs(ap).copy()
    o = paired_inputs(objects).copy()
    a["condition"] = a["input"].replace({"restored": "preprocessed"})
    o["condition"] = o["input"].replace({"restored": "preprocessed"})
    a = a.groupby(["power", "model", "condition", "iou_threshold"], as_index=False).ap.mean()
    a["average_precision"] = a.ap
    a["x"], a["y"] = a.iou_threshold, a.ap
    curves = []
    for xcol, width, suffix in [("z_um", 10, "z_centroid_um"), ("local_cnr", 1, "local_cnr")]:
        for metric, prefix in [("detected_at_05", "accuracy"), ("best_iou", "mean_iou")]:
            selected = o[np.isfinite(o[xcol])].copy()
            if xcol == "local_cnr":
                selected = selected[(selected.local_cnr >= 0) & (selected.local_cnr < 20)]
            selected["x"] = np.floor(selected[xcol] / width) * width + width / 2
            b = (
                selected.groupby(["power", "model", "condition", "x"])[metric]
                .agg(y="mean", n="count")
                .reset_index()
            )
            b = b[b.n >= 30]
            b["row"] = prefix + "_vs_" + suffix
            curves.append(b)
    curves = pd.concat(curves, ignore_index=True)
    o["depth_band_um"] = pd.cut(
        o.z_um, [0, 30, 60, 90, 130], right=False, labels=["0-30", "30-60", "60-90", "90-130"]
    )
    o["bin_center"] = np.floor(o.local_cnr / 0.5) * 0.5 + 0.25
    cnr = (
        o.groupby(["power", "model", "condition", "depth_band_um", "bin_center"], observed=True)
        .detected_at_05.agg(accuracy="mean", n="count")
        .reset_index()
    )
    return a, curves, cnr[cnr.n >= 30]


def selected_view(root, rid, model, variant, indices, crop):
    loaded = image_data(root, rid, model, variant)
    if loaded is None:
        return None
    data, meta = loaded
    packed = {"reference": data["reference"][indices]}
    for inp, cond in [("raw", "raw"), ("restored", "preprocessed")]:
        packed[cond] = data[inp][indices]
        packed[cond + "_prediction"] = data[inp + "_pred"][indices]
    return packed, {
        "xy_crop_y0_y1_x0_x1": crop,
        "z_um": [meta["z_um"][i] for i in indices],
        "xy_um": meta["spacing"][2],
    }


def nuclear_view(root, power, model, comparison_model=None):
    from bfs_figures.library.provenance import record_read

    key = "nuclear_high" if power == "high" else "nuclear"
    rid = "F2-H-S24" if power == "high" else "F2-L-S21"
    path = root / "analysis/reference" / rid / "metadata.json"
    if not path.exists():
        return None
    record_read(path)
    saved = json.loads(path.read_text())
    height, width = saved["shape"][1:]
    loaded = selected_view(root, rid, model, "nuclei", [1, 4], [0, height, 0, width])
    if loaded is None:
        return None
    data, meta = loaded
    if comparison_model is not None:
        comparison = case(root, rid, comparison_model, "restored", "nuclei") / "planes.npz"
        if not comparison.exists():
            return None
        record_read(comparison)
        with np.load(comparison) as saved_planes:
            data["reference"] = saved_planes["prediction"][[1, 4]]
        meta["overlay_comparison_model"] = comparison_model
        meta["overlay_comparison_input"] = "restored"
        meta["overlay_changes_scoring_reference"] = False
    meta["irradiance_mW_cm2"] = 1820 if power == "high" else 224
    meta["field_of_view"] = "Complete saved XY field; no additional display crop"
    return data, {key: meta}


def colony_view(root, model, variant):
    from bfs_figures.library.data import DATA_DIR
    from bfs_figures.library.provenance import record_read

    path = DATA_DIR / "figure3_colonies/metadata.json"
    record_read(path)
    saved = json.loads(path.read_text())
    arrays, metas, rows = {}, [], []
    for power in ["high", "low"]:
        old = next(m for m in saved["powers"] if m["power"] == power)
        rid = "F3-H-S00" if power == "high" else "F3-L-S00"
        loaded = selected_view(root, rid, model, variant, [0, 2, 3, 5], old["xy_crop_y0_y1_x0_x1"])
        if loaded is None:
            return None
        data, meta = loaded
        meta.update(
            power=power,
            irradiance_mW_cm2=1120 if power == "high" else 140,
            depth_bands_um=["0-30", "30-60", "60-90", "90-130"],
        )
        arrays[power] = data
        metas.append(meta)
        y0, y1, x0, x1 = meta["xy_crop_y0_y1_x0_x1"]
        for inp, cond in [("raw", "raw"), ("restored", "preprocessed")]:
            scores = csv(case(root, rid, model, inp, variant) / "objects.csv").set_index("gt_label")
            for index, depth in enumerate(meta["z_um"]):
                labels, counts = np.unique(
                    data["reference"][index, y0:y1, x0:x1], return_counts=True
                )
                for label, count in zip(labels, counts, strict=True):
                    if label == 0:
                        continue
                    rows.append(
                        dict(
                            power=power,
                            condition=cond,
                            z_um=depth,
                            gt_label=int(label),
                            plane_area_pixels=int(count),
                            matched=bool(scores.loc[label, "detected_at_05"]),
                        )
                    )
    scores = pd.DataFrame(rows)
    summary = (
        scores.groupby(["power", "condition", "z_um"])
        .matched.agg(n_visible="size", n_matched="sum")
        .reset_index()
    )
    summary["n_missed"] = summary.n_visible - summary.n_matched
    return arrays, {"powers": metas}, summary, scores


def pdf_preview(path, dpi):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(str(path)) as doc:
        page = doc[0]
        bitmap = page.render(scale=dpi / 72)
        bitmap.to_pil().save(path.with_suffix(".png"))
        bitmap.close()
        page.close()


def assemble_review(panels, directory, target, height, scores, *, include_status=True):
    """Keep panel geometry; optionally include the internal review status strip."""

    from bfs_figures.settings.panels import FigurePanel, build_figure_from_panels, save_panel

    canvas_height = height
    if include_status:
        counts = paired_inputs(scores).groupby(["power", "model"]).size() // 2
        coverage = (
            f"{counts.min()}–{counts.max()} paired scenes/model/power"
            if len(counts)
            else "Awaiting paired scenes"
        )
        pending = scores.attrs.get("pending_input_corrections", 0)
        fig = plt.figure(figsize=(spec.mm_to_in(168), spec.mm_to_in(3)))
        fig.text(
            0,
            0.35,
            f"{'SCORED' if len(scores) == 400 and not pending else 'IN PROGRESS'}: "
            f"{len(scores)}/400 predictions. {coverage}. Repairs pending: {pending}.",
            fontsize=spec.FONTSIZE_MIN,
        )
        footer = save_panel(fig, directory, "review_status")
        plt.close(fig)
        panels.append(FigurePanel(None, footer, 2, height))
        canvas_height += 3
    build_figure_from_panels(
        panels, target, width="full", height_mm=canvas_height, formats=("svg", "pdf")
    )
    pdf_preview(target.with_suffix(".pdf"), dpi=180)


def make_figure2(root, ap, objects, scores, out, model="cpsam", plot_cache=None):
    from bfs_figures.library.visualize.finetune_panels import ap_vs_iou, metric_vs_x_by_power
    from bfs_figures.library.visualize.review_micrographs import nuclear_planes
    from bfs_figures.settings.panels import FigurePanel
    from bfs_figures.workflows.figures.figure_2 import CNR_ROWS, DEPTH_ROWS, ROW_LABELS

    directory = out / "panels" / f"figure_2_{model}"
    mm = spec.mm_to_in
    half, wide = (mm(84), mm(70)), (mm(168), mm(64))
    cache = plot_cache if plot_cache is not None else {}
    if not cache:
        a, curves, _ = panel_tables(ap, objects)
        cache["A"] = ap_vs_iou(
            directory,
            a[a.power == "high"],
            figure_size=half,
            letter=None,
            name="panel_a",
            title="640 nm: 1820 mW/cm²",
            show_reference=True,
            raw_markers=True,
            score_grid_step=0.1,
        )
        cache["B"] = ap_vs_iou(
            directory,
            a[a.power == "low"],
            figure_size=half,
            letter=None,
            name="panel_b",
            show_legend=False,
            title="640 nm: 224 mW/cm²",
            show_reference=True,
            raw_markers=True,
            score_grid_step=0.1,
        )
        for letter, rows, xlabel, leg in [
            ("C", DEPTH_ROWS, "Nuclear z-centroid (µm)", True),
            ("D", CNR_ROWS, "Local intrinsic CNR (raw image)", False),
        ]:
            cache[letter] = metric_vs_x_by_power(
                directory,
                curves,
                figure_size=wide,
                rows=rows,
                row_labels=ROW_LABELS,
                x_label=xlabel,
                name="panel_" + letter.lower(),
                show_legend=leg,
                score_grid_step=0.1,
                x_limits={"high": (0, 13.05), "low": (0, 6)} if letter == "D" else (0, 110),
            )
    images = {}
    orthogonal_records = []
    for letter, power in [("E", "high"), ("F", "low")]:
        if model == "cpsam":
            from render_figure2_orthogonal_preview import compact_panel

            study = json.loads((root / "study.json").read_text())
            rid = "F2-H-S24" if power == "high" else "F2-L-S21"
            record = next(r for r in study["figure2"]["records"] if r["id"] == rid)
            images[letter], info = compact_panel(root, record, directory, "panel_" + letter.lower())
            orthogonal_records.append(info)
            continue
        loaded = nuclear_view(root, power, model)
        annotations = montage_annotations(2, model)
        images[letter] = nuclear_planes(
            directory,
            figure_size=half,
            name="panel_" + letter.lower(),
            power=power,
            view_data=loaded,
            model_label=model,
            annotation_lines=annotations,
            placeholder=loaded is None,
        )
    paths = cache | images
    panels = [
        FigurePanel(letter, paths[letter], x, y)
        for letter, x, y in [
            ("A", 2, 2),
            ("B", 88, 2),
            ("C", 2, 74),
            ("D", 2, 140),
            ("E", 2, 206),
            ("F", 88, 206),
        ]
    ]
    if orthogonal_records:
        from bfs_figures.library.visualize.nuclear_orthogonal import shared_caption

        panels.append(FigurePanel(None, shared_caption(directory), 2, 270))
        (directory / "orthogonal_sources.json").write_text(
            json.dumps(orthogonal_records, indent=2) + "\n"
        )
    assemble_review(panels, directory, out / f"figure_2_{model}", 276, scores, include_status=False)


def make_figure3(
    root, ap, objects, scores, out, model="cpsam", variant="cell_by_nuclei_expand", plot_cache=None
):
    from bfs_figures.library.visualize.caax_panels import (
        accuracy_by_power,
        accuracy_vs_cnr_by_power,
        ap_by_power,
        mean_iou_by_power,
    )
    from bfs_figures.library.visualize.membrane_colonies import membrane_colonies
    from bfs_figures.settings.panels import FigurePanel

    directory = out / "panels" / f"figure_3_{variant}_{model}"
    mm = spec.mm_to_in
    wide = (mm(168), mm(32))
    cache = plot_cache if plot_cache is not None else {}
    if not cache:
        a, curves, cnr = panel_tables(ap, objects)
        cache["A"] = ap_by_power(
            directory,
            a,
            figure_size=wide,
            name="panel_a",
            models=MODELS,
            annotate_gap=len(scores) == 400,
        )
        for letter, row, plot in [
            ("B", "accuracy_vs_z_centroid_um", accuracy_by_power),
            ("C", "mean_iou_vs_z_centroid_um", mean_iou_by_power),
        ]:
            cache[letter] = plot(
                directory,
                curves[curves.row == row],
                figure_size=wide,
                name="panel_" + letter.lower(),
                models=MODELS,
            )
        released_cnr = csv(DATA_DIR / "caax/local_cnr_accuracy_depth_matched.csv")
        limits = {
            band: (0, float(frame.bin_center.max()) + 0.25)
            for band, frame in released_cnr.groupby("depth_band_um")
        }
        cache["D"] = accuracy_vs_cnr_by_power(
            directory,
            cnr,
            figure_size=(mm(168), mm(66)),
            name="panel_d",
            models=MODELS,
            x_limits_by_band=limits,
        )
        # Taller quantitative companion preserves score scales without compressing the montage.
        detail = []
        for letter, plot, table, y in [
            ("A", ap_by_power, a, 2),
            ("B", accuracy_by_power, curves[curves.row == "accuracy_vs_z_centroid_um"], 57),
            ("C", mean_iou_by_power, curves[curves.row == "mean_iou_vs_z_centroid_um"], 112),
        ]:
            kwargs = {"annotate_gap": len(scores) == 400} if letter == "A" else {}
            path = plot(
                directory,
                table,
                figure_size=(mm(168), mm(52)),
                name="detail_" + letter,
                models=MODELS,
                **kwargs,
            )
            detail.append(FigurePanel(letter, path, 2, y))
        path = accuracy_vs_cnr_by_power(
            directory,
            cnr,
            figure_size=(mm(168), mm(100)),
            name="detail_D",
            models=MODELS,
            x_limits_by_band=limits,
        )
        detail.append(FigurePanel("D", path, 2, 167))
        assemble_review(detail, directory, out / f"figure_3_{variant}_plots", 270, scores)
    loaded = colony_view(root, model, variant)
    e = membrane_colonies(
        directory,
        figure_size=(mm(168), mm(102)),
        name="panel_e",
        view_data=loaded,
        model_label=model,
        annotation_lines=montage_annotations(3, model, variant),
        placeholder=loaded is None,
    )
    if loaded is not None:
        enlarged = membrane_colonies(
            directory,
            figure_size=(mm(250), mm(210)),
            name="enlarged",
            view_data=loaded,
            model_label=model,
            annotation_lines=montage_annotations(3, model, variant),
            enlarged=True,
        )
        # Export the original enlarged image panel without altering its selection.

        target = out / f"figure_3_{variant}_{model}_montage.pdf"
        target.write_bytes(enlarged.with_suffix(".pdf").read_bytes())
        pdf_preview(target, dpi=140)
    paths = cache | {"E": e}
    panels = [
        FigurePanel(letter, paths[letter], 2, y)
        for letter, y in [("A", 2), ("B", 36), ("C", 70), ("D", 104), ("E", 172)]
    ]
    assemble_review(panels, directory, out / f"figure_3_{variant}_{model}", 276, scores)


def companion(root, record, out, variant):
    rid = record["id"]
    fingerprint = []
    loaded = {}
    for model in MODELS:
        x = image_data(root, rid, model, variant)
        if x is None:
            return False
        loaded[model] = x
        for cond in ["raw", "restored"]:
            fingerprint.append(
                json.loads((case(root, rid, model, cond, variant) / "complete.json").read_text())[
                    "prediction_sha256"
                ]
            )
    target = out / f"{rid}_{variant}"
    marker = target.with_suffix(".json")
    label_sha = hashlib.sha256(REFERENCE_LABEL_PATH.read_bytes()).hexdigest()
    if marker.exists():
        saved = json.loads(marker.read_text())
        if (
            saved.get("prediction_sha256") == fingerprint
            and saved.get("render_version") == CONTACT_RENDER_VERSION
            and saved.get("reference_labels_sha256") == label_sha
        ):
            return False
    fig, axes = plt.subplots(8, 4, figsize=(14, 24))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.025, top=0.92, hspace=0.10, wspace=0.025)
    for mi, model in enumerate(MODELS):
        data, meta = loaded[model]
        for ci, cond in enumerate(["raw", "restored"]):
            row = 2 * mi + ci
            for col, idx in enumerate([0, 2, 3, 5]):
                ax = axes[row, col]
                draw_image(ax, data, meta, cond, idx, bar=20 if record["figure"] == 2 else 40)
                if row == 0:
                    ax.set_title(f"z = {meta['z_um'][idx]:g} µm", fontsize=10)
                if col == 0:
                    ax.text(
                        -0.03,
                        0.5,
                        f"FT {LABELS[model]}\nCP {0 if record['figure'] == 2 else -6} | {cond}",
                        rotation=90,
                        ha="right",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=10,
                    )
    fig.suptitle(
        f"{rid} | {record['irradiance_mW_cm2']} mW/cm² | {variant}",
        x=0.03,
        y=0.989,
        ha="left",
        fontsize=14,
    )
    fig.text(
        0.03,
        0.97,
        "Magenta: reference • yellow: prediction • white: coincident "
        "contours. Same planes/crop across models and inputs.",
        fontsize=10,
    )
    annotation = montage_annotations(record["figure"], "all four models", variant)
    fig.text(0.03, 0.955, annotation[0], fontsize=10)
    fig.text(
        0.03,
        0.941,
        "CP = cell-probability threshold. FT = fine-tuned; evaluation CP is shown per row.",
        fontsize=10,
    )
    if record["figure"] == 3:
        fig.text(0.03, 0.927, annotation[2], fontsize=10)
    save(fig, target)
    marker.write_text(
        json.dumps(
            {
                "prediction_sha256": fingerprint,
                "record": rid,
                "variant": variant,
                "render_version": CONTACT_RENDER_VERSION,
                "reference_labels_sha256": label_sha,
                "annotations": annotation,
            },
            indent=2,
        )
    )
    return True


def correction_notes(study, status):
    notes = []
    normalization_scenes = {
        key.split("/")[0]
        for key, repair in study.get("validated_replacements", {}).items()
        if repair.get("repair_kind") == "normalization_only"
    }
    for job in study["jobs"]:
        if job.get("normalization_only"):
            normalization_scenes.update(job["records"])
    for figure, flag in [(2, "input_repair"), (3, "caax_input_repair")]:
        scenes = {
            key.split("/")[0]
            for key, repair in study.get("validated_replacements", {}).items()
            if repair.get("figure", 2) == figure
        }
        for job in study["jobs"]:
            if job.get(flag):
                scenes.update(job["records"])
        if figure == 2:
            scenes -= normalization_scenes
        if not scenes:
            continue
        pending = sum(
            key.startswith(f"F{figure}-") for key in status.get("pending_input_corrections", [])
        )
        changes = (
            "the full volume and Cellpose-only 1st/99th percentile normalization. "
            "Restored-input ROI detection excluded most or all of the colony; S21 controls "
            "also identified suppression by the extra BFS 1st/90th percentile stretch. "
            if figure == 2
            else "the full volume with ROI detection disabled. For each affected scene, "
            "the restored crop excluded all retained reference centroids. Only ROI detection "
            "changes; both normalization stages remain unchanged. The cell iteration "
            "count is derived from the recovered guiding nuclei. Both before- and "
            "after-harmonization scores use the corrected masks. "
        )
        notes.append(
            f"\nFigure {figure} input correction: {', '.join(sorted(scenes))} are rerun for "
            "every model and both input conditions using "
            + changes
            + "The same repair applies across each affected scene, including raw inputs "
            "that were not empty, irrespective of AP. Checkpoints, source images, "
            "anisotropy, downsampling, probability thresholds, reference masks and "
            "scoring filters are unchanged. Corrected predictions replace initial "
            "cases at immutable output paths; initial masks and superseded scores "
            "remain available. Per-case receipts identify applied corrections. "
            f"Pending corrections at this export: {pending}. Initial scores remain in "
            "partial previews until their corrections are registered and scored.\n"
        )
    if normalization_scenes:
        pending = sum(
            key.split("/")[0] in normalization_scenes
            for key in status.get("pending_input_corrections", [])
        )
        notes.append(
            "\nFigure 2 normalization-only correction: "
            + ", ".join(sorted(normalization_scenes))
            + " are rerun for every model and both inputs with only the extra BFS "
            "1st/90th percentile stretch disabled. ROI detection and its recorded bounds "
            "are unchanged; Cellpose normalization remains enabled. All 31 retained S23 "
            "references were inside the original crop, but paired CPSAM predictions were "
            "empty. The normalization-only controls recovered nonempty masks. The same "
            "correction applies irrespective of AP; reference labels, checkpoints, "
            "thresholds and scoring filters remain unchanged. Initial masks and superseded "
            "scores are preserved. "
            f"Pending corrections at this export: {pending}.\n"
        )
    return "".join(notes)


def figure_table_fingerprints(scores, aps):
    """Identify each figure's actual input rows independently of the other figure."""
    return {
        str(number): {
            name: hashlib.sha256(
                table[table.figure == number].reset_index(drop=True).to_csv(index=False).encode()
            ).hexdigest()
            for name, table in [("stack_scores.csv", scores), ("ap_per_stack.csv", aps)]
        }
        for number in [2, 3]
    }


def render_companion_job(args):
    return companion(*args)


def comparison_figure(comparisons, number):
    """Plot paired scene AP without changing the saved old/new scores."""
    from bfs_figures.library.visualize.finetune_panels import unit_score_axis

    new = VARIANT[number]
    comp = comparisons[comparisons.figure == number]
    if "original" not in comp or new not in comp:
        return None
    comp = comp.dropna(subset=["original", new])
    if comp.empty:
        return None
    models = [model for model in MODELS if model in comp.model.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 5.8))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.46, top=0.88, wspace=0.35)
    irradiance = {2: [1820, 224], 3: [1120, 140]}[number]
    for ax, power, mw in zip(axes, ["high", "low"], irradiance, strict=True):
        for model in models:
            for cond, marker in [("raw", "o"), ("restored", "^")]:
                g = comp[(comp.power == power) & (comp.model == model) & (comp.input == cond)]
                ax.scatter(g.original, g[new], s=18, color=COLORS[model], marker=marker, alpha=0.75)
        ax.plot([0, 1], [0, 1], color=".5", ls=":", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        unit_score_axis(ax)
        ax.set_xlabel("Earlier saved masks: AP@0.5")
        ax.set_ylabel("Matched settings: AP@0.5")
        ax.set_title(f"{power.capitalize()} power (~{mw} mW/cm²)")
    fig.suptitle(f"Figure {number}: earlier versus matched evaluation", y=0.97, fontsize=11)
    fig.text(
        0.5,
        0.925,
        "The same scoring filters are applied to both sets of masks.",
        ha="center",
        fontsize=8,
    )
    keys = [
        (
            [
                Line2D([], [], color=COLORS[m], marker="o", ls="none", label=LABELS[m])
                for m in models
            ],
            "Fine-tuned model (color)",
            0.07,
        ),
        (
            [
                Line2D([], [], color=".2", marker=marker, ls="none", label=label)
                for marker, label in [("o", "Raw"), ("^", "Restored")]
            ],
            "Input (shape)",
            0.43,
        ),
        (
            [Line2D([], [], color=".5", ls=":", lw=1, label="Equal AP (y = x)")],
            "Dotted diagonal",
            0.69,
        ),
    ]
    for handles, title, x in keys:
        fig.legend(
            handles=handles,
            title=title,
            loc="upper left",
            bbox_to_anchor=(x, 0.39),
            frameon=False,
            fontsize=8,
            title_fontsize=8,
            borderaxespad=0,
            labelspacing=0.4,
        )
    captions = [
        "Each point pairs one scene, model and input condition across the two evaluations.",
        "Above the diagonal: higher AP with matched settings; below: lower AP.",
        "AP@0.5 = TP / (TP + FP + FN), using one-to-one 3D matches at IoU ≥ 0.5.",
        "Both axes retain labels ≥2000 native voxels and exclude the 8-pixel XY border.",
    ]
    if number == 3:
        captions += [
            "Matched cells: cell probability −6; cells by nuclei plus nuclear-boundary expansion.",
            "Reference-generating cpdino is excluded from this comparison to avoid self-scoring.",
        ]
    else:
        captions += ["Matched nuclei: cell probability 0."]
    captions += [
        "Both evaluations use fixed, model-assisted references.",
        "These compare evaluation protocols, not an isolated parameter or independent accuracy.",
    ]
    for index, text in enumerate(captions):
        fig.text(0.07, 0.205 - 0.025 * index, text, fontsize=7.5, va="top")
    return fig


def render_comparisons(root, comparisons=None):
    """Refresh only comparison exports; record provenance separately from image panels."""
    use_crm_style()
    table = root / "analysis/old_vs_new_ap50.csv"
    if comparisons is None:
        comparisons = csv(table)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    exports = []
    coverage = {}
    for number in [2, 3]:
        fig = comparison_figure(comparisons, number)
        if fig is None:
            continue
        target = out / f"figure_{number}_old_vs_new"
        save(fig, target)
        exports.extend(target.with_suffix(ext) for ext in [".pdf", ".png"])
        paired = comparisons[comparisons.figure == number].dropna(
            subset=["original", VARIANT[number]]
        )
        coverage[str(number)] = {
            "paired_points": len(paired),
            "groups": paired.groupby(["power", "model", "input"])
            .size()
            .rename("scenes")
            .reset_index()
            .to_dict(orient="records"),
        }
    receipt = {
        "scope": "Old-versus-new comparison legends and captions only",
        "updated": time.time(),
        "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "coverage": coverage,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in exports},
    }
    (out / "comparison_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"RENDERED {len(exports) // 2} comparison PDF/PNG pairs", flush=True)


def render(root, contact_workers=1):
    use_crm_style()
    out = root / "figures"
    out.mkdir(exist_ok=True)
    sheets = out / "all_stacks"
    sheets.mkdir(exist_ok=True)
    study_bytes = (root / "study.json").read_bytes()
    study = json.loads(study_bytes)
    scores = csv(root / "analysis/stack_scores.csv")
    ap = csv(root / "analysis/ap_per_stack.csv")
    cases = list((root / "analysis/cases").glob("*/*/*/*/complete.json"))
    frames = []
    for p in cases:
        if p.parent.name == "original":
            continue
        frames.append(csv(p.parent / "objects.csv"))
    if not frames:
        return
    objects = pd.concat(frames, ignore_index=True)
    sheet_jobs = []
    for number in [2, 3]:
        for variant in ["nuclei"] if number == 2 else ["before", "cell_by_nuclei_expand"]:
            a = ap[(ap.figure == number) & (ap.variant == variant)]
            o = objects[(objects.figure == number) & (objects.variant == variant)]
            s = scores[(scores.figure == number) & (scores.variant == variant)]
            status = json.loads((root / "analysis/status.json").read_text())
            s.attrs["pending_input_corrections"] = sum(
                key.startswith(f"F{number}-") for key in status.get("pending_input_corrections", [])
            )
            if a.empty:
                continue
            plot_cache = {}
            for model in MODELS:
                if model not in s.model.unique():
                    continue
                if number == 2:
                    make_figure2(root, a, o, s, out, model, plot_cache)
                else:
                    make_figure3(root, a, o, s, out, model, variant, plot_cache)
            for record in study[f"figure{number}"]["records"]:
                sheet_jobs.append((root, record, sheets, variant))
    if contact_workers > 1:
        with ProcessPoolExecutor(max_workers=contact_workers) as pool:
            for index, changed in enumerate(pool.map(render_companion_job, sheet_jobs), 1):
                if changed:
                    print(f"Contact sheets: {index}/{len(sheet_jobs)}", flush=True)
    else:
        for job in sheet_jobs:
            companion(*job)
    # A compact old/new comparison table uses exactly the same rescoring filters.
    comparisons = scores.pivot_table(
        index=["figure", "stack", "power", "model", "input"], columns="variant", values="ap50"
    ).reset_index()
    comparisons.to_csv(root / "analysis/old_vs_new_ap50.csv", index=False)
    render_comparisons(root, comparisons)
    files = sorted(out.glob("*.pdf"))
    contact = sorted(sheets.glob("*.png"))
    title = "Matched Figure 2 and Figure 3 review"
    parts = [
        '<!doctype html><html><meta charset="utf-8"><title>',
        title,
        "</title>",
        "<style>body{font:17px Arial;margin:28px;max-width:1100px}",
        "a{color:#006ca6}img{max-width:100%}li{margin:10px 0}</style>",
        "<h1>",
        title,
        "</h1>",
        "<p>Automatic review exports from completed masks. Partial figures show their coverage. ",
        "Each complete benchmark needs 400 predictions per figure.</p>",
        "<p>Figure 3 cell probability −6; Figure 2 nuclear probability 0. ",
        "Four fine-tuned models; both powers; raw/restored. References remain model-assisted.</p>",
        "<ul>",
    ]
    for f in files:
        parts.append(
            f'<li><a href="{f.name}">{html.escape(f.stem)}</a> · '
            f'<a href="{f.with_suffix(".png").name}">PNG</a></li>'
        )
    parts.extend(
        [
            "</ul><h2>All-scene contact sheets</h2><p>Each sheet appears once all four models ",
            "and both inputs have been scored for that scene.</p><ul>",
        ]
    )
    for f in contact:
        parts.append(f'<li><a href="all_stacks/{f.name}">{html.escape(f.stem)}</a></li>')
    parts.extend(
        [
            '</ul><p><a href="../analysis/stack_scores.csv">Per-stack metrics</a> · ',
            '<a href="../analysis/old_vs_new_ap50.csv">Old versus new AP</a></p></html>',
        ]
    )
    page = "".join(parts)
    summary_path = root / "analysis/model_summary.csv"
    if summary_path.exists():
        table = csv(summary_path)
        table = table[table.variant.isin(["nuclei", "cell_by_nuclei_expand"])]
        columns = [
            "figure",
            "power",
            "model",
            "input",
            "scenes",
            "mean_ap50",
            "mean_best_iou",
            "mean_below_median_nucleus_free_labels",
        ]
        table = table[columns].rename(
            columns={
                "mean_ap50": "AP@0.5",
                "mean_best_iou": "Mean best IoU",
                "mean_below_median_nucleus_free_labels": "Small nucleus-free labels",
            }
        )
        summary_html = (
            "<h2>Available quantitative scores</h2>"
            "<p>Means over the stated scenes. Incomplete groups are not final rankings.</p>"
            "<div style='overflow-x:auto'>"
            + table.round(4).to_html(index=False, border=0, na_rep="")
            + "</div>"
        )
        page = page.replace("</html>", summary_html + "</html>")
    (out / "gallery.html").write_text(page)
    (out / "render_status.json").write_text(
        json.dumps(
            {"updated": time.time(), "pdfs": len(files), "contact_sheets": len(contact)}, indent=2
        )
    )
    status = json.loads((root / "analysis/status.json").read_text())
    (out / "LEGENDS.md").write_text(__doc__ + "\n" + correction_notes(study, status))
    tables = [
        root / "analysis" / name
        for name in ["stack_scores.csv", "ap_per_stack.csv", "old_vs_new_ap50.csv"]
    ]
    provenance = {
        "updated": time.time(),
        "study": str(root / "study.json"),
        "study_sha256": hashlib.sha256(study_bytes).hexdigest(),
        "figure_tables": figure_table_fingerprints(scores, ap),
        "reference_labels_sha256": hashlib.sha256(REFERENCE_LABEL_PATH.read_bytes()).hexdigest(),
        "contact_render_version": CONTACT_RENDER_VERSION,
        "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tables": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tables},
        "prediction_and_reference_checksums": str(root / "analysis/stack_scores.csv"),
        "status": json.loads((root / "analysis/status.json").read_text()),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(
        "RENDERED", len(files), "PDFs,", len(contact), "complete-scene contact sheets", flush=True
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--contact-workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--comparisons-only", action="store_true")
    args = p.parse_args()
    if args.comparisons_only:
        render_comparisons(args.root)
    else:
        render(args.root, args.contact_workers)
