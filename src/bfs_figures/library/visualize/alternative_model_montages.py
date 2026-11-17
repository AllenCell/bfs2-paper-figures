"""All four fine-tuned models on the same native fields as Figures 2 and 3."""

from __future__ import annotations

import hashlib
import json
from shutil import copy2

import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfWriter

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.provenance import record_read, write_record
from bfs_figures.library.visualize import cell_orthogonal, nuclear_orthogonal
from bfs_figures.library.visualize.matched_reference import load_scores
from bfs_figures.settings.panels import FigurePanel, build_figure_from_panels, save_panel

MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
MODEL_LABELS = {
    "cpsam": "CPSAM",
    "cpsam_v2": "CPSAM v2",
    "cpdino": "cpdino",
    "cpdino-vitb": "cpdino-ViT-B",
}


def load_model_views(number, model, power):
    module = nuclear_orthogonal if number == 2 else cell_orthogonal
    views, info = module.load_views(power)
    if model == "cpsam":
        from bfs_figures.library.visualize.matched_reference import verify_image_identity

        refkey = "comparison" if number == 2 else "new_cpdino"
        verify_image_identity(load_scores(number), info, refkey)
        if number == 3:
            views["comparison"] = views["new_cpdino"]
        return views, info
    directory = DATA_DIR / ("figure2_matched" if number == 2 else "figure3_matched_review")
    metadata = directory / "alternative_models.json"
    record_read(metadata)
    manifest = json.loads(metadata.read_text())
    score_path = DATA_DIR.parent / manifest["score_table"]
    if hashlib.sha256(score_path.read_bytes()).hexdigest() != manifest["score_table_sha256"]:
        raise ValueError("Scoring table changed since alternative sections were frozen")
    saved = manifest["models"][model][power]
    path = directory / saved["asset"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != saved["asset_sha256"]:
        raise ValueError("Alternative-model section checksum mismatch")
    record_read(path)
    with np.load(path) as archive:
        for condition in ("raw", "restored"):
            key = condition + "_pred"
            views[key] = [
                {plane: archive[f"{key}_{i}_{plane}"] for plane in ("xy", "xz", "yz")}
                for i in range(len(info["sections"]))
            ]
    info["sources"] = dict(info["sources"], **saved["sources"])
    refkey = "comparison" if number == 2 else "new_cpdino"
    if number == 3:
        views["comparison"] = views["new_cpdino"]
    scores = load_scores(number)
    rows = scores[scores["stack"] == info["scene"]]
    assert rows.reference_sha256.eq(info["sources"][refkey]["sha256"]).all()
    for condition in ("raw", "restored"):
        row = rows[(rows.model == model) & (rows.input == condition)].iloc[0]
        assert row.prediction_sha256 == info["sources"][condition + "_pred"]["sha256"]
    return views, info


def render(number, out, stem):
    page_files = []
    for index, model in enumerate(MODELS, start=1):
        panels = []
        height = 277 if number == 2 else 151
        for letter, power, y in (("A", "high", 10), ("B", "low", 138 if number == 2 else 77)):
            views, info = load_model_views(number, model, power)
            name = f"{model}_{power}"
            if number == 2:
                p, _ = nuclear_orthogonal.compact_panel(views, info, out, name, display_scale=1.9)
            else:
                p = cell_orthogonal.image_panel(views, info, out, name, all_depths=True)
            panels.append(FigurePanel(letter, p, 2, y))
        fig = plt.figure(figsize=(168 / 25.4, 7 / 25.4))
        cp = "0" if number == 2 else "−6"
        fig.text(
            0.5,
            0.65,
            f"Fine-tuned {MODEL_LABELS[model]}: raw and restored inputs; CP {cp}",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.12,
            (
                "Raw: cpdino(raw) vs cpdino(restored); restored: identical reference masks"
                if model == "cpdino"
                else "Same model in both rows; fixed restored cpdino reference"
            ),
            ha="center",
            fontsize=7,
        )
        header = save_panel(fig, out, f"header_{model}")
        plt.close(fig)
        panels.append(FigurePanel("", header, 2, 1))
        fig = plt.figure(figsize=(168 / 25.4, 8 / 25.4))
        fig.text(
            0.5,
            0.7,
            "Magenta: restored cpdino reference; "
            f"yellow: {MODEL_LABELS[model]}; white: coincidence.",
            ha="center",
            fontsize=7,
        )
        note = "Restored row compares the reference to itself. " if model == "cpdino" else ""
        note += f"CP {cp}; bars: XY {20 if number == 2 else 40} µm, XZ/YZ 10 µm."
        fig.text(0.5, 0.2, note, ha="center", fontsize=7)
        footer = save_panel(fig, out, f"footer_{model}")
        plt.close(fig)
        panels.append(FigurePanel("", footer, 2, height - 9))
        page_files.append(
            build_figure_from_panels(
                panels, out / f"{stem}_page{index}", width="full", height_mm=height
            )
        )
    writer = PdfWriter()
    for files in page_files:
        writer.append(files["pdf"])
    pdf = out / f"{stem}.pdf"
    writer.write(pdf)
    writer.close()
    ai, svg = out / f"{stem}.ai", out / f"{stem}.svg"
    copy2(pdf, ai)
    copy2(page_files[0]["svg"], svg)
    outputs = {"pdf": pdf, "ai": ai, "svg": svg}
    for i, files in enumerate(page_files, start=1):
        outputs[f"page{i}.pdf"] = files["pdf"]
        if i > 1:
            outputs[f"page{i}.svg"] = files["svg"]
    write_record(stem, out, outputs)
    return outputs
