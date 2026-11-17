"""Freeze all other fine-tuned model sections using the main-figure coordinates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from render_figure2_orthogonal_preview import digest, read_sections
from score_matched_benchmark import keep_ids, read

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cpsam_v2", "cpdino", "cpdino-vitb")


def freeze(figure, directory, table, score_table):
    """Write ``<model>_<power>_sections.npz`` and ``alternative_models.json`` into directory.

    The sections are the ones ``directory/metadata.json`` names; ``table`` is the score table
    the predictions are looked up in and ``score_table`` its path as the manifest records it.
    """
    meta = json.loads((directory / "metadata.json").read_text())
    scores = pd.read_csv(table)
    manifest = dict(
        figure=figure,
        score_table=score_table,
        score_table_sha256=digest(table),
        models={},
    )
    for model in MODELS:
        manifest["models"][model] = {}
        for power, saved in meta["powers"].items():
            info = saved["metadata"]
            data, sources = {}, {}
            for condition in ("raw", "restored"):
                row = scores[
                    (scores["stack"] == info["scene"])
                    & (scores.model == model)
                    & (scores.input == condition)
                ].iloc[0]
                path = Path(row.prediction_path)
                if digest(path) != row.prediction_sha256:
                    raise ValueError(f"Prediction changed since scoring: {path}")
                views = read_sections(path, info["sections"], info["shape_zyx"])
                if figure == 3:
                    labels = read(path)
                    eligible = keep_ids(labels)
                    for section in views:
                        for plane in section:
                            section[plane] = np.where(
                                np.isin(section[plane], eligible), section[plane], 0
                            )
                    del labels
                for index, section in enumerate(views):
                    for plane, array in section.items():
                        data[f"{condition}_pred_{index}_{plane}"] = array
                sources[condition + "_pred"] = dict(
                    path=str(path),
                    sha256=row.prediction_sha256,
                    model=model,
                    input=condition,
                    cellprob=0 if figure == 2 else -6,
                )
            target = directory / f"{model}_{power}_sections.npz"
            np.savez_compressed(target, **data)
            manifest["models"][model][power] = dict(
                asset=target.name,
                asset_sha256=digest(target),
                scene=info["scene"],
                sources=sources,
            )
            print(figure, model, power, flush=True)
    (directory / "alternative_models.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    for figure, folder in ((2, "figure2_matched"), (3, "figure3_matched_review")):
        table = (
            ROOT
            / f"data/figure{figure}_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
        )
        freeze(figure, ROOT / "data" / folder, table, str(table.relative_to(ROOT)))


if __name__ == "__main__":
    main()
