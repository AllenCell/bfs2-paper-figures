"""Stage native four-step ablation sections bound to the completed Figure 4 scores."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from render_figure2_orthogonal_preview import read_sections
from score_matched_benchmark import digest, keep_ids, local, read

from bfs_figures.library.data_locations import archive_path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("raw", "br", "br_atten", "restored")


def mask_sections(path, sections, shape):
    volume = read(path)
    assert tuple(volume.shape) == tuple(shape)
    ids = keep_ids(volume)
    lookup = np.zeros(int(volume.max()) + 1, dtype=volume.dtype)
    lookup[ids] = ids
    result = []
    for s in sections:
        z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
        result.append(
            dict(
                xy=lookup[volume[s["z"]]],
                xz=lookup[volume[z0:z1, s["y"], x0:x1]],
                yz=lookup[volume[z0:z1, y0:y1, s["x"]]],
            )
        )
    return result, ids.tolist()


def stage_examples(scores_path, selections, image_source, output, **header):
    """Write the four example archives and ``metadata.json`` into ``output``.

    ``selections`` is ``[(figure, Figure 2/3 section metadata.json)]``; ``image_source(figure,
    scene id, stage, info)`` returns the stage image as ``dict(path=..., sha256=...)``;
    ``header`` goes into metadata.json after ``scores_sha256``.
    """
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(scores_path)
    result = dict(
        schema_version=1,
        kind="lossless native sections; no inference or rescoring",
        scores_sha256=digest(scores_path),
        **header,
        examples={},
    )
    for figure, oldmeta in selections:
        saved = json.loads(oldmeta.read_text())
        for power, entry in saved["powers"].items():
            info = copy.deepcopy(entry["metadata"])
            rid = info["scene"]
            shape = info["shape_zyx"]
            # Carry forward the native planes and spatial selections from Figures 2/3.
            selected = [0, len(info["sections"]) - 1]
            sections = [info["sections"][i] for i in selected]
            if "xy_crop_y0_y1_x0_x1" not in info:
                info["xy_crop_y0_y1_x0_x1"] = [0, shape[1], 0, shape[2]]
            rows = scores[(scores["stack"] == rid) & (scores.model == "cpsam")]
            assert len(rows) == 4 and rows.reference_sha256.nunique() == 1
            reference = rows.iloc[0]
            refpath = local(reference.reference_path)
            assert digest(refpath) == reference.reference_sha256
            views, ids = mask_sections(refpath, sections, shape)
            assert len(ids) == reference.n_reference
            arrays = {f"reference_{i}_{v}": a for i, s in enumerate(views) for v, a in s.items()}
            sources = dict(
                reference=dict(
                    path=str(refpath),
                    sha256=reference.reference_sha256,
                    model="fine-tuned cpdino",
                    input="restored",
                    eligible_labels=ids,
                )
            )
            limits = {}
            stage_scores = {}
            for stage in STAGES:
                row = rows[rows.input == stage].iloc[0]
                source = image_source(figure, rid, stage, info)
                image_path = local(source["path"])
                assert digest(image_path) == source["sha256"]
                image = read_sections(image_path, sections, shape)
                mask_path = local(row.prediction_path)
                assert digest(mask_path) == row.prediction_sha256
                masks, mids = mask_sections(mask_path, sections, shape)
                assert len(mids) == row.n_prediction_scored
                for key, values in [(stage, image), (stage + "_pred", masks)]:
                    arrays.update(
                        {f"{key}_{i}_{v}": a for i, s in enumerate(values) for v, a in s.items()}
                    )
                sources[stage] = dict(path=str(image_path), sha256=source["sha256"])
                sources[stage + "_pred"] = dict(
                    path=str(mask_path),
                    sha256=row.prediction_sha256,
                    model="fine-tuned CPSAM",
                    input=stage,
                    eligible_labels=mids,
                )
                limits[stage] = np.percentile(
                    np.stack([s["xy"] for s in image]), [1, 99.5 if figure == 2 else 99.7]
                ).tolist()
                stage_scores[stage] = dict(
                    ap50=float(row.ap50),
                    recall05=float(row.recall05),
                    n_reference=int(row.n_reference),
                    n_prediction_scored=int(row.n_prediction_scored),
                )
                print(rid, stage, "source/score hashes verified", flush=True)
            target = output / (rid + ".npz")
            np.savez_compressed(target, **arrays)
            with np.load(target, allow_pickle=False) as check:
                assert all(np.array_equal(a, check[k]) for k, a in arrays.items())
            info.update(
                figure=figure,
                power=power,
                sections=sections,
                sources=sources,
                image_limits=limits,
                nuclear_or_cell_cp=0 if figure == 2 else -6,
                stage_scores=stage_scores,
                source_selection_metadata_sha256=digest(oldmeta),
                selection=(
                    "Same scenes and shallow/deep native sections as Figures 2/3; "
                    "no performance-based selection."
                ),
                contours=(
                    "Native single-plane boundaries after identical full-volume "
                    "size/border eligibility; no projection."
                ),
            )
            result["examples"][rid] = dict(
                asset=target.name,
                asset_sha256=digest(target),
                bytes=target.stat().st_size,
                metadata=info,
            )
            (output / "metadata.json").write_text(json.dumps(result, indent=2) + "\n")
            print("Staged", rid, target.stat().st_size, "bytes", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=archive_path(
            "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_figure4_ablation_20260923"
        ),
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/figure4_overlays")
    args = parser.parse_args()
    stage_path = args.root / "provenance/stage_inputs.json"
    inputs = json.loads(stage_path.read_text())

    def published_source(figure, rid, stage, info):
        if stage in ("raw", "restored"):
            return info["sources"][stage]
        channel = 1 if figure == 2 else 0
        matching = [
            v
            for v in inputs
            if v["stack"] == rid and v["stage"] == stage and v["channel"] == channel
        ]
        assert len(matching) == 1
        return matching[0]

    stage_examples(
        ROOT / "data/figure4_ablation_2026-09-23/stack_scores.csv",
        [
            (2, ROOT / "data/figure2_matched/metadata.json"),
            (3, ROOT / "data/figure3_matched_review/metadata.json"),
        ],
        published_source,
        args.output,
        stage_manifest_sha256=digest(stage_path),
    )
    print(
        "Complete: four scenes, four preprocessing stages, two native depths, XY/XZ/YZ.", flush=True
    )


if __name__ == "__main__":
    main()
