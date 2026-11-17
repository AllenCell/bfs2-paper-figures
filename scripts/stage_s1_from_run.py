"""Stage Figure S1's ``platform_examples`` files from a BFS run folder (``bfs_run``).

S1 draws one TOM20 acquisition at T0001. The run names three rows, all cohort ``S1``:

    preprocess,S1,,,<project>
        preprocessed/ Raw_Crop C0, LabelFree_Crop C2/C3 and the denoised C1;
        configs/detected_crops.csv
    segment,S1,cpdino,label_free,<project>
        segmented/LabelFree_Crop_3d_flows C2/C3 masks, and the receipt in
        performance_reports/provenance_run/<scene>/ of the run that wrote them
    segment,S1,megaseg,restored,<project>
        segmented/structure_megaseg_denoised/<scene>/ as scripts/run_tom20_megaseg.py writes
        it (mask and first_timepoint_receipt.json), with the denoised C1 and the Nellie labels
        it ran beside under preprocessed/

The figures repo's own staging code (``stage_figure1_examples.stage_structures`` and
``stage_tom20_label_free.stage_label_free``) writes the TOM20 assets and
``tom20_label_free.json`` into ``<out>/platform_examples/``. ``metadata.json`` is shared with
Figure 1: its ``tom20_denoised``, ``megaseg`` and ``nellie`` entries are replaced, in place, by
the run's, and every other entry (Figure 1's fluorescence, label-free and restoration examples,
whose projects are not in this route) is kept from ``data/platform_examples/metadata.json``, as
the repository's partial stagers already do. Called by ``scripts/stage_from_run.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

from stage_figure1_examples import DEST, digest, stage_structures
from stage_tom20_label_free import CHANNELS, stage_label_free

from bfs_figures.library.bfs_run import BfsRunError, HandoffRow, Project, resolve

FIGURES = ["supp_figure_1"]
DATASET = "platform_examples"
COHORT = "S1"
SCENE_INDEX = 0
DENOISED = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
LABEL_FREE = "LabelFree_Crop"
STRUCTURES = ("tom20_denoised", "megaseg", "nellie")
"""The metadata.json entries this stager owns, in the order stage_structures returns them."""


def one_project(rows: list[HandoffRow], role: str, model: str = "", input: str = "") -> Project:
    projects = resolve(rows, role, COHORT, model, input)
    if SCENE_INDEX not in projects:
        raise BfsRunError(
            f"{role} {COHORT} {model} {input}: no project selects scene {SCENE_INDEX}"
        )
    return projects[SCENE_INDEX]


def segmentation_receipt(project: Project, scene: str) -> tuple[Path, list[str]]:
    """The newest successful receipt whose input overrides are this scene's C2/C3 T0001 of
    the ``LabelFree_Crop`` chain (the run's own absolute paths, so only their last three parts
    are compared)."""
    folder = project.path / "performance_reports/provenance_run" / scene
    wanted = {
        "nuclei_input_override": (LABEL_FREE, scene, f"{scene}_C2_T0001.tif"),
        "cyto_input_override": (LABEL_FREE, scene, f"{scene}_C3_T0001.tif"),
    }
    found = []
    for path in sorted(folder.glob("provenance_segmentation_run_*.json")):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        params = receipt.get("request_params") or {}
        if receipt.get("success") and all(
            Path(str(params.get(k) or "").replace("\\", "/")).parts[-3:] == v
            for k, v in wanted.items()
        ):
            found.append(path)
    if not found:
        raise BfsRunError(
            f"{folder}: no successful segmentation receipt with input overrides "
            f"{sorted('/'.join(v) for v in wanted.values())}"
        )
    notes = (
        [f"{len(found)} receipts segment {scene} T0001; using the newest, {found[-1].name}"]
        if len(found) > 1
        else []
    )
    return found[-1], notes


def with_asset_hash(entry: dict, destination: Path) -> dict:
    """``asset_sha256`` before the overview/detail views, where metadata.json keeps it."""
    views = {k: entry[k] for k in ("overview", "detail")}
    head = {k: v for k, v in entry.items() if k not in views}
    return {**head, "asset_sha256": digest(destination / entry["asset"]), **views}


def merge_metadata(base: dict, entries: list[dict]) -> tuple[dict, list[str]]:
    """``base`` with the structure entries replaced in place; also the ids kept from base."""
    by_id = {e["id"]: e for e in entries}
    ids = [e["id"] for e in base["examples"]]
    missing = sorted(set(by_id) - set(ids))
    if missing:
        raise BfsRunError(f"data/{DATASET}/metadata.json has no entries {missing} to replace")
    merged = dict(base, examples=[by_id.get(e["id"], e) for e in base["examples"]])
    return merged, [i for i in ids if i not in by_id]


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write S1's platform_examples files under ``out``; return what STAGE.json records."""
    pre = one_project(rows, "preprocess")
    labels = one_project(rows, "segment", "cpdino", "label_free")
    megaseg = one_project(rows, "segment", "megaseg", "restored")
    scene = pre.scenes()[SCENE_INDEX]
    for p in (labels, megaseg):
        if p.scenes()[SCENE_INDEX] != scene:
            raise BfsRunError(
                f"{p.path}: scene {SCENE_INDEX} is {p.scenes()[SCENE_INDEX]}, not {scene}"
            )
    if labels.mask_folder().name != f"{LABEL_FREE}_3d_flows":
        raise BfsRunError(
            f"{labels.path}: masks are in {labels.mask_folder().name}, not {LABEL_FREE}_3d_flows"
        )
    for _, channel, folder, compartment in CHANNELS:
        if not compartment:
            continue
        image = pre.image(folder, scene, channel)
        used = labels.path / "preprocessed" / folder / scene / image.name
        if used.resolve() != image.resolve() and (
            not used.is_file() or digest(used) != digest(image)
        ):
            raise BfsRunError(
                f"{labels.path}: the label-free masks were not segmented from {pre.path.name}'s "
                f"{folder} C{channel} T0001 ({used.relative_to(labels.path)} is missing or differs)"
            )
    denoised = pre.image(DENOISED, scene, 1)
    beside = megaseg.path / "preprocessed" / DENOISED / scene / denoised.name
    if not beside.is_file() or digest(beside) != digest(denoised):
        raise BfsRunError(
            f"{megaseg.path}: MegaSeg did not run on {pre.path.name}'s denoised C1 T0001 "
            f"({beside.relative_to(megaseg.path)} is missing or differs)"
        )
    receipt, notes = segmentation_receipt(labels, scene)
    target = out / DATASET
    target.mkdir(parents=True)
    entries = [
        with_asset_hash(e, target)
        for e in stage_structures(megaseg.path, destination=target, stack=scene)
    ]
    assert [e["id"] for e in entries] == list(STRUCTURES)
    stage_label_free(
        entries[0],
        scene=scene,
        images={key: pre.image(folder, scene, channel) for key, channel, folder, _ in CHANNELS},
        masks={key: labels.mask(scene, channel) for key, channel, _, c in CHANNELS if c},
        receipt_path=receipt,
        crops_path=pre.path / "configs/detected_crops.csv",
        destination=target,
    )
    base = json.loads((DEST / "metadata.json").read_text(encoding="utf-8"))
    metadata, kept = merge_metadata(base, entries)
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    notes.append(
        f"metadata.json: {', '.join(STRUCTURES)} from the run; {len(kept)} Figure 1 entries kept "
        f"from data/{DATASET}/metadata.json ({', '.join(kept)})"
    )
    notes.append(
        "nellie_*.npz read the Nellie labels the MegaSeg project carries; the Nellie run is not "
        "a BFS stage and is unrecorded, so they are the published labels, not a rerun"
    )
    for note in notes:
        print(f"note: {note}", flush=True)
    return dict(figures=FIGURES, datasets=[DATASET], notes=notes)
