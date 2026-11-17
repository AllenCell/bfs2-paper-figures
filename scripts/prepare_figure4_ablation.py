"""Prepare a separate, matched four-stage ablation using completed endpoints.

The frozen benchmark workers run only the missing BR and BR+attenuation stages.
Raw/restored masks and the restored cpdino reference are never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from bfs_figures.library.data_locations import archive_path

STAGES = {"br": "BROffsetCorrected_Crop", "br_atten": "BROffsetCorrected_AttenuationCorrected_Crop"}
MODELS = ("cpsam", "cpdino")
CASE_PARAMETERS = ("seg_roi_enable", "seg_flow_enable_percentile_stretch")
SOFTWARE = archive_path(
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
    "annotations/dev/BFS_cell_fragment_harmonization/BFS"
)
"""The BFS checkout the benchmark workers ran, as archived."""


def local(value):
    value = str(value).replace("\\", "/")
    return (
        Path("/mnt/" + value[0].lower() + value[2:])
        if len(value) > 1 and value[1] == ":"
        else Path(value)
    )


def digest(path):
    h = hashlib.sha256()
    with local(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def scientific_parameters(params):
    # GPU placement and destinations do not change the inference protocol.
    return {
        k: str(v).replace("\\", "/").lower()
        for k, v in params.items()
        if k.startswith("seg_") and not any(x in k for x in ("gpu", "output"))
    }


def endpoint(source, record, model, condition):
    variant = "nuclei" if record["figure"] == 2 else "cell_by_nuclei_expand"
    receipt = (
        source / "analysis/cases" / record["id"] / model / condition / variant / "complete.json"
    )
    score = json.loads(receipt.read_text())
    prediction = local(score["prediction_path"])
    csv_path = prediction.parent / "processing_parameters.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        params = {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}
    return dict(
        stack=record["id"],
        model=model,
        input=condition,
        prediction_path=str(prediction),
        prediction_sha256=score["prediction_sha256"],
        source_score_receipt=str(receipt),
        source_score_sha256=digest(receipt),
        parameter_csv=str(csv_path),
        parameter_sha256=digest(csv_path),
        protocol=score["protocol"],
        params=params,
    )


def inspect_input(row):
    path = local(row["path"])
    with tifffile.TiffFile(path) as f:
        assert list(f.series[0].shape) == row["shape_zyx"], path
        assert f.series[0].dtype == np.dtype("uint16"), path
        row["dtype"] = str(f.series[0].dtype)
    row["sha256"] = digest(path)
    row["bytes"] = path.stat().st_size
    return row


def check_alignment(record, inputs):
    """Check actual pixels across stages at three interior planes per channel."""
    evidence = []
    for channel in [1] if record["figure"] == 2 else [0, 1]:
        raw_key = (
            "raw_image" if record["figure"] == 2 else ("h2b_raw" if channel == 1 else "caax_raw")
        )
        raw = local(record["layers"][raw_key]["path"])
        paths = [raw] + [local(inputs[(record["id"], stage, channel)]["path"]) for stage in STAGES]
        raw_planes, br_planes = [], []
        zs = sorted(set(int((record["shape_zyx"][0] - 1) * f) for f in [0.25, 0.5, 0.75]))
        for z in zs:
            planes = [tifffile.imread(p, key=z).astype(np.float64) for p in paths]
            assert all(p.shape == tuple(record["shape_zyx"][1:]) for p in planes)
            raw_planes.append(planes[0])
            br_planes.append(planes[1])
            pairs = [
                float(np.corrcoef(planes[i].ravel(), planes[i + 1].ravel())[0, 1]) for i in [0, 1]
            ]
            assert np.isfinite(pairs).all(), (record["id"], channel, z, pairs)
            evidence.append(
                dict(
                    stack=record["id"],
                    channel=channel,
                    z=z,
                    raw_br_correlation=pairs[0],
                    br_atten_correlation=pairs[1],
                )
            )
        raw_array, br_array = np.array(raw_planes), np.array(br_planes)
        usable = np.all((br_array > 2) & (raw_array < 65535), axis=0)
        assert usable.sum() >= 100, (record["id"], channel, "Too few unclipped pixels")
        spread = np.ptp((raw_array - br_array)[:, usable], axis=0)
        # Subtraction must remove the same XY camera pattern at each z plane.
        # Unlike image correlation this remains valid in weak, noisy images.
        assert spread.max() <= 1, (record["id"], channel, float(spread.max()))
        for row in evidence[-len(zs) :]:
            row["camera_offset_z_spread_max_adu"] = float(spread.max())
            row["unclipped_xy_pixels"] = int(usable.sum())
    return evidence


def patch_worker(source, replacements):
    for before, after in replacements:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    return source


def prepare(source, destination):
    assert not (destination / "study.json").exists(), (
        "Use existing prepared study or a fresh destination"
    )
    study = json.loads((source / "study.json").read_text())
    expected = json.loads((source / "provenance/source_hashes.json").read_text())
    for relative, checksum in expected.items():
        assert digest(SOFTWARE / relative) == checksum, relative
    records = [r for fig in [2, 3] for r in study[f"figure{fig}"]["records"]]
    endpoints = []
    by_endpoint = {}
    inputs = []
    for record in records:
        root = Path(
            str(local(record["layers"]["h2b_denoised"]["path"]))
            .split("/Training/")[0]
            .split("/preprocessed/")[0]
        )
        for stage, folder in STAGES.items():
            for channel in [1] if record["figure"] == 2 else [0, 1]:
                inputs.append(
                    dict(
                        stack=record["id"],
                        stage=stage,
                        channel=channel,
                        path=str(
                            root
                            / "preprocessed"
                            / folder
                            / record["scene"]
                            / f"{record['scene']}_C{channel}_T0001.tif"
                        ),
                        shape_zyx=record["shape_zyx"],
                    )
                )
        for model in MODELS:
            pair = [endpoint(source, record, model, condition) for condition in ["raw", "restored"]]
            assert scientific_parameters(pair[0]["params"]) == scientific_parameters(
                pair[1]["params"]
            ), (record["id"], model)
            endpoints.extend(pair)
            for case in pair:
                by_endpoint[(record["id"], model, case["input"])] = case
    assert len(inputs) == 300 and len(endpoints) == 400
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "preparation_status.json", dict(state="hashing_inputs", inputs=len(inputs)))
    with ThreadPoolExecutor(4) as pool:
        inputs = list(pool.map(inspect_input, inputs))
    index = {(r["stack"], r["stage"], r["channel"]): r for r in inputs}
    write(destination / "provenance/stage_inputs.json", inputs)
    write(destination / "preparation_status.json", dict(state="checking_alignment"))
    with ThreadPoolExecutor(4) as pool:
        alignment = list(pool.map(lambda r: check_alignment(r, index), records))
    write(
        destination / "provenance/stage_alignment.json",
        [row for group in alignment for row in group],
    )
    weak = [r for group in alignment for r in group if r["br_atten_correlation"] < 0.98]
    assert not weak, f"Review stage coordinate/intensity discrepancies before inference: {weak}"
    # The inference code is a frozen copy of the exact endpoint workers. Only
    # stage selection, source hashes and the two registered scene corrections change.
    nuc = (source / "run_nuclear_benchmark.py").read_text()
    nuc = patch_worker(
        nuc,
        [
            (
                '        dest = root / "runs" / record["id"]',
                '        params.update(record["inference_parameter_overrides"])\n'
                '        dest = root / "runs" / record["id"]',
            ),
            (
                '        key = "raw_image" if project["input_condition"] == "raw" '
                'else "h2b_denoised"',
                '        key = "ablation_h2b"',
            ),
            (
                '        source = local(record["layers"][key]["path"])',
                '        source = local(record["layers"][key]["path"])\n'
                '        assert digest(source) == record["layers"][key]["sha256"]',
            ),
        ],
    )
    cell = (source / "publication_caax_worker.py").read_text()
    cell = patch_worker(
        cell,
        [
            (
                "        h2b, caax = input_paths(project, record)",
                '        params.update(record["inference_parameter_overrides"])\n'
                '        h2b, caax = (local(record["layers"][key]["path"]) '
                'for key in ["ablation_h2b", "ablation_caax"])\n'
                '        for key, path in [("ablation_h2b", h2b), ("ablation_caax", caax)]:\n'
                '            assert digest(path) == record["layers"][key]["sha256"]',
            ),
        ],
    )
    for name, text in [
        ("run_nuclear_benchmark.py", nuc),
        ("publication_caax_worker.py", cell),
        ("run_final_benchmark.py", (source / "run_final_benchmark.py").read_text()),
    ]:
        (destination / name).write_text(text)
        original = destination / "provenance/original_workers" / name
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes((source / name).read_bytes())
    jobs = []
    weights = {}
    for figure in [2, 3]:
        selected = sorted((r for r in records if r["figure"] == figure), key=lambda r: r["id"])
        template = json.loads(
            (source / f"jobs/F{figure}_cpsam_restored_00/project.json").read_text()
        )
        for model in MODELS:
            first = by_endpoint[(selected[0]["id"], model, "restored")]
            model_path = first["params"]["seg_model_nuc" if figure == 2 else "seg_model_cyto"]
            weights[model_path] = digest(model_path)
            if figure == 3:
                guide = first["params"]["seg_model_nuc"]
                weights[guide] = digest(guide)
            for stage in STAGES:
                for start in range(0, 50, 10):
                    batch = copy.deepcopy(selected[start : start + 10])
                    jobid = f"F{figure}_{model}_{stage}_{start:02d}"
                    root = destination / "jobs" / jobid
                    for d in ["logs", "provenance"]:
                        (root / d).mkdir(parents=True, exist_ok=True)
                    params = copy.deepcopy(first["params"])
                    for record in batch:
                        case = by_endpoint[(record["id"], model, "restored")]
                        actual = scientific_parameters(case["params"])
                        baseline = scientific_parameters(params)
                        delta = {
                            k
                            for k in set(actual) | set(baseline)
                            if actual.get(k) != baseline.get(k)
                        }
                        assert delta <= set(CASE_PARAMETERS), (record["id"], delta)
                        record["inference_parameter_overrides"] = {
                            k: case["params"][k] for k in CASE_PARAMETERS
                        }
                        for channel, key in [(1, "ablation_h2b"), (0, "ablation_caax")]:
                            if channel == 0 and figure == 2:
                                continue
                            record["layers"][key] = copy.deepcopy(
                                index[(record["id"], stage, channel)]
                            )
                    project = dict(
                        base_params=params,
                        models={model: model_path},
                        model_sha256={model: weights[model_path]},
                        records=batch,
                        engine_cache_root=template["engine_cache_root"],
                        input_condition=stage,
                        publication_protocol=template["publication_protocol"],
                        experiment=dict(anisotropy=3.09, thresholds=[-6], control_anisotropy=None),
                        ablation=dict(
                            stage=stage,
                            source_study=str(source),
                            reference="fixed restored fine-tuned cpdino",
                        ),
                    )
                    write(root / "project.json", project)
                    # Interleave compartments/models so both start early; each GPU
                    # claims exactly one complete job before claiming the next.
                    priority = (
                        start * 10
                        + (0 if stage == "br" else 4)
                        + (figure - 2)
                        + MODELS.index(model) * 2
                    )
                    jobs.append(
                        dict(
                            id=jobid,
                            figure=figure,
                            kind="nuclei" if figure == 2 else "caax",
                            model=model,
                            condition=stage,
                            project=str(root),
                            records=[r["id"] for r in batch],
                            priority=priority,
                            cases=len(batch),
                            reused=0,
                        )
                    )
    for directory in ["claims", "finished", "logs"]:
        (destination / directory).mkdir(exist_ok=True)
    write(destination / "provenance/source_hashes.json", expected)
    write(destination / "provenance/checkpoint_hashes.json", weights)
    write(
        destination / "provenance/reused_endpoints.json",
        [{k: v for k, v in r.items() if k != "params"} for r in endpoints],
    )
    write(
        destination / "provenance/runtime_hashes.json",
        {p.name: digest(p) for p in destination.glob("*.py")},
    )
    write(destination / "carryover_workers.json", {"cpsam": None, "cpdino": None})
    write(
        destination / "study.json",
        dict(
            scope="Figure 4 H2B and CAAX matched four-stage ablation",
            jobs=jobs,
            source_study=str(source),
            figure2=study["figure2"],
            figure3=study["figure3"],
            expected_new_cases=400,
            reused_endpoint_cases=400,
            reference=(
                "Each scene's completed restored fine-tuned cpdino prediction; "
                "self-control is not independent accuracy."
            ),
        ),
    )
    (destination / "INPUTS_COMPLETE").write_text(
        "400 missing-stage cases, 400 reused endpoint cases.\n"
    )
    write(
        destination / "preparation_status.json",
        dict(
            state="ready",
            jobs=len(jobs),
            new_cases=400,
            reused_cases=400,
            stage_input_files=len(inputs),
            matched_shapes=300,
            alignment_plane_checks=450,
        ),
    )
    print(json.dumps(dict(state="ready", jobs=len(jobs), new_cases=400, reused_cases=400)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=archive_path(
            "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/inputs/BFS_final_figures_20260921"
        ),
    )
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination)
