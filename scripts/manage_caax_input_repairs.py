"""Register paired CAAX ROI repairs without changing references or initial outputs."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from functools import lru_cache
from pathlib import Path

from score_matched_benchmark import digest, local, validate_repair_scope, write_json

MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
VARIANTS = {"before": "cell_before_harmonization", "cell_by_nuclei_expand": "cell"}


def primary(study, stack, model, condition):
    return next(
        j
        for j in study["jobs"]
        if not j.get("diagnostic")
        and j["figure"] == 3
        and j["model"] == model
        and j["condition"] == condition
        and stack in j["records"]
    )


def result_path(project, stack, model):
    return local(project) / "runs" / model / stack / "a3.09_p-6_normal/result.json"


def preserve(root, stack, model, condition, variant):
    suffix = Path(stack) / model / condition / variant
    src = root / "analysis/cases" / suffix
    dst = root / "diagnostics/review/baseline/analysis/cases" / suffix
    if not dst.exists() and (src / "complete.json").exists():
        shutil.copytree(src, dst)
    return dst / "complete.json"


def validate_identity(old, new, baseline, corrected, old_project, new_project):
    assert old["state"] == new["state"] == "complete"
    for key in ["stack", "model", "input_condition", "anisotropy", "threshold", "inverted"]:
        assert old[key] == new[key], key
    assert {k: local(v) for k, v in old["input_paths"].items()} == {
        k: local(v) for k, v in new["input_paths"].items()
    }, "source images differ"
    assert baseline["models"] == corrected["models"], "model paths differ"
    assert baseline["model_sha256"] == corrected["model_sha256"], "checkpoint hashes differ"
    a, b = baseline["base_params"], corrected["base_params"]
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"seg_roi_enable"}
    assert str(a["seg_roi_enable"]).lower() == "true"
    assert str(b["seg_roi_enable"]).lower() == "false"
    assert baseline["input_condition"] == corrected["input_condition"] == old["input_condition"]
    assert baseline["experiment"] == corrected["experiment"], "experiment controls differ"
    assert set(corrected["publication_protocol"]["controlled_changes"]) == {"seg_roi_enable"}
    for role in ["nuclei", "cell"]:
        receipts = [
            json.loads((local(p) / "provenance" / f"{old['model']}_{role}_engine.json").read_text())
            for p in [old_project, new_project]
        ]
        for key in ["weights_sha256", "backbone", "input_channels", "engine"]:
            assert receipts[0][key] == receipts[1][key], (role, key)
        assert receipts[1]["engine"] == "TRTEngineModule"
    # Actual cropped/normalized arrays and derived cell iteration counts can change
    # when the input volume changes; the fixed source parameters must not change.


@lru_cache(maxsize=32)
def source_hash(path, size, mtime_ns):
    return digest(path)


def source_fingerprints(receipt, record):
    rows = []
    for channel, name in receipt["input_paths"].items():
        path = local(name)
        layer = record["layers"][
            f"{channel}_{'raw' if receipt['input_condition'] == 'raw' else 'denoised'}"
        ]
        assert path == local(layer["path"])
        stat = path.stat()
        if "bytes" in layer:
            assert stat.st_size == layer["bytes"]
        if "mtime_ns" in layer:
            assert abs(stat.st_mtime_ns - layer["mtime_ns"]) <= 1000
        sha = source_hash(str(path), stat.st_size, stat.st_mtime_ns)
        if "sha256" in layer:
            assert sha == layer["sha256"]
        rows.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha))
    return rows


def select_correction(repair, original_path, original, baseline):
    validate_repair_scope(repair, original["stack"], figure=3)
    assert digest(original_path) == repair["original_receipt_sha256"]
    corrected_path = local(repair["corrected_receipt"])
    assert digest(corrected_path) == repair["corrected_receipt_sha256"]
    new = json.loads(corrected_path.read_text())
    spec_path = local(repair["corrected_project"]) / "project.json"
    assert digest(spec_path) == repair["corrected_project_sha256"]
    spec = json.loads(spec_path.read_text())
    validate_identity(
        original, new, baseline, spec, repair["original_project"], repair["corrected_project"]
    )
    for entry in repair["source_files"]:
        p = local(entry["path"])
        stat = p.stat()
        assert source_hash(str(p), stat.st_size, stat.st_mtime_ns) == entry["sha256"]
    return (
        new,
        corrected_path,
        {**spec["publication_protocol"], "diagnostic_only": False, "benchmark_correction": repair},
    )


def queue(root, stack="F3-L-S14"):
    path = root / "study.json"
    initial_study = path.read_bytes()
    study = json.loads(initial_study)
    assert not any(j.get("caax_input_repair") and stack in j["records"] for j in study["jobs"])
    tag = stack.removeprefix("F3-").replace("-", "")
    source = root / "diagnostics/caax_roi_repairs" / f"{stack}_evidence.json"
    original_evidence = json.loads(source.read_text())
    trigger = preserve(root, stack, "cpsam", "restored", "before")
    initial = json.loads(trigger.read_text())
    assert initial["n_prediction_scored"] == 0 and original_evidence["centroids_inside"] == 0
    assert initial["n_reference"] == original_evidence["n_reference"]
    evidence = dict(
        stack=stack,
        figure=3,
        scope="all_models_both_inputs_for_scene",
        models=list(MODELS),
        inputs=["raw", "restored"],
        n_reference=initial["n_reference"],
        centroids_inside=0,
        trigger_score=str(trigger),
        trigger_score_sha256=digest(trigger),
        reference_sha256=initial["reference_sha256"],
        original_failure_evidence=str(source),
        original_failure_evidence_sha256=digest(source),
        reason=(
            "Empty restored cell masks follow a crop excluding all retained reference centroids. "
            "Disable ROI for every model and both inputs in this scene, irrespective of AP. "
            "Keep normalization, other source parameters and reference labels unchanged."
        ),
    )
    evidence_path = root / "diagnostics/caax_roi_repairs" / f"{stack}_paired_scope.json"
    write_json(evidence_path, evidence)
    added = []
    for model in MODELS:
        for condition in ["restored", "raw"]:
            existing = next(
                (j for j in study["jobs"] if j["id"] == f"D_F3_{tag}_{model}_{condition}_no_roi"),
                None,
            )
            if existing:
                existing.update(caax_input_repair=True, failure_evidence=str(evidence_path))
                continue
            original = primary(study, stack, model, condition)
            spec = copy.deepcopy(
                json.loads((local(original["project"]) / "project.json").read_text())
            )
            spec["records"] = [r for r in spec["records"] if r["id"] == stack]
            assert len(spec["records"]) == 1
            old = spec["base_params"]["seg_roi_enable"]
            assert str(old).lower() == "true"
            spec["base_params"]["seg_roi_enable"] = "false"
            spec["publication_protocol"].update(
                diagnostic_only=True,
                controlled_changes={"seg_roi_enable": {"baseline": old, "diagnostic": "false"}},
                input_failure_evidence=str(evidence_path),
                normalization_note=(
                    "Only ROI detection disabled; both percentile stretches unchanged."
                ),
            )
            name = f"D_F3_{tag}_{model}_{condition}_no_roi"
            project = root / "diagnostics" / name
            assert not project.exists()
            (project / "logs").mkdir(parents=True)
            (project / "provenance").mkdir()
            write_json(project / "project.json", spec)
            added.append(
                dict(
                    id=name,
                    figure=3,
                    model=model,
                    condition=condition,
                    project=str(project),
                    records=[stack],
                    priority=-700 + len(added),
                    cases=1,
                    reused=0,
                    kind="caax",
                    diagnostic=True,
                    caax_input_repair=True,
                    failure_evidence=str(evidence_path),
                )
            )
    shutil.copy2(
        path, root / "provenance" / f"study_before_caax_scene_repair_{time.time_ns()}.json"
    )
    study["jobs"].extend(added)
    assert path.read_bytes() == initial_study, (
        "Study changed concurrently; preserve both registries"
    )
    write_json(path, study)
    write_json(
        root / "diagnostics/caax_roi_repairs" / f"{stack}_scene_jobs.json",
        [j for j in study["jobs"] if j.get("caax_input_repair") and stack in j["records"]],
    )
    print(f"Reusing both CPSAM controls; queued {len(added)} additional paired scene repairs.")


def register(root, quiet=False):
    path = root / "study.json"
    study = json.loads(path.read_text())
    replacements = study.setdefault("validated_replacements", {})
    added, pending = [], []
    for job in [j for j in study["jobs"] if j.get("caax_input_repair")]:
        project = local(job["project"])
        spec = json.loads((project / "project.json").read_text())
        for stack in job["records"]:
            model, condition = job["model"], job["condition"]
            key = f"{stack}/{model}/{condition}"
            if key in replacements:
                continue
            original_job = primary(study, stack, model, condition)
            original_project = local(original_job["project"])
            original_path = result_path(original_project, stack, model)
            corrected_path = result_path(project, stack, model)
            initial_paths = {v: preserve(root, stack, model, condition, v) for v in VARIANTS}
            probes = {
                v: root
                / "diagnostics/review/jobs"
                / job["id"]
                / "analysis/cases"
                / key
                / v
                / "complete.json"
                for v in VARIANTS
            }
            if not all(
                p.exists()
                for p in [original_path, corrected_path, *initial_paths.values(), *probes.values()]
            ):
                pending.append(key)
                continue
            old, new = [json.loads(p.read_text()) for p in [original_path, corrected_path]]
            baseline = json.loads((original_project / "project.json").read_text())
            validate_identity(old, new, baseline, spec, original_project, project)
            for variant, file_key in VARIANTS.items():
                a, b = [
                    json.loads(p.read_text()) for p in [initial_paths[variant], probes[variant]]
                ]
                assert a["prediction_sha256"] == old["files"][file_key]["sha256"]
                assert b["prediction_sha256"] == new["files"][file_key]["sha256"]
                assert b["reference_sha256"] == a["reference_sha256"]
                assert b["n_prediction_scored"] > 0, "Corrected CAAX mask still empty"
            record = next(r for r in study["figure3"]["records"] if r["id"] == stack)
            evidence = local(job["failure_evidence"])
            repair = dict(
                figure=3,
                variants=VARIANTS,
                corrected_receipt=str(corrected_path),
                corrected_receipt_sha256=digest(corrected_path),
                original_receipt=str(original_path),
                original_receipt_sha256=digest(original_path),
                original_project=str(original_project),
                corrected_project=str(project),
                corrected_project_sha256=digest(project / "project.json"),
                failed_scores={v: str(p) for v, p in initial_paths.items()},
                repair_scope="all_models_both_inputs_for_scene",
                failure_evidence=str(evidence),
                failure_evidence_sha256=digest(evidence),
                source_files=source_fingerprints(new, record),
                reason=json.loads(evidence.read_text())["reason"],
            )
            validate_repair_scope(repair, stack, figure=3)
            replacements[key] = repair
            added.append(key)
    if added:
        shutil.copy2(
            path, root / "provenance" / f"study_before_caax_registration_{time.time_ns()}.json"
        )
        write_json(path, study)
    write_json(
        root / "diagnostics/caax_roi_repairs/registration_status.json",
        dict(
            added=added,
            pending=pending,
            registered=sum(v.get("figure") == 3 for v in replacements.values()),
            updated=time.time(),
        ),
    )
    if added or not quiet:
        print(f"Registered {len(added)} CAAX repairs; {len(pending)} pending.", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["queue", "register"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stack", default="F3-L-S14")
    a = p.parse_args(argv)
    if a.action == "queue":
        queue(a.root, a.stack)
    else:
        register(a.root)


if __name__ == "__main__":
    main()
