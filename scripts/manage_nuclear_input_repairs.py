"""Queue and register paired, scene-wide repairs for documented nuclear ROI failures.

These are input controls, never reference or score-filter edits. Both inputs and
all four models are scheduled irrespective of AP. Original predictions are kept.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import pandas as pd
from score_matched_benchmark import digest, local, validate_repair_scope, write_json

MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
CHANGES = ("seg_roi_enable", "seg_flow_enable_percentile_stretch")


def primary(study, stack, model, condition):
    return next(
        j
        for j in study["jobs"]
        if not j.get("diagnostic")
        and j["figure"] == 2
        and j["model"] == model
        and j["condition"] == condition
        and stack in j["records"]
    )


def preserve_score(root, stack, model, condition):
    suffix = Path(stack) / model / condition / "nuclei"
    target = root / "diagnostics/review/baseline/analysis/cases" / suffix
    source = root / "analysis/cases" / suffix
    if not target.exists() and (source / "complete.json").exists():
        shutil.copytree(source, target)
    return target / "complete.json"


def failure_evidence(root, study, stack):
    job = primary(study, stack, "cpsam", "restored")
    project = local(job["project"])
    receipt = project / "runs" / stack / "result.json"
    result = json.loads(receipt.read_text())
    score = preserve_score(root, stack, "cpsam", "restored")
    scored = json.loads(score.read_text())
    assert scored["n_reference"] > 0
    assert scored["prediction_sha256"] == result["files"]["nuclei"]["sha256"]
    stem = local(result["input_path"]).stem
    matches = list(project.glob(f"*/PreprocessCrops/{stem}_nuclei_3d_flows_masks_metadata.json"))
    assert len(matches) == 1
    metadata = json.loads(matches[0].read_text())
    record = next(r for r in study["figure2"]["records"] if r["id"] == stack)
    ref = pd.read_csv(root / "analysis/reference" / stack / "objects.csv")
    ref = ref[ref.retained]
    z0, z1 = [v * metadata["downsample"] * record["spacing_zyx_um"][0] for v in metadata["roi"][:2]]
    inside = int(ref.z_um.between(z0, z1, inclusive="left").sum())
    assert len(ref) == scored["n_reference"]
    legacy_empty = scored["n_prediction_scored"] == 0 and inside / len(ref) <= 0.05
    severe = inside / len(ref) <= 0.10 and scored["n_prediction_scored"] / len(ref) <= 0.10
    assert legacy_empty or severe, "No documented empty/severely truncated ROI failure"
    evidence = dict(
        stack=stack,
        figure=2,
        trigger_model="cpsam",
        trigger_input="restored",
        trigger_score=str(score),
        trigger_score_sha256=digest(score),
        original_receipt=str(receipt),
        original_receipt_sha256=digest(receipt),
        roi_metadata=str(matches[0]),
        roi_metadata_sha256=digest(matches[0]),
        roi_z_um=[z0, z1],
        n_reference=len(ref),
        centroids_inside=inside,
        fraction_centroids_inside=inside / len(ref),
        reference_sha256=scored["reference_sha256"],
        scope="all_models_both_inputs_for_scene",
        models=list(MODELS),
        inputs=["raw", "restored"],
        reason=(
            "The restored ROI excludes at least 95% of retained reference centroids "
            "and yields zero eligible predictions. Apply the established full-volume, "
            "Cellpose-normalized input repair to every model and both inputs for this "
            "scene, irrespective of AP."
        ),
    )
    if not legacy_empty:
        evidence.update(
            failure_kind="severe_roi_truncation_v1",
            n_prediction_scored=scored["n_prediction_scored"],
            fraction_predictions_to_references=scored["n_prediction_scored"] / len(ref),
            reason=(
                "The restored ROI excludes at least 90% of retained reference centroids "
                "and eligible predictions number at most 10% of references. Apply the "
                "established full-volume, Cellpose-normalized input repair to every model "
                "and both inputs for this scene, irrespective of AP. This nonempty "
                "failure class is recorded separately from the earlier zero-output rule."
            ),
        )
    target = root / "diagnostics/nuclear_input_repairs" / f"{stack}_evidence.json"
    if target.exists():
        assert json.loads(target.read_text()) == evidence
    else:
        write_json(target, evidence)
    return target


def queue(root, stacks):
    path = root / "study.json"
    study = json.loads(path.read_text())
    evidence = {rid: failure_evidence(root, study, rid) for rid in stacks}
    jobs = []
    for model in MODELS:
        for condition in ["restored", "raw"]:
            name = f"D_F2_{'_'.join(r[-3:] for r in stacks)}_{model}_{condition}_input_repair"
            assert not any(j["id"] == name for j in study["jobs"]), name
            source = primary(study, stacks[0], model, condition)
            project = copy.deepcopy(
                json.loads((local(source["project"]) / "project.json").read_text())
            )
            project["records"] = [r for r in study["figure2"]["records"] if r["id"] in stacks]
            before = dict(project["base_params"])
            project["base_params"].update({k: "false" for k in CHANGES})
            changes = {k: {"baseline": before[k], "diagnostic": "false"} for k in CHANGES}
            project["publication_protocol"].update(
                diagnostic_only=True,
                controlled_changes=changes,
                normalization_percentiles=[1, 99],
                normalization_note=(
                    "Cellpose normalization only; full-volume input, "
                    "no additional BFS percentile stretch."
                ),
                input_failure_evidence={k: str(v) for k, v in evidence.items()},
            )
            dest = root / "diagnostics" / name
            assert not dest.exists()
            for directory in [dest / "logs", dest / "provenance"]:
                directory.mkdir(parents=True)
            write_json(dest / "project.json", project)
            jobs.append(
                dict(
                    id=name,
                    figure=2,
                    model=model,
                    condition=condition,
                    project=str(dest),
                    records=stacks,
                    priority=-500 + len(jobs),
                    cases=len(stacks),
                    reused=0,
                    kind="nuclei",
                    diagnostic=True,
                    input_repair=True,
                )
            )
    write_json(root / "provenance" / f"study_before_input_repairs_{time.time_ns()}.json", study)
    study["jobs"].extend(jobs)
    write_json(path, study)
    write_json(root / "diagnostics/nuclear_input_repairs/queued_jobs.json", jobs)
    print(
        f"Queued {len(jobs) * len(stacks)} scene-wide input repairs "
        "through the existing one-slot schedulers."
    )


def nuclear_roi(project, receipt):
    stem = local(receipt["input_path"]).stem
    paths = list(project.glob(f"*/PreprocessCrops/{stem}_nuclei_3d_flows_masks_metadata.json"))
    assert len(paths) == 1
    return paths[0]


def queue_normalization(root):
    """Promote only the demonstrated S23 normalization control to paired scene repair."""
    path = root / "study.json"
    before = path.read_bytes()
    study = json.loads(before)
    rid = "F2-L-S23"
    out = root / "diagnostics/nuclear_normalization_s23"
    initial = json.loads((out / "failure_evidence.json").read_text())
    evidence = dict(
        stack=rid,
        figure=2,
        scope="all_models_both_inputs_for_scene",
        failure_kind="normalization_suppression_v1",
        models=list(MODELS),
        inputs=["raw", "restored"],
        n_reference=initial["n_reference"],
        centroids_inside=initial["centroids_inside"],
        retained_reference_voxels_outside_roi=initial["retained_reference_voxels_outside_roi"],
        trigger_score=initial["initial_score"],
        trigger_score_sha256=initial["initial_score_sha256"],
        reference_sha256=initial["reference_sha256"],
        controls={},
        reason=(
            "Paired normalization-only controls recover nonempty masks from the S23 "
            "zero-output failure while retaining identical ROIs. Apply the same "
            "one-parameter correction to every model and both inputs, irrespective "
            "of AP; preserve all references and initial masks/scores."
        ),
    )
    for condition in ["raw", "restored"]:
        name = f"D_F2_LS23_cpsam_{condition}_no_extra_stretch"
        job = next(j for j in study["jobs"] if j["id"] == name)
        original_project = local(primary(study, rid, "cpsam", condition)["project"])
        corrected_project = local(job["project"])
        old = json.loads((original_project / "runs" / rid / "result.json").read_text())
        new = json.loads((corrected_project / "runs" / rid / "result.json").read_text())
        sources = {
            "score": root
            / "diagnostics/review/jobs"
            / name
            / "analysis/cases"
            / rid
            / "cpsam"
            / condition
            / "nuclei/complete.json",
            "original_project": original_project / "project.json",
            "corrected_project": corrected_project / "project.json",
            "original_roi": nuclear_roi(original_project, old),
            "corrected_roi": nuclear_roi(corrected_project, new),
        }
        evidence["controls"][condition] = {
            "sources": {k: {"path": str(v), "sha256": digest(v)} for k, v in sources.items()}
        }
    ep = out / "paired_scope.json"
    assert not ep.exists(), "S23 scope already registered; do not queue duplicates"
    write_json(ep, evidence)
    assert validate_repair_scope(
        dict(
            repair_scope=evidence["scope"],
            failure_evidence=str(ep),
            failure_evidence_sha256=digest(ep),
        ),
        rid,
    ) == {"seg_flow_enable_percentile_stretch"}
    added = []
    for model in MODELS:
        for condition in ["raw", "restored"]:
            name = f"D_F2_LS23_{model}_{condition}_no_extra_stretch"
            existing = next((j for j in study["jobs"] if j["id"] == name), None)
            if existing:
                assert model == "cpsam"
                existing.update(input_repair=True, normalization_only=True, repair_evidence=str(ep))
                continue
            source = primary(study, rid, model, condition)
            project = json.loads((local(source["project"]) / "project.json").read_text())
            project["records"] = [r for r in study["figure2"]["records"] if r["id"] == rid]
            baseline = project["base_params"]["seg_flow_enable_percentile_stretch"]
            project["base_params"]["seg_flow_enable_percentile_stretch"] = "false"
            project["publication_protocol"].update(
                diagnostic_only=True,
                controlled_changes={
                    "seg_flow_enable_percentile_stretch": {
                        "baseline": baseline,
                        "diagnostic": "false",
                    }
                },
                normalization_percentiles=[1, 99],
                normalization_note=(
                    "Cellpose normalization only; ROI and all other settings unchanged."
                ),
                input_failure_evidence={rid: str(ep)},
            )
            dest = root / "diagnostics" / name
            assert not dest.exists()
            (dest / "logs").mkdir(parents=True)
            (dest / "provenance").mkdir()
            write_json(dest / "project.json", project)
            preserve_score(root, rid, model, condition)
            added.append(
                dict(
                    id=name,
                    figure=2,
                    model=model,
                    condition=condition,
                    project=str(dest),
                    records=[rid],
                    priority=-780 + len(added),
                    cases=1,
                    reused=0,
                    kind="nuclei",
                    diagnostic=True,
                    input_repair=True,
                    normalization_only=True,
                    repair_evidence=str(ep),
                )
            )
    assert path.read_bytes() == before, "Study changed concurrently"
    (root / "provenance" / f"study_before_s23_registration_{time.time_ns()}.json").write_bytes(
        before
    )
    study["jobs"].extend(added)
    write_json(path, study)
    write_json(out / "scene_jobs.json", dict(reused=2, added=added))
    print("Reused two S23 controls and queued six paired normalization-only corrections.")


def register(root, quiet=False):
    path = root / "study.json"
    study = json.loads(path.read_text())
    added = []
    pending = []
    replacements = study.setdefault("validated_replacements", {})
    for repair in [j for j in study["jobs"] if j.get("input_repair")]:
        spec = json.loads((local(repair["project"]) / "project.json").read_text())
        for rid in repair["records"]:
            model, condition = repair["model"], repair["condition"]
            key = f"{rid}/{model}/{condition}"
            if key in replacements:
                continue
            job = primary(study, rid, model, condition)
            original = local(job["project"]) / "runs" / rid / "result.json"
            corrected = local(repair["project"]) / "runs" / rid / "result.json"
            score = preserve_score(root, rid, model, condition)
            probe = (
                root
                / "diagnostics/review/jobs"
                / repair["id"]
                / "analysis/cases"
                / key
                / "nuclei/complete.json"
            )
            if not all(p.exists() for p in [original, corrected, score, probe]):
                pending.append(key)
                continue
            old, new = [json.loads(p.read_text()) for p in [original, corrected]]
            base, test = [json.loads(p.read_text()) for p in [score, probe]]
            assert old["state"] == new["state"] == "complete"
            for k in ["checkpoint_sha256", "input_sha256", "stack", "model", "input_condition"]:
                assert old[k] == new[k], k
            baseline = json.loads((local(job["project"]) / "project.json").read_text())[
                "base_params"
            ]
            expected_changes = (
                {"seg_flow_enable_percentile_stretch"}
                if repair.get("normalization_only")
                else set(CHANGES)
            )
            assert {
                k
                for k in set(baseline) | set(spec["base_params"])
                if baseline.get(k) != spec["base_params"].get(k)
            } == expected_changes
            if repair.get("normalization_only"):
                assert (
                    nuclear_roi(local(job["project"]), old).read_bytes()
                    == nuclear_roi(local(repair["project"]), new).read_bytes()
                )
                original_spec = json.loads((local(job["project"]) / "project.json").read_text())
                assert original_spec["model_sha256"] == spec["model_sha256"]
            assert base["prediction_sha256"] == old["files"]["nuclei"]["sha256"]
            assert test["prediction_sha256"] == new["files"]["nuclei"]["sha256"]
            assert test["reference_sha256"] == base["reference_sha256"]
            assert test["n_prediction_scored"] > 0, (
                "Repair still empty; diagnose before registering"
            )
            evidence = local(
                repair.get("repair_evidence")
                or spec["publication_protocol"]["input_failure_evidence"][rid]
            )
            replacements[key] = dict(
                corrected_receipt=str(corrected),
                original_receipt=str(original),
                original_receipt_sha256=digest(original),
                original_scored_predictions=base["n_prediction_scored"],
                failed_score=str(score),
                repair_scope="all_models_both_inputs_for_scene",
                failure_evidence=str(evidence),
                failure_evidence_sha256=digest(evidence),
                reason=json.loads(evidence.read_text())["reason"],
            )
            if repair.get("normalization_only"):
                replacements[key]["repair_kind"] = "normalization_only"
                assert validate_repair_scope(replacements[key], rid) == expected_changes
            added.append(key)
    if added:
        shutil.copy2(path, root / "provenance" / f"study_before_registration_{time.time_ns()}.json")
        write_json(path, study)
    write_json(
        root / "diagnostics/nuclear_input_repairs/registration_status.json",
        dict(
            added=added,
            pending=pending,
            registered=sum(v.get("figure", 2) == 2 for v in replacements.values()),
            updated=time.time(),
        ),
    )
    if added or not quiet:
        print(
            f"Registered {len(added)} validated corrections; "
            f"{len(pending)} awaiting original/corrected receipts and scores.",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["queue", "register", "queue-normalization"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stacks", nargs="+")
    args = parser.parse_args()
    if args.action == "queue-normalization":
        queue_normalization(args.root)
    elif args.action == "queue":
        assert args.stacks
        queue(args.root, args.stacks)
    else:
        register(args.root)
