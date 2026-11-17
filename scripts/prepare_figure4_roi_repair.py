"""Register a full-field correction for F3-H-S10 across both models and all stages.

Reuse the two completed BR+attenuation controls. Six additional cases prevent
changing crop policy for only the failed stage. Original masks/reference stay fixed.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from prepare_figure4_ablation import digest, inspect_input, write

STAGES = ("raw", "br", "br_atten", "restored")
MODELS = ("cpsam", "cpdino")
RID = "F3-H-S10"


def prepare(root):
    study_path = root / "study.json"
    study_bytes = study_path.read_bytes()
    study = json.loads(study_bytes)
    repair = root / "repairs/F3-H-S10_full_field"
    assert not (repair / "registered.json").exists()
    repair.mkdir(parents=True, exist_ok=True)
    (repair / "study_before_repair.json").write_bytes(study_bytes)
    cases = []
    for model in MODELS:
        for stage in STAGES:
            if stage == "br_atten":
                job = next(
                    j for j in study["jobs"] if j["id"] == f"D_F3_HS10_{model}_br_atten_no_roi"
                )
            else:
                source_stage = "br" if stage in {"raw", "restored"} else stage
                original_job = next(
                    j for j in study["jobs"] if j["id"] == f"F3_{model}_{source_stage}_10"
                )
                config = json.loads((Path(original_job["project"]) / "project.json").read_text())
                record = next(r for r in config["records"] if r["id"] == RID)
                config["records"] = [record]
                before = copy.deepcopy(config)
                config["base_params"]["seg_roi_enable"] = "False"
                record["inference_parameter_overrides"]["seg_roi_enable"] = "False"
                config["input_condition"] = stage
                config["ablation"]["stage"] = stage
                if stage in {"raw", "restored"}:
                    for channel, key in [(0, "caax"), (1, "h2b")]:
                        source = record["layers"][
                            f"{key}_{'raw' if stage == 'raw' else 'denoised'}"
                        ]
                        record["layers"][f"ablation_{key}"] = inspect_input(
                            dict(
                                stack=RID,
                                stage=stage,
                                channel=channel,
                                path=source["path"],
                                shape_zyx=record["shape_zyx"],
                            )
                        )
                baseline = copy.deepcopy(config["base_params"])
                baseline["seg_roi_enable"] = before["base_params"]["seg_roi_enable"]
                assert baseline == before["base_params"]
                name = f"R_F3_HS10_{model}_{stage}_no_roi"
                dest = repair / name
                for directory in ["logs", "provenance"]:
                    (dest / directory).mkdir(parents=True)
                write(dest / "project.json", config)
                job = dict(
                    original_job,
                    id=name,
                    project=str(dest),
                    records=[RID],
                    cases=1,
                    priority=-90,
                    diagnostic=True,
                    condition=stage,
                )
                study["jobs"].append(job)
            project = Path(job["project"])
            cases.append(
                dict(
                    model=model,
                    input=stage,
                    stack=RID,
                    figure=3,
                    job_id=job["id"],
                    project=str(project),
                    project_sha256=digest(project / "project.json"),
                    receipt=str(project / "runs" / model / RID / "a3.09_p-6_normal/result.json"),
                )
            )
    assert len(cases) == 8
    write(
        repair / "registered.json",
        dict(
            state="registered",
            reason="BR+attenuation auto ROI excluded 99.9927% of reference foreground",
            selection="geometrical crop failure; not AP-based parameter selection",
            changed_scientific_parameters=["seg_roi_enable"],
            reference="original fixed restored fine-tuned cpdino masks, unchanged",
            cases=cases,
        ),
    )
    study["diagnostic_cases"] = 8
    assert study_path.read_bytes() == study_bytes
    temporary = study_path.with_suffix(".queue.tmp")
    write(temporary, study)
    temporary.replace(study_path)
    print(
        json.dumps(dict(new_cases=6, reused_controls=2, manifest=str(repair / "registered.json")))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    prepare(parser.parse_args().root)
