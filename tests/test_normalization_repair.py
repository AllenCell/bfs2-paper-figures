"""Require an isolated paired recovery before applying a normalization-only repair."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_matched_benchmark as scoring
from render_matched_benchmark import correction_notes


@pytest.fixture
def evidence_case(tmp_path):
    def save(name, value):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(value))
        return dict(path=str(p), sha256=scoring.digest(p))

    trigger = save(
        "trigger",
        dict(stack="F2-L-S23", n_reference=31, n_prediction_scored=0, reference_sha256="ref"),
    )
    controls = {}
    for condition in ["raw", "restored"]:
        controls[condition] = {
            "sources": {
                "score": save(
                    condition + "score",
                    dict(stack="F2-L-S23", n_prediction_scored=30, reference_sha256="ref"),
                ),
                "original_project": save(
                    condition + "old",
                    dict(
                        base_params=dict(
                            seg_flow_enable_percentile_stretch="true", seg_roi_enable="true"
                        )
                    ),
                ),
                "corrected_project": save(
                    condition + "new",
                    dict(
                        base_params=dict(
                            seg_flow_enable_percentile_stretch="false", seg_roi_enable="true"
                        )
                    ),
                ),
                "original_roi": save(condition + "roi0", dict(roi=[0, 97, 0, 358, 41, 292])),
                "corrected_roi": save(condition + "roi1", dict(roi=[0, 97, 0, 358, 41, 292])),
            }
        }
    evidence = dict(
        stack="F2-L-S23",
        figure=2,
        scope="all_models_both_inputs_for_scene",
        models=["cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"],
        inputs=["raw", "restored"],
        n_reference=31,
        centroids_inside=31,
        retained_reference_voxels_outside_roi=0,
        reference_sha256="ref",
        trigger_score=trigger["path"],
        trigger_score_sha256=trigger["sha256"],
        failure_kind="normalization_suppression_v1",
        controls=controls,
    )
    path = tmp_path / "scope.json"

    def install():
        path.write_text(json.dumps(evidence))
        return dict(
            repair_scope=evidence["scope"],
            failure_evidence=str(path),
            failure_evidence_sha256=scoring.digest(path),
        )

    return evidence, install


def test_normalization_scope_keeps_roi_enabled(evidence_case):
    _, install = evidence_case
    assert scoring.validate_repair_scope(install(), "F2-L-S23") == {
        "seg_flow_enable_percentile_stretch"
    }


@pytest.mark.parametrize(
    "damage",
    [
        "additional_parameter",
        "roi",
        "empty_control",
        "reference",
        "source_hash",
        "incomplete_pair",
        "excluded_reference",
    ],
)
def test_invalid_normalization_control_is_rejected(evidence_case, damage):
    evidence, install = evidence_case
    sources = evidence["controls"]["raw"]["sources"]
    if damage == "incomplete_pair":
        del evidence["controls"]["raw"]
    elif damage == "excluded_reference":
        evidence["centroids_inside"] = 30
    else:
        name = (
            "corrected_project"
            if damage == "additional_parameter"
            else "corrected_roi"
            if damage == "roi"
            else "score"
        )
        p = Path(sources[name]["path"])
        x = json.loads(p.read_text())
        if damage == "additional_parameter":
            x["base_params"]["seg_roi_enable"] = "false"
        elif damage == "roi":
            x["roi"][0] = 10
        elif damage == "reference":
            x["reference_sha256"] = "another-reference"
        else:
            x["n_prediction_scored"] = 0
        p.write_text(json.dumps(x))
        if damage != "source_hash":
            sources[name]["sha256"] = scoring.digest(p)
    with pytest.raises(AssertionError):
        scoring.validate_repair_scope(install(), "F2-L-S23")


def test_legend_keeps_normalization_only_separate_from_crop_repairs():
    study = dict(
        jobs=[dict(input_repair=True, normalization_only=True, records=["F2-L-S23"])],
        validated_replacements={"F2-H-S21/cpsam/raw": {}},
    )
    text = correction_notes(study, dict(pending_input_corrections=["F2-L-S23/cpsam/raw"]))
    crop, normalization = text.split("Figure 2 normalization-only correction:")
    assert "F2-H-S21" in crop and "F2-L-S23" not in crop
    assert "F2-L-S23" in normalization and "recorded bounds are unchanged" in normalization
    assert "Pending corrections at this export: 1" in normalization
