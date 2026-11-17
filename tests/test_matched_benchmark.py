"""Guard the matching/filtering rules used by the matched Figure 2/3 review."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / "scripts/score_matched_benchmark.py"
spec = importlib.util.spec_from_file_location("matched_scoring", path)
assert spec and spec.loader
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


@pytest.mark.parametrize(
    "iou, expected",
    [
        (np.array([[0.5], [0.5]]), (1, 0, 1, 0.5)),
        (np.array([[0.5, 0.5]]), (1, 1, 0, 0.5)),
        (np.zeros((2, 0)), (0, 0, 2, 0.0)),
        (np.zeros((0, 2)), (0, 2, 0, 0.0)),
        (np.eye(2), (2, 0, 0, 1.0)),
    ],
)
def test_ap_matches_each_object_at_most_once(iou, expected):
    result = scoring.ap_scores(iou)[0]
    assert tuple(result[k] for k in ["tp", "fp", "fn", "ap"]) == expected


def test_iou_keeps_sparse_object_identity_and_ignores_background():
    ref = np.zeros((2, 8, 8), dtype=np.uint16)
    ref[:, 1:3, 1:3] = 7
    ref[:, 4:6, 4:6] = 13
    pred = ref.copy()
    iou, rvol, pvol = scoring.iou_matrix(ref, pred, np.array([7, 13]), np.array([7, 13]))
    np.testing.assert_array_equal(iou, np.eye(2))
    assert rvol[7] == pvol[13] == 8


def test_size_and_border_filters_use_full_3d_labels():
    labels = np.zeros((2, 8, 8), dtype=np.uint16)
    labels[:, 1:3, 1:3] = 7  # Eight voxels, retained at the exact threshold.
    labels[:, :2, 4:6] = 13  # Eight voxels but touches the XY border.
    labels[0, 5:7, 5:7] = 21  # Interior, but below the size threshold.
    np.testing.assert_array_equal(scoring.keep_ids(labels, minimum=8, border=1), [7])


def test_summary_schema_and_scene_mean(tmp_path):
    import json

    import pandas as pd

    (tmp_path / "study.json").write_text(json.dumps({"jobs": []}))

    for i, value in enumerate([0.2, 0.8]):
        directory = tmp_path / "analysis/cases" / f"S{i}/cpsam/raw/nuclei"
        directory.mkdir(parents=True)
        row = dict(
            figure=2,
            stack=f"S{i}",
            power="low",
            model="cpsam",
            input="raw",
            variant="nuclei",
            protocol={},
        )
        for key in [
            "ap50",
            "mean_best_iou",
            "recall05",
            "total_cell_volume_um3",
            "below_reference_median_labels",
            "below_reference_median_um3",
            "below_median_nucleus_free_labels",
            "below_median_nucleus_free_um3",
        ]:
            row[key] = value
        (directory / "complete.json").write_text(json.dumps(row))
        pd.DataFrame([dict(iou_threshold=0.5, ap=value)]).to_csv(directory / "ap.csv", index=False)
    assert scoring.aggregate(tmp_path) == 2
    summary = pd.read_csv(tmp_path / "analysis/model_summary.csv")
    assert summary.loc[0, "mean_best_iou"] == pytest.approx(0.5)
    assert summary.loc[0, "mean_ap50"] == pytest.approx(0.5)
    assert summary.loc[0, "scenes"] == 2


def test_partial_curves_use_same_scenes_for_raw_and_restored():
    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "scripts/render_matched_benchmark.py"
    module_spec = importlib.util.spec_from_file_location("matched_render", path)
    renderer = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(renderer)
    rows = [
        dict(
            figure=2,
            stack=scene,
            power="low",
            model=model,
            variant="nuclei",
            input=condition,
            value=score,
        )
        for scene, model, condition, score in [
            ("S0", "cpsam", "raw", 0.4),
            ("S0", "cpsam", "restored", 0.8),
            ("S1", "cpsam", "raw", 0.9),
            ("S1", "cpdino", "restored", 0.9),
        ]
    ]
    paired = renderer.paired_inputs(pd.DataFrame(rows))
    assert paired["stack"].tolist() == ["S0", "S0"]
    assert paired["input"].tolist() == ["raw", "restored"]
    assert paired["value"].tolist() == [0.4, 0.8]


def test_diagnostic_jobs_never_enter_main_benchmark(tmp_path):
    study = {"jobs": [{"id": "repair_probe", "priority": -1, "diagnostic": True}]}
    assert list(scoring.inputs(tmp_path, study)) == []


def test_repaired_mask_replaces_cached_score_and_archives_original(tmp_path, monkeypatch):
    import json

    import pandas as pd

    record = dict(
        id="S0",
        figure=2,
        power="high",
        shape_zyx=[4, 70, 70],
        spacing_zyx_um=[1, 1, 1],
        layers={"reference": {"path": "reference.tif"}},
    )
    labels = np.zeros(record["shape_zyx"], dtype=np.uint16)
    labels[:, 10:60, 10:60] = 1
    monkeypatch.setattr(scoring, "read", lambda path: labels.copy())
    monkeypatch.setattr(scoring, "digest", lambda path: "corrected-hash")
    monkeypatch.setattr(
        scoring,
        "reference_info",
        lambda *args: (
            pd.DataFrame([dict(gt_label=1, retained=True, volume_um3=10000)]),
            {"reference_sha256": "reference-hash", "z_indices": [0]},
        ),
    )
    old = tmp_path / "analysis/cases/S0/cpsam/restored/nuclei"
    old.mkdir(parents=True)
    (old / "complete.json").write_text(
        json.dumps({"version": scoring.VERSION, "prediction_path": "failed.tif", "ap50": 0})
    )
    assert scoring.score_one(tmp_path, record, "cpsam", "restored", "nuclei", "corrected.tif")
    assert json.loads((old / "complete.json").read_text())["ap50"] == 1
    archived = list(
        (tmp_path / "analysis/superseded").glob("*/S0/cpsam/restored/nuclei/complete.json")
    )
    assert len(archived) == 1
    assert json.loads(archived[0].read_text())["ap50"] == 0
    assert not scoring.score_one(tmp_path, record, "cpsam", "restored", "nuclei", "corrected.tif")


def test_replacement_preserves_model_and_source_and_scoring_count(tmp_path):
    import json

    project = tmp_path / "project"
    project.mkdir()
    record = {"id": "S0"}
    (project / "project.json").write_text(
        json.dumps({"publication_protocol": {"name": "baseline"}})
    )
    result = project / "runs/S0/result.json"
    result.parent.mkdir(parents=True)
    original = dict(
        state="complete",
        stack="S0",
        model="cpsam",
        input_condition="restored",
        checkpoint_sha256="model",
        input_sha256="input",
        eval_calls=[{"kwargs": {"cellprob_threshold": 0, "anisotropy": 3.09}}],
        files={"nuclei": {"path": "failed.tif"}},
    )
    result.write_text(json.dumps(original))
    corrected = tmp_path / "corrected.json"
    repair = dict(
        corrected_receipt=str(corrected),
        original_receipt_sha256=scoring.digest(result),
        original_scored_predictions=0,
    )
    job = dict(
        id="primary",
        priority=0,
        figure=2,
        model="cpsam",
        condition="restored",
        project=str(project),
        records=["S0"],
    )
    study = dict(
        jobs=[job],
        figure2={"records": [record]},
        validated_replacements={"S0/cpsam/restored": repair},
    )
    assert next(scoring.inputs(tmp_path, study))[4] == Path("failed.tif")
    changes = {
        k: {"diagnostic": "false"} for k in ["seg_roi_enable", "seg_flow_enable_percentile_stretch"]
    }
    new = {
        **original,
        "files": {"nuclei": {"path": "corrected.tif"}},
        "protocol": {"controlled_changes": changes},
    }
    corrected.write_text(json.dumps(new))
    selected = list(scoring.inputs(tmp_path, study))
    assert len(selected) == 1
    assert selected[0][4] == Path("corrected.tif")
    assert selected[0][-1]["benchmark_correction"] == repair
    new["checkpoint_sha256"] = "different-model"
    corrected.write_text(json.dumps(new))
    with pytest.raises(AssertionError, match="checkpoint_sha256"):
        list(scoring.inputs(tmp_path, study))


def test_cached_scan_does_not_repeatedly_rebuild_tables(tmp_path, monkeypatch):
    import json

    (tmp_path / "study.json").write_text(json.dumps({}))
    items = [(dict(id=f"S{i}"), "cpsam", "raw", "nuclei", None) for i in range(40)]
    monkeypatch.setattr(scoring, "inputs", lambda *args: iter(items))
    monkeypatch.setattr(scoring, "score_one", lambda *args, **kwargs: False)
    monkeypatch.setattr(scoring, "original_path", lambda *args: None)
    aggregates, renders = [], []
    monkeypatch.setattr(scoring, "aggregate", lambda *args: aggregates.append(True) or 40)
    monkeypatch.setattr(scoring, "try_render", lambda *args: renders.append(True) or True)
    scoring.run(tmp_path, watch=False)
    assert len(aggregates) == 1
    assert not renders


def test_cached_scan_still_exports_new_scores(tmp_path, monkeypatch):
    import json

    (tmp_path / "study.json").write_text(json.dumps({}))
    items = [(dict(id=f"S{i}"), "cpsam", "raw", "nuclei", None) for i in range(48)]
    monkeypatch.setattr(scoring, "inputs", lambda *args: iter(items))
    monkeypatch.setattr(
        scoring, "score_one", lambda root, record, *args, **kwargs: int(record["id"][1:]) >= 40
    )
    monkeypatch.setattr(scoring, "original_path", lambda *args: None)
    aggregates, renders = [], []
    monkeypatch.setattr(scoring, "aggregate", lambda *args: aggregates.append(True) or 48)
    monkeypatch.setattr(scoring, "try_render", lambda *args: renders.append(True) or True)
    scoring.run(tmp_path, watch=False)
    assert len(aggregates) == 2
    assert renders


def test_nonempty_paired_input_requires_documented_scene_failure(tmp_path):
    import json

    repair = {"original_scored_predictions": 80}
    with pytest.raises(AssertionError):
        scoring.validate_repair_scope(repair, "F2-H-S12")
    trigger = tmp_path / "trigger.json"
    trigger.write_text(
        json.dumps(
            dict(stack="F2-H-S12", n_prediction_scored=0, n_reference=102, reference_sha256="ref")
        )
    )
    evidence = dict(
        stack="F2-H-S12",
        figure=2,
        scope="all_models_both_inputs_for_scene",
        models=["cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"],
        inputs=["raw", "restored"],
        n_reference=102,
        centroids_inside=0,
        trigger_score=str(trigger),
        trigger_score_sha256=scoring.digest(trigger),
        reference_sha256="ref",
    )
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence))
    repair.update(
        repair_scope=evidence["scope"],
        failure_evidence=str(path),
        failure_evidence_sha256=scoring.digest(path),
    )
    scoring.validate_repair_scope(repair, "F2-H-S12")
    with pytest.raises(AssertionError):
        scoring.validate_repair_scope(repair, "F2-H-S11")
    evidence["centroids_inside"] = 100
    path.write_text(json.dumps(evidence))
    repair["failure_evidence_sha256"] = scoring.digest(path)
    with pytest.raises(AssertionError):
        scoring.validate_repair_scope(repair, "F2-H-S12")


def test_initial_coverage_cannot_finish_while_input_repairs_are_pending(tmp_path):
    import json

    study = dict(jobs=[dict(input_repair=True, records=["S0"], model="cpsam", condition="raw")])
    key = "S0/cpsam/raw"
    assert scoring.pending_input_repairs(tmp_path, study) == [key]
    receipt = tmp_path / "corrected.json"
    receipt.write_text(json.dumps(dict(state="complete", files={"nuclei": {"path": "new.tif"}})))
    study["validated_replacements"] = {key: {"corrected_receipt": str(receipt)}}
    score = tmp_path / "analysis/cases" / key / "nuclei/complete.json"
    score.parent.mkdir(parents=True)
    score.write_text(json.dumps(dict(prediction_path="old.tif")))
    assert scoring.pending_input_repairs(tmp_path, study) == [key]
    score.write_text(json.dumps(dict(prediction_path="new.tif")))
    assert scoring.pending_input_repairs(tmp_path, study) == []


@pytest.mark.parametrize(
    "inside,predictions,allowed", [(15, 8, True), (30, 8, False), (15, 20, False)]
)
def test_severe_nonempty_roi_requires_both_geometric_and_count_evidence(
    tmp_path, inside, predictions, allowed
):
    import json

    trigger = tmp_path / "trigger.json"
    trigger.write_text(
        json.dumps(
            dict(
                stack="F2-H-S15",
                n_reference=180,
                n_prediction_scored=predictions,
                reference_sha256="ref",
            )
        )
    )
    evidence = dict(
        stack="F2-H-S15",
        figure=2,
        scope="all_models_both_inputs_for_scene",
        models=["cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"],
        inputs=["raw", "restored"],
        n_reference=180,
        centroids_inside=inside,
        n_prediction_scored=predictions,
        failure_kind="severe_roi_truncation_v1",
        trigger_score=str(trigger),
        trigger_score_sha256=scoring.digest(trigger),
        reference_sha256="ref",
    )
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(evidence))
    repair = dict(
        repair_scope=evidence["scope"],
        failure_evidence=str(path),
        failure_evidence_sha256=scoring.digest(path),
        original_scored_predictions=179,
    )
    if allowed:
        scoring.validate_repair_scope(repair, "F2-H-S15")
    else:
        with pytest.raises(AssertionError):
            scoring.validate_repair_scope(repair, "F2-H-S15")


def test_all_pending_scores_finish_before_full_figure_export(tmp_path, monkeypatch):
    import json

    (tmp_path / "study.json").write_text(json.dumps({}))
    items = [(dict(id=f"S{i}"), "cpsam", "raw", "nuclei", None) for i in range(40)]
    events = []
    monkeypatch.setattr(scoring, "inputs", lambda *args: iter(items))
    monkeypatch.setattr(
        scoring, "score_one", lambda root, record, *args: events.append(record["id"]) or True
    )
    monkeypatch.setattr(scoring, "original_path", lambda *args: None)
    monkeypatch.setattr(scoring, "aggregate", lambda *args: events.append("tables") or 40)
    monkeypatch.setattr(scoring, "try_render", lambda *args: events.append("figures") or True)
    scoring.run(tmp_path, watch=False)
    assert events.count("figures") == 1
    assert events[-1] == "figures"
    assert events.count("tables") == 6  # Durable checkpoints every eight cases, plus final.
    assert events.index("S39") < events.index("figures")


def test_cached_scan_retries_failed_export_without_new_predictions(tmp_path, monkeypatch):
    import json

    (tmp_path / "study.json").write_text(json.dumps({}))
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis/render_failure.json").write_text("{}")
    monkeypatch.setattr(scoring, "inputs", lambda *args: iter([]))
    monkeypatch.setattr(scoring, "aggregate", lambda *args: 400)
    renders = []
    monkeypatch.setattr(scoring, "try_render", lambda *args: renders.append(True) or True)
    scoring.run(tmp_path, watch=False)
    assert len(renders) == 1
