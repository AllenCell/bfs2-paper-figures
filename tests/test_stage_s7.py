"""Staging Supplementary Figure S7 from the CTC tracking projects of a BFS run folder."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from bfs_figures.library.bfs_run import BfsRunError, load_handoff
from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.visualize.ctc_detail import CURRENT_CTC, settings_accepted

tifffile = pytest.importorskip("tifffile")
np = pytest.importorskip("numpy")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import stage_s7_from_run as s7  # noqa: E402

SEQUENCES = [
    ("Fluo-C3DH-A549", "01", "3D"),
    ("PhC-C2DL-PSC", "01", "2D"),
    ("Fluo-N2DH-GOWT1", "02", "2D"),
    ("Fluo-N3DL-TRIC", "01", "3D"),
]
"""One sequence from each CTC download folder, so every score table has a row."""
COLUMNS = ["OP_CLB(0)", "LNK", "BIO(0)", "CT", "TF", "BC(0)", "CCA", "TRA", "DET"]
COMMIT = "2f8bea617d60d9cad425818932c9198cdb52d9f1"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_scores(dataset: str, seq: str) -> dict:
    """What py-ctcmetrics' evaluate_sequence returns, with values unique per sequence."""
    base = 0.5 + 0.01 * SEQUENCES.index(next(s for s in SEQUENCES if s[:2] == (dataset, seq)))
    out = {"Valid": 1, "TRA": base, "DET": base + 0.1, "LNK": base + 0.2, "CT": base + 0.3}
    out |= {"TF": base + 0.4, "BC": None, "CCA": 1.0, "BIO": None, "OP_CLB": None}
    return out | {"BC(0)": base + 0.05, "BIO(0)": base + 0.15, "OP_CLB(0)": base + 0.25}


def build(
    tmp_path: Path, monkeypatch, model: str | None = None, settings: dict | None = None
) -> Path:
    """A run with one CTC harness project per sequence, and the S7 reference data.

    ``settings`` are BFS settings both the validated run and this run have, beside
    ``voxel_xy_um``.
    """
    common = {"voxel_xy_um": "0.2"} | (settings or {})
    validated = {}
    data, run, gt_root = tmp_path / "data", tmp_path / "run", tmp_path / "ctc" / "training"
    data.mkdir()
    model_file = tmp_path / "lodo.json"
    model_file.write_text('{"weights": [1, 2]}')
    previous, reference, receipts, handoff = [], [], [], []
    for dataset, seq, dim in SEQUENCES:
        app = run / "s7/bfs_ctc/bfs" / dataset / f"{seq}_RES_bfs_app"
        res = app.with_name(f"{seq}_RES")
        prov = app / "performance_reports/provenance_run"
        prov.mkdir(parents=True)
        res.mkdir()
        record = dict(stage="tracking", success=True, git_commit=COMMIT, git_dirty=False)
        (prov / "provenance_tracking_run_1.json").write_text(json.dumps(record))
        for t in range(2):
            tifffile.imwrite(res / f"mask{t:03d}.tif", np.full((4, 5), t + 1, np.uint16))
        (res / "res_track.txt").write_text(f"1 0 1 0\n{seq}\n")
        params = {"track_link_model": model or str(model_file)} | common
        params["track_intensity_image_folder"] = str(app / "images")
        (res / "bfs_params.json").write_text(json.dumps(params))
        detections, scale = s7.protocol(dataset, seq)
        config = {"detections": detections, "scale": scale}
        config |= {"bfs_params": {"track_link_model": params["track_link_model"]}}
        (res / "run_config.json").write_text(json.dumps(config | {"bfs_images": True}))
        gt = gt_root / dataset / f"{seq}_GT" / "TRA"
        gt.mkdir(parents=True)
        (gt / "man_track.txt").write_text(f"{dataset} {seq}\n")
        validated[(dataset, seq)] = dict(common)
        reference.append(
            dict(
                dataset=dataset,
                sequence=seq,
                frames=2,
                settings_sha256=sha(json.dumps(common, sort_keys=True).encode()),
                model_sha256=sha(model_file.read_bytes()),
                config_sha256="not compared",
                lineage_sha256="x",
                lineage_matches_previous=True,
            )
        )
        outputs = {p.name: sha(p.read_bytes()) for p in sorted(res.glob("mask*.tif"))}
        outputs["res_track.txt"] = sha((res / "res_track.txt").read_bytes())
        receipts.append(
            dict(
                dataset=dataset,
                sequence=seq,
                ground_truth_hashes={
                    f"{dataset}/{seq}_GT/TRA/man_track.txt": sha(
                        (gt / "man_track.txt").read_bytes()
                    )
                },
                output_hashes=outputs,
                previous_output_hashes=outputs,
            )
        )
        row = dict(dataset=dataset, sequence=int(seq), dim=dim, hoct_training_dataset=True)
        for column in COLUMNS:
            row[column + "_BFS"] = 0.1
            row[column + "_HOCT"] = 0.7
        previous.append(row)
        handoff.append(
            dict(role="track", cohort=dataset, model="", input=seq, project=app.relative_to(run))
        )
    (data / "previous.csv").write_text(pd.DataFrame(previous).to_csv(index=False))
    (data / "reference.csv").write_text(pd.DataFrame(reference).to_csv(index=False))
    (data / "settings.json").write_text(json.dumps(s7.compact_settings(validated)))
    with gzip.open(data / "receipts.json.gz", "wt") as f:
        json.dump(receipts, f)
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project"])
        w.writeheader()
        w.writerows(handoff)
    monkeypatch.setattr(s7, "PREVIOUS", data / "previous.csv")
    monkeypatch.setattr(s7, "REFERENCE", data / "reference.csv")
    monkeypatch.setattr(s7, "SETTINGS", data / "settings.json")
    monkeypatch.setattr(s7, "registry_defaults", no_registry)
    monkeypatch.setattr(s7, "RECEIPTS", data / "receipts.json.gz")
    monkeypatch.setenv(s7.GT_ENV, str(gt_root))
    monkeypatch.setattr(s7, "scorer", lambda: fake_evaluate)
    return run


def no_registry(commit: str) -> dict:
    raise AssertionError("the registry is read only for settings the validated run lacks")


def set_params(run: Path, sequences: list[str] | None = None, **changes) -> None:
    """Change bfs_params.json of the named sequences (``<dataset>/<seq>``), or of all."""
    for dataset, seq, _ in SEQUENCES:
        if sequences is None or f"{dataset}/{seq}" in sequences:
            path = run / "s7/bfs_ctc/bfs" / dataset / f"{seq}_RES/bfs_params.json"
            path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def fake_evaluate(res: str, gt: str, metrics: list[str], threads: int) -> dict:
    assert metrics == s7.METRICS and threads == s7.SCORER_THREADS
    assert Path(gt).name == Path(res).name.replace("_RES", "_GT")
    return fake_scores(Path(res).parent.name, Path(res).name.removesuffix("_RES"))


def run_stage(run: Path, tmp_path: Path) -> tuple[Path, dict]:
    out = tmp_path / "stage"
    result = s7.stage(load_handoff(run), out, tmp_path / "work", 6, {"location": str(run)})
    return out / s7.DATASET, result


def test_stage_s7_replaces_bfs_scores_and_keeps_hoct(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    target, result = run_stage(run, tmp_path)
    assert result["figures"] == ["supp_figure_7"] and result["datasets"] == [s7.DATASET]
    assert "4 of 4 CTC results byte-identical" in result["notes"][-1]
    pairs = pd.read_csv(target / "paired_scores.csv", dtype={"sequence": str})
    for dataset, seq, _ in SEQUENCES:
        row = pairs[(pairs.dataset == dataset) & (pairs.sequence == str(int(seq)))].iloc[0]
        expected = fake_scores(dataset, seq)
        assert row["OP_CLB(0)_BFS"] == expected["OP_CLB(0)"] and row["TRA_BFS"] == expected["TRA"]
        assert row["OP_CLB(0)_HOCT"] == 0.7
    changes = pd.read_csv(target / "changes_vs_previous.csv")
    assert len(changes) == 4 * 9  # every BFS cell moved off the previous 0.1
    summary = pd.read_csv(target / "metric_summary.csv")
    assert set(summary.group) == {"All", "3D", "2D"} and summary.n.max() == 4
    audit = json.loads((target / "source_audit.json").read_text())
    assert audit["bfs_code_commit"] == COMMIT and audit["paired_sequences"] == 4
    validation = audit["validation"]
    assert validation["success"] and validation["settings_match_previous"]
    assert validation["settings_differences"] == {"ignored": [], "added_at_default": []}
    assert validation["completed_sequences"] == 4 and validation["device"] == "CPU"
    assert [s["path"] for s in audit["sources"]][-1] == "data/data/previous.csv"
    assert audit["sources"][0]["path"] == f"data/{s7.DATASET}/source_scores/scores_dev.csv"
    for part in s7.PARTS:
        scores = pd.read_csv(target / "source_scores" / f"scores_{part}.csv", dtype=str)
        assert list(scores.columns[:2]) == ["method", "Valid"]
        assert list(scores.columns[-2:]) == ["dataset", "sequence"] and len(scores) == 1
    checks = pd.read_csv(target / "sequence_validation.csv", dtype=str)
    reference = pd.read_csv(s7.REFERENCE, dtype=str)
    assert checks.dataset.tolist() == [s[0] for s in sorted(SEQUENCES, key=order_key)]
    merged = checks.merge(reference, on=["dataset", "sequence"], suffixes=("", "_ref"))
    assert (merged.settings_sha256 == merged.settings_sha256_ref).all()
    assert (merged.model_sha256 == merged.model_sha256_ref).all()
    assert checks.lineage_matches_previous.eq("True").all()
    assert json.loads((target / "validation_receipt.json").read_text()) == validation


def order_key(item):
    return list(s7.PARTS).index(s7.part_of(item[0])), item[0], item[1]


def test_stage_s7_refuses_a_new_setting_that_is_not_bfs_default(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    monkeypatch.setattr(s7, "registry_defaults", lambda commit: {"track_new_gate": "false"})
    set_params(run, ["PhC-C2DL-PSC/01"], track_new_gate="true")
    with pytest.raises(
        BfsRunError,
        match=r"PhC-C2DL-PSC/01: differs from the validated S7 run: track_new_gate 'true' is "
        r"new since S7 and not BFS's default \('false' at 2f8bea617\)",
    ):
        run_stage(run, tmp_path)


def test_stage_s7_refuses_a_new_setting_bfs_does_not_register(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    monkeypatch.setattr(s7, "registry_defaults", lambda commit: {})
    set_params(run, ["Fluo-N3DL-TRIC/01"], seg_new="1")
    with pytest.raises(BfsRunError, match=r"seg_new '1' is new since S7 and not BFS's default"):
        run_stage(run, tmp_path)


def test_stage_s7_accepts_new_settings_at_bfs_defaults(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    defaults = {"track_reclaim_lag_frames": "0", "prof_seed": "0"}
    seen = []
    monkeypatch.setattr(s7, "registry_defaults", lambda commit: seen.append(commit) or defaults)
    set_params(run, **defaults)
    target, result = run_stage(run, tmp_path)
    assert set(seen) == {COMMIT}
    receipt = json.loads((target / "validation_receipt.json").read_text())
    assert not receipt["settings_match_previous"] and receipt["tracking_settings_match_previous"]
    assert settings_accepted(receipt), "the S7 figure would refuse this staged run"
    assert receipt["settings_differences"] == {
        "ignored": [],
        "added_at_default": ["prof_seed", "track_reclaim_lag_frames"],
    }
    assert any("2 settings added to BFS since" in n for n in result["notes"])
    stored = json.loads((target / "bfs_settings.json").read_text())
    assert stored["common"] == {"voxel_xy_um": "0.2"} | defaults


def test_stage_s7_lists_other_settings_that_differ_but_does_not_refuse(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch, settings={"seg_use_bfloat16": "True"})
    set_params(run, seg_use_bfloat16="False")
    target, result = run_stage(run, tmp_path)
    receipt = json.loads((target / "validation_receipt.json").read_text())
    assert receipt["settings_differences"]["ignored"] == [
        dict(setting="seg_use_bfloat16", validated="True", run="False", sequences=4)
    ]
    assert any(
        n.startswith("seg_use_bfloat16: 'True' in the validated S7 run, 'False' here, in 4 ")
        for n in result["notes"]
    )


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"voxel_xy_um": "0.3"}, "voxel_xy_um '0.2' -> '0.3'"),
        ({"track_gate": "off"}, "track_gate 'on' -> 'off'"),
    ],
    ids=["voxel", "track"],
)
def test_stage_s7_refuses_tracking_settings_that_differ(tmp_path, monkeypatch, changes, named):
    run = build(tmp_path, monkeypatch, settings={"track_gate": "on"})
    set_params(run, ["PhC-C2DL-PSC/01"], **changes)
    with pytest.raises(
        BfsRunError, match=f"PhC-C2DL-PSC/01: differs from the validated S7 run: {named}"
    ):
        run_stage(run, tmp_path)


def test_stage_s7_refuses_a_null_setting_the_run_or_registry_lacks(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch, settings={"track_gate": None})
    for path in run.glob("s7/bfs_ctc/bfs/*/*_RES/bfs_params.json"):
        params = json.loads(path.read_text())
        del params["track_gate"]
        path.write_text(json.dumps(params))
    with pytest.raises(BfsRunError, match=r"track_gate None -> '<absent>'"):
        run_stage(run, tmp_path)
    set_params(run, track_gate=None, prof_new=None)
    monkeypatch.setattr(s7, "registry_defaults", lambda commit: {})
    with pytest.raises(BfsRunError, match=r"prof_new None is new since S7 and not BFS's default"):
        run_stage(run, tmp_path)


def test_stage_s7_compares_lineage_with_the_validated_runs_outputs(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    with gzip.open(s7.RECEIPTS, "rt") as f:
        receipts = json.load(f)
    for r in receipts:  # the run before the validated one had another lineage
        r["previous_output_hashes"] = r["previous_output_hashes"] | {"res_track.txt": "0" * 64}
    with gzip.open(s7.RECEIPTS, "wt") as f:
        json.dump(receipts, f)
    target, _ = run_stage(run, tmp_path)
    checks = pd.read_csv(target / "sequence_validation.csv", dtype=str)
    assert checks.lineage_matches_previous.eq("True").all()


def test_stage_s7_refuses_stored_settings_that_do_not_match_their_hash(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    stored = json.loads(s7.SETTINGS.read_text())
    stored["common"]["voxel_xy_um"] = "0.3"
    s7.SETTINGS.write_text(json.dumps(stored))
    with pytest.raises(BfsRunError, match="do not hash to its settings_sha256"):
        run_stage(run, tmp_path)


def test_a_staged_s7_dataset_is_the_reference_for_the_next_stage(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    monkeypatch.setattr(s7, "registry_defaults", lambda commit: {"prof_seed": "0"})
    set_params(run, prof_seed="0")
    target, _ = run_stage(run, tmp_path)
    reference = pd.read_csv(target / "sequence_validation.csv", dtype=str)
    reference = reference.set_index(["dataset", "sequence"]).to_dict("index")
    loaded = s7.load_settings(target / "bfs_settings.json", reference)
    assert all(v == {"voxel_xy_um": "0.2", "prof_seed": "0"} for v in loaded.values())
    old = {(r["dataset"], r["sequence"]): r for r in read_receipts(s7.RECEIPTS)}
    new = read_receipts(target / "hash_receipts.json.gz")
    assert len(new) == 4
    for r in new:
        before = old[(r["dataset"], r["sequence"])]
        assert r["ground_truth_hashes"] == before["ground_truth_hashes"]
        assert r["previous_output_hashes"] == before["output_hashes"]
        assert r["files"] == len(r["output_hashes"]) and r["mode"] == "freshly_scored"
    monkeypatch.setattr(s7, "REFERENCE", target / "sequence_validation.csv")
    monkeypatch.setattr(s7, "SETTINGS", target / "bfs_settings.json")
    monkeypatch.setattr(s7, "RECEIPTS", target / "hash_receipts.json.gz")
    _, again = run_stage(run, tmp_path / "again")
    assert "4 of 4 CTC results byte-identical" in again["notes"][-1]


def test_registry_defaults_reads_bfs_default_params_at_the_commit(tmp_path, monkeypatch):
    repo = tmp_path / "bfs"
    registry = repo / s7.REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text(
        "PARAMS_COLUMNS = []\n"
        "DEFAULT_PARAMS = [\n"
        '    {"Parameter": "track_a", "Value": "0", "Stage": "track", "Description": ("x" "y")},\n'
        '    {"Parameter": "prof_b", "Value": "", "Stage": "p", "Description": "z"},\n'
        "]\n"
    )
    head = commit_all(repo)
    registry.write_text('DEFAULT_PARAMS = [{"Parameter": "track_a", "Value": "9"}]\n')
    monkeypatch.setenv("BFS_REPO", str(repo))
    s7.registry_defaults.cache_clear()
    assert s7.registry_defaults(head) == {"track_a": "0", "prof_b": ""}
    monkeypatch.setenv("BFS_REPO", str(tmp_path / "nowhere"))
    with pytest.raises(BfsRunError, match="set BFS_REPO"):
        s7.registry_defaults("0" * 40)


def read_receipts(path: Path) -> list[dict]:
    return json.loads(gzip.decompress(path.read_bytes()))


def commit_all(repo: Path) -> str:
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "registry"], check=True)
    return subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_stage_s7_refuses_other_detections_or_scale(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    res = run / "s7/bfs_ctc/bfs/Fluo-C3DH-A549/01_RES"
    config = json.loads((res / "run_config.json").read_text())
    (res / "run_config.json").write_text(json.dumps(config | {"detections": "tra"}))
    with pytest.raises(BfsRunError, match="S7 tracks st detections"):
        run_stage(run, tmp_path)


def test_stage_s7_refuses_a_run_config_naming_another_link_model(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    res = run / "s7/bfs_ctc/bfs/Fluo-C3DH-A549/01_RES"
    config = json.loads((res / "run_config.json").read_text())
    other = config | {"bfs_params": {"track_link_model": "other.json"}}
    (res / "run_config.json").write_text(json.dumps(other))
    with pytest.raises(BfsRunError, match="no other overrides"):
        run_stage(run, tmp_path)


def test_stage_s7_refuses_a_track_row_naming_another_sequence(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    handoff = run / "handoff.csv"
    row = "track,Fluo-C3DH-A549,,01,s7/bfs_ctc/bfs/Fluo-C3DH-A549/"
    assert row + "01_RES_bfs_app" in handoff.read_text()
    (run / "s7/bfs_ctc/bfs/Fluo-C3DH-A549/02_RES_bfs_app").mkdir()
    handoff.write_text(handoff.read_text().replace(row + "01_RES_bfs_app", row + "02_RES_bfs_app"))
    with pytest.raises(BfsRunError, match=r"Fluo-C3DH-A549 01 names .*02_RES_bfs_app, not"):
        run_stage(run, tmp_path)


def test_stage_s7_refuses_ground_truth_that_differs_from_the_receipt(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    gt = tmp_path / "ctc/training/Fluo-N3DL-TRIC/01_GT/TRA/man_track.txt"
    gt.write_text("edited\n")
    with pytest.raises(BfsRunError, match="differs from the ground truth S7 was scored on"):
        run_stage(run, tmp_path)
    (gt.parent / "extra.tif").write_bytes(b"x")
    with pytest.raises(BfsRunError, match="1 extra against the S7 receipt"):
        run_stage(run, tmp_path)


def test_stage_s7_needs_the_ground_truth_folders(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    monkeypatch.delenv(s7.GT_ENV)
    with pytest.raises(BfsRunError, match=s7.GT_ENV):
        run_stage(run, tmp_path)


def test_stage_s7_needs_one_track_row_per_sequence(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    lines = (run / "handoff.csv").read_text().splitlines()
    (run / "handoff.csv").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(BfsRunError, match=r"missing \['Fluo-N3DL-TRIC/01'\]"):
        run_stage(run, tmp_path)
    with open(run / "handoff.csv", "a") as f:
        f.write(lines[1] + "\n" + lines[-1] + "\n")
    with pytest.raises(BfsRunError, match="two track rows"):
        run_stage(run, tmp_path)


def test_stage_s7_reads_the_default_link_model_at_the_recorded_commit(tmp_path, monkeypatch):
    repo = tmp_path / "bfs"
    model = repo / s7.DEFAULT_MODEL
    model.parent.mkdir(parents=True)
    model.write_text('{"default": true}')
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "model"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    model.write_text('{"default": "changed after the commit"}')
    run = build(tmp_path, monkeypatch, model="default")
    for p in run.glob("s7/bfs_ctc/bfs/*/*_RES_bfs_app/performance_reports/provenance_run/*.json"):
        p.write_text(json.dumps(json.loads(p.read_text()) | {"git_commit": head.strip()}))
    reference = pd.read_csv(s7.REFERENCE, dtype=str)
    reference["model_sha256"] = sha(b'{"default": true}')
    reference.to_csv(s7.REFERENCE, index=False)
    monkeypatch.setenv("BFS_REPO", str(tmp_path / "nowhere"))
    with pytest.raises(BfsRunError, match="set BFS_REPO"):
        run_stage(run, tmp_path)
    monkeypatch.setenv("BFS_REPO", str(repo))
    target, _ = run_stage(run, tmp_path)
    audit = json.loads((target / "source_audit.json").read_text())
    assert audit["bfs_code_commit"] == head.strip()


def test_stage_s7_refuses_runs_from_several_bfs_commits(tmp_path, monkeypatch):
    run = build(tmp_path, monkeypatch)
    p = next(run.glob("s7/bfs_ctc/bfs/PhC-C2DL-PSC/01_RES_bfs_app/**/provenance_*.json"))
    p.write_text(json.dumps(json.loads(p.read_text()) | {"git_commit": "f" * 40}))
    with pytest.raises(BfsRunError, match="tracked by 2 BFS commits"):
        run_stage(run, tmp_path)


def test_scorer_requires_the_pinned_py_ctcmetrics(monkeypatch):
    monkeypatch.setattr(s7.importlib.metadata, "version", lambda name: "1.4.0")
    with pytest.raises(BfsRunError, match=r"py-ctcmetrics 1\.3\.3 \(found 1\.4\.0\)"):
        s7.scorer()


def test_ctc_result_is_the_harness_export_beside_its_project(tmp_path):
    with pytest.raises(BfsRunError, match="_RES_bfs_app"):
        s7.ctc_result(tmp_path / "01_RES")
    app = tmp_path / "01_RES_bfs_app"
    (tmp_path / "01_RES").mkdir()
    with pytest.raises(BfsRunError, match=r"no res_track\.txt"):
        s7.ctc_result(app)


def test_stage_s7_stages_into_the_dataset_the_figure_reads(tmp_path, monkeypatch):
    assert s7.DATASET == CURRENT_CTC and f"``{CURRENT_CTC}``" in s7.__doc__
    for reference in (s7.PREVIOUS, s7.REFERENCE, s7.SETTINGS, s7.RECEIPTS):
        assert reference.parent == DATA_DIR / CURRENT_CTC, reference
    run = build(tmp_path, monkeypatch)
    _, result = run_stage(run, tmp_path)
    assert result["datasets"] == [CURRENT_CTC]
    assert [p.name for p in (tmp_path / "stage").iterdir()] == [CURRENT_CTC]
    assert (tmp_path / "stage" / CURRENT_CTC / "source_audit.json").is_file()


def test_the_published_s7_dataset_is_a_complete_stager_reference():
    reference = pd.read_csv(s7.REFERENCE, dtype=str).set_index(["dataset", "sequence"])
    reference = reference.to_dict("index")
    settings = s7.load_settings(s7.SETTINGS, reference)
    receipts = {(r["dataset"], r["sequence"]): r for r in read_receipts(s7.RECEIPTS)}
    assert set(settings) == set(receipts) == set(s7.sequences()) and len(settings) == 38
    assert all(r["ground_truth_hashes"] and r["output_hashes"] for r in receipts.values())


def test_stage_from_run_registers_s7():
    import stage_from_run

    assert stage_from_run.STAGERS["supp_figure_7"] == "stage_s7_from_run"


def test_protocol_covers_every_published_s7_sequence():
    for dataset, seq in s7.sequences():
        detections, scale = s7.protocol(dataset, seq)
        assert detections in {"st", "tra"} and len(scale) in (2, 3)
        s7.part_of(dataset)
    assert len(s7.sequences()) == 38


def test_load_handoff_accepts_track_rows(tmp_path):
    (tmp_path / "s7/bfs/Fluo-N3DL-TRIC/01_RES_bfs_app").mkdir(parents=True)
    write_handoff(
        tmp_path,
        [
            dict(
                role="track",
                cohort="Fluo-N3DL-TRIC",
                model="",
                input="01",
                project="s7/bfs/Fluo-N3DL-TRIC/01_RES_bfs_app",
                scenes="",
            )
        ],
    )
    (row,) = load_handoff(tmp_path)
    assert row.labels == ("track", "Fluo-N3DL-TRIC", "", "01") and row.scenes is None


def write_handoff(run: Path, rows: list[dict]) -> None:
    with open(run / "handoff.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["role", "cohort", "model", "input", "project", "scenes"])
        w.writeheader()
        w.writerows(rows)
