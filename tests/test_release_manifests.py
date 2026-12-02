"""Release manifests must not conflate inaccessible sources with verified files."""

import ast
import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "release_inventory", ROOT / "scripts/build_release_manifests.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def _rows(name):
    with (ROOT / "release/manifests" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _originals(figure):
    rows = _rows(f"by-figure/{figure}.csv")
    return {
        Path(r["source_uri"]).name for r in rows if "original_acquisition" in r["roles"].split(";")
    }


def test_shared_source_paths_deduplicate_across_figures(tmp_path):
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    inventory.add("F:\\project\\image.tif", ["figure_2"], "processed_image", "receipt1")
    inventory.add("/mnt/f/project/image.tif", ["figure_3"], "processed_image", "receipt2")
    assert len(inventory.rows) == 1
    row = next(iter(inventory.rows.values()))
    assert row["figures"] == {"figure_2", "figure_3"}
    assert module.normalize(r"F:\\project\\image.tif") == "/mnt/f/project/image.tif"


def test_missing_acquisition_cannot_claim_hash_or_upload_ready(tmp_path):
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    inventory.add("//allen/unmounted/raw.nd2", ["figure_2"], "original_acquisition", "file-list")
    row = inventory.materialize()[0]
    assert row["checksum_status"] == "unavailable_in_this_environment"
    assert row["bytes"] == row["sha256"] == row["destination_s3_uri"] == ""
    assert row["exists_local"] is False
    assert row["public_access_verified"] is False


def test_changed_local_file_invalidates_previous_hash(tmp_path):
    path = tmp_path / "mask.tif"
    path.write_bytes(b"original mask")
    old = {
        "bytes": str(path.stat().st_size),
        "mtime_ns": str(path.stat().st_mtime_ns),
        "sha256": module.digest(path),
    }
    path.write_bytes(b"changed mask with different content")
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {str(path): old})
    inventory.add(path, ["figure_2"], "prediction", "receipt", recorded_sha=old["sha256"])
    row = inventory.materialize()[0]
    assert row["sha256"] == module.digest(path)
    assert row["sha256"] != old["sha256"]
    assert row["checksum_status"] == "changed_since_recorded_receipt"


def test_a_directory_container_is_sized_and_counted_but_never_claims_a_hash(tmp_path):
    zarr = tmp_path / "fused.ome.zarr"
    (zarr / "0" / "0").mkdir(parents=True)
    (zarr / "zarr.json").write_bytes(b"{}")
    (zarr / "0" / "0" / "c0").write_bytes(b"chunk-bytes")
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    inventory.add(zarr, ["figure_6"], "original_acquisition", "file-list")
    row = inventory.materialize()[0]
    assert row["checksum_status"] == "directory_present_2_files"
    assert row["bytes"] == 2 + len(b"chunk-bytes")
    assert row["exists_local"] is True and row["local_path"] == str(zarr)
    assert row["sha256"] == ""


def test_a_dangling_symlink_in_a_directory_is_skipped_not_fatal(tmp_path):
    zarr = tmp_path / "fused.ome.zarr"
    zarr.mkdir()
    (zarr / "zarr.json").write_bytes(b"{}")
    (zarr / "c0").symlink_to(tmp_path / "gone")
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    inventory.add(zarr, ["figure_6"], "original_acquisition", "file-list")
    row = inventory.materialize()[0]
    assert row["checksum_status"] == "directory_present_1_files"
    assert row["bytes"] == 2


def test_a_directory_that_cannot_be_fully_scanned_is_marked_incomplete(tmp_path, monkeypatch):
    zarr = tmp_path / "fused.ome.zarr"
    zarr.mkdir()
    (zarr / "zarr.json").write_bytes(b"{}")
    real_walk = module.os.walk

    def walk_with_unreadable_subdirectory(top, onerror=None):
        onerror(PermissionError(13, "Permission denied", str(zarr / "0")))
        yield from real_walk(top, onerror=onerror)

    monkeypatch.setattr(module.os, "walk", walk_with_unreadable_subdirectory)
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    inventory.add(zarr, ["figure_6"], "original_acquisition", "file-list")
    row = inventory.materialize()[0]
    assert row["checksum_status"] == "directory_incomplete_1_files_scanned"
    assert [g["kind"] for g in inventory.gaps] == ["directory_scan_failed"]
    assert "Permission denied" in inventory.gaps[0]["detail"]


def test_an_explicit_receipt_path_absent_here_is_kept_as_unavailable():
    absent = "/mnt/f/not-mounted-here/mask.tif"
    receipt = {"mask": {"path": absent}}
    dropped = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    dropped.walk(receipt, ["supp_figure_4"], "image_panel_source", "metadata.json")
    assert absent not in dropped.rows
    kept = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    kept.walk(receipt, ["supp_figure_4"], "image_panel_source", "metadata.json", keep_missing=True)
    (row,) = kept.materialize()
    assert row["source_uri"] == absent
    assert row["checksum_status"] == "unavailable_in_this_environment"
    assert row["exists_local"] is False


def test_a_repository_file_is_recorded_by_its_repository_path():
    """A checkout's location must not leak into the committed manifests."""
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    inventory.add("release/source-plan.json", ["figure_2"], "settings", "test")
    row = inventory.materialize()[0]
    assert row["exists_local"] is True
    assert row["local_path"] == "release/source-plan.json"


def test_committed_inventory_names_no_checkout_path():
    for row in _rows("files.csv"):
        for column in ("source_uri", "local_path"):
            value = row[column]
            if value.startswith("/") and "/data/" in value:
                tail = "data/" + value.split("/data/", 1)[1]
                assert not (ROOT / tail).exists(), f"{column} names a checkout: {value}"


def test_current_supplements_list_their_own_acquisitions():
    """S1 is the TOM20 field; S3 rescores Figure 2's H2B stacks; S4 draws Figure 3's CAAX."""
    november_high = "3500008161_20251118_Nikon1_25.23_40.6.nd2"
    assert _originals("supp_figure_1") == {"3500008832_20260623_F7_10.nd2"}
    assert _originals("supp_figure_3") == {november_high, "3500008568_20260501_25_5.nd2"}
    assert _originals("supp_figure_4") == {
        november_high,
        "3500008161_20251118_Nikon1_3.15_40.6.nd2",
    }


def test_s3_lists_figure_2s_scored_masks():
    listed = {module.normalize(r["source_uri"]) for r in _rows("by-figure/supp_figure_3.csv")}
    stacks = set(
        json.loads(
            (ROOT / "data/boundary_alignment_2026-10-15/figure2/provenance.json").read_text(
                encoding="utf-8"
            )
        )["stacks"]
    )
    scores = ROOT / "data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv"
    with scores.open(encoding="utf-8") as f:
        masks = {
            module.normalize(r[key])
            for r in csv.DictReader(f)
            if r["stack"] in stacks
            for key in ("prediction_path", "reference_path")
        }
    # 64 scored masks; each stack's reference is its restored cpdino prediction
    assert len(masks) == 64
    assert masks <= listed


def test_s3_excludes_caax_evaluation():
    listed = {module.normalize(r["source_uri"]) for r in _rows("by-figure/supp_figure_3.csv")}
    assert not [uri for uri in listed if "CAAX_eval" in uri or "3.15%" in uri]


def test_s4_lists_every_source_file_it_draws():
    listed = {module.normalize(r["source_uri"]) for r in _rows("by-figure/supp_figure_4.csv")}
    data = ROOT / "data/figure3_matched_review"
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    models = json.loads((data / "alternative_models.json").read_text(encoding="utf-8"))["models"]
    drawn = {
        module.normalize(source["path"])
        for power in meta["powers"].values()
        for source in power["metadata"]["sources"].values()
    }
    drawn |= {
        module.normalize(source["path"])
        for per_power in models.values()
        for view in per_power.values()
        for source in view["sources"].values()
    }
    # 24 views, 22 files: cpdino's restored prediction is the reference it is drawn against
    assert len(drawn) == 22
    assert drawn <= listed


def test_current_sources_skip_superseded_runs_code_and_outputs(tmp_path, monkeypatch):
    """A committed input's sources exclude earlier runs, code and what the step wrote."""
    monkeypatch.setattr(module, "ROOT", tmp_path)
    work = tmp_path / "mnt_f"
    work.mkdir()
    files = {
        name: work / name for name in ("mask.tif", "old.tif", "out.pdf", "tool.py", "image.tif")
    }
    for path in files.values():
        path.write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        module,
        "_workstation_file",
        lambda v: (
            v
            if isinstance(v, str) and Path(v).is_file() and not v.endswith(module.CODE_SUFFIXES)
            else None
        ),
    )
    record = tmp_path / "data" / "provenance.json"
    record.parent.mkdir()
    record.write_text(
        json.dumps(
            {
                "source": {"path": str(files["image.tif"])},
                "prediction_path": str(files["mask.tif"]),
                "published_prediction_path": str(files["old.tif"]),
                "renderer": {"path": str(files["tool.py"])},
                "outputs": [{"path": str(files["out.pdf"])}],
            }
        ),
        encoding="utf-8",
    )
    inventory = module.Inventory({"proposed_key_prefix": "bfs2/v1"}, {})
    module.current_sources(inventory, record, ["figure_2"])
    listed = {Path(s).name for s in inventory.rows}
    assert listed == {"image.tif", "mask.tif"}


def _scored_masks(table, columns):
    with (ROOT / table).open(encoding="utf-8") as f:
        return {module.normalize(r[c]) for r in csv.DictReader(f) for c in columns}


def test_figures_2_to_4_list_the_masks_their_scores_come_from():
    """Every republished prediction and reference a committed score table names is listed."""
    for figure, table, columns in [
        (
            "figure_2",
            "data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv",
            ("prediction_path", "reference_path"),
        ),
        (
            "figure_3",
            "data/figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv",
            ("prediction_path", "reference_path"),
        ),
        ("figure_4", "data/figure4_ablation_2026-09-23/mask_manifest.csv", ("path",)),
    ]:
        listed = {module.normalize(r["source_uri"]) for r in _rows(f"by-figure/{figure}.csv")}
        masks = _scored_masks(table, columns)
        assert masks and all("/republish_v5/" in m for m in masks), figure
        assert masks <= listed, figure


def test_the_superseded_september_run_is_not_listed():
    """From the September study only what is still read is listed: no other old masks."""
    old = [r for r in _rows("files.csv") if "/BFS_final_figures_20260921/" in r["source_uri"]]
    assert old
    for row in old:
        uri = row["source_uri"]
        rest = uri.split("/BFS_final_figures_20260921/", 1)[1]
        assert (
            rest.endswith(("/nuclei/complete.json", "/cell_by_nuclei_expand/complete.json"))
            or (rest.startswith("analysis/reference/") and rest.endswith("/metadata.json"))
            or rest == "diagnostics/cross_model_agreement/scores.csv"
            # the settings each republished case read (jobs/, or diagnostics/ for replacements)
            or rest.endswith("/processing_parameters.csv")
            # the original references S5's perimeter rescore matches its reviewed cells in
            or (row["roles"] == "reference_mask" and row["figures"] == "supp_figure_5")
            # the published Figure 2 reference masks the BFS reproduction's Figure 3 post reads
            # to remap S3's hand-reviewed exclusions onto the regenerated masks
            or (
                row["roles"] == "reproduction_input"
                and row["figures"] == "supp_figure_3"
                and rest.startswith("jobs/F2_cpdino_restored_")
                and rest.endswith("/nuclei.tif")
            )
        ), uri


def test_every_listed_file_is_archived_kept_by_fms_or_committed():
    statuses = {r["archive_status"] for r in _rows("files.csv")}
    assert statuses <= {"archived", "fms", "repository"}, statuses


def test_s5_lists_the_reference_masks_its_perimeter_rescore_matches_in():
    listed = {module.normalize(r["source_uri"]) for r in _rows("by-figure/supp_figure_5.csv")}
    refs = set()
    for manifest in (ROOT / "reviews/perimeter-rescore-defadd9e6-2026-10-30").glob(
        "round*/manifest.json"
    ):
        for case in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
            paths = case["source_paths"]
            refs.add(
                module.normalize(
                    (ast.literal_eval(paths) if isinstance(paths, str) else paths)["reference"]
                )
            )
    assert len(refs) == 8
    assert refs <= listed
