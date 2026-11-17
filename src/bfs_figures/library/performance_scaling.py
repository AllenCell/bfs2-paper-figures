"""Frozen scaling evidence, with explicit volume and completion semantics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

SNAPSHOT = "performance_scaling_2026-10-05"
WINDOWS_SNAPSHOT = "segmentation_scaling_2026-10-06_windows"
WINDOWS_COMPLETION_SNAPSHOT = "segmentation_scaling_2026-10-08_windows"
SEGMENTATION_SNAPSHOT = "segmentation_scaling_2026-10-06_corrected"
BEAKER_SNAPSHOT = "segmentation_scaling_2026-10-29_beaker"
TRACKING_SERIES = ("ce10", "ce40", "trif20")
SEGMENTATION_SERIES = ("s1_ds2", "s1_ds1", "s3")


def snapshot_root(snapshot: str = SNAPSHOT) -> Path:
    return repo_root() / "data" / snapshot


def frozen_path(relative: str, *, snapshot: str = SNAPSHOT) -> Path:
    """Reject modified snapshots before using their numerical evidence."""
    root = snapshot_root(snapshot)
    index = root / "source_index.json"
    record_read(index)
    entries = json.loads(index.read_text())["files"]
    path = root / relative
    key = path.relative_to(repo_root()).as_posix()
    expected = next(item["sha256"] for item in entries if item["file"] == key)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen source changed: {key}")
    record_read(path)
    return path


def audited_path(relative: str) -> Path:
    """A file copied into a snapshot whose ``source_audit.json`` hashes every source it copied.

    ``relative`` is under ``data/``. The file's bytes must equal one audited source, so a
    copied table cannot change after staging without failing here. Tables the staging
    script derived itself have no audit entry and are read with ``read_csv``.
    """
    path = repo_root() / "data" / relative
    audit = snapshot_root(Path(relative).parts[0]) / "source_audit.json"
    record_read(audit)
    hashes = {source["sha256"] for source in json.loads(audit.read_text())["sources"]}
    if hashlib.sha256(path.read_bytes()).hexdigest() not in hashes:
        raise ValueError(f"Audited source changed: data/{relative}")
    record_read(path)
    return path


def snapshot_csv(relative: str, *, snapshot: str = SNAPSHOT) -> pd.DataFrame:
    return pd.read_csv(frozen_path(relative, snapshot=snapshot))


def tracking_points() -> pd.DataFrame:
    """Retain every attempt; separate finished, capped and superseded outputs."""
    frame = snapshot_csv("raw/tracking/scaling_limits.csv").rename(
        columns={
            "wall s": "wall_s",
            "peak RAM GB": "ram_gib",
            "peak GPU GB": "gpu_allocated_gib",
            "GPU reserved GB": "gpu_reserved_gib",
            "GPU whole-device GB": "gpu_device_gib",
            "objects/frame mean": "objects_frame",
            "total objects": "objects_total",
        }
    )
    exact_counts = json.loads(frozen_path("raw/tracking/object_counts.json").read_text())
    frame["count_dataset"] = ""
    frame["counts_verified"] = False
    frame["input_gvox_frame"] = np.nan
    frame["movie_gvox"] = np.nan
    frame["plot_eligible"] = False
    frame["completion"] = "excluded"
    frame["exclusion_reason"] = "validation, pre-fix or wrapped labels"
    for i, row in frame.iterrows():
        if row.series not in TRACKING_SERIES or "label-wrapped" in row.status:
            continue
        receipt = json.loads(frozen_path(f"raw/tracking/receipts/{row.arm}/point.json").read_text())
        if receipt.get("contaminated"):
            frame.loc[i, "exclusion_reason"] = "contaminated run"
            continue
        counts = exact_counts[receipt["dataset"]]
        if (
            len(counts) != row.frames
            or sum(counts) != row.objects_total
            or min(counts) != row["objects/frame min"]
            or max(counts) != row["objects/frame max"]
            or not np.isclose(np.mean(counts), row.objects_frame, rtol=0, atol=0.051)
        ):
            raise ValueError(f"Exact object counts disagree with table: {row.arm}")
        frame.loc[i, "count_dataset"] = receipt["dataset"]
        frame.loc[i, "counts_verified"] = True
        volume = receipt["voxels_per_frame"] / 1e9
        if not np.isclose(volume, row["Mvoxel/frame"] / 1000, atol=0.00001):
            raise ValueError(f"Tracking volume disagrees with receipt: {row.arm}")
        if not np.isclose(receipt["wall_s"], row.wall_s, atol=0.02):
            raise ValueError(f"Tracking time disagrees with receipt: {row.arm}")
        frame.loc[i, ["input_gvox_frame", "movie_gvox"]] = volume, volume * row.frames
        frame.loc[i, "plot_eligible"] = True
        frame.loc[i, "exclusion_reason"] = ""
        frame.loc[i, "completion"] = (
            "complete"
            if row.status == "ok"
            else "incumbent"
            if "suboptimal" in row.status
            else "limit"
        )
    if frame[frame.completion == "complete"].duplicated(["tracker", "series", "scale"]).any():
        raise ValueError("Duplicated completed tracking point")
    return frame


def native_windows_points(snapshot: str = WINDOWS_SNAPSHOT) -> pd.DataFrame:
    """Completed final-code Windows receipts, kept separate from WSL curves/fits."""
    index = snapshot_root(snapshot) / "source_index.json"
    record_read(index)
    manifest = json.loads(index.read_text())
    rows = []
    for run in manifest["runs"]:
        receipt = json.loads(
            frozen_path(run["files"]["result.json"], snapshot=snapshot).read_text()
        )
        metadata = json.loads(
            frozen_path(run["files"]["metadata.json"], snapshot=snapshot).read_text()
        )
        memory = pd.read_csv(frozen_path(run["files"]["memory.tsv"], snapshot=snapshot), sep="\t")
        shape = run["output_mask"]["shape"]
        if np.iinfo(np.dtype(run["output_mask"]["dtype"])).max < receipt["n_nuclei"]:
            raise ValueError(f"Output label dtype is too small: {run['arm']}")
        if "input_volume.json" in run["files"]:
            volume = json.loads(
                frozen_path(run["files"]["input_volume.json"], snapshot=snapshot).read_text()
            )
            if volume["shape"] != shape or volume["voxels"] != receipt["input_voxels"]:
                raise ValueError(f"Input-volume metadata disagree: {run['arm']}")
        if (
            receipt["state"] != "complete"
            or receipt["output_shape"] != shape
            or metadata["original_shape"] != shape
            or int(np.prod(shape)) != receipt["input_voxels"]
            or receipt["ooc"]["downsample"] != 2
            or receipt.get("contaminated", False)
            or receipt.get("timing_valid") is False
            or receipt["peak_private_gb"] > receipt["ram_cap_gb"]
            or receipt["windows_free_min_gb"] < 20
            or memory.private_gb.max() > receipt["peak_private_gb"] + 0.02
        ):
            raise ValueError(f"Native Windows receipt is inconsistent: {run['arm']}")
        # Job time includes mask saving, excluding model loading and harness startup.
        if receipt["job_seconds"] < receipt["ooc"]["seconds"] + receipt["save_seconds"] - 0.1:
            raise ValueError(f"Windows timing window is inconsistent: {run['arm']}")
        roi = receipt["ooc"]["roi"]
        cellpose_voxels = np.prod([roi[1] - roi[0], roi[3] - roi[2], roi[5] - roi[4]])
        rows.append(
            dict(
                series=run["series"],
                point=run["point"],
                variant="OOC",
                platform="win32",
                ok=True,
                status=receipt["state"],
                x_gvox=receipt["input_voxels"] / 1e9,
                reported_x_gvox=np.nan,
                cellpose_gvox=cellpose_voxels / 1e9,
                input_gvox=receipt["input_voxels"] / 1e9,
                wall_s=receipt["job_seconds"],
                ram_gb=receipt["peak_private_gb"],
                ram_tree_gb=receipt["peak_rss_gb"],
                gpu_gb=receipt["gpu_device_peak_gb"],
                scratch_gb=receipt["scratch_peak_gb"],
                n_nuclei=receipt["n_nuclei"],
                n_cells=np.nan,
                volume_corrected=False,
                receipt=f"data/{snapshot}/" + run["files"]["result.json"],
                code_sha=receipt["code_sha"],
                plot_eligible=True,
                exclusion_reason="",
                completion="complete",
                plot_variant="OOC_WIN",
                rss_method="Windows process working set",
                ram_method="Windows private committed bytes",
                source_snapshot=snapshot,
                output_mask_sha256=run["output_mask"]["sha256"],
            )
        )
    return pd.DataFrame(rows)


def beaker_points(snapshot: str = BEAKER_SNAPSHOT) -> pd.DataFrame:
    """Completed Beaker H200 receipts: other hardware, outside the workstation curves and fits."""
    index = snapshot_root(snapshot) / "source_index.json"
    record_read(index)
    manifest = json.loads(index.read_text())
    rows = []
    for run in manifest["runs"]:
        receipt = json.loads(
            frozen_path(run["files"]["result.json"], snapshot=snapshot).read_text()
        )
        metadata = json.loads(
            frozen_path(run["files"]["metadata.json"], snapshot=snapshot).read_text()
        )
        volume = json.loads(
            frozen_path(run["files"]["input_volume.json"], snapshot=snapshot).read_text()
        )
        params = json.loads(
            frozen_path(run["files"]["job/params.json"], snapshot=snapshot).read_text()
        )
        monitor = pd.read_csv(frozen_path(run["files"]["monitor.tsv"], snapshot=snapshot), sep="\t")
        frozen_path(run["files"]["run.log"], snapshot=snapshot)
        shape, done = run["output_mask"]["shape"], run["log_completion"]
        if np.iinfo(np.dtype(run["output_mask"]["dtype"])).max < receipt["n_nuclei"]:
            raise ValueError(f"Output label dtype is too small: {run['arm']}")
        if (
            receipt["state"] != "complete"
            or receipt["output_shape"] != shape
            or metadata["original_shape"] != shape
            or volume["shape"] != shape
            or int(np.prod(shape)) != receipt["input_voxels"]
            or volume["voxels"] != receipt["input_voxels"]
            or metadata["downsample"] != 2
            or done["n_nuclei"] != receipt["n_nuclei"]
            or monitor.tree_anon_gib.max() > receipt["peak_private_gb"] + 0.02
            or monitor.tree_rss_gib.max() > receipt["peak_rss_gb"] + 0.02
        ):
            raise ValueError(f"Beaker receipt is inconsistent: {run['arm']}")
        # Job time includes mask saving, excluding model loading and harness startup.
        if receipt["job_seconds"] < done["segmentation_seconds"] + receipt["save_seconds"] - 0.5:
            raise ValueError(f"Beaker timing window is inconsistent: {run['arm']}")
        # The network sees the ROI box at 2x, or the whole downsampled volume without one.
        roi = metadata["roi"] or [0, -(-shape[0] // 2), 0, -(-shape[1] // 2), 0, -(-shape[2] // 2)]
        cellpose_voxels = np.prod([roi[1] - roi[0], roi[3] - roi[2], roi[5] - roi[4]])
        rows.append(
            dict(
                series=run["series"],
                point=run["point"],
                variant="OOC",
                platform="linux_beaker",
                ok=True,
                status=receipt["state"],
                x_gvox=receipt["input_voxels"] / 1e9,
                reported_x_gvox=np.nan,
                cellpose_gvox=cellpose_voxels / 1e9,
                input_gvox=receipt["input_voxels"] / 1e9,
                wall_s=receipt["job_seconds"],
                ram_gb=receipt["peak_private_gb"],
                ram_tree_gb=receipt["peak_rss_gb"],
                gpu_gb=receipt["gpu_device_peak_gb"],
                # the harness's walk misses unlinked scratch files; the run logs its own total
                scratch_gb=done["scratch_gib"],
                n_nuclei=receipt["n_nuclei"],
                n_cells=np.nan,
                volume_corrected=False,
                receipt=f"data/{snapshot}/" + run["files"]["result.json"],
                code_sha=receipt["code_sha"],
                plot_eligible=True,
                exclusion_reason="",
                completion="complete",
                plot_variant="OOC_BEAKER",
                rss_method="Linux process-tree RSS, including mapped scratch pages",
                ram_method="Linux process-tree anonymous RSS",
                source_snapshot=snapshot,
                output_mask_sha256=run["output_mask"]["sha256"],
                roi_detection=str(params["seg_roi_enable"]).lower() == "true",
                gpu_model=receipt["gpu"].split(",")[0],
            )
        )
    return pd.DataFrame(rows)


def segmentation_points() -> pd.DataFrame:
    """Check regenerated input volumes; retain all attempts and source exclusions."""
    frame = snapshot_csv("raw/segmentation/points.csv", snapshot=SEGMENTATION_SNAPSHOT)
    if frame.superseded.isna().any() or frame.superseded.dtype != bool:
        raise ValueError("Every segmentation attempt needs a boolean superseded flag")
    keys = ["series", "point", "variant", "platform"]
    if frame[~frame.superseded].duplicated(keys).any():
        raise ValueError("Duplicated current segmentation point")
    frame["source_variant"] = frame.variant
    frame["reported_x_gvox"] = frame.x_gvox
    frame["input_gvox"] = frame.x_gvox
    frame["volume_corrected"] = False
    frame["receipt"] = ""
    frame["source_code_sha"] = frame.code_sha.fillna("")
    frame["plot_eligible"] = False
    frame["exclusion_reason"] = "superseded Windows implementation"
    frame["completion"] = "excluded"
    frame["plot_variant"] = frame.variant
    frame["source_snapshot"] = SEGMENTATION_SNAPSHOT
    frame["rss_method"] = "unverified earlier Windows measure"
    frame["ram_method"] = "unverified earlier Windows measure"
    native = pd.concat(
        [native_windows_points(), native_windows_points(WINDOWS_COMPLETION_SNAPSHOT)],
        ignore_index=True,
    ).set_index(["series", "point"])
    if native.index.duplicated().any():
        raise ValueError("Duplicated native Windows receipt")
    for i, row in frame.iterrows():
        if row.superseded:
            continue
        if row.platform == "win32":
            if row.variant == "C0-win":
                frame.loc[i, "exclusion_reason"] = (
                    "reused unchanged C0 exactness control; not a final-code Windows scaling run"
                )
                continue
            if row.variant != "OOC-win":
                raise ValueError(f"Unverified current Windows variant: {row.variant}")
            verified = native.loc[(row.series, row.point)]
            for column in (
                "x_gvox",
                "cellpose_gvox",
                "wall_s",
                "ram_gb",
                "ram_tree_gb",
                "gpu_gb",
                "scratch_gb",
                "n_nuclei",
                "n_cells",
            ):
                if not np.isclose(row[column], verified[column], equal_nan=True):
                    raise ValueError(
                        f"Windows source disagrees with receipt: {row.point}, {column}"
                    )
            if not row.ok or not verified.code_sha.startswith(row.source_code_sha):
                raise ValueError(f"Windows completion/code disagrees: {row.point}")
            for column in (
                "variant",
                "receipt",
                "code_sha",
                "plot_eligible",
                "exclusion_reason",
                "completion",
                "plot_variant",
                "rss_method",
                "ram_method",
                "output_mask_sha256",
                "source_snapshot",
            ):
                frame.loc[i, column] = verified[column]
            continue
        if row.platform != "wsl":
            raise ValueError(f"Unverified segmentation platform: {row.platform}")
        ooc = row.variant == "OOC"
        arm = f"{'ooc__' if ooc else ''}{row.series}__{row.point}__{row.variant}__trt16"
        receipt_path = (
            f"raw/segmentation/receipts/{'out_of_core' if ooc else 'in_memory'}/{arm}/point.json"
        )
        receipt = json.loads(frozen_path(receipt_path).read_text())
        input_gvox = (receipt.get("input_voxels") or receipt["x_vox"]) / 1e9
        if not np.isclose(input_gvox, row.x_gvox):
            raise ValueError(f"Regenerated input volume disagrees with receipt: {arm}")
        if not np.isclose(receipt["wall_s"], row.wall_s, atol=0.02):
            raise ValueError(f"Segmentation time disagrees with receipt: {arm}")
        if row.source_code_sha and not receipt["code_sha"].startswith(row.source_code_sha):
            raise ValueError(f"Segmentation code disagrees with receipt: {arm}")
        frame.loc[i, "receipt"] = f"data/{SNAPSHOT}/{receipt_path}"
        frame.loc[i, "code_sha"] = receipt["code_sha"]
        frame.loc[i, "plot_eligible"] = not receipt.get("contaminated", False)
        frame.loc[i, "exclusion_reason"] = "contaminated run" if receipt.get("contaminated") else ""
        frame.loc[i, "completion"] = "complete" if row.ok else "limit"
        frame.loc[i, "rss_method"] = "WSL process-tree RSS"
        frame.loc[i, "ram_method"] = "WSL anonymous RSS"
        if row.ok and receipt.get("timing_valid") is False:
            raise ValueError(f"Finished segmentation timing is invalid: {arm}")
    # Import completed receipts not yet present in the producer's compiled table.
    # Keep that table and every previously published source snapshot unchanged.
    existing_windows = set(
        frame.loc[frame.platform.eq("win32") & ~frame.superseded, ["series", "point"]].itertuples(
            index=False, name=None
        )
    )
    additions = native.loc[~native.index.isin(existing_windows)].reset_index()
    if not additions.empty:
        additions["source_variant"] = "OOC-win"
        additions["source_code_sha"] = additions.code_sha
        additions["superseded"] = False
        frame = pd.concat([frame, additions], ignore_index=True)
    # The workstation series all ran with ROI detection on. Without it the intensity stretch
    # spans the background, so an ROI-off count is a different quantity: such a point keeps
    # its timing and memory, but no count curve or count axis may use it.
    frame["count_comparable"] = True
    beaker = beaker_points()
    beaker["count_comparable"] = beaker.roi_detection
    beaker["source_variant"] = "OOC-beaker"
    beaker["source_code_sha"] = beaker.code_sha
    beaker["superseded"] = False
    frame = pd.concat([frame, beaker], ignore_index=True)
    if frame[frame.plot_eligible].duplicated(keys).any():
        raise ValueError("Duplicated plotted segmentation point")
    # Same source stack must have one input volume across implementations.
    for key, group in frame[frame.plot_eligible].groupby(["series", "point"]):
        if not np.allclose(group.input_gvox, group.input_gvox.iloc[0]):
            raise ValueError(f"Input volumes disagree across implementations: {key}")
        completed = group[group.completion == "complete"]
        for column in ("n_nuclei", "n_cells"):
            if completed[column].dropna().nunique() > 1:
                raise ValueError(f"Completed object counts disagree: {key}, {column}")
    return frame


def exactness_summary() -> dict:
    frame = snapshot_csv("raw/segmentation/compare.csv")
    return {
        "comparisons": len(frame),
        "distinct_output_files": len(frame[["arm", "file"]].drop_duplicates()),
        "byte_identical": int(frame.same_file_sha256.sum()),
        "array_identical": int(frame.same_array.sum()),
        "changed_voxels": int(frame.voxels_differ.sum()),
    }


def coverage_table(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Account for every source row, including superseded and contaminated attempts."""
    rows = []
    for key, group in frame.groupby(groups, dropna=False):
        plotted = group[group.plot_eligible]
        rows.append(
            dict(
                zip(groups, key if isinstance(key, tuple) else (key,), strict=True),
                source_rows=len(group),
                plotted_rows=len(plotted),
                completed=int(plotted.completion.eq("complete").sum()),
                timeout_incumbents=int(plotted.completion.eq("incumbent").sum()),
                limit_attempts=int(plotted.completion.eq("limit").sum()),
                excluded_rows=int((~group.plot_eligible).sum()),
            )
        )
    return pd.DataFrame(rows)


def fitted_slopes(frame: pd.DataFrame, x: str, y: str, groups: list[str]) -> pd.DataFrame:
    """Descriptive log-log exponent and OLS 95% CI, limited to finished points."""
    from scipy.stats import linregress, t

    rows = []
    for key, group in frame[frame.completion == "complete"].groupby(groups):
        good = group[[x, y]].dropna()
        good = good[(good[x] > 0) & (good[y] > 0)]
        if len(good) < 3:
            continue
        result = linregress(np.log(good[x]), np.log(good[y]))
        delta = t.ppf(0.975, len(good) - 2) * result.stderr
        rows.append(
            dict(
                zip(groups, key if isinstance(key, tuple) else (key,), strict=True),
                metric=y,
                x=x,
                n=len(good),
                exponent=result.slope,
                lower95=result.slope - delta,
                upper95=result.slope + delta,
                min_x=good[x].min(),
                max_x=good[x].max(),
                r_squared_log=result.rvalue**2,
            )
        )
    return pd.DataFrame(rows)
