"""Reference-free boundary validation on the matched Figure 2 / Figure 3 subset.

The matched benchmark scores every prediction against a restored-cpdino
reference, so its accuracy curves are bounded by how well that reference's own
boundaries sit on the image. This workflow measures boundaries against the
image itself, for every model and input, from the SAVED Figure 2/3 masks and
images (no inference is rerun):

* **Alignment score** -- mean gradient on the object's boundary voxels over the
  mean gradient in the dilated-mask region of the field of view (> 1: the
  boundary sits on stronger-than-average edges). Contrast-dependent by design:
  it measures edge *evidence*.
* **Normal offset** -- distance (um) along the outward surface normal from the
  mask surface to the NEAREST significant edge (a local gradient maximum rising
  3 SD of the local gradient noise above the profile minimum) within +/-1.5 um, a
  window that covers the axial PSF of both channels. Contrast cancels, so it
  measures edge *placement*; it is compared with the lateral and axial
  diffraction limits (FWHM) of each channel. Surface with no such edge within
  1.5 um is reported separately (``no_edge_fraction``), not scored. (Taking the
  strongest peak in the window instead captured neighbouring membranes, chromatin
  and adjacent nuclei, and made the offset grow with the window.)

Two scorings, because they answer different questions:

* ``restored_image`` -- every mask on its stack's restored-image gradient: did
  the boundary land on the true edge?
* ``own_input`` -- each mask on the image it was segmented from (raw masks on
  the raw image), as in the original boundary-alignment analysis: image quality
  and segmentation together.

For Figure 3 the saved ``cell_before_harmonization.tif`` masks are also scored
(``pre_harmonization``, offsets only), to separate the cells-by-nuclei boundary
expansion from the model.

**Comparisons are paired.** Raw input misses the dimmest objects, and those are
the ones that pull the restored pooled median down, so raw and restored are
compared only on reference objects both inputs of that model detected
(``paired``); detection itself is Figures 2/3's recall panels.

**Shape** is each object's surface-area-to-volume ratio over that of the ellipsoid
with its own second-moment axes at its volume (``sa_v_ratio``; 1 for a smooth
ellipsoid, higher for a rougher or more irregular boundary), from
``bfs-figures boundary-alignment-shape``, which measures the area on the smoothed
surface rather than the voxel staircase. Objects cut by the stack edge have none.

**Axes match Figures 2 and 3.** Each retained reference object keeps its
published z-centroid and local raw-image CNR from
``figure{2,3}_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz``
and takes its y value from the prediction it overlaps best there
(``best_prediction_id``); binning is the expression used for those panels
(10 um depth bins, 1-unit CNR bins with 0 <= CNR < 20, n >= 30). Curves are bin
medians with interquartile ranges.

The subset is 4 stacks per irradiance and channel (the main-panel stack plus
three spread across reference CNR), not all 25.

#production #vast

## Example usage

```bash
bfs-figures boundary-alignment
```
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.data_locations import archive_path, readable, workstation_path
from bfs_figures.settings.panels import repo_root

ANALYSIS_ROOT = archive_path(
    "Fig2-4_S2-S6_TablesS1-S2_segmentation_benchmarks/"
    "regen_run_outputs/BFS_repro_main_20261027/republish_v5/s3s5"
)
"""The analysis behind the current S3 and S5 tables (masks regenerated at BFS defadd9e6)."""
RESULTS_ROOT = ANALYSIS_ROOT / "matched_benchmark_results"  # every mask, restored-image gradient
RAW_IMAGE_ROOT = ANALYSIS_ROOT / "matched_benchmark_results_raw_image"  # raw masks, raw image
SHIFTS_ROOT = ANALYSIS_ROOT / "matched_benchmark_results_shifts"  # masks moved +/-1-2 px
SHIFTS = (-2, -1, 1, 2)
PREHARM_ROOT = ANALYSIS_ROOT / "matched_benchmark_results_preharmonization"  # CAAX, restored image
METRIC_SCRIPT = archive_path(
    "Fig6_S1_S8-S11_TableS4_organoid_and_scaling/published_run_records/"
    "seg_boundary_alignment_score/optimized/boundary_alignment_metric.py"
)
"""The edge metric these results were computed with (F:\\seg_boundary_alignment_score)."""
MASK_MANIFEST = ANALYSIS_ROOT / "optimized/manifest.json"  # saved Fig 2/3 image and mask paths
OUTPUT_DIR = DATA_DIR / "boundary_alignment_2026-09-28"
FULL_TABLES = repo_root() / "results" / "boundary_alignment_tables"
"""Every column, every scoring (not committed); the archived run's are in
ANALYSIS_ROOT/matched_benchmark_tables."""
# The committed per-object table keeps what the figures, the crop selection and a
# reader checking a panel need; the full table stays with the analysis.
COMMITTED_COLUMNS = (
    "scoring",
    "stack",
    "power",
    "model",
    "input",
    "condition",
    "gt_label",
    "z_um",
    "local_cnr",
    "local_cnr_whole_cell",
    "best_iou",
    "best_prediction_id",
    "paired",
    "alignment_score",
    "no_abs_offset_median_um",
    "no_abs_offset_lateral_median_um",
    "no_abs_offset_axial_median_um",
    "no_offset_median_um",
    "no_resolvable_fraction",
    "no_abs_offset_shared_median_um",
    "no_offset_exterior_median_um",
    "sphericity",
    "solidity",
    "sa_v_ratio",
    "roughness",
    "no_ridge_fraction_median",
    "edge_ceiling",
    "edge_fraction_of_ceiling",
    "sa_v_um",
    "axis_b_over_a",
    "axis_c_over_a",
)


def committed_table(objects: pd.DataFrame) -> pd.DataFrame:
    """Figure columns only, 4 significant figures, without the pre-harmonisation rows
    (those enter only the summary)."""
    keep = objects[objects.scoring != "pre_harmonization"]
    keep = keep[[c for c in COMMITTED_COLUMNS if c in keep.columns]].copy()
    floats = keep.select_dtypes("float").columns.difference(["best_prediction_id", "gt_label"])
    keep[floats] = keep[floats].apply(lambda col: col.map(lambda v: float(f"{v:.4g}")))
    # label ids stay integers (a NaN in another scoring's rows upcasts them to float)
    return keep.astype({c: "Int64" for c in ("gt_label", "best_prediction_id") if c in keep})


REFERENCE_TABLES = {
    2: DATA_DIR
    / "figure2_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz",
    3: DATA_DIR
    / "figure3_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz",
}
SUBSET = {
    2: (
        "F2-H-S24",
        "F2-H-S17",
        "F2-H-S00",
        "F2-H-S05",
        "F2-L-S21",
        "F2-L-S14",
        "F2-L-S11",
        "F2-L-S05",
    ),
    3: (
        "F3-H-S00",
        "F3-H-S17",
        "F3-H-S13",
        "F3-H-S07",
        "F3-L-S00",
        "F3-L-S08",
        "F3-L-S12",
        "F3-L-S18",
    ),
}
MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")
MIN_BIN_N = 30
SEARCH_UM = 1.5

# Nikon Plan Apo 40x/1.25 NA water (n = 1.33); emission ~0.70 um (H2B, miRFP) and
# ~0.51 um (CAAX, mEGFP). FWHM formulas as in the validation methods text.
NA, RI = 1.25, 1.33
EMISSION_UM = {2: 0.70, 3: 0.51}


def psf_fwhm_um(number: int) -> tuple[float, float]:
    """(lateral 0.51 lambda/NA, axial 2 n lambda/NA^2) FWHM in um."""
    lam = EMISSION_UM[number]
    return 0.51 * lam / NA, 2 * RI * lam / NA**2


# per-object column -> curve row stem
METRICS = {
    "alignment_score": "alignment",
    "no_abs_offset_median_um": "abs_offset",
    "no_abs_offset_lateral_median_um": "abs_offset_lateral",
    "no_abs_offset_axial_median_um": "abs_offset_axial",
    "no_offset_median_um": "signed_offset",
    "no_resolvable_fraction": "resolvable",
    "no_ridge_fraction_median": "ridge",
    "no_iou_ceiling": "iou_ceiling",  # diagnostic only; not a bound on Fig 2/3 IoU (see manifest)
}
# the metric script's own sa_volume_ratio is measured on the voxel staircase, which
# over-states the area by about half at these voxels, so it is not carried
SHAPE_COLUMNS = ("sphericity", "solidity")
SA_V_COLUMNS = ("sa_v_ratio", "roughness", "sa_v_um", "axis_b_over_a", "axis_c_over_a")
SA_V_BIN, SA_V_DOMAIN = 0.05, (0.95, 1.6)
ROUGHNESS_DOMAIN = (0.95, 1.6)  # surface over its 0.4-um-smoothed area; ~1 = smooth
ALIGNMENT_COLUMNS = (
    "label_id",
    "alignment_score",
    "percentile_rank",
    "local_cnr",
    "object_z_centroid",
    *SHAPE_COLUMNS,
)


def load_predictions(
    results_root: Path, stacks, inputs=("raw", "restored"), require_alignment=True
) -> pd.DataFrame:
    """Per-object alignment and normal-offset metrics for every expected prediction.

    Every (stack, model, input) must have been scored: a missing result would
    silently shrink a cohort, so the run stops and names what is missing.
    """
    frames, missing = [], []
    for stack in stacks:
        for model in MODELS:
            for inp in inputs:
                key = f"{model}_{inp}"
                offsets = results_root / stack / f"{key}_normal_offset.csv"
                alignment = results_root / stack / f"{key}.csv"
                needed = (offsets, alignment) if require_alignment else (offsets,)
                absent = [str(p) for p in needed if not p.exists()]
                if absent:
                    missing += absent
                    continue
                merged = pd.read_csv(offsets)
                if alignment.exists():
                    a = pd.read_csv(alignment)
                    a = a[[c for c in ALIGNMENT_COLUMNS if c in a.columns]]
                    a = a.rename(columns={"local_cnr": "gradient_script_local_cnr"})
                    merged = a.merge(merged, on="label_id", how="outer", validate="one_to_one")
                merged.insert(0, "input", inp)
                merged.insert(0, "model", model)
                merged.insert(0, "stack", stack)
                frames.append(merged)
    if missing:
        raise SystemExit(f"{len(missing)} expected result file(s) missing, e.g. {missing[:3]}")
    return pd.concat(frames, ignore_index=True)


def attach_shape(predictions: pd.DataFrame, number: int, masks: str) -> pd.DataFrame:
    """Add the SA:V columns of each prediction, from ``boundary-alignment-shape``.

    ``masks`` is ``saved`` or ``pre_harmonization`` (different label ids). An object
    touching the stack edge has no SA:V: its cut face is not its surface.
    """
    path = FULL_TABLES / f"figure{number}_shape.csv.gz"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `bfs-figures boundary-alignment-shape` first")
    shape = pd.read_csv(path)
    lacking = [c for c in SA_V_COLUMNS if c not in shape.columns]
    if lacking:
        # an older cache would otherwise add these columns as NaN for every object
        raise SystemExit(
            f"{path.name} lacks column(s) {lacking}; rerun `bfs-figures boundary-alignment-shape`"
        )
    shape = shape[shape.masks == masks].drop(columns="masks")
    keys = ["stack", "model", "input"]
    absent = set(predictions[keys].itertuples(index=False, name=None)) - set(
        shape[keys].itertuples(index=False, name=None)
    )
    if absent:
        raise SystemExit(
            f"{path.name} lacks {len(absent)} {masks} mask(s), e.g. {sorted(absent)[:3]}; "
            "rerun `bfs-figures boundary-alignment-shape`"
        )
    shape.loc[shape.touches_border, list(SA_V_COLUMNS)] = np.nan
    return predictions.merge(
        shape[[*keys, "label_id", "touches_border", *SA_V_COLUMNS]],
        on=[*keys, "label_id"],
        how="left",
        validate="one_to_one",
    )


def join_to_references(
    number: int, predictions: pd.DataFrame, reference: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per retained reference object with its best prediction's metrics.

    Several references may share one best prediction (a merge), so the join is
    many-to-one; a reference with best IoU 0 has no prediction and no metrics.
    """
    ref = pd.read_csv(REFERENCE_TABLES[number]) if reference is None else reference
    scored = set(predictions["stack"])
    ref = ref[ref["stack"].isin(scored) & ref.retained]
    cols = [
        "stack",
        "power",
        "model",
        "input",
        "gt_label",
        "z_um",
        "local_cnr",
        "best_iou",
        "best_prediction_id",
    ]
    ref = ref[cols].copy()
    pred = predictions.rename(columns={"label_id": "best_prediction_id"})
    joined = ref.merge(
        pred,
        on=["stack", "model", "input", "best_prediction_id"],
        how="left",
        validate="many_to_one",
    )
    blank = [c for c in pred.columns if c not in ("stack", "model", "input", "best_prediction_id")]
    joined.loc[joined.best_iou <= 0, blank] = np.nan
    joined["condition"] = joined["input"].replace({"restored": "preprocessed"})
    return joined


def mark_paired(objects: pd.DataFrame) -> pd.DataFrame:
    """``paired``: both inputs of this model DETECTED this reference object (best IoU > 0).

    Pairing is on detection, not on a metric being defined: an object whose
    boundary has no edge within the search range has no offset, and dropping it
    from both inputs would hide exactly the badly placed masks. Each metric's own
    missing values are left to that metric.
    """
    keys = (
        ["scoring", "stack", "model", "gt_label"]
        if "scoring" in objects
        else ["stack", "model", "gt_label"]
    )
    detected = objects.best_iou.fillna(0) > 0
    n_inputs = detected.groupby([objects[k] for k in keys]).transform("sum")
    return objects.assign(paired=detected & (n_inputs == 2))


def curves(objects: pd.DataFrame) -> pd.DataFrame:
    """Per-bin median and interquartile range, on the Figure 2/3 bins.

    Bin centres, the CNR domain and the n >= 30 floor are the expressions of
    render_matched_benchmark.panel_tables; ``y`` is the median over objects in the
    bin, ``y_lo``/``y_hi`` its 25th/75th percentiles. Only ``paired`` objects are
    binned when that column is present. SA:V bins (0.05 wide, 0.95-1.6) give the
    alignment-versus-shape trend.
    """
    if "paired" in objects:
        objects = objects[objects.paired]
    group = (
        ["scoring", "power", "model", "condition"]
        if "scoring" in objects
        else ["power", "model", "condition"]
    )
    axes = [("z_um", 10, "z_centroid_um", None), ("local_cnr", 1, "local_cnr", (0, 20))]
    if "sa_v_ratio" in objects:
        axes.append(("sa_v_ratio", SA_V_BIN, "sa_v_ratio", SA_V_DOMAIN))
    if "roughness" in objects:
        axes.append(("roughness", 0.02, "roughness", ROUGHNESS_DOMAIN))
    out = []
    for xcol, width, suffix, domain in axes:
        for metric, stem in METRICS.items():
            if metric not in objects:
                continue
            selected = objects[np.isfinite(objects[xcol]) & np.isfinite(objects[metric])].copy()
            if domain is not None:
                selected = selected[(selected[xcol] >= domain[0]) & (selected[xcol] < domain[1])]
            selected["x"] = np.floor(selected[xcol] / width) * width + width / 2
            b = (
                selected.groupby([*group, "x"])[metric]
                .agg(
                    y="median",
                    y_lo=lambda v: v.quantile(0.25),
                    y_hi=lambda v: v.quantile(0.75),
                    n="count",
                )
                .reset_index()
            )
            b = b[b.n >= MIN_BIN_N]
            b["row"] = f"{stem}_vs_{suffix}"
            out.append(b)
    return pd.concat(out, ignore_index=True)


def _median_if(groups, column):
    """Group medians of a column older result files may not have (NaN when absent)."""
    return groups[column].median() if column in groups.obj.columns else np.nan


def summary(objects: pd.DataFrame) -> pd.DataFrame:
    """Per scoring x power x model x input: detection, pooled and paired medians."""
    keys = (
        ["scoring", "power", "model", "condition"]
        if "scoring" in objects
        else ["power", "model", "condition"]
    )
    g = objects.groupby(keys)
    p = objects[objects.paired].groupby(keys) if "paired" in objects else g
    s = pd.DataFrame(
        {
            "n_reference": g.size(),
            "n_scored": g.no_abs_offset_median_um.count(),
            "n_paired": p.size(),
            "mean_best_iou": g.best_iou.mean(),
            "alignment_score_median": _median_if(g, "alignment_score"),
            "alignment_score_paired_median": _median_if(p, "alignment_score"),
            "alignment_score_gt1_fraction_paired": (
                p.alignment_score.apply(lambda v: float((v.dropna() > 1).mean()))
                if "alignment_score" in objects
                else np.nan
            ),
            "abs_offset_median_um": g.no_abs_offset_median_um.median(),
            "abs_offset_paired_median_um": p.no_abs_offset_median_um.median(),
            "abs_offset_lateral_paired_median_um": _median_if(p, "no_abs_offset_lateral_median_um"),
            "abs_offset_axial_paired_median_um": _median_if(p, "no_abs_offset_axial_median_um"),
            "signed_offset_paired_median_um": p.no_offset_median_um.median(),
            "resolvable_fraction_median": _median_if(g, "no_resolvable_fraction"),
            "no_edge_fraction_paired_median": (
                1 - p.no_resolvable_fraction.median()
                if "no_resolvable_fraction" in objects
                else np.nan
            ),
            "iou_ceiling_median": _median_if(g, "no_iou_ceiling"),
            "shared_fraction_median": _median_if(g, "no_shared_fraction"),
            "abs_offset_shared_median_um": _median_if(p, "no_abs_offset_shared_median_um"),
            "signed_offset_shared_median_um": _median_if(p, "no_offset_shared_median_um"),
            "abs_offset_exterior_median_um": _median_if(p, "no_abs_offset_exterior_median_um"),
            "signed_offset_exterior_median_um": _median_if(p, "no_offset_exterior_median_um"),
            "sphericity_paired_median": _median_if(p, "sphericity"),
            "solidity_paired_median": _median_if(p, "solidity"),
            "sa_v_ratio_paired_median": _median_if(p, "sa_v_ratio"),
            "axis_b_over_a_paired_median": _median_if(p, "axis_b_over_a"),
            "axis_c_over_a_paired_median": _median_if(p, "axis_c_over_a"),
        }
    )
    return s.reset_index()


def best_matches(reference_path, prediction_path) -> pd.DataFrame:
    """Per reference label: the prediction label with the largest IoU, and that IoU.

    The rule of the Figure 2/3 reference tables (``best_prediction_id``/``best_iou``),
    recomputed for masks those tables do not cover.
    """
    import tifffile

    # The manifests record workstation paths; read their archive copies.
    ref = tifffile.imread(readable(reference_path)).astype(np.int64)
    pred = tifffile.imread(readable(prediction_path)).astype(np.int64)
    m = int(pred.max()) + 1
    fg = ref > 0
    inter = np.bincount(ref[fg] * m + pred[fg])
    ref_size = np.bincount(ref.ravel())
    pred_size = np.bincount(pred.ravel(), minlength=m)
    nz = np.flatnonzero(inter)
    g, q, c = nz // m, nz % m, inter[nz]
    keep = q > 0
    g, q, c = g[keep], q[keep], c[keep]
    iou = c / (ref_size[g] + pred_size[q] - c)
    best = (
        pd.DataFrame({"gt_label": g, "best_prediction_id": q, "best_iou": iou})
        .sort_values(["gt_label", "best_iou"], ascending=[True, False])
        .drop_duplicates("gt_label")
    )
    labels = np.flatnonzero(ref_size)
    labels = labels[labels > 0]
    return (
        pd.DataFrame({"gt_label": labels})
        .merge(best, on="gt_label", how="left")
        .fillna({"best_prediction_id": 0, "best_iou": 0.0})
        .astype({"best_prediction_id": int})
    )


def preharmonization_reference(number: int) -> pd.DataFrame:
    """The Figure 3 reference table re-matched to the saved pre-harmonisation cell masks.

    Harmonisation relabels cells (the same id covers different voxels before and
    after), so the harmonised ``best_prediction_id`` cannot be used for these
    masks; each reference cell is matched by overlap instead. Cached with the
    full tables.
    """
    cache = FULL_TABLES / f"figure{number}_preharmonization_best_matches.csv"
    matches = pd.read_csv(cache) if cache.exists() else None
    expected = {(st, m, i) for st in SUBSET[number] for m in MODELS for i in ("raw", "restored")}
    if (
        matches is not None
        and set(matches[["stack", "model", "input"]].itertuples(index=False, name=None)) != expected
    ):
        matches = None  # cache covers a different subset: rebuild rather than use stale matches
    if matches is None:
        manifest = {e["stack"]: e for e in json.loads(MASK_MANIFEST.read_text())}
        frames = []
        for stack in SUBSET[number]:
            e = manifest[stack]
            for model in MODELS:
                for inp in ("raw", "restored"):
                    pre = (
                        Path(e["predictions"][f"{model}_{inp}"]).parent
                        / "cell_before_harmonization.tif"
                    )
                    frames.append(
                        best_matches(e["reference"], pre).assign(
                            stack=stack, model=model, input=inp
                        )
                    )
        matches = pd.concat(frames, ignore_index=True)
        FULL_TABLES.mkdir(parents=True, exist_ok=True)
        matches.to_csv(cache, index=False)
    ref = pd.read_csv(REFERENCE_TABLES[number]).drop(columns=["best_prediction_id", "best_iou"])
    return ref.merge(
        matches, on=["stack", "model", "input", "gt_label"], how="left", validate="one_to_one"
    )


def attach_edge_ceiling(objects: pd.DataFrame, shifts_root: Path = SHIFTS_ROOT) -> pd.DataFrame:
    """Per reference object: the empirical edge ceiling on the restored image.

    ``edge_ceiling`` is the highest achievable-edge fraction any of the object's
    masks (every model and input) reaches as saved or grown/shrunk in XY by 1-2 px
    (``scripts/boundary_alignment_shift_ceiling.py``); ``edge_fraction_of_ceiling``
    is each mask's own fraction over it. A mask at the ceiling cannot be improved by
    moving its boundary in or out. Only ``restored_image`` rows get the columns.
    """
    restored = objects[objects.scoring == "restored_image"]
    stacks = sorted(set(restored["stack"]))
    frames, missing = [], []
    for stack in stacks:
        for model in MODELS:
            for inp in ("raw", "restored"):
                for k in SHIFTS:
                    path = shifts_root / stack / f"{model}_{inp}_shift{k}.csv"
                    if not path.exists():
                        missing.append(str(path))
                        continue
                    f = pd.read_csv(path, usecols=["label_id", "no_ridge_fraction_median"])
                    frames.append(f.assign(stack=stack, model=model, input=inp))
    if missing:
        raise SystemExit(
            f"{len(missing)} shifted-mask result(s) missing, e.g. {missing[:2]}; run "
            "scripts/boundary_alignment_shift_ceiling.py"
        )
    moved = pd.concat(frames, ignore_index=True).rename(
        columns={"label_id": "best_prediction_id", "no_ridge_fraction_median": "moved"}
    )
    keys = ["stack", "model", "input", "best_prediction_id"]
    best_moved = moved.groupby(keys).moved.max().reset_index()
    joined = restored[["stack", "gt_label", *keys[1:], "no_ridge_fraction_median"]].merge(
        best_moved, on=keys, how="left"
    )
    joined["best"] = joined[["no_ridge_fraction_median", "moved"]].max(axis=1)
    ceiling = joined.groupby(["stack", "gt_label"]).best.max().rename("edge_ceiling")
    out = objects.merge(ceiling.reset_index(), on=["stack", "gt_label"], how="left")
    out.loc[out.scoring != "restored_image", "edge_ceiling"] = np.nan
    out["edge_fraction_of_ceiling"] = out.no_ridge_fraction_median / out.edge_ceiling
    return out


def attach_membrane_cnr(objects: pd.DataFrame, directory: Path) -> pd.DataFrame:
    """CAAX: make ``local_cnr`` the membrane CNR, keeping the whole-mask value.

    ``scripts/boundary_alignment_membrane_cnr.py`` measures each reference cell's
    boundary-shell mean on the raw image against the Figure 3 local-CNR background;
    CAAX labels only the membrane, so the whole-mask mean understates its contrast.
    The whole-mask value stays as ``local_cnr_whole_cell``.
    """
    path = directory / "figure3" / "membrane_shell.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run scripts/boundary_alignment_membrane_cnr.py")
    shell = pd.read_csv(path, usecols=["stack", "gt_label", "membrane_cnr"])
    out = objects.rename(columns={"local_cnr": "local_cnr_whole_cell"}).merge(
        shell, on=["stack", "gt_label"], how="left", validate="many_to_one"
    )
    missing = out.loc[out.membrane_cnr.isna(), ["stack", "gt_label"]].drop_duplicates()
    if len(missing):
        # curves() would otherwise drop these cells from the CNR axis without a word
        raise SystemExit(
            f"{len(missing)} reference cell(s) have no membrane CNR in {path.name}, e.g. "
            f"{list(missing.itertuples(index=False, name=None))[:3]}; rerun "
            "scripts/boundary_alignment_membrane_cnr.py"
        )
    return out.rename(columns={"membrane_cnr": "local_cnr"})


def ceiling_curves(objects: pd.DataFrame) -> pd.DataFrame:
    """The edge ceiling binned like the data, one series per irradiance (``model``
    ``perfect_mask``): each reference object any model paired, once."""
    paired = objects[(objects.scoring == "restored_image") & objects.paired]
    one = (
        paired.drop_duplicates(["stack", "gt_label"])
        .assign(model="perfect_mask", condition="ceiling")[
            ["scoring", "power", "model", "condition", "z_um", "local_cnr", "edge_ceiling"]
        ]
        .rename(columns={"edge_ceiling": "no_ridge_fraction_median"})
    )
    rows = curves(one)
    return rows[rows.row.str.startswith("ridge_vs_")]


def scored_objects(
    number: int, exclude: set | None = None
) -> tuple[pd.DataFrame, set[tuple[str, int]]]:
    """Reference objects under every scoring, stacked with a ``scoring`` column.

    ``exclude`` holds (stack, reference label) pairs left out entirely (reviewed
    debris and pieces of other cells), before pairing.
    """
    stacks = SUBSET[number]
    frames = []
    restored = attach_shape(load_predictions(RESULTS_ROOT, stacks), number, "saved")
    frames.append(join_to_references(number, restored).assign(scoring="restored_image"))
    # raw masks on the raw image + restored masks on the restored image
    raw = attach_shape(load_predictions(RAW_IMAGE_ROOT, stacks, inputs=("raw",)), number, "saved")
    own = pd.concat([raw, restored[restored.input == "restored"]], ignore_index=True)
    frames.append(join_to_references(number, own).assign(scoring="own_input"))
    if number == 3:
        pre = attach_shape(
            load_predictions(PREHARM_ROOT, stacks, require_alignment=False),
            number,
            "pre_harmonization",
        )
        frames.append(
            join_to_references(number, pre, reference=preharmonization_reference(number)).assign(
                scoring="pre_harmonization"
            )
        )
    objects, applied = apply_exclusions(pd.concat(frames, ignore_index=True), exclude, stacks)
    return mark_paired(objects), applied


def apply_exclusions(
    objects: pd.DataFrame, exclude: set | None, stacks
) -> tuple[pd.DataFrame, set[tuple[str, int]]]:
    """Drop excluded (stack, reference label) pairs; return the rows kept and the pairs
    actually removed. The list covers every reviewed stack, so only an entry in a stack
    scored here that matches no reference object is suspect, and it is warned about."""
    if not exclude:
        return objects, set()
    keys = pd.MultiIndex.from_arrays([objects["stack"], objects["gt_label"]])
    hit = keys.isin(list(exclude))
    applied = set(keys[hit])
    missing = {k for k in exclude if k[0] in set(stacks)} - applied
    if missing:
        warnings.warn(
            f"{len(missing)} excluded object(s) in scored stacks match no reference object, "
            f"e.g. {sorted(missing)[:3]}",
            stacklevel=2,
        )
    return objects[~hit], applied


def main(
    output_dir: Path = OUTPUT_DIR,
    exclusions: Path | None = None,
    ceiling: bool = False,
    figures: tuple[int, ...] = (2, 3),
) -> str:
    """Reduce the per-object boundary metrics into the Figure S7/S8 tables.

    ``exclusions`` is a CSV of (figure, stack, gt_label) reference objects to leave
    out; without it every retained reference object is used. ``ceiling`` adds the
    empirical edge ceiling from the shifted-mask results (``attach_edge_ceiling``).
    """
    written = []
    excl = pd.read_csv(exclusions) if exclusions is not None else None
    for number in figures:
        drop = (
            set(
                excl[excl.figure == f"figure{number}"][["stack", "gt_label"]].itertuples(
                    index=False, name=None
                )
            )
            if excl is not None
            else None
        )
        # stops, naming what is missing, if any result is absent
        objects, applied = scored_objects(number, exclude=drop)
        if ceiling:
            objects = attach_edge_ceiling(objects)
            if number == 3:
                objects = attach_membrane_cnr(objects, output_dir)
        out = output_dir / f"figure{number}"
        out.mkdir(parents=True, exist_ok=True)
        FULL_TABLES.mkdir(parents=True, exist_ok=True)
        suffix = "" if excl is None else "_reviewed"
        objects.to_csv(
            FULL_TABLES / f"figure{number}_reference_objects_full{suffix}.csv.gz", index=False
        )
        # mtime=0: a rebuild with unchanged content leaves the committed file byte-identical
        committed_table(objects).to_csv(
            out / "reference_objects.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        table = curves(objects)
        if ceiling:
            table = pd.concat([table, ceiling_curves(objects)], ignore_index=True)
        table.to_csv(out / "curves.csv", index=False)
        summary(objects).to_csv(out / "summary.csv", index=False)
        lateral, axial = psf_fwhm_um(number)
        (out / "provenance.json").write_text(
            json.dumps(
                {
                    "results_roots": {
                        "restored_image": workstation_path(RESULTS_ROOT),
                        "own_input_raw": workstation_path(RAW_IMAGE_ROOT),
                        "edge_ceiling_shifts": workstation_path(SHIFTS_ROOT) if ceiling else None,
                        "pre_harmonization": (
                            workstation_path(PREHARM_ROOT) if number == 3 else None
                        ),
                    },
                    "scorings": sorted(set(objects["scoring"])),
                    "metric_script": workstation_path(METRIC_SCRIPT),
                    "metric_script_sha256": (
                        hashlib.sha256(METRIC_SCRIPT.read_bytes()).hexdigest()
                        if METRIC_SCRIPT.exists()
                        else None
                    ),
                    "stacks": sorted(set(objects["stack"])),
                    "excluded_reference_objects": (
                        None
                        if excl is None
                        else {
                            "list": str(Path(exclusions).name),
                            "n_listed_for_figure": len(drop),
                            "n_applied": len(applied),
                            "rule": "hand-reviewed debris and pieces of other cells, left out",
                        }
                    ),
                    "planned_stacks": list(SUBSET[number]),
                    "reference_table": str(REFERENCE_TABLES[number].relative_to(DATA_DIR)),
                    "gradient": "sobel (H2B)" if number == 2 else "meijering sigmas 1-3 (CAAX)",
                    "normal_offset": {
                        "search_um": SEARCH_UM,
                        "step_um": 0.05,
                        "k_sigma": 3.0,
                        "max_samples": 2000,
                    },
                    "psf_fwhm_um": {
                        "lateral": round(lateral, 3),
                        "axial": round(axial, 3),
                        "objective": "Nikon Plan Apo 40x/1.25 NA water",
                        "emission_um": EMISSION_UM[number],
                    },
                    "paired": (
                        "raw vs restored compared on reference objects both inputs of the "
                        "model scored"
                    ),
                    "binning": (
                        "z: floor(z/10)*10+5; CNR: floor(cnr)+0.5 for 0<=cnr<20; "
                        f"SA:V ratio: {SA_V_BIN} bins {SA_V_DOMAIN[0]}-{SA_V_DOMAIN[1]}; n>=30"
                    ),
                    "shape": (
                        "sa_v_ratio = smoothed-surface area (marching cubes at 0.5 on the mask "
                        "blurred by 1 voxel) / area of the ellipsoid with the object's "
                        "second-moment axes scaled to its volume (Thomsen p=1.6075); objects "
                        "touching the stack edge excluded"
                    ),
                },
                indent=1,
            )
        )
        written.append(
            f"figure{number}: {len(objects):,} rows ({', '.join(sorted(set(objects.scoring)))})"
        )
    return "wrote " + "; ".join(written) + f" into {output_dir}"


if __name__ == "__main__":
    print(main())
