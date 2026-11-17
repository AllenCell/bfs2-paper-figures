"""Paired mask errors against shared human points, independent of localization.

Edges are repeated samples within cells and stacks, not independent replicates.
CNR bins summarize each cell first, then each stack, with equal stack weight.
"""

import numpy as np
import pandas as pd

CNR_EDGES = (0, 0.5, 1, 2, 4, 8, float("inf"))


def paired_edges(masks, orientation, validation):
    """Retain identical measurable edges for raw/restored within each model."""
    if masks.duplicated(["case_id", "model", "input"]).any():
        raise ValueError("Duplicate edge/model/input")
    keys = ["case_id", "plane_id", "stack", "power", "depth_band", "depth_um", "model"]
    valid = masks.strict_mask_status.eq("measured") & masks.human_status.eq("located")
    table = masks.assign(offset=masks.signed_offset_um.where(valid))
    pairs = table.pivot(index=keys, columns="input", values="offset").dropna().reset_index()
    pairs.columns.name = None
    pairs = pairs.merge(
        orientation[["case_id", "normal_cnr", "normal_cnr_status"]],
        on="case_id",
        validate="many_to_one",
    ).merge(validation[["case_id", "native_xy_um"]], on="case_id", validate="many_to_one")
    for condition in ["raw", "restored"]:
        pairs[f"{condition}_um"] = pairs[condition].abs()
        pairs[f"{condition}_pixels"] = pairs[f"{condition}_um"] / pairs.native_xy_um
    # A human-contour normal is a validation measurement, not an automatic estimate.
    pairs["cnr_eligible"] = pairs.normal_cnr_status.eq("measured") & pairs.normal_cnr.gt(0)
    return pairs


def cell_summary(pairs):
    return pairs.groupby(["plane_id", "stack", "power", "model", "depth_um"], as_index=False).agg(
        paired_edges=("case_id", "size"),
        raw_um=("raw_um", "mean"),
        restored_um=("restored_um", "mean"),
        raw_pixels=("raw_pixels", "mean"),
        restored_pixels=("restored_pixels", "mean"),
    )


def cnr_summary(pairs):
    """Prespecified positive CNR bins, no interpolation and no trend fitting."""
    eligible = pairs[pairs.cnr_eligible].copy()
    eligible["bin"] = pd.cut(eligible.normal_cnr, CNR_EDGES, right=False, labels=False)
    per_cell = eligible.groupby(["power", "model", "stack", "plane_id", "bin"], as_index=False).agg(
        cnr=("normal_cnr", "mean"),
        raw_um=("raw_um", "mean"),
        restored_um=("restored_um", "mean"),
        edges=("case_id", "size"),
    )
    per_stack = per_cell.groupby(["power", "model", "stack", "bin"], as_index=False).agg(
        cnr=("cnr", "mean"),
        raw_um=("raw_um", "mean"),
        restored_um=("restored_um", "mean"),
        cells=("plane_id", "size"),
        edges=("edges", "sum"),
    )
    summary = per_stack.groupby(["power", "model", "bin"], as_index=False).agg(
        cnr=("cnr", "mean"),
        raw_um=("raw_um", "mean"),
        restored_um=("restored_um", "mean"),
        stacks=("stack", "size"),
        cells=("cells", "sum"),
        edges=("edges", "sum"),
        raw_min=("raw_um", "min"),
        raw_max=("raw_um", "max"),
        restored_min=("restored_um", "min"),
        restored_max=("restored_um", "max"),
    )
    if not np.isfinite(summary[["cnr", "raw_um", "restored_um"]].to_numpy()).all():
        raise ValueError("Non-finite CNR summary")
    return per_cell, per_stack, summary
