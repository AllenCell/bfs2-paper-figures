"""The scene bootstrap must reproduce the object-level point estimates and widen with clustering."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

SPEC = importlib.util.spec_from_file_location(
    "scene_bootstrap_mitotic",
    Path(__file__).resolve().parents[1] / "scripts" / "scene_bootstrap_mitotic.py",
)
sb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sb)


def _table(n_scenes=12, per_scene=40, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_scenes):
        offset = rng.normal(0, 0.15)  # a scene-wide shift: the clustering the bootstrap captures
        for i in range(per_scene):
            label = "metaphase" if i % 4 == 0 else ("apoptotic" if i % 13 == 0 else "interphase")
            mitotic = label == "metaphase"
            row = {"scene_id": f"S{s}", "timepoint": 1, "object_id": i, "label": label}
            row["z_um"] = float(rng.uniform(0, 90))
            for k, stage in enumerate(sb.STAGES):
                signal = 0.25 + 0.1 * k if mitotic else 0.0
                row[f"mitotic_prob|{stage}|filtered"] = float(
                    np.clip(0.3 + signal + offset + rng.normal(0, 0.1), 0, 1)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def test_point_estimates_equal_the_object_level_measures():
    d = _table()
    out = sb.scene_bootstrap(d, n_boot=50, seed=0, exclude=["apoptotic"], fpr_target=0.02)
    point = sb.measures(d, ["apoptotic"], 0.02)
    got = dict(zip(out["measure"], out["point"], strict=True))
    assert got == pytest.approx(point, nan_ok=True)
    pooled = out.set_index("measure").loc["miss|Pooled|Raw"]
    assert pooled["ci_low"] <= pooled["point"] <= pooled["ci_high"]


def test_differences_carry_the_fraction_of_resamples_at_or_below_zero():
    out = sb.scene_bootstrap(_table(), n_boot=50, seed=0, exclude=["apoptotic"], fpr_target=0.02)
    diff = out[out["measure"].str.startswith("miss_minus_denoise")]
    assert diff["boot_frac_le_0"].between(0, 1).all()
    assert out.loc[out["measure"].str.startswith("miss|"), "boot_frac_le_0"].isna().all()
    assert set(out["n_scenes"]) == {12}


def test_undefined_draws_are_counted_and_left_out_of_the_fraction():
    d = _table()
    d.loc[d["z_um"] < 20, "z_um"] = 25.0  # no object in the shallowest stratum at all
    out = sb.scene_bootstrap(d, n_boot=30, seed=0, exclude=["apoptotic"], fpr_target=0.02)
    row = out.set_index("measure").loc["miss_minus_denoise|0-20 um|Raw"]
    assert row["n_valid"] == 0 and np.isnan(row["boot_frac_le_0"]) and np.isnan(row["ci_low"])
    assert (out.set_index("measure").loc["miss|Pooled|Raw", "n_valid"]) == 30


def test_a_one_class_table_gives_undefined_measures_instead_of_failing():
    d = _table()
    d = d[d["label"] == "metaphase"]
    point = sb.measures(d, ["apoptotic"], 0.02)
    assert np.isnan(point["auroc|Raw"]) and np.isnan(point["miss|Pooled|Raw"])


def test_ties_at_the_threshold_show_in_the_realised_false_positive_rate():
    d = _table()
    for stage in sb.STAGES:
        d[f"mitotic_prob|{stage}|filtered"] = 0.0
    point = sb.measures(d, ["apoptotic"], 0.02)
    assert point["fpr|Raw"] == 1.0  # every negative sits at the threshold
    assert point["miss|Pooled|Raw"] == 0.0


def test_the_false_positive_rate_is_kept_when_a_table_has_no_mitoses():
    d = _table()
    point = sb.measures(d[d["label"] != "metaphase"], ["apoptotic"], 0.02)
    assert 0 <= point["fpr|Raw"] <= 1
    assert np.isnan(point["miss|Pooled|Raw"])
