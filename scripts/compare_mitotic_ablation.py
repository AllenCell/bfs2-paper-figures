"""Compare per-variant mitotic classifiers with and without mask-derived features.

Every variant's features come from the same objects (same masks), so the gold labels join on
(scene_id, timepoint, object_id) in all four tables. For each variant and feature set a random
forest is cross-validated on the gold objects with scene-grouped, stratified folds. The folds are
generated once per repeat and reused for every variant and feature set, so differences between
them are not split noise. Out-of-fold probabilities are averaged over repeats, and a bootstrap over
objects, with the same resample for every condition, gives intervals including paired differences.

Feature sets (nuclei columns only, so the denoised table's extra cell columns do not count):
  all       every nuclei feature column
  filtered  intensity and texture columns only (bfs_figures.library.classifier_features)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from bfs_figures.library.classifier_features import KEY_COLUMNS, classify_feature

VARIANTS = {
    "Raw": "Raw_Crop",
    "+ BR": "BROffsetCorrected_Crop",
    "+ Z-atten.": "BROffsetCorrected_AttenuationCorrected_Crop",
    "+ Denoise": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
CLASSES = [
    "interphase",
    "prophase",
    "prometaphase",
    "metaphase",
    "anaphase",
    "telophase",
    "apoptotic",
]
PREDICTED_ANNOTATOR = "denoised_rf_prediction"
MITOTIC = {"prophase", "prometaphase", "metaphase", "anaphase", "telophase"}
FAMILY = {"intensity": "intensity", "texture": "texture"}


def annotation_export(root: Path, annotations: Path | None = None) -> Path:
    """``annotations`` if given, else the latest cumulative export in ``root/annotations``."""
    if annotations is not None:
        return annotations
    return sorted((root / "annotations").glob("mitotic_annotations_2026*.csv"))[-1]


def is_predicted(table: pd.DataFrame) -> pd.Series:
    """Rows still carrying the denoised classifier's call; none if there is no ``annotator``."""
    if "annotator" not in table:
        return pd.Series(False, index=table.index)
    return table["annotator"].fillna("") == PREDICTED_ANNOTATOR


def load_gold(
    root: Path, include_predicted: bool = False, annotations: Path | None = None
) -> pd.DataFrame:
    """Cumulative annotation export, minus objects the mask review marked bad."""
    ann = root / "annotations"
    latest = annotation_export(root, annotations)
    table = pd.read_csv(latest)
    if not include_predicted:
        # model-predicted rows are not ground truth until reviewed
        table = table[~is_predicted(table)]
    gold = table[[*KEY_COLUMNS, "label"]]
    review = pd.read_csv(ann / "mitotic_annotations_review.csv")
    bad = review.loc[review["mask_qc"] == "bad_mask", list(KEY_COLUMNS)]
    gold = gold.merge(bad.assign(_bad=1), on=list(KEY_COLUMNS), how="left")
    print(f"gold {latest.name}: {len(gold)} objects, {int(gold['_bad'].sum())} marked bad_mask")
    return gold[gold["_bad"].isna()].drop(columns="_bad").reset_index(drop=True)


def load_variant(path: Path, variant: str, gold: pd.DataFrame) -> pd.DataFrame:
    """Gold rows of one feature table, nuclei columns, variant suffix stripped from names.

    A table measured on nuclei and cells has a row for every cell, and a cell with no nucleus of
    its id has every nuclei column empty. Those rows are dropped: they are not nuclei, and a table
    measured on nuclei alone has no row for them.
    """
    header = pd.read_csv(path, nrows=0).columns
    nuclei = [c for c in header if "_nuclei" in c]
    parts = [
        chunk.merge(gold, on=list(KEY_COLUMNS))
        for chunk in pd.read_csv(path, usecols=[*KEY_COLUMNS, *nuclei], chunksize=200_000)
    ]
    table = pd.concat(parts)
    table = table[table[nuclei].notna().any(axis=1)]
    table = table.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)
    return table.rename(columns=lambda c: c.removesuffix(f"_{variant}"))


def folds(y: np.ndarray, groups: np.ndarray, repeats: int):
    return [
        list(StratifiedGroupKFold(5, shuffle=True, random_state=r).split(y, y, groups))
        for r in range(repeats)
    ]


def out_of_fold(
    X: np.ndarray,
    y: np.ndarray,
    splits,
    trees: int,
    leaf: int = 1,
    groups: np.ndarray | None = None,
    boost: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Mean out-of-fold class probabilities over repeats, shape (n, len(CLASSES)).

    ``boost`` is (features, labels, scenes) of model-predicted rows added to every training fold,
    except rows from scenes held out in that fold, so the held-out scenes stay unseen. Scoring is
    always on the gold rows only.
    """
    prob = np.zeros((len(y), len(CLASSES)))
    for repeat in splits:
        for train, test in repeat:
            Xt, yt = X[train], y[train]
            if boost is not None:
                keep_rows = ~np.isin(boost[2], np.unique(groups[test]))
                Xt = np.vstack([Xt, boost[0][keep_rows]])
                yt = np.concatenate([yt, boost[1][keep_rows]])
            model = make_model(trees, leaf).fit(Xt, yt)
            prob[np.ix_(test, model.classes_)] += model.predict_proba(X[test])
    return prob / len(splits)


def make_model(trees: int, leaf: int = 1):
    from sklearn.pipeline import make_pipeline

    forest = RandomForestClassifier(
        trees, min_samples_leaf=leaf, class_weight="balanced_subsample", n_jobs=-1, random_state=0
    )
    return make_pipeline(SimpleImputer(strategy="median"), forest)


def scores(prob: np.ndarray, y: np.ndarray, idx: np.ndarray) -> dict[str, float]:
    mitotic_prob = prob[idx][:, [CLASSES.index(c) for c in sorted(MITOTIC)]].sum(1)
    truth = np.isin(np.array(CLASSES)[y[idx]], list(MITOTIC))
    called = mitotic_prob >= 0.5
    pred = prob[idx].argmax(1)
    return {
        "auroc": roc_auc_score(truth, mitotic_prob),
        "average_precision": average_precision_score(truth, mitotic_prob),
        "tpr": (called & truth).sum() / truth.sum(),
        "fpr": (called & ~truth).sum() / (~truth).sum(),
        "balanced_accuracy_7class": balanced_accuracy_score(y[idx], pred),
        "macro_f1_7class": f1_score(y[idx], pred, average="macro"),
    }


def depth_accuracy(probs: dict, y: np.ndarray, z: np.ndarray, bins: int = 4) -> pd.DataFrame:
    """Per-class recall and mitotic TPR/FPR in depth quantile bins, from out-of-fold calls."""
    depth = pd.qcut(z, bins, labels=False, duplicates="drop")
    mitotic_cols = [CLASSES.index(c) for c in sorted(MITOTIC)]
    truth = np.isin(np.array(CLASSES)[y], list(MITOTIC))
    rows = []
    for (variant, label), prob in probs.items():
        pred = prob.argmax(1)
        called = prob[:, mitotic_cols].sum(1) >= 0.5
        for b in sorted(set(depth)):
            in_bin = depth == b
            z_range = f"{z[in_bin].min():.1f}-{z[in_bin].max():.1f}"
            common = {"variant": variant, "feature_set": label, "z_bin": int(b), "z_um": z_range}
            for k, name in enumerate(CLASSES):
                sel = in_bin & (y == k)
                rows.append(
                    {
                        **common,
                        "measure": f"recall_{name}",
                        "n": int(sel.sum()),
                        "value": (pred[sel] == k).mean() if sel.any() else np.nan,
                    }
                )
            pos, neg = in_bin & truth, in_bin & ~truth
            rows.append(
                {
                    **common,
                    "measure": "mitotic_tpr",
                    "n": int(pos.sum()),
                    "value": called[pos].mean() if pos.any() else np.nan,
                }
            )
            rows.append(
                {
                    **common,
                    "measure": "mitotic_fpr",
                    "n": int(neg.sum()),
                    "value": called[neg].mean() if neg.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def importance_by_family(
    X: np.ndarray, y: np.ndarray, names: list[str], trees: int, leaf: int = 1, boots: int = 30
) -> pd.DataFrame:
    """Family share of importance, with a 95% percentile interval over bootstrap refits."""
    families = [FAMILY.get(classify_feature(n).category, "mask-derived") for n in names]

    def shares(Xs, ys, n_trees):
        forest = make_model(n_trees, leaf).fit(Xs, ys)[-1]
        return pd.Series(forest.feature_importances_).groupby(families).sum()

    point = shares(X, y, trees)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(boots):
        idx = rng.integers(0, len(y), len(y))
        draws.append(shares(X[idx], y[idx], max(100, trees // 3)))
    draws = pd.DataFrame(draws).fillna(0)
    return pd.DataFrame(
        {
            "importance": point,
            "ci_low": draws.quantile(0.025),
            "ci_high": draws.quantile(0.975),
        }
    )


def run(
    root: Path,
    out_dir: Path,
    repeats: int,
    trees: int,
    boots: int,
    leaf: int = 1,
    boost_file: Path | None = None,
    include_predicted: bool = False,
    annotations: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    gold = load_gold(root, include_predicted, annotations)
    tables = {
        v: load_variant(root / "features" / f"{stem}_features.csv", stem, gold)
        for v, stem in VARIANTS.items()
    }
    keys = list(KEY_COLUMNS)
    found = pd.concat(t[keys] for t in tables.values()).drop_duplicates()
    absent = gold.merge(found, on=keys, how="left", indicator=True)
    absent = absent[absent["_merge"] == "left_only"]
    print(
        f"{len(absent)} gold objects have no nucleus in any feature table (cell-only ids or not "
        f"measured) {absent['label'].value_counts().to_dict()}"
    )
    common = tables["Raw"][keys]
    for t in tables.values():
        common = common.merge(t[keys])
    for v, t in tables.items():
        lost = t[[*keys, "label"]].merge(common, on=keys, how="left", indicator=True)
        lost = lost[lost["_merge"] == "left_only"]
        by_class = lost["label"].value_counts().to_dict()
        print(f"{v}: {len(t)} gold rows, {len(lost)} not in every variant {by_class}")
        tables[v] = t.merge(common, on=keys).copy().reset_index(drop=True)
    base = tables["Raw"]
    numeric = base.select_dtypes("number").columns
    skipped = [c for c in base.columns if c not in (*KEY_COLUMNS, "label") and c not in numeric]
    if skipped:
        print(f"non-numeric columns left out of both feature sets: {skipped}")
    names = [c for c in numeric if c not in KEY_COLUMNS]
    keep = [c for c in names if classify_feature(c).keep]
    y = base["label"].map(CLASSES.index).to_numpy()
    groups = base["scene_id"].to_numpy()
    print(
        f"{len(y)} gold objects, {len(set(groups))} scenes; {len(names)} nuclei features, "
        f"{len(keep)} intensity+texture; {pd.Series(base['label']).value_counts().to_dict()}"
    )
    splits = folds(y, groups, repeats)
    boost_rows = None
    if boost_file is not None:
        table = pd.read_csv(boost_file)
        pseudo = table[table["annotator"].fillna("") == PREDICTED_ANNOTATOR][
            [*KEY_COLUMNS, "label"]
        ]
        boost_tables = {
            v: load_variant(root / "features" / f"{stem}_features.csv", stem, pseudo)
            for v, stem in VARIANTS.items()
        }
        pcommon = boost_tables["Raw"][keys]
        for t in boost_tables.values():
            pcommon = pcommon.merge(t[keys])
        boost_rows = {
            v: t.merge(pcommon, on=keys).reset_index(drop=True) for v, t in boost_tables.items()
        }
        print(
            f"boosting with {len(pcommon)} predicted rows: "
            f"{boost_rows['Raw']['label'].value_counts().to_dict()}",
            flush=True,
        )
    probs, importance = {}, []
    for v, t in tables.items():
        for label, cols in (("all", names), ("filtered", keep)):
            missing = sorted(set(cols) - set(t.columns))
            if missing:
                raise SystemExit(f"{v}: {len(missing)} columns absent, e.g. {missing[:3]}")
            X = t[cols].to_numpy(float)
            boost = None
            if boost_rows is not None:
                bt = boost_rows[v]
                boost = (
                    bt[cols].to_numpy(float),
                    bt["label"].map(CLASSES.index).to_numpy(),
                    bt["scene_id"].to_numpy(),
                )
            probs[v, label] = out_of_fold(X, y, splits, trees, leaf, groups, boost)
            fam = importance_by_family(X, y, cols, trees, leaf)
            importance += [
                {
                    "variant": v,
                    "feature_set": label,
                    "family": f,
                    "importance": r["importance"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                }
                for f, r in fam.iterrows()
            ]
            print("done", v, label, flush=True)
    rng = np.random.default_rng(0)
    draws = [np.arange(len(y))] + [rng.integers(0, len(y), len(y)) for _ in range(boots)]
    point = {k: [scores(p, y, d) for d in draws] for k, p in probs.items()}
    rows, diffs = [], []
    for (v, label), res in point.items():
        for m in res[0]:
            vals = [r[m] for r in res]
            lo, hi = np.nanpercentile(vals[1:], [2.5, 97.5])
            rows.append(
                {
                    "variant": v,
                    "feature_set": label,
                    "metric": m,
                    "value": vals[0],
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    pairs = [
        (("+ Denoise", s), (v, s), f"{v} vs + Denoise ({s})")
        for s in ("all", "filtered")
        for v in ("Raw", "+ BR", "+ Z-atten.")
    ]
    pairs += [((v, "filtered"), (v, "all"), f"filtered minus all ({v})") for v in VARIANTS]
    for a, b, name in pairs:
        for m in point[a][0]:
            d = [ra[m] - rb[m] for ra, rb in zip(point[a], point[b], strict=True)]
            lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
            diffs.append(
                {"comparison": name, "metric": m, "difference": d[0], "ci_low": lo, "ci_high": hi}
            )
    z_col = next(c for c in ("cp_Center_Z_um_C1_nuclei", "cp_Center_Z_um_C0_nuclei") if c in base)
    depth_accuracy(probs, y, base[z_col].to_numpy(float)).to_csv(
        out_dir / "depth_accuracy.csv", index=False
    )
    pd.DataFrame(rows).to_csv(out_dir / "scores.csv", index=False)
    pd.DataFrame(diffs).to_csv(out_dir / "paired_differences.csv", index=False)
    pd.DataFrame(importance).to_csv(out_dir / "importance_by_family.csv", index=False)
    oof = base[[*KEY_COLUMNS, "label"]].copy()
    ann = pd.read_csv(annotation_export(root, annotations))
    predicted = ann.loc[is_predicted(ann), list(KEY_COLUMNS)]
    oof = oof.merge(predicted.assign(label_source="predicted"), on=list(KEY_COLUMNS), how="left")
    oof["label_source"] = oof["label_source"].fillna("gold")
    for (v, label), p in probs.items():
        oof[f"mitotic_prob|{v}|{label}"] = p[:, [CLASSES.index(c) for c in sorted(MITOTIC)]].sum(1)
        oof[f"pred|{v}|{label}"] = np.array(CLASSES)[p.argmax(1)]
    oof.to_csv(out_dir / "out_of_fold_probabilities.csv.gz", index=False)
    print(
        pd.DataFrame(rows)
        .query("metric in ['auroc','tpr','fpr','macro_f1_7class']")
        .pivot_table(index=["feature_set", "variant"], columns="metric", values="value")
        .round(3)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="classifier project folder (features/, annotations/)"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument(
        "--boost-file",
        type=Path,
        default=None,
        help="annotation CSV with predicted rows to add to training",
    )
    parser.add_argument(
        "--include-predicted",
        action="store_true",
        help="score on model-predicted rows too (unreviewed labels; labelled comparison only)",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="annotation export to score (default: the latest mitotic_annotations_2026*.csv)",
    )
    args = parser.parse_args()
    run(
        args.root,
        args.out_dir,
        args.repeats,
        args.trees,
        args.bootstraps,
        args.min_samples_leaf,
        args.boost_file,
        args.include_predicted,
        args.annotations,
    )


if __name__ == "__main__":
    main()
