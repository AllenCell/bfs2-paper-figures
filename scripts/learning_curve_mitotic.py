"""Learning curve, shuffled-label check and constrained-forest comparison for mitotic calls.

Trains on a growing fraction of each training fold and scores on held-out SCENES, so a curve that
is still rising says more labels would help and a large train/held-out gap says overfitting. The
shuffled-label run (training labels permuted) must sit near chance; anything above means leakage.
Intensity and texture features only, as in compare_mitotic_ablation.py.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("cma", HERE / "compare_mitotic_ablation.py")
cma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cma)

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
MODELS = {"default": {}, "constrained": {"min_samples_leaf": 3}}


def forest(trees: int, **kw):
    rf = RandomForestClassifier(
        trees, class_weight="balanced_subsample", n_jobs=-1, random_state=0, **kw
    )
    return make_pipeline(SimpleImputer(strategy="median"), rf)


def mitotic_score(model, X: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    cols = [i for i, c in enumerate(model.classes_) if cma.CLASSES[c] in cma.MITOTIC]
    p = model.predict_proba(X)[:, cols].sum(1)
    # recall at the threshold giving a 2% false-positive rate on this fold, as in Figure 7 B and E
    threshold = np.quantile(p[~truth], 0.98)
    return roc_auc_score(truth, p), float(((p >= threshold) & truth).sum() / truth.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--variants", nargs="+", default=["Raw", "+ Denoise"])
    ap.add_argument("--annotations", type=Path, default=None, help="as compare_mitotic_ablation.py")
    a = ap.parse_args()
    gold = cma.load_gold(a.root, annotations=a.annotations)
    keys = list(cma.KEY_COLUMNS)
    tables = {
        v: cma.load_variant(
            a.root / "features" / f"{cma.VARIANTS[v]}_features.csv", cma.VARIANTS[v], gold
        )
        for v in cma.VARIANTS
    }
    common = tables["Raw"][keys]
    for t in tables.values():
        common = common.merge(t[keys])
    rng = np.random.default_rng(0)
    rows = []
    for v in a.variants:
        t = tables[v].merge(common, on=keys).reset_index(drop=True)
        numeric = [c for c in t.select_dtypes("number").columns if c not in keys]
        cols = [c for c in numeric if cma.classify_feature(c).keep]
        X = t[cols].to_numpy()
        y = t["label"].map(cma.CLASSES.index).to_numpy()
        truth = np.isin(t["label"], list(cma.MITOTIC))
        splits = cma.folds(y, t["scene_id"].to_numpy(), a.repeats)
        print(f"{v}: {len(y)} objects, {len(cols)} features", flush=True)
        for mname, kw in MODELS.items():
            for frac in FRACTIONS:
                for shuffled in (False, True):
                    if shuffled and (frac != 1.0 or mname != "default"):
                        continue
                    res = []
                    for repeat in splits:
                        for train, test in repeat:
                            tr = train
                            if frac < 1:
                                tr = rng.choice(train, int(len(train) * frac), replace=False)
                            ytr = rng.permutation(y[tr]) if shuffled else y[tr]
                            m = forest(a.trees, **kw).fit(X[tr], ytr)
                            if len(set(truth[test])) < 2:
                                continue
                            auc_te, tpr_te = mitotic_score(m, X[test], truth[test])
                            auc_tr, _ = mitotic_score(
                                m, X[tr], np.isin(np.array(cma.CLASSES)[ytr], list(cma.MITOTIC))
                            )
                            res.append((auc_te, tpr_te, auc_tr, len(tr), truth[tr].sum()))
                    r = np.array(res)
                    rows.append(
                        dict(
                            variant=v,
                            model=mname,
                            train_fraction=frac,
                            shuffled=shuffled,
                            n_train=r[:, 3].mean(),
                            n_mitotic_train=r[:, 4].mean(),
                            auroc_test=r[:, 0].mean(),
                            auroc_test_se=r[:, 0].std(ddof=1) / np.sqrt(len(r)),
                            tpr_test=r[:, 1].mean(),
                            tpr_test_se=r[:, 1].std(ddof=1) / np.sqrt(len(r)),
                            auroc_train=r[:, 2].mean(),
                            folds=len(r),
                        )
                    )
                    print(pd.DataFrame(rows[-1:]).round(3).to_string(header=False), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
