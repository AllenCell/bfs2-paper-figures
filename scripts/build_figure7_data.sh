#!/usr/bin/env bash
# Build one Figure 7 data version (leaf sizes 3 and 1) from a project's feature tables and a pinned
# annotation export: classifiers, depth bins, miss-rate and phase-recall tests, the scene-level
# bootstrap, learning curve.
# usage: build_figure7_data.sh <project_root> <annotations_csv> <name> <date>
#   writes data/mitotic_ablation_leaf{3,1}_<name>_<date>/; the learning curve goes in the leaf3 folder
set -euo pipefail
ROOT="$1"; ANN="$2"; NAME="$3"; DATE="$4"; PY="${PY:-python}"; export PYTHONPATH=src
for leaf in 3 1; do
  out="data/mitotic_ablation_leaf${leaf}_${NAME}_${DATE}"
  "$PY" -W ignore scripts/compare_mitotic_ablation.py "$ROOT" --annotations "$ANN" \
    --out-dir "$out" --min-samples-leaf "$leaf"
  "$PY" -W ignore scripts/plot_mitotic_depth_stability.py "$ROOT" \
    --probs <(zcat "$out/out_of_fold_probabilities.csv.gz") --out "$out/mitotic_fnr_vs_z"
  "$PY" -W ignore scripts/test_mitotic_miss_rate.py "$ROOT" \
    --probs <(zcat "$out/out_of_fold_probabilities.csv.gz") --out "$out/miss_rate_tests.csv"
  "$PY" -W ignore scripts/test_phase_recall.py "$ROOT" \
    --probs <(zcat "$out/out_of_fold_probabilities.csv.gz") --out "$out/phase_recall_tests.csv"
  "$PY" -W ignore scripts/scene_bootstrap_mitotic.py "$ROOT" \
    --probs <(zcat "$out/out_of_fold_probabilities.csv.gz") --out "$out/scene_bootstrap.csv"
done
"$PY" -W ignore scripts/learning_curve_mitotic.py "$ROOT" --annotations "$ANN" \
  --out "data/mitotic_ablation_leaf3_${NAME}_${DATE}/learning_curve.csv"
