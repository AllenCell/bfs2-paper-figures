#!/usr/bin/env bash
# S7's BFS column on BFS main 1f79d49aa: the 2026-10-22 run (data/ctc_review_2026-10-22_current/run.sh) repeated
# with only the BFS tree changed. D:\BFS_tracking_figure moved to the VAST archive
# (\\allen\aics\bfs\BFS_paper_2026\CTC_Tracking_Data\BFS_tracking_figure), so two of its folders are local copies
# made from there on 2026-11-11: CTC\heldout (Fluo-N3DL-TRIC; every file equals the package's data_manifest.sha256)
# and supp7_validation_20261022 (the previous run; its four score files equal the sha256 in
# ../ctc_review_2026-10-22_current/source_audit.json).
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export BFS_TREE=/home/derekt/bfs_wt/ctc_s7_main_20261111
export DATA_ROOT=/mnt/f/BFS_tracking_figure/CTC
export TRIC_ROOT=/mnt/d/BFS_regen_inputs_20261111/CTC/heldout
export OUT=/mnt/d/BFS_s7_main_20261111
export PY=/home/derekt/miniforge3/envs/bfs2/bin/python
export PAR=4 TIMEOUT=21600 THREADS=3
PACK=/home/derekt/bfs_wt/reprodoc/reproducibility/ctc
PREVIOUS=/mnt/d/BFS_regen_inputs_20261111/supp7_validation_20261022/bfs_ctc
FIGREPO=$(cd "$(dirname "$0")/../.." && pwd)
bash "$PACK/run_bfs.sh" ctc
# The scorer reads each sequence's ground truth from the package's ctc_root_published. The two TRIC rows named the
# moved D: folder, so it scores against a copy of the package whose datasets.csv names TRIC_ROOT there instead; it
# still checks every ground-truth file against the package's data_manifest.sha256.
SCORE_PACK="$OUT/package_for_scoring"
mkdir -p "$SCORE_PACK"
cp "$PACK/data_manifest.sha256" "$SCORE_PACK/"
sed "s#,/mnt/d/BFS_tracking_figure/CTC/heldout,#,$TRIC_ROOT,#" "$PACK/datasets.csv" > "$SCORE_PACK/datasets.csv"
"$PY" "$FIGREPO/scripts/score_ctc_reusing_identical.py" \
  --source "$OUT/bfs_ctc" \
  --previous "$PREVIOUS" \
  --package "$SCORE_PACK"
