#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export BFS_TREE=/home/derekt/bfs_wt/ctc_s7_20261022
export DATA_ROOT=/mnt/f/BFS_tracking_figure/CTC
export TRIC_ROOT=/mnt/d/BFS_tracking_figure/CTC/heldout
export OUT=/mnt/d/BFS_tracking_figure/supp7_validation_20261022
export PY=/home/derekt/miniforge3/envs/bfs2/bin/python
export PAR=4 TIMEOUT=21600 THREADS=3
PACK=/home/derekt/bfs_wt/reprodoc/reproducibility/ctc
bash "$PACK/run_bfs.sh" ctc
"$PY" /tmp/bfs-figure-integration/scripts/score_ctc_reusing_identical.py \
  --source "$OUT/bfs_ctc" \
  --previous /mnt/d/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu \
  --package "$PACK"
