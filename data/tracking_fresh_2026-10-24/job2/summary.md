# Job 2: tracking GPU identity gate (2026-10-22 23:07:29)

Code: 2f8bea617 fix: tracked-mask lineage consistency (#842) in /home/derekt/bfs_wt/scaling3_main; python /home/derekt/miniforge3/envs/bfs2-trt11/bin/python; GPU 0 (GPU-f59eb010-73da-4b37-4fbf-a89519cd3b92).
Arms on the same commit: base = default params (track_ooc off); ooc = track_ooc=True, track_ooc_ram_gb=8.
Verdict IDENTICAL = same.py --masks says IDENTICAL (tracking_data.json, res_track.txt, every *_tracked.tif and CTC
mask voxel for voxel) AND bytes_same.sh finds every tracked/CTC mask, res_track.txt and tracking_data.json byte-identical.

GPU tests (`python -m pytest -q tests/test_tracking -m gpu`, CUDA_VISIBLE_DEVICES=GPU 0 UUID): ======== 28 passed, 1417 deselected, 30033 warnings in 76.56s (0:01:16) ======== (ok)

| set | verdict | base (wall, RSS, GPU) | ooc (wall, RSS, GPU) | same.py | bytes |
|---|---|---|---|---|---|
| x9 | IDENTICAL | base 73 s, peak RSS 2.97 GB, GPU peak 1.7 GB | ooc 96 s, peak RSS 3.87 GB, GPU peak 0.6 GB | *_tracked.tif: 40/40 identical mask[0-9]*.tif: 40/40 identical IDENTICAL  | bytes: 82/82 identical |
| lodo | IDENTICAL | base 570 s, peak RSS 1.46 GB, GPU peak 0.7 GB | ooc 798 s, peak RSS 1.66 GB, GPU peak 0.6 GB | *_tracked.tif: 2259/2259 identical mask[0-9]*.tif: 2259/2259 identical IDENTICAL  | bytes: 4524/4524 identical |
| x9tp | IDENTICAL | base 332 s, peak RSS 4.24 GB, GPU peak 2.6 GB | ooc 246 s, peak RSS 4.98 GB, GPU peak 0.6 GB | *_tracked.tif: 40/40 identical mask[0-9]*.tif: 40/40 identical IDENTICAL  | bytes: 82/82 identical |
| lodotp | IDENTICAL | base 798 s, peak RSS 1.74 GB, GPU peak 0.9 GB | ooc 4226 s, peak RSS 2.02 GB, GPU peak 0.6 GB | *_tracked.tif: 2259/2259 identical mask[0-9]*.tif: 2259/2259 identical IDENTICAL  | bytes: 4524/4524 identical |
| syn50k | IDENTICAL | base 168 s, peak RSS 5.6 GB, GPU peak 2.3 GB | ooc 153 s, peak RSS 5.64 GB, GPU peak 0.7 GB | *_tracked.tif: 6/6 identical mask[0-9]*.tif: 6/6 identical IDENTICAL  | bytes: 14/14 identical |
| x36 | IDENTICAL | base 245 s, peak RSS 5.5 GB, GPU peak 2.8 GB | ooc 305 s, peak RSS 5.0 GB, GPU peak 0.6 GB | *_tracked.tif: 40/40 identical mask[0-9]*.tif: 40/40 identical IDENTICAL  | bytes: 82/82 identical |
| x64 | IDENTICAL | base 452 s, peak RSS 8.66 GB, GPU peak 3.2 GB | ooc 528 s, peak RSS 7.16 GB, GPU peak 0.6 GB | *_tracked.tif: 40/40 identical mask[0-9]*.tif: 40/40 identical IDENTICAL  | bytes: 82/82 identical |
| x144s | IDENTICAL | base 350 s, peak RSS 15.5 GB, GPU peak 3.9 GB | ooc 447 s, peak RSS 11.94 GB, GPU peak 0.7 GB | *_tracked.tif: 10/10 identical mask[0-9]*.tif: 10/10 identical IDENTICAL  | bytes: 22/22 identical |
| trif20 | IDENTICAL | base 305 s, peak RSS 2.31 GB, GPU peak 0.9 GB | ooc 445 s, peak RSS 3.72 GB, GPU peak 0.6 GB | *_tracked.tif: 20/20 identical mask[0-9]*.tif: 20/20 identical IDENTICAL  | bytes: 42/42 identical |
| lat | IDENTICAL | base 1600 s, peak RSS 12.75 GB, GPU peak 3.1 GB | ooc 2824 s, peak RSS 6.86 GB, GPU peak 0.5 GB | *_tracked.tif: 200/200 identical mask[0-9]*.tif: 0/0 identical IDENTICAL  | bytes: 201/201 identical |

Finished 2026-10-23 04:18:24; overall: ALL IDENTICAL, GPU tests passed
