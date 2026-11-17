# Job 3: TRIF big frames, track_ooc off vs on, dff9f7f9d fix(tracking): write label masks past 4 GiB as BigTIFF, and , GPU 0

Runs: prof_run.py (the CTC harness's run_bfs: app tracking + CTC export), PROF=none, scale 0.38 um, detections = GT TRA markers.
Peak RSS: guard = whole process tree, sampled 0.2 s; prof_run = ru_maxrss. GPU: whole-device memory.used of GPU 0.

| point | Gvox/frame | frames | arm | status | wall s | run_bfs s | peak RSS GB (tree / ru_maxrss) | GPU peak GB (over idle) | GPU util max % | tracks/tile | parent links/tile | per tile == x1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x1 | 1.8 | 10 | off | ok | 167.2 | 163.05 | 2.11 / 2.12 | 0.8 (0.75) | 86.0 | 272 | 0 | yes |
| x1 | 1.8 | 10 | on | ok | 227.3 | 224.4 | 3.29 / 3.59 | 0.5 (0.42) | 8.0 | 272 | 0 | yes |
| t32 | 56.8 | 10 | off | ok | 3205.6 | 3202.74 | 4.3 / 4.33 | 1.1 (1.02) | 84.0 | 272 | 0 | yes |
| t32 | 56.8 | 10 | on | ok | 5386.4 | 5383.37 | 7.92 / 8.08 | 1.5 (1.4) | 43.0 | 272 | 0 | yes |

t32 off vs on (bytes_same.sh): bytes: 22/22 identical
t32 generation: ok, 4390.5 s, peak tree RSS 289.7 GB

| x1 | 1.8 | 6 | off | ok | 98.5 | 96.0 | 2.07 / 2.09 | 1.0 (0.74) | 77.0 | 272 | 0 | yes |
| x1 | 1.8 | 6 | on | ok | 134.5 | 131.87 | 3.14 / 3.45 | 0.7 (0.42) | 7.0 | 272 | 0 | yes |
| t64 | 113.6 | 6 | off | ok | 3941.0 | 3937.71 | 5.77 / 5.8 | 1.4 (1.05) | 86.0 | 272 | 0 | yes |
| t64 | 113.6 | 6 | on | ok | 6715.9 | 6712.75 | 8.87 / 8.89 | 0.8 (0.44) | 20.0 | 272 | 0 | yes |

t64 off vs on (bytes_same.sh): bytes: 14/14 identical
t64 generation: ok, 3957.3 s, peak tree RSS 247.35 GB

