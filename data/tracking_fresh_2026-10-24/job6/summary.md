# Job 6: zoom-4 point, in RAM vs out of core, main 2f8bea617 (CPU, 4 threads, nice 19)

Inputs /home/derekt/ooctrack_dev/ladder/z4/big (5 frames, 2400-2464 objects/frame, 5.75 Gvox/frame).
Cells: track s / CTC export s / peak RSS (ooc_run.py's own sampler, same definition as the zoom ladder table).

| zoom | Gvox/frame | in-RAM track s / CTC s / peak RSS | OOC (2 GB budget) track s / CTC s / peak RSS |
|---|---|---|---|
| 4 | 5.75 | 580.7 s / 59.6 s / 47.85 GB | 99.3 s / 55.4 s / 5.76 GB |

- ram: tracks 2528, per tile {'tracks': 316.0, 'parent_links': 16.0}, min available 142.4 GB
- ooc: tracks 2528, per tile {'tracks': 316.0, 'parent_links': 16.0}, min available 185.2 GB
- outputs ram vs ooc: bytes: 12/12 identical
- reference (10-06, branch 85b67c063): zoom 4 OOC 81.3 s / 54.9 s / 1.89 GB; per tile 316 tracks / 16 parent links
