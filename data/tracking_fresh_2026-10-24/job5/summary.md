# Job 5: 50k-1M objects/frame ladder, GPU 0

Points (`_nocap` = validation without the 90% allocator cap; every other point runs under it):

| arm | status | wall s | s/frame | peak RAM GB | GPU device GB | GPU alloc GB | Mvox/frame | clean | code | TRA | LNK | BIO(0) | OP_CLB(0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfs_ctl1000k_r7 | ok | 2226.92 | 222.7 | 88.46 | 5.59 | 2.289 | 4274.14 | yes | 2f8bea617 | 1.0000 | 0.9999 | 0.9450 | 0.9724 |
| bfs_syn1000k | ok | 8953.05 | 895.3 | 112.84 | 6.77 | 3.382 | 4274.14 | yes | 2f8bea617 | 1.0000 | 0.9999 | 0.9460 | 0.9729 |
| bfs_syn100k | ok | 682.0 | 68.2 | 11.95 | 2.47 | 1.303 | 427.45 | yes | 2f8bea617 | 1.0000 | 0.9998 | 0.9342 | 0.9670 |
| bfs_syn250k | ok | 1873.31 | 187.3 | 28.51 | 2.98 | 1.293 | 1068.74 | yes | 2f8bea617 | 1.0000 | 0.9999 | 0.9495 | 0.9747 |
| bfs_syn500k | ok | 4078.05 | 407.8 | 52.69 | 4.47 | 1.622 | 2136.86 | yes | 2f8bea617 | 1.0000 | 0.9999 | 0.9429 | 0.9714 |
| bfs_syn50k | ok | 324.26 | 32.4 | 6.17 | 2.41 | 1.088 | 213.81 | yes | 2f8bea617 | 1.0000 | 0.9999 | 0.9496 | 0.9747 |
| hoct_syn50k | GPU limit (90% cap): torch OutOfMemoryError | 183.0 | 18.3 | 5.96 | 43.2 | 40.342 | 213.81 | yes | 2f8bea617 |  |  |  |  |
| hoct_syn50k_nocap | GPU limit (device): torch OutOfMemoryError [no cap: validation] | 1049.0 | 104.9 | 5.96 | 47.29 | 60.584 | 213.81 | NO | 2f8bea617 |  |  |  |  |

Superseded attempts (not results; kept for the record):

| arm | status | wall s | s/frame | peak RAM GB | GPU device GB | GPU alloc GB | Mvox/frame | clean | code | TRA | LNK | BIO(0) | OP_CLB(0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfs_syn1000k__contaminated_1 | crash (rc=-15): [2m2026-10-23T11:50:05.779636[0m [[32m[1minfo     [0m] [1mRewired 22 | 6539.2 | 653.9 | 112.89 | 7.24 | None | 4274.14 | NO | 2f8bea617 |  |  |  |  |
| bfs_syn1000k__contaminated_2 | crash (rc=-15): [2m2026-10-23T15:20:46.392404[0m [[32m[1minfo     [0m] [1mTimepoint  | 6960.1 | 696.0 | 113.05 | 6.71 | None | 4274.14 | NO | 2f8bea617 |  |  |  |  |
| bfs_syn500k__contaminated_1 | ok | 4130.67 | 413.1 | 52.67 | 4.78 | 1.501 | 2136.86 | NO | 2f8bea617 |  |  |  |  |
| hoct_syn50k__attempt1_misclassified | crash (rc=1):     raise CalledProcessError(retcode, process.args, |                        | 188.9 | 18.9 | 6.0 | 43.07 | 40.342 | 213.81 | yes | 2f8bea617 |  |  |  |  |

Skipped (a smaller point of the same series hit a limit):
- hoct_syn100k: hoct_syn50k hit `GPU limit (90% cap): torch OutOfMemoryError`
