# fresh_queue: jobs 2, 6, 5, 3, 4 (prepared 2026-10-22, not yet run)

`chain.sh` runs them after job 1 in this order: `20_job2_gpu_gate.sh`, `30_job6_inram_z4.sh`, `40_job5_million_ladder.sh`,
`50_job3_trif_big.sh`, `60_job4_tvox.sh`. Each writes its log to `fresh_queue/<name>.out` and a `summary.md` in its output
folder under `/mnt/d/BFS_tracking_figure/fresh_2026-10-22/<job>/`.

**Arming on D: works differently.** `/mnt/d` is a drvfs (9p) mount without metadata, so every file reports mode
`rwxrwxrwx` and `chmod` has no effect. A job file counts as armed as soon as it exists. To disarm one, move it or
rename it (for example to `*.sh.off`), because `chmod -x` does nothing. All five files were written complete while the
chain was still waiting for job 7.

## Common to every job

- **Code under test:** main `2f8bea617` in `/home/derekt/bfs_wt/scaling3_main`, the same worktree job 1 uses. There is
  no second worktree, because both arms of each job run on the same commit. `check_tree` (`lib/common.sh`) refuses to
  start in these cases:
  - HEAD is not `2f8bea617`.
  - A tracked file has been modified.
  - `import bfs2` run from the worktree root does not load that worktree.
- **Python:** `/home/derekt/miniforge3/envs/bfs2-trt11/bin/python`. Every script that imports bfs2 runs from the
  worktree root as `python - <tag> < script.py` and asserts `bfs2.__file__`. That covers `prof_run.py`, `ooc_run.py`,
  `m_run.py`, `bench_mon2.py`, and `lib/harness.py`, which wraps `scripts/benchmark_ctc_tracking.py`. The tag (the
  second argv word, e.g. `prof_run.py`) makes our runs visible to other gates in `ps`.
- **GPU:** GPU 0 only (`CUDA_VISIBLE_DEVICES=GPU-f59eb010-73da-4b37-4fbf-a89519cd3b92`). Job 6 is the exception: its
  recipe is CPU-only, so CUDA is hidden there.
- **Idle gate** (`idle_gate` in `lib/common.sh`), run before each long step. It opens after 60 s of 5 s samples in
  which every sample meets all of these:
  - GPU 0 has less than 1024 MiB used and at most 5 % utilisation.
  - No python process (`ps -eo comm=,args=`, comm starts with `python`) has a command line matching `bfs2.cli`,
    `benchmark_ctc_tracking`, `runpoint`, `runseg`, `prof_run` or `ooc_run`.

  If `fresh_queue/STOP` exists, the job exits with code 75 and does not start the step. `work/GPU_HOLD` is ignored. If
  GPU 0's idle baseline turns out to be 1 GiB or more, write a MiB limit into `fresh_queue/IDLE_MEM_MIB`; job 5's gate2
  copy reads that file too. While it waits, the gate logs the reason every 10 min.
- **Host-RAM safety** (`lib/guard.py`): every run, generator and comparison runs as the child of a watchdog.
  - It samples the process tree every 0.2 s.
  - If tree RSS goes above 150 GiB or MemAvailable drops below 30 GiB, it sends SIGKILL by PID, children first.
  - It records that as `status: "limit: host RAM (...)"` (exit 10), not as a crash.
  - It also writes `<run>.guard.json` with wall time, peak tree RSS, min MemAvailable, and GPU 0 peak, idle and
    utilisation from `nvidia-smi -lms 200`, plus a `<run>.tsv` timeline. The sampler is always stopped in `finally`.
  - Time caps keep a hung run from blocking the chain: 4 h for gate runs, 8 h for the lattice, 12 h for TRIF runs and
    generation, 24 h for the 1 Tvox run. These caps are a deviation; no recipe had one.
  - Job 5 keeps its own watchdog, `runpoint_m.py`, which applies the same 150 GiB / 30 GiB rules, children first.
- **Disk:** `need_space` refuses a generation step if D: free space minus the estimated write would fall below 300 GB.
  Generated inputs are deleted after their runs. Results, logs and small metadata are kept.
- **Copied helpers** live in `fresh_queue/lib/` and `work/million2/`. No original file was edited.
  - Byte copies: `prof_run.py`, `ooc_run.py`, `tile_series.py` and `bytes_same.sh` (from `ooctrack/`), and `same.py`
    (from `perf2/`).
  - Adapted copies: `m_run.py` (output root from `$OUTROOT`) and `make_trif_ladder_stream.py` (see job 3).
  - New: `guard.py`, `harness.py`, `common.sh`.
- **`bfs2-trt11` has neither pytest nor py-ctcmetrics.**
  - pytest and xdist are symlinked from the `bfs2` env into `lib/pyoverlay` and put on `PYTHONPATH` only for the job 2
    test step. bfs2, CuPy and torch still come from `bfs2-trt11`. A collect-only check found 28 GPU tests.
  - CTC scoring (`score_point.sh`) keeps the recipe's `bfs2` env python. Scoring only reads output files and does not
    import bfs2.
- **Not checked by running:** nothing in these jobs was executed. The checks were:
  - `bash -n` on every script.
  - `py_compile` and `--help` on the Python helpers.
  - The idle gate, `need_space`, `check_tree` and `guard.py`, tested on trivial commands.
  - Every summary and compare block, run on fabricated records.
  - The streamed TRIF generator, checked byte-identical to the original on small arrays.
  - Main's APIs that the helpers call: `run_bfs`, `app_default_params`, `_frame_index`, `write_ctc_results`,
    `VolumeSource`, `read_frame(...).sparse`, the `_solve_component_tiled` signature, `params_to_tracking_request`,
    `track_ooc`/`track_ooc_ram_gb`, `TWO_PASS_PARAMS`, and the lattice parameter keys. All are present and unchanged.

---

## Job 2: tracking GPU identity gate (`jobs/20_job2_gpu_gate.sh`)

**Measures:** whether `track_ooc=True` (8 GB slab budget) gives the same tracking as the default in-RAM path on GPU 0,
on the same commit. Each set is run with arm `base` (defaults) and arm `ooc`, then compared. The verdict is IDENTICAL
only if both checks pass:
- `same.py --masks` passes: tracking_data.json, res_track.txt, and every `*_tracked.tif` and CTC mask, voxel for voxel.
- `bytes_same.sh` finds every one of those files byte-identical.

Before the sets, it runs the GPU-marked tracking tests: `python -m pytest -q -p no:cacheprovider tests/test_tracking -m gpu`.

**Sets** (the recipe's order; all inputs present on 2026-10-22, and a set whose inputs vanish is marked DROPPED in the
summary):

| set | what | inputs |
|---|---|---|
| x9 | CE x9, 40 f (prof_run.py) | scaling2/CTC/Fluo-N3DH-CE-x9 |
| lodo | LODO CE 01, PSC 01, HSC 02 (harness, LODO link models) | F:/BFS_tracking_figure/CTC/{training,dev}, exp/r5_model/lodo/*.json |
| x9tp | x9 + fragment correction, rejoin, merge split | as x9 |
| lodotp | lodo `--two-pass` | as lodo |
| syn50k | synthetic 50k objects, 6 f, scale 1.0/0.41 | /home/derekt/million_dev/synth/syn50k |
| x36, x64 | CE x36, x64, 40 f | scaling2/CTC |
| x144s | CE x144 frames 30-39 | scaling2/CTC/Fluo-N3DH-CE-x144 |
| trif20 | TRIF 02 x1, 20 f, scale 0.38 | scaling2/TRIF/Fluo-N3DL-TRIF-x1 |
| lat | lattice two-pass, merged-run configuration (m_run.py) | F:/Lattice_20260626_AICS61_H2B_2.34_3.13/testing/ruleE_bridgefix_merged (200 f) + validate_2pass_params_ON.json; reference params lattice_merged/merged/params_used.json |

**Expected:** about 4.5-5.5 h in total:
- GPU tests: about 10 min.
- Runs per arm: x9 about 2 min, lodo about 6, x9tp about 6, lodotp about 8, syn50k about 2, x36 about 5, x64 about 10,
  x144s about 8, trif20 about 6, lat about 30-60 (earlier lattice runs: 25-40 min, 23-28 GB RSS).
- Idle gates and same.py voxel comparisons: about 40 min.

Disk use is under 100 GB of outputs (compressed tracked and CTC masks). There is no generation.

**Outputs:** `fresh_2026-10-22/job2/`:
- `summary.md`: one row per set with the verdict, each arm's wall time, peak RSS and GPU peak, and the same.py and
  bytes lines.
- `gpu_tests.out`
- `<arm>/<set>/` run folders, with `<arm>/<set>.guard.json` and `.log` beside them.
- `compare_<set>.{same,bytes}.txt`

Exit code is 0 only if every set is IDENTICAL and the tests passed.

**Deviations from the recipe** (`ooctrack/gpu_phase.sh gate`, `gate_cpu.sh`, `compare.sh`, `million/gpu_gate.sh`):
1. **Arms.** The recipe compared base = the million commit `be6e4f773` (default) with ooc = the branch with
   `track_ooc=True`. Here both arms run on main `2f8bea617`, default against `track_ooc=True`, as asked.
2. **GPU and paths.** The recipe used GPU 1 (index) and `/home/derekt/ooctrack_dev/gate_gpu`. This job uses GPU 0 by UUID
   (GPU 1 now drives the display) and writes to `fresh_2026-10-22/job2`.
3. **Python.** The recipe used the `bfs2` env. This job uses `bfs2-trt11`, with pytest from the overlay as described
   above.
4. **Tests.** The recipe ran `test_ooc_frames.py test_tracking_object_scaling_gpu.py tests/test_tracking -m "gpu or unit" -x`.
   This job runs `tests/test_tracking -m gpu` as specified (28 tests), without `-x`, so all failures are reported.
5. **LODO runs** go through `lib/harness.py`. It asserts bfs2's path and then runs the unchanged harness. The recipe ran
   `python scripts/benchmark_ctc_tracking.py` directly under `/usr/bin/time -v`. The harness inserts its repo root
   itself, so the import was already right, but nothing proved it. Peak RSS now comes from guard.py instead of
   `/usr/bin/time`.
6. **lodotp output path.** It goes to `<arm>/lodotp/` instead of `<arm>/tp/lodo/`. `compare.sh` could not find the old
   path.
7. **Lattice.** `perf2/lat.sh` hardcoded GPU 1 and `python` from PATH, and `m_run.py` hardcoded its output under
   `/mnt/d/BFS_tracking_figure/perf2`. This job runs `lib/m_run.py`, whose only change is that its output root comes
   from `$OUTROOT`, under guard.py instead of monrun.py. monrun.py's 120 GB kill rule is replaced by 150 GiB / 30 GiB.
   m_run's own 58 GB RSS abort is kept; if it fires, it shows as `crash rc=3`.
8. **Order.** Each set runs both arms and is then compared, so results accumulate per set. The recipe ran all base runs
   first, then all ooc runs. Each run is identical either way.
9. **Removed checks.** The GPU_HOLD check and the `pgrep -af` foreign-job check are gone; the idle gate replaces them.

---

## Job 6: zoom-4 point of the RAM ladder (`jobs/30_job6_inram_z4.sh`)

**Measures:** track seconds, CTC export seconds and peak RSS for the zoom-4 point of the fixed-object ladder, which is
2,400-2,464 objects per frame, 5 frames and 5.75 Gvox per frame, masks only. It runs both arms on main so the table row
is like-for-like:
- in RAM: `track_ooc` off
- out of core: `track_ooc=True`, `track_ooc_ram_gb=2`

It also checks that the two arms' outputs are byte-identical, as for z1-z3.

**Inputs:** `/home/derekt/ooctrack_dev/ladder/z4/{big/t000-t004.tif, tiles.json}`. Present (5 frames, about 45 MB each).

**Expected:** about 20 min. The in-RAM arm should take about 10 min, extrapolated from z3's 238 s at 2.4x the voxels,
and is projected at about 50 GB RSS. The OOC arm took about 2.5 min on 10-06. Under 2 GB of outputs.

**Outputs:** `fresh_2026-10-22/job6/`:
- `summary.md`: the table row in the zoom ladder's format, with the 10-06 reference beside it.
- `zoom4_{ram,ooc}/`: ooc_run.py outputs, `runtime.json`, `rss.tsv`.
- `*.guard.json`
- `bytes_ram_vs_ooc.txt`

**Deviations from the recipe** (`zoom_ladder.sh ram 4`):
1. **Both arms.** The recipe lists only `ram`; the OOC z4 row came from the branch on 10-06. Here both arms run on
   `2f8bea617`, as asked.
2. **Environment and output.** This job uses the `bfs2-trt11` env (the recipe used `bfs2`) and writes to
   `fresh_2026-10-22/job6` instead of `ooctrack_dev/ladder_runs`.
3. **Kept from the recipe.** The run stays CPU-only with 4 threads at nice 19, so the row has the same definition as
   z1-z3. Running it on GPU would make it a different measurement. The idle gate still runs, because a quiet machine
   matters for the timing.

---

## Job 5: 50k-1M objects/frame ladder (`jobs/40_job5_million_ladder.sh` -> `work/million2/`)

**Measures:** BFS wall time per frame, peak host RAM and GPU memory (90 % allocator cap), all under runpoint's
contamination checks. It covers synthetic 10-frame series at 50k, 100k, 250k, 500k and 1000k objects per frame, plus
the 1M-box control with nuclei of twice the radius (125k nuclei). HOCT is measured at 50k and 100k. Every point gets
exact compacted CTC scores (TRA, DET, LNK, BIO, OP_CLB, and the rest), and the series gets power-law fits and
linear-axis plots.

**Inputs:** generated by the job itself (`gen_ladder.sh`; nothing exists yet). They take about 150 GB under
`fresh_2026-10-22/job5/CTC`. These must also exist:
- `work/compact_ctc.py`
- the hoct env
- the `bfs2` env's py-ctcmetrics

**Expected:** about 8-24 h. Generation takes about 1.5 h (recipe). BFS points, extrapolated from the CPU profile on
10-06: 50k about 5 min, 100k about 10 min, 250k about 30 min, 500k about 1 h, 1M 2-4 h (runpoint caps BFS at 4 h), and
the control about 1 h. The HOCT points are capped at 8 h each and are the largest unknown; scoring adds minutes per
point. Disk use is about 150 GB of inputs, deleted afterwards, and about 50-100 GB of outputs.

**Outputs:**
- `fresh_2026-10-22/job5/`:
  - `runs/<arm>/{point.json,scores.json,run.log,monitor.tsv,pool.json,...}`
  - `compact/`
  - `ladder.csv`, `fits.csv`, `scaling_objects.{png,pdf}`
  - `summary.md`, `queue.txt`, `ladder_m.out`
  - `CTC/<ds>/{synth.json,01_GT/TRA/man_track.txt}` and the generator logs
- `work/million2/`: `PROGRESS.md` (one line per point), `points.jsonl`, `gate_log.jsonl`, `skipped.jsonl`

**Copy:** `work/million2/` holds `gen_ladder.sh`, `gen_synth.py` (unchanged), `make_queue_m.py`, `ladder_m.py`,
`runpoint_m.py`, `score_point.sh` and `analyze_m.py` from `work/million`, plus `gate2.py` and `bench_mon2.py` from
`work/scaling3` (the GPU 0 versions) and `hoct_cuda_first_cap.py` from `work/scaling2`. Run `diff` against the
originals to see every change.

**Deviations from the recipe** (million PROGRESS "GPU PHASE recipe" steps 3-5):
1. **Paths, code and GPU.**
   - Outputs: `million_v1/` becomes `fresh_2026-10-22/job5/`.
   - Code: worktree `million` becomes `scaling3_main` (main).
   - GPU: GPU 1 becomes GPU 0 (gate2 and runpoint's UUID, from scaling3's adapted copy).
   - Scripts: `work/million` and `work/scaling2` become `work/million2`.
2. **gate2.py** (job 1's scaling3 version) has two changes:
   - The target-GPU threshold is 1024 MiB instead of 2048 (the "< 1 GiB" rule), and the `IDLE_MEM_MIB` file can
     override it.
   - The idle-gate python patterns (`bfs2.cli`, `runseg`, `prof_run`, `ooc_run`, `runpoint`) are added to its
     foreign-process regex.

   Its other requirements are unchanged: other GPUs under 4 GiB, no libcuda users, load under 4, D: under 50 MB/s, and
   Windows CPU under 10 %.
3. **Steps run in sequence.** Generation runs to completion before the ladder starts. The recipe let the ladder start as
   soon as the first dataset existed, but a ladder point measured during generation would have been contaminated by
   its CPU and disk use.
4. **make_queue_m.py** leaves out any dataset whose generation did not finish and reports it in `queue.txt`. Without
   that, ladder_m.py waits forever for a missing `man_track.txt`.
5. **ladder_m.py** also stops on `fresh_queue/STOP`. If it was stopped, the inputs are kept so the job can be rerun to
   resume.
6. **Generator under guard.** Each generator call runs under guard.py, because a 1M frame is about 17 GB per uint32
   array.
7. **Input deletion** happens after the ladder finishes and every point is scored. It removes all hard links to the
   inputs too: the harness's `detections/` and `images/`, and `run_bfs`'s `01_RES_bfs_app/{masks,images}`. Without that,
   deleting the CTC folder would free nothing.
8. **Order.** The recipe said this ladder runs "absolutely last"; the chain runs it third (before jobs 3 and 4), as you
   set.

---

## Job 3: TRIF big frames t32 and t64 (`jobs/50_job3_trif_big.sh`)

**Measures:** for each point, BFS with `track_ooc` off and on (default 8 GB slab budget), through `prof_run.py`. That is
the CTC harness's `run_bfs`, with app tracking and the CTC export, and inputs symlinked. The two points:
- t32: 2x4x4 tiles of TRIF 02, 1950 x 7280 x 4000 = 56.8 Gvox per frame, 10 frames
- t64: 4x4x4 tiles, 113.6 Gvox per frame, 6 frames

Each run records wall time, `run_bfs` seconds, peak RSS (process tree and ru_maxrss) and GPU 0 peak and utilisation.
Per-tile invariance means tracks and parent links per tile from `res_track.txt` (scaling2/per_tile.py logic) equal the
x1 frame tracked over the same frames; the x1 references, at N=10 and N=6, are also run off and on. The off and on
outputs are also compared with bytes_same.sh. One point at a time: x1 references, `df` check, generate, off, on,
compare, delete the inputs.

**Inputs:**
- Source: `/mnt/d/BFS_tracking_figure/CTC/dev/Fluo-N3DL-TRIF/02` (frames T060-T069, present). The largest label is 408,
  so both points stay uint16.
- x1 reference: `scaling2/TRIF/Fluo-N3DL-TRIF-x1` (present).
- Generated: t32 about 882 GB and t64 about 1,060 GB. Each estimate is the source frames' file sizes x tiles x 1.05, and
  each point is refused if it would leave less than 300 GB free.

**Expected:** about 10-16 h. For each point, generation takes about 1-3 h (16 forked encoders, LZW). The off run, scaled
from the scaling2 t8 point (93 s per 14 Gvox frame, 4.4 GB RSS), is about 1 h for t32 and about 1.3 h for t64. The OOC
runs are less certain, perhaps 1-5 h each, because they scan every voxel. The in-RAM arm at t64 may hit the 150 GiB
limit; that is recorded as a limit. The x1 references add about 15 min. The disk peak is about 1.06 TB, transient.

**Outputs:** `fresh_2026-10-22/job3/`:
- `summary.md`: one table row per point and arm, the per-tile check, the off-vs-on bytes result, and generation stats.
- `runs/trif_{x1n10,t32,x1n6,t64}_{off,on}/` (res/, res_bfs_app/, runtime.json, rss.tsv, run.log), each with
  `.guard.json`, `.tsv` and `.log`.
- `gen_<pt>.{log,guard.json}`
- `TRIF_big/<ds>/{02_GT/TRA/man_track.txt, labels_per_frame.txt}`; images and masks are deleted.

**Deviations from the recipe** (ooctrack PROGRESS GPU PHASE item 2):
1. **Streamed generator.** `lib/make_trif_ladder_stream.py` replaces `million/make_trif_ladder_big.py`.
   - The original builds each tiled frame as one array in RAM. A t64 frame is about 228 GB per array, more than the
     machine's memory; t32 is about 114 GB.
   - The copy streams one plane at a time: forked workers build each plane from the source frame and LZW-encode it,
     with a bounded window of pending planes.
   - The arithmetic, the tifffile call and the man_track handling are the original's.
   - On small arrays (uint16 and uint32 labels, odd sizes, partial 4-row strips) its files were byte-identical to the
     original `transform()` + `write_par()`.
   - Generation also runs under guard.py.
2. **Frames.** t32 uses 10 frames and t64 uses 6, as asked. The generator already clips the lineage at the last
   generated frame.
3. **Profiler off.** `PROF=none` (with `RSS_LOG=1`). The recipe's command left prof_run's default, cProfile, on, which
   inflates the time being measured. The identity gates used `PROF=none`.
4. **Extra references.** The x1 reference runs (off and on, same frames) are additions. Per-tile invariance needs a
   reference over the same frames, and scaling2's x1 point used 20.
5. **Paths and GPU.** Outputs go under `fresh_2026-10-22/job3` instead of `million_v1/TRIF_big`, GPU 0 is used instead of
   GPU 1, and the env is `bfs2-trt11`.

---

## Job 4: ~1 Tvox/frame masks-only (`jobs/60_job4_tvox.sh`)

**Measures:** tracking with `track_ooc=True` and `track_ooc_ram_gb=16`, through `ooc_run.py` (app tracking plus the
streamed CTC export). It records track seconds, CTC seconds, peak RSS, min MemAvailable and GPU 0 peak.

The frame is synthetic `tile_r6` padded (2, 16, 16), zoomed 3 and tiled 33 x 10 x 10: 6336 x 12570 x 12570 = 1.00 Tvox,
in 3,300 tiles. That is about 1.0M objects per frame, at about 10.6 % foreground, over 3 frames.

Per-tile invariance compares against the zoom-3 single tile (tile_series.py with `--tiles 1 1 1`), tracked with the same
settings.

**Inputs:** `/home/derekt/ooctrack_dev/synth/tile_r6/01_ST/SEG`, present with 5 frames, of which the first 3 are used.

**Expected:** about 8-10 h:
- Generating the reference: about 2 min.
- Generating the 1 Tvox frames: about 2 h (scaled from big155's 390 s per 155 Gvox frame).
- Tracking: about 1 h per frame. The recipe's estimate is 2.8 s per Gvox-frame on 4 CPU threads.
- CTC export: about 2.5 h, from big155's 3 s per Gvox-frame.

Disk use is about 90 GB written: about 26 GB of inputs, deleted after the run, plus about 60 GB of tracked and CTC masks.

**Outputs:** `fresh_2026-10-22/job4/`:
- `summary.md`: frame stats, both runs, and the per-tile YES/NO.
- `runs/{tvox_ref_ooc,tvox_ooc}/` (app/tracked, res/, runtime.json, rss.tsv), each with `.guard.json` and `.log`.
- `gen_*.{log,guard.json}`
- `ref/` (the small reference tile, kept) and `tvox/tiles.json`

**Deviations from the recipe** (ooctrack PROGRESS GPU PHASE item 3):
1. **3 frames,** using the first 3 source frames (the recipe said 3-5).
2. **Reference tile.** The recipe calls the x1 reference "the zoom-3 single tile". But `tile_series.py`'s own `x1/`
   output is the unzoomed tile, so the reference is generated separately with `--tiles 1 1 1 --zoom 3` and run with
   `TILES=1`.
3. **GPU and outputs.** GPU 0 by UUID instead of GPU 1. Outputs go under `fresh_2026-10-22/job4` instead of
   `<D:>/ooctrack_tvox` and `ooctrack_runs`.

---

## Risks noted while preparing

- **Shared worktree.** Every job depends on `/home/derekt/bfs_wt/scaling3_main` staying at `2f8bea617` with no tracked
  edits. Job 1 uses the same tree. If it moves or gets modified, `check_tree` stops each job immediately with exit 1.
- **Inputs outside this queue's control:**
  - Dev data on /home: `million_dev/synth/syn50k` (job 2), `ooctrack_dev/ladder/z4` (job 6), `ooctrack_dev/synth/tile_r6`
    (job 4). All three are present.
  - On F:: the LODO CTC sets and the lattice inputs (job 2). F: is job 7's benchmark disk.
- **Gates that may never open:**
  - The idle gate needs GPU 0 under 1 GiB when idle. Use `IDLE_MEM_MIB` if the WSL baseline is higher.
  - Job 5's gate2 also needs the Windows host quiet: under 10 % CPU, and D: under 50 MB/s over 30 s.
  - A gate that never opens waits forever and logs why every 10 min.
- **Long or capped points:**
  - Job 5's HOCT points are capped at 8 h each.
  - The 1M BFS point may reach runpoint's 4 h cap. That counts as a hard limit and skips nothing else, because it is
    the series' largest point.
- **Memory limits:** the in-RAM arm of t64 (job 3) could hit the 150 GiB rule. That is recorded as a limit, and the OOC
  arm still runs.

## Rerun 2026-10-24 (after the overnight run of 10-23/24)

Driver: `chain_rerun.sh` (45 -> 50 -> 60). Attempt-1 records are kept, not overwritten:
`fresh_2026-10-22/job3/attempt1_2f8bea617/`, `job4/attempt1_2f8bea617/`, `job5/runs/hoct_syn50k__attempt1_misclassified/`.

- **Job 4 (1 Tvox)**: tracking was fine, but saving the masks failed. `frame_stream.write_tiff` never passed `bigtiff`, so the zstd tracked mask hit the 4 GiB classic-TIFF limit (`struct.error`), and `tiff_writer.imwrite` then retried with LZW and then uncompressed (~4 TB/frame). A disk guard paused the run with SIGSTOP at 04:14; it was killed on 10-24 with the user's OK. Fixed in PR #847 (dff9f7f9d: BigTIFF from the uncompressed size on every tracking write path; fall back on a missing codec only). Jobs 3 and 4 now measure dff9f7f9d in the clean worktree `/home/derekt/bfs_wt/scaling3_fix847`; `common.sh` takes WT/SHA from the environment. Files under 4 GiB are byte-identical to 2f8bea617's. The generated 1 Tvox frames are reused (`gen_tvox.guard.json` ok, 3 frames + tiles.json) and deleted only after a clean run.
- **Job 3 (TRIF big)**: both generators were killed by `guard.py`'s summed-RSS limit (159.5 GiB > 150) while MemAvailable never fell below 183 GiB. Summed RSS counts the pages that the 16 forked workers share once per worker. `guard.py --rss-gib 0` now turns that limit off, and the generator runs with only the 30 GiB MemAvailable floor. The x1 references are rerun on dff9f7f9d.
- **Job 5 (HOCT)**: hoct_syn50k stopped on `RuntimeError: CUDA out of memory`, raised through TorchScript by HOCT's edge model. `runpoint_m.py` did not recognise it as an OOM and filed it as a crash; now fixed. The allocation (13.05 GiB requested with 30.55 GiB allocated) failed against the 43.01 GiB 90% cap while 13.82 GiB was still free on the device. `45_job5_hoct_rerun.sh` therefore reruns hoct_syn50k under the cap and adds `hoct_syn50k_nocap` as validation (series `syn_nocap`, kept out of the fits). It runs `hoct_syn100k_nocap` only if 50k finishes clean without the cap. syn50k/syn100k are regenerated and must match job 5's synth.json (apart from `seconds`) and man_track.txt. `analyze_m.py` skips every `__` attempt folder, and `lib/job5_summary.py` lists superseded attempts separately.

### Overlap note, 2026-10-24 ~11:30-12:32 (during job 3 trif_t32_on)
Zebrahub CTC scoring ran on this machine while trif_t32_on (started 11:14:55) was being timed: an S3 download of
0.6 GB to F:, a frame-0 probe, build_ctc.py (4.5 min, nice 19, 4 decode threads, 20 masks read from F:), two
stock-vs-sparse scorer checks (HeLa, 2 Zebrahub frames; the 2-frame stock run allocated ~4 GB) and the 20-frame
score (45 s). Nothing touched D: or the GPUs. Treat trif_t32_on's wall time as possibly perturbed by a few percent;
compare it with trif_t32_off with that in mind.
