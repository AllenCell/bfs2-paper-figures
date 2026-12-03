# Rebuilding figures from regeneration runs

`scripts/rebuild_from_run.py` rebuilds the figures a regeneration run feeds and compares each with
the published figure. It never writes this checkout's `data/` or `figures/`; it builds in a detached
worktree under `regen/_work/` (gitignored) and removes it afterwards.

## The run folder it reads

```
<run>/                         delivered by BFS reproducibility/common/beaker_run.py collect or repro_out.py run
  RUN_INFO.json                release, release_commit, image, cluster, stages, job{workload_url, job_url, ...}
  REGEN_REPORT.md              the run's own report, with the Beaker links
  SHA256SUMS
  ...                          the run's outputs (masks, tables)
  figures_stage/               written by the figure's assemble/stage step (older workstation runs: stage/)
    STAGE.json                 optional: {"schema": 1,
                                          "datasets": {"<dataset>": {"<rel path>": "<sha256>", ...}},
                                          "figures": ["figure_4", ...],          # else chosen from provenance
                                          "assembled_by": {"repo": "BFS", "commit": "...", "script": "..."},
                                          "change_report": "change_report.csv"}
    SHA256SUMS | STAGE_SHA256.json   optional checksums (any of these, or the run's SHA256SUMS, is used)
    change_report.csv          optional: every number the figure shows, published vs regenerated
    <dataset>/...              replaces those files of data/<dataset>/; files it omits stay as published
```

A run delivered from Beaker holds BFS outputs, not figure data: run the figure's assemble step on it
first (it writes `figures_stage/`). The tool refuses a run without a stage, a staged file whose
checksum does not match, a checksummed file missing from the stage, a dataset that is not in `data/` and a file no manifest declares
(`--new-dataset` accepts the last two on purpose).

## What it writes

Into `<run>/figures_rebuild/` (one run), `<parent>/<YYYYMMDD>_figures_rebuild/` (several runs) or
`--out`; an existing non-empty folder is refused. A UNC destination is written locally and copied with
robocopy, which only adds files.

| File | Content |
|---|---|
| `FIGURE_REBUILD_REPORT.md` | per figure: verdict, pages that differ, inputs whose checksum changed, the runs it read with links to their `REGEN_REPORT.md` and Beaker workload and job, layout check |
| `rebuild.json` | the same, machine-readable |
| `<figure>/<figure>.pdf`, `<figure>.png`, `<figure>_published.png` | rebuilt PDF, its preview, the published preview |
| `<figure>/diff/<figure>_pageN_diff.png` | red: ink only in the rebuild; blue: ink only in the published page; purple: colour change |
| `<figure>/provenance.json` | the build's provenance, with `regen_runs`; its `bfs` block is the release a source receipt pins, else the run's `RUN_INFO.json` release (`"ref": "regen run <name>"`), else the local BFS checkout's `origin/main` (null when there is none). A run without `RUN_INFO.json` therefore records the checkout, not the run, and the report says so |
| `supp_tables/` | Tables S1-S5, when they read a staged dataset (compared cell by cell with the published workbook) |
| `inputs/staged_inputs.csv` | every staged file: dataset, manifest, run, same/changed/new, checksums; files kept as published |
| `runs/<run>/change_report.csv` | the run's own number-by-number comparison, when it has one |
| `logs/` | each build's log and the layout check |
| `SHA256SUMS` | every file above |

Verdicts: *identical* (same bytes), *identical except metadata* (same once the PDF dates and ids are
blanked), *pixel-identical* (same pixels on every page at 144 dpi), *differs*, *build failed* (the
figure code's own input checks refused the staged data, or it crashed; the log says which). Each
verdict says whether the figure's inputs changed, separating a data change from a code or
environment change.

## Calling it from the regeneration queue

After a route's outputs are collected and its assemble step has written `figures_stage/`, add a
`post` command to the route (`{out}` is the delivered run folder):

```yaml
post:
  - <the figure's assemble/stage step, writing {out}/figures_stage/>
  - cd "$FIGREPO" && uv run python scripts/rebuild_from_run.py '{out}'
```

or once at the end, over every collected run, for one combined report:

```bash
uv run python scripts/rebuild_from_run.py <run> <run> ... \
  --out '\\allen\aics\bfs\BFS_paper_2026_not_released\reproduction_runs\<YYYYMMDD>_figures_rebuild'
```

`--fail-on-diff` makes it exit 3 when a figure differs, for a queue that should stop there.
