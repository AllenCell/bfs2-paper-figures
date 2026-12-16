# Raw-data release manifests

This folder inventories the files behind each figure. Original acquisition files are distinguished
from cropped TIFF inputs, restored images, reference/prediction labels, model checkpoints, settings
and analysis tables. Since 2026-12-09 the paper's data release is public at
`s3://allencell/aics/bfs2_segmentation_tracking_datasets/`: the archive's released files at their paths below `BFS_paper_2026`,
and the raw acquisitions (kept by the Allen file management system, FMS) under `raw_nd2/` and `raw_czi/`.
[`external_sources.tsv`](external_sources.tsv) gives the public URL of every raw source a display item uses,
or says that it is not public. The `proposed_s3_key` column of the inventory CSVs belongs to an earlier plan
for a separate deposit, which was not carried out.

- [Original acquisitions and black references](manifests/raw-acquisitions.csv): deduplicated
  source containers shared across figures, their original network/cloud locations and proposed keys.
- [Per-figure manifests](manifests/by-figure/): Figures 1–7, S1–S14, the graphical abstract,
  Figure 3's companion montage, and the separately named matched Figure 3 review.
- [Master file inventory](manifests/files.csv): source paths, figure associations, evidence,
  role, file size, full SHA-256 where verified, historical recorded hashes and proposed S3 keys.
- [Acquisition scenes](manifests/acquisition-scenes.csv): original file-list rows preserving
  scene, channel, timepoint and crop provenance. These are source-project settings, not a
  replacement for corrected run-specific inference receipts.
- [Coverage summary](manifests/figure-summary.csv), [machine-readable summary](manifests/summary.json)
  and [unresolved selectors or identities](manifests/gaps.csv).
- [Source plan](source-plan.json): explicit acquisition-to-figure map and bounded selectors.
  It is the editable source for these generated CSVs.
- [VAST path map](vast_path_map.tsv) and [external sources](external_sources.tsv): where each
  workstation path is kept now (see below). [`vast_pending.tsv`](vast_pending.tsv) holds the folder
  the map adds beyond the archive's index.

## Where the files are kept now

`source_uri` records where each file was on the acquisition and analysis workstation, which readers
cannot open. Three columns at the end of every inventory CSV say where it is kept now:

| Column | Meaning |
| --- | --- |
| `archive_status` | `archived` (in a folder archived whole), `partial` (a folder archived with only the figure files), `in_partial_folder` (in such a folder; archived only if a figure reads it), `fms` (raw file kept by the Allen file management system), `not_archived`, or `repository` (a file in this repository) |
| `vast_path` | the archive path under `\\allen\aics\bfs\BFS_paper_2026` (internal to the Allen Institute); `;`-separated when a folder was split across figure folders |
| `fms_s3_url` | the public URL of a raw acquisition or black reference, in the paper's data release since 2026-12-09 (its earlier FMS URL: `previous_urls` of `external_sources.tsv`) |
| `destination_s3_uri` | the file's public copy in the data release (`s3://`; `;`-separated like `vast_path`): an archived file below `BFS_paper_2026` at its path, a raw file at its key; empty for a file the release does not hold (`BFS_paper_2026_not_released`) |
| `public_access_verified` | `True` when every `destination_s3_uri` was found in an anonymous listing of the bucket (`--public-listing`) |

They are resolved through two tables copied from the archive's `00_index\`:

- `vast_path_map.tsv`: workstation folder prefix to archive folder prefix, the archive's per-file
  `path_map.tsv` collapsed to folders by `scripts/build_vast_path_map.py`. `coverage` is
  `whole_folder` when everything the workstation folder held was archived and `listed_files` when
  only the files directly in it that the figures read were; subfolders holding archived files
  have their own rows. `files`, `bytes`, `categories` and `figures` summarise each row.
  [`vast_pending.tsv`](vast_pending.tsv) adds rows the archive index cannot give:
  - `moved_whole`: the tracking workspace `D:\BFS_tracking_figure`, moved whole to
    `CTC_Tracking_Data\BFS_tracking_figure`, which the index does not list;
  - `same_content`: a workstation file whose byte-identical copy (sha256 of both checked) is
    already archived under another path, so it was not copied again;
    `same_content_recorded_hash` is the same for a file no longer on the workstation, matched
    by its recorded sha256;
  - `symlinked_folder`: a workstation folder that is a symlink to a folder archived elsewhere
    (the Figure 6 `regen_main_lag1` arms reuse the preprocessed frames of `regen`).

  A folder whose copy the index does not list yet can be added the same way (`categories`
  `copy_in_progress`); delete its row once the index lists its files, and rebuild the map. Index rows that cannot be a folder prefix (files of a Git commit,
  notes written for the archive, files the archive renamed) are left out of the map; their files
  still resolve through the archive's index.
- `external_sources.tsv`: every raw source a display item uses, one row per file (or per folder or
  annotation set where the source is not a single file), taken from the public data manifest's rows
  with a non-empty `used_by_figures`. The Figure 5 input is the stitched OME-TIFF folder and its OME-Zarr copy (the
  copy to deposit); the lattice tile CZIs they were stitched from, which no BFS run read, are in the archive's
  `00_index/public_data_manifest_provenance_20261202.csv`, not here. FMS keeps the raw acquisitions, so they are not copied into
  the archive. `s3_url` is the public URL: the object (or, ending in `/`, the folder) in the paper's data
  release, or the Cell Tracking Challenge download for its datasets; it is empty for a source that is not
  public. `previous_urls` holds the earlier URL (the FMS S3 object), which still answers. `allen_path` is the
  file's `\\allen` location. `where` is `public release S3 (+ Allen FMS, \\allen)` for a raw file FMS keeps,
  `\\allen (same file name is in the public release)` for an acquisition-folder copy of one
  (`br_20260622.nd2` has one row of each), `public release S3` for a source deposited only with the release,
  `external public (...)` or `not public yet`, and `named_in` lists the display items that use the source.
  Rows are sorted by `file`. `scripts/refresh_external_sources.py` refreshes `s3_url`, `previous_urls` and
  `where` from the public data manifest.
  The full public data manifest, which also covers the data behind model training and the
  recipes, is `reproducibility/public_data_manifest.csv` in the BFS2 repository and
  `00_index\public_data_manifest.csv` in the archive; it is not copied here.

With `--archive-index` (the archive's per-file index), every file is settled exactly as
`archived` or `not_archived`; without it, a file directly in a partially archived folder stays
`in_partial_folder`. The archive keeps the data behind the final figures, not the workstation
drives. Every listed file is archived (or kept by FMS or this repository); the 200 stitched
Figure 5 OME-TIFFs were archived on 2026-11-25 and are public in the release since 2026-12-09. After the
archive index changes, refresh
the map and the columns without touching any source file:

```bash
uv run python scripts/build_vast_path_map.py --index "${BFS_REPRO_VAST_MOUNT:-/allen/aics/bfs}/BFS_paper_2026/00_index/path_map.tsv"
uv run python scripts/build_release_manifests.py --relocate-only \
    --archive-index "${BFS_REPRO_VAST_MOUNT:-/allen/aics/bfs}/BFS_paper_2026/00_index/path_map.tsv"
uv run bfs-figures build-data-provenance
```

Each file occurs once in the master inventory. Per-figure CSVs intentionally share rows when
figures share data; upload the master list rather than copying each figure list separately.
The six original containers are two November 2025 Nikon acquisitions (high and low
irradiance), one May 2026 low-power H2B acquisition, one June 2026 performance-benchmark
acquisition, one June 2026 TOM20 acquisition and the organoid OME-Zarr. Five distinct
black-reference containers support the Nikon acquisitions. The June 2026 lattice inputs are
listed as a stitched input directory, not as an original container.
Original containers are retained whole, including the full lattice time series; image-panel
slices are not substitutes for raw data. Network/cloud source URIs are provenance only;
the inventory does not claim that they are public or currently reachable.

## Version boundaries

`figure_1.csv` now also includes the native nuclei/cell examples from the November high-power
acquisition and paired MegaSeg/Nellie results from TOM20 scene 0, C1, T0001. The TOM20
ND2 and Nikon0 black reference are added as original sources. The full ND2 is retained,
although the Figure 1 structure examples use only its first timepoint. Panel B now records
both co-acquired S21 channels (H2B C1 and CAAX C0), their four saved restoration stages,
black-reference/gain diagnostics and all eight committed lossless display volumes.
The original May acquisition remains one container shared with Figure 2; the additional
channel and processing files do not represent additional acquisitions.

The inventories list what the final figures use, not every earlier run. Besides the raw
acquisitions and each figure's committed inputs, they list every file those inputs name as their
source (role `current_source`): the masks a score table was computed from, the images a panel
was cut from, the run receipts and settings a staged table records. Paths named as an earlier or
superseded run (`published_*`, `original_*`, `previous`, `superseded_*` and the like), code (kept
in git) and a step's own outputs are not sources. A file the earlier checkout of this repository
held is listed by its path here when this repository commits it.
Role `reproduction_input` marks the files the BFS reproduction's Figure 3 post
(`reproducibility/regen/jobs/fig2_4/post.py fig3` in the BFS repository) reads to rebuild the S3/S5 inputs: the S3/S5
manifests, the September hand-reviewed exclusions and the 8 published Figure 2 reference masks it remaps them from.

`figure_2.csv` describes the approved matched r09 Figure 2 now drawn by `bfs-figures figure-2`.
Every mask behind Figures 2 to 4 was regenerated on BFS main defadd9e6 (`republish_v5`) and
rescored; the inventories list those masks and references, and what each republished case read
(its settings, input image and checkpoint, from the republish case tables). From the September
2026 study `F:\BFS_final_figures_20260921` they list only what the republish still reads: the
study definition, checkpoints, input images, the current case receipts, the reference metadata and
the cross-model agreement scores. Its published masks and references, other receipts, scoring
caches, job projects and repair records are superseded and not listed. The committed image
sections under `data/figure2_matched/` make the artwork portable; they do not replace the full
image stacks for segmentation or scoring.

`figure_3.csv` describes the currently published historical Figure 3. The anisotropy-3.09
alternative is separate in `figure_3_matched_review.csv`. Do not combine their scores or claim
that a current source-project CSV is necessarily the configuration of a historical run.
Some supporting source folders include more rows or stage outputs than the final plots use;
per-object/scene selection is specified by the associated extraction script and run receipts.

The supplements follow the current numbering (Figures S1–S14). `supp_figure_2.csv` and
`supp_figure_6.csv` are now the nuclear montage and the four-stage overlays, drawn from the Figure 2
and Figure 4 acquisitions; the throughput benchmark is `supp_figure_10.csv` and reads the October
2026 benchmark. `supp_figure_7.csv`, `supp_figure_8.csv` and `supp_figure_14.csv` list the public
Cell Tracking Challenge sequences as their input; S9, S11, S12 and S14 the June lattice series;
S13 the low-irradiance H2B acquisition. `graphical_abstract.csv` lists the four BFS2 summary
renders the abstract tiles are cut from and their acquisitions. `supp_figure_1.csv` is the label-free and
TOM20 example: the TOM20 ND2, its Nikon0 black reference, and the `F:\Tom20_str` images, masks,
receipts and run settings behind it. The historical S1 irradiance-CNR sources (including the
12.6% and 6.3% acquisitions) are no longer in the release. `supp_figure_3.csv` lists the two
H2B acquisitions of Figure 2 and that figure's images, references and 64 scored masks for the
eight boundary-alignment stacks; its per-object results are not inventoried.
`supp_figure_4.csv` lists both CAAX acquisitions and every S00 image and mask it draws.

## Rebuild and validate the inventory

From the figure repository root, with the VAST share mounted (`BFS_REPRO_VAST_MOUNT`, default
`/allen/aics/bfs`):

```bash
uv run python scripts/build_release_manifests.py \
    --archive-index "${BFS_REPRO_VAST_MOUNT:-/allen/aics/bfs}/BFS_paper_2026/00_index/path_map.tsv"
```

It reads `figures/provenance/` for each figure's committed inputs, so run it on a checkout with
published figures. Every file is recorded by its workstation path (`source_uri`), wherever it is
read from: a workstation file or folder that is not on this machine is read from its copy on the
mounted archive, and a selector whose workstation root is absent is matched against the archive's
per-file index. `--benchmark-root` and `--republish-root` name the matched benchmark run and
`republish_v5` by their workstation folders (`F:\BFS_final_figures_20260921`,
`D:\BFS_repro_main_20261027\republish_v5`); the archive holds only their figure files.
`--from-archive` reads every file from the archive even where the workstation still has it: run
with it, the build gives the committed inventory, which shows the inventory can be rebuilt once
the workstation drives are gone. The one difference is the modification time of a file the
archive keeps as a single copy of several identical workstation files
(`C:\dev\BFS2_2.31.2_3.14t\BFS\models\segmentation_models\nuclei\H2B_3D_compare_cpdino`, not
hashed by default at 1.2 GB). `--workers` (default 16) sets the threads that stat, hash and list
files: on the archive share the time goes to waiting on the network. The default hashes local files up to 16 MiB and preserves full historical hashes separately.
Larger inputs receive `pending_full_hash`; a recorded historical hash is not represented as a
fresh verification. For a complete pre-upload pass:

```bash
uv run python scripts/build_release_manifests.py --hash-all --locations /path/to/locations.json
```

`locations.json` maps an exact `source_uri` from the CSV to its readable local download or mounted
path. For example, map a `//allen/.../raw.nd2` key to `/mnt/archive/raw.nd2`. The generator does
not download files or attempt implicit network-drive access. Re-running reuses a previously
verified full hash only when the file's size and modification time still match (to the
microsecond, as the archive keeps it); a file of this repository, whose modification time is that
of its checkout, keeps its row when its sha256 is unchanged.

Resolve every unavailable source and changed-receipt flag relevant to the release. For each
copied object, verify the full SHA-256 against the uploaded object or a downloaded verification
copy; a multipart S3 ETag is not a file SHA-256. Fill the actual destination URI, version ID and
public-access verification only after those operations occur. The proposed keys are stable
path-derived identifiers, not assertions that an object already exists.

## Remaining release work

Original network acquisitions and black references need a readable mount/download and full
content hashes. Historical tracking radius-sweep measurements exist as source notes, with no
retained machine-readable export for all six radii. Not every historical classifier, denoiser,
label-free or semantic model checkpoint and training example has yet been resolved; those are
needed to claim complete inference/retraining reproducibility. The inventory includes available
matched-run checkpoints and settings, plus the current isolated BFS inference source for audit;
the historical execution revision must be checked against the saved provenance before rerunning.

Choose the S3 destination, complete these identity checks and finish the model/source gaps before
freezing a public data release. Public-read access should be enabled as a separate publication
step. Raw-data upload is independent of redrawing the already verified Figure 1 and Figure 2 artwork.
