# bfs2-paper-figures

Figure code, tidy data tables and human annotations behind every display item of the manuscript
*Denoising is all you need: BFS2 integrates 2D/3D segmentation, tracking, feature extraction and
classification of cells in one unified workflow*: Figures 1 to 7, Figures S1 to S14, Tables S1 to S5
and the graphical abstract, published in [`figures/`](figures/). Video S1 is a recorded session,
committed as captured ([`video_s1.mp4`](data/assistant_screenshots_2026-10-27/video_s1.mp4)).
The software the paper describes is [BFS2](https://github.com/derekthirstrup/BFS). The figures
rebuild from the committed tables, from processed BFS2 outputs in the public data release (or on
VAST), or from a fresh BFS2 run.

## Requirements

- [uv](https://docs.astral.sh/uv/) and Python 3.13 (`.python-version`; uv installs it). Every
  dependency is pinned in [`uv.lock`](uv.lock); [`requirements.txt`](requirements.txt) is the same
  set exported for pip.
- Arial, which the journal asks for. [`style.py`](src/bfs_figures/settings/style.py) finds
  `arial.ttf` and its bold and italic faces in the usual font folders, including `C:\Windows\Fonts`
  from WSL; without it the figures fall back to Liberation Sans, with the same metrics and layout.
  Each PDF embeds a subset of the installed font *file*, so another Arial version gives other PDF
  bytes for pixel-identical pages. The published files used Arial 7.05 (`arial.ttf` SHA-256
  `5f9f2d8104ad5e69…`); `scripts/verify_crm_reproduction.py` records the hash of every face it used.
- [ffmpeg](https://ffmpeg.org/) on the path, only to re-cut the graphical-abstract tiles from the
  BFS2 movie renders on VAST (`bfs-figures extract-abstract-tiles`, which `rebuild_from_vast.py`
  runs). The normal build uses the committed tiles.
- About 3 GB of disk. No GPU and no access to the acquisition data are needed for the fast rebuild.

## Rebuild everything from the committed tables

```bash
git clone https://github.com/AllenCell/bfs2-paper-figures.git
cd bfs2-paper-figures
uv sync --frozen --extra images
uv run --frozen python scripts/rebuild.py
```

`scripts/rebuild.py` builds every figure, the companions and Tables S1 to S5 into a dated folder
under `results/` (not committed), regenerates [`docs/data_provenance.md`](docs/data_provenance.md),
checks the layout and the journal's export rules, and publishes the result into `figures/`: the PDF,
SVG and Illustrator files, PNG previews, [`figures/LEGENDS.md`](figures/LEGENDS.md),
[`figures/PROVENANCE.md`](figures/PROVENANCE.md), one provenance record per figure in
`figures/provenance/`, and `figures/BUILD.json` with the Git object id of every source and output.
The full rebuild took about 14 minutes on one workstation. Afterwards `git status` should show no
changes; a changed file means that its inputs, the environment or the installed Arial differ. Set
`BFS_REPO` to a BFS2 checkout to record its released version in the provenance records of figures
that do not pin one themselves.

One display item at a time:

| Display item | Command (`uv run --frozen …`) | Files in `figures/` | Typical time |
| --- | --- | --- | --- |
| Figure 1 | `bfs-figures figure-1` | `figure_1.{pdf,svg,ai}` | 59 s |
| Figure 2 | `bfs-figures figure-2` | `figure_2.{pdf,svg,ai}` | 17 s |
| Figure 3 | `bfs-figures figure-3` | `figure_3.{pdf,svg,ai}` | 20 s |
| Figure 4 | `bfs-figures figure-4` | `figure_4.{pdf,svg,ai}` | 18 s |
| Figure 5 | `bfs-figures figure-5` | `figure_5.{pdf,svg,ai}` | 15 s |
| Figure 6 | `bfs-figures figure-6` | `figure_6.{pdf,svg,ai}`, `figure_6_draft_status.json` | 18 s |
| Figure 7 | `bfs-figures figure-7` | `figure_7.{pdf,svg,ai}` | 4.5 min |
| Figure S1 | `bfs-figures supp-figure-1` | `supp_figure_1.{pdf,svg,ai}` | 26 s |
| Figure S2 | `bfs-figures supp-figure-2` | `supp_figure_2.{pdf,svg,ai}`, `supp_figure_2_page{1..4}.pdf`, `supp_figure_2_page{2..4}.svg` | 36 s |
| Figure S3 | `bfs-figures supp-figure-3` | `supp_figure_3.{pdf,svg,ai}`, `supp_figure_3_page{1,2}.pdf`, `supp_figure_3_page2.svg` | 15 s |
| Figure S4 | `bfs-figures supp-figure-4` | `supp_figure_4.{pdf,svg,ai}`, `supp_figure_4_page{1..4}.pdf`, `supp_figure_4_page{2..4}.svg` | 1.6 min |
| Figure S5 | `bfs-figures supp-figure-5` | `supp_figure_5.{pdf,svg,ai}`, `supp_figure_5_page{1..3}.pdf`, `supp_figure_5_page{2,3}.svg` | 26 s |
| Figure S6 | `bfs-figures supp-figure-6` | `supp_figure_6.{pdf,svg,ai}` | 19 s |
| Figure S7 | `bfs-figures supp-figure-7` | `supp_figure_7.{pdf,svg,ai}` | 14 s |
| Figure S8 | `bfs-figures supp-figure-8` | `supp_figure_8.{pdf,svg,ai}`, `supp_figure_8_page{1..3}.pdf`, `supp_figure_8_page{2,3}.svg` | 32 s |
| Figure S9 | `bfs-figures supp-figure-9` | `supp_figure_9.{pdf,svg,ai}` | 19 s |
| Figure S10 | `bfs-figures supp-figure-10` | `supp_figure_10.{pdf,svg,ai}` | 8 s |
| Figure S11 | `bfs-figures supp-figure-11` | `supp_figure_11.{pdf,svg,ai}`, `supp_figure_11_page{1..3}.pdf`, `supp_figure_11_page{2,3}.svg` | 11 s |
| Figure S12 | `bfs-figures supp-figure-12` | `supp_figure_12.{pdf,svg,ai}`, `supp_figure_12_page{1,2}.pdf`, `supp_figure_12_page2.svg` | 8 s |
| Figure S13 | `bfs-figures supp-figure-13` | `supp_figure_13.{pdf,svg,ai}` | 10 s |
| Figure S14 | `bfs-figures supp-figure-14` | `supp_figure_14.{pdf,svg,ai}` | 6 s |
| Graphical abstract | `bfs-figures graphical-abstract` | `graphical_abstract.{pdf,tif}` | 3 s |
| Tables S1 to S5 | `bfs-figures build-supp-tables` | `table_S{1..5}.csv`, `supplementary_tables.{md,xlsx}` | 1 s |
| Video S1 | not rebuilt (a recording) | in `data/assistant_screenshots_2026-10-27/` | |
| Figure 3 companion montage | `bfs-figures figure-3-montage` | `figure_3_montage.{pdf,svg,ai}` | 28 s |
| Figure 4 companion montage | `bfs-figures figure-4-montage` | `figure_4_montage.{pdf,svg,ai}` | 18 s |
| Membrane perimeter review | `bfs-figures membrane-perimeter-review` | `membrane_perimeter_review.{pdf,svg,ai}`, `…_page{1..3}.pdf`, `…_page{2,3}.svg` | 15 s |

Each command writes `results/<date>/<item>/`; `uv run --frozen bfs-figures publish-figures` copies
the newest complete build into `figures/`. `bfs-figures` lists every command; `bfs-figures figure-3
--help` prints a legend, which is the docstring of the code that draws the figure. Table S5 is
transcribed from the manuscript ([`capabilities.csv`](data/table_s5/capabilities.csv)). The
companions are enlarged review pages, not journal display items.

## Check the tables against processed data in the public release

The committed tables are reductions of BFS2 outputs. The paper's public data release holds them
(`s3://allencell/aics/bfs2_segmentation_tracking_datasets/`, anonymous reads, browsable at
<https://app.quilt.bio/b/allencell/tree/aics/bfs2_segmentation_tracking_datasets/>), so no Allen
Institute access is needed:

```bash
uv run python scripts/rebuild_from_vast.py --from-public DIR    # download the sources, then check
```

`--from-public` downloads each table's sources (about 11 GB for all of them; files already in `DIR`
at their size are kept) into `DIR/BFS_paper_2026/`, the archive's layout, and reads that copy as
the archive. `--only` limits both the download and the check. Run it on Linux or macOS (on Windows,
in WSL): the comparison is byte for byte, and Windows writes the CSVs with CRLF line endings. On
2026-12-15 every table came out identical this way, in a Linux session that could not see the
workstation drives or the Allen share. Inside the Allen Institute the same files are archived on the
VAST storage at `\\allen\aics\bfs\BFS_paper_2026`, one folder per figure group; mount
`\\allen\aics\bfs` and set `BFS_REPRO_VAST_MOUNT` to the mount point (default `/allen/aics/bfs` on
Linux; on Windows `\\allen\aics\bfs`):

```bash
export BFS_REPRO_VAST_MOUNT=/allen/aics/bfs
uv run python scripts/rebuild_from_vast.py --list           # the covered tables and their VAST sources
uv run python scripts/rebuild_from_vast.py                  # re-derive and compare all of them
uv run python scripts/rebuild_from_vast.py --only NAME ... --out DIR
```

It reads only under `$BFS_REPRO_VAST_MOUNT/BFS_paper_2026`, re-derives each table with the stager
or scorer that wrote it into `DIR/<name>/` (default `results/from_vast/`, not committed), compares it
with the committed copy and prints one line per table: its name, its VAST source and `identical` or
`DIFFERENT`. It exits 1 if any table differs or cannot be re-derived. Identical means byte for byte,
except that an `.npz` is compared by its arrays (its zip headers hold the write time) and a table may
set aside JSON keys that record the run rather than the data; the line says so, and
`DIR/report.tsv` lists every file. `--list` reads no data. The full check took about 27 minutes on
one workstation, 21 of them for `boundary_alignment`, which recomputes the shape tables from the
Figure 2 and 3 masks on VAST. Tables derived from raw acquisitions, or
from runs not archived as processed outputs, are left to reprocessing from raw data (below). So is
the perimeter rescore in [`reviews/perimeter-rescore-defadd9e6-2026-10-30/`](reviews/perimeter-rescore-defadd9e6-2026-10-30/README.md);
the eight original reference masks it reads are on VAST and listed in `supp_figure_5.csv`. Each
manifest's `produced_by` ([`src/bfs_figures/manifests/`](src/bfs_figures/manifests/)) names the
script that made its table.

## Every file a figure uses, on VAST

[`release/manifests/`](release/README.md) lists every file each display item uses: its raw
acquisitions, its committed inputs and every source those name (the masks a score table was
computed from, the images a panel was cut from, the receipts and settings of the runs). Each row
says where the file is kept now: `archived` with its VAST path, `fms` with the public URL of a raw
acquisition, or `repository`, and `destination_s3_uri` gives its public copy in the paper's data
release. Superseded runs are not listed.
`scripts/vast_assets.py` reads these lists, with the VAST share mounted as above, or with
`--from-public` downloads a display item's archived files from the public release:

```bash
uv run python scripts/vast_assets.py                                # every item: files and bytes by status
uv run python scripts/vast_assets.py --figure figure_5 --list       # one row per file and where it is
uv run python scripts/vast_assets.py --figure figure_5 --check      # each archived file is there, at its size
uv run python scripts/vast_assets.py --figure figure_5 --check --hash   # and at its recorded sha256
uv run python scripts/vast_assets.py --figure figure_5 --copy-to DIR    # copy them, in the archive's layout
uv run python scripts/vast_assets.py --figure figure_5 --copy-to DIR --from-public   # download them, same layout
```

`--figure` takes the names of [`release/manifests/by-figure/`](release/manifests/by-figure/)
(`figure_1` to `figure_7`, `supp_figure_1` to `supp_figure_14`, `graphical_abstract`, …) and may
repeat; without it every item is used. The figure code reads a recorded workstation path
(`F:\…`, `D:\…`) from its archived copy through
[`data_locations.readable`](src/bfs_figures/library/data_locations.py), using
[`release/vast_path_map.tsv`](release/vast_path_map.tsv) and the archive's own index, so the scripts
above run unchanged on any machine with the share mounted. The raw acquisitions are read from their
public URL. `--list` prints, per file, its mounted VAST path and its public URL.

**The public release.** Since 2026-12-09 the archive's released files are public at
`s3://allencell/aics/bfs2_segmentation_tracking_datasets/` (us-east-1, anonymous), at their paths below `BFS_paper_2026`, and
the raw acquisitions and black references under `raw_nd2/<plate barcode>/` and `raw_czi/<plate barcode>/`,
each under its own file name. Every archived inventory row's `destination_s3_uri` is its public copy (7,326
of 7,327 in `files.csv`; the other is the public Cell Tracking Challenge data, kept in
`BFS_paper_2026_not_released` and public at celltrackingchallenge.net), and `--list` prints it. `fms_s3_url`
is the raw file's URL in the release; the FMS URLs recorded before still answer
([`release/external_sources.tsv`](release/external_sources.tsv) keeps each in `previous_urls`). After the
public data manifest changes, refresh the table and the columns; the scripts do not change:

```bash
uv run python scripts/refresh_external_sources.py <BFS2>/reproducibility/public_data_manifest.csv
uv run python scripts/build_release_manifests.py --relocate-only \
    --archive-index "${BFS_REPRO_VAST_MOUNT:-/allen/aics/bfs}/BFS_paper_2026/00_index/path_map.tsv" \
    --public-listing <listing.tsv>   # optional: the bucket's anonymous listing, key<TAB>size; sets public_access_verified
```


## From a new run

`scripts/rebuild_from_run.py` rebuilds the figures that a BFS2 run feeds and compares each with the
published page. It consumes a run folder produced by the BFS2 reproducibility guide (below): plain
BFS2 output with a `handoff.csv` naming its projects, which `scripts/stage_from_run.py` turns into
the `data/<dataset>/` files a figure reads, with checksums in `figures_stage/STAGE.json`.

```bash
uv sync --frozen --extra images --extra membrane-review
uv run --frozen python scripts/stage_from_run.py <run> --figure figure_5   # --figure may repeat
uv run --frozen python scripts/rebuild_from_run.py <run>                   # --dry-run prints the plan
```

None of the runs archived on VAST (`BFS_paper_2026_not_released/reproduction_runs/`) has these handoff files, so
this route is for fresh runs. There are stagers for Figures 2 to 7 and Figures S1, S5, S7, S8 (which
also stages S9 and S14) and S10. Figure 1 and the graphical abstract read datasets these stagers
own; Figures S11 to S13 draw screenshots, a recorded session and fitted attenuation tables that no
BFS2 run produces. The rebuild runs in a separate worktree, never in this checkout, and reports for
each figure whether the page is identical, identical except metadata, pixel-identical or different,
with a difference image for every changed page. [`regen/README.md`](regen/README.md) describes the
run layout and the report.

## From raw data

Reprocessing the acquisitions with BFS2 (preprocessing, segmentation, tracking, features and
classification) is described figure by figure in the BFS2 reproducibility guide, `reproducibility/`
in the BFS2 repository (pull request [#841](https://github.com/derekthirstrup/BFS/pull/841)). It
reads its inputs from their public URLs in the release above (BFS2 pull request
[#987](https://github.com/derekthirstrup/BFS/pull/987) pointed it there), apart from the few the
manifest still lists as `vast_only` or `not_public_yet`, which are on the VAST archive only, and ends
with a run folder for the route above. Every raw source is in the public data manifest, with its
public URL or a note that it is not public: `00_index\public_data_manifest.csv` in the VAST archive and
`reproducibility/public_data_manifest.csv` in BFS2. The manifest also covers the data behind model
training and the recipes; [`release/external_sources.tsv`](release/external_sources.tsv) is the part
the display items use.

## Where the data and annotations come from

- [`docs/data_provenance.md`](docs/data_provenance.md) lists, for every dataset under `data/`, the
  command that produced it, the run folder it came from and where that folder is archived now. It is
  generated from the manifests by `bfs-figures build-data-provenance`.
- [`release/`](release/README.md) inventories the files behind each figure with checksums and where
  each is kept: [`vast_path_map.tsv`](release/vast_path_map.tsv) maps workstation folders to the VAST
  archive, and [`external_sources.tsv`](release/external_sources.tsv) gives the public URL of every
  raw source a display item uses, or says that it is not public.
- Human annotations are committed as made. Figure 5 lattice tracking reviews:
  [`data/lattice_tracking_2026-10-06/`](data/lattice_tracking_2026-10-06/) (`annotations/`,
  `completed_*_review/`, `review_update_2026-10-21/`) and `reviews/lattice-*`,
  `reviews/hoct-link-review-2026-10-09/`. Figure S5 membrane edges:
  [`data/perimeter_human_2026-10-23/`](data/perimeter_human_2026-10-23/) and the `reviews/s5-membrane-*`
  and `reviews/perimeter-*` rounds. Figure 7 mitotic phases:
  [`data/mitotic_annotations_8816_2026-11-10/`](data/mitotic_annotations_8816_2026-11-10/) and
  [`data/mitotic_boost_annotations_2026-11-04.csv`](data/mitotic_boost_annotations_2026-11-04.csv).
  Figure S7 CTC review: [`data/ctc_review_2026-11-11_main/`](data/ctc_review_2026-11-11_main/).
  [`.gitattributes`](.gitattributes) keeps these and other frozen evidence byte-for-byte, line
  endings included. Dated run records and review packages are kept as written: they name the
  workstation folders and review tools of the time (most tools are not in this repository).

## Verification

```bash
uv run --frozen ruff check . && uv run --frozen ruff format --check .
uv run --frozen pytest -q
uv run --frozen bfs-figures check-figure-layout          # no overlapping or covered text
uv run --frozen bfs-figures check-figure-spec published  # the journal's export rules, on figures/
uv run --frozen bfs-figures build-data-provenance && git diff --exit-code docs/data_provenance.md
uv run --frozen python scripts/verify_crm_reproduction.py
```

`verify_crm_reproduction.py` rebuilds Figures 1 to 4 and the abstract from a temporary copy that
holds only the source code and the data files each figure's provenance lists, with reads from the
acquisition drives forbidden, checks that the pages are pixel-identical, and records the fonts and
package versions in [`docs/crm-reproduction-verification.json`](docs/crm-reproduction-verification.json).
`git hash-object` confirms any file against `figures/BUILD.json`. [`ci.yml`](.github/workflows/ci.yml)
runs the lint, the tests and the full build on a clean runner, which has Liberation Sans, not Arial.

## Citation and license

If you use this repository, please cite the manuscript above and this repository
([`CITATION.cff`](CITATION.cff)). The repository is released under the BSD 3-Clause License
([`LICENSE`](LICENSE)).
