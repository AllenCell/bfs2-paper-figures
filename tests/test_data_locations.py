"""Workstation paths must resolve to where the data are kept now, and never overclaim."""

import csv
from pathlib import Path

import pytest

from bfs_figures.library import data_locations as dl

ARCHIVE = dl.ARCHIVE_ROOT
FIG = ARCHIVE + "\\Fig2-4\\regen_run_outputs"
ALIAS_CATEGORIES = {"same_content", "same_content_recorded_hash", "symlinked_folder"}
# Folders renamed in the archive on 2026-12-07 so that released paths carry no user name:
# original prefix -> its archive folder.
RENAMED_OUT_OF_HOME = {
    "C:\\Users\\derekt\\.cellpose\\models": ARCHIVE
    + "\\Fig6_S1_S8-S11_TableS4_organoid_and_scaling\\models\\cellpose_models",
    "C:\\Users\\derekt\\Documents\\GitHub\\bfs-paper-figures\\reviews\\lattice-annotations-2026-10-06"
    "\\user_annotations": ARCHIVE
    + "\\Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking\\annotations\\bfs-paper-figures\\reviews"
    "\\lattice-annotations-2026-10-06\\user_annotations",
}


@pytest.fixture
def tables(tmp_path, monkeypatch):
    path_map = tmp_path / "vast_path_map.tsv"
    rows = [
        ("D:\\repro\\v5\\fig2", FIG + "\\repro\\v5\\fig2", "whole_folder"),
        ("F:\\caax", ARCHIVE + "\\Fig1\\inputs\\caax", "listed_files"),
        (
            "F:\\caax\\preprocessed",
            ARCHIVE + "\\Fig2-4\\inputs\\caax\\preprocessed",
            "whole_folder",
        ),
        ("F:\\caax\\models", ARCHIVE + "\\Fig1\\models\\caax\\models", "whole_folder"),
    ]
    with path_map.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["original_prefix", "vast_prefix", "coverage", "files", "bytes"])
        writer.writerows([(*r, 1, 1) for r in rows])
    external = tmp_path / "external_sources.tsv"
    external.write_text(
        "file\ts3_url\tallen_path\twhere\tnamed_in\n"
        "raw.nd2\thttps://s3.us-west-2.amazonaws.com/production.files.allencell.org/ab/raw.nd2"
        "\t\\\\allen\\aics\\microscopy\\raw.nd2\tAllen FMS\tdatasets.csv\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dl, "PATH_MAP", path_map)
    monkeypatch.setattr(dl, "EXTERNAL_SOURCES", external)
    monkeypatch.setenv(dl.MOUNT_ENV, str(tmp_path / "mount"))
    caches = (
        dl._rows,
        dl._children,
        dl._external,
        dl._live_index,
        dl._originals,
        dl._indexed_folders,
        dl._live_originals,
    )
    for fn in caches:
        fn.cache_clear()
    yield
    for fn in caches:
        fn.cache_clear()


def test_a_path_in_a_whole_archived_folder_maps_by_prefix(tables):
    for path in ("D:\\repro\\v5\\fig2\\S01\\mask.tif", "/mnt/d/repro/v5/fig2/S01/mask.tif"):
        location = dl.resolve(path)
        assert location.status == "archived"
        assert location.vast == (FIG + "\\repro\\v5\\fig2\\S01\\mask.tif",)


def test_case_differences_do_not_hide_an_archived_folder(tables):
    assert dl.resolve("d:\\REPRO\\v5\\Fig2").status == "archived"


def test_a_path_inside_the_archive_is_its_own_archive_copy(tables):
    path = ARCHIVE + "\\Fig7\\inputs\\masks"
    assert dl.resolve(path) == dl.Location(path, "archived", (path,))
    assert dl.resolve(path.replace("\\", "/")).status == "archived"
    assert dl.resolve(ARCHIVE + "_old\\Fig7\\inputs\\masks").status == "not_archived"
    assert dl.resolve(ARCHIVE + "\\..\\other\\masks").status == "not_archived"


def test_an_unarchived_sibling_of_an_archived_folder_is_not_claimed(tables):
    assert dl.resolve("F:\\caax\\training\\eval_masks").status == "not_archived"
    assert dl.resolve("D:\\repro\\v5\\fig3").status == "not_archived"


def test_a_folder_split_across_figure_folders_lists_each_copy(tables):
    location = dl.resolve("F:\\caax")
    assert location.status == "partial"
    assert set(location.vast) >= {
        ARCHIVE + "\\Fig1\\inputs\\caax",
        ARCHIVE + "\\Fig2-4\\inputs\\caax",
        ARCHIVE + "\\Fig1\\models\\caax",
    }


def test_a_file_directly_in_a_partial_folder_is_only_possibly_archived(tables):
    location = dl.resolve("F:\\caax\\notes.txt")
    assert location.status == "in_partial_folder"
    assert location.vast == (ARCHIVE + "\\Fig1\\inputs\\caax\\notes.txt",)


def test_a_raw_file_resolves_to_its_fms_url(tables):
    by_path = dl.resolve("//allen/aics/microscopy/raw.nd2")
    by_name = dl.resolve("//allen/programs/allencell/data/proj0/ab/raw.nd2")
    assert by_path.status == by_name.status == "fms"
    assert by_path.s3.endswith("/raw.nd2") and by_path.s3 == by_name.s3


def test_manifest_text_is_split_into_paths_and_braces_expanded():
    text = (
        "F:\\seg\\{results (all masks, restored), results_raw (raw masks)}\\<stack>.csv; "
        "F:\\Tom20_str; frozen reviews/x"
    )
    assert dl.path_tokens(text) == [
        "F:\\seg\\results\\<stack>.csv",
        "F:\\seg\\results_raw\\<stack>.csv",
        "F:\\Tom20_str",
    ]
    assert dl.path_tokens("F: Nikon1 acquisitions; hashes in audit.json") == []


def test_a_pattern_maps_through_its_literal_folder(tables):
    location = dl.resolve("D:\\repro\\v5\\fig2\\<stack>\\*.tif")
    assert location.status == "archived"
    assert location.vast == (FIG + "\\repro\\v5\\fig2\\<stack>\\*.tif",)


def test_committed_map_rows_keep_the_original_path_under_the_archive():
    """The archive keeps each file's original path minus the drive letter.

    In BFS_paper_2026, or for a file that is not released, at the same relative path in
    BFS_paper_2026_not_released. The folders in RENAMED_OUT_OF_HOME are the exception.
    """
    with dl.PATH_MAP.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert rows, "release/vast_path_map.tsv is empty"
    for row in rows:
        assert row["vast_prefix"].startswith((ARCHIVE + "\\", dl.NOT_RELEASED_ROOT + "\\")), row
        assert row["coverage"] in {"whole_folder", "listed_files"}, row
        if row.get("categories") in ALIAS_CATEGORIES:
            # release/vast_pending.tsv: a byte-identical copy (or the folder a symlink
            # points at) already kept elsewhere in the archive, so not under its own path
            assert row["coverage"] == "whole_folder", row
            continue
        original = row["original_prefix"]
        if original in RENAMED_OUT_OF_HOME:
            assert row["vast_prefix"] == RENAMED_OUT_OF_HOME[original], row
            continue
        if original.startswith("\\\\wsl.localhost\\"):
            tail = original.split("\\derekt\\", 1)[1]
        elif original.startswith("\\\\"):
            tail = original.rsplit("\\", 1)[1]  # a network original keeps its own folder
        else:
            tail = original[3:]
        assert row["vast_prefix"].casefold().endswith(tail.casefold()), row


def test_the_per_file_index_settles_a_file_in_a_partial_folder(tables, tmp_path):
    index = tmp_path / "path_map.tsv"
    index.write_text(
        "vast_path\toriginal_path\tbytes\tfigures\tcategory\n"
        "Fig1\\inputs\\caax\\kept.txt\tF:\\caax\\kept.txt\t1\tFig 1\tinput_local_only\n"
        "Fig2\\inputs\\caax\\kept.txt\tF:\\caax\\kept.txt\t1\tFig 2\tinput_local_only\n",
        encoding="utf-8",
    )
    files = dl.load_archive_index(index)
    kept = dl.resolve("/mnt/f/caax/kept.txt", files)
    assert kept.status == "archived"
    assert kept.vast == (
        ARCHIVE + "\\Fig1\\inputs\\caax\\kept.txt",
        ARCHIVE + "\\Fig2\\inputs\\caax\\kept.txt",
    )
    assert dl.resolve(ARCHIVE + "\\Fig2\\inputs\\caax\\kept.txt", files).status == "archived"
    assert dl.resolve("F:\\caax\\other.txt", files).status == "not_archived"
    assert dl.resolve("D:\\repro\\v5\\fig2\\a.tif", files).status == "archived"
    in_archive = ARCHIVE + "\\Fig1\\inputs\\caax"
    assert dl.resolve(in_archive + "\\kept.txt", files).status == "archived"
    assert dl.resolve(in_archive, files).status == "archived"
    assert dl.resolve(in_archive + "\\missing.txt", files).status == "not_archived"


def test_an_archive_path_in_a_folder_moved_whole_is_archived_without_index_rows(tables, tmp_path):
    # A folder moved to the archive whole is not in the per-file index; its map row
    # (release/vast_pending.tsv) still makes every archive path under it archived.
    index = tmp_path / "path_map.tsv"
    index.write_text("vast_path\toriginal_path\tbytes\tfigures\tcategory\n", encoding="utf-8")
    files = dl.load_archive_index(index)
    assert dl.resolve(FIG + "\\repro\\v5\\fig2\\CTC", files).status == "archived"
    assert dl.resolve(ARCHIVE + "\\Fig1\\inputs\\caax\\other.txt", files).status == "not_archived"


def _archived(relative: str) -> Path:
    path = dl.archive_path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    return path


def test_readable_opens_the_archive_copy_of_a_recorded_workstation_path(tables):
    copy = _archived("Fig2-4/regen_run_outputs/repro/v5/fig2/S01/mask.tif")
    for recorded in ("/mnt/d/repro/v5/fig2/S01/mask.tif", "D:\\repro\\v5\\fig2\\S01\\mask.tif"):
        assert dl.readable(recorded) == copy
    assert (
        dl.readable(ARCHIVE + "\\Fig2-4\\regen_run_outputs\\repro\\v5\\fig2\\S01\\mask.tif") == copy
    )


def test_readable_names_the_archive_path_that_is_missing(tables):
    with pytest.raises(FileNotFoundError) as missing:
        dl.readable("/mnt/d/repro/v5/fig2/S02/mask.tif")
    expected = dl.archive_path("Fig2-4/regen_run_outputs/repro/v5/fig2/S02/mask.tif")
    assert str(expected) in str(missing.value)
    with pytest.raises(FileNotFoundError, match=r"no row of release/vast_path_map\.tsv"):
        dl.readable("/mnt/f/never_archived/a.tif")


def test_readable_uses_the_archive_index_for_a_file_the_map_does_not_settle(tables):
    copy = _archived("Fig1/inputs/caax/sub/kept.txt")
    index = dl.archive_path(dl.ARCHIVE_INDEX)
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(
        "vast_path\toriginal_path\tbytes\tfigures\tcategory\n"
        "Fig1\\inputs\\caax\\sub\\kept.txt\tF:\\caax\\sub\\kept.txt\t1\tFig 1\tinput\n",
        encoding="utf-8",
    )
    assert dl.readable("/mnt/f/caax/sub/kept.txt") == copy
    assert dl.workstation_path(copy) == "/mnt/f/caax/sub/kept.txt"  # recorded as it was
    # a file not yet copied is named where its folder's archived files are
    with pytest.raises(FileNotFoundError) as missing:
        dl.readable("/mnt/f/caax/sub/next.txt")
    assert str(dl.archive_path("Fig1/inputs/caax/sub/next.txt")) in str(missing.value)


def test_readable_leaves_repository_and_scratch_paths_alone(tables, tmp_path):
    inside = dl.repo_root() / "data" / "x.csv"
    assert dl.readable(inside) == inside
    assert dl.readable("data/x.csv") == Path("data/x.csv")
    assert dl.readable(tmp_path / "a.tif") == tmp_path / "a.tif"


def test_workstation_path_records_an_archive_copy_as_its_original(tables, tmp_path):
    copy = dl.archive_path("Fig2-4/regen_run_outputs/repro/v5/fig2/S01/mask.tif")
    assert dl.workstation_path(copy) == "/mnt/d/repro/v5/fig2/S01/mask.tif"
    assert dl.workstation_path(dl.archive_path("Fig2-4/inputs/caax/preprocessed")) == (
        "/mnt/f/caax/preprocessed"
    )
    assert dl.workstation_path(tmp_path / "a.tif") == str(tmp_path / "a.tif")
    assert dl.workstation_path(dl.archive_path("Elsewhere/a.tif")) == str(
        dl.archive_path("Elsewhere/a.tif")
    )


def test_mounted_refuses_a_path_outside_the_archive(tables):
    assert dl.mounted(ARCHIVE + "\\Fig7\\a.csv") == dl.archive_path("Fig7/a.csv")
    with pytest.raises(ValueError):
        dl.mounted("\\\\allen\\aics\\other\\a.csv")


RELEASE = dl.RELEASE_URI
NEW = "https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/raw_nd2/x/raw%20a.nd2"
OLD = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/ab/raw a.nd2"


def _external_with_release(tmp_path, monkeypatch):
    external = tmp_path / "external_sources_release.tsv"
    external.write_text(
        "file\ts3_url\tprevious_urls\tallen_path\twhere\tnamed_in\n"
        f"raw a.nd2\t{NEW}\t{OLD}\t\\\\allen\\aics\\microscopy\\raw a.nd2"
        "\tpublic release S3\tFigure 2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dl, "EXTERNAL_SOURCES", external)
    dl._external.cache_clear()


def test_a_recorded_fms_url_resolves_to_its_release_copy(tables, tmp_path, monkeypatch):
    _external_with_release(tmp_path, monkeypatch)
    for recorded in (OLD, NEW):
        location = dl.resolve(recorded)
        assert (location.status, location.s3) == ("fms", NEW)
        assert dl.release_copy(location) == RELEASE + "raw_nd2/x/raw a.nd2"
    assert dl.resolve("\\\\allen\\aics\\microscopy\\raw a.nd2").s3 == NEW
    # an FMS URL the table does not know keeps its own URL, which is not in the release
    unknown = dl.resolve(
        "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/cd/b.nd2"
    )
    assert unknown.status == "fms" and dl.release_copy(unknown) == ""


def test_release_copy_names_released_archive_paths_only(tables):
    released = dl.resolve(ARCHIVE + "\\Fig7\\inputs\\masks\\a.tif")
    assert dl.release_copy(released) == RELEASE + "Fig7/inputs/masks/a.tif"
    split = dl.Location("x", "partial", (ARCHIVE + "\\Fig1\\a", ARCHIVE + "\\Fig2\\a"))
    assert dl.release_copy(split) == RELEASE + "Fig1/a;" + RELEASE + "Fig2/a"
    for unreleased in (dl.NOT_RELEASED_ROOT + "\\CTC\\a.tif", ARCHIVE + "\\00_index\\path_map.tsv"):
        assert dl.release_copy(dl.Location("x", "archived", (unreleased,))) == ""
    assert dl.release_copy(dl.Location("x", "in_partial_folder", (ARCHIVE + "\\Fig1\\b",))) == ""


def test_a_path_below_the_unreleased_root_is_an_archive_path(tables):
    path = dl.NOT_RELEASED_ROOT + "\\Fig1\\inputs\\caax\\old.tif"
    assert dl.resolve(path) == dl.Location(path, "archived", (path,))
    # with the per-file index, a folder archived whole also holds its unreleased twin
    whole = FIG + "\\repro\\v5\\fig2"
    twin = dl.NOT_RELEASED_ROOT + whole[len(ARCHIVE) :] + "\\S09"
    assert dl.resolve(twin, {}).status == "archived"
    assert dl.resolve(dl.NOT_RELEASED_ROOT + "\\Elsewhere\\x", {}).status == "not_archived"
