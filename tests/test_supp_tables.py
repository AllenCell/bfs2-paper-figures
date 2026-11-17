"""Table S1 must describe each figure's own fine-tuning set; Table S5 ships with S1-S4."""

import pandas as pd

from bfs_figures.workflows.production import build_supp_tables
from bfs_figures.workflows.production.build_supp_tables import table_s1, table_s5


def test_table_s1_describes_each_figures_own_training_set():
    table = table_s1()
    training = table.groupby("figure").training.unique()
    assert [len(training[n]) for n in (2, 3)] == [1, 1]
    nuclei, cells = training[2][0], training[3][0]
    assert "nuclear volumes" in nuclei
    assert "nuclear" not in cells
    assert "cell volumes (all but S04 and S12)" in cells
    assert "BFS cell masks" in cells


def test_table_s5_keeps_the_manuscript_columns_and_evidence_classes():
    table = table_s5()
    assert list(table.columns) == [
        "Capability",
        "What it lets a user do",
        "Evidence in this study",
        "Where",
    ]
    assert len(table) == 24
    assert table["Evidence in this study"].str.match("Benchmarked|Demonstrated|Available").all()
    assert (table != "").all().all()


def test_build_supp_tables_writes_s5_beside_s1_to_s4(tmp_path, monkeypatch):
    monkeypatch.setattr(build_supp_tables, "OUTPUT_DIR", tmp_path)
    build_supp_tables.main()
    assert {p.name for p in tmp_path.glob("table_S*.csv")} == {
        f"table_S{n}.csv" for n in range(1, 6)
    }
    assert pd.read_excel(tmp_path / "supplementary_tables.xlsx", sheet_name=None).keys() >= {"S5"}
    assert "## Table S5. BFS2 capabilities" in (tmp_path / "supplementary_tables.md").read_text()
    written = pd.read_csv(tmp_path / "table_S5.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(written, table_s5())
