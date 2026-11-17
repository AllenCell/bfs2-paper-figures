"""Fail before publication when a rebuild is incomplete or fails layout checks."""

import pytest

from bfs_figures.workflows.production import publish_figures
from bfs_figures.workflows.testing import check_figure_layout


def test_partial_build_preserves_published_history(tmp_path, monkeypatch):
    build = tmp_path / "results/2026-09-17"
    build.mkdir(parents=True)
    published = tmp_path / "figures"
    published.mkdir()
    existing = published / "figure_1.pdf"
    existing.write_bytes(b"previous approved figure")
    monkeypatch.setattr(publish_figures, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(publish_figures, "PUBLISHED", published)
    with pytest.raises(SystemExit, match="Incomplete build"):
        publish_figures.main()
    assert existing.read_bytes() == b"previous approved figure"


def test_layout_failure_is_a_command_failure(tmp_path, monkeypatch):
    build = tmp_path / "results/2026-09-17/figure_1"
    build.mkdir(parents=True)
    (build / "figure_1.pdf").touch()
    monkeypatch.setattr(check_figure_layout, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(check_figure_layout, "check_pdf", lambda _: (["overlapping labels"], []))
    with pytest.raises(SystemExit, match="overlapping labels"):
        check_figure_layout.main()


def test_abstract_records_only_its_inputs_and_both_outputs(tmp_path, monkeypatch):
    import json

    from bfs_figures.library.provenance import record_read
    from bfs_figures.settings import panels
    from bfs_figures.workflows.figures import graphical_abstract

    unrelated = tmp_path / "previous-workflow.csv"
    unrelated.write_text("do not attribute this file to the abstract")
    record_read(unrelated)
    monkeypatch.setattr(panels, "get_output_path", lambda _: tmp_path)
    graphical_abstract.main()
    record = json.loads((tmp_path / "provenance.json").read_text())
    assert len(record["inputs"]) == 2
    assert all(i["path"] != str(unrelated) for i in record["inputs"])
    assert set(record["outputs"]) == {".pdf", ".tif", ".png"}


def test_abstract_pdf_rebuilds_byte_identical(tmp_path, monkeypatch):
    """With no creation timestamp, an unchanged abstract rebuilds to the same bytes."""
    from bfs_figures.settings import panels
    from bfs_figures.workflows.figures import graphical_abstract

    builds = []
    for name in ("first", "second"):
        out = tmp_path / name
        out.mkdir()
        monkeypatch.setattr(panels, "get_output_path", lambda _, out=out: out)
        graphical_abstract.main()
        builds.append((out / "graphical_abstract.pdf").read_bytes())
    assert b"/CreationDate" not in builds[0]
    assert builds[0] == builds[1]


@pytest.mark.parametrize("changed", ["missing", "different"])
def test_declared_output_must_match_provenance(tmp_path, changed):
    import hashlib
    import json

    build = tmp_path / "figure_1"
    build.mkdir()
    output = build / "figure_1.svg"
    output.write_bytes(b"original")
    (build / "provenance.json").write_text(
        json.dumps(
            {
                "outputs": {
                    ".svg": {
                        "name": output.name,
                        "sha256": hashlib.sha256(b"original").hexdigest()[:16],
                    }
                }
            }
        )
    )
    publish_figures._validate_outputs(tmp_path)
    if changed == "missing":
        output.unlink()
    else:
        output.write_bytes(b"changed after provenance")
    with pytest.raises(ValueError, match="Missing or changed output"):
        publish_figures._validate_outputs(tmp_path)


def test_existing_history_checkout_removed_even_when_outputs_unchanged(tmp_path, monkeypatch):
    import json

    published = tmp_path / "figures"
    history = published / "provenance/figure_1.json"
    history.parent.mkdir(parents=True)
    record = {
        "figure": "figure_1",
        "figure_repo": {"dirty": False},
        "bfs": {
            "checkout": "C:/private/BFS",
            "version": "2.0",
            "ref": "origin/main",
            "commit": "abc123",
        },
        "outputs": {".pdf": {"sha256": "same"}},
        "inputs": [],
    }
    history.write_text(json.dumps({"figure": "figure_1", "versions": [{**record, "version": 1}]}))
    build = tmp_path / "build/figure_1"
    build.mkdir(parents=True)
    (build / "provenance.json").write_text(json.dumps(record))
    monkeypatch.setattr(publish_figures, "PUBLISHED", published)
    monkeypatch.setattr(publish_figures, "_write_provenance_summary", lambda _: None)
    assert publish_figures._append_provenance(build.parent) == {"figure_1": 1}
    versions = json.loads(history.read_text())["versions"]
    assert len(versions) == 1
    assert versions[0]["bfs"] == {"version": "2.0", "ref": "origin/main", "commit": "abc123"}
    assert versions[0]["outputs"] == record["outputs"]


def test_partial_panel_output_cannot_replace_complete_figure(tmp_path):
    import json

    build = tmp_path / "figure_2"
    build.mkdir()
    (build / "provenance.json").write_text(json.dumps({"complete_figure": False, "outputs": {}}))
    with pytest.raises(ValueError, match="Partial-panel"):
        publish_figures._validate_outputs(tmp_path)


def test_single_figure_publication_preserves_reviews_and_other_figures(tmp_path, monkeypatch):
    import json

    from bfs_figures.library.provenance import _sha256

    build = tmp_path / "results/2026-09-22/figure_2"
    build.mkdir(parents=True)
    output = build / "figure_2.pdf"
    import matplotlib.pyplot as plt

    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    fig = plt.figure(figsize=(174 / 25.4, 80 / 25.4))
    fig.text(0.4, 0.5, "New figure", fontsize=7)
    fig.savefig(output)
    plt.close(fig)
    expected = output.read_bytes()
    (build / "provenance.json").write_text(
        json.dumps(
            {
                "complete_figure": True,
                "outputs": {".pdf": {"name": output.name, "sha256": _sha256(output)}},
            }
        )
    )
    published = tmp_path / "figures"
    review = published / "approved-review/figure_2.pdf"
    review.parent.mkdir(parents=True)
    review.write_bytes(b"approved review")
    other = published / "figure_3.pdf"
    other.write_bytes(b"other figure")
    monkeypatch.setattr(publish_figures, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(publish_figures, "PUBLISHED", published)
    monkeypatch.setattr(
        publish_figures, "_render_preview", lambda source, target: target.write_bytes(b"png")
    )
    monkeypatch.setattr(publish_figures, "_write_legends", lambda _: None)
    monkeypatch.setattr(publish_figures, "_append_provenance", lambda *args: {"figure_2": 2})
    publish_figures.main(["figure-2"])
    assert (published / "figure_2.pdf").read_bytes() == expected
    assert (published / "preview/figure_2.png").read_bytes() == b"png"
    assert other.read_bytes() == b"other figure"
    assert review.read_bytes() == b"approved review"


def test_layout_checks_assembled_figure_not_shared_caption(tmp_path, monkeypatch):
    build = tmp_path / "results/2026-09-22/figure_2"
    build.mkdir(parents=True)
    (build / "figure_2.pdf").touch()
    (build / "shared_caption.pdf").touch()
    checked = []
    monkeypatch.setattr(check_figure_layout, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        check_figure_layout, "check_pdf", lambda path: (checked.append(path) or [], [])
    )
    assert "1 figures checked" in check_figure_layout.main()
    assert [p.name for p in checked] == ["figure_2.pdf"]


def test_caption_without_legend_heading_is_rejected(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        publish_figures,
        "discover_workflows",
        lambda: {
            "figure-4": SimpleNamespace(
                docstring="Figure 4. Ablation\n\nParagraph without a caption heading."
            )
        },
    )
    with pytest.raises(ValueError, match="Missing or malformed legend"):
        publish_figures._validate_legends({"figure_4"})


def test_current_main_figure_legends_extract_completely():
    from bfs_figures.workflows.figures import figure_1, figure_2, figure_3, figure_4

    for module in [figure_1, figure_2, figure_3, figure_4]:
        title, _, legend = publish_figures._split_docstring(module.__doc__)
        assert "\n" not in title
        assert len(legend) > 500
    _, _, legend = publish_figures._split_docstring(figure_4.__doc__)
    assert "25 paired scenes" in legend
    assert "**(G, H)**" in legend
    # The legend now matches the manuscript, which ends on the supplement pointer.
    assert legend.rstrip().endswith("See also Figure S6.")
    assert "**(F)**" in legend
