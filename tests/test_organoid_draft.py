"""Figure 6 cannot silently accept changed evidence, a non-journal page or a waived check."""

import hashlib
import json

import pytest

from bfs_figures.library import organoid_draft
from bfs_figures.workflows.production import publish_figures


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    folder = tmp_path / "data/liberali_organoid_draft"
    folder.mkdir(parents=True)
    files = {}
    for name in ("figure_6.pdf", "figure_6.svg", "source_code_versions.csv"):
        (folder / name).write_bytes(b"approved")
        files[name] = hashlib.sha256(b"approved").hexdigest()
    (folder / "receipt.json").write_text(
        json.dumps({"figure": "figure_6", "status": "final", "files": files})
    )
    monkeypatch.setattr(organoid_draft, "repo_root", lambda: tmp_path)
    return folder


def test_snapshot_checks_all_evidence(frozen):
    assert organoid_draft.snapshot()[0] == frozen
    (frozen / "source_code_versions.csv").write_bytes(b"new data")
    with pytest.raises(ValueError, match="Changed draft input"):
        organoid_draft.snapshot()


@pytest.mark.parametrize(
    ("spec_errors", "layout_failures", "ready"),
    [
        ([], [], True),
        (["Smallest text 6.00 pt is below 7 pt"], [], False),
        ([], ["overlap"], False),
    ],
)
def test_status_is_computed_from_the_checks(
    frozen, tmp_path, monkeypatch, spec_errors, layout_failures, ready
):
    from bfs_figures.library import pdf_spec
    from bfs_figures.workflows.testing import check_figure_layout

    monkeypatch.setattr(pdf_spec, "check_pdf_spec", lambda _: {"errors": list(spec_errors)})
    monkeypatch.setattr(check_figure_layout, "check_pdf", lambda _: (list(layout_failures), []))
    report = organoid_draft.status_report(tmp_path / "figure_6.pdf")
    assert report["submission_ready"] is ready
    assert report["status"] == "final"
    assert report["pdf_spec"]["file"] == "figure_6.pdf"
    assert report["layout_failures"] == layout_failures


def test_status_record_is_for_figure_6_only(frozen, tmp_path):
    with pytest.raises(ValueError, match="Figure 6 only"):
        organoid_draft.status_report(tmp_path / "figure_5.pdf")


def test_submission_publishing_still_requires_spec(tmp_path, monkeypatch):
    from bfs_figures.library import pdf_spec

    folder = tmp_path / "figure_6"
    folder.mkdir()
    (folder / "figure_6.pdf").touch()
    (folder / "provenance.json").write_text("{}")
    monkeypatch.setattr(publish_figures, "_newest_build", lambda: tmp_path)
    monkeypatch.setattr(publish_figures, "_validate_outputs", lambda *_: None)
    monkeypatch.setattr(publish_figures, "_validate_legends", lambda *_: None)

    def reject(*args, **kwargs):
        raise ValueError("submission artwork rejected")

    monkeypatch.setattr(pdf_spec, "require_pdf_spec", reject)
    with pytest.raises(ValueError, match="submission artwork rejected"):
        publish_figures.main(["figure-6"])
    assert not (folder / publish_figures.FIGURE_6_STATUS).exists()


@pytest.mark.parametrize("argument", ["with-drafts", "figure-6-draft"])
def test_no_draft_route_remains(argument, tmp_path, monkeypatch):
    """Figure 6 once bypassed the submission checks through these arguments."""
    from bfs_figures.workflows.testing import check_figure_layout, check_figure_spec

    # A clean checkout has no build folder; the argument must be rejected by name,
    # not because there is nothing to publish.
    monkeypatch.setattr(publish_figures, "_newest_build", lambda: tmp_path)

    with pytest.raises(ValueError):
        check_figure_layout.main([argument])
    with pytest.raises(ValueError):
        check_figure_spec.main([argument])
    with pytest.raises(SystemExit, match="Unknown figure"):
        publish_figures.main([argument])


def test_layout_check_fails_on_figure_6_like_any_other(tmp_path, monkeypatch):
    from bfs_figures.workflows.testing import check_figure_layout

    build = tmp_path / "results/2026-10-21"
    for name in ("figure_5", "figure_6"):
        (build / name).mkdir(parents=True)
        (build / name / f"{name}.pdf").touch()
    monkeypatch.setattr(check_figure_layout, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        check_figure_layout,
        "check_pdf",
        lambda pdf: (["bad layout"] if pdf.stem == "figure_6" else [], []),
    )
    with pytest.raises(SystemExit, match="FAIL figure_6"):
        check_figure_layout.main()
