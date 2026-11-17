"""Checksum verification of the frozen organoid tables Figure 6 is drawn from.

The dataset folder and this module keep "draft" in their names for continuity with the
release manifests; the snapshot's receipt has recorded ``"status": "final"`` since v23.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bfs_figures.settings.panels import repo_root


def snapshot() -> tuple[Path, dict]:
    """Reject missing or changed evidence before drawing or publishing Figure 6."""
    directory = repo_root() / "data/liberali_organoid_draft"
    receipt = json.loads((directory / "receipt.json").read_text())
    if receipt.get("figure") != "figure_6" or receipt.get("status") != "final":
        raise ValueError("Not the final Figure 6 snapshot")
    if not {"figure_6.pdf", "figure_6.svg", "source_code_versions.csv"} <= receipt["files"].keys():
        raise ValueError("Incomplete draft receipt")
    for name, digest in receipt["files"].items():
        path = directory / name
        if Path(name).name != name or not path.is_file():
            raise ValueError(f"Missing or invalid draft input: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed draft input: {name}")
    return directory, receipt


def status_report(path: Path) -> dict:
    """The submission checks a built Figure 6 was put through, and whether it passed them.

    ``submission_ready`` is computed from the page that was drawn, never asserted: it is
    true only when the CRM export check and the layout check both return no failures.
    """
    from bfs_figures.library.pdf_spec import check_pdf_spec
    from bfs_figures.workflows.testing.check_figure_layout import check_pdf

    _, receipt = snapshot()
    if path.name != "figure_6.pdf":
        raise ValueError("The status record is kept for Figure 6 only")
    failures, graphics = check_pdf(path)
    spec = check_pdf_spec(path)
    spec["file"] = path.name
    return {
        "figure": "figure_6",
        "status": receipt["status"],
        "source_revision": receipt.get("source_revision"),
        "submission_ready": not spec["errors"] and not failures,
        "pending": receipt.get("pending", []),
        "pdf_spec": spec,
        "layout_failures": failures,
        "layout_graphics_notes": graphics,
    }
