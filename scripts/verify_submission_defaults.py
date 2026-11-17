"""Verify standard Figure 2/3 commands reproduce the selected submission pages.

Runs the actual CLI in an isolated source-and-data tree without scripts, review
artwork or acquisition-drive access. PDF bytes must match the independently saved
review pages; numerical cohorts, source bindings and legends are also checked.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from pypdf import PdfReader

from bfs_figures.workflows.testing.check_figure_layout import check_pdf

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "figure_2": "reviews/figure2-reference-options/2026-09-23/figure_2_option_a_pooled_cnr.pdf",
    "figure_3": (
        "reviews/figure3-reference-options/2026-09-23/matched_cpdino/"
        "figure_3_option_a_figure2_layout.pdf"
    ),
    "figure_3_montage": (
        "reviews/figure3-reference-options/2026-09-23/matched_cpdino/"
        "figure_3_all_depths_orthogonal.pdf"
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_record():
    from matplotlib.font_manager import FontProperties, findfont

    from bfs_figures.settings.style import use_crm_style

    family = use_crm_style(strict=True)
    fonts = []
    for weight, style in [
        ("normal", "normal"),
        ("bold", "normal"),
        ("normal", "italic"),
        ("bold", "italic"),
    ]:
        path = Path(findfont(FontProperties(family=family, weight=weight, style=style)))
        fonts.append(
            dict(family=family, weight=weight, style=style, filename=path.name, sha256=digest(path))
        )
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={
            p: version(p)
            for p in [
                "numpy",
                "matplotlib",
                "pandas",
                "scipy",
                "scikit-image",
                "pypdf",
                "pypdfium2",
                "pillow",
            ]
        },
        uv_lock_sha256=digest(ROOT / "uv.lock"),
        fonts=fonts,
    )


def main():
    records = {}
    with tempfile.TemporaryDirectory(prefix="bfs-submission-defaults-") as directory:
        root = Path(directory)
        shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
        # Only rendering tables and native section assets. No F-drive files or review PDFs.
        for number, images, stem in [
            (2, "figure2_matched", "figure_2_nuclei"),
            (3, "figure3_matched_review", "figure_3_cell_by_nuclei_expand"),
        ]:
            tables = Path(f"figure{number}_reference_options_2026-09-23/matched_cpdino")
            (root / "data" / tables).mkdir(parents=True)
            for name in [stem + "_ap.csv", stem + "_depth_and_cnr.csv", "stack_scores.csv"]:
                shutil.copy2(ROOT / "data" / tables / name, root / "data" / tables / name)
            shutil.copytree(ROOT / "data" / images, root / "data" / images)
        code = r"""
import sys
from bfs_figures.cli import main

def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = str(args[0]).replace('\\', '/').lower()
        if path.startswith(('/mnt/f/', 'f:/')):
            raise RuntimeError('Acquisition-drive reads forbidden: ' + path)
sys.addaudithook(audit)
sys.argv = ['bfs-figures', sys.argv[1]]
main()
"""
        for stem, expected in EXPECTED.items():
            command = stem.replace("_", "-")
            subprocess.run(
                [sys.executable, "-c", code, command],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root / "src")},
                check=True,
            )
            candidates = list((root / "results").glob(f"*/{stem}/{stem}.pdf"))
            assert len(candidates) == 1
            output = candidates[0]
            assert digest(output) == digest(ROOT / expected), (command, "review bytes differ")
            record = json.loads(output.with_name("provenance.json").read_text())
            assert record["complete_figure"]
            assert any("matched_cpdino/stack_scores.csv" in p["path"] for p in record["inputs"])
            assert any("metadata.json" in p["path"] for p in record["inputs"])
            assert any(p["path"].endswith(".npz") for p in record["inputs"])
            text = " ".join(p.extract_text() for p in PdfReader(output).pages)
            assert "self-comparison" in text
            assert "High irradiance" in text and "Low irradiance" in text
            failures, warnings = check_pdf(output)
            assert not failures, (command, failures)
            records[stem] = {
                "command": "uv run bfs-figures " + command,
                "selected_review": expected,
                "pdf_sha256": digest(output),
                "byte_identical_to_review": True,
                "inputs": record["inputs"],
                "layout_failures": failures,
                "layout_warnings": warnings,
            }
    record = {
        "all_standard_commands_match_selected_reviews": True,
        "acquisition_drive_reads_forbidden": True,
        "review_scripts_or_artwork_available_to_isolated_build": False,
        "new_inference": False,
        "figures": records,
        "runtime": runtime_record(),
    }
    output = ROOT / "docs/figure2-3-submission-verification.json"
    output.write_text(json.dumps(record, indent=2) + "\n")
    print("PASS: standard Figure 2/3 and montage rebuild exactly from isolated portable inputs.")


if __name__ == "__main__":
    main()
