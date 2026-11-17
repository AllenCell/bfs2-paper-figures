"""Rebuild current Figure 1–4/abstract PDFs from only their recorded repo inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from verify_submission_defaults import runtime_record

from bfs_figures.library.pdf_spec import require_pdf_spec
from bfs_figures.library.provenance import source_commit
from bfs_figures.library.regen_compare import render_pages

ROOT = Path(__file__).resolve().parents[1]
NAMES = [*[f"figure_{i}" for i in range(1, 5)], "graphical_abstract"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(path):
    return render_pages(path)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        nargs="+",
        default=NAMES,
        choices=[*[f"figure_{i}" for i in range(1, 7)], "graphical_abstract"],
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "docs/crm-reproduction-verification.json"
    )
    args = parser.parse_args()
    build = max(p for p in (ROOT / "results").glob("2*") if p.is_dir())
    records = {}
    with tempfile.TemporaryDirectory(prefix="bfs-crm-reproduction-") as directory:
        root = Path(directory)
        shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
        for name in args.figures:
            baseline = build / name / f"{name}.pdf"
            provenance = json.loads(baseline.with_name("provenance.json").read_text())
            for entry in provenance["inputs"]:
                relative = Path(entry["path"])
                assert not relative.is_absolute() and relative.parts[0] == "data", relative
                assert ".." not in relative.parts
                source = ROOT / relative
                assert sha(source).startswith(entry["sha256"]), relative
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        code = r"""
import sys

def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = str(args[0]).replace('\\', '/').lower()
        if path.startswith(('/mnt/f/', 'f:/', '/mnt/d/', 'd:/')):
            raise RuntimeError('Acquisition-drive reads forbidden: ' + path)
sys.addaudithook(audit)
from bfs_figures.cli import main
raise SystemExit(main([sys.argv[1]]))
"""
        for name in args.figures:
            baseline = build / name / f"{name}.pdf"
            subprocess.run(
                [sys.executable, "-c", code, name.replace("_", "-")],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root / "src")},
                check=True,
            )
            paths = list((root / "results").glob(f"*/{name}/{name}.pdf"))
            assert len(paths) == 1
            actual = paths[0]
            pixel_equal = np.array_equal(pixels(baseline), pixels(actual))
            assert pixel_equal, f"{name}: isolated rebuild pixels differ"
            spec = require_pdf_spec(actual, graphical_abstract=name == "graphical_abstract")
            records[name] = {
                "command": "uv run bfs-figures " + name.replace("_", "-"),
                "baseline": str(baseline.relative_to(ROOT)),
                "baseline_sha256": sha(baseline),
                "rebuilt_sha256": sha(actual),
                "byte_identical": sha(actual) == sha(baseline),
                "pixel_identical_at_144_dpi": pixel_equal,
                "artwork_check_errors": spec["errors"],
                "inputs": json.loads(actual.with_name("provenance.json").read_text())["inputs"],
            }
    record = {
        # the sources' commit, not HEAD, so the commit publishing this report can rerun it
        "figure_repo_commit": source_commit(ROOT, full=True),
        "acquisition_drive_reads_forbidden": True,
        "review_artwork_or_scripts_available_to_build": False,
        "new_inference": False,
        "figures": records,
        "runtime": runtime_record(),
        "scope": "Current standard-build pages, not archived pre-CRM review layouts.",
    }
    args.report.write_text(json.dumps(record, indent=2) + "\n")
    print("PASS: isolated builds match current standard-build pixels: " + ", ".join(args.figures))


if __name__ == "__main__":
    main()
