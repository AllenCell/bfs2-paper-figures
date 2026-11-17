"""Build every complete figure and table, check layout, then publish for review."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path


def record_build(root: Path, folder: str, sources: list[Path]) -> None:
    """Write <folder>/BUILD.json: Git-normalized identities of every source and output."""
    directory = root / folder
    outputs = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "BUILD.json")
    receipt = {
        "schema": 1,
        "sources": {},
        "outputs": {},
        "visual_review": "Required; successful execution does not certify page appearance",
    }
    for group, paths in (("sources", sources), ("outputs", outputs)):
        for path in sorted(set(paths)):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                receipt[group][relative] = (
                    subprocess.check_output(
                        ["git", "-C", str(root), "hash-object", f"--path={relative}", str(path)]
                    )
                    .decode()
                    .strip()
                )
    (directory / "BUILD.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    # Redirected Windows consoles otherwise use cp1252, which cannot print figure arrows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from bfs_figures.workflows.production import publish_figures
    from bfs_figures.workflows.testing import check_figure_layout

    started = date.today()
    workflows = [
        *[f"figures.figure_{n}" for n in range(1, 8)],
        *[f"figures.supp_figure_{n}" for n in range(1, 15)],
        "figures.graphical_abstract",
        "figures.figure_3_montage",
        "figures.figure_4_montage",
        "figures.membrane_perimeter_review",
        "production.build_supp_tables",
        "production.build_data_provenance",
    ]
    for workflow in workflows:
        print(f"Building {workflow}", flush=True)
        print(importlib.import_module(f"bfs_figures.workflows.{workflow}").main(), flush=True)
    if date.today() != started:
        raise SystemExit(
            "Build crossed local midnight; rerun so every figure uses one dated folder"
        )
    print(check_figure_layout.main())
    print(publish_figures.main())
    root = publish_figures.repo_root()
    sources = [
        *root.glob("src/**/*"),
        *root.glob("data/**/*"),
        *root.glob("scripts/**/*"),
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    record_build(root, "figures", [p for p in sources if "__pycache__" not in p.parts])
    print("Review the rendered PDFs and warnings before committing.")


if __name__ == "__main__":
    main()
