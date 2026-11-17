"""Stage lossless source sections for portable Figure 2 rendering from verified TIFFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from render_figure2_orthogonal_preview import digest, load_panel_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/figure2_matched"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = json.loads((args.root / "study.json").read_text())
    metadata = {
        "schema_version": 1,
        "kind": "lossless native sections, not raw-volume replacement",
        "study_sha256": digest(args.root / "study.json"),
        "powers": {},
    }
    for rid in ["F2-H-S24", "F2-L-S21"]:
        record = next(r for r in study["figure2"]["records"] if r["id"] == rid)
        views, info = load_panel_data(args.root, record)
        arrays = {
            f"{source}_{i}_{view}": value
            for source, sections in views.items()
            for i, section in enumerate(sections)
            for view, value in section.items()
        }
        target = args.output / f"{record['power']}_sections.npz"
        np.savez_compressed(target, **arrays)
        with np.load(target, allow_pickle=False) as check:
            assert all(np.array_equal(value, check[key]) for key, value in arrays.items())
        metadata["powers"][record["power"]] = {
            "asset": target.name,
            "asset_sha256": digest(target),
            "bytes": target.stat().st_size,
            "metadata": info,
        }
        print(f"Staged {rid}: {target.stat().st_size:,} lossless bytes", flush=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
