"""Loading committed data, and only through here.

Every figure reads its data with one of these functions. Nothing else in the
package opens a CSV by path, so there is exactly one place where a filename can
be wrong, and the manifests in :mod:`bfs_figures.manifests` describe every file
one of these can reach.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pandas as pd
import yaml

from bfs_figures.library.provenance import record_read
from bfs_figures.settings.panels import repo_root

__all__ = [
    "DATA_DIR",
    "load_abstract_tiles",
    "load_caax",
    "load_cnr_binned",
    "load_cnr_sample",
    "load_h2b",
    "load_manifest",
    "read_csv",
]

DATA_DIR = repo_root() / "data"
MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"


@cache
def load_manifest(name: str) -> dict:
    """Return one manifest by name, with a useful error when it is absent."""
    path = MANIFEST_DIR / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in MANIFEST_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"no manifest {name!r}; have {available}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_csv(relative_path: str, **kwargs) -> pd.DataFrame:
    """Read a CSV under ``data/``, pointing at the workflow that would create it."""
    path = DATA_DIR / relative_path
    if not path.exists():
        raise SystemExit(
            f"{path.relative_to(repo_root())} is missing. Regenerate it with the "
            f"production workflow that writes it, e.g. `bfs-figures reduce-cnr-master`."
        )
    record_read(path)
    return pd.read_csv(path, **kwargs)


def load_cnr_binned(channel: str | None = None) -> pd.DataFrame:
    """Per-(power, stage, depth-bin) CNR summary.

    ``channel`` is ``"C1"`` for the 640 nm H2B nuclei or ``"C0"`` for the 488 nm
    CAAX membrane; omit it to get both.
    """
    frame = read_csv("cnr/cnr_binned.csv")
    return frame if channel is None else frame[frame["channel"] == channel].copy()


def load_cnr_sample(channel: str | None = None) -> pd.DataFrame:
    """Seeded per-object subsample of the same table, for scatter panels."""
    frame = read_csv("cnr/cnr_sample.csv")
    return frame if channel is None else frame[frame["channel"] == channel].copy()


def load_h2b(table: str) -> pd.DataFrame:
    """One of the H2B nuclei fine-tuning tables, by filename stem.

    Staged from the 25-stack evaluation by `bfs-figures stage-finetuning-data`.
    """
    return read_csv(f"h2b/{table}.csv")


def load_caax(table: str) -> pd.DataFrame:
    """One of the CAAX membrane fine-tuning tables, by filename stem."""
    return read_csv(f"caax/{table}.csv")


def load_abstract_tiles() -> tuple[dict, dict]:
    """The graphical abstract's image tiles and the record of where each came from.

    Written by `bfs-figures extract-abstract-tiles`. The archive is checked against
    the hash its metadata recorded, so a tile cannot change without its record.
    """
    import hashlib
    import json

    import numpy as np

    directory = DATA_DIR / "abstract_modalities"
    meta = directory / "metadata.json"
    if not meta.exists():
        raise SystemExit(
            f"{meta.relative_to(repo_root())} is missing. Regenerate it with "
            "`bfs-figures extract-abstract-tiles`."
        )
    record_read(meta)
    saved = json.loads(meta.read_text(encoding="utf-8"))
    path = directory / saved["asset"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != saved["asset_sha256"]:
        raise ValueError(f"{path.name} does not match the hash recorded in {meta.name}")
    record_read(path)
    with np.load(path) as archive:
        tiles = {name: archive[name] for name in archive.files}
    return tiles, saved
