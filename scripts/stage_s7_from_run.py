"""Stage Supplementary Figure S7 data from a BFS run folder (see ``bfs_figures.library.bfs_run``).

S7 compares BFS tracking with HOCT on 38 public Cell Tracking Challenge sequences. The run
names one ``track`` row per sequence: cohort = CTC dataset, input = sequence (``01``),
project = the BFS project BFS's CTC harness (``scripts/benchmark_ctc_tracking.py``, driven by
``reproducibility/ctc/run_bfs.sh ctc``) tracked it in, ``<dataset>/<seq>_RES_bfs_app``. The
harness exports that project's tracks for the CTC scorer into the sibling ``<seq>_RES``
(``mask*.tif``, ``res_track.txt``, ``bfs_params.json``, ``run_config.json``).

S7 reads the dataset ``bfs_figures.library.visualize.ctc_detail.CURRENT_CTC`` names, now
``ctc_review_2026-11-11_main`` (the run at BFS main 1f79d49aa). This stager stages into that
same dataset and checks a run against the run published there, the validated S7 run, so a
staged run replaces the data the figure reads.

For each sequence this checks the BFS settings, link model, detections, voxel scale and
frame coverage against the validated S7 run (``sequence_validation.csv`` and
``bfs_settings.json``), verifies the CTC ground truth file by file against
``hash_receipts.json.gz``, and scores the result with py-ctcmetrics 1.3.3, the S7 scorer.
The scores replace the BFS columns of the published review table (``paired_scores.csv``;
HOCT columns kept) through ``stage_current_ctc_review.write_review``, so
``changes_vs_previous.csv`` lists what changed against the published S7 run::

    <out>/ctc_review_2026-11-11_main/   paired_scores.csv, metric_summary.csv,
                                        changes_vs_previous.csv, source_audit.json,
                                        sequence_validation.csv, bfs_settings.json,
                                        hash_receipts.json.gz, score_reuse_audit.csv,
                                        validation_receipt.json, source_scores/scores_*.csv

``bfs_settings.json``, ``sequence_validation.csv`` and ``hash_receipts.json.gz`` describe the
staged run, so a published stage is the validated run the next one is checked against: the
ground-truth hashes carry over, ``output_hashes`` are this run's and
``previous_output_hashes`` the validated run's.

Settings are compared the way S7 uses them. S7 links fixed detections, so every tracking
setting (``track_*``, ``voxel_*``) must equal the validated run's; a setting BFS added since
must hold BFS's registry default at the run's commit, which leaves tracking as it was; any
other setting may differ and is listed in ``validation_receipt.json`` and the stage notes.

Not staged, because BFS does not produce them: the CTC ground truth (read from the folders
in ``BFS_FIGURES_CTC_GT``, checked, never copied), the HOCT scores (archived in
``data/ctc_review_2026-10-22/paired_scores.csv`` and carried unchanged in every published
``paired_scores.csv``) and the published hidden-test context
(``data/related_supplements/published_panel_scores.csv``).

Needs py-ctcmetrics, which is not a dependency of this repository::

    BFS_FIGURES_CTC_GT=/ctc/training:/ctc/dev:/ctc/heldout BFS_REPO=<BFS checkout> \\
    uv run --extra images --with py-ctcmetrics==1.3.3 python scripts/stage_from_run.py \\
        <run> --figure supp_figure_7

``BFS_REPO`` (a BFS checkout) is read at the commit the run's
provenance records: for the bundled link model of a ``track_link_model=default`` sequence,
and for the registry defaults of settings the validated run did not have.
Called by ``scripts/stage_from_run.py``; nothing here writes ``data/``.
"""

from __future__ import annotations

import ast
import functools
import gzip
import hashlib
import importlib.metadata
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from stage_current_ctc_review import SCORE_FILES, write_review

from bfs_figures.library import provenance
from bfs_figures.library.bfs_run import BfsRunError, HandoffRow
from bfs_figures.library.data import DATA_DIR
from bfs_figures.library.visualize.ctc_detail import CURRENT_CTC

FIGURES = ["supp_figure_7"]
DATASET = CURRENT_CTC
"""The dataset S7 reads: staged into, and the validated run every check compares against."""
PREVIOUS = DATA_DIR / DATASET / "paired_scores.csv"
"""The published S7 review table: its HOCT columns are kept, its BFS columns replaced."""
REFERENCE = DATA_DIR / DATASET / "sequence_validation.csv"
"""Settings, link model and frame count of each sequence in the validated S7 run."""
SETTINGS = DATA_DIR / DATASET / "bfs_settings.json"
"""The BFS settings of each sequence in the validated S7 run (``settings_sha256`` of
``sequence_validation.csv`` is their hash): ``common`` to every sequence, plus each
sequence's own under ``sequences``. Without the two settings S7 checks separately,
``track_link_model`` and ``track_intensity_image_folder``."""
TRACKING = ("track_", "voxel_")
"""Settings that change how S7's fixed detections are linked."""
REGISTRY = "bfs2/config/_default_params.py"
"""BFS's parameter registry (``DEFAULT_PARAMS``): the value each setting takes by default."""
RECEIPTS = DATA_DIR / DATASET / "hash_receipts.json.gz"
"""Per sequence: the CTC ground-truth hashes, and the previous run's output hashes."""
GT_ENV = "BFS_FIGURES_CTC_GT"
SCORER_VERSION = "1.3.3"
METRICS = ["Valid", "TRA", "DET", "LNK", "CT", "TF", "BC", "CCA", "BIO", "OP_CLB"]
SCORER_THREADS = 3
"""py-ctcmetrics threads per sequence, as S7 was scored."""
DEFAULT_MODEL = "bfs2/tracking/models/tracking_scorer.json"
"""The link model a ``track_link_model=default`` run uses, in the BFS tree of its commit."""
PARTS = {
    "training": (
        "Fluo-C3DH-A549",
        "Fluo-C3DL-MDA231",
        "Fluo-N3DH-CE",
        "Fluo-N3DH-CHO",
        "Fluo-N3DH-SIM+",
    ),
    "dev": ("BF-C2DL-HSC", "Fluo-N2DH-SIM+", "Fluo-N2DL-HeLa", "PhC-C2DH-U373", "PhC-C2DL-PSC"),
    "heldout": (
        "BF-C2DL-MuSC",
        "DIC-C2DH-HeLa",
        "Fluo-C2DL-Huh7",
        "Fluo-C2DL-MSC",
        "Fluo-C3DH-A549-SIM",
        "Fluo-C3DH-H157",
        "Fluo-N2DH-GOWT1",
        "Fluo-N3DL-DRO",
    ),
    "tric": ("Fluo-N3DL-TRIC",),
}
"""The CTC download folder of each dataset: one score table per folder."""
PROTOCOL = {
    "BF-C2DL-HSC": ("st", [0.645, 0.645]),
    "BF-C2DL-MuSC": ("st", [0.645, 0.645]),
    "DIC-C2DH-HeLa": ("st", [0.19, 0.19]),
    "Fluo-C2DL-Huh7": ("tra", [0.65, 0.65]),
    "Fluo-C2DL-MSC/01": ("st", [0.3, 0.3]),
    "Fluo-C2DL-MSC/02": ("st", [0.3977, 0.3977]),
    "Fluo-C3DH-A549": ("st", [1.0, 0.126, 0.126]),
    "Fluo-C3DH-A549-SIM": ("tra", [1.0, 0.126, 0.126]),
    "Fluo-C3DH-H157": ("st", [0.5, 0.126, 0.126]),
    "Fluo-C3DL-MDA231": ("st", [6.0, 1.242, 1.242]),
    "Fluo-N2DH-GOWT1": ("st", [0.24, 0.24]),
    "Fluo-N2DH-SIM+": ("tra", [0.125, 0.125]),
    "Fluo-N2DL-HeLa": ("st", [0.645, 0.645]),
    "Fluo-N3DH-CE": ("st", [1.0, 0.09, 0.09]),
    "Fluo-N3DH-CHO": ("st", [1.0, 0.202, 0.202]),
    "Fluo-N3DH-SIM+": ("tra", [0.2, 0.125, 0.125]),
    "Fluo-N3DL-DRO": ("tra", [2.03, 0.406, 0.406]),
    "Fluo-N3DL-TRIC": ("tra", [1.0, 1.0, 1.0]),
    "PhC-C2DH-U373": ("st", [0.65, 0.65]),
    "PhC-C2DL-PSC": ("st", [1.6, 1.6]),
}
"""The detections BFS links (CTC silver truth or GT markers) and the voxel scale, per
dataset (``<dataset>/<seq>`` where the two sequences differ): the inputs S7 fed the tracker."""


def digest(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sequences() -> list[tuple[str, str]]:
    """The S7 sequences, (dataset, two-digit sequence), from the previous review table."""
    table = pd.read_csv(PREVIOUS, dtype={"sequence": str})
    return [(d, s.zfill(2)) for d, s in zip(table.dataset, table.sequence, strict=True)]


def protocol(dataset: str, seq: str) -> tuple[str, list[float]]:
    return PROTOCOL.get(f"{dataset}/{seq}") or PROTOCOL[dataset]


def part_of(dataset: str) -> str:
    return next(part for part, names in PARTS.items() if dataset in names)


def projects(rows: list[HandoffRow]) -> dict[tuple[str, str], Path]:
    """{(dataset, seq): <seq>_RES_bfs_app} from the run's ``track`` rows for S7 datasets."""
    expected = sequences()
    names = {d for d, _ in expected}
    found: dict[tuple[str, str], Path] = {}
    for r in rows:
        if r.role != "track" or r.cohort not in names:
            continue
        key = (r.cohort, r.input.zfill(2))
        if key in found:
            raise BfsRunError(f"handoff.csv: two track rows for {key[0]} {key[1]}")
        app = r.project.path
        if (app.parent.name, app.name) != (key[0], f"{key[1]}_RES_bfs_app"):
            raise BfsRunError(
                f"handoff.csv: the track row for {key[0]} {key[1]} names {app}, not "
                f"<...>/{key[0]}/{key[1]}_RES_bfs_app"
            )
        found[key] = r.project.path
    missing = [f"{d}/{s}" for d, s in expected if (d, s) not in found]
    extra = [f"{d}/{s}" for d, s in found if (d, s) not in expected]
    if missing or extra:
        raise BfsRunError(
            f"handoff.csv: S7 needs one track row per sequence (cohort=<dataset>, "
            f"input=<seq>); missing {missing or 'none'}, not S7 sequences {extra or 'none'}"
        )
    return {k: found[k] for k in expected}


def ctc_result(app: Path) -> Path:
    """The harness's CTC export beside its BFS project: ``<seq>_RES`` for ``<seq>_RES_bfs_app``."""
    if not app.name.endswith("_RES_bfs_app"):
        raise BfsRunError(f"{app}: expected the CTC harness project <seq>_RES_bfs_app")
    res = app.with_name(app.name.removesuffix("_bfs_app"))
    for name in ("res_track.txt", "bfs_params.json", "run_config.json"):
        if not (res / name).is_file():
            raise BfsRunError(f"{res}: no {name}; the CTC export of {app.name} is incomplete")
    if not any(res.glob("mask*.tif")):
        raise BfsRunError(f"{res}: no mask*.tif")
    return res


def tracking_provenance(app: Path) -> dict:
    """The one successful tracking run BFS recorded in the project."""
    found = sorted((app / "performance_reports/provenance_run").glob("provenance_*.json"))
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in found]
    runs = [r for r in runs if r.get("stage") == "tracking" and r.get("success")]
    if len(runs) != 1:
        raise BfsRunError(
            f"{app}: expected one successful tracking run in performance_reports/"
            f"provenance_run, found {len(runs)}"
        )
    return runs[0]


def bfs_checkouts() -> list[Path]:
    env = os.environ.get(provenance.BFS_CHECKOUT_ENV)
    return [Path(env)] if env else []


def bfs_file(commit: str, path: str, why: str) -> bytes:
    """``path`` in BFS's tree at ``commit``, read with git from a BFS checkout."""
    for tree in bfs_checkouts():
        result = subprocess.run(
            ["git", "-C", str(tree), "show", f"{commit}:{path}"], capture_output=True
        )
        if result.returncode == 0:
            return result.stdout
    raise BfsRunError(
        f"{why} needs {path} at BFS {commit[:9]}; set "
        f"{provenance.BFS_CHECKOUT_ENV} to a BFS checkout that has that commit"
    )


def default_model_sha256(commit: str) -> str:
    """sha256 of the bundled link model at ``commit``."""
    return hashlib.sha256(bfs_file(commit, DEFAULT_MODEL, "track_link_model=default")).hexdigest()


@functools.cache
def registry_defaults(commit: str) -> dict[str, str]:
    """{setting: default value} of BFS's parameter registry at ``commit``."""
    source = bfs_file(commit, REGISTRY, "a setting the validated S7 run did not have")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "DEFAULT_PARAMS" for t in node.targets
        ):
            return {r["Parameter"]: r["Value"] for r in ast.literal_eval(node.value)}
    raise BfsRunError(f"{REGISTRY} at BFS {commit[:9]} has no DEFAULT_PARAMS list")


def settings_sha256(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def load_settings(path: Path, reference: dict) -> dict[tuple[str, str], dict]:
    """{(dataset, seq): settings} of the validated run, each checked against its hash."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key, ref in reference.items():
        settings = stored["common"] | stored["sequences"][f"{key[0]}/{key[1]}"]
        if settings_sha256(settings) != ref["settings_sha256"]:
            raise BfsRunError(
                f"{path}: settings of {key[0]}/{key[1]} do not hash to its settings_sha256 "
                f"in {REFERENCE.name}; the two files describe different runs"
            )
        out[key] = settings
    return out


def compact_settings(settings: dict[tuple[str, str], dict]) -> dict:
    """The bfs_settings.json form: what every sequence shares, then each sequence's own."""
    first = next(iter(settings.values()))
    common = {
        k: v for k, v in first.items() if all(s.get(k, object()) == v for s in settings.values())
    }
    return dict(
        common=dict(sorted(common.items())),
        sequences={
            f"{d}/{s}": {k: v for k, v in sorted(p.items()) if k not in common}
            for (d, s), p in settings.items()
        },
    )


ABSENT = object()
"""A setting one side does not have; unlike ``None``, never equal to a JSON ``null``."""


def compare_settings(key: tuple[str, str], params: dict, validated: dict, commit: str) -> dict:
    """Refuse a run whose tracking differs from S7's; return the differences that are allowed.

    ``ignored``: {setting: (S7 value, run value)} for non-tracking settings, which S7's fixed
    detections never reach. ``added``: settings the validated run did not have, each at
    BFS's registry default at ``commit``.
    """
    refused = [
        f"{k} {validated.get(k, '<absent>')!r} -> {params.get(k, '<absent>')!r}"
        for k in sorted(set(params) | set(validated))
        if k.startswith(TRACKING) and k in validated and params.get(k, ABSENT) != validated[k]
    ]
    added = sorted(set(params) - set(validated))
    if added:
        defaults = registry_defaults(commit)
        refused += [
            f"{k} {params[k]!r} is new since S7 and not BFS's default "
            f"({defaults.get(k, '<not registered>')!r} at {commit[:9]})"
            for k in added
            if defaults.get(k, ABSENT) != params[k]
        ]
    if refused:
        raise BfsRunError(
            f"{key[0]}/{key[1]}: differs from the validated S7 run: {'; '.join(refused)}. "
            "S7 is defined by its tracking settings; a run with other settings is a different "
            "study"
        )
    ignored = {
        k: (validated.get(k, "<absent>"), params.get(k, "<absent>"))
        for k in sorted(set(params) | set(validated))
        if k not in added and params.get(k, ABSENT) != validated.get(k, ABSENT)
    }
    return dict(ignored=ignored, added=added)


def validate(
    key: tuple[str, str], app: Path, res: Path, reference: dict, validated: dict, previous: dict
) -> dict:
    """The sequence_validation.csv row, as scripts/audit_ctc_validation.py computes it."""
    dataset, seq = key
    run = tracking_provenance(app)
    params = json.loads((res / "bfs_params.json").read_text(encoding="utf-8"))
    model = params.pop("track_link_model")
    params.pop("track_intensity_image_folder", None)
    differences = compare_settings(key, params, validated, run["git_commit"])
    if model == "default":
        model_sha256 = default_model_sha256(run["git_commit"])
    elif Path(model).is_file():
        model_sha256 = digest(Path(model))
    else:
        raise BfsRunError(f"{res}: link model {model} (bfs_params.json) is not readable here")
    config = json.loads((res / "run_config.json").read_text(encoding="utf-8"))
    detections, scale = protocol(dataset, seq)
    if (
        config.get("detections") != detections
        or config.get("scale") != scale
        or config.get("bfs_images") is not True
        or set(config.get("bfs_params", {})) - {"track_link_model"}
        or config.get("bfs_params", {}).get("track_link_model", model) != model
    ):
        raise BfsRunError(
            f"{res}/run_config.json: S7 tracks {detections} detections at scale {scale} with "
            f"BFS's images and no other overrides; this run used {config}"
        )
    frames = len(list(res.glob("mask*.tif")))
    row = dict(
        dataset=dataset,
        sequence=seq,
        frames=frames,
        settings_sha256=settings_sha256(params),
        model_sha256=model_sha256,
        config_sha256=digest(res / "run_config.json"),
        lineage_sha256=digest(res / "res_track.txt"),
        lineage_matches_previous=digest(res / "res_track.txt")
        == previous.get("output_hashes", {}).get("res_track.txt"),
    )
    mismatch = [
        f"{k} {row[k]} (S7: {reference[k]})"
        for k in ("frames", "model_sha256")
        if str(row[k]) != str(reference[k])
    ]
    if mismatch:
        raise BfsRunError(
            f"{dataset}/{seq}: differs from the validated S7 run: {'; '.join(mismatch)}. "
            "S7 is defined by its link models and frames; a run with others is a different study"
        )
    return dict(
        row=row,
        commit=run["git_commit"],
        dirty=run.get("git_dirty"),
        run=run,
        settings=params,
        differences=differences,
    )


def settings_differences(checks: dict) -> dict:
    """Allowed setting differences across the sequences, grouped for the receipt."""
    ignored: dict[tuple[str, str, str], int] = {}
    added: set[str] = set()
    for c in checks.values():
        for k, (old, new) in c["differences"]["ignored"].items():
            ignored[(k, old, new)] = ignored.get((k, old, new), 0) + 1
        added.update(c["differences"]["added"])
    return dict(
        ignored=[
            dict(setting=k, validated=old, run=new, sequences=n)
            for (k, old, new), n in sorted(ignored.items())
        ],
        added_at_default=sorted(added),
    )


def ground_truth(key: tuple[str, str], receipt: dict, roots: list[Path], pool) -> Path:
    """``<root>/<dataset>/<seq>_GT``, every file equal to the S7 receipt's hash."""
    dataset, seq = key
    found = [r / dataset / f"{seq}_GT" for r in roots if (r / dataset / f"{seq}_GT").is_dir()]
    if len(found) != 1:
        raise BfsRunError(
            f"CTC ground truth {dataset}/{seq}_GT: found in {len(found)} of the {GT_ENV} "
            f"folders ({os.pathsep.join(map(str, roots))}); expected exactly one"
        )
    gt = found[0]
    files = {p.relative_to(gt.parents[1]).as_posix(): p for p in gt.rglob("*") if p.is_file()}
    expected = receipt["ground_truth_hashes"]
    if set(files) != set(expected):
        raise BfsRunError(
            f"{gt}: {len(set(expected) - set(files))} ground-truth files missing and "
            f"{len(set(files) - set(expected))} extra against the S7 receipt"
        )
    names = sorted(files)
    for name, actual in zip(names, pool.map(digest, [files[n] for n in names]), strict=True):
        if actual != expected[name]:
            raise BfsRunError(f"{files[name]}: differs from the ground truth S7 was scored on")
    return gt


def published_outputs(res: Path) -> dict[str, str]:
    """{file: sha256} of a CTC result, keyed as hash_receipts.json.gz keys output_hashes."""
    names = [*sorted(p.name for p in res.glob("mask*.tif")), "res_track.txt"]
    return {n: digest(res / n) for n in names}


def scorer():
    """py-ctcmetrics' evaluate_sequence, at the version S7 was scored with."""
    try:
        version = importlib.metadata.version("py-ctcmetrics")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != SCORER_VERSION:
        raise BfsRunError(
            f"S7 is scored with py-ctcmetrics {SCORER_VERSION} (found {version}); run "
            f"`uv run --extra images --with py-ctcmetrics=={SCORER_VERSION} python "
            "scripts/stage_from_run.py ...`"
        )
    from ctc_metrics import evaluate_sequence

    return evaluate_sequence


def stage(rows: list[HandoffRow], out: Path, work: Path, workers: int, run_info: dict) -> dict:
    """Write S7's dataset under ``out``; return what STAGE.json records."""
    evaluate = scorer()
    apps = projects(rows)
    roots = [Path(p) for p in os.environ.get(GT_ENV, "").split(os.pathsep) if p]
    if not roots:
        raise BfsRunError(
            f"set {GT_ENV} to the CTC download folders that hold <dataset>/<seq>_GT "
            f"({os.pathsep}-separated); the ground truth is not part of a BFS run"
        )
    reference = (
        pd.read_csv(REFERENCE, dtype=str).set_index(["dataset", "sequence"]).to_dict("index")
    )
    validated = load_settings(SETTINGS, reference)
    with gzip.open(RECEIPTS, "rt", encoding="utf-8") as f:
        receipts = {(r["dataset"], r["sequence"]): r for r in json.load(f)}
    checks, gts = {}, {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for key, app in apps.items():
            res = ctc_result(app)
            checks[key] = validate(key, app, res, reference[key], validated[key], receipts[key])
            gts[key] = ground_truth(key, receipts[key], roots, pool)
            checks[key]["res"] = res
    commits = {c["commit"] for c in checks.values()}
    if len(commits) != 1:
        raise BfsRunError(f"the {len(checks)} sequences were tracked by {len(commits)} BFS commits")
    commit = commits.pop()
    notes = [
        f"{d}/{s}: tracked from a dirty BFS tree" for (d, s), c in checks.items() if c["dirty"]
    ]
    differences = settings_differences(checks)
    for change in differences["ignored"]:
        notes.append(
            f"{change['setting']}: {change['validated']!r} in the validated S7 run, "
            f"{change['run']!r} here, in "
            f"{change['sequences']} sequences; not a tracking setting, so not compared"
        )
    if differences["added_at_default"]:
        notes.append(
            f"{len(differences['added_at_default'])} settings added to BFS since the validated "
            f"S7 run, all at BFS's defaults at {commit[:9]}: "
            + ", ".join(differences["added_at_default"])
        )

    def score(key):
        r = evaluate(
            str(checks[key]["res"]),
            str(gts[key]),
            metrics=METRICS,
            threads=SCORER_THREADS,
        )
        if r["Valid"] != 1:
            raise BfsRunError(f"{key[0]}/{key[1]}: py-ctcmetrics rates the result invalid")
        return {"method": "bfs", **r, "dataset": key[0], "sequence": key[1]}

    with ThreadPoolExecutor(max_workers=max(1, workers // SCORER_THREADS)) as pool:
        results = dict(zip(apps, pool.map(score, apps), strict=True))
    target = out / DATASET
    (target / "source_scores").mkdir(parents=True)
    order = []
    for part, names in PARTS.items():
        keys = sorted(k for k in apps if k[0] in names)
        order += keys
        pd.DataFrame([results[k] for k in keys]).to_csv(
            target / "source_scores" / f"scores_{part}.csv", index=False
        )
    rows_out = [checks[k]["row"] for k in order]
    pd.DataFrame(rows_out).to_csv(target / "sequence_validation.csv", index=False)
    settings = compact_settings({k: checks[k]["settings"] for k in order})
    (target / "bfs_settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    pd.DataFrame(
        [
            dict(
                dataset=d,
                sequence=s,
                mode="freshly_scored",
                files=checks[(d, s)]["row"]["frames"] + 1,
            )
            for d, s in order
        ]
    ).to_csv(target / "score_reuse_audit.csv", index=False)
    outputs = {k: published_outputs(checks[k]["res"]) for k in order}
    identical = sum(outputs[k] == receipts[k]["output_hashes"] for k in order)
    hashes = [
        dict(
            dataset=k[0],
            sequence=k[1],
            files=len(outputs[k]),
            ground_truth_hashes=receipts[k]["ground_truth_hashes"],
            manifest_sha256=receipts[k].get("manifest_sha256"),
            mode="freshly_scored",
            output_hashes=outputs[k],
            previous_output_hashes=receipts[k]["output_hashes"],
        )
        for k in order
    ]
    (target / "hash_receipts.json.gz").write_bytes(
        gzip.compress(json.dumps(hashes, sort_keys=True).encode(), mtime=0)
    )
    notes.append(
        f"{identical} of {len(order)} CTC results byte-identical to the published S7 run "
        "(hash_receipts.json.gz output_hashes)"
    )
    gpu = any(c["run"].get("gpu_available") for c in checks.values())
    receipt = dict(
        score_modes={"freshly_scored": len(order)},
        score_reuse_audit_sha256=digest(target / "score_reuse_audit.csv"),
        py_ctcmetrics_version=SCORER_VERSION,
        bfs_commit=commit,
        completed_sequences=len(order),
        success=True,
        settings_match_previous=all(
            checks[k]["row"]["settings_sha256"] == reference[k]["settings_sha256"] for k in order
        ),
        tracking_settings_match_previous=True,
        settings_differences=differences,
        source=run_info.get("location"),
        previous=f"data/{DATASET}/sequence_validation.csv",
        device="GPU available" if gpu else "CPU",
        segmentation_rerun=False,
        reused=(
            "Existing ST/TRA detections, images and leave-one-dataset-out division models; "
            "archived HOCT scores retained."
        ),
        sequence_validation_sha256=digest(target / "sequence_validation.csv"),
        source_scores={
            p.name: digest(p) for p in sorted((target / "source_scores").glob("scores_*.csv"))
        },
        checks=(
            f"{len(order)} valid py-ctcmetrics evaluations against ground truth verified "
            "against hash_receipts.json.gz; BFS tracking settings (track_*, voxel_*), "
            "link-model hashes and frame coverage equal to the validated S7 run, settings "
            "added since at BFS's defaults, other settings listed in settings_differences; "
            "S7's detections and voxel scale."
        ),
        bfs_run=run_info,
    )
    (target / "validation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    paths = [target / "source_scores" / n for n in SCORE_FILES]
    write_review(
        target,
        paths,
        PREVIOUS,
        commit,
        receipt,
        labels=[
            *(f"data/{DATASET}/source_scores/{n}" for n in SCORE_FILES),
            f"data/{PREVIOUS.parent.name}/{PREVIOUS.name}",
        ],
        expected=len(order),
    )
    for note in notes:
        print(f"note: {note}", flush=True)
    return dict(figures=FIGURES, datasets=[DATASET], notes=notes)
