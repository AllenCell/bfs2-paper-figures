"""Reuse CTC scores only after exact result and archived ground-truth hash checks.

Run in the BFS scoring environment (py-ctcmetrics 1.3.3). Tracking continues
independently; this waits for completed run_config receipts and evaluates only
changed output sets. Source runs and ground truth remain read-only.
"""

import argparse
import hashlib
import importlib.metadata
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "package"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if importlib.metadata.version("py-ctcmetrics") != "1.3.3":
        raise ValueError("Score reuse requires the archived scorer version 1.3.3")
    definitions = pd.read_csv(args.package / "datasets.csv", dtype={"seq": str})
    definitions = definitions[definitions.in_38_table.eq(True)]
    prior = pd.concat(
        [
            pd.read_csv(args.previous / f"scores_{part}.csv", dtype={"sequence": str})
            for part in ("training", "dev", "heldout", "tric")
        ]
    ).set_index(["dataset", "sequence"])
    manifest_path = args.package / "data_manifest.sha256"
    manifest = dict(
        (line.split(maxsplit=1)[1].strip(), line.split(maxsplit=1)[0])
        for line in manifest_path.read_text().splitlines()
    )
    out = args.source / "validated_scores"
    out.mkdir(exist_ok=True)
    rows, receipts = [], []
    pending = {(r.dataset, r.seq): r for r in definitions.itertuples()}
    started = time.monotonic()
    while pending:
        progressed = False
        for (dataset, seq), item in list(pending.items()):
            rel = Path("bfs") / dataset / (seq + "_RES")
            new, old = args.source / rel, args.previous / rel
            if not (new / "run_config.json").exists():
                continue
            progressed = True
            files = [*sorted(p.name for p in new.glob("mask*.tif")), "res_track.txt"]
            old_names = [*sorted(p.name for p in old.glob("mask*.tif")), "res_track.txt"]
            same = files == old_names
            with ThreadPoolExecutor(max_workers=4) as pool:
                new_hashes = dict(
                    zip(files, pool.map(digest, [new / f for f in files]), strict=True)
                )
                old_hashes = (
                    dict(zip(files, pool.map(digest, [old / f for f in files]), strict=True))
                    if same
                    else {}
                )
            same = same and new_hashes == old_hashes
            root = Path(item.ctc_root_published)
            gt = root / dataset / (seq + "_GT")
            gt_hashes = {}
            for p in sorted(gt.rglob("*")):
                if p.is_file():
                    key = str(Path(item.split_folder) / p.relative_to(root))
                    actual = digest(p)
                    if key not in manifest or actual != manifest[key]:
                        raise ValueError(f"Ground truth differs from archived manifest: {p}")
                    gt_hashes[str(p.relative_to(root))] = actual
            if same:
                result = prior.loc[(dataset, seq)].to_dict()
                result.update(dataset=dataset, sequence=seq)
                mode = "reused_after_exact_result_and_GT_hash_verification"
            else:
                from ctc_metrics import evaluate_sequence

                result = evaluate_sequence(
                    str(new),
                    str(gt),
                    metrics=[
                        "Valid",
                        "TRA",
                        "DET",
                        "LNK",
                        "CT",
                        "TF",
                        "BC",
                        "CCA",
                        "BIO",
                        "OP_CLB",
                    ],
                    threads=3,
                )
                result.update(method="bfs", dataset=dataset, sequence=seq)
                mode = "freshly_scored_changed_outputs"
            if result["Valid"] != 1:
                raise ValueError(f"Invalid CTC result: {dataset}/{seq}")
            # Pandas normalizes numpy scalars and nonfinite optional metrics.
            pd.DataFrame([result]).to_csv(out / f"{dataset}_{seq}.csv", index=False)
            receipt = dict(
                dataset=dataset,
                sequence=seq,
                mode=mode,
                files=len(files),
                output_hashes=new_hashes,
                previous_output_hashes=old_hashes,
                ground_truth_hashes=gt_hashes,
                manifest_sha256=digest(manifest_path),
            )
            (out / f"{dataset}_{seq}.json").write_text(json.dumps(receipt, indent=2) + "\n")
            rows.append(result)
            receipts.append({k: receipt[k] for k in ("dataset", "sequence", "mode", "files")})
            del pending[(dataset, seq)]
            print(f"{len(rows)}/38 {dataset}/{seq}: {mode}", flush=True)
        if time.monotonic() - started > 21600:
            raise TimeoutError(f"Tracking/scoring incomplete: {list(pending)}")
        if not progressed:
            time.sleep(10)
    table = pd.DataFrame(rows)
    for part in ("training", "dev", "heldout", "tric"):
        datasets = (
            definitions[definitions.split_folder.eq(part)].dataset.unique()
            if part != "tric"
            else ["Fluo-N3DL-TRIC"]
        )
        chosen = table[table.dataset.isin(datasets)]
        if part == "heldout":
            chosen = chosen[~chosen.dataset.eq("Fluo-N3DL-TRIC")]
        chosen.sort_values(["dataset", "sequence"]).to_csv(
            args.source / f"scores_{part}.csv", index=False
        )
    pd.DataFrame(receipts).to_csv(args.source / "score_reuse_audit.csv", index=False)
    print("Validated all 38 sequences", flush=True)


if __name__ == "__main__":
    main()
