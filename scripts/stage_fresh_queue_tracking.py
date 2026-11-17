"""Freeze the 2026-10-22 to 10-24 tracking queue receipts (BFS2 jobs 2 to 6).

Reads only. Copies the small receipts (summaries, runtime and guard records, tile
geometry, per-point receipts and CTC scores) into ``data/tracking_fresh_2026-10-24``
with a SHA-256 audit of every source, and writes tidy tables:

- ``points.csv``: masks-only out-of-core runs (1 Tvox per frame, its single-tile
  reference, the zoom-4 ladder point) and the tiled real-mask TRIF runs with
  ``track_ooc`` off and on, in the column layout of ``tracking_ooc_2026-10-22``.
- ``ladder.csv`` and ``fits.csv``: the 50,000 to 1,000,000 objects-per-frame GPU
  ladder with exact CTC scores, copied from the queue's own analysis.
- ``identity_gate.csv``: the ten in-RAM versus out-of-core identity sets.

Mask volumes and tracked outputs are not copied; they are reproducible from the
generators named in ``JOBS.md`` and the recorded commits.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from bfs_figures.library.data_locations import archive_path, workstation_path

QUEUE = archive_path("CTC_Tracking_Data/BFS_tracking_figure/fresh_2026-10-22")
JOBS_MD = archive_path("CTC_Tracking_Data/BFS_tracking_figure/work/fresh_queue/JOBS.md")
DEST = Path(__file__).resolve().parents[1] / "data/tracking_fresh_2026-10-24"
SOURCES: list[dict] = []
"""Every file read, in order, for source_audit.json; ``main`` resets it."""


def copy(source: Path, target: Path) -> Path:
    raw = source.read_bytes()
    SOURCES.append({"path": workstation_path(source), "sha256": hashlib.sha256(raw).hexdigest()})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return target


def copy_json(source: Path, target: Path) -> dict:
    return json.loads(copy(source, target).read_text())


def job4(queue: Path, dest: Path) -> list[dict]:
    src, dst = queue / "job4", dest / "job4"
    copy(src / "summary.md", dst / "summary.md")
    for name in ("gen_tvox.log", "gen_tvox.guard.json", "gen_ref.log", "gen_ref.guard.json"):
        copy(src / name, dst / name)
    big = copy_json(src / "tvox/tiles.json", dst / "tvox_tiles.json")
    ref = copy_json(src / "ref/tiles.json", dst / "ref_tiles.json")
    copy(
        src / "runs/tvox_ooc/app/tracked/ctc_S0/frame_statistics.csv",
        dst / "tvox_ooc_frame_statistics.csv",
    )
    rows = []
    for arm, tiles in (("tvox_ooc", big), ("tvox_ref_ooc", ref)):
        run = copy_json(src / f"runs/{arm}/runtime.json", dst / f"{arm}_runtime.json")
        guard = copy_json(src / f"runs/{arm}.guard.json", dst / f"{arm}.guard.json")
        assert guard["status"] == "ok" and run["frames"] == len(tiles["frames"])
        counts = [f["objects_big"] for f in tiles["frames"]]
        gvox = tiles["frames"][0]["gvox_big"]
        assert all(abs(f["gvox_big"] - gvox) < 1e-9 for f in tiles["frames"])
        rows.append(
            dict(
                job=4,
                arm=arm,
                series="capacity",
                input="synthetic nuclei tile_r6, zoom 3, tiled "
                + "x".join(str(t) for t in tiles["tiles"]),
                backend="OOC",
                device="GPU 0 linking, CPU slab scan",
                slab_budget_gib=int(run["extra"]["track_ooc_ram_gb"]),
                frames=run["frames"],
                gvox_frame=gvox,
                objects_min=min(counts),
                objects_max=max(counts),
                wall_s=run["track_s"],
                export_s=run["ctc_s"],
                rss_gib=run["peak_rss_gb"],
                tree_rss_gib=guard["peak_tree_rss_gb"],
                gpu_peak_mib=guard["gpu_peak_mib"],
                gpu_idle_mib=guard["gpu_idle_mib"],
                tracks=run["tracks"],
                tracks_per_tile=run["per_tile"]["tracks"],
                parent_links_per_tile=run["per_tile"]["parent_links"],
                per_tile_matches_reference=run["per_tile"]
                == {"tracks": 308.0, "parent_links": 8.0},
                bytes_identical_off_vs_on="",
                code_sha="dff9f7f9ded6183f02f6c3d8090ee814405fd572",
                completed_at=guard["ended"],
            )
        )
    return rows


def job3(queue: Path, dest: Path) -> list[dict]:
    src, dst = queue / "job3", dest / "job3"
    copy(src / "summary.md", dst / "summary.md")
    for point in ("t32", "t64"):
        copy(src / f"gen_{point}.guard.json", dst / f"gen_{point}.guard.json")
    text = (src / "summary.md").read_text()
    identical = {
        m.group(1): m.group(2)
        for m in re.finditer(
            r"^(t\d+) off vs on \(bytes_same.sh\): (bytes: \d+/\d+ identical)", text, re.M
        )
    }
    geometry = {  # Gvox per frame from JOBS.md: TRIF 02 frames tiled 2x4x4 and 4x4x4
        "x1n10": (1.8, "TRIF 02 real masks, 1 tile"),
        "x1n6": (1.8, "TRIF 02 real masks, 1 tile"),
        "t32": (56.8, "TRIF 02 real masks, tiled 2x4x4"),
        "t64": (113.6, "TRIF 02 real masks, tiled 4x4x4"),
    }
    rows = []
    for m in re.finditer(
        r"^\| (x1|t32|t64) \| ([\d.]+) \| (\d+) \| (off|on) \| ok \| ([\d.]+) \| ([\d.]+) \| "
        r"([\d.]+) / ([\d.]+) \| ([\d.]+) \(([\d.]+)\) \| ([\d.]+) \| (\d+) \| (\d+) \| "
        r"(yes|no) \|",
        text,
        re.M,
    ):
        point, gvox, frames, arm_state = m.group(1), float(m.group(2)), int(m.group(3)), m.group(4)
        name = (
            f"trif_{point}n{frames}_{arm_state}" if point == "x1" else f"trif_{point}_{arm_state}"
        )
        run = copy_json(src / f"runs/{name}/runtime.json", dst / f"{name}_runtime.json")
        guard = copy_json(src / f"runs/{name}.guard.json", dst / f"{name}.guard.json")
        assert guard["status"] == "ok" and run["n"] == frames
        assert abs(run["run_bfs_s"] - float(m.group(6))) < 0.01
        key = point if point != "x1" else f"x1n{frames}"
        rows.append(
            dict(
                job=3,
                arm=name,
                series="trif_real",
                input=geometry[key][1],
                backend="OOC" if arm_state == "on" else "In RAM",
                device="GPU 0",
                slab_budget_gib=8 if arm_state == "on" else "",
                frames=frames,
                gvox_frame=gvox,
                objects_min="",
                objects_max="",
                wall_s=run["run_bfs_s"],
                export_s="",
                rss_gib=run["peak_rss_gb"],
                tree_rss_gib=guard["peak_tree_rss_gb"],
                gpu_peak_mib=guard["gpu_peak_mib"],
                gpu_idle_mib=guard["gpu_idle_mib"],
                tracks="",
                tracks_per_tile=int(m.group(12)),
                parent_links_per_tile=int(m.group(13)),
                per_tile_matches_reference=m.group(14) == "yes",
                bytes_identical_off_vs_on=identical.get(point, ""),
                code_sha="dff9f7f9ded6183f02f6c3d8090ee814405fd572",
                completed_at=guard["ended"],
            )
        )
    assert len(rows) == 8, rows
    return rows


def job6(queue: Path, dest: Path) -> list[dict]:
    src, dst = queue / "job6", dest / "job6"
    copy(src / "summary.md", dst / "summary.md")
    identical = copy(src / "bytes_ram_vs_ooc.txt", dst / "bytes_ram_vs_ooc.txt").read_text().strip()
    rows = []
    for arm in ("zoom4_ram", "zoom4_ooc"):
        run = copy_json(src / f"{arm}/runtime.json", dst / f"{arm}_runtime.json")
        guard = copy_json(src / f"{arm}.guard.json", dst / f"{arm}.guard.json")
        assert guard["status"] == "ok"
        rows.append(
            dict(
                job=6,
                arm=arm,
                series="fixed_objects",
                input="synthetic nuclei tile, zoom 4 (ladder z4)",
                backend="OOC" if arm.endswith("ooc") else "In RAM",
                device="CPU, 4 threads",
                slab_budget_gib=int(run.get("extra", {}).get("track_ooc_ram_gb") or 0) or "",
                frames=run["frames"],
                gvox_frame=5.752782848,
                objects_min=2400,
                objects_max=2464,
                wall_s=run["track_s"],
                export_s=run["ctc_s"],
                rss_gib=run["peak_rss_gb"],
                tree_rss_gib=guard["peak_tree_rss_gb"],
                gpu_peak_mib=guard["gpu_peak_mib"],
                gpu_idle_mib=guard["gpu_idle_mib"],
                tracks=run["tracks"],
                tracks_per_tile=run["per_tile"]["tracks"],
                parent_links_per_tile=run["per_tile"]["parent_links"],
                per_tile_matches_reference=run["per_tile"]
                == {"tracks": 316.0, "parent_links": 16.0},
                bytes_identical_off_vs_on=identical.split("bytes: ")[-1]
                if "bytes" in identical
                else identical,
                code_sha="2f8bea617d60d9cad425818932c9198cdb52d9f1",
                completed_at=guard["ended"],
            )
        )
    return rows


def job5(queue: Path, dest: Path) -> None:
    src, dst = queue / "job5", dest / "job5"
    for name in (
        "summary.md",
        "ladder.csv",
        "fits.csv",
        "scaling_objects.png",
        "scaling_objects.pdf",
    ):
        copy(src / name, dst / name)
    shutil.copy2(dst / "ladder.csv", dest / "ladder.csv")
    shutil.copy2(dst / "fits.csv", dest / "fits.csv")
    ladder = pd.read_csv(src / "ladder.csv")
    for arm in ladder.arm:
        run = src / "runs" / arm
        point = copy_json(run / "point.json", dst / arm / "point.json")
        assert point["code_sha"].startswith("2f8bea617")
        for name in ("scores.json", "gate.json", "pool.json"):
            if (run / name).exists():
                copy(run / name, dst / arm / name)
    for dataset in sorted(d.name for d in (src / "CTC").iterdir() if (d / "synth.json").is_file()):
        copy(src / f"CTC/{dataset}/synth.json", dst / f"synth_{dataset}.json")


def job2(queue: Path, dest: Path) -> None:
    src, dst = queue / "job2", dest / "job2"
    text = copy(src / "summary.md", dst / "summary.md").read_text()
    copy(src / "gpu_tests.out", dst / "gpu_tests.out")
    rows = []
    pattern = (
        r"^\| (\w+) \| (\w+) \| base (\d+) s, peak RSS ([\d.]+) GB, GPU peak ([\d.]+) GB \| "
        r"ooc (\d+) s, peak RSS ([\d.]+) GB, GPU peak ([\d.]+) GB \| (.*?) \| "
        r"bytes: (\d+)/(\d+) identical \|"
    )
    for m in re.finditer(pattern, text, re.M):
        rows.append(
            dict(
                set=m.group(1),
                verdict=m.group(2),
                in_ram_wall_s=int(m.group(3)),
                in_ram_rss_gib=float(m.group(4)),
                in_ram_gpu_peak_gib=float(m.group(5)),
                ooc_wall_s=int(m.group(6)),
                ooc_rss_gib=float(m.group(7)),
                ooc_gpu_peak_gib=float(m.group(8)),
                files_identical=int(m.group(10)),
                files_compared=int(m.group(11)),
                code_sha="2f8bea617d60d9cad425818932c9198cdb52d9f1",
            )
        )
    assert len(rows) == 10, len(rows)
    assert all(r["verdict"] == "IDENTICAL" for r in rows)
    pd.DataFrame(rows).to_csv(dest / "identity_gate.csv", index=False)


def main(queue: Path = QUEUE, jobs_md: Path = JOBS_MD, dest: Path = DEST) -> pd.DataFrame:
    """Write ``dest`` from the queue folder (job2 to job6) and its JOBS.md."""
    SOURCES.clear()
    dest.mkdir(parents=True, exist_ok=True)
    copy(jobs_md, dest / "JOBS.md")
    rows = job4(queue, dest) + job3(queue, dest) + job6(queue, dest)
    job5(queue, dest)
    job2(queue, dest)
    points = pd.DataFrame(rows)
    points.to_csv(dest / "points.csv", index=False)
    (dest / "source_audit.json").write_text(
        json.dumps(
            dict(
                sources=SOURCES,
                queue=workstation_path(queue),
                protocol=(
                    "Jobs 2, 5 and 6 ran BFS2 main 2f8bea617 (fix: tracked-mask lineage "
                    "consistency, #842); jobs 3 and 4 ran dff9f7f9d (PR #847, BigTIFF label "
                    "masks past 4 GiB), after a first attempt on 2f8bea617 failed while "
                    "saving masks. All GPU runs used GPU 0 by UUID in the bfs2-trt11 "
                    "environment under the queue's idle gate and host-memory guard "
                    "(150 GiB tree RSS, 30 GiB MemAvailable floor)."
                ),
                memory=(
                    "rss_gib is ooc_run.py's or prof_run.py's own peak (ru_maxrss, GiB); "
                    "tree_rss_gib is guard.py's whole-process-tree peak sampled at 0.2 s. "
                    "gpu_peak_mib is whole-device memory.used from nvidia-smi at 200 ms. "
                    "Job 5 memory columns follow runpoint's definitions (peak_ram_gb, "
                    "gpu_device_gb, gpu_alloc_gb under the 90% allocator cap)."
                ),
                timing=(
                    "Job 4 and 6 wall_s exclude the separately timed CTC export (export_s). "
                    "Job 3 wall_s is run_bfs seconds, which include app tracking and the CTC "
                    "export. Job 5 wall_s is the harness wall time over 10 frames."
                ),
                exclusions=(
                    "Job 5 superseded attempts (contaminated or misclassified) are listed in "
                    "summary.md and excluded from ladder.csv fits; hoct_syn50k_nocap is a "
                    "validation run outside the protocol. Job 4 attempt 1 (2f8bea617) "
                    "failed on mask saving and is not represented."
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    return points


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    print(main(dest=parser.parse_args().out).to_string(index=False))
