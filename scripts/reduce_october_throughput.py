"""Reduce the archived October 22 timings; no inference is run."""

from __future__ import annotations

import csv
import io
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/performance/october_2026"


STEPS = ("run1", "run2", "den_P_cold", "den_P_warm", "den_Q", "den_R", "den_R2")
"""The benchmark steps (``results/<step>/results.csv``) the table reduces."""


def read(path: Path) -> list[dict[str, str]]:
    # Preserve the original receipts, including their escaped CRLF separators.
    text = path.read_text().replace("\\r\\n", "\n")
    return list(csv.DictReader(io.StringIO(text)))


def throughput_rows(
    steps: dict[str, list[dict[str, str]]], counts: dict[tuple[str, str], int]
) -> list[dict]:
    """The table from each step's results.csv rows and the saved-mask label counts.

    ``counts`` maps (variant, ``nuclei`` or ``cell``) to the distinct nonzero labels of
    that variant's saved mask.
    """
    runs = steps["run1"] + steps["run2"]
    baseline = statistics.mean(
        float(r["nuclei_inference_s"]) + float(r["cyto_inference_s"])
        for r in runs
        if r["variant"] == "A_cp_default"
    )
    rows = []
    for variant in dict.fromkeys(r["variant"] for r in runs):
        group = [r for r in runs if r["variant"] == variant]
        code = variant[0]
        times = [float(r["nuclei_inference_s"]) + float(r["cyto_inference_s"]) for r in group]
        walls = [float(r["wall_s"]) for r in group]
        assert all(r["succeeded"] == "True" and r["returncode"] == "0" for r in group)
        rows.append(
            dict(
                variant=code,
                stage="segment",
                backend="TensorRT" if code in "FG" else "PyTorch",
                precision="fp16/fp32" if code in "FG" else ("bf16" if code == "B" else "fp32"),
                roi_crop="on" if code in "CEF" else "off",
                downsample=2 if code in "DEF" else 1,
                dims_processed=group[0]["dims"],
                n_stacks=1,
                n_timed_runs=len(group),
                nuclei_inference_s=statistics.mean(float(r["nuclei_inference_s"]) for r in group),
                cyto_inference_s=statistics.mean(float(r["cyto_inference_s"]) for r in group),
                nuclei_objects=counts[variant, "nuclei"],
                cyto_objects=counts[variant, "cell"],
                inference_total_s=statistics.mean(times),
                wall_s=statistics.mean(walls),
                inference_min_s=min(times),
                inference_max_s=max(times),
                wall_min_s=min(walls),
                wall_max_s=max(walls),
                speedup_vs_cellpose_default=f"{baseline / statistics.mean(times):.6f}x",
                notes="October 22; saved post-harmonization label counts; timed cached engines; "
                "B/C/D one run, A/E/F/G mean of two runs; reported grid can precede ROI crop",
            )
        )
    cold = float(steps["den_P_cold"][0]["denoise_phase_s"])
    for code, folders, backend, precision in [
        ("P", ["den_P_cold"], "PyTorch", "fp32"),
        ("P2", ["den_P_warm"], "PyTorch", "fp32"),
        ("Q", ["den_Q"], "PyTorch", "bf16"),
        ("R", ["den_R", "den_R2"], "TensorRT", "fp16"),
    ]:
        group = [steps[folder][0] for folder in folders]
        times = [float(r["denoise_phase_s"]) for r in group]
        walls = [float(r["wall_s"]) for r in group]
        assert all(r["succeeded"] == "True" and r["returncode"] == "0" for r in group)
        rows.append(
            dict(
                variant=code,
                stage="denoise",
                backend=backend,
                precision=precision,
                roi_crop="-",
                downsample="-",
                dims_processed="197x810x803 x2ch",
                n_stacks=1,
                n_timed_runs=len(group),
                nuclei_inference_s="",
                cyto_inference_s="",
                nuclei_objects="",
                cyto_objects="",
                inference_total_s=statistics.mean(times),
                wall_s=statistics.mean(walls),
                inference_min_s=min(times),
                inference_max_s=max(times),
                wall_min_s=min(walls),
                wall_max_s=max(walls),
                speedup_vs_cellpose_default=f"{cold / statistics.mean(times):.6f}x",
                notes="October 22; denoise phase includes setup; TensorRT engine build excluded; "
                "P cold, P2 warm, Q bf16, R mean of two cached runs",
            )
        )
    return rows


def write(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    counts: dict[tuple[str, str], int] = {}
    for row in read(SOURCE / "results/comparisons.csv"):
        for side in ("a", "b"):
            key = row[side].split("/")[-1], row["compartment"]
            count = int(row[f"n_{side}"])
            assert key not in counts or counts[key] == count
            counts[key] = count
    steps = {step: read(SOURCE / "results" / step / "results.csv") for step in STEPS}
    write(throughput_rows(steps, counts), ROOT / "data/performance/results.csv")


if __name__ == "__main__":
    main()
