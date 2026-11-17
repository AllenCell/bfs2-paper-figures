"""**Figure S10**. Throughput and TensorRT rebuild reproducibility

#supp-figure #performance

Related to Figure 1.

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Inference time per stack by configuration, without causal interpretation of counts | log-scaled time axis |
| B | Denoising phase time by backend | 2 channels, one stack |
| C | Saved-array TensorRT rebuild and cache-replay checks | three frames; not a PyTorch comparison |

## Legend

**Figure S10. Throughput and TensorRT rebuild reproducibility, related to Figure 1.**
**(A)** Nuclear-plus-cell inference on one 197 × 810 × 803-voxel stack,
BFS commit 2f8bea617 (22 October 2026), one NVIDIA RTX PRO 5000 Blackwell.
Bars show the seven configurations named on the axis: the mean of two runs for the
four fp32 PyTorch and TensorRT configurations with ROI and downsampling both on
or both off, and one run for the bf16, ROI-only and downsampling-only PyTorch
configurations; engine-build runs are excluded. Fold values are relative to the
slowest configuration (PyTorch, fp32, ROI off, full resolution), so the 28.4-fold
value combines ROI cropping, 2× downsampling and TensorRT, and cropping and
downsampling change the masks. With ROI and 2× downsampling fixed, PyTorch and TensorRT take 172.48 and 54.30 s for inference
and 192.30 and 78.15 s wall time (3.18-fold and 2.46-fold speedups). Their
181 nuclear and 198 cell labels all match at IoU > 0.5; mean matched IoU is
0.9995 and 0.9992, respectively. These are prediction-agreement measurements,
not independent accuracy. The complete saved-mask comparisons, including
full-resolution results and repeat hashes, accompany the source data.

**(B)** Two-channel Cellpose 3 denoising on the same stack: cold fp32, warm fp32
and bf16 PyTorch runs (one each) and the mean of two cached TensorRT fp16 runs. Warm PyTorch and TensorRT phase times are 69.51 and 30.34 s
(2.29-fold); corresponding wall times are 75.10 and 35.70 s (2.10-fold).

**(C)** Independent output-array checks on three early Liberali frames compare
reusing a saved engine, rebuilding a fresh engine without a shared timing cache,
and replaying the timing cache in its standard and strict modes. Points show the fraction of denoised voxels that change. The table reports
changed segmentation-label voxels at each frame; label changes can include ID
permutations. Both replay modes give identical arrays in these tests. The segmentation
frames contain 1, 1 and 3 instances, so this is a small reproducibility check,
not an accuracy benchmark. The matched post-repair PyTorch/TensorRT comparison
in A uses a separate stack and does not imply array equality between backends.

## Example usage

```bash
bfs-figures supp-figure-10
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C")


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build Figure S10 from the benchmark table."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from bfs_figures.library.data import read_csv
    from bfs_figures.library.visualize.finetune_panels import _tidy
    from bfs_figures.library.visualize.platform_panels import ACCENT, LEVER
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.colors import INK, MUTED
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_figure_from_panels,
        figure_panel,
        get_output_path,
        parse_placeholder_panels,
        save_panel,
    )
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    output_path = get_output_path(__file__)
    flags = parse_placeholder_panels(include_panels, PANELS)
    mm = spec.mm_to_in
    from bfs_figures.library.provenance import record_data_producer

    record_data_producer(
        commit="2f8bea617d60d9cad425818932c9198cdb52d9f1",
        ref="throughput control 2026-10-22",
    )
    table = read_csv("performance/results.csv")

    @figure_panel("October 22 inference time per configuration")
    def segmentation_times(output_path, *, figure_size, name):
        frame = table[table["stage"] == "segment"].copy()
        frame["speedup"] = frame["speedup_vs_cellpose_default"].str.rstrip("x").astype(float)
        frame = frame.sort_values("inference_total_s", ascending=False)
        labels = [
            f"{row.backend}, {row.precision}, ROI {row.roi_crop}, ds{row.downsample}"
            for row in frame.itertuples()
        ]
        fig, ax = plt.subplots(figsize=figure_size)
        y = np.arange(len(frame))
        colors = [LEVER if v == "F" else ACCENT for v in frame["variant"]]
        ax.barh(y, frame["inference_total_s"], 0.66, color=colors, edgecolor="white", linewidth=0.5)
        for yi, row in zip(y, frame.itertuples(), strict=True):
            ax.text(
                row.inference_total_s * 1.08,
                yi,
                f"{row.inference_total_s:.0f} s   {row.speedup:.1f}×",
                va="center",
                fontsize=6.0,
                color=INK,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.0)
        ax.set_ylabel("Inference configuration")
        ax.set_xscale("log")
        # Plain numbers rather than 10^n. The superscript exponent is set below
        # the size floor by construction, and at this range the actual seconds
        # are more useful to a reader than the power of ten.
        from matplotlib.ticker import FuncFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlim(20, 12000)
        ax.set_xlabel("Total inference time per stack (s, log scale)")
        _tidy(ax)
        fig.tight_layout(pad=0.3)
        path = save_panel(fig, output_path, name)
        plt.close(fig)
        return path

    @figure_panel("Denoising phase time by backend")
    def denoise_times(output_path, *, figure_size, name):
        frame = table[table["stage"] == "denoise"].copy()
        fig, ax = plt.subplots(figsize=figure_size)
        x = np.arange(len(frame))
        colors = [LEVER if b == "TensorRT" else ACCENT for b in frame["backend"]]
        ax.bar(x, frame["inference_total_s"], 0.55, color=colors, edgecolor="white", linewidth=0.5)
        for xi, row in zip(x, frame.itertuples(), strict=True):
            ax.text(
                xi,
                row.inference_total_s + 1.5,
                f"{row.inference_total_s:.0f} s",
                ha="center",
                va="bottom",
                fontsize=6.0,
                color=INK,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                {
                    "P": "PyTorch\nfp32 (cold)",
                    "P2": "PyTorch\nfp32 (warm)",
                    "Q": "PyTorch\nbf16",
                    "R": "TensorRT\nfp16",
                }[v]
                for v in frame["variant"]
            ],
            fontsize=6.0,
        )
        ax.set_xlabel("Backend / precision / run state")
        ax.set_ylabel("Denoising phase time (s)")
        ax.set_ylim(0, frame["inference_total_s"].max() * 1.25)
        ax.text(
            0.98,
            0.95,
            "Cellpose 3, 2 channels, one stack",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.0,
            color=MUTED,
        )
        _tidy(ax)
        fig.tight_layout(pad=0.3)
        path = save_panel(fig, output_path, name)
        plt.close(fig)
        return path

    @figure_panel("Saved-array checks of TensorRT engine rebuild reproducibility")
    def reproducibility(output_path, *, figure_size, name):
        frame = read_csv("trt_reproducibility_2026-10-22/comparisons.csv")
        frame = frame[frame.kind == "comparison"]
        groups = ["Same saved engine", "Fresh engine", "Timing-cache replay", "Strict cache replay"]
        fig = plt.figure(figsize=figure_size)
        ax = fig.add_axes((0.10, 0.26, 0.43, 0.65))
        for i, group in enumerate(groups):
            values = frame[(frame.stage == "denoise") & (frame.condition == group)].changed_percent
            ax.scatter(np.full(len(values), i), values, s=14, color=ACCENT, zorder=3)
            ax.text(i, values.max() + 3, f"n={len(values)}", ha="center", fontsize=7)
        ax.set(
            xticks=range(4),
            xticklabels=["Saved\nengine", "Fresh\nengine", "Cache\nreplay", "Strict\nreplay"],
            ylabel="Denoised voxels changed (%)",
            ylim=(-2, 72),
            title="Denoising",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e0e4e8", lw=0.5)
        table_ax = fig.add_axes((0.58, 0.28, 0.40, 0.61))
        table_ax.axis("off")
        table_ax.set_title("CPSAM label voxels changed", fontsize=7)
        cells = []
        for group in groups[1:]:
            vals = frame[(frame.stage == "segmentation") & (frame.condition == group)].sort_values(
                "timepoint"
            )
            cells.append(
                [
                    group.replace("Timing-cache", "Cache").replace("Strict cache", "Strict"),
                    *[str(int(v)) for v in vals.changed_voxels],
                ]
            )
        table = table_ax.table(
            cellText=cells,
            colLabels=["Rebuild", "T1", "T2", "T3"],
            colWidths=[0.58, 0.14, 0.14, 0.14],
            bbox=[0, 0.1, 1, 0.8],
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        for (r, _), cell in table.get_celld().items():
            cell.set_edgecolor("#dce1e5")
            if r == 0:
                cell.set_facecolor("#e8f1f6")
        fig.text(
            0.10,
            0.08,
            "Three frames; repeated builds. These checks compare TensorRT outputs, not PyTorch.",
            fontsize=7,
        )
        path = save_panel(fig, output_path, name)
        plt.close(fig)
        return path

    panels = [
        FigurePanel(
            "A",
            segmentation_times(
                output_path, figure_size=(mm(168.0), mm(80.0)), name="panel_a", **flags["A"]
            ),
            2.0,
            2.0,
        ),
        FigurePanel(
            "B",
            denoise_times(
                output_path, figure_size=(mm(100.0), mm(60.0)), name="panel_b", **flags["B"]
            ),
            2.0,
            86.0,
        ),
    ]
    panels.append(
        FigurePanel(
            "C",
            reproducibility(
                output_path, figure_size=(mm(168), mm(86)), name="panel_c", **flags["C"]
            ),
            2,
            152,
        )
    )
    figure = build_figure_from_panels(
        panels, output_path / "supp_figure_10", width="full", height_mm=242.0
    )
    return f"wrote {', '.join(sorted(figure))} into {output_path}"


if __name__ == "__main__":
    print(main())
