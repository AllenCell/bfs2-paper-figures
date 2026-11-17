"""**Figure 6**. Preprocessing, division calling and lineage reconstruction in a mouse organoid

#main-figure #organoid

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | The 2 × 2 comparison | raw or denoised input, BFS or HOCT tracking |
| B | Paired XY/XZ segmentation examples | T12–T14 and T416, native pixels |
| C | Detection F1 per frame; CTC and detection scores | gold masks and gold lineage, T12–T262 |
| D | Division F1 per window; founder accuracy | gold divisions, gold lineage, reviewed T300 founders |
| E | Lineage trees | gold lineage and the four arms, shared axes |
| F | Orphan starts and short tracks | descriptive, no reference |
| G | Tracking time, peak RAM, GPU memory above idle | full 600-frame timelapse |

## Legend

**Figure 6. Preprocessing, division calling and lineage reconstruction in a single-cell-derived mouse organoid.**
Raw and denoised z stacks of one organoid were segmented by one fine-tuned Cellpose-SAM model with mitotic mask correction and tracked with BFS or HOCT. Panels C to E are scored against hand annotation: gold masks (T12–T262), gold divisions (T13–T400), the gold lineage linking them, and founders reviewed at T300. **(A)** The 2 × 2 comparison. **(B)** Paired XY slices and XZ reslices of the raw and denoised inputs with mask outlines, during a mitosis (T12–T14) and late in the movie (T416). Scale bar, 10 µm; all views share it. **(C)** Left, detection F1 against the gold masks per frame (trailing 10-frame mean; the axis starts at 90%). Right, CTC metrics against the gold lineage and detection precision, recall and F1 against the gold masks, T12–T262, in per cent; darker cells are higher scores. **(D)** Left, division F1 at the midpoint of each window (T13–T100, T101–T200, T201–T272 and T273–T400), each point labelled with its number of false calls; the shaded T273–T400 window was held out from segmentation fine-tuning. Right, founder accuracy against the gold lineage at T100, T200 and T262 and against the reviewed T300 founders, with the number of reference nuclei under each frame. **(E)** Lineage trees on a shared time axis and shared founder-family bands: the gold lineage, then each arm's own tracking. Filled marks match a gold division, open marks are false calls and crosses are gold divisions the arm missed (scored T13–T400); line colour is the founder at T7. After T262 (shaded) the gold tree continues with BFS denoised tracking, not hand-corrected and not scored; T1 to T7 (grey) is shared display context. **(F)** Cumulative orphan starts, and the fraction of tracks lasting at most 10 frames by the 100-frame window in which the track starts. **(G)** Tracking time, peak RAM and GPU memory above idle for the full 600-frame timelapse. In C, D, F and G, BFS is blue and HOCT orange; raw-input arms are lighter and dashed.

## Example usage

```bash
bfs-figures figure-6
bfs-figures figure-6 E
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E", "F", "G")
PAGE_HEIGHT_MM = 276
# (x, y, width, height) of each panel on the 174 mm page, in millimetres.
PANEL_BOX_MM = {
    "A": (2, 1, 170, 15),
    "B": (2, 18, 170, 46),
    "C": (2, 66, 170, 38),
    "D": (2, 106, 170, 40),
    "E": (2, 148, 170, 92),
    "F": (2, 242, 98, 33),
    "G": (100, 242, 72, 33),
}


def main(include_panels: Sequence[str] | None = None) -> str:
    """Draw Figure 6 from the frozen, checksum-verified organoid tables; nothing is rescored."""
    from bfs_figures.library.organoid_draft import snapshot
    from bfs_figures.library.provenance import record_data_producer, record_read
    from bfs_figures.library.visualize import organoid_panels as op
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_figure_from_panels,
        get_output_path,
        parse_placeholder_panels,
    )
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    flags = parse_placeholder_panels(include_panels, PANELS)
    # Refuse changed evidence before drawing, and record the whole snapshot as read: the
    # receipt check hashes every file, including the analysis project's own rendering.
    directory, receipt = snapshot()
    record_read(directory / "receipt.json")
    for name in receipt["files"]:
        record_read(directory / name)
    versions = op.table("source_code_versions.csv")
    commit = versions.loc[versions.component == "BFS_tracking", "commit"].item()
    record_data_producer(
        commit=commit,
        ref=(
            "BFS main at the PR #903 merge (both arms segmented again on BFS main df2b8ce56, whose TensorRT engines "
            "follow PyTorch since PR #864; BFS tracking with track_reclaim_lag_frames=1, HOCT on the same masks)"
        ),
    )
    output = get_output_path(__file__)
    panels = output / "panels"
    draw = {
        "A": op.design,
        "B": op.examples,
        "C": op.detection_and_ctc,
        "D": op.divisions_and_founders,
        "E": op.lineages,
        "F": op.fragmentation,
        "G": op.resources,
    }
    placed = []
    for letter in PANELS:
        x, y, width, height = PANEL_BOX_MM[letter]
        path = draw[letter](
            panels,
            figure_size=(spec.mm_to_in(width), spec.mm_to_in(height)),
            name=f"panel_{letter.lower()}",
            placeholder=flags[letter]["placeholder"],
        )
        placed.append(FigurePanel(letter, path, x, y))
    files = build_figure_from_panels(
        placed, output / "figure_6", width="full", height_mm=PAGE_HEIGHT_MM
    )
    return f"wrote {files['pdf']}"


if __name__ == "__main__":
    print(main())
