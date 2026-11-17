"""**Figure S12**. The Data Viewer links measurements, lineages and selections

#supp-figure #data-viewer #screenshots

Related to Figure 1.

Every panel is a crop of BFS2's Data Viewer running, unmodified, on the released
Figure 5 tracks. `scripts/build_data_viewer_project.py` lays the tracks out as the
project the viewer opens, `scripts/capture_data_viewer.py` drives the viewer in a
headless browser, and `data/data_viewer_screenshots_2026-11-12/receipt.json` records
each action, crop and on-screen value. The figure has two pages: A to C, then D and E.

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Control rail, main chart of all 374 tracks and summary cards | Two crops of one window |
| B | Lineage panel after clicking the node of track 147 | Mother 11, daughters 472 and 475 highlighted |
| C | Main chart for the four selected tracks | Nuclear volume against time in hours |
| D | Main chart maximized, linear fit to a box selection | Slope in µm³ per hour, second page |
| E | Table panel for the selected objects | Rows across the division of track 11 |

## Legend

**Figure S12. The Data Viewer links measurements, lineages and selections, related to Figure 1.**
Screenshots of the BFS2 Data Viewer (version 2.41.0, commit 1f79d49aa) displaying the tracks that BFS2 wrote for the Figure 5 lattice light-sheet series (H2B-labelled AICS61 hiPSC colony, T100–T299, 5 min per frame). The viewer shows the tracker's output as written: 38,143 objects in 374 tracks, including the 20 tracks that Figure 5 removes after review as not being cells. Volumes and positions are those of the released tracking records, placed in the project's feature table under BFS2's column names. The images and the feature table of this acquisition are not in the released data, so no intensity or texture feature appears. **(A)** The Chart section of the control rail beside the main chart. Chart type, X axis, Y features and colour are picked from the columns of the project's tables. Here nuclear volume (gpu_volume_um3_C1, in µm³) is plotted against time for all 374 tracks. The cards beneath summarize the view: 38,141 objects, 374 tracks and 200 timepoints. The viewer's default outlier rule leaves out two objects above 2.5 times the median volume. **(B)** The lineage panel, with time running downwards. Clicking the node of track 147, a daughter of the track 11 division shown in Figure 1C, with "Parent → daughters" chosen loads that cell, its mother (11) and its daughters (472 and 475) into every panel and highlights them in orange. **(C)** The main chart after that click: the five frames of the mother before it divides, one complete cell cycle of track 147 (15.4 h) and the first frames of its daughters. **(D, second page)** The main chart maximized and drawn with markers. A box selection of track 147 from 9.0 to 23.4 h (174 points) followed by "Fit linear" overlays the regression and reports its slope in physical units, 35.38 µm³ per hour (R² = 0.949). The selection outline clears when the fit is drawn. **(E)** A table panel added from the panel menu lists the 210 selected objects and has an "Export CSV" button. The rows shown span the division: track 11 ends at T104 and track 147 starts at T105 with about half the volume. Panels are parts of viewer windows, cropped so that the viewer's smallest type prints at 7 pt. The light theme was chosen in the viewer, and its charts keep a dark plot style. The viewer's "Visualize in napari" button and a double-click on a data point send tracks to a paired napari window that shows the images. That window is not shown because the image volumes are not on the capture workstation. Screenshots were taken on 12 November 2026. The figure shows capabilities and reports no new measurement: the card values and the fitted slope illustrate what the viewer displays for these tracks.

## Example usage

```bash
bfs-figures supp-figure-12
bfs-figures supp-figure-12 A B   # placeholders for the rest
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E")
PLACEHOLDER_MM = 40.0
STEM = "supp_figure_12"


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build the two S12 pages from the verified Data Viewer crops."""
    from shutil import copy2

    import matplotlib

    matplotlib.use("Agg")
    from PIL import Image
    from pypdf import PdfWriter

    from bfs_figures.library.data_viewer_screenshots import (
        BAND_MM,
        SLOTS,
        TITLES,
        latest_directory,
        layout,
        snapshot,
    )
    from bfs_figures.library.provenance import record_data_producer, record_read, write_record
    from bfs_figures.library.visualize.assistant_panels import screenshot_panel
    from bfs_figures.library.visualize.data_viewer_panels import title_panel
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_empty_panel,
        build_figure_from_panels,
        get_output_path,
        parse_placeholder_panels,
        repo_root,
    )
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    flags = parse_placeholder_panels(include_panels, PANELS)
    output = get_output_path(__file__)
    directory = latest_directory()
    receipt = snapshot(directory)
    record_read(directory / "receipt.json")
    record_read(repo_root() / receipt["dataset"]["path"])
    record_data_producer(commit=receipt["bfs2_sha"], ref=f"BFS {receipt['bfs_version']}")
    sizes: dict[str, tuple[float, float]] = {}
    paths = {}
    for slot, (_page, letter) in SLOTS.items():
        entry = receipt["panels"][slot]
        width_mm = float(entry["width_mm"])
        name = f"panel_{slot.lower()}"
        if flags[letter]["placeholder"]:
            size = (spec.mm_to_in(width_mm), spec.mm_to_in(PLACEHOLDER_MM))
            paths[slot] = build_empty_panel(output, name, f"S12 {slot}", size)
            sizes[slot] = (width_mm, PLACEHOLDER_MM)
            continue
        png = directory / entry["file"]
        record_read(png)
        paths[slot] = screenshot_panel(output, png, width_mm=width_mm, name=name)
        with Image.open(png) as image:
            sizes[slot] = (width_mm, width_mm * image.size[1] / image.size[0])
    page_pdfs = {}
    for number, page in sorted(layout(sizes).items()):
        placed = []
        for letter, x, y, width_mm in page["titles"]:
            title = title_panel(
                output,
                TITLES[letter],
                width_mm=width_mm,
                height_mm=BAND_MM,
                name=f"title_{letter.lower()}",
            )
            placed.append(FigurePanel(letter, title, x, y))
        placed += [FigurePanel(None, paths[slot], x, y) for slot, x, y in page["crops"]]
        stem = STEM if number == 1 else f"{STEM}_page{number}"
        written = build_figure_from_panels(
            placed, output / stem, width="full", height_mm=page["height_mm"]
        )
        page_pdfs[number] = written["pdf"]
    copy2(page_pdfs[1], output / f"{STEM}_page1.pdf")
    page_pdfs[1] = output / f"{STEM}_page1.pdf"
    writer = PdfWriter()
    for number in sorted(page_pdfs):
        writer.append(page_pdfs[number])
    with (output / f"{STEM}.pdf").open("wb") as stream:
        writer.write(stream)
    writer.close()
    copy2(output / f"{STEM}.pdf", output / f"{STEM}.ai")
    outputs = {ext: output / f"{STEM}.{ext}" for ext in ("pdf", "ai", "svg")}
    for number, path in page_pdfs.items():
        outputs[f"page{number}.pdf"] = path
        if number > 1:
            outputs[f"page{number}.svg"] = output / f"{STEM}_page{number}.svg"
    write_record(STEM, output, outputs)
    return f"wrote {len(page_pdfs)} pages of {STEM} into {output}"


if __name__ == "__main__":
    print(main())
