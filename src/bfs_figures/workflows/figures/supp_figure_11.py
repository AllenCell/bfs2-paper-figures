"""**Figure S11**. The natural-language assistant

#supp-figure #assistant #screenshots

Related to Figure 1.

Panels B-E are excerpts of one recorded assistant session, cropped from the frames
listed in `data/assistant_screenshots_2026-10-27/receipt.json`; Video S1 in the same
folder is that session in full (docs/supp-figure-11-capture-plan.md). The figure has
three pages: A and B, then C and D, then E.

## Legend

**Figure S11. The natural-language assistant, related to Figure 1.**
**(A)** Components and data flow. The assistant runs through the user's own Claude Code program and acts only through 23 BFS2 tools served on the local machine. Text, file metadata, parameter values and summary statistics are sent to the model service. Image pixels are not sent. **(B)** With no saved project, notes or recipes, a plain-language request creates a project for the Figure 5 lattice series. The reply summarizes the file metadata, and the expanded steps list the BFS2 tools it called. **(C, second page)** The Track page lists each setting the assistant changed, with the previous and new value, the reason and the evidence. Selected rows can be undone, and the page's widgets show the new values. **(D)** A parameters file from another project was imported and the input set to a single timepoint file. Start-of-stage checks found one blocking error, BFS2 derived and applied the fix, and the assistant listed the imported values it left for the user to decide. **(E, third page)** A user correction is saved as a note for all projects. A second project lists the note under "Notes Claude keeps", and its setup reply applies the note without asking. Panels are excerpts of one session, shown in full in Video S1. Screenshots were taken at BFS2 commit 4b66ae47c (version 2.37.2) with Claude Code 2.1.312 and model alias opus (Opus 5.5, high effort) on 27 October 2026. The figure shows capabilities and contains no measurements.

## Video S1

The manuscript's legend for the session video in `data/assistant_screenshots_2026-10-27/`.

**Video S1. A recorded assistant session, related to Figure 1.**
The session behind Figure S11 at 1920 × 1080: project setup by plain-language request, the Track page's list of changed settings, start-of-stage checks after importing another project's settings, a correction saved for all projects, and its use in a second project. Actions play in real time. The assistant's four waits play at 8× speed with an on-screen label, and idle stretches are cut. A red ring marks the pointer. One attempt with an OME-Zarr organoid dataset is omitted because BFS2 2.37.2 does not read the OME-Zarr time axis; the receipt records it. Software and model as in Figure S11.

## Example usage

```bash
bfs-figures supp-figure-11 A   # architecture only, before the screenshots exist
bfs-figures supp-figure-11
```
"""

from __future__ import annotations

from collections.abc import Sequence

PANELS = ("A", "B", "C", "D", "E")
HEIGHT_A_MM = 62.0
GAP_MM = 4.0
PLACEHOLDER_MM = 40.0
STEM = "supp_figure_11"


def main(include_panels: Sequence[str] | None = None) -> str:
    """Build the three S11 pages from the architecture schematic and the verified crops."""
    from shutil import copy2

    import matplotlib

    matplotlib.use("Agg")
    from PIL import Image
    from pypdf import PdfWriter

    from bfs_figures.library.assistant_screenshots import SLOTS, latest_directory, snapshot
    from bfs_figures.library.provenance import record_read, write_record
    from bfs_figures.library.visualize.assistant_panels import (
        architecture_panel,
        screenshot_panel,
    )
    from bfs_figures.settings import figures as spec
    from bfs_figures.settings.panels import (
        FigurePanel,
        build_empty_panel,
        build_figure_from_panels,
        get_output_path,
        parse_placeholder_panels,
    )
    from bfs_figures.settings.style import use_crm_style

    use_crm_style()
    flags = parse_placeholder_panels(include_panels, PANELS)
    output = get_output_path(__file__)
    width = spec.COLUMN_FULL_MM
    figure_size = (spec.mm_to_in(width), spec.mm_to_in(HEIGHT_A_MM))
    if flags["A"]["placeholder"]:
        panel_a = build_empty_panel(output, "panel_a", "S11 A", figure_size)
    else:
        panel_a = architecture_panel(output, figure_size=figure_size)
    pages: dict[int, list] = {1: [("A", panel_a)]}
    heights = {"A": HEIGHT_A_MM}
    receipt, directory = None, None
    if any(not flags[p]["placeholder"] for p in PANELS[1:]):
        directory = latest_directory()
        receipt = snapshot(directory)
        record_read(directory / "receipt.json")
    for slot, (page, slot_mm) in SLOTS.items():
        name = f"panel_{slot.lower()}"
        if receipt is None or flags[slot[0]]["placeholder"]:
            size = (spec.mm_to_in(slot_mm), spec.mm_to_in(PLACEHOLDER_MM))
            path = build_empty_panel(output, name, f"S11 {slot}", size)
            heights[slot] = PLACEHOLDER_MM
        else:
            png = directory / receipt["panels"][slot]["file"]
            record_read(png)
            path = screenshot_panel(output, png, width_mm=slot_mm, name=name)
            with Image.open(png) as image:
                heights[slot] = slot_mm * image.size[1] / image.size[0]
        pages.setdefault(page, []).append((slot, path))
    # each page stacks its crops down the full width; a panel letter marks its first crop
    page_pdfs = {}
    for number, items in sorted(pages.items()):
        placed, y, seen = [], 0.0, set()
        for slot, path in items:
            letter = slot[0]
            placed.append(FigurePanel(None if letter in seen else letter, path, 0, y))
            seen.add(letter)
            y += heights[slot] + GAP_MM
        stem = STEM if number == 1 else f"{STEM}_page{number}"
        written = build_figure_from_panels(
            placed, output / stem, width="full", height_mm=y - GAP_MM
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
