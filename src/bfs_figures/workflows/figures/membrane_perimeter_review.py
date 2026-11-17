"""**Membrane perimeter review**. Human mask errors and local membrane contrast

#review #development

## Legend

**Membrane perimeter review.** (A) Mean absolute radial mask-to-human boundary
error for paired raw/restored inputs, measured against the same human points.
Each line is one reviewed cell plane; only edges measurable in both inputs are
paired within a model. This conditional boundary-placement view excludes one
human-flagged fragmented cell (F3-H-S07, reference 336) from both models and
inputs; its full-data scores and native-mask audit are retained separately.
(B) The same mask errors versus reference cell centroid
depth and local raw membrane CNR. Depth points represent cells. CNR points use
fixed bins, averaging edges within cells, then cells within stacks and equally
across stacks; connecting lines guide the eye. Open markers: raw; filled:
restored. Diamonds identify cells from the second annotation round (50–90 µm); circles
show the first round in A and the depth plots. CPSAM, blue; cpdino, magenta. The membrane CNR samples native pixels
around human-located walls, oriented using adjacent human points; it differs
from whole-cell intrinsic CNR. Bands with ambiguous flank contrast or unavailable
normals are retained in depth plots but excluded from CNR bins. (C, following
pages) Eight examples, one per irradiance/depth stratum, chosen by depth rather
than error. Blue dots: human locations; yellow: CPSAM; magenta: cpdino. Both
models are fine-tuned. Raw/restored crops share a plane and field, with separate
intensity display windows. The eight image examples are retained from the
original review. Scale bars, 2 µm. The combined review contains 1,214 located
edges across 51 cell planes and eight stacks (four per irradiance), including
664 newly marked edges across 28 planes. There are 50 cell
planes in the conditional boundary view; these repeated
samples informed development and are not an independent accuracy test. Missing
or multiple mask crossings remain coverage outcomes, not zero errors. Gray bands
mark one lateral pixel (~0.162 µm), not optical resolution. Dashed gray lines in
A and B mark the theoretical lateral PSF FWHM (0.208 µm), an optical scale
reference, not a minimum measurable boundary displacement. These annotations do
not validate the automated ridge measure of Figure S5A–E; the third page of
Figure S5 includes these direct human comparisons as panels F and G.
"""


def main():
    from bfs_figures.library.provenance import reset_reads
    from bfs_figures.library.visualize.perimeter_human_panels import render
    from bfs_figures.settings.panels import get_output_path
    from bfs_figures.settings.style import use_crm_style

    use_crm_style(strict=True)
    reset_reads()
    return str(render(get_output_path(__file__), "membrane_perimeter_review"))
