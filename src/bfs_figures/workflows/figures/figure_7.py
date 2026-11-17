"""**Figure 7**. Denoising improves mitotic-phase classification on fixed masks

#main-figure #classifier #ablation

| Panel | Description | Notes |
| ----- | ----------- | ----- |
| A | Mitotic AUROC per stage | all features versus intensity and texture only |
| B | Mitotic miss rate versus z depth | intensity and texture only, Wilson 95% CI |
| C | Standardized partial AUROC (FPR ≤ 2%) within each depth bin | intensity and texture only |
| D | Share of importance by feature family | all features |
| E | Miss rate pooled and in 20 µm depth bands | intensity and texture only, Wilson 95% CI, McNemar |
| F | Learning curve, held-out AUROC | default versus constrained forest, shuffled labels |
| G | Learning curve, held-out mitotic recall | same models |
| H | Phase-group recall by depth, <40 and ≥40 µm | Raw vs + Denoise, Wilson 95% CI, McNemar |

## Legend

**Figure 7. Denoising improves mitotic-phase classification on fixed masks.**
One random forest per cumulative preprocessing stage (raw; + BR, black-reference subtraction; + Z-atten., depth-attenuation correction; + Denoise, denoising)
was trained on the same 1,890 nuclei of plate 3500008816 (502 mitotic, prophase to telophase) and scored by
scene-grouped fivefold cross-validation repeated five times. All stages are measured in masks segmented from the
denoised stage; features of mask size, shape, position and edge intensity were removed in B, C and E to H.
**(A)** Mitotic AUROC per stage, all features and intensity and texture only, with 95% bootstrap intervals over objects.
**(B)** Fraction of mitoses missed in 10 µm depth bins at each stage's 2% false-positive threshold, with 95% Wilson
intervals. **(C)** Standardised partial AUROC (false-positive rates
up to 2%) within each depth bin, with 95% bootstrap intervals; chance is 0.5. **(D)** Random-forest importance by
feature family for the all-feature models, with 95% intervals over 30 bootstrap refits. **(E)** Miss rate pooled over depth and in 20 µm depth bands at the threshold of B, with 95% Wilson intervals; n is the number of mitotic objects per band. Brackets compare each stage with + Denoise on the same mitoses (object-level exact McNemar test, Holm-adjusted; *** p < 0.001, ** p < 0.01, ns p ≥ 0.05). **(F, G)** Held-out AUROC and mitotic recall against the number
of mitotic training objects, raw and + Denoise, default forest (solid) and `min_samples_leaf=3` (dashed); shading is
an approximate 95% interval and the shuffled-label control is printed in F. **(H)** Recall per phase group shallower
and deeper than 40 µm, raw and + Denoise, with 95% Wilson intervals and object-level Holm-adjusted exact McNemar tests (* p < 0.05).
Apoptotic objects are excluded from B, C and E. Intervals and tests are object-level; nuclei cluster within scenes, and scene-level bootstrap intervals are reported in the text and STAR Methods.

## Example usage

```bash
bfs-figures figure-7
bfs-figures figure-7 A B
```
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

PANELS = ("A", "B", "C", "D", "E", "F", "G", "H")
PANEL_SIZE_MM = {
    "A": (54, 58),
    "B": (58, 58),
    "C": (58, 58),
    "D": (56, 58),
    "E": (112, 58),
    "F": (84, 52),
    "G": (84, 52),
    "H": (170, 78),
}
# Every combination of forest leaf size and training set is kept so the versions can be compared.
# "boosted" adds model-predicted rows (unreviewed) to each training fold; scoring is on gold only.
VERSIONS = {
    "leaf1_gold": "mitotic_ablation_leaf1_gold_2026-11-04",
    "leaf3_gold": "mitotic_ablation_leaf3_gold_2026-11-04",
    "leaf1_boosted": "mitotic_ablation_leaf1_boosted_2026-11-04",
    "leaf3_boosted": "mitotic_ablation_leaf3_boosted_2026-11-04",
    # Scored on gold plus the unreviewed predicted rows: depth bins have more objects, but those
    # labels are the denoised classifier's own calls, which favours the denoised stage.
    "leaf1_scored_with_predicted": "mitotic_ablation_leaf1_scored_with_predicted_2026-11-04",
    "leaf3_scored_with_predicted": "mitotic_ablation_leaf3_scored_with_predicted_2026-11-04",
    # After the contact-sheet review: bad masks dropped, every other predicted row promoted to gold
    # (relabelled where the reviewer changed the class). No predicted rows remain.
    "leaf1_reviewed": "mitotic_ablation_leaf1_reviewed_2026-11-05",
    "leaf3_reviewed": "mitotic_ablation_leaf3_reviewed_2026-11-05",
    # After the second review of every cell a classifier disagreed with: 20 relabelled,
    # 34 bad masks removed.
    "leaf1_second_pass": "mitotic_ablation_leaf1_second_pass_2026-11-06",
    "leaf3_second_pass": "mitotic_ablation_leaf3_second_pass_2026-11-06",
    # Second-pass labels on features re-extracted with BFS 978553873 (#893: exact 3D convex hull,
    # so Solidity is no longer Extent) and with the black reference subtracted in all 263 scenes
    # (57 had none in the earlier raw-to-attenuation tables). "rerun_july_denoise" keeps the
    # July project's denoised stage, whose 57 scenes were denoised from unsubtracted input;
    # "features_rerun" measures the denoised stage on the August denoise of subtracted input.
    "leaf1_rerun_july_denoise": "mitotic_ablation_leaf1_rerun_july_denoise_2026-11-07",
    "leaf3_rerun_july_denoise": "mitotic_ablation_leaf3_rerun_july_denoise_2026-11-07",
    "leaf1_features_rerun": "mitotic_ablation_leaf1_features_rerun_2026-11-07",
    "leaf3_features_rerun": "mitotic_ablation_leaf3_features_rerun_2026-11-07",
    # features_rerun plus the 67 unannotated sisters of annotated anaphase and telophase cells,
    # each labelled with its sister's class (not reviewed).
    "leaf1_sisters": "mitotic_ablation_leaf1_sisters_2026-11-08",
    "leaf3_sisters": "mitotic_ablation_leaf3_sisters_2026-11-08",
    # After the review of the 67 sisters and their annotated sisters: bad masks and the
    # candidates left uncalled removed, every other pair member takes the reviewer's call.
    "leaf1_sisters_reviewed": "mitotic_ablation_leaf1_sisters_reviewed_2026-11-10",
    "leaf3_sisters_reviewed": "mitotic_ablation_leaf3_sisters_reviewed_2026-11-10",
}
LEARNING_CURVE = "mitotic_ablation_leaf3_gold_2026-11-04/learning_curve.csv"
# Training sets with their own learning curve (in the leaf3 folder); the rest use LEARNING_CURVE.
LEARNING_CURVES = {
    "reviewed": "mitotic_ablation_leaf3_reviewed_2026-11-05/learning_curve.csv",
    "second_pass": "mitotic_ablation_leaf3_second_pass_2026-11-06/learning_curve.csv",
    "rerun_july_denoise": "mitotic_ablation_leaf3_rerun_july_denoise_2026-11-07/learning_curve.csv",
    "features_rerun": "mitotic_ablation_leaf3_features_rerun_2026-11-07/learning_curve.csv",
    "sisters": "mitotic_ablation_leaf3_sisters_2026-11-08/learning_curve.csv",
    "sisters_reviewed": "mitotic_ablation_leaf3_sisters_reviewed_2026-11-10/learning_curve.csv",
}
# The version written to the figure_7 output folder itself; every version also has its own folder.
HEADLINE = "leaf3_sisters_reviewed"
# Training sets whose feature tables BFS 978553873 (v2.39.0 plus #893's exact 3D convex hull)
# measured in the 2026-11-06/07 reruns; the older sets read the 2026-10-28/31 tables.
RERUN_SETS = ("rerun_july_denoise", "features_rerun", "sisters", "sisters_reviewed")
RERUN_PRODUCER = {
    "commit": "9785538734555098358e1cb0e4249ae64e5a8fc0",
    "ref": "BFS feature reruns 2026-11-06/07",
    "version": "2.39.0",
}


def main(include_panels: Sequence[str] | None = None, version: str | None = None) -> str:
    """Build the per-stage mitotic classifier figure for every data version (or one)."""
    from bfs_figures.library.data import read_csv
    from bfs_figures.library.provenance import record_data_producer, regen_runs
    from bfs_figures.library.visualize import mitotic_ablation_panels as mp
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
    written = []
    for name, folder in VERSIONS.items() if version is None else [(version, VERSIONS[version])]:
        # Called again for its reset of the provenance record, so each version lists only the
        # tables it read.
        parse_placeholder_panels(include_panels, PANELS)
        # A regeneration run's staged tables carry that run's release instead.
        if name.split("_", 1)[1] in RERUN_SETS and not regen_runs():
            record_data_producer(**RERUN_PRODUCER)
        curve = read_csv(LEARNING_CURVES.get(name.split("_", 1)[1], LEARNING_CURVE))
        output = get_output_path(__file__, name)
        panels = output / "panels"
        scores = read_csv(f"{folder}/scores.csv")
        importance = read_csv(f"{folder}/importance_by_family.csv")
        depth = read_csv(f"{folder}/mitotic_fnr_vs_z.csv")
        tests = read_csv(f"{folder}/miss_rate_tests.csv")
        phase_tests = read_csv(f"{folder}/phase_recall_tests.csv")

        def size(letter: str) -> tuple[float, float]:
            w, h = PANEL_SIZE_MM[letter]
            return spec.mm_to_in(w), spec.mm_to_in(h)

        def kw(letter: str, panel: str) -> dict:
            return {
                "figure_size": size(letter),
                "name": panel,
                "placeholder": flags[letter]["placeholder"],
            }

        paths = {
            "A": mp.auroc_by_stage(panels, scores, **kw("A", "panel_a")),
            "B": mp.miss_rate_vs_z(panels, depth, **kw("B", "panel_b")),
            "C": mp.miss_rate_vs_z(panels, depth, metric="pauc", **kw("C", "panel_c")),
            "D": mp.family_importance(panels, importance, **kw("D", "panel_d")),
            "E": mp.pooled_versus_depth(panels, depth, tests, **kw("E", "panel_e")),
            "F": mp.learning_curve(panels, curve, **kw("F", "panel_f")),
            "G": mp.learning_curve(panels, curve, metric="tpr", **kw("G", "panel_g")),
            "H": mp.phase_recall_by_depth(panels, phase_tests, **kw("H", "panel_h")),
        }
        files = build_figure_from_panels(
            [
                FigurePanel("A", paths["A"], 0, 0),
                FigurePanel("B", paths["B"], 54, 0),
                FigurePanel("C", paths["C"], 112, 0),
                FigurePanel("D", paths["D"], 0, 61),
                FigurePanel("E", paths["E"], 58, 61),
                FigurePanel("F", paths["F"], 0, 122),
                FigurePanel("G", paths["G"], 86, 122),
                FigurePanel("H", paths["H"], 0, 178),
            ],
            output / "figure_7",
            width="full",
            height_mm=258,
        )
        written += [f"{name}: {files['pdf']}"]
        if name == HEADLINE:
            import shutil

            # The provenance record travels with the headline so publish-figures can promote it.
            for path in [*files.values(), output / "provenance.json"]:
                shutil.copy2(path, get_output_path(__file__) / Path(path).name)
    return "wrote " + "; ".join(written)


if __name__ == "__main__":
    print(main())
