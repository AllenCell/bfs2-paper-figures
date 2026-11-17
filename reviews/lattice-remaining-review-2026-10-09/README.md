# One session for remaining HOCT links and apoptosis candidates

Double-click `scripts/launch_HOCT_link_review.cmd` in the figure repository.
The launcher now opens **34 cases in one napari session**:

- Six BFS terminal tracks, ordered by the existing apoptosis-review priority:
  218,219,69,128,440,469.
- The 28 remaining HOCT mother/daughter link reviews.

The **Previous human notes** field carries the earlier human annotations,
nearest-debris distances, competing-nucleus information and review context.
No judgments are prefilled. A terminal track is a review candidate, and proximity
to debris is supporting evidence rather than a confirmed death count.

## Masks and identities

Every row retains its tracker tag and original track IDs. The viewer automatically
shows the matching **BFS tracked masks** or **HOCT tracked masks**, selects the
correct stored label, and uses that tracker's lineage for context-frame navigation.
Denoised H2B and the source segmentation are shared layers. The two lineage layers
are available separately in the layer list; changing cases hides the other
tracker's lineage. The CSV case markers span both review groups.

**N** / **Alt+Right** saves and advances; **Alt+Left** saves and goes back.
**Alt+O** switches case/context frames. Use the time slider for a longer history.
**Shift+S** toggles selected-label-only view, including when the selected label
has disappeared and you need to inspect neighboring nuclei. **Ctrl+S** saves.

## Verdicts

For a **HOCT link case**, **G** confirms the displayed mother, daughters and
birth timing. Correct fields may remain blank. **X** rejects the relationship;
enter a class or notes and corrected identities/timing where known.

For a **BFS terminal case**, **G** means a justified biological ending, such as
apoptosis or leaving the field. **X** means a mask/tracking ending. Enter the
class and notes in either case. Use `apoptosis`, `left_field_of_view`,
`continuation_relabel`, `segmentation_fragment` or `merged_into_neighbor`, or
enter another class. Identify the transition/death frame and related debris;
several debris pieces from one dying cell count as one biological death.
**Alt+U** marks an unresolved case. **C** clears the verdict.

## Saved work

The editable combined sheet is:

`user_annotations/ANNOTATE_HOCT_LINKS_AND_APOPTOSIS.csv`

On first launch, saved annotations from the standalone six-case BFS and 28-case
HOCT sheets are imported by case ID. Autosave copies take precedence. Later
launches import standalone edits only into entirely untouched combined cases;
existing combined edits always win. Imported good/bad cases move to the end so
unfinished cases appear first. All 34 cases remain in the sheet.

Source templates and standalone annotations are preserved. Saves create backups;
a locked CSV uses an autosave copy. Continue in the combined sheet once it is
created to keep subsequent edits together. Return this one CSV when finished.
Its annotations do not automatically alter Figure 5 scores or an apoptosis budget.

The immutable source template in this folder combines both original queues,
including their evidence columns. `receipt.json` records the source and combined
hashes. Working annotations, backups and import logs are ignored by Git.

## Command-line use

```powershell
& 'C:\dev\BFS2_2.34.0_3.13\BFS\.venv\Scripts\python.exe' `
  'C:\Users\derekt\Documents\GitHub\bfs-paper-figures\scripts\combine_lattice_remaining_reviews.py' `
  --launch
```

Append `--dry-run` for a path/layer check without opening napari. `--row 6` starts
at the seventh row of the working sheet. Both companion modules,
`view_tracking.py` and `tracking_annotation_data.py`, must remain beside the
combination script. The existing BFS environment supplies napari and its
usual image/CSV dependencies; installing the figure package is unnecessary.

To reproduce the blank combined template in a new checkout:

```bash
python scripts/combine_lattice_remaining_reviews.py --build-template
```

Regeneration refuses to overwrite an existing template. The standalone source
queues remain available for separate review if needed:
[HOCT link instructions](../hoct-link-review-2026-10-09/README.md) and
[BFS terminal instructions](../lattice-terminal-review-2026-10-09/README.md).
