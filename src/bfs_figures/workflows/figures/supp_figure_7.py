"""**Figure S7**. Local CTC tracking comparison and published context

#supp-figure

Related to Figure 5.

## Legend

**Figure S7. Local CTC tracking comparison and published context, related to Figure 5.**
(A, B) Per-sequence CLB scores on 18 three-dimensional and 20 two-dimensional public CTC training sequences, with identical silver-truth or marker detections and a leave-one-dataset-out BFS division veto. BFS uses a run of BFS main (1f79d49aa), validated on all 38 sequences with hash-matched division models; its settings differ from the earlier 2f8bea617 run only by the defaults main added or changed, alike for every sequence. HOCT links the same detections. Dagger marks a HOCT training dataset. (C, D) Published hidden-test CLB scores for HOCT, Trackastra and ByoTrack, shown separately by dataset; these are different movies and cannot be pooled with A and B. Missing published results are not imputed. (E) All nine metrics, averaged over defined pairs, with sample counts. CLB averages linking accuracy (LNK) and the biological score BIO(0); CT, complete tracks; TF, track fraction; BC(0), exact-frame division F1; CCA, cell-cycle accuracy; TRA, tracking accuracy; DET, detection accuracy. Bold indicates the higher mean at four-decimal precision. Ultrack's separate CTB endpoint remains in the comparison workbook and is not substituted for CLB. The accompanying audit records frame coverage, input configuration, model hashes and valid scores for every sequence.

## Example usage

```bash
bfs-figures supp-figure-7
```
"""

from bfs_figures.library.related_supplements import render


def main():
    return str(render(7, __file__))
