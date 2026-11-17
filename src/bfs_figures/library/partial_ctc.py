"""Division recall from exact reference-marker overlaps and CTC lineage rows."""

from collections import Counter, defaultdict

import pandas as pd


def division_scores(overlaps, reference, prediction):
    """Apply py-ctcmetrics' strict-majority, unique-parent/child matching rule."""
    mapping = defaultdict(dict)
    for (frame, label), group in overlaps.groupby(["frame", "reference_label"]):
        total = int(group.reference_voxels.iloc[0])
        if int(group.overlap_voxels.sum()) != total:
            raise ValueError("Marker overlap counts do not sum to its voxel count")
        hits = group[(group.result_label > 0) & (2 * group.overlap_voxels > total)]
        if len(hits) > 1:
            raise ValueError("A reference marker cannot have two majority matches")
        if len(hits):
            mapping[int(frame)][int(label)] = int(hits.result_label.iloc[0])
    ref = {int(row[0]): tuple(map(int, row[1:])) for row in reference}
    pred = {int(row[0]): tuple(map(int, row[1:])) for row in prediction}

    def children(tracks):
        result = defaultdict(list)
        for label, (_, _, parent) in tracks.items():
            if parent:
                result[parent].append(label)
        return result

    rc, pc = children(ref), children(pred)
    rd = [label for label, kids in rc.items() if len(kids) > 1]
    pd_ids = [label for label, kids in pc.items() if len(kids) > 1]
    unique = {f: Counter(m.values()) for f, m in mapping.items()}
    results, details = [], []
    for tolerance in range(4):
        matches = []
        for mother in rd:
            end_ref = ref[mother][1]
            found = []
            for proposed in pd_ids:
                end_pred = pred[proposed][1]
                if abs(end_ref - end_pred) > tolerance or len(rc[mother]) != len(pc[proposed]):
                    continue
                f = min(end_ref, end_pred)
                if mapping[f].get(mother) != proposed or unique.get(f, {}).get(proposed) != 1:
                    continue
                matched_children = set()
                for child_ref in rc[mother]:
                    for child_pred in pc[proposed]:
                        start_ref, start_pred = ref[child_ref][0], pred[child_pred][0]
                        if abs(start_ref - start_pred) > tolerance:
                            continue
                        f = max(start_ref, start_pred)
                        if (
                            mapping[f].get(child_ref) == child_pred
                            and unique.get(f, {}).get(child_pred) == 1
                        ):
                            matched_children.add(child_pred)
                            break
                if len(matched_children) == len(rc[mother]):
                    matches.append((mother, proposed))
                    found.append(proposed)
            details.append(
                dict(
                    reference_mother=mother,
                    frame=end_ref,
                    tolerance=tolerance,
                    matched=bool(found),
                    prediction_mothers=",".join(map(str, found)),
                )
            )
        tp, fn = len(matches), len(rd) - len(matches)
        results.append(
            dict(
                tolerance=tolerance, passed=tp, total=len(rd), missed=fn, percent=100 * tp / len(rd)
            )
        )
    return pd.DataFrame(results), pd.DataFrame(details)
