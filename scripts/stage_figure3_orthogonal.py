"""Stage native Figure 3 sections with complete selected-cell orthogonal extents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from render_figure2_orthogonal_preview import digest, local, read_sections, window
from scipy import ndimage
from score_matched_benchmark import read


def source_and_labels(root, record):
    sources = receipt_sources(root, record)
    return sources, eligible_labels(record, sources)


def receipt_sources(root, record):
    """The six section sources of one scene from the study layers and scoring receipts."""
    rid = record["id"]
    sources = {}
    for key, layer in [("raw", "caax_raw"), ("restored", "caax_denoised")]:
        p = local(record["layers"][layer]["path"])
        sources[key] = dict(path=str(p), sha256=digest(p))
    p = local(record["layers"]["reference"]["path"])
    sources["comparison"] = dict(
        path=str(p),
        sha256=digest(p),
        model="fine-tuned cpdino",
        cellprob="not recorded in historical receipt",
    )
    for key, model, condition in [
        ("raw_pred", "cpsam", "raw"),
        ("restored_pred", "cpsam", "restored"),
        ("new_cpdino", "cpdino", "restored"),
    ]:
        p = (
            root
            / "analysis/cases"
            / rid
            / model
            / condition
            / "cell_by_nuclei_expand/complete.json"
        )
        score = json.loads(p.read_text())
        path = local(score["prediction_path"])
        assert digest(path) == score["prediction_sha256"]
        assert score["reference_sha256"] == sources["comparison"]["sha256"]
        sources[key] = dict(
            path=str(path),
            sha256=score["prediction_sha256"],
            model="fine-tuned " + model,
            input=condition,
            cellprob=-6,
            scoring_receipt=str(p),
            scoring_receipt_sha256=digest(p),
        )
    return sources


def eligible_labels(record, sources):
    """Every label source read whole, with only its scoring-eligible labels kept."""
    labels = {k: read(v["path"]) for k, v in sources.items() if k not in ("raw", "restored")}
    for v in labels.values():
        assert list(v.shape) == record["shape_zyx"]
    # Keep the same eligible labels as the full-volume scoring caches. Original IDs persist.
    for key in labels:
        # Prediction eligibility is computed in 3D, including the native XY border rule.
        from score_matched_benchmark import keep_ids

        eligible = keep_ids(labels[key])
        lut = np.zeros(int(labels[key].max()) + 1, dtype=labels[key].dtype)
        lut[eligible] = eligible
        labels[key] = lut[labels[key]]
        sources[key]["eligible_labels"] = eligible.tolist()
    return labels


def select(record, labels):
    ref = labels["comparison"]
    shape, spacing = record["shape_zyx"], record["spacing_zyx_um"]
    footprint = ndimage.binary_closing(np.any(ref > 0, axis=0), iterations=6)
    connected, _ = ndimage.label(footprint)
    counts = np.bincount(connected.ravel())
    counts[0] = 0
    biggest = int(counts.argmax())
    ysl, xsl = ndimage.find_objects(connected)[biggest - 1]
    # All-Z reference footprint rather than a slab maximum projection supplies the bounds.
    crop = []
    for sl, length in zip((ysl, xsl), shape[1:], strict=True):
        margin = int(np.ceil((sl.stop - sl.start) * 0.1))
        crop.extend([max(0, sl.start - margin), min(length, sl.stop + margin)])
    objects = {key: ndimage.find_objects(volume) for key, volume in labels.items()}
    sections = []
    for depth in (15, 45, 75, 95):
        z = round(depth / spacing[0])
        plane = ref[z]
        ids, areas = np.unique(plane[ysl, xsl], return_counts=True)
        ids = ids[(ids > 0) & (areas >= 80)]
        centers = np.asarray(ndimage.center_of_mass(plane > 0, labels=plane, index=ids))
        target = np.array(
            [ysl.start + 0.25 * (ysl.stop - ysl.start), xsl.start + 0.47 * (xsl.stop - xsl.start)]
        )
        chosen = int(np.argmin(np.square(centers - target).sum(1)))
        label_id = int(ids[chosen])
        # Pick an actual voxel of this label nearest its centroid, not an empty centroid hole.
        coords = np.argwhere(plane == label_id)
        y, x = coords[np.argmin(np.square(coords - centers[chosen]).sum(1))]
        bounds = [
            list(window(int(v), round(25 / s), length))
            for v, s, length in zip((z, y, x), spacing, shape, strict=True)
        ]
        included = {}
        for key, volume in labels.items():
            lid = int(volume[z, y, x])
            included[key] = lid
            if lid:
                for axis, sl in enumerate(objects[key][lid - 1]):
                    margin = round(5 / spacing[axis])
                    bounds[axis][0] = min(bounds[axis][0], max(0, sl.start - margin))
                    bounds[axis][1] = max(bounds[axis][1], min(shape[axis], sl.stop + margin))
        sections.append(
            dict(
                z=int(z),
                y=int(y),
                x=int(x),
                selected_reference_label=label_id,
                centered_labels=included,
                crop_zyx=[v for pair in bounds for v in pair],
                selection="Reference-plane cell nearest fixed 25% height/47% width "
                "of main colony; no prediction agreement used. Shared 50-um windows "
                "expand to include whole centered labels in all compared masks, "
                "with 5-um margins, bounded by the saved acquisition.",
            )
        )
    return crop, sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/figure3_matched_review"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = json.loads((args.root / "study.json").read_text())
    meta = dict(schema_version=1, study_sha256=digest(args.root / "study.json"), powers={})
    for power, rid in [("high", "F3-H-S00"), ("low", "F3-L-S00")]:
        record = next(r for r in study["figure3"]["records"] if r["id"] == rid)
        sources, labels = source_and_labels(args.root, record)
        meta["powers"][power] = stage_power(args.output, power, record, sources, labels)
        (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        del labels
    print("All native sections saved losslessly and source hashes verified.", flush=True)


def stage_power(output, power, record, sources, labels):
    """Write ``<power>_sections.npz`` for one scene; return its metadata.json entry."""
    rid = record["id"]
    crop, sections = select(record, labels)
    views = {}
    for key, source in sources.items():
        if key in labels:
            a = labels[key]
            views[key] = []
            for s in sections:
                z0, z1, y0, y1, x0, x1 = s["crop_zyx"]
                z, y, x = s["z"], s["y"], s["x"]
                views[key].append(
                    dict(
                        xy=a[z].copy(),
                        xz=a[z0:z1, y, x0:x1].copy(),
                        yz=a[z0:z1, y0:y1, x].copy(),
                    )
                )
        else:
            views[key] = read_sections(local(source["path"]), sections, record["shape_zyx"])
    arrays = {
        f"{key}_{i}_{view}": a
        for key, ss in views.items()
        for i, s in enumerate(ss)
        for view, a in s.items()
    }
    path = output / f"{power}_sections.npz"
    np.savez_compressed(path, **arrays)
    with np.load(path) as saved:
        assert all(np.array_equal(v, saved[k]) for k, v in arrays.items())
    limits = {
        k: np.percentile(np.stack([s["xy"] for s in views[k]]), [1, 99.7]).tolist()
        for k in ("raw", "restored")
    }
    info = dict(
        scene=rid,
        spacing_zyx_um=record["spacing_zyx_um"],
        shape_zyx=record["shape_zyx"],
        irradiance_mW_cm2=record["irradiance_mW_cm2"],
        wavelength_nm=488,
        xy_crop_y0_y1_x0_x1=crop,
        sections=sections,
        sources=sources,
        image_limits=limits,
        selection="Same S00 as prior Figure 3; fixed 15/45/75/95 um planes. "
        "Main-colony XY crop from full-depth reference footprint plus 10% margin.",
        contours="Native single-plane label boundaries; no projection.",
        scoring_reference="Fixed historical fine-tuned cpdino; unchanged",
        harmonization="cell_by_nuclei_expand",
    )
    print("Staged", rid, path.stat().st_size, "bytes", crop, flush=True)
    return dict(asset=path.name, asset_sha256=digest(path), metadata=info)


if __name__ == "__main__":
    main()
