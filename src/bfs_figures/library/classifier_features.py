"""Split classifier features into those that read the mask geometry and those that do not.

Every variant in the preprocessing ablation is measured through masks that came from the
fully preprocessed (denoised) stack, so any feature that encodes the mask itself, its size,
shape, position, boundary or neighbours, is identical or nearly identical across variants.
It lets a classifier on raw features recover what only the denoised stack knows. Only
intensity statistics and texture are read from each variant's own pixels.

The rules fail closed: a name no rule recognises is dropped and reported, never kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

KEY_COLUMNS = ("scene_id", "timepoint", "object_id")
KEEP_KEY = "key"
KEEP_INTENSITY = "intensity"
KEEP_TEXTURE = "texture"

# First match wins, so the boundary- and size-coupled intensity rules must precede the
# plain intensity rule. Patterns run on the lower-cased name.
_RULES: tuple[tuple[str, str, str], ...] = (
    (
        "bbox",
        r"boundingbox|(^|_)bbox",
        "bounding box of the mask",
    ),
    (
        "position",
        r"(^|_)center_|centroid|location_|(^|_)center(_|$)",
        "object position inside the volume",
    ),
    (
        "neighbours",
        r"neighbo|closestdistance|touching",
        "layout of neighbouring masks",
    ),
    (
        "boundary_intensity",
        r"intensity_.*edge|massdisplacement",
        "intensity on the mask boundary, or centroid versus mask centre",
    ),
    (
        "size_coupled_intensity",
        r"integratedintensity",
        "intensity summed over the mask, equal to mean intensity times volume",
    ),
    (
        "shape",
        r"volume|surfacearea|axislength|equivalentdiameter|filledarea|convexarea|solidity"
        r"|extent|sphericity|feret|zernike|compactness|eccentricity|perimeter|orientation"
        r"|eulernumber|elongation|flatness|(^|_)area|(^|_)voxels(_|$)",
        "size or shape of the mask",
    ),
    (
        KEEP_TEXTURE,
        r"angularsecondmoment|contrast|correlation|differenceentropy|differencevariance"
        r"|(^|_)entropy|(^|_)variance|infomeas|inversedifferencemoment|sumaverage|sumentropy"
        r"|sumvariance|sumofsquares|gabor|granularity",
        "texture measured on the variant's own pixels",
    ),
    (
        KEEP_INTENSITY,
        r"intensity_(mean|std|mad|median|lowerquartile|upperquartile|min|max)"
        r"|(^|_)int_(mean|std)",
        "intensity statistic measured on the variant's own pixels",
    ),
)
_COMPILED = tuple((cat, re.compile(pat), why) for cat, pat, why in _RULES)
KEPT_CATEGORIES = frozenset({KEEP_KEY, KEEP_INTENSITY, KEEP_TEXTURE})


@dataclass(frozen=True)
class FeatureVerdict:
    feature: str
    category: str
    keep: bool
    reason: str


def classify_feature(name: str) -> FeatureVerdict:
    """Return the verdict for one feature name; unrecognised names are dropped."""
    if name in KEY_COLUMNS:
        return FeatureVerdict(name, KEEP_KEY, True, "join key, not a feature")
    lowered = name.lower()
    for category, pattern, why in _COMPILED:
        if pattern.search(lowered):
            return FeatureVerdict(name, category, category in KEPT_CATEGORIES, why)
    return FeatureVerdict(name, "unrecognised", False, "no rule matches; dropped (fail closed)")


def classify_features(names) -> pd.DataFrame:
    """One row per feature: category, keep flag and reason, in the order given."""
    rows = [classify_feature(str(n)) for n in names]
    return pd.DataFrame(rows, columns=["feature", "category", "keep", "reason"])


def intensity_texture_columns(columns) -> list[str]:
    """The join keys plus every column safe to compare across preprocessing variants."""
    verdicts = classify_features(columns)
    return verdicts.loc[verdicts["keep"], "feature"].tolist()
