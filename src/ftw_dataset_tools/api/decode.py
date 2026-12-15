"""Derived DECODE label layers (field boundary and distance to boundary).

DECODE (Waldner et al. 2021, "Detect, Consolidate, Delineate: Scalable Mapping
of Field Boundaries Using Satellite Images", Remote Sensing 13(11):2197) trains a
multi-task network with three targets: field extent, field boundary, and
distance to the field boundary.

The field extent target is the existing ``semantic_2_class`` mask. The other two
are *derived* from it rather than rasterized from vectors, so this module holds
the array-level derivations. Both are ports of the reference implementation used
for the FTW bakeoff, kept deliberately close to it so pre-generated rasters match
what that code computes on the fly:
https://github.com/fieldsoftheworld/ftw-prue/blob/main/decode/data_module.py

The derivation relies on adjacent fields being separated in the source mask.
``create-masks`` burns the boundary lines into the non-3-class masks as
background (see ``_rasterize_mask``), so two touching fields are already split by
a one-pixel background line and each ends up with its own closed boundary ring.
"""

from __future__ import annotations

import numpy as np

# scipy is imported inside the functions that need it: this module is reachable
# from every `ftwd` invocation via masks.py -> commands, and an eager import
# adds ~0.5s to CLI startup for commands that never touch masks.

# Value 3 in the 2-class mask is unknown: outside the label extent, or unlabelled in
# a presence-only dataset. It is neither field nor background, so the derivations
# carry it through instead of reading it as background.
UNKNOWN_CLASS = 3
# The boundary layer marks unknown pixels with the same value.
BOUNDARY_UNKNOWN_VALUE = UNKNOWN_CLASS


def boundary_from_mask(mask: np.ndarray) -> np.ndarray:
    """
    Derive the DECODE field-boundary layer from a semantic mask.

    A pixel is a boundary when it is a field pixel with a background pixel in its 3x3
    neighbourhood, which marks the inner one-pixel ring of every field.

    The filter uses scipy's default ``reflect`` mode, so a field running off the
    edge of the chip gets no boundary along that edge - the chip border is not a
    field border. The same holds for unknown pixels: a field next to unknown (3) is
    not on a boundary there, since nothing says the field ends. Unknown pixels
    themselves come out as ``BOUNDARY_UNKNOWN_VALUE``.

    Args:
        mask: 2D label array (0 background, >0 field except 3 unknown)

    Returns:
        2D uint8 array, 1 on field boundaries, 0 elsewhere, 3 where ``mask`` is unknown
    """
    from scipy import ndimage

    field = (mask > 0) & (mask != UNKNOWN_CLASS)
    near_background = ndimage.maximum_filter((mask == 0).astype(np.uint8), size=3)
    result = (field & (near_background > 0)).astype(np.uint8)
    result[mask == UNKNOWN_CLASS] = BOUNDARY_UNKNOWN_VALUE
    return result


def distance_from_mask(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Derive the DECODE distance-to-boundary layer from a semantic mask.

    Each field pixel gets its Euclidean distance to the nearest background pixel,
    normalized by the largest such distance in the chip so values land in [0, 1].

    That normalization is per chip, which is what DECODE trains against - the loss
    and the downstream watershed only compare values within a single chip. It does
    mean the stored values are not comparable *between* chips, so the unnormalized
    maximum is returned as well and gets written into the raster tags, making the
    scaling invertible.

    Unknown pixels (3) are NaN in the result and are not background: the distance is
    to the nearest known background pixel, so the edge of an unknown area does not
    count as a field edge. In a chip with unknown pixels but no background at all (as
    in most presence-only chips) every field pixel gets 1.0.

    Args:
        mask: 2D label array (0 background, >0 field except 3 unknown)

    Returns:
        Tuple of (2D float32 array in [0, 1], NaN where unknown; maximum distance in
        pixels before normalization, over known pixels; 0.0 when the chip contains no
        field pixels)
    """
    from scipy import ndimage

    unknown = mask == UNKNOWN_CLASS
    # Everything but known background is "foreground" for the transform.
    distance = ndimage.distance_transform_edt(mask != 0)
    if unknown.any() and not (mask == 0).any():
        # No background to measure from (scipy then measures from the array corner):
        # every field pixel is as far from one as it gets.
        distance = (mask > 0).astype(np.float64)
    distance[unknown] = 0.0

    max_distance = float(distance.max())
    if max_distance > 0:
        distance = distance / max_distance

    distance = distance.astype(np.float32)
    distance[unknown] = np.nan
    return distance, max_distance
