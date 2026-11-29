"""The chip preview: which imagery slot drew it, and the ``thumbnail`` asset.

When a slot draws the preview, the slot is recorded on the thumbnail asset
(``ftw:preview_slot``) and read back from there, so no path has to guess the
preview's source from the files on disk. A scene preview (planting, else harvest)
wins over a mosaic's. Of the quarters, Q3 draws it unless its nodata is at least
``PREVIEW_QUARTER_TOLERANCE_PCT`` points above the clearest quarter's, so a chip whose
Q3 mosaic is mostly empty is not previewed black. Then the clearest quarter draws it,
ties going to ``QUARTER_PREVIEW_ORDER``.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import pystac

from ftw_dataset_tools.api.assets import add_file_info
from ftw_dataset_tools.api.imagery.nodata_analysis import image_nodata_pct
from ftw_dataset_tools.api.imagery.slots import (
    MOSAIC_SLOTS,
    QUARTER_PREVIEW_ORDER,
    THUMBNAIL_SLOTS,
    image_filename,
    quarter_nodata_property,
    slot_title,
)
from ftw_dataset_tools.api.imagery.thumbnails import (
    PREVIEW_MEDIA_TYPE,
    PREVIEW_SUFFIX,
    REFERENCE_MASK_SUFFIX,
    ThumbnailError,
    generate_overlay_thumbnail,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

__all__ = [
    "PREVIEW_QUARTER_TOLERANCE_PCT",
    "PREVIEW_SLOT_FIELD",
    "best_slot_preview",
    "existing_preview",
    "preview_slot",
    "quarter_nodata",
    "redraw_chip_preview",
    "refresh_chip_preview",
    "set_thumbnail",
    "takes_preview",
]

#: Percentage points of nodata by which Q3 must be worse than the clearest quarter
#: before the chip preview moves off it. Strict "least nodata" would move a third of
#: some datasets' previews for differences under one point.
PREVIEW_QUARTER_TOLERANCE_PCT = 10

#: Thumbnail asset field naming the slot the chip preview was drawn from.
PREVIEW_SLOT_FIELD = "ftw:preview_slot"

OVERLAY_TITLE = "Chip preview with field overlay"


def existing_preview(chip_dir: Path, stem: str) -> Path | None:
    """``{stem}.webp``, if it is on disk."""
    path = chip_dir / f"{stem}{PREVIEW_SUFFIX}"
    return path if path.exists() else None


def quarter_nodata(
    properties: Mapping | None, chip_dir: Path, chip_id: str, slot: str
) -> float | None:
    """A quarter's nodata percentage: as the chip item records it, else measured.

    Measured from the quarter's clipped image on disk, and only with ``properties``
    given. None when neither is available.
    """
    if properties is None:
        return None
    value = properties.get(quarter_nodata_property(slot))
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return image_nodata_pct(chip_dir / image_filename(chip_id, slot))


def _slot_rank(
    slot: str, properties: Mapping | None, chip_dir: Path, chip_id: str
) -> tuple[float, int]:
    """Sort key, best first: a scene, then the quarters by nodata (unknown last), then order.

    Q3 counts ``PREVIEW_QUARTER_TOLERANCE_PCT`` points clearer than it is, and loses an
    exact tie at that margin, so it gives way only when at least that much worse.
    """
    order = THUMBNAIL_SLOTS.index(slot)
    if slot not in MOSAIC_SLOTS:
        return (-math.inf, order)
    nodata = quarter_nodata(properties, chip_dir, chip_id, slot)
    if nodata is None:
        return (math.inf, order)
    # Rounded so float error can't decide the margin: 10.1 - 10 must equal 0.1.
    if slot == QUARTER_PREVIEW_ORDER[0]:
        return (round(nodata - PREVIEW_QUARTER_TOLERANCE_PCT, 6), len(THUMBNAIL_SLOTS))
    return (round(nodata, 6), order)


def best_slot_preview(
    chip_dir: Path, chip_id: str, properties: Mapping | None = None
) -> str | None:
    """The best of ``THUMBNAIL_SLOTS`` with its own preview image on disk.

    A scene first; else Q3 unless the clearest quarter beats it by
    ``PREVIEW_QUARTER_TOLERANCE_PCT`` points or more (see :func:`_slot_rank`), nodata read from the chip item's
    ``properties`` or measured (see :func:`quarter_nodata`). Without ``properties``
    the quarters rank in ``QUARTER_PREVIEW_ORDER``, with nothing measured.
    """
    available = [
        s for s in THUMBNAIL_SLOTS if existing_preview(chip_dir, f"{chip_id}_{s}_image_s2")
    ]
    if not available:
        return None
    return min(available, key=lambda s: _slot_rank(s, properties, chip_dir, chip_id))


def preview_slot(item: pystac.Item, chip_dir: Path) -> str | None:
    """The slot the chip preview was drawn from, or None when the chip has none.

    Read from the item's thumbnail asset, else from the item JSON on disk (a rebuilt
    item starts without assets). A preview with no recorded slot predates the record;
    older ftwd drew those from a scene, so it counts as the planting scene's (the JPEG
    catalogs ``convert-previews`` converts all predate it). With no
    preview recorded at all, it is the best slot preview on disk.
    """
    thumbnail = item.assets.get("thumbnail")
    if thumbnail is not None:
        return thumbnail.extra_fields.get(PREVIEW_SLOT_FIELD, THUMBNAIL_SLOTS[0])
    on_disk = chip_dir / f"{item.id}.json"
    if on_disk.exists():
        recorded = (json.loads(on_disk.read_text()).get("assets") or {}).get("thumbnail")
        if recorded is not None:
            return recorded.get(PREVIEW_SLOT_FIELD, THUMBNAIL_SLOTS[0])
    if existing_preview(chip_dir, f"{item.id}_overlay") is not None:
        return THUMBNAIL_SLOTS[0]
    return best_slot_preview(chip_dir, item.id, item.properties)


def takes_preview(item: pystac.Item, chip_dir: Path, slot: str) -> bool:
    """Whether a new preview of ``slot`` replaces the chip's current one."""
    if slot not in THUMBNAIL_SLOTS:
        return False
    current = preview_slot(item, chip_dir)
    if current is None or current == slot:
        return True
    rank = _slot_rank(slot, item.properties, chip_dir, item.id)
    return rank <= _slot_rank(current, item.properties, chip_dir, item.id)


def refresh_chip_preview(
    item: pystac.Item,
    chip_dir: Path,
    slot: str | None = None,
    *,
    redraw: bool = False,
    checksums: bool = False,
) -> str | None:
    """Set the chip's ``thumbnail`` asset, recording the slot it comes from.

    ``slot`` is the slot whose preview it now is; None keeps the current
    :func:`preview_slot`. With ``redraw`` the field overlay is first drawn afresh
    from that slot's preview and the chip's reference mask (or removed, when it
    cannot be drawn). The overlay is preferred; the slot's plain preview is the
    fallback.

    Returns:
        The preview slot, or None when the chip has no preview (and no thumbnail).
    """
    slot = slot or preview_slot(item, chip_dir)
    item.assets.pop("thumbnail", None)
    if slot is None:
        return None
    base = existing_preview(chip_dir, f"{item.id}_{slot}_image_s2")
    if redraw and base is not None:
        _redraw_overlay(chip_dir, item.id, base)
    # The overlay beats the plain preview.
    target = existing_preview(chip_dir, f"{item.id}_overlay") or base
    if target is None:
        return None
    set_thumbnail(item, slot, target, checksums=checksums)
    return slot


def set_thumbnail(
    item: pystac.Item,
    slot: str,
    target: Path,
    *,
    file_info_from: Path | None = None,
    checksums: bool = False,
) -> None:
    """Point the ``thumbnail`` asset at ``target``: the overlay or ``slot``'s plain preview.

    ``file_info_from`` reads the size (and checksum) from another file with the same
    content, for an overlay drawn to a temporary file that is moved into place after.
    """
    is_overlay = target.stem == f"{item.id}_overlay"
    asset = pystac.Asset(
        href=f"./{target.name}",
        media_type=PREVIEW_MEDIA_TYPE,
        title=OVERLAY_TITLE if is_overlay else f"Chip preview ({slot_title(slot).lower()})",
        roles=["thumbnail"],
        extra_fields={PREVIEW_SLOT_FIELD: slot},
    )
    item.add_asset("thumbnail", asset)
    add_file_info(asset, file_info_from or target, checksum=checksums)


def redraw_chip_preview(
    item: pystac.Item, chip_dir: Path, *, checksums: bool = False
) -> str | None:
    """Draw the chip preview afresh from the best slot preview left on disk.

    For when the slot that drew it is gone: removes the old overlay and thumbnail,
    then draws from the best slot that still has a preview image (see
    :func:`best_slot_preview`).
    """
    (chip_dir / f"{item.id}_overlay{PREVIEW_SUFFIX}").unlink(missing_ok=True)
    item.assets.pop("thumbnail", None)
    best = best_slot_preview(chip_dir, item.id, item.properties)
    if best is None:
        return None
    return refresh_chip_preview(item, chip_dir, best, redraw=True, checksums=checksums)


def _redraw_overlay(chip_dir: Path, chip_id: str, base: Path) -> None:
    overlay = chip_dir / f"{chip_id}_overlay{PREVIEW_SUFFIX}"
    overlay.unlink(missing_ok=True)
    mask = chip_dir / f"{chip_id}{REFERENCE_MASK_SUFFIX}"
    if not mask.exists():
        return
    try:
        generate_overlay_thumbnail(base, mask, overlay)
    except ThumbnailError:
        overlay.unlink(missing_ok=True)
