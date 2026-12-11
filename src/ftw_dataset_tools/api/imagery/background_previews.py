"""Background chips' previews at one fixed stretch (``thumbnails.BACKGROUND_STRETCH``).

The imagery stages draw every preview with a per-chip percentile stretch, which turns
a chip of open water into coloured noise. For a background collection (``ftw:background``
on its collection), :func:`~ftw_dataset_tools.api.imagery.download_workflow.download_imagery_for_catalog`
redraws, after the download, each imagery slot's preview from its local image at the
fixed stretch, then the chip's thumbnail (its overlay) from the slot that draws it, once
that slot's preview is redrawn. Each redrawn ``thumbnail`` asset gets
``ftw:preview_stretch: fixed`` and its new ``file:size`` (and ``file:checksum`` when it
had one), so a rerun skips what is already redrawn. A slot without a local image (a
scene previewed from the remote COG) keeps its preview, and so does a thumbnail drawn
from it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ftw_dataset_tools.api.assets import multihash_sha256
from ftw_dataset_tools.api.imagery.catalog_ops import iter_chip_dirs
from ftw_dataset_tools.api.imagery.parallel import DEFAULT_WORKERS, run_in_parallel
from ftw_dataset_tools.api.imagery.thumbnails import (
    BACKGROUND_STRETCH,
    PREVIEW_SUFFIX,
    REFERENCE_MASK_SUFFIX,
    ThumbnailError,
    generate_overlay_thumbnail,
    generate_thumbnail,
)
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.stac_items import write_text_atomic

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

    from ftw_dataset_tools.api.imagery.parallel import ParallelOutcome

logger = get_logger(__name__)

#: Field on a ``thumbnail`` asset drawn at the fixed stretch.
STRETCH_FIELD = "ftw:preview_stretch"
STRETCH_VALUE = "fixed"


@dataclass
class RestretchResult:
    chips: int = 0
    previews: int = 0
    overlays: int = 0
    failed: int = 0
    no_mask: int = 0


@dataclass(frozen=True)
class ChipRestretch:
    """What one chip's redraw did."""

    previews: int = 0
    overlay: bool = False
    no_mask: bool = False


def is_background_collection(catalog_dir: Path) -> bool:
    """Whether the collection at ``catalog_dir`` is a background collection."""
    path = catalog_dir / "collection.json"
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("ftw:background"))


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, doc: dict) -> None:
    write_text_atomic(path, json.dumps(doc, indent=2) + "\n")


def _mark(asset: dict, path: Path) -> None:
    """Record the stretch and the file's size (and checksum, if the asset had one)."""
    asset[STRETCH_FIELD] = STRETCH_VALUE
    asset["file:size"] = path.stat().st_size
    if "file:checksum" in asset:
        asset["file:checksum"] = multihash_sha256(path)


def _is_fixed(asset: dict | None) -> bool:
    return bool(asset) and asset.get(STRETCH_FIELD) == STRETCH_VALUE


def _restretch_child(child_path: Path, chip_dir: Path) -> bool:
    """Redraw one imagery child item's preview at the fixed stretch; whether it did."""
    doc = _read(child_path)
    assets = doc.get("assets") or {}
    thumb, image = assets.get("thumbnail"), assets.get("image")
    if not thumb or not image or _is_fixed(thumb):
        return False
    tif = chip_dir / str(image["href"]).removeprefix("./")
    if not tif.is_file():
        return False
    preview = chip_dir / str(thumb["href"]).removeprefix("./")
    generate_thumbnail(tif, preview, stretch=BACKGROUND_STRETCH)
    _mark(thumb, preview)
    _write(child_path, doc)
    return True


def _slot_is_fixed(chip_dir: Path, chip_id: str, slot: str) -> bool:
    child = chip_dir / f"{chip_id}_{slot}_s2.json"
    return child.is_file() and _is_fixed((_read(child).get("assets") or {}).get("thumbnail"))


def _restretch_thumbnail(chip_dir: Path, item_path: Path, force: bool) -> tuple[bool, bool]:
    """Redraw the chip's thumbnail from its slot's fixed-stretch preview.

    Returns ``(redrawn, mask missing)``. Only once the slot's own preview is redrawn,
    so a thumbnail is never marked fixed while drawn from a percentile preview.
    """
    doc = _read(item_path)
    thumb = (doc.get("assets") or {}).get("thumbnail")
    slot = (thumb or {}).get("ftw:preview_slot")
    if not thumb or not slot or (_is_fixed(thumb) and not force):
        return False, False
    if not _slot_is_fixed(chip_dir, doc["id"], slot):
        return False, False
    base = chip_dir / f"{doc['id']}_{slot}_image_s2{PREVIEW_SUFFIX}"
    target = chip_dir / str(thumb["href"]).removeprefix("./")
    if target != base:  # the overlay; a plain preview was redrawn with its slot
        mask = chip_dir / f"{doc['id']}{REFERENCE_MASK_SUFFIX}"
        if not mask.is_file():
            return False, True
        generate_overlay_thumbnail(base, mask, target)
    _mark(thumb, target)
    _write(item_path, doc)
    return True, False


def restretch_chip(chip_dir: Path) -> ChipRestretch:
    """Redraw one chip's previews and its thumbnail at the fixed stretch."""
    item_path = chip_dir / f"{chip_dir.name}.json"
    if not item_path.is_file():
        return ChipRestretch()
    children = sorted(chip_dir.glob(f"{chip_dir.name}_*_s2.json"))
    redrawn = sum(_restretch_child(child, chip_dir) for child in children)
    overlay, no_mask = _restretch_thumbnail(chip_dir, item_path, force=redrawn > 0)
    return ChipRestretch(redrawn, overlay, no_mask)


def restretch_background_previews(
    catalog_dir: Path,
    *,
    workers: int = DEFAULT_WORKERS,
    chip_item_ids: Collection[str] | None = None,
) -> RestretchResult:
    """Redraw the previews of every chip (or of ``chip_item_ids``) at the fixed stretch."""
    result = RestretchResult()
    chip_dirs = [
        d for d in iter_chip_dirs(catalog_dir) if chip_item_ids is None or d.name in chip_item_ids
    ]

    def apply(outcome: ParallelOutcome[Path, ChipRestretch]) -> None:
        result.chips += 1
        if outcome.error is not None:
            if not isinstance(outcome.error, ThumbnailError | OSError | ValueError | KeyError):
                raise outcome.error
            result.failed += 1
            logger.warning(f"{outcome.task.name}: previews not redrawn ({outcome.error})")
            return
        done = outcome.value or ChipRestretch()
        result.previews += done.previews
        result.overlays += int(done.overlay)
        if done.no_mask:
            result.no_mask += 1
            logger.warning(f"{outcome.task.name}: no mask to draw its overlay from")

    run_in_parallel(chip_dirs, work=restretch_chip, apply=apply, workers=workers)
    return result
