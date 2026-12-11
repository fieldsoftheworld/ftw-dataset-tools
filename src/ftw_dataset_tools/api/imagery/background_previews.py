"""Background chips' previews at one fixed stretch (``thumbnails.BACKGROUND_STRETCH``).

The imagery stages draw every preview with a per-chip percentile stretch, which turns
a chip of open water into coloured noise. A background build
(``stages.chips.background_cells``) redraws, after the download, each quarter's preview
from its image at the fixed stretch, then the chip's overlay (its thumbnail) from the
quarter that draws it. Each redrawn preview's ``thumbnail`` asset gets ``ftw:preview_stretch``
and its new ``file:size`` (and ``file:checksum`` when it had one), so a rerun skips the
previews already redrawn.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ftw_dataset_tools.api.assets import multihash_sha256
from ftw_dataset_tools.api.imagery.catalog_ops import iter_chip_dirs
from ftw_dataset_tools.api.imagery.thumbnails import (
    BACKGROUND_STRETCH,
    PREVIEW_SUFFIX,
    REFERENCE_MASK_SUFFIX,
    ThumbnailError,
    generate_overlay_thumbnail,
    generate_thumbnail,
)
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from pathlib import Path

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


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _mark(asset: dict, path: Path) -> None:
    """Record the stretch and the file's size (and checksum, if the asset had one)."""
    asset[STRETCH_FIELD] = STRETCH_VALUE
    asset["file:size"] = path.stat().st_size
    if "file:checksum" in asset:
        asset["file:checksum"] = multihash_sha256(path)


def _restretch_child(child_path: Path, chip_dir: Path) -> bool:
    """Redraw one imagery child item's preview at the fixed stretch; whether it did."""
    doc = _read(child_path)
    assets = doc.get("assets") or {}
    thumb, image = assets.get("thumbnail"), assets.get("image")
    if not thumb or not image or thumb.get(STRETCH_FIELD) == STRETCH_VALUE:
        return False
    preview = chip_dir / str(thumb["href"]).removeprefix("./")
    tif = chip_dir / str(image["href"]).removeprefix("./")
    if not tif.is_file():
        return False
    generate_thumbnail(tif, preview, stretch=BACKGROUND_STRETCH)
    _mark(thumb, preview)
    _write(child_path, doc)
    return True


def _restretch_overlay(chip_dir: Path, item_path: Path, force: bool) -> bool:
    """Redraw the chip's overlay from its preview slot's (fixed-stretch) preview."""
    doc = _read(item_path)
    thumb = (doc.get("assets") or {}).get("thumbnail")
    if not thumb or (thumb.get(STRETCH_FIELD) == STRETCH_VALUE and not force):
        return False
    slot = thumb.get("ftw:preview_slot")
    target = chip_dir / str(thumb["href"]).removeprefix("./")
    base = chip_dir / f"{doc['id']}_{slot}_image_s2{PREVIEW_SUFFIX}"
    mask = chip_dir / f"{doc['id']}{REFERENCE_MASK_SUFFIX}"
    if not slot or not base.is_file():
        return False
    if target != base:  # the overlay; a plain preview was redrawn with its child
        if not mask.is_file():
            return False
        generate_overlay_thumbnail(base, mask, target)
    _mark(thumb, target)
    _write(item_path, doc)
    return True


def restretch_chip(chip_dir: Path) -> tuple[int, bool]:
    """Redraw one chip's previews; ``(previews redrawn, overlay redrawn)``."""
    item_path = chip_dir / f"{chip_dir.name}.json"
    if not item_path.is_file():
        return 0, False
    children = sorted(chip_dir.glob(f"{chip_dir.name}_*_s2.json"))
    redrawn = sum(_restretch_child(child, chip_dir) for child in children)
    return redrawn, _restretch_overlay(chip_dir, item_path, force=redrawn > 0)


def restretch_background_previews(output_dir: Path, *, workers: int = 8) -> RestretchResult:
    """Redraw every chip's previews of a background build at the fixed stretch."""
    result = RestretchResult()
    chip_dirs = list(iter_chip_dirs(output_dir))

    def one(chip_dir: Path) -> tuple[int, bool] | None:
        try:
            return restretch_chip(chip_dir)
        except (ThumbnailError, OSError, ValueError, KeyError) as err:
            logger.warning(f"{chip_dir.name}: preview not redrawn at the fixed stretch ({err})")
            return None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for outcome in pool.map(one, chip_dirs):
            result.chips += 1
            if outcome is None:
                result.failed += 1
                continue
            result.previews += outcome[0]
            result.overlays += int(outcome[1])
    return result
