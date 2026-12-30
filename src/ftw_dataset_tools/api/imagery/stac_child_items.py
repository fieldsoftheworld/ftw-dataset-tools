"""Create child STAC items for a chip's selected imagery (seasonal scenes or quarterly mosaics).

This module provides shared logic for creating child STAC items that is used by both
the standalone `select-images` command and the `create-dataset` pipeline to ensure
identical behavior.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pystac
from pystac.extensions.projection import ProjectionExtension

from ftw_dataset_tools.api.assets import add_file_info, add_raster_bands
from ftw_dataset_tools.api.imagery.catalog_ops import (
    PROPERTIES_BY_MODE,
    has_mode_selection,
    item_window,
    normalize_imagery_properties,
    quarter_nodata_property,
    set_temporal_extent,
)
from ftw_dataset_tools.api.imagery.chip_preview import preview_slot, refresh_chip_preview
from ftw_dataset_tools.api.imagery.settings import CHILD_ITEM_BANDS
from ftw_dataset_tools.api.imagery.slots import (
    IMAGERY_SLOTS,
    MOSAIC_SLOTS,
    MOSAIC_SOURCE,
    SCENE_SLOTS,
    SLOTS_BY_MODE,
    child_item_id,
    parse_child_id,
    slot_title,
)
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.stac import MEDIA_TYPE_COG, _add_portolan_schema
from ftw_dataset_tools.api.stac_items import write_item

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ftw_dataset_tools.api.imagery.mosaic_selection import (
        MosaicSelectionResult,
        SelectedMosaic,
    )
    from ftw_dataset_tools.api.imagery.scene_selection import SceneSelectionResult, SelectedScene

__all__ = [
    "attach_existing_seasons",
    "attach_season_to_parent",
    "create_child_items_from_selection",
    "create_mosaic_child_items",
    "record_quarter_nodata",
]

SEASONS = SCENE_SLOTS

logger = get_logger(__name__)

# Links that place an item in the catalog tree; children live next to their parent
# chip item, so the parent's relative hrefs are valid for them verbatim.
_HIERARCHICAL_RELS = ("root", "parent", "collection")


def create_child_items_from_selection(
    chip_dir: Path,
    parent_item: pystac.Item,
    result: SceneSelectionResult,
    year: int,
    cloud_cover_chip: float,
    buffer_days: int,
    num_buffer_expansions: int = 3,
    buffer_expansion_size: int = 14,
) -> None:
    """Create child STAC items for planting and harvest scenes.

    Updates the parent item with FTW properties and creates child items
    with proper links and asset references.

    This is the canonical implementation used by both `select-images` command
    and `create-dataset` pipeline.

    Args:
        chip_dir: Directory containing the chip STAC items
        parent_item: Parent chip STAC item to update
        result: Scene selection result containing planting and harvest scenes
        year: Calendar year for the crop cycle
        cloud_cover_chip: Cloud cover threshold used for selection
        buffer_days: Initial buffer days used for selection
        num_buffer_expansions: Number of buffer expansions configured
        buffer_expansion_size: Days added per expansion

    Side Effects:
        - Updates and saves the parent item with FTW properties
        - Creates and saves child STAC items for planting and harvest
        - Adds ftw:planting and ftw:harvest links to parent item
    """
    # Ensure parent item has self_href set (required for saving with relative links)
    parent_path = chip_dir / f"{parent_item.id}.json"
    if parent_item.get_self_href() is None:
        parent_item.set_self_href(str(parent_path))

    # Only the scene bookkeeping is replaced; a mosaic selection on the same chip stays.
    for key in PROPERTIES_BY_MODE["scenes"]:
        parent_item.properties.pop(key, None)

    # Update parent item with FTW properties
    parent_item.properties["ftw:calendar_year"] = year
    parent_item.properties["ftw:planting_day"] = result.crop_calendar.planting_day
    parent_item.properties["ftw:harvest_day"] = result.crop_calendar.harvest_day
    parent_item.properties["ftw:stac_host"] = (result.selection_params or {}).get(
        "stac_host", "earthsearch"
    )
    parent_item.properties["ftw:cloud_cover_chip_threshold"] = cloud_cover_chip
    parent_item.properties["ftw:buffer_days"] = buffer_days
    parent_item.properties["ftw:num_buffer_expansions"] = num_buffer_expansions
    parent_item.properties["ftw:buffer_expansion_size"] = buffer_expansion_size

    # Track actual buffer used for each season
    parent_item.properties["ftw:planting_buffer_used"] = result.planting_buffer_used
    parent_item.properties["ftw:harvest_buffer_used"] = result.harvest_buffer_used
    parent_item.properties["ftw:expansions_performed"] = result.expansions_performed

    # Add cloud cover from child scenes to parent
    if result.planting_scene:
        parent_item.properties["ftw:planting_cloud_cover"] = round(
            result.planting_scene.cloud_cover, 2
        )
    if result.harvest_scene:
        parent_item.properties["ftw:harvest_cloud_cover"] = round(
            result.harvest_scene.cloud_cover, 2
        )

    _drop_previous_selection(parent_item, "scenes", chip_dir)

    # Create each season's child item, then link and mirror it onto the parent.
    # The parent is written in a finally: the FTW selection properties are already
    # set on it, and losing them because one season's child could not be written
    # would leave the chip looking unselected on the next run.
    scenes = {"planting": result.planting_scene, "harvest": result.harvest_scene}
    children: dict[str, pystac.Item] = {}
    try:
        for season in SEASONS:
            scene = scenes[season]
            if scene is None:
                continue
            child_item = _create_season_child_item(
                chip_dir=chip_dir,
                parent_item=parent_item,
                scene=scene,
                season=season,
                year=year,
            )
            children[season] = child_item
            attach_season_to_parent(parent_item, child_item, season, chip_dir=chip_dir)
    finally:
        _finish_parent(parent_item, parent_path, children, "scenes")


def _finish_parent(
    parent_item: pystac.Item, parent_path: Path, children: dict[str, pystac.Item], mode: str
) -> None:
    """Span both modes' imagery in the temporal range, record the modes, and write.

    The new children give this mode's range. The other mode's range is the parent's
    existing one, which already spans it: nothing is re-read from disk.
    """
    windows = [w for child in children.values() if (w := item_window(child)) is not None]
    other = "mosaics" if mode == "scenes" else "scenes"
    if has_mode_selection(parent_item, other) and (kept := item_window(parent_item)):
        windows.append(kept)
    set_temporal_extent(parent_item, windows)
    normalize_imagery_properties(parent_item)
    write_item(parent_item, parent_path)


def _drop_previous_selection(parent_item: pystac.Item, mode: str, chip_dir: Path) -> None:
    """Remove one mode's slot links, visual assets and downloaded-imagery assets.

    A rerun that no longer finds a scene for a slot must not leave the old one behind,
    and the image assets describe the old selection's GeoTIFFs. The other mode's
    selection on the same chip is left alone, and so is the chip preview unless one
    of this mode's slots drew it.
    """
    slots = SLOTS_BY_MODE[mode]
    rels = {f"ftw:{slot}" for slot in slots}
    parent_item.links = [
        link for link in parent_item.links if link.rel not in rels and link.rel != "derived"
    ]
    for slot in slots:
        parent_item.assets.pop(f"{slot}_visual", None)
        parent_item.assets.pop(f"{slot}_image", None)
    if preview_slot(parent_item, chip_dir) in slots:
        parent_item.assets.pop("thumbnail", None)


def create_mosaic_child_items(
    chip_dir: Path, parent_item: pystac.Item, result: MosaicSelectionResult
) -> None:
    """Write the four quarterly mosaic child items and record the selection on the parent.

    Only the mosaic bookkeeping is replaced; a scene selection on the same chip stays.
    """
    parent_path = chip_dir / f"{parent_item.id}.json"
    if parent_item.get_self_href() is None:
        parent_item.set_self_href(str(parent_path))

    for key in PROPERTIES_BY_MODE["mosaics"]:
        parent_item.properties.pop(key, None)
    quarters = [result.quarters[slot] for slot in sorted(result.quarters)]
    parent_item.properties.update(
        {
            "ftw:mosaic_requested_year": result.requested_year,
            "ftw:mosaic_year": result.imagery_year,
        }
    )
    _drop_previous_selection(parent_item, "mosaics", chip_dir)

    children: dict[str, pystac.Item] = {}
    try:
        for mosaic in quarters:
            child_item = _create_mosaic_child_item(chip_dir, parent_item, mosaic)
            children[mosaic.quarter] = child_item
            attach_season_to_parent(parent_item, child_item, mosaic.quarter, chip_dir=chip_dir)
    finally:
        _finish_parent(parent_item, parent_path, children, "mosaics")


def _create_mosaic_child_item(
    chip_dir: Path, parent_item: pystac.Item, mosaic: SelectedMosaic
) -> pystac.Item:
    child_id = child_item_id(parent_item.id, mosaic.quarter)
    child_path = chip_dir / f"{child_id}.json"
    tile = mosaic.item
    child_item = pystac.Item(
        id=child_id,
        geometry=parent_item.geometry,
        bbox=parent_item.bbox,
        datetime=None,
        start_datetime=tile.common_metadata.start_datetime,
        end_datetime=tile.common_metadata.end_datetime,
        properties={
            "ftw:season": mosaic.quarter,
            "ftw:source": MOSAIC_SOURCE,
            "ftw:imagery_year": mosaic.year,
            "ftw:mosaic_tile": tile.properties.get("ftw:mosaic_tile"),
            "ftw:nodata_pct": round(mosaic.nodata_pct, 2),
        },
    )
    # Only on a quarter combined from several tiles, so a one-tile child is unchanged.
    if tiles := tile.properties.get("ftw:mosaic_tiles"):
        child_item.properties["ftw:mosaic_tiles"] = list(tiles)
    child_item.set_self_href(str(child_path))
    for band, asset in tile.assets.items():
        child_item.assets[band] = asset.clone()

    child_item.add_link(
        pystac.Link(
            rel="ftw:parent_chip",
            target=f"./{parent_item.id}.json",
            media_type="application/json",
        )
    )

    _copy_hierarchical_links(parent_item, child_item)
    _add_portolan_schema(child_item)
    write_item(child_item, child_path)
    return child_item


def _create_season_child_item(
    chip_dir: Path,
    parent_item: pystac.Item,
    scene: SelectedScene,
    season: str,
    year: int,
) -> pystac.Item:
    """Create a child STAC item for a season (planting or harvest).

    Args:
        chip_dir: Directory containing the chip STAC items
        parent_item: Parent chip STAC item
        scene: Selected scene for this season
        season: Season identifier
        year: Calendar year for the crop cycle

    Returns:
        The child item that was written.
    """
    child_id = f"{parent_item.id}_{season}_s2"

    # Create child item
    child_path = chip_dir / f"{child_id}.json"
    child_item = pystac.Item(
        id=child_id,
        geometry=parent_item.geometry,
        bbox=parent_item.bbox,
        datetime=scene.datetime,
        properties={
            "ftw:season": season,
            "ftw:source": "sentinel-2",
            "ftw:calendar_year": year,
        },
    )

    # Set self_href before adding links (required for relative link resolution)
    child_item.set_self_href(str(child_path))

    # Copy relevant band assets from source scene
    for band in CHILD_ITEM_BANDS:
        if band in scene.item.assets:
            child_item.assets[band] = scene.item.assets[band].clone()

    # Add cloud probability asset if available
    if "cloud" in scene.item.assets:
        child_item.assets["cloud_probability"] = scene.item.assets["cloud"].clone()

    # Add links
    child_item.add_link(
        pystac.Link(
            rel="ftw:parent_chip",
            target=f"./{parent_item.id}.json",
            media_type="application/json",
        )
    )

    if scene.stac_url:
        child_item.add_link(
            pystac.Link(
                rel="via",
                target=scene.stac_url,
                media_type="application/json",
            )
        )

    # Always include eo:cloud_cover, rounded to 2 decimal places
    child_item.properties["eo:cloud_cover"] = round(scene.cloud_cover, 2)

    _copy_hierarchical_links(parent_item, child_item)

    _add_portolan_schema(child_item)

    # Save child item
    write_item(child_item, child_path)

    return child_item


def _copy_hierarchical_links(parent_item: pystac.Item, child_item: pystac.Item) -> None:
    """Give the child the root/parent/collection links its parent chip carries.

    The child item is written into the parent's directory, so the parent's
    relative hrefs address the same catalog and collection from the child. Copies
    the raw hrefs (``transform_href=False``) so an unresolvable root -- normal in
    a staging tree -- is never dereferenced.

    Args:
        parent_item: Parent chip STAC item
        child_item: Child season item to link into the catalog tree
    """
    for rel in _HIERARCHICAL_RELS:
        link = parent_item.get_single_link(rel)
        if link is None:
            continue
        href = link.get_href(transform_href=False)
        if not href:
            continue
        child_item.add_link(pystac.Link(rel=rel, target=href, media_type=link.media_type))

    if parent_item.collection_id:
        child_item.collection_id = parent_item.collection_id


def _scene_id(child_item: pystac.Item) -> str | None:
    """The source scene's id, read from the child's ``via`` link to the source catalog."""
    link = child_item.get_single_link("via")
    href = link.get_href(transform_href=False) if link else None
    if not href:
        return None
    return href.rstrip("/").rsplit("/", 1)[-1] or None


# The MGRS tile in a Sentinel-2 scene id: S2B_T33UXP_..., S2B_33UXP_... or S2A_MSIL2A_..._T33UXP_...
_SCENE_TILE = re.compile(r"_T?(\d{1,2})([C-HJ-NP-X])[A-Z]{2}_")


def _scene_crs(scene_id: str) -> str | None:
    """The UTM CRS of a Sentinel-2 scene: its tile's zone, which may not be the chip's."""
    match = _SCENE_TILE.search(scene_id)
    if match is None:
        return None
    return f"EPSG:{(32600 if match[2] >= 'N' else 32700) + int(match[1])}"


def _attach_visual_asset(
    parent_item: pystac.Item,
    child_item: pystac.Item,
    season: str,
) -> None:
    """Mirror the child's true-colour scene COG onto the parent as ``<season>_visual``.

    The parent's own COGs are label masks and 16-bit band stacks, which render as a
    near-black square in a browser that picks a default asset to draw. This
    ``visual``-role asset gives it a true-colour COG to pick instead.
    """
    visual = child_item.assets.get("visual")
    href = visual.href if visual else None
    if not href or not href.startswith(("http://", "https://")):
        return

    asset = pystac.Asset(
        href=href,
        media_type=MEDIA_TYPE_COG,
        title=f"{season.capitalize()} season scene (true colour)",
        roles=["visual"],
    )
    scene_id = _scene_id(child_item)
    if scene_id:
        asset.extra_fields["ftw:scene"] = scene_id
        # A chip near a zone edge can get a scene from the next zone, so the chip item's
        # proj:code must not be read as the scene's.
        if crs := _scene_crs(scene_id):
            asset.extra_fields["proj:code"] = crs
            ProjectionExtension.add_to(parent_item)
    scene_datetime = child_item.properties.get("datetime")
    if scene_datetime:
        asset.extra_fields["datetime"] = scene_datetime

    parent_item.add_asset(f"{season}_visual", asset)


def _band_list_from(asset: pystac.Asset, fallback_title: str | None) -> str | None:
    """The comma-joined band names for an image asset's title, or None.

    Prefers the GeoTIFF's own band descriptions; a file written without them falls
    back to the parenthesised list in the child's ``image`` asset title, which is
    where the download stage writes it (``imagery.image_download`` on the pipeline
    path, ``commands.download_images`` on the standalone one).
    """
    bands = [band.get("description") for band in asset.extra_fields.get("raster:bands", [])]
    named = [band for band in bands if band]
    if named:
        return ",".join(named)
    if fallback_title and "(" in fallback_title and fallback_title.rstrip().endswith(")"):
        return fallback_title.rstrip()[fallback_title.index("(") + 1 : -1] or None
    return None


def _attach_local_image_asset(
    parent_item: pystac.Item,
    child_item: pystac.Item,
    season: str,
    chip_dir: Path,
    *,
    checksums: bool = False,
) -> None:
    """Restore the parent's ``<season>_image`` asset from the child's clipped image.

    Only runs when the clipped GeoTIFF is actually on disk; ``file:size`` and
    ``raster:bands`` are re-read from it rather than copied from the child.
    """
    image = child_item.assets.get("image")
    if image is None:
        return
    filename = Path(image.href).name
    image_path = chip_dir / filename
    if not image_path.exists():
        return

    asset = pystac.Asset(
        href=f"./{filename}",
        media_type=MEDIA_TYPE_COG,
        title=f"{slot_title(season)} imagery",
        roles=["data"],
    )
    parent_item.add_asset(f"{season}_image", asset)
    add_file_info(asset, image_path, checksum=checksums)
    add_raster_bands(asset, image_path)

    band_list = _band_list_from(asset, image.title)
    if band_list:
        asset.title = f"{slot_title(season)} imagery ({band_list})"


def attach_season_to_parent(
    parent_item: pystac.Item,
    child_item: pystac.Item,
    season: str,
    chip_dir: Path | None = None,
    *,
    checksums: bool = False,
) -> None:
    """Link a season's child item to its parent chip and mirror its imagery assets.

    Adds the ``ftw:<season>`` link, the ``<season>_visual`` true-colour scene asset
    and -- when the clipped GeoTIFF is on disk -- the ``<season>_image`` asset.
    Idempotent: a rerun replaces the link and assets rather than duplicating them.

    Args:
        parent_item: Parent chip STAC item to update in place
        child_item: The season child item, freshly created or read back from disk
        season: Season identifier
        chip_dir: Directory holding both items; defaults to the parent's own directory
        checksums: Also compute ``file:checksum`` for the re-attached local image

    Side Effects:
        Mutates ``parent_item``. The caller is responsible for writing it.
    """
    if chip_dir is None:
        self_href = parent_item.get_self_href()
        chip_dir = Path(self_href).parent if self_href else Path()

    parent_item.links = [link for link in parent_item.links if link.rel != f"ftw:{season}"]
    parent_item.add_link(
        pystac.Link(
            rel=f"ftw:{season}",
            target=f"./{child_item.id}.json",
            media_type="application/json",
            title=f"{slot_title(season)} Sentinel-2 imagery",
        )
    )

    _attach_visual_asset(parent_item, child_item, season)
    _attach_local_image_asset(parent_item, child_item, season, chip_dir, checksums=checksums)
    _mirror_nodata_pct(parent_item, child_item, season)


def _mirror_nodata_pct(parent_item: pystac.Item, child_item: pystac.Item | None, slot: str) -> bool:
    """Copy a quarter child's ``ftw:nodata_pct`` onto the parent; True if that changed it.

    Scene children carry ``eo:cloud_cover`` instead, which selection already records
    on the parent as ``ftw:<season>_cloud_cover``. No child, or a child without a
    numeric value, leaves the parent without it too, rather than a made-up number.
    """
    if slot not in MOSAIC_SLOTS:
        return False
    key = quarter_nodata_property(slot)
    before = parent_item.properties.get(key)
    value = child_item.properties.get("ftw:nodata_pct") if child_item is not None else None
    if isinstance(value, int | float) and not isinstance(value, bool):
        parent_item.properties[key] = round(float(value), 2)
    else:
        parent_item.properties.pop(key, None)
    return parent_item.properties.get(key) != before


def record_quarter_nodata(children: Iterable[tuple[pystac.Item, Path]]) -> int:
    """Copy each quarter child's ``ftw:nodata_pct`` onto its chip item on disk.

    For chips whose children were written before chip items carried the quarters'
    nodata: reads only the item JSONs, so a resumed download fills them in without
    fetching anything. Only quarters the chip item links count; a linked quarter
    with no child among ``children`` (deleted or unreadable) loses its value. A chip
    item is rewritten only when a value changes.

    Args:
        children: ``(child item, child item path)`` pairs, as ``find_s2_child_items``
            returns them; scene children are ignored

    Returns:
        How many chip items were rewritten.
    """
    return sum(
        _record_on_parent(parent_path, quarters)
        for parent_path, quarters in _quarters_by_parent(children).items()
    )


def _quarters_by_parent(
    children: Iterable[tuple[pystac.Item, Path]],
) -> dict[Path, dict[str, pystac.Item]]:
    """The quarter children by slot, grouped under their chip item's path."""
    by_parent: dict[Path, dict[str, pystac.Item]] = {}
    for child, child_path in children:
        parsed = parse_child_id(child.id)
        if parsed is not None and parsed[1] in MOSAIC_SLOTS:
            parent_path = child_path.parent / f"{parsed[0]}.json"
            by_parent.setdefault(parent_path, {})[parsed[1]] = child
    return by_parent


def _record_on_parent(parent_path: Path, quarters: dict[str, pystac.Item]) -> bool:
    """Mirror the linked quarters' nodata onto one chip item; True if it was rewritten."""
    parent_item = _read_chip_item(parent_path)
    if parent_item is None:
        return False
    changed = [
        _mirror_nodata_pct(parent_item, child, slot)
        for slot, child in _linked_quarters(parent_item, quarters).items()
    ]
    if not any(changed):
        return False
    write_item(parent_item, parent_path)
    return True


def _linked_quarters(
    parent_item: pystac.Item, quarters: dict[str, pystac.Item]
) -> dict[str, pystac.Item | None]:
    """Each quarter's child, or None when the chip item does not link the quarter."""
    linked = {link.rel for link in parent_item.links}
    return {slot: quarters.get(slot) if f"ftw:{slot}" in linked else None for slot in MOSAIC_SLOTS}


def _read_chip_item(path: Path) -> pystac.Item | None:
    try:
        return pystac.Item.from_file(str(path))
    except Exception as err:
        # A missing or unreadable chip item is the STAC stage's to fix, not this pass's.
        logger.warning(f"{path.stem}: chip item not readable, quarter nodata not recorded: {err}")
        return None


def attach_existing_seasons(
    parent_item: pystac.Item, chip_dir: Path, *, checksums: bool = False
) -> list[str]:
    """Re-attach the season children already on disk to a freshly built chip item.

    The STAC stage rebuilds every chip item from the mask files alone, which would
    otherwise drop the season links and imagery assets that the select/download
    stages added. This reads whichever ``<chip>_<season>_s2.json`` children are
    present and puts them back, along with the chip's preview thumbnail.

    A child that cannot be parsed -- half-written by an interrupted run, or
    truncated -- is skipped rather than raised: the season is then treated as
    unselected and re-selected on the next pass, which is far cheaper than
    failing catalog generation for the whole dataset.

    Args:
        parent_item: Newly built chip item to update in place
        chip_dir: Directory holding the chip item and its season children
        checksums: Also compute ``file:checksum`` for the re-attached local files

    Returns:
        The seasons that were re-attached, in order.
    """
    attached: list[str] = []
    for season in IMAGERY_SLOTS:
        child_path = chip_dir / f"{parent_item.id}_{season}_s2.json"
        if not child_path.exists():
            continue
        try:
            child_item = pystac.Item.from_file(str(child_path))
        except Exception:
            continue
        attach_season_to_parent(
            parent_item, child_item, season, chip_dir=chip_dir, checksums=checksums
        )
        attached.append(season)
    refresh_chip_preview(parent_item, chip_dir, checksums=checksums)
    return attached
