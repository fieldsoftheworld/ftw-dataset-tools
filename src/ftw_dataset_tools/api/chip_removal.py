"""Remove chips from a written dataset, so no output still lists them.

A chip is in the chips GeoParquet, has a folder under ``chips/<square>/`` (its item,
masks, field outlines and imagery), a link in its square's sub-catalog and a row in
``items.parquet``. :func:`remove_chips` takes it out of all of them and updates the
collection's ``chips`` and ``items`` assets to the rewritten files. The tiles and
the docs are built later from the chips GeoParquet, so they follow.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pystac

from ftw_dataset_tools.api.assets import add_file_info, add_table_columns
from ftw_dataset_tools.api.chips_io import write_chips
from ftw_dataset_tools.api.field_stats import CHIP_ID_COLUMN
from ftw_dataset_tools.api.fs import create_temp_file, finalize_temp_file
from ftw_dataset_tools.api.geo import ensure_spatial_loaded, sql_path
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["ChipRemovalResult", "remove_chips"]

logger = get_logger(__name__)


@dataclass
class ChipRemovalResult:
    """What :func:`remove_chips` took out of the dataset."""

    item_ids: list[str] = field(default_factory=list)
    chips_rows: int = 0
    items_rows: int = 0
    squares_removed: list[str] = field(default_factory=list)


def remove_chips(catalog_dir: Path | str, item_paths: Iterable[Path]) -> ChipRemovalResult:
    """Remove the chips whose item JSON files are ``item_paths`` from the dataset.

    Each chip's folder is deleted, its link dropped from its square's sub-catalog (a
    square left without chips loses its sub-catalog and the collection's link to it),
    and its rows dropped from the chips GeoParquet and ``items.parquet``. The files are
    found through ``catalog_dir/collection.json``; any that are absent are skipped.
    """
    items = [_read_item(Path(path)) for path in item_paths]
    result = ChipRemovalResult(item_ids=[item_id for item_id, _grid, _path in items])
    if not items:
        return result
    collection_path = Path(catalog_dir) / "collection.json"
    collection = _read_json(collection_path) if collection_path.is_file() else None
    # Each file is written before the next one is touched, and a chip's folder goes
    # last: a run stopped part way leaves the folder, so the next selection finds the
    # chip again and finishes the removal from wherever this one stopped.
    if collection is not None:
        _update_collection(collection, collection_path, items, result)
    for _item_id, _grid, path in items:
        if _remove_from_square(path, collection, collection_path):
            result.squares_removed.append(path.parent.parent.name)
        _delete_folder(path.parent)
    return result


def _delete_folder(chip_dir: Path) -> None:
    """Delete a chip's folder, and its square's folder once that is empty."""
    try:
        shutil.rmtree(chip_dir)
    except FileNotFoundError:
        pass
    except OSError as err:
        logger.warning(f"Could not delete {chip_dir}: {err}")
    square = chip_dir.parent
    if square.is_dir() and not any(square.iterdir()):
        square.rmdir()


def _update_collection(
    collection: dict, collection_path: Path, items: list, result: ChipRemovalResult
) -> None:
    _drop_rows(collection, collection_path.parent, items, result)
    _drop_dangling_children(collection, collection_path)
    _write_json(collection, collection_path)


def _remove_from_square(item_path: Path, collection: dict | None, collection_path: Path) -> bool:
    """Drop the item's link from its square's catalog; returns whether the square emptied.

    An emptied square's link in the collection is dropped, and the collection written,
    before its catalog is deleted, so the collection never links a missing catalog.
    """
    catalog_path = item_path.parent.parent / "catalog.json"
    if not catalog_path.is_file():
        return False
    catalog = _read_json(catalog_path)
    _drop_links(catalog, catalog_path, item_path)
    if any(link.get("rel") == "item" for link in catalog.get("links", [])):
        _write_json(catalog, catalog_path)
        return False
    if collection is not None:
        _drop_links(collection, collection_path, catalog_path)
        _write_json(collection, collection_path)
    catalog_path.unlink()
    return True


def _drop_dangling_children(collection: dict, collection_path: Path) -> None:
    """Drop the collection's links to sub-catalogs that no longer exist."""
    collection["links"] = [
        link
        for link in collection.get("links", [])
        if link.get("rel") != "child"
        or (target := _resolve_href(collection_path, link.get("href", ""))) is None
        or target.is_file()
    ]


def _drop_rows(
    collection: dict,
    catalog_dir: Path,
    items: list[tuple[str, str, Path]],
    result: ChipRemovalResult,
) -> None:
    """Drop the chips' rows from the chips GeoParquet and items.parquet, and refresh
    the collection's assets for them (written by the caller)."""
    assets = collection.get("assets") or {}
    chips_file = _asset_path(assets, "chips", catalog_dir)
    if chips_file is not None:
        result.chips_rows = _drop_chips_rows(chips_file, {grid for _id, grid, _p in items})
        _refresh_asset(collection, "chips", chips_file)
    if "items" in assets:
        _drop_items_asset_rows(collection, catalog_dir, result)


def _drop_items_asset_rows(collection: dict, catalog_dir: Path, result: ChipRemovalResult) -> None:
    assets = collection["assets"]
    items_file = _asset_path(assets, "items", catalog_dir)
    if items_file is not None:
        result.items_rows = _drop_items_rows(items_file, set(result.item_ids))
    if items_file is not None and items_file.exists():
        _refresh_asset(collection, "items", items_file)
    elif not _is_remote(assets["items"].get("href", "")):
        # The mirror lost its last item, here or in a run stopped before this write.
        assets.pop("items")


def _read_item(path: Path) -> tuple[str, str, Path]:
    """The item id, the grid id it was built from (its chips row) and its path.

    An item of a dataset with a year is ``<grid id>_<year>``, and records the year as
    ``ftw:calendar_year``; without one the item id is the grid id.
    """
    item = _read_json(path)
    item_id = str(item["id"])
    year = (item.get("properties") or {}).get("ftw:calendar_year")
    suffix = f"_{year}"
    grid = item_id.removesuffix(suffix) if year is not None else item_id
    return item_id, grid, path


def _drop_links(doc: dict, doc_path: Path, target: Path) -> None:
    """Remove the links of ``doc`` (written at ``doc_path``) that point at ``target``."""
    wanted = target.resolve()
    doc["links"] = [
        link
        for link in doc.get("links", [])
        if not link.get("href") or _resolve_href(doc_path, link["href"]) != wanted
    ]


def _resolve_href(doc_path: Path, href: str) -> Path | None:
    if "://" in href:
        return None
    return (doc_path.parent / href).resolve()


def _is_remote(href: str) -> bool:
    return "://" in href


def _asset_path(assets: dict, key: str, catalog_dir: Path) -> Path | None:
    href = (assets.get(key) or {}).get("href")
    if not href or _is_remote(href):
        return None
    path = catalog_dir / href
    return path if path.is_file() else None


def _drop_chips_rows(chips_file: Path, grid_ids: set[str]) -> int:
    """Remove the rows of ``grid_ids`` from the chips GeoParquet; returns how many."""
    source = f"read_parquet('{sql_path(chips_file)}')"
    where = f'CAST("{CHIP_ID_COLUMN}" AS VARCHAR) IN (SELECT unnest(?))'
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        con.execute(f"CREATE TABLE gone AS SELECT * FROM {source} WHERE {where}", [list(grid_ids)])
        dropped = con.execute("SELECT count(*) FROM gone").fetchone()[0]
        if dropped:
            con.execute(
                f"CREATE TABLE kept AS SELECT * FROM {source} WHERE NOT ({where})",
                [list(grid_ids)],
            )
            write_chips(chips_file, con, "SELECT * FROM kept")
    finally:
        con.close()
    return int(dropped)


def _drop_items_rows(items_file: Path, item_ids: set[str]) -> int:
    """Remove ``item_ids`` from the stac-geoparquet mirror; returns how many.

    Read and written with rustac, as the stac stage writes it. A mirror left without
    items is deleted, as the stac stage writes none for a collection without chips.
    """
    features = asyncio.run(_read_features(items_file))
    kept = [feature for feature in features if feature.get("id") not in item_ids]
    dropped = len(features) - len(kept)
    if not dropped:
        return 0
    if not kept:
        items_file.unlink()
        return dropped
    tmp = create_temp_file(items_file, suffix=".parquet")
    try:
        asyncio.run(_write_features(tmp, kept))
        finalize_temp_file(tmp, items_file)
    finally:
        tmp.unlink(missing_ok=True)
    return dropped


async def _read_features(path: Path) -> list[dict[str, Any]]:
    import rustac

    return list((await rustac.read(str(path))).get("features", []))


async def _write_features(path: Path, features: list[dict[str, Any]]) -> None:
    import rustac

    await rustac.write(str(path), features)


def _refresh_asset(collection: dict, key: str, path: Path) -> None:
    """Bring the asset's size, checksum (when it has one) and row count up to date.

    The extensions need an owner; a copy of the collection serves, as the collection
    already declares them for these assets.
    """
    assets = collection["assets"]
    asset = pystac.Asset.from_dict(assets[key])
    asset.set_owner(pystac.Collection.from_dict(collection))
    add_file_info(asset, path, checksum="file:checksum" in assets[key])
    add_table_columns(asset, path)
    assets[key] = asset.to_dict()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(doc: dict, path: Path) -> None:
    tmp = create_temp_file(path)
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    finalize_temp_file(tmp, path)
