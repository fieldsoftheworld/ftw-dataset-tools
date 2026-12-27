"""README.md and AGENTS.md for a collection, written from its measured contents.

Nothing here is boilerplate: every count, percentile and crop share is computed
with DuckDB against the files that were just written, sections whose data is
absent are omitted rather than filled with placeholders, and each example query
in AGENTS.md is executed against the collection before it is printed, with its
first rows inlined underneath. A reader can therefore trust that a documented
query runs and returns what the document says it returns.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from ftw_dataset_tools.api import field_ids, field_width, hidden_fields
from ftw_dataset_tools.api.geo import ensure_spatial_loaded, sql_path
from ftw_dataset_tools.api.imagery.catalog_ops import chip_item_files, iter_chip_dirs
from ftw_dataset_tools.api.imagery.slots import parse_child_id
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.styles import split_counts, top_codes, total_weight

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ftw_dataset_tools.api.styles import StyleResult

logger = get_logger(__name__)

QUANTILES = (5, 25, 50, 75, 95)
TOP_CROP_LIMIT = 10
RESULT_ROWS = 3
SEASONS = ("planting", "harvest")
MOSAIC_QUARTERS = ("q1", "q2", "q3", "q4")

# Columns that would name a season child item's chip in items.parquet. ftwd's stac stage
# mirrors chips only; the benchmark catalog rebuilds the mirror with the child items too,
# but marks them by link, not by one of these columns, so their chip is then read from
# the child's own id (``<chip>_<slot>_s2``).
PARENT_COLUMNS = ("parent", "ftw:parent_id", "ftw:parent_chip", "parent_id")

_MISSING_COLUMN = "not found in FROM clause"

# The fields path collect_stats measures for a collection without fields; never written.
_NO_FIELDS = ".no-fields.parquet"

AGENTS_QUERIES: list[tuple[str, str]] = [
    (
        "Chips per split",
        # Imagery child items in a rebuilt mirror have no split; count only the chips.
        "SELECT \"ftw:split\" AS split, count(*) AS chips FROM read_parquet('{items}') "
        'WHERE "ftw:split" IS NOT NULL GROUP BY 1 ORDER BY 1',
    ),
    (
        "Chips with the highest field coverage",
        "SELECT id, field_coverage_pct FROM read_parquet('{chips}') "
        "ORDER BY field_coverage_pct DESC LIMIT 5",
    ),
    (
        "Dominant crops across chips",
        "SELECT hcat_dominant_name_en AS crop, count(*) AS chips FROM read_parquet('{chips}') "
        "WHERE hcat_dominant_code IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
    ),
    (
        "Field polygons intersecting one chip",
        "SELECT count(*) AS fields FROM read_parquet('{fields}') f, "
        "(SELECT geometry FROM read_parquet('{chips}') LIMIT 1) c "
        "WHERE ST_Intersects(f.geometry, c.geometry)",
    ),
]

# HCAT crop-composition notes, shared verbatim between the chips columns
# (hcat_dominant_code etc.) and the matching ftw:hcat_* item properties, since
# both describe the same measurement.
_HCAT_NOTES = {
    "hcat_dominant_code": "EuroCrops HCAT code of the crop covering most of the chip's fields",
    "hcat_dominant_name_en": "English name for hcat_dominant_code",
    "hcat_dominant_pct": "share of the chip's field area under the dominant crop",
    "hcat_top": (
        "the crops covering the chip's field area, as {code, name_en, pct} entries "
        "ordered by share (top 5)"
    ),
}

# Land cover notes, shared the same way between the landcover_* chips columns and
# the ftw:landcover_* item properties.
_LANDCOVER_NOTES = {
    "landcover_year": "year of the Impact Observatory land-cover map the chip was read from",
    "landcover_year_exact": (
        "true when landcover_year is the dataset year; false when IO had no map for that "
        "year and the nearest year was used, so the land may have changed since"
    ),
    "landcover_dominant_code": "Impact Observatory class value covering most of the chip",
    "landcover_dominant_name": "name of landcover_dominant_code (e.g. Crops, Trees, Built area)",
    "landcover_dominant_pct": "share of the chip's valid land-cover pixels in the dominant class",
    "landcover_classes": (
        "every Impact Observatory class in the chip, as {code, name, pct} entries ordered "
        "by share of the chip's valid pixels"
    ),
}

_ADMIN_WHERE = (
    "the unit containing the chip's centre, or the one it overlaps most when its centre "
    "is in none (FAO GAUL 2024). Empty when GAUL has no name for the unit (as in regions "
    "without districts) or when the chip touches no unit (offshore, or on islands and "
    "coastline GAUL leaves out)"
)
_ADMIN_NOTES = {
    "admin0_iso3": "ISO 3166-1 alpha-3 code of the country: "
    + _ADMIN_WHERE
    + "; GAUL gives disputed areas its own x-prefixed codes such as xJK",
    "admin0_name": "country: " + _ADMIN_WHERE,
    "admin1_name": "first-level administrative unit (state, province, region): " + _ADMIN_WHERE,
    "admin2_name": "second-level administrative unit (district, county, department): "
    + _ADMIN_WHERE,
}

# Plain-language meanings for the columns and item properties FTW writes. Anything
# not listed is carried through from the source dataset and described as such.
CHIP_COLUMN_NOTES = {
    "id": "chip identifier; matches the STAC item id (with the year suffix stripped)",
    "geometry": "the chip footprint, a square polygon in EPSG:4326",
    "bbox": "bounding box of the chip footprint",
    "split": "which benchmark split the chip belongs to (train / val / test)",
    "field_coverage_pct": "percent of the chip's area covered by mapped field polygons",
    "label_extent_pct": "percent of the chip's area inside the label extent, where "
    "unlabelled pixels are background rather than unknown",
    "label_extent_sha256": "sha256 of the label extent file the chips were selected with",
    "field_count": "number of field polygons intersecting the chip",
    "scale_score": "stable hash score of the chip's 3x3 block; a scale keeps scores below it",
    **_HCAT_NOTES,
    **_LANDCOVER_NOTES,
    **_ADMIN_NOTES,
    "gzd": "MGRS grid zone designator of the chip's grid cell",
    "mgrs_10km": "MGRS 100 km square plus 10 km cell identifier the chip belongs to",
    "grid_id": "identifier of the FTW grid cell the chip was cut from",
    "year": "calendar year the field boundaries were declared for",
    "admin_nearest_km": "for a chip that touches no GAUL unit (at sea), the distance in km "
    "from its centre to the unit its admin names come from, the nearest one; empty for "
    "every other chip",
    "background": "true for a background chip: a grid cell with no field after the class "
    "filter, so its masks are all background",
    "source_dataset": "for a background chip, the dataset whose region and year it was "
    "selected for",
    "background_class": "for a background chip, where it lies: land (at least 99% inside admin "
    "units, lakes inside one included), coastal (partly inside) or ocean (outside every unit)",
}

# The fields table's columns whose meaning FTW sets; the rest come from the source.
FIELD_COLUMN_NOTES = {
    "id": "field identifier, unique in this table. Where the source repeated an id, "
    "identical rows were kept once, the parts of one field were merged into one row, "
    "and of several declarations for the same polygon one was kept (one the class "
    "filter includes, if the build has one); any other rows sharing an id became "
    "`<id>_1`, `<id>_2` and so on. An id ending in `~<n>` (`115462620~1`) came so from "
    "the source, which numbered rows it gave one id; those are separate fields here",
    "source_id": "the field's id in the source dataset; differs from `id` only for rows "
    "renumbered `<id>_<n>` because the source gave several different fields one id",
    "other_crop_names": "for a parcel the source declared more than once with different "
    "crops, the crop names of the declarations not kept (NULL for every other field)",
}

ITEM_PROPERTY_NOTES = {
    "ftw:split": "which benchmark split the chip belongs to (train / val / test)",
    "ftw:scale_score": "stable hash score of the chip's 3x3 block; a scale keeps scores below it",
    "ftw:calendar_year": "calendar year of the crop cycle the chip documents",
    "ftw:planting_day": "day of year the planting window is centred on",
    "ftw:harvest_day": "day of year the harvest window is centred on",
    "ftw:summer_planting_day": "WorldCereal crop calendar: summer crops' start of season, "
    "day of year",
    "ftw:summer_harvest_day": "WorldCereal crop calendar: summer crops' end of season, day of year",
    "ftw:winter_planting_day": "WorldCereal crop calendar: winter crops' start of season, "
    "day of year (usually in the autumn before harvest)",
    "ftw:winter_harvest_day": "WorldCereal crop calendar: winter crops' end of season, day of year",
    "ftw:planting_cloud_cover": "cloud cover of the selected planting scene, in percent",
    "ftw:harvest_cloud_cover": "cloud cover of the selected harvest scene, in percent",
    "ftw:stac_host": "STAC API the imagery was selected from",
    "ftw:season": "which crop-calendar window (or mosaic quarter) a child imagery item covers",
    "ftw:source": "satellite mission the imagery came from",
    "ftw:imagery_modes": "imagery the chip holds: scenes (planting/harvest), "
    "mosaics (quarterly, Q1-Q4), or both",
    "ftw:mosaic_requested_year": "mosaic year the selection asked for",
    "ftw:mosaic_year": "mosaic year used",
    "ftw:imagery_year": "mosaic year used",
    "ftw:mosaic_tile": "quarterly mosaic tile the imagery came from (the primary one when "
    "several tiles were combined)",
    "ftw:mosaic_tiles": "every mosaic tile a quarter combined from several tiles came from, "
    "primary first",
    "ftw:nodata_pct": "share of the chip (0-100) the quarter's mosaic has no data for",
    **{
        f"ftw:q{n}_nodata_pct": f"share of the chip (0-100) the Q{n} mosaic has no data for, "
        f"copied from the Q{n} child item's `ftw:nodata_pct`; absent when the chip has no "
        f"Q{n} mosaic (no mosaic tile covers it, or it was never selected)"
        for n in range(1, 5)
    },
    "ftw:buffer_days": "half-width of the search window around the target day, in days",
    "ftw:field_coverage_pct": "percent of the chip's area covered by mapped field polygons",
    "ftw:label_extent_pct": "percent of the chip's area inside the label extent, where "
    "unlabelled pixels are background rather than unknown",
    **{f"ftw:{name}": note for name, note in _HCAT_NOTES.items()},
    **{f"ftw:{name}": note for name, note in _LANDCOVER_NOTES.items()},
    **{f"ftw:{name}": note for name, note in _ADMIN_NOTES.items()},
    **{
        f"ftw:{name}": CHIP_COLUMN_NOTES[name]
        for name in ("background", "source_dataset", "background_class", "admin_nearest_km")
    },
}

ASSET_NOTES = {
    "fields": "field boundary polygons, one row per field (GeoParquet)",
    "chips": "one row per chip, with its field coverage, dominant crop and any split (GeoParquet)",
    "items": "stac-geoparquet mirror of every chip item, for querying the whole collection",
    "chips_tiles": "vector tiles of the chips, for maps (PMTiles)",
    "fields_tiles": "vector tiles of the fields, for maps (PMTiles)",
    "boundary_lines": "field boundaries as lines rather than polygons (GeoParquet)",
    "field_embeddings": "per-field mean and std of the AlphaEarth Foundations and OlmoEarth "
    "v1.3 embeddings, one row per field (Parquet)",
}

STYLE_BLURBS = {
    "split": "chips coloured by their train / val / test assignment",
    "field-coverage": "chips shaded light to dark by the share of their area covered by fields",
    "dominant-crop": "chips coloured by the crop covering most of their field area",
    "crops": "fields coloured by their harmonized crop (EuroCrops HCAT)",
    "outline": "every field in one colour, for reading the boundaries themselves",
    "background": "background chips coloured by where they lie: land, coastal or ocean",
}


# --------------------------------------------------------------------------- #
# DuckDB helpers
# --------------------------------------------------------------------------- #


def _connect(working_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """A spatial connection whose relative paths resolve inside ``working_dir``."""
    con = duckdb.connect(":memory:")
    ensure_spatial_loaded(con)
    if working_dir is not None:
        con.execute(f"SET file_search_path='{sql_path(working_dir)}'")
    return con


def _columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{sql_path(path)}')").fetchall()
    return [row[0] for row in rows]


def _count(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    row = con.execute(f"SELECT COUNT(*) FROM read_parquet('{sql_path(path)}')").fetchone()
    return int(row[0]) if row else 0


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _coverage_quantiles(con: duckdb.DuckDBPyConnection, chips: Path) -> dict[int, float]:
    """Field coverage at the 5/25/50/75/95th percentiles, as raw percentages."""
    if "field_coverage_pct" not in _columns(con, chips):
        return {}
    fractions = ", ".join(str(q / 100) for q in QUANTILES)
    row = con.execute(
        f"SELECT quantile_cont(field_coverage_pct, [{fractions}]) "
        f"FROM read_parquet('{sql_path(chips)}') WHERE field_coverage_pct IS NOT NULL"
    ).fetchone()
    if not row or row[0] is None:
        return {}
    return {q: float(v) for q, v in zip(QUANTILES, row[0], strict=False)}


def _top_crops(chips: Path, fields: Path) -> tuple[list[tuple[int, str | None, float]], str]:
    """The most prominent crops as ``(code, name, share)``, fields first then chips.

    Shares are of the whole file, every field's area (or every chip) counted, so the
    listed crops add up to what they actually cover rather than to 100%. The second
    value names what the shares are of: ``"field area"`` or ``"chips"``.
    """
    if fields.exists():
        rows = top_codes(fields, "hcat:code", "hcat:name_en", "area", TOP_CROP_LIMIT)
        if rows:
            return _shares(rows, total_weight(fields, "area")), "field area"
    if chips.exists():
        rows = top_codes(
            chips, "hcat_dominant_code", "hcat_dominant_name_en", "count", TOP_CROP_LIMIT
        )
        if rows:
            return _shares(rows, total_weight(chips, "count")), "chips"
    return [], "field area"


def _shares(
    rows: list[tuple[int, str | None, float]], total: float
) -> list[tuple[int, str | None, float]]:
    # The rows are part of the total, so it is never smaller than their sum.
    total = max(total, sum(weight for _, _, weight in rows)) or 1.0
    return [(code, name, weight / total) for code, name, weight in rows]


def _observed_asset_keys(output_dir: Path) -> set[str]:
    """Asset keys carried by the chip items actually written under ``chips/``."""
    keys: set[str] = set()
    for item_path in chip_item_files(output_dir):
        keys.update(_read_json(item_path).get("assets") or {})
        if keys:
            break
    return keys


def _mask_types(collection: dict, output_dir: Path) -> list[str]:
    """Declared mask assets, narrowed to the ones the written items actually carry."""
    declared = [key for key in (collection.get("item_assets") or {}) if key.endswith("_mask")]
    observed = _observed_asset_keys(output_dir)
    if not observed:
        return declared
    return [key for key in declared if key in observed]


#: Per-chip assets beside the masks that the documents describe when chips carry them,
#: with the suffix of the file each one points at (``<chip_id><suffix>``).
CHIP_FILE_SUFFIXES = {
    "field_boundaries": "_fields.parquet",
    "instance_labels": "_instance_labels.json",
}
CHIP_FILE_ASSETS = tuple(CHIP_FILE_SUFFIXES)


def _mirror_has_asset(con: duckdb.DuckDBPyConnection, items: Path, key: str) -> bool:
    """Whether any chip in items.parquet carries asset ``key``.

    The mirror's ``assets`` struct has a field for every key any item carries, so an
    absent key fails to bind rather than scanning the rows.
    """
    try:
        row = con.execute(
            f"SELECT 1 FROM read_parquet('{sql_path(items)}') "
            f'WHERE assets."{key}" IS NOT NULL LIMIT 1'
        ).fetchone()
    except (duckdb.BinderException, duckdb.IOException):
        return False
    return row is not None


def _chip_file_assets(
    con: duckdb.DuckDBPyConnection, collection: dict, output_dir: Path
) -> list[str]:
    """The ``CHIP_FILE_ASSETS`` the chips carry.

    Declared in ``item_assets``, on a sample item, or else on any chip: from
    items.parquet when it exists, from the chips' files otherwise. ``instance_labels``
    is on some chips only, so a sample item can miss it.
    """
    known = _declared_asset_keys(collection) | _observed_asset_keys(output_dir)
    found = known | _any_chip_asset_keys(
        con, output_dir, [key for key in CHIP_FILE_ASSETS if key not in known]
    )
    return [key for key in CHIP_FILE_ASSETS if key in found]


def _any_chip_asset_keys(
    con: duckdb.DuckDBPyConnection, output_dir: Path, keys: list[str]
) -> set[str]:
    """Those of ``keys`` some chip carries: from items.parquet, else from the chip files."""
    items = output_dir / "items.parquet"
    if items.exists():
        return {key for key in keys if _mirror_has_asset(con, items, key)}
    return _on_disk_asset_keys(output_dir, keys)


def _files_present(chip_dir: Path, keys: set[str]) -> set[str]:
    """Those of ``keys`` whose file this chip has."""
    return {
        key for key in keys if (chip_dir / f"{chip_dir.name}{CHIP_FILE_SUFFIXES[key]}").exists()
    }


def _on_disk_asset_keys(output_dir: Path, keys: list[str]) -> set[str]:
    """Those of ``keys`` whose file some chip has.

    One stat per chip and key still sought, stopping once every key is found.
    """
    remaining = set(keys)
    chip_dirs = iter_chip_dirs(output_dir) if remaining else []
    for chip_dir in chip_dirs:
        remaining -= _files_present(chip_dir, remaining)
        if not remaining:
            break
    return set(keys) - remaining


def _declared_asset_keys(collection: dict) -> set[str]:
    return set(collection.get("item_assets") or {})


def _unknown_label_kind(collection: dict, masks_cfg: dict) -> str | None:
    """Why masks hold value 3 (unknown): ``label_extent``, ``presence_only`` or None."""
    if (
        collection.get("ftw:label_extent")
        or masks_cfg.get("label_extent")
        or masks_cfg.get("admin_extent")
    ):
        return "label_extent"
    if collection.get("ftw:presence_only") or masks_cfg.get("presence_only"):
        return "presence_only"
    return None


def mask_facts(collection: dict, config_dict: dict) -> dict:
    """Mask grid and label settings, from the collection or else the resolved config."""
    masks_cfg = (config_dict.get("stages") or {}).get("masks") or {}
    return {
        "resolution_m": collection.get("ftw:mask_resolution_m") or masks_cfg.get("resolution"),
        "boundary_width_m": collection.get("ftw:mask_boundary_width_m")
        or masks_cfg.get("boundary_width_m"),
        "unknown": _unknown_label_kind(collection, masks_cfg),
    }


def _item_properties(con: duckdb.DuckDBPyConnection, output_dir: Path) -> list[str]:
    """The ``ftw:*`` item properties present, from items.parquet or a sample item."""
    items = output_dir / "items.parquet"
    if items.exists():
        return sorted(c for c in _columns(con, items) if c.startswith("ftw:"))
    for item_path in chip_item_files(output_dir):
        props = _read_json(item_path).get("properties") or {}
        return sorted(key for key in props if key.startswith("ftw:"))
    return []


def _record(parent: Any, season: Any, when: Any, cloud: Any) -> dict:
    return {
        "parent": str(parent),
        "season": str(season),
        "datetime": _iso_utc(when),
        "cloud_cover": float(cloud) if cloud is not None else None,
    }


def _iso_utc(when: Any) -> str | None:
    """A datetime as the item JSON writes it (``2024-04-02T10:20:30Z``); strings as they are.

    items.parquet stores ``datetime`` as a timestamp, which DuckDB hands back in the
    session's time zone; the item JSON has the UTC string.
    """
    if not when:
        return None
    if isinstance(when, datetime):
        aware = when if when.tzinfo else when.replace(tzinfo=UTC)
        return aware.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(when)


def _child_records_from_parquet(con: duckdb.DuckDBPyConnection, items_parquet: Path) -> list[dict]:
    """Season child items mirrored into items.parquet, when the mirror carries them.

    Each record's chip is the mirror's parent column, or else the chip id in the child's
    own id (``<chip>_<slot>_s2``): the stac-geoparquet mirror has no parent column, and
    reading the item JSON instead counts only the chips that are on disk.
    """
    if not items_parquet.exists():
        return []
    columns = _columns(con, items_parquet)
    if "ftw:season" not in columns:
        return []
    parent = next((c for c in PARENT_COLUMNS if c in columns), None)
    when = "datetime" if "datetime" in columns else "NULL"
    cloud = '"eo:cloud_cover"' if "eo:cloud_cover" in columns else "CAST(NULL AS DOUBLE)"
    chip = f'"{parent}"' if parent else "id"
    rows = con.execute(
        f'SELECT {chip}, "ftw:season", {when}, {cloud} '
        f"FROM read_parquet('{sql_path(items_parquet)}') WHERE \"ftw:season\" IS NOT NULL"
    ).fetchall()
    if parent is None:
        rows = [(_chip_of(row[0]), *row[1:]) for row in rows]
    return [_record(*row) for row in rows if row[0] is not None]


def _chip_of(child_id: str) -> str | None:
    """The chip a child item id (``<chip>_<slot>_s2``) belongs to, or None."""
    parsed = parse_child_id(child_id)
    return parsed[0] if parsed is not None else None


def _child_records_from_json(output_dir: Path) -> list[dict]:
    """Season child items read from the item JSON files under ``chips/<square>/<chip>/``."""
    records: list[dict] = []
    for chip_dir in iter_chip_dirs(output_dir):
        for item_path in sorted(chip_dir.glob("*_s2.json")):
            props = _read_json(item_path).get("properties") or {}
            season = props.get("ftw:season")
            if season:
                cloud = props.get("eo:cloud_cover")
                records.append(_record(chip_dir.name, season, props.get("datetime"), cloud))
    return records


def _season_summary(records: list[dict], season: str) -> dict | None:
    rows = [r for r in records if r["season"] == season]
    if not rows:
        return None
    dates = sorted(r["datetime"] for r in rows if r["datetime"])
    clouds = [r["cloud_cover"] for r in rows if r["cloud_cover"] is not None]
    summary: dict = {"min": dates[0] if dates else None, "max": dates[-1] if dates else None}
    if clouds:
        summary["cloud_cover_avg"] = sum(clouds) / len(clouds)
        summary["cloud_cover_max"] = max(clouds)
    return summary


def imagery_stats(
    output_dir: Path | str, con: duckdb.DuckDBPyConnection | None = None
) -> dict | None:
    """Imagery coverage and acquisition windows, or ``None`` when no scenes were selected.

    Pass ``con`` to reuse an open connection; one is opened and closed otherwise.
    """
    output_dir = Path(output_dir)
    owned = con is None
    con = con or _connect()
    try:
        records = _child_records_from_parquet(con, output_dir / "items.parquet")
    finally:
        if owned:
            con.close()
    records = records or _child_records_from_json(output_dir)
    if not records:
        return None
    stats: dict = {
        "chips_with_imagery": len({r["parent"] for r in records}),
        # A chip can hold either mode or both, so each mode is counted on its own.
        "chips_with_scenes": len({r["parent"] for r in records if r["season"] in SEASONS}),
        "chips_with_mosaics": len({r["parent"] for r in records if r["season"] in MOSAIC_QUARTERS}),
    }
    for season in (*SEASONS, *MOSAIC_QUARTERS):
        summary = _season_summary(records, season)
        if summary:
            stats[season] = summary
    return stats


def _split_type(collection: dict, config_dict: dict) -> str | None:
    """The configured split strategy, from the config or the saved collection."""
    stages = config_dict.get("stages") or {}
    splits_cfg = stages.get("splits") or {}
    split_type = splits_cfg.get("split_type") or collection.get("ftw:split_type")
    return str(split_type) if split_type else None


def _all_fields_file(collection: dict, output_dir: Path, fields: Path) -> Path | None:
    """The collection's full fields file when the masks used another (filtered) one."""
    href = (collection.get("assets") or {}).get("fields", {}).get("href")
    if not href or "://" in str(href):
        return None
    path = output_dir / str(href).removeprefix("./")
    if not path.is_file() or (fields.exists() and path.resolve() == fields.resolve()):
        return None
    return path


def _class_filtered(
    collection: dict, drops: tuple[dict | None, ...], all_fields_total: int | None
) -> bool:
    """Whether the masks' fields passed a class filter.

    A ``fields_filtered`` asset comes from the class filter, from dropping narrow or
    hidden fields, or several of them. ``drops`` are the drops' records in the order
    they ran; the first one records how many fields it started from: all of the
    source's fields means no class filter ran before it.
    """
    if "fields_filtered" not in (collection.get("assets") or {}):
        return False
    first = next((drop for drop in drops if drop is not None), None)
    if first is None or all_fields_total is None:
        return first is None or first.get("rows_in") is None
    return first.get("rows_in") != all_fields_total


def _fields_path(output_dir: Path, fields_parquet: Path | str | None) -> Path:
    """The fields file to measure; without one, a path that never exists, so every fields
    measurement is skipped."""
    return Path(fields_parquet) if fields_parquet is not None else output_dir / _NO_FIELDS


def _fields_name(fields: Path) -> str | None:
    return None if fields.name == _NO_FIELDS else fields.name


def collect_stats(
    output_dir: Path | str,
    chips_parquet: Path | str,
    fields_parquet: Path | str | None,
    config_dict: dict | None = None,
) -> dict:
    """Every number the documents quote, measured against the written collection.

    ``fields_parquet`` None (a background collection, which has no fields) measures
    the chips alone.
    """
    output_dir = Path(output_dir)
    chips = Path(chips_parquet)
    fields = _fields_path(output_dir, fields_parquet)
    collection = _read_json(output_dir / "collection.json")

    all_fields = _all_fields_file(collection, output_dir, fields)
    top_crops, crop_basis = _top_crops(chips, fields)
    hidden = hidden_fields.recorded(fields) if fields.exists() else None
    narrow = field_width.recorded(fields) if fields.exists() else None

    con = _connect()
    try:
        chips_total = _count(con, chips) if chips.exists() else 0
        fields_total = _count(con, fields) if fields.exists() else 0
        all_fields_total = _count(con, all_fields) if all_fields else None
        quantiles = _coverage_quantiles(con, chips) if chips.exists() else {}
        chip_columns = _columns(con, chips) if chips.exists() else []
        field_columns = _columns(con, fields) if fields.exists() else []
        ids_unique = _field_ids_unique(fields, field_columns)
        imagery = imagery_stats(output_dir, con)
        item_properties = _item_properties(con, output_dir)
        chip_files = _chip_file_assets(con, collection, output_dir)
    finally:
        con.close()

    return {
        "chips_total": chips_total,
        "split_counts": split_counts(chips) if chips.exists() else {},
        "coverage_quantiles": quantiles,
        "fields_total": fields_total,
        "fields_file": _fields_name(fields),
        "all_fields_total": all_fields_total,
        "all_fields_file": all_fields.name if all_fields else None,
        "class_filtered": _class_filtered(collection, (narrow, hidden), all_fields_total),
        "top_crops": top_crops,
        "crop_basis": crop_basis,
        "imagery": imagery,
        "mask_types": _mask_types(collection, output_dir),
        "chip_columns": chip_columns,
        "field_columns": field_columns,
        "field_ids_unique": ids_unique,
        "hidden_fields": hidden,
        "narrow_fields": narrow,
        "item_properties": item_properties,
        "split_type": _split_type(collection, config_dict or {}),
        "chip_files": chip_files,
        "mask_facts": mask_facts(collection, config_dict or {}),
    }


# --------------------------------------------------------------------------- #
# Query execution for AGENTS.md
# --------------------------------------------------------------------------- #


def _asset_href(collection: dict, key: str, default: str) -> str:
    asset = (collection.get("assets") or {}).get(key) or {}
    return str(asset.get("href") or default).removeprefix("./")


def _resolve_href(output_dir: Path, href: str) -> str:
    """An asset href as a path that resolves from anywhere, not just from ``output_dir``."""
    if "://" in href or Path(href).is_absolute():
        return href
    return str(output_dir / href)


def run_agents_queries(
    output_dir: Path | str,
    collection: dict,
    templates: Sequence[tuple[str, str]] = tuple(AGENTS_QUERIES),
) -> list[tuple[str, str, list[tuple]]]:
    """Execute every documented query, dropping the ones whose inputs are absent.

    The SQL kept for the document names the assets relatively, the way a reader
    standing in the collection directory will run it. The SQL actually executed
    names them absolutely, so the published results measure this collection no
    matter which directory the process was started from.
    """
    output_dir = Path(output_dir)
    relative = {
        key: _asset_href(collection, key, f"{key}.parquet") for key in ("items", "chips", "fields")
    }
    absolute = {k: sql_path(_resolve_href(output_dir, v)) for k, v in relative.items()}
    executed: list[tuple[str, str, list[tuple]]] = []
    con = _connect(output_dir)
    try:
        for title, template in templates:
            try:
                rows = con.execute(template.format(**absolute)).fetchall()
            except duckdb.IOException:
                # A file the query reads was never written; drop the query the same
                # way a query naming an absent column is dropped.
                continue
            except duckdb.BinderException as exc:
                if _MISSING_COLUMN in str(exc):
                    continue
                raise
            executed.append((title, template.format(**relative), rows))
    finally:
        con.close()
    return executed


# --------------------------------------------------------------------------- #
# Markdown helpers
# --------------------------------------------------------------------------- #


def _link(text: str, url: str | None) -> str:
    """A markdown link, or plain text when there is nothing to link to."""
    return f"[{text}]({url})" if url else text


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join(lines)


def _join(sections: list[str]) -> str:
    return "\n\n".join(s.strip() for s in sections if s and s.strip()) + "\n"


def _sentence_list(parts: list[str]) -> str:
    if len(parts) <= 1:
        return parts[0] if parts else ""
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _ordinal(percentile: int) -> str:
    if percentile % 100 in (11, 12, 13):
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(percentile % 10, "th")


def _via_link(collection: dict) -> tuple[str, str] | None:
    """``(title, href)`` of the collection's ``via`` link, when it has one."""
    for link in collection.get("links") or []:
        if link.get("rel") == "via" and link.get("href"):
            return str(link.get("title") or "the source dataset"), str(link["href"])
    return None


# Licenses that are not a resolvable SPDX identifier; only these fall back to a
# ``rel: "license"`` link (or the bare code, when no such link exists).
_NON_SPDX_LICENSES = {"other", "proprietary"}
# The collection's license covers its field polygons; the field embeddings name their own.
_LICENSE_SCOPE = "Field polygon license"


def _license_rel_link(collection: dict) -> tuple[str, str] | None:
    """``(title, href)`` of the collection's ``license`` link, when it has one."""
    for link in collection.get("links") or []:
        # A link marked ftw:applies_to covers one asset (the OlmoEarth columns), not the dataset.
        # Older builds left that mark off the OlmoEarth link, so its href rules it out too.
        if (
            link.get("rel") == "license"
            and link.get("href")
            and "ftw:applies_to" not in link
            and "olmoearth" not in str(link["href"]).lower()
        ):
            return str(link.get("title") or "License terms"), str(link["href"])
    return None


def _license_link(collection: dict) -> str:
    """The collection's license, linked to SPDX or to its own ``license`` link.

    An SPDX id (anything other than ``other``/``proprietary``) links to
    spdx.org; ``other``/``proprietary`` links to the collection's own
    ``rel: "license"`` link when it has one, and falls back to the bare code.
    """
    license_id = str(collection.get("license") or "")
    if not license_id:
        return ""
    if license_id not in _NON_SPDX_LICENSES:
        return _link(license_id, f"https://spdx.org/licenses/{license_id}.html")
    rel_link = _license_rel_link(collection)
    if rel_link:
        # Name the terms even for a collection whose license link is still titled "License".
        from ftw_dataset_tools.api.chips_table import license_label  # heavy; only here

        title = license_label(license_id, rel_link[1]) or rel_link[0]
        return _link(title, rel_link[1])
    return license_id


# --------------------------------------------------------------------------- #
# README sections
# --------------------------------------------------------------------------- #


def _readme_title(collection: dict) -> str:
    title = collection.get("title") or collection.get("id") or "Collection"
    parts = [f"# {title}"]
    if collection.get("description"):
        parts.append(str(collection["description"]))
    return "\n\n".join(parts)


def _polygons(count: int) -> str:
    return f"{count:,} field polygon{'' if count == 1 else 's'}"


def _field_count(stats: dict) -> str | None:
    """The field polygons, saying which file holds them and which ones made the masks."""
    used, used_file = stats["fields_total"], stats.get("fields_file")
    total, all_file = stats.get("all_fields_total"), stats.get("all_fields_file")
    if not used:
        # The masks' fields file is missing; the source's count is still worth giving.
        return f"{_polygons(total)} from the source (`{all_file}`)" if total and all_file else None
    if not used_file:
        return _polygons(used)
    if _dropped(stats, "narrow_fields") or _dropped(stats, "hidden_fields"):
        return _field_count_with_drops(stats)
    if total is not None and all_file:
        if not stats.get("class_filtered"):  # fields were looked for to drop, none dropped
            return (
                f"{_polygons(total)} from the source (`{all_file}`), all of them in "
                f"`{used_file}` and used for the masks"
            )
        verbs = ("passes", "makes") if used == 1 else ("pass", "make")
        return (
            f"{_polygons(total)} from the source (`{all_file}`), {used:,} of which "
            f"{verbs[0]} the class filter (`{used_file}`) and {verbs[1]} the masks"
        )
    if stats.get("class_filtered"):
        verbs = ("passes", "makes") if used == 1 else ("pass", "make")
        return (
            f"{_polygons(used)} that {verbs[0]} the class filter (`{used_file}`) and "
            f"{verbs[1]} the masks"
        )
    return f"{_polygons(used)} (`{used_file}`), all of them used for the masks"


def _dropped(stats: dict, key: str) -> int:
    """How many fields a drop (``narrow_fields`` or ``hidden_fields``) left out."""
    return int((stats.get(key) or {}).get("dropped", 0))


def _field_count_with_drops(stats: dict) -> str:
    """The field count of a build that dropped narrow or hidden fields, each step apart."""
    used, used_file = stats["fields_total"], stats["fields_file"]
    total, all_file = stats.get("all_fields_total"), stats.get("all_fields_file")
    first = stats.get("narrow_fields") or stats.get("hidden_fields") or {}
    passed = first.get("rows_in")
    steps = []
    if total is not None and all_file:
        steps.append(f"{_polygons(total)} from the source (`{all_file}`)")
    if stats.get("class_filtered") and passed is not None:
        steps.append(f"{passed:,} of which {'passes' if passed == 1 else 'pass'} the class filter")
    if narrow := _dropped(stats, "narrow_fields"):
        width = float(stats["narrow_fields"].get("min_width", 0))
        is_ = "it is" if narrow == 1 else "they are"
        steps.append(f"{narrow:,} left out because {is_} narrower than {width:g} m")
    if hidden := _dropped(stats, "hidden_fields"):
        lie = "it lies" if hidden == 1 else "they lie"
        steps.append(f"{hidden:,} left out because {lie} under other fields")
    verb = "makes" if used == 1 else "make"
    return f"{', '.join(steps)}, leaving {used:,} (`{used_file}`) that {verb} the masks"


def _counts(stats: dict) -> str:
    counts = [f"{stats['chips_total']:,} chips"]
    if fields := _field_count(stats):
        counts.append(fields)
    return _sentence_list(counts)


def _contents_paragraph(stats: dict) -> str:
    return (
        f"This collection holds {_counts(stats)}. Each chip is a square STAC item "
        "carrying the label masks rasterized from the field boundaries that fall inside it."
    )


def _split_block(stats: dict) -> str:
    counts = stats["split_counts"]
    if not counts:
        return ""
    table = _table(["split", "chips"], [[name, f"{count:,}"] for name, count in counts.items()])
    return "Chips per benchmark split:\n\n" + table


def _coverage_block(stats: dict) -> str:
    quantiles = stats["coverage_quantiles"]
    if not quantiles:
        return ""
    rows = [[f"{q}{_ordinal(q)}", f"{value:.1f}%"] for q, value in sorted(quantiles.items())]
    table = _table(["percentile", "field coverage"], rows)
    return (
        "How much of a chip is mapped field, as a distribution over the chips "
        "(`field_coverage_pct`):\n\n" + table
    )


def _mask_block(stats: dict) -> str:
    masks = stats["mask_types"]
    if not masks:
        return ""
    names = ", ".join(f"`{m}`" for m in masks)
    return f"Every chip carries these label rasters as STAC assets: {names}."


_LINES_AND_LOSS = (
    "Boundary lines are 2 in the 3-class mask and 0 in the 2-class mask, wherever they "
    "fall. Leave 3 out of losses and metrics rather than reading it as background."
)

_OTHER_LAYERS = (
    ' The instance mask marks the same pixels 4294967295 (0 stays "not a field"), the DECODE '
    "boundary marks them 3 and the DECODE distance NaN."
)

_UNKNOWN_NOTES = {
    "label_extent": (
        "In the semantic masks, value 3 (`unknown`) marks pixels outside the label extent "
        "that are not a labelled field or boundary line: they may or may not be fields. "
        "Inside the extent, such pixels are background (0). " + _LINES_AND_LOSS + _OTHER_LAYERS
    ),
    "presence_only": (
        "The labels are presence-only: they mark fields that exist, not where fields are "
        "absent. In the semantic masks, value 3 (`unknown`) marks every pixel that is not a "
        "labelled field or boundary line: it may or may not be a field. "
        + _LINES_AND_LOSS
        + _OTHER_LAYERS
    ),
}

_CHIP_FILE_NOTES = {
    "field_boundaries": (
        "`field_boundaries` (`<chip>_fields.parquet`): the chip's field outlines as "
        "GeoParquet, clipped to the chip and in the mask CRS, with the fields file's "
        "columns except its bbox columns."
    ),
    "instance_labels": (
        "`instance_labels` (`<chip>_instance_labels.json`): maps each instance mask value "
        "(`instance_value`) to its field's id (`field_id`), and to its crop (`crop_value`) "
        "when the masks were built with a crop column. With a crop column every chip has "
        "one. Without, only chips whose field ids could not be the mask values (repeated or "
        "unusable ids, or a field in separate pieces) have one, and their values are "
        "numbered from 1."
    ),
}

#: The mask resolution every v1 collection has; a grid at it, with one-pixel lines,
#: needs no mention.
_DEFAULT_MASK_RESOLUTION_M = 10.0


def _grid_is_notable(facts: dict) -> bool:
    """Whether the mask grid differs from the v1 default (10 m, one-pixel lines)."""
    resolution = facts.get("resolution_m")
    return bool(facts.get("boundary_width_m")) or bool(
        resolution and float(resolution) != _DEFAULT_MASK_RESOLUTION_M
    )


#: The grid sentence by which of (resolution, line width) is recorded.
_GRID_SENTENCES = {
    (True, True): "Masks are {r:g} m per pixel, with field boundary lines {w:g} m wide.",
    (True, False): (
        "Masks are {r:g} m per pixel, with field boundary lines burned into every pixel "
        "they touch (one to two pixels wide)."
    ),
    (False, True): "Field boundary lines in the masks are {w:g} m wide.",
}


def _grid_sentence(facts: dict) -> str | None:
    """The mask pixel size and boundary line width, when they differ from the default."""
    resolution, width = facts.get("resolution_m"), facts.get("boundary_width_m")
    template = _GRID_SENTENCES.get((bool(resolution), bool(width)))
    if template is None or not _grid_is_notable(facts):
        return None
    return template.format(r=resolution or 0, w=width or 0)


def _has_semantic_mask(stats: dict) -> bool:
    return any(m.startswith("semantic") for m in stats.get("mask_types") or [])


def _mask_notes(stats: dict, *, grid: bool = True) -> list[str]:
    """Facts about the masks and per-chip files that this collection actually has.

    ``grid=False`` leaves out the pixel size and line width, which the README gives
    under Provenance.
    """
    facts = stats.get("mask_facts") or {}
    grid_note = _grid_sentence(facts) if grid else None
    notes = [
        grid_note,
        _unknown_note(stats, facts),
        _decode_note(stats, facts),
        *_chip_file_notes(stats),
        _narrow_field_note(stats, facts),
        _min_width_note(stats),
        _hidden_fields_note(stats),
    ]
    return [note for note in notes if note]


def _narrow_field_note(stats: dict, facts: dict) -> str | None:
    """Which fields the masks cannot show, by how the collection's lines were drawn.

    A field keeps a pixel only where the pixel's centre is inside it and its own line
    misses the pixel: lines through every pixel they touch leave nothing inside a field
    under about two pixels wide, and wide lines nothing inside one under their width.
    """
    chip_files = stats.get("chip_files") or []
    if "field_boundaries" not in chip_files:
        return None
    width = facts.get("boundary_width_m")
    resolution = facts.get("resolution_m")
    if width:
        limit = f"about the boundary line width ({float(width):g} m)"
    elif resolution:
        limit = f"about two mask pixels ({2 * float(resolution):g} m)"
    else:
        limit = "about two mask pixels"
    text = (
        f"Fields narrower than {limit} can have no pixels of their own in the masks, "
        "because their boundary lines cover them. They are still in "
        "`<chip>_fields.parquet` with their ids"
    )
    if "instance_labels" in chip_files:
        text += ", but not in `<chip>_instance_labels.json`"
    return text + "."


def _min_width_note(stats: dict) -> str | None:
    """How many fields were dropped because they are narrower than min_field_width."""
    count = _dropped(stats, "narrow_fields")
    if not count:  # the option was on but found nothing to drop
        return None
    width = float(stats["narrow_fields"].get("min_width", 0))
    fields, them = ("field", "it") if count == 1 else ("fields", "them")
    was = "was" if count == 1 else "were"
    return (
        f"{count:,} {fields} narrower than {width:g} m (twice the area over the perimeter) "
        f"{was} left out of the masks, boundary lines, per-chip outlines and chip statistics. "
        f"The full fields table (`fields`) still has {them}."
    )


def _hidden_fields_note(stats: dict) -> str | None:
    """How many fields were dropped because the instance mask could not show them."""
    hidden = stats.get("hidden_fields")
    count = int((hidden or {}).get("dropped", 0))
    if not count:  # the option was on but found nothing to drop
        return None
    share = float(hidden.get("share", 0))
    fields, each, them = (
        ("field was", "it", "it") if count == 1 else ("fields were", "each", "them")
    )
    return (
        f"{count:,} {fields} left out of the masks, boundary lines, per-chip outlines and "
        f"chip statistics because at least {share:.0%} of {each} lies under fields drawn over "
        "it in the instance mask (duplicate or nested polygons the mask can't show). The "
        f"full fields table (`fields`) still has {them}."
    )


def _chip_file_notes(stats: dict) -> list[str]:
    return [_CHIP_FILE_NOTES[key] for key in stats.get("chip_files") or []]


def _decode_note(stats: dict, facts: dict) -> str | None:
    """How the DECODE masks scale on a v2 grid: they stay one mask pixel wide."""
    has_decode = any(m.startswith("decode_") for m in stats.get("mask_types") or [])
    resolution = facts.get("resolution_m")
    if not (has_decode and resolution and _grid_is_notable(facts)):
        return None
    return _ring_sentence(resolution, facts.get("boundary_width_m")) + _pixel_sentence(resolution)


def _ring_sentence(resolution: float, width: float | None) -> str:
    """The DECODE ring's width, set against the boundary lines' when those differ."""
    text = (
        "The DECODE boundary is the one-pixel inner ring of each field, so it is "
        f"{resolution:g} m wide"
    )
    if width and float(width) != float(resolution):
        text += f" rather than the {width:g} m of the boundary lines"
    return text + "."


def _pixel_sentence(resolution: float) -> str:
    """What ``decode_distance_max_px`` counts, when a pixel is not v1's 10 m."""
    if float(resolution) == _DEFAULT_MASK_RESOLUTION_M:
        return ""
    return f" `decode_distance_max_px` counts {resolution:g} m mask pixels."


def _unknown_note(stats: dict, facts: dict) -> str | None:
    """What mask value 3 means, when the semantic masks hold it."""
    unknown = facts.get("unknown")
    return _UNKNOWN_NOTES[unknown] if unknown and _has_semantic_mask(stats) else None


def _season_sentence(season: str, summary: dict) -> str:
    text = f"{season.capitalize()} imagery"
    if summary.get("min") and summary.get("max"):
        text += f" was acquired between {summary['min']} and {summary['max']}"
    if summary.get("cloud_cover_avg") is not None:
        text += (
            f", averaging {summary['cloud_cover_avg']:.1f}% cloud cover "
            f"(worst {summary['cloud_cover_max']:.1f}%)"
        )
    return text + "."


def _chips_have(count: int) -> str:
    return f"{count:,} chip has" if count == 1 else f"{count:,} chips have"


def _them(count: int) -> str:
    return "it" if count == 1 else "them"


def _imagery_block(stats: dict) -> str:
    imagery = stats["imagery"]
    if not imagery:
        return ""
    lines = []
    if imagery["chips_with_scenes"]:
        lines.append(
            f"{_chips_have(imagery['chips_with_scenes'])} Sentinel-2 scenes selected for "
            f"{_them(imagery['chips_with_scenes'])}, "
            "one in the planting window and one in the harvest window of the crop calendar."
        )
        lines += [_season_sentence(s, imagery[s]) for s in SEASONS if imagery.get(s)]
    if imagery["chips_with_mosaics"]:
        lines.append(
            f"{_chips_have(imagery['chips_with_mosaics'])} Sentinel-2 quarterly cloudless "
            f"mosaics selected for {_them(imagery['chips_with_mosaics'])}, one for each quarter "
            "(Q1-Q4) of a single year."
        )
    return " ".join(lines)


def _mask_notes_block(stats: dict) -> str:
    notes = _mask_notes(stats, grid=False)
    if not notes:
        return ""
    return "About the masks and the files beside them:\n\n" + "\n".join(f"- {n}" for n in notes)


def _readme_contents(stats: dict) -> str:
    blocks = [
        "## What is in this collection",
        _contents_paragraph(stats),
        _split_block(stats),
        _coverage_block(stats),
        _mask_block(stats),
        _mask_notes_block(stats),
        _imagery_block(stats),
    ]
    return "\n\n".join(b for b in blocks if b)


def _readme_crops(stats: dict) -> str:
    crops = stats["top_crops"]
    if not crops:
        return ""
    rows = [[name or f"HCAT {code}", str(code), f"{share:.1%}"] for code, name, share in crops]
    covered = sum(share for _, _, share in crops)
    if stats.get("crop_basis") == "chips":
        lead = (
            "These classes are dominant in the most chips. Each share is of "
            f"all chips; together these classes are dominant in {covered:.1%} of them:"
        )
    else:
        lead = (
            "These classes cover most of the area of the fields that make the masks. Each "
            f"share is of that whole area; together these classes cover {covered:.1%} of it:"
        )
    return f"## Crops\n\nCrops are harmonized to the EuroCrops HCAT taxonomy. {lead}\n\n" + _table(
        ["crop", "HCAT code", "share"], rows
    )


def _readme_styles(styles: list[StyleResult]) -> str:
    if not styles:
        return ""
    lines = ["## Styles", "", "Ready-made map styles ship with the collection:", ""]
    for style in styles:
        blurb = STYLE_BLURBS.get(style.style_id, "a map view of this collection")
        default = " (the default view)" if style.default else ""
        lines.append(f"- **{style.title}**{default}: {blurb}.")
    return "\n".join(lines)


def _provider_lines(collection: dict) -> list[str]:
    lines = []
    for provider in collection.get("providers") or []:
        name = str(provider.get("name") or "").strip()
        if not name:
            continue
        roles = ", ".join(provider.get("roles") or []) or "provider"
        lines.append(f"- {_link(name, provider.get('url'))}: {roles}")
    return lines


def _config_lines(collection: dict, config_dict: dict) -> list[str]:
    stages = config_dict.get("stages") or {}
    splits = stages.get("splits") or {}
    masks = stages.get("masks") or {}
    lines = []
    chip_km = (stages.get("chips") or {}).get("km_size") or collection.get("ftw:chip_size_km")
    if chip_km:
        lines.append(f"- Chips are {chip_km:g} km ({chip_km * 1000:,.0f} m) on a side")
    split_type = splits.get("split_type") or collection.get("ftw:split_type")
    if split_type:
        seed = splits.get("random_seed")
        suffix = f", random seed {seed}" if seed is not None else ""
        lines.append(f"- Splits assigned with the `{split_type}` strategy{suffix}")
    return lines + _mask_config_lines(collection, config_dict, masks)


def _provenance_resolution(masks: dict, facts: dict) -> float | None:
    """The config's mask resolution, else the collection's when not the v1 default.

    Every collection records its resolution, so the default one is not repeated.
    """
    if masks.get("resolution"):
        return masks["resolution"]
    return facts["resolution_m"] if _grid_is_notable(facts) else None


def _mask_config_lines(collection: dict, config_dict: dict, masks: dict) -> list[str]:
    """The mask resolution and boundary line width lines of the Provenance section."""
    facts = mask_facts(collection, config_dict)
    resolution = _provenance_resolution(masks, facts)
    lines = []
    if resolution:
        # Configs resolved before the UTM default carry no `utm` key; those were lon/lat.
        grid = " on each chip's own UTM zone grid" if masks.get("utm") else ""
        lines.append(f"- Masks rasterized at {resolution:g} m per pixel{grid}")
    if facts["boundary_width_m"]:
        lines.append(f"- Field boundary lines are {facts['boundary_width_m']:g} m wide")
    elif _grid_is_notable(facts):
        lines.append(
            "- Field boundary lines are burned into every pixel they touch (one to two pixels wide)"
        )
    return lines


def _readme_provenance(collection: dict, config_dict: dict) -> str:
    lines = _provider_lines(collection)
    if collection.get("license"):
        lines.append(f"- {_LICENSE_SCOPE}: {_license_link(collection)}")
    via = _via_link(collection)
    if via:
        lines.append(f"- Derived from {_link(*via)}")
    lines += _config_lines(collection, config_dict)
    if not lines:
        return ""
    return "## Provenance\n\n" + "\n".join(lines)


def _use_lines(stats: dict) -> list[str]:
    """Suggestions the collection can actually support, given what was measured."""
    columns = stats.get("chip_columns") or []
    if stats.get("split_counts"):
        lines = [
            "- Training and evaluating field boundary delineation models on the pre-assigned, "
            "reproducible split."
        ]
    else:
        lines = [
            "- Training and evaluating field boundary delineation models against the chip "
            "label masks."
        ]
    if "grid_id" in columns:
        lines.append(
            "- Comparing model performance across regions by filtering chips on `grid_id`."
        )
    elif "id" in columns:
        lines.append(
            "- Comparing model performance across regions by filtering chips on `id`, which "
            "carries the grid cell each chip was cut from."
        )
    if stats.get("top_crops"):
        lines.append(
            "- Sampling field polygons for crop-type work, using the harmonized HCAT codes."
        )
    return lines


def _readme_uses(stats: dict) -> str:
    return "## Suggested uses\n\n" + "\n".join(_use_lines(stats))


def _limitation_lines(stats: dict) -> list[str]:
    """Caveats true of every FTW chip collection, plus the ones this collection earns."""
    presence_only = (stats.get("mask_facts") or {}).get("unknown") == "presence_only"
    lines = [_PRESENCE_ONLY_SOURCE if presence_only else _DECLARED_SOURCE]
    lines += _imagery_caveats(stats.get("imagery"), stats.get("item_properties") or [])
    lines.append(_PRESENCE_ONLY_GAPS if presence_only else _DECLARED_GAPS)
    return lines


_DECLARED_SOURCE = (
    "- Masks are derived from field boundaries declared for a given year; parcels that "
    "changed shape, were subdivided or merged after that declaration are not reflected."
)
_DECLARED_GAPS = (
    "- Chips on the border of the source dataset may be only partly covered by field "
    "boundaries, and empty area there means unmapped, not fieldless."
)
_PRESENCE_ONLY_SOURCE = (
    "- Masks are derived from field outlines mapped for a given year, such as fields "
    "digitised over imagery. They hold only the fields that were mapped: a field that was "
    "missed, or that changed after it was mapped, is not reflected."
)
_PRESENCE_ONLY_GAPS = (
    "- The labels say where fields are, not where they are not, so unlabelled area in any "
    "chip, not only at the edge of the source dataset, may or may not be field."
)


def _imagery_caveats(imagery: dict | None, item_properties: list[str]) -> list[str]:
    """The caveats of the imagery the collection actually has, scenes and/or mosaics."""
    if not imagery:
        return []
    lines = []
    if imagery.get("chips_with_scenes"):
        lines.append(
            "- Scenes are chosen against a crop calendar, so acquisition dates and cloud cover "
            "vary between chips; check `eo:cloud_cover` on the season child items."
        )
    if imagery.get("chips_with_mosaics"):
        # Chip items an older ftwd wrote carry the share on the children alone.
        where = (
            "`ftw:q1_nodata_pct` to `ftw:q4_nodata_pct` on the chip item (or `ftw:nodata_pct` "
            "on each quarter's child item)"
            if "ftw:q1_nodata_pct" in item_properties
            else "`ftw:nodata_pct` on each quarter's child item"
        )
        lines.append(
            "- Quarterly mosaics are cloudless composites, but where every scene of a quarter "
            f"was cloudy they have no data (-32768) rather than the chip being dropped; check {where}."
        )
    return lines


def _readme_limitations(stats: dict) -> str:
    return "## Limitations\n\n" + "\n".join(_limitation_lines(stats))


def _readme_access(collection: dict) -> str:
    items = _asset_href(collection, "items", "items.parquet")
    return (
        "## Access\n\n"
        f"`{items}` mirrors every chip item, so the whole collection can be queried without "
        "walking the catalog:\n\n"
        "```sql\n"
        "INSTALL spatial; LOAD spatial;\n"
        f"SELECT * FROM read_parquet('{items}') LIMIT 5;\n"
        "```\n\n"
        f"See {_link('AGENTS.md', 'AGENTS.md')} for the schema, field notes and more queries."
    )


def _field_embeddings_section(collection: dict) -> str:
    """How to read the per-field embedding statistics, and the terms they come with."""
    from ftw_dataset_tools.api.field_embeddings import AEF, OLMOEARTH

    asset = (collection.get("assets") or {}).get("field_embeddings")
    if not asset:
        return ""
    href = _asset_href(collection, "field_embeddings", "field_embeddings.parquet")
    fields = _asset_href(collection, "fields", "fields.parquet")
    columns = asset.get("table:columns") or [{"name": "id"}]
    id_col = columns[0]["name"]
    included = asset.get("ftw:embedding_products", [AEF.key, OLMOEARTH.key])
    bullets = []
    if AEF.key in included:
        bullets.append(f"- `aef_*`: {_link(AEF.title, AEF.url)}. {AEF.notes} {AEF.license}.")
    if OLMOEARTH.key in included:
        bullets.append(
            f"- `olmoearth_*`: {_link(OLMOEARTH.title, OLMOEARTH.url)}. {OLMOEARTH.notes} "
            f"{_link('OlmoEarth Artifact License', OLMOEARTH.license)}: cite Ai2, and its "
            "use restrictions (Section 2) apply to anything derived from these columns."
        )
    if not bullets:
        bullets.append("- No embedding product covers this dataset's year; the columns are empty.")
    return (
        "## Field embeddings\n\n"
        f"`{href}` has one row per field in `{fields}`, keyed by `{id_col}`. For each "
        "product it holds the mean (`<product>_mean`) and standard deviation "
        "(`<product>_std`, population std) of every embedding dimension over the field's "
        "10 m pixels, as "
        "64-value float lists, and the pixels used (`<product>_pixels`):\n\n"
        + "\n".join(bullets)
        + "\n\n"
        "A field takes the pixels whose centre is inside it; a field too small to hold one "
        "uses every pixel it touches (`pixel_rule = 'touched'`). The values are already "
        "dequantised. Fields with no pixels a product covers have no value for it.\n\n"
        "```sql\n"
        "INSTALL spatial; LOAD spatial;\n"
        f"SELECT f.*, e.aef_mean, e.olmoearth_mean FROM read_parquet('{fields}') f\n"
        f"JOIN read_parquet('{href}') e USING ({id_col}) LIMIT 5;\n"
        "```"
    )


def render_readme(
    collection: dict, stats: dict, styles: list[StyleResult], config_dict: dict
) -> str:
    """The collection's README, with every section backed by a measured number."""
    return _join(
        [
            _readme_title(collection),
            _readme_contents(stats),
            _readme_crops(stats),
            _readme_styles(styles),
            _readme_provenance(collection, config_dict),
            _readme_uses(stats),
            _readme_limitations(stats),
            _readme_access(collection),
            _field_embeddings_section(collection),
        ]
    )


# --------------------------------------------------------------------------- #
# AGENTS sections
# --------------------------------------------------------------------------- #


def _agents_overview(collection: dict, stats: dict) -> str:
    title = collection.get("title") or collection.get("id") or "Collection"
    lines = [f"# {title}", "", "## Overview", "", str(collection.get("description") or title)]
    detail = f"It contains {_counts(stats)}."
    if stats["split_counts"]:
        splits = ", ".join(f"{name} {count:,}" for name, count in stats["split_counts"].items())
        detail += f" Chips are pre-assigned to benchmark splits ({splits})."
    lines += ["", detail]
    if collection.get("license"):
        lines.append(f"\n{_LICENSE_SCOPE}: {_license_link(collection)}.")
    return "\n".join(lines)


def _agents_access(collection: dict) -> str:
    assets = collection.get("assets") or {}
    lines = ["## Accessing the data", ""]
    if assets:
        lines.append("The collection ships these files alongside `collection.json`:")
        lines.append("")
        rows = [
            [
                f"`{_asset_href(collection, key, key)}`",
                str(asset.get("title") or ASSET_NOTES.get(key, key)),
            ]
            for key, asset in assets.items()
        ]
        lines.append(_table(["file", "what it is"], rows))
        lines.append("")
    lines += [
        "Query them with DuckDB from inside the collection directory, so the relative paths "
        "below resolve:",
        "",
        "```sql",
        "INSTALL spatial; LOAD spatial;",
        f"SELECT * FROM read_parquet('{_asset_href(collection, 'items', 'items.parquet')}') "
        "LIMIT 5;",
        "```",
    ]
    return "\n".join(lines)


def _note_lines(names: list[str], notes: dict[str, str], fallback: str) -> list[str]:
    return [f"- `{name}`: {notes.get(name, fallback)}" for name in names]


# Notes that describe ids made unique by the build: only true of a fields file that is.
_ID_NOTES = ("id", "source_id")


def _field_ids_unique(fields: Path, columns: list[str]) -> bool:
    """Whether the fields file's ids are unique, as the build makes them.

    An output directory an older ftwd built can still repeat ids; the docs stage may
    run on it without a rebuild, so this is measured rather than assumed.
    """
    return "id" in columns and not field_ids.find_duplicate_ids(fields)


def _field_notes(stats: dict) -> list[str]:
    """The fields columns to describe, leaving out the id notes when ids repeat."""
    present = set(stats.get("field_columns") or [])
    if not stats.get("field_ids_unique"):
        present -= set(_ID_NOTES)
    return [c for c in FIELD_COLUMN_NOTES if c in present]


def _agents_schema(stats: dict) -> str:
    lines = ["## Schema & field notes", ""]
    columns = stats.get("chip_columns") or []
    if columns:
        lines += ["Columns in the chips table:", ""]
        lines += _note_lines(columns, CHIP_COLUMN_NOTES, "carried through from the source dataset")
        lines.append("")
    field_notes = _field_notes(stats)
    if field_notes:
        lines += ["Columns in the fields table set by FTW (the rest come from the source):", ""]
        lines += _note_lines(field_notes, FIELD_COLUMN_NOTES, "")
        lines.append("")
    properties = stats.get("item_properties") or []
    if properties:
        lines += ["FTW properties on each STAC item:", ""]
        lines += _note_lines(
            properties, ITEM_PROPERTY_NOTES, "set by the FTW pipeline; see the item JSON"
        )
        lines.append("")
    lines += _agents_mask_lines(stats)
    if len(lines) == 2:
        return ""
    return "\n".join(lines).strip()


def _agents_mask_lines(stats: dict) -> list[str]:
    """The label rasters and the notes about them, for the schema section."""
    return _label_raster_lines(stats.get("mask_types") or []) + _bulleted(
        "About the masks and the files beside them:", _mask_notes(stats)
    )


def _label_raster_lines(masks: list[str]) -> list[str]:
    if not masks:
        return []
    names = ", ".join(f"`{m}`" for m in masks)
    return [f"Label rasters available as item assets: {names}.", ""]


def _bulleted(title: str, notes: list[str]) -> list[str]:
    """``title`` and a bullet per note, or nothing without notes."""
    return [title, "", *(f"- {note}" for note in notes)] if notes else []


def _split_quality_note(split_type: str | None) -> str | None:
    """Caveat about split leakage risk, worded to match how splits were assigned.

    ``None`` when the split strategy is unknown, so no unsupported claim is made.
    """
    if not split_type:
        return None
    if split_type.startswith("block"):
        return (
            "- Respect the pre-assigned splits: they are spatially blocked, so resampling "
            "chips at random leaks information between train and test."
        )
    if split_type == "random-uniform":
        return (
            "- Chips were assigned to splits uniformly at random; nearby chips can fall in "
            "different splits, so spatial leakage between train and test is possible."
        )
    if split_type == "predefined":
        return "- The splits came from the source dataset rather than being assigned here."
    return None


def _agents_quality(stats: dict) -> str:
    lines = ["## Data quality & usage notes", ""]
    quantiles = stats.get("coverage_quantiles") or {}
    if quantiles:
        median = quantiles.get(50)
        low = quantiles.get(5)
        lines.append(
            f"- Field coverage is uneven: the median chip is {median:.1f}% mapped field while "
            f"the bottom 5% sit at or below {low:.1f}%. Filter on `field_coverage_pct` when "
            "sparse chips would skew an evaluation."
        )
    if (stats.get("mask_facts") or {}).get("unknown") == "presence_only":
        lines += [_PRESENCE_ONLY_SOURCE, _PRESENCE_ONLY_GAPS]
    else:
        lines += [
            "- Masks are derived from boundaries declared for one year; later parcel changes "
            "are not reflected.",
            "- Empty area inside a chip means unmapped, not necessarily fieldless.",
            "- Chips on the dataset border may be only partly covered by the source boundaries.",
        ]
    lines += _imagery_caveats(stats.get("imagery"), stats.get("item_properties") or [])
    if stats.get("split_counts"):
        note = _split_quality_note(stats.get("split_type"))
        if note:
            lines.append(note)
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, bytes | memoryview):
        return f"<{len(bytes(value))} bytes>"
    text = str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _query_block(title: str, sql: str, rows: list[tuple]) -> str:
    lines = [f"### {title}", "", "```sql"]
    if "ST_" in sql:  # a fresh DuckDB session doesn't have the spatial functions
        lines.append("INSTALL spatial; LOAD spatial;")
    lines.append(sql + ";")
    if rows:
        lines += [f"-- result: {' | '.join(_cell(v) for v in row)}" for row in rows[:RESULT_ROWS]]
        if len(rows) > RESULT_ROWS:
            lines.append(f"-- result: ... {len(rows) - RESULT_ROWS} more rows")
    else:
        lines.append("-- result: (no rows)")
    lines.append("```")
    return "\n".join(lines)


def _agents_queries(queries: list[tuple[str, str, list[tuple]]]) -> str:
    intro = (
        "## Example queries\n\n"
        "Every query below was run against this collection when this file was written; the "
        "`-- result:` lines are its first rows. Run them from the collection directory."
    )
    return "\n\n".join([intro, *(_query_block(t, sql, rows) for t, sql, rows in queries)])


def _agents_related(collection: dict) -> str:
    via = _via_link(collection)
    if via:
        return (
            "## Related collections\n\n"
            f"The field boundaries here come from {_link(*via)}; consult it for the original "
            "attributes, licensing terms and update cadence."
        )
    return (
        "## Related collections\n\n"
        "This collection stands alone: no upstream or sibling collection is declared in its "
        "STAC links."
    )


def render_agents(
    collection: dict, stats: dict, queries: list[tuple[str, str, list[tuple]]]
) -> str:
    """The collection's agent guide, using the Portolan headings."""
    return _join(
        [
            _agents_overview(collection, stats),
            _agents_access(collection),
            _agents_schema(stats),
            _agents_quality(stats),
            _agents_queries(queries),
            _field_embeddings_section(collection),
            _agents_related(collection),
        ]
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def write_docs(
    output_dir: Path | str,
    collection_json_path: Path | str,
    chips_parquet: Path | str,
    fields_parquet: Path | str,
    styles: list[StyleResult],
    config_dict: dict,
    *,
    readme: bool = True,
    agents: bool = True,
) -> list[Path]:
    """Measure the collection, run the documented queries and write the documents."""
    output_dir = Path(output_dir)
    collection = _read_json(Path(collection_json_path))
    stats = collect_stats(output_dir, chips_parquet, fields_parquet, config_dict)

    written: list[Path] = []
    if readme:
        path = output_dir / "README.md"
        path.write_text(render_readme(collection, stats, styles, config_dict), encoding="utf-8")
        written.append(path)
        logger.info("docs: README.md")
    if agents:
        queries = run_agents_queries(output_dir, collection)
        path = output_dir / "AGENTS.md"
        path.write_text(render_agents(collection, stats, queries), encoding="utf-8")
        written.append(path)
        logger.info("docs: AGENTS.md")
    return written


# --------------------------------------------------------------------------- #
# Registration on the saved collection
# --------------------------------------------------------------------------- #

TILE_TITLES = {
    "chips_tiles": "Chips (PMTiles)",
    "fields_tiles": "Field boundaries (PMTiles)",
}

DOC_LINKS = {
    "README.md": ("describedby", "Collection README"),
    "AGENTS.md": ("agents", "Collection agent guide"),
}

PMTILES_MEDIA_TYPE = "application/vnd.pmtiles"
STYLE_MEDIA_TYPE = "application/vnd.mapbox.style+json"


def _tile_asset(key: str, path: Path) -> dict:
    return {
        "href": f"./{path.name}",
        "type": PMTILES_MEDIA_TYPE,
        "title": TILE_TITLES.get(key, key),
        "roles": ["visual"],
        "file:size": path.stat().st_size,
    }


def _style_asset(style: StyleResult) -> dict:
    return {
        "href": f"./styles/{style.style_id}.json",
        "type": STYLE_MEDIA_TYPE,
        "title": style.title,
        "roles": ["style", "default"] if style.default else ["style"],
    }


def _doc_links(docs: list[Path]) -> list[dict]:
    links = []
    for doc in docs:
        entry = DOC_LINKS.get(Path(doc).name)
        if entry is None:
            continue
        rel, title = entry
        links.append(
            {"rel": rel, "href": f"./{Path(doc).name}", "type": "text/markdown", "title": title}
        )
    return links


def _prune_managed_assets(assets: dict, tiles: dict[str, Path], styles: list[StyleResult]) -> None:
    """Drop tile and style assets this run did not produce, leaving all others alone."""
    keep = set(tiles) | {f"style-{style.style_id}" for style in styles}
    stale = [
        key
        for key in assets
        if key not in keep and (key in TILE_TITLES or key.startswith("style-"))
    ]
    for key in stale:
        del assets[key]


def _prune_doc_links(links: list[dict], docs: list[Path]) -> list[dict]:
    """Drop the README/AGENTS links whose document this run did not write."""
    kept = {f"./{Path(doc).name}" for doc in docs}
    managed = {(rel, f"./{name}") for name, (rel, _) in DOC_LINKS.items()}
    return [
        link
        for link in links
        if (link.get("rel"), link.get("href")) not in managed or link.get("href") in kept
    ]


def _merge_links(existing: list[dict], new: list[dict]) -> list[dict]:
    """Append links, replacing in place any that share a rel and href."""
    merged = list(existing)
    for link in new:
        key = (link["rel"], link["href"])
        for index, current in enumerate(merged):
            if (current.get("rel"), current.get("href")) == key:
                merged[index] = link
                break
        else:
            merged.append(link)
    return merged


def sync_style_assets(collection: dict, styles: list[StyleResult]) -> bool:
    """Make a collection's style assets exactly ``styles``; True if that changed it.

    For a collection whose tile archives are not on disk (a backfill): its tile
    assets and every other asset are left as they are. Only the fields this module
    writes are compared and set, so fields a later step added to a kept style
    (``file:size``) stay.
    """
    assets = collection.setdefault("assets", {})
    before = {key: value for key, value in assets.items() if key.startswith("style-")}
    wanted = {f"style-{style.style_id}": _style_asset(style) for style in styles}
    if before.keys() == wanted.keys() and all(
        {name: before[key].get(name) for name in entry} == entry for key, entry in wanted.items()
    ):
        return False
    _prune_managed_assets(assets, {key: Path(key) for key in assets if key in TILE_TITLES}, styles)
    for key, entry in wanted.items():
        assets[key] = {**before.get(key, {}), **entry}
    return True


def register_docs_assets(
    collection_json_path: Path | str,
    *,
    tiles: dict[str, Path],
    styles: list[StyleResult],
    docs: list[Path],
) -> None:
    """Make an already-written ``collection.json`` describe exactly these tiles, styles and docs.

    The collection is edited as JSON rather than re-serialised through pystac, so
    everything the stac stage wrote (key order, extension fields) survives
    untouched. Re-running replaces assets with the same key and links with the
    same rel and href instead of duplicating them, and drops the tile, style and
    document entries a previous run wrote that this one did not produce — so a
    collection never advertises a PMTiles archive or style that is no longer on
    disk. Assets and links outside those the docs stage owns are left alone.
    """
    path = Path(collection_json_path)
    collection = json.loads(path.read_text(encoding="utf-8"))

    assets = collection.setdefault("assets", {})
    _prune_managed_assets(assets, tiles, styles)
    for key, tile_path in tiles.items():
        assets[key] = _tile_asset(key, Path(tile_path))
    for style in styles:
        assets[f"style-{style.style_id}"] = _style_asset(style)

    links = _prune_doc_links(collection.get("links", []), docs)
    collection["links"] = _merge_links(links, _doc_links(docs))
    path.write_text(json.dumps(collection, indent=2) + "\n", encoding="utf-8")
