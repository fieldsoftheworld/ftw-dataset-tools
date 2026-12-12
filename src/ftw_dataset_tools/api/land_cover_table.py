"""Land cover for a table of chips keyed by (id, year), such as a catalog's root chips table.

The root chips table of a benchmark catalog has one row per dataset chip, so a location
appears once per dataset and year. This module writes one row per distinct (id, year)
with the chip's Impact Observatory class shares as flat columns:

- ``landcover_year``, ``landcover_year_exact``: the IO map read, chosen as in
  :mod:`land_cover` (the chip's year, or the nearest year IO has for its tile).
- ``landcover_<class>_pct`` for each class in ``IO_CLASSES``: the class's share of the
  chip's valid pixels, in percent, so they sum to 100 (up to rounding to two decimals).
- ``landcover_nodata_pct``: the share of the chip's counted pixels without a class.
- ``landcover_dominant``: the IO name of the class with the most pixels, ties going to
  the lower class code.

A chip whose tile has no IO map gets nulls. Each chip is read once per map: the keys
(at_2024, at_2025) that both resolve to IO 2023 share one read.

Values can differ slightly from the per-dataset ``ftw:landcover_*`` of :mod:`land_cover`:
a chip across a zone or latitude-band edge reads every tile it touches (a tile without
the map year leaves its part as nodata), the tile is the id's zone with the band of the
chip's centre, footprints across the antimeridian are unwrapped, and values outside
``IO_CLASSES`` count as nodata.

The run is resumable: rows are written to ``<output>.parts/`` as they finish, and a rerun
skips the keys already there, provided the parts' manifest (format version, ftwd version,
source, columns) matches. A finished run without failures deletes the parts, so running
it again recomputes everything. A chip that still cannot be read after a few attempts is
written to ``<output stem>_failures.parquet`` instead and retried by the next run; a map
that cannot be opened fails the rest of its task at once, and failed tasks on
``max_failed_tasks`` different maps in a row stop the run.

For the full root chips table (3.09M rows), loading and planning peak at about 5 GB of
memory (measured 4.6 GB).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import warnings
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import shapely
from pystac_client.exceptions import APIError
from rasterio._err import CPLE_BaseError
from rasterio.errors import NotGeoreferencedWarning, RasterioError
from requests import RequestException

from ftw_dataset_tools import __version__
from ftw_dataset_tools.api import land_cover
from ftw_dataset_tools.api.chips_io import parquet_columns
from ftw_dataset_tools.api.geo import ensure_spatial_loaded, sql_path
from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS, run_in_parallel
from ftw_dataset_tools.api.logging_config import capture_logs, get_logger, replay

if TYPE_CHECKING:
    import logging
    from collections.abc import Callable, Iterator, Sequence

    from rasterio.io import DatasetReader

    from ftw_dataset_tools.api.imagery.parallel import ParallelOutcome

__all__ = [
    "CLASS_COLUMNS",
    "DEFAULT_WORKERS",
    "OUTPUT_COLUMNS",
    "VALUE_COLUMNS",
    "YEAR_FROM_DATASET",
    "LandCoverTableError",
    "LandCoverTableResult",
    "class_shares",
    "land_cover_table",
]

logger = get_logger(__name__)

PREFIX = "landcover"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


#: One share column per IO class, in class-code order (``landcover_snow_ice_pct``, ...).
CLASS_COLUMNS = tuple(f"{PREFIX}_{_slug(name)}_pct" for name in land_cover.IO_CLASSES.values())
NODATA_COLUMN = f"{PREFIX}_nodata_pct"
DOMINANT_COLUMN = f"{PREFIX}_dominant"
OUTPUT_COLUMNS = (
    "id",
    "year",
    "landcover_year",
    "landcover_year_exact",
    DOMINANT_COLUMN,
    *CLASS_COLUMNS,
    NODATA_COLUMN,
)
#: The columns a chips table gets: everything but the (id, year) key.
VALUE_COLUMNS = OUTPUT_COLUMNS[2:]

DEFAULT_WORKERS = 16
CHIPS_PER_READ = 250
# Rows held in memory before they are written as a part.
ROWS_PER_PART = 20_000

READ_ATTEMPTS = 4
READ_BACKOFF_S = 2.0
# Must be bumped whenever a code change alters the values a run writes (shares, nodata,
# tile choice, year resolution, columns), so parts written before the change are never
# resumed into the same output. 2: multi-tile chips read through the merge even when a
# tile lacks the map year.
FORMAT_VERSION = 2
MANIFEST_NAME = "manifest.json"

# Different maps whose tasks read no chip, in a row, before the run stops: IO is down.
MAX_FAILED_TASKS = 20

#: Errors worth another attempt: GDAL, HTTP and STAC I/O. Anything else is a bug or bad
#: input and stops the run as a LandCoverTableError.
_IO_ERRORS = (RasterioError, CPLE_BaseError, OSError, RequestException, APIError)

_CODES = np.array(list(land_cover.IO_CLASSES), dtype=np.int64)
_NAMES = tuple(land_cover.IO_CLASSES.values())
#: ``at_2024``, and ``at_2024_background`` for a background collection.
YEAR_FROM_DATASET = r"_(\d{4})(?:_background)?$"
# GDAL retries the HTTP errors it knows are transient before we see them.
_GDAL_ENV = {**land_cover.GDAL_ENV, "GDAL_HTTP_MAX_RETRY": "3", "GDAL_HTTP_RETRY_DELAY": "1"}

_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("year", pa.int32()),
        ("landcover_year", pa.int32()),
        ("landcover_year_exact", pa.bool_()),
        (DOMINANT_COLUMN, pa.string()),
        *[(column, pa.float64()) for column in (*CLASS_COLUMNS, NODATA_COLUMN)],
    ]
)
_FAILURE_SCHEMA = pa.schema([("id", pa.string()), ("year", pa.int32()), ("error", pa.string())])


class LandCoverTableError(Exception):
    """The chips table can't be used, or a chip can't be counted for a reason other than I/O."""


@dataclass
class LandCoverTableResult:
    """What a run did. Counts are of distinct (id, year) keys."""

    output_path: Path
    keys_total: int
    keys_resumed: int
    keys_with_land_cover: int
    keys_nearest_year: int
    keys_without_map: int
    failures: int
    failures_path: Path | None


# ---- shares ---------------------------------------------------------------


def class_shares(counts: np.ndarray) -> dict[str, float | str | None]:
    """The class, nodata and dominant columns for one chip's pixel ``counts``.

    ``counts`` is indexed by pixel value, as from :func:`land_cover.count_classes`.
    Values that are not IO classes count as nodata. A chip with no counted pixel has
    100% nodata.
    """
    padded = np.zeros(max(len(counts), int(_CODES.max()) + 1), dtype=np.int64)
    padded[: len(counts)] = counts
    known = padded[_CODES]
    total, valid = int(padded.sum()), int(known.sum())
    row: dict[str, float | str | None] = dict.fromkeys((DOMINANT_COLUMN, *CLASS_COLUMNS))
    row[NODATA_COLUMN] = 100.0 if total == 0 else round(100.0 * (total - valid) / total, 2)
    if valid == 0:
        return row
    for column, n in zip(CLASS_COLUMNS, known, strict=True):
        row[column] = round(100.0 * int(n) / valid, 2)
    # argmax returns the first maximum, i.e. the lower code on a tie.
    row[DOMINANT_COLUMN] = _NAMES[int(np.argmax(known))]
    return row


# ---- input ----------------------------------------------------------------


@dataclass(frozen=True)
class _Chip:
    chip_id: str
    geometry: dict
    tile_id: str | None
    #: Other tiles the chip reaches into (across a zone or latitude-band edge).
    other_tiles: tuple[str, ...] = ()


def _year_sql(columns: Sequence[str], year_col: str, dataset_col: str) -> str:
    """SQL for a row's year: the year column, else (also per row) the dataset's ``_YYYY``."""
    from_dataset = (
        f"TRY_CAST(regexp_extract(\"{dataset_col}\", '{YEAR_FROM_DATASET}', 1) AS INTEGER)"
    )
    if year_col in columns and dataset_col in columns:
        return f'COALESCE(TRY_CAST("{year_col}" AS INTEGER), {from_dataset})'
    if year_col in columns:
        return f'TRY_CAST("{year_col}" AS INTEGER)'
    if dataset_col in columns:
        logger.info(f"No '{year_col}' column; reading each row's year from '{dataset_col}'")
        return from_dataset
    raise LandCoverTableError(
        f"Chips table has neither a '{year_col}' nor a '{dataset_col}' column to take the year from"
    )


def _drop_known(
    con: duckdb.DuckDBPyConnection, known: Path, id_col: str, year_col: str, dataset_col: str
) -> None:
    """Remove from ``keys`` those (id, year) that ``known`` has a ``landcover_year`` for."""
    columns = parquet_columns(known)
    if "landcover_year" not in columns:
        raise LandCoverTableError(f"{known} has no landcover_year column")
    year = _year_sql(columns, year_col, dataset_col)
    con.execute(f"""
        DELETE FROM keys WHERE (id, year) IN (
            SELECT CAST("{id_col}" AS VARCHAR), {year}
            FROM read_parquet('{sql_path(known)}') WHERE landcover_year IS NOT NULL)
    """)
    kept = con.execute("SELECT count(*) FROM keys").fetchone()[0]
    logger.info(f"{kept:,} chip years are not in {known.name} with land cover")


def _load_keys(
    con: duckdb.DuckDBPyConnection,
    chips_path: Path,
    id_col: str,
    year_col: str,
    dataset_col: str,
    known: Path | None = None,
) -> str:
    """Create the ``keys`` table (distinct id, year) and return the geometry column."""
    try:
        geom_col = _read_keys(con, chips_path, id_col, year_col, dataset_col)
        if known is not None:
            _drop_known(con, known, id_col, year_col, dataset_col)
        return geom_col
    except ValueError as err:
        raise LandCoverTableError(str(err)) from err
    except (duckdb.Error, pa.ArrowException) as err:
        raise LandCoverTableError(f"Cannot read the chips table {chips_path}: {err}") from err


def _read_keys(
    con: duckdb.DuckDBPyConnection, chips_path: Path, id_col: str, year_col: str, dataset_col: str
) -> str:
    geom_col = land_cover._check_chips(chips_path, id_col)
    year = _year_sql(parquet_columns(chips_path), year_col, dataset_col)
    con.execute(f"""
        CREATE TABLE rows AS
        SELECT CAST("{id_col}" AS VARCHAR) AS id, {year} AS year, "{geom_col}" AS geom
        FROM read_parquet('{sql_path(chips_path)}')
        WHERE "{id_col}" IS NOT NULL
    """)
    skipped = con.execute(
        "SELECT count(*) FILTER (year IS NULL), count(*) FILTER (geom IS NULL) FROM rows"
    ).fetchone()
    if skipped[0]:
        logger.warning(f"{skipped[0]:,} rows have no year; left out")
    if skipped[1]:
        logger.warning(f"{skipped[1]:,} rows have no geometry; left out")
    con.execute("""
        CREATE TABLE keys AS
        SELECT DISTINCT id, CAST(year AS INTEGER) AS year FROM rows
        WHERE year IS NOT NULL AND geom IS NOT NULL
    """)
    return geom_col


def _done_keys(con: duckdb.DuckDBPyConnection, parts_dir: Path) -> int:
    """Create the ``done`` table from earlier parts; returns how many input keys it covers."""
    parts = sorted(parts_dir.glob("part-*.parquet"))
    if parts:
        files = ", ".join(f"'{sql_path(p)}'" for p in parts)
        con.execute(f"CREATE TABLE done AS SELECT DISTINCT id, year FROM read_parquet([{files}])")
    else:
        con.execute("CREATE TABLE done (id VARCHAR, year INTEGER)")
    return con.execute("SELECT count(*) FROM keys SEMI JOIN done USING (id, year)").fetchone()[0]


def _pending(con: duckdb.DuckDBPyConnection) -> tuple[dict[str, list[int]], dict[str, _Chip]]:
    """Years still to do per chip id, and each such chip once."""
    years: dict[str, list[int]] = {}
    for chip_id, year in con.execute(
        "SELECT id, year FROM keys ANTI JOIN done USING (id, year) ORDER BY id, year"
    ).fetchall():
        years.setdefault(chip_id, []).append(year)
    rows = con.execute("""
        SELECT r.id, ST_AsWKB(any_value(r.geom)) FROM rows r
        WHERE r.geom IS NOT NULL AND r.id IN (SELECT id FROM keys ANTI JOIN done USING (id, year))
        GROUP BY r.id
    """).fetchall()
    chips = {chip_id: _chip(chip_id, shapely.from_wkb(bytes(wkb))) for chip_id, wkb in rows}
    return years, chips


def _chip(chip_id: str, geom: shapely.Geometry) -> _Chip:
    """A chip with its footprint as GeoJSON and its IO tiles.

    The main tile is the one under the centroid, in the zone an FTW id names; the
    others are the tiles the chip's bounding box also touches.
    """
    geometry = land_cover.unwrap_antimeridian(shapely.geometry.mapping(geom))
    centre = shapely.geometry.shape(geometry).centroid
    tile = land_cover.gzd_for_chip(chip_id, centre.x, centre.y)
    others = tuple(t for t in land_cover.gzds_for_geometry(geometry) if t != tile)
    return _Chip(chip_id, geometry, tile, others)


def _index_bbox(con: duckdb.DuckDBPyConnection) -> tuple[float, float, float, float]:
    """Lon/lat bounds of the pending chips, as stored (so within +-180)."""
    row = con.execute("""
        SELECT min(ST_XMin(geom)), min(ST_YMin(geom)), max(ST_XMax(geom)), max(ST_YMax(geom))
        FROM rows WHERE geom IS NOT NULL AND id IN (SELECT id FROM keys ANTI JOIN done USING (id, year))
    """).fetchone()
    west, south, east, north = row
    return (max(west, -180.0), max(south, -90.0), min(east, 180.0), min(north, 90.0))


# ---- planning -------------------------------------------------------------


@dataclass
class _Unit:
    """One chip read from one map, serving every key that resolved to that map."""

    chip: _Chip
    keys: list[tuple[int, bool]]  # (chip year, exact)
    #: The same year's map of the chip's other tiles, where IO has one. A chip with other
    #: tiles is always read through the merge, so its pixels in a tile without a map
    #: count as nodata rather than not at all.
    other_hrefs: tuple[str, ...] = ()


@dataclass
class _Task:
    href: str
    map_year: int
    units: list[_Unit]
    logs: list[logging.LogRecord] = field(default_factory=list)


def _plan(
    years: dict[str, list[int]],
    chips: dict[str, _Chip],
    index: land_cover.TileIndex,
    chips_per_read: int,
) -> tuple[list[_Task], list[tuple[str, int]]]:
    """Read tasks grouped by map, and the keys without any IO map."""
    by_href: dict[str, tuple[int, dict[str, _Unit]]] = {}
    no_map: list[tuple[str, int]] = []
    for chip_id, chip_years in years.items():
        chip = chips[chip_id]
        available = index.get(chip.tile_id, {}) if chip.tile_id else {}
        for year in chip_years:
            match = land_cover.resolve_year(year, available)
            if match is None:
                no_map.append((chip_id, year))
                continue
            href = available[match.year]
            units = by_href.setdefault(href, (match.year, {}))[1]
            if chip_id not in units:
                units[chip_id] = _Unit(chip, [], _other_hrefs(chip, index, match.year))
            units[chip_id].keys.append((year, match.exact))
    _log_missing_other_tiles(by_href)
    tasks = []
    for href, (map_year, units) in sorted(by_href.items()):
        ordered = [units[k] for k in sorted(units)]  # ids sort by MGRS square: nearby reads
        for start in range(0, len(ordered), chips_per_read):
            tasks.append(_Task(href, map_year, ordered[start : start + chips_per_read]))
    return tasks, no_map


def _log_missing_other_tiles(by_href: dict[str, tuple[int, dict[str, _Unit]]]) -> None:
    """Note the chip reads whose other tiles lack the map year: those pixels are nodata."""
    missing = sum(
        len(unit.other_hrefs) < len(unit.chip.other_tiles)
        for _, units in by_href.values()
        for unit in units.values()
    )
    if missing:
        logger.info(
            f"{missing:,} chip reads reach into a tile with no IO map for their year; "
            "the pixels in that tile count as nodata"
        )


def _other_hrefs(chip: _Chip, index: land_cover.TileIndex, year: int) -> tuple[str, ...]:
    return tuple(index[tile][year] for tile in chip.other_tiles if year in index.get(tile, {}))


# ---- reading --------------------------------------------------------------


def _with_retries(read: Callable[[], object], what: str, on_retry: Callable[[], None]) -> object:
    """Run ``read``, retrying I/O errors with backoff; re-raises the last one.

    ``on_retry`` runs before each new attempt (to reopen the dataset with a fresh
    signature). Errors that are not I/O are raised at once as LandCoverTableError.
    """
    for attempt in range(READ_ATTEMPTS):
        try:
            return read()
        except _IO_ERRORS as err:
            if attempt == READ_ATTEMPTS - 1:
                raise
            logger.debug(f"Retrying {what} after: {err}")
            time.sleep(READ_BACKOFF_S * 2**attempt)
            on_retry()
        except Exception as err:
            raise LandCoverTableError(f"Cannot count land cover for {what}: {err}") from err
    raise AssertionError("unreachable")


class _Maps:
    """The IO COGs a task reads, each opened on first use.

    ``close`` drops them all, so the next read reopens them with fresh signatures.
    """

    def __init__(self) -> None:
        self._open: dict[str, DatasetReader] = {}
        #: The COG the last ``counts`` failed to open, if it failed while opening one.
        self.failed_open: str | None = None

    def _src(self, href: str) -> DatasetReader:
        if href not in self._open:
            try:
                self._open[href] = rasterio.open(land_cover.signed_href(href))
            except Exception:
                self.failed_open = href
                raise
        return self._open[href]

    def counts(self, href: str, unit: _Unit) -> np.ndarray:
        self.failed_open = None
        if not unit.chip.other_tiles:
            return land_cover.chip_class_counts(self._src(href), unit.chip.geometry)
        srcs = [self._src(h) for h in (href, *unit.other_hrefs)]
        return land_cover.merged_class_counts(srcs, unit.chip.geometry)

    def close(self) -> None:
        opened, self._open = self._open, {}
        for src in opened.values():
            with suppress(*_IO_ERRORS):
                src.close()


#: Per unit: the counts, or the error that remained after the retries.
_UnitResult = tuple[_Unit, "np.ndarray | None", "str | None"]


def _count_unit(maps: _Maps, task: _Task, unit: _Unit) -> _UnitResult:
    what = f"chip {unit.chip.chip_id} (IO {task.map_year})"
    try:
        counts = _with_retries(lambda: maps.counts(task.href, unit), what, maps.close)
    except _IO_ERRORS as err:
        logger.warning(f"Could not read {what} after {READ_ATTEMPTS} attempts: {err}")
        return (unit, None, f"{type(err).__name__}: {err}")
    return (unit, counts, None)


def _run_task(task: _Task) -> list[_UnitResult]:
    """Count classes for each of the task's chips, opening the map once.

    When a map can't be opened after the retries, the task's remaining chips fail at
    once with the same error instead of each waiting out its own retries.
    """
    results: list[_UnitResult] = []
    with capture_logs(task.logs), rasterio.Env(**_GDAL_ENV):
        maps = _Maps()
        try:
            for i, unit in enumerate(task.units):
                result = _count_unit(maps, task, unit)
                results.append(result)
                # Only the task's own map failing dooms the rest; a seam chip's other
                # tile failing fails that chip alone.
                if result[1] is None and maps.failed_open == task.href:
                    rest = task.units[i + 1 :]
                    if rest:
                        logger.warning(
                            f"Skipping the task's other {len(rest)} chips: an IO map can't be opened"
                        )
                    results.extend((other, None, result[2]) for other in rest)
                    break
                if result[1] is None:
                    maps.close()
        finally:
            maps.close()
    return results


# ---- output ---------------------------------------------------------------


def _describe(source: land_cover.TileSource | None) -> str:
    if source is None:
        return f"IOLulcSource({land_cover.STAC_API_URL})"
    if isinstance(source, land_cover.IOLulcSource):
        return f"IOLulcSource({source.stac_url})"
    return type(source).__qualname__


def _manifest(source: land_cover.TileSource | None) -> dict:
    """What decides the values in the parts; a resumed run must match it."""
    return {
        "format": FORMAT_VERSION,
        "ftwd": __version__,
        "product": land_cover.PRODUCT,
        "source": _describe(source),
        "columns": list(OUTPUT_COLUMNS),
    }


def _check_manifest(parts_dir: Path, expected: dict) -> None:
    """Refuse to resume parts that a run with other settings or code wrote.

    Without parts there is nothing to resume, and a manifest left from an earlier run
    is replaced with this run's.
    """
    path = parts_dir / MANIFEST_NAME
    if not any(parts_dir.glob("part-*.parquet")):
        if parts_dir.exists():
            _write_manifest(parts_dir, expected)
        return
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        found = None
    if found == expected:
        return
    if isinstance(found, dict):
        changed = sorted(
            k for k in expected.keys() | found.keys() if found.get(k) != expected.get(k)
        )
        why = "differ in " + ", ".join(changed)
    else:
        why = f"have no readable {MANIFEST_NAME}"
    raise LandCoverTableError(
        f"The unfinished rows in {parts_dir} {why} from this run, so they can't be resumed. "
        "Pass --no-resume (resume=False) to start over"
    )


def _write_manifest(parts_dir: Path, manifest: dict) -> None:
    path = parts_dir / MANIFEST_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(path)


class _Writer:
    """Buffers rows and failures; writes rows as numbered parts under ``parts_dir``."""

    def __init__(self, parts_dir: Path, rows_per_part: int, manifest: dict) -> None:
        self.parts_dir = parts_dir
        self.manifest = manifest
        self.rows_per_part = rows_per_part
        self.rows: list[dict] = []
        self.failures: list[dict] = []
        self.written = 0
        self.with_land_cover = 0
        self.nearest = 0
        self.no_map = 0
        self._next = 1 + max(
            (int(p.stem.split("-")[1]) for p in parts_dir.glob("part-*.parquet")), default=0
        )

    def add_no_map(self, keys: Sequence[tuple[str, int]]) -> None:
        for chip_id, year in keys:
            self.rows.append({"id": chip_id, "year": year})
        self.no_map += len(keys)
        self._maybe_flush()

    def add(self, result: _UnitResult, map_year: int) -> None:
        unit, counts, error = result
        if counts is None:
            for year, _ in unit.keys:
                self.failures.append({"id": unit.chip.chip_id, "year": year, "error": error})
            return
        shares = class_shares(counts)
        for year, exact in unit.keys:
            self.rows.append(
                {
                    "id": unit.chip.chip_id,
                    "year": year,
                    "landcover_year": map_year,
                    "landcover_year_exact": exact,
                    **shares,
                }
            )
            self.nearest += not exact
            self.with_land_cover += shares[DOMINANT_COLUMN] is not None
        self._maybe_flush()

    def _maybe_flush(self) -> None:
        if len(self.rows) >= self.rows_per_part:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        if not (self.parts_dir / MANIFEST_NAME).exists():
            _write_manifest(self.parts_dir, self.manifest)
        path = self.parts_dir / f"part-{self._next:06d}.parquet"
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pylist(self.rows, schema=_SCHEMA), tmp)
        tmp.replace(path)  # a part is either whole or absent
        self._next += 1
        self.written += len(self.rows)
        self.rows = []


def _combine(con: duckdb.DuckDBPyConnection, parts_dir: Path, output_path: Path) -> None:
    """Write every part's rows for the input keys to ``output_path``, sorted by id and year."""
    parts = sorted(parts_dir.glob("part-*.parquet"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp")
    if parts:
        files = ", ".join(f"'{sql_path(p)}'" for p in parts)
        query = (
            f"SELECT p.* FROM read_parquet([{files}]) p "
            "SEMI JOIN keys k USING (id, year) ORDER BY id, year"
        )
        table = con.execute(query).fetch_arrow_table().cast(_SCHEMA)
    else:
        table = _SCHEMA.empty_table()
    pq.write_table(table, tmp)
    tmp.replace(output_path)


def _write_failures(failures: list[dict], path: Path) -> Path | None:
    if not failures:
        path.unlink(missing_ok=True)
        return None
    failures.sort(key=lambda row: (row["id"], row["year"]))
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(failures, schema=_FAILURE_SCHEMA), tmp)
    tmp.replace(path)
    return path


# ---- the run --------------------------------------------------------------


def parts_dir_for(output_path: Path) -> Path:
    """Where a run writes its finished rows before combining them."""
    return output_path.with_name(output_path.name + ".parts")


def failures_path_for(output_path: Path) -> Path:
    """Where a run lists the keys it could not read."""
    return output_path.with_name(f"{output_path.stem}_failures.parquet")


def _index(source: land_cover.TileSource, bbox: tuple[float, float, float, float]) -> dict:
    try:
        return _with_retries(lambda: source.index(bbox), "the IO tile index", lambda: None)
    except _IO_ERRORS as err:
        raise LandCoverTableError(f"Cannot search the IO tile index: {err}") from err


class _FailedTasks:
    """Stops the run when tasks on ``limit`` different maps in a row read no chip.

    Only distinct maps count: the tasks of one bad map are submitted together and fail
    fast, so counting them would stop the run over a single bad tile; many different
    maps failing in a row means IO is unreachable.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.hrefs: set[str] = set()

    def record(self, task: _Task, results: list[_UnitResult]) -> None:
        if any(counts is not None for _, counts, _ in results):
            self.hrefs.clear()
            return
        self.hrefs.add(task.href)
        if len(self.hrefs) >= self.limit:
            last = results[-1][2] if results else "no chips"
            raise LandCoverTableError(
                f"Stopped after read tasks on {len(self.hrefs)} different IO maps in a row "
                "could not read any chip "
                f"(last error: {last}). Finished rows are kept; rerun the same command "
                "to resume once IO is reachable"
            )


def _read_all(
    tasks: list[_Task],
    writer: _Writer,
    workers: int,
    progress: Callable[[], None],
    max_failed_tasks: int = MAX_FAILED_TASKS,
) -> None:
    failed = _FailedTasks(max(1, max_failed_tasks))

    def apply(outcome: ParallelOutcome[_Task, list[_UnitResult]]) -> None:
        replay(outcome.task.logs)
        if outcome.error is not None:
            writer.flush()  # keep what is done for the rerun
            raise outcome.error
        for result in outcome.value or []:
            writer.add(result, outcome.task.map_year)
        progress()
        try:
            failed.record(outcome.task, outcome.value or [])
        except LandCoverTableError:
            writer.flush()
            raise

    # reproject() and rasterize build in-memory datasets that warn before their transform
    # is set, inside a catch_warnings() that isn't thread-safe; ignoring the warning
    # before the threads start keeps it out of every thread's saved filters.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        run_in_parallel(tasks, _run_task, apply, workers=min(max(1, workers), MAX_WORKERS))


def _keys_done(writer: _Writer) -> int:
    return writer.written + len(writer.rows) + len(writer.failures)


@dataclass
class _Run:
    """Resolved inputs of one run."""

    output_path: Path
    parts_dir: Path
    con: duckdb.DuckDBPyConnection
    total: int
    resumed: int


@contextmanager
def _open_run(
    chips_file: Path | str,
    output_file: Path | str,
    id_col: str,
    year_col: str,
    dataset_col: str,
    resume: bool,
    manifest: dict,
    known: Path | None = None,
) -> Iterator[_Run]:
    output_path = Path(output_file).resolve()
    parts_dir = parts_dir_for(output_path)
    if not resume and parts_dir.exists():
        shutil.rmtree(parts_dir)
    _check_manifest(parts_dir, manifest)
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        _load_keys(con, Path(chips_file).resolve(), id_col, year_col, dataset_col, known)
        total = con.execute("SELECT count(*) FROM keys").fetchone()[0]
        resumed = _done_keys(con, parts_dir)
        yield _Run(output_path, parts_dir, con, total, resumed)
    finally:
        con.close()


def land_cover_table(
    chips_file: Path | str,
    output_file: Path | str,
    *,
    id_col: str = "id",
    year_col: str = "year",
    dataset_col: str = "dataset",
    source: land_cover.TileSource | None = None,
    workers: int = DEFAULT_WORKERS,
    chips_per_read: int = CHIPS_PER_READ,
    rows_per_part: int = ROWS_PER_PART,
    resume: bool = True,
    max_failed_tasks: int = MAX_FAILED_TASKS,
    on_progress: Callable[[int, int], None] | None = None,
    known_file: Path | str | None = None,
    cache_dir: Path | str | None = None,
) -> LandCoverTableResult:
    """Write the IO land cover of every distinct (id, year) in a chips table to Parquet.

    Args:
        chips_file: (Geo)Parquet in EPSG:4326 with a chip id, a geometry and a year:
            the ``year_col`` column, or else the trailing ``_YYYY`` of ``dataset_col``
            (``at_2024``). Repeated (id, year) rows count once.
        output_file: Parquet to write, one row per (id, year), sorted by both.
        id_col: Chip id column, written as ``id``. An FTW id names the IO tile; other
            ids use the tile under the chip's centroid.
        year_col: Year column, written as ``year``.
        dataset_col: Dataset column, used for the year when ``year_col`` is absent.
        source: Where the IO COGs come from (default: Planetary Computer, signed per open).
        workers: Concurrent read tasks, capped at ``MAX_WORKERS``.
        chips_per_read: Chips per read task; bounds work per task, not the result.
        rows_per_part: Rows per resumable part file.
        resume: Skip the keys finished by an earlier run into the same output.
        max_failed_tasks: Stop the run after tasks on this many different maps in a row
            read no chip (an outage), keeping the finished rows for the rerun.
        on_progress: Called with (keys done, total keys).
        cache_dir: Download the IO maps the run needs to this folder first and read the local
            copies (much faster than remote reads for a large table; a map already there is
            reused, so keep the folder between runs).
        known_file: A chips table that already has land cover (a published root table):
            the (id, year) it has a ``landcover_year`` for are left out of this run.

    Raises:
        LandCoverTableError: If the table lacks the columns or is not in lon/lat, the IO
            index cannot be searched, a chip fails for a reason other than I/O, or
            tasks on ``max_failed_tasks`` different maps in a row fail. Rows finished before the error
            stay in the parts for the next run.
    """
    settings = _Settings(
        workers,
        max(1, chips_per_read),
        rows_per_part,
        max_failed_tasks,
        Path(cache_dir).resolve() if cache_dir else None,
    )
    manifest = _manifest(source)
    known = Path(known_file).resolve() if known_file else None
    with _open_run(
        chips_file, output_file, id_col, year_col, dataset_col, resume, manifest, known
    ) as run:
        return _execute(run, source, settings, on_progress)


@dataclass(frozen=True)
class _Settings:
    workers: int
    chips_per_read: int
    rows_per_part: int
    max_failed_tasks: int
    cache_dir: Path | None = None
    download_workers: int = 16


def _download(href: str, target: Path) -> None:
    """Fetch the COG at ``href`` (signed) to ``target``, through a partial file.

    The file is kept only when its size matches the response's Content-Length.
    """
    import requests

    part = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.part")
    for attempt in range(READ_ATTEMPTS):
        try:
            with requests.get(land_cover.signed_href(href), stream=True, timeout=120) as resp:
                resp.raise_for_status()
                length = resp.headers.get("Content-Length", "")
                # A compressed body's length is not the decoded size.
                expected = (
                    int(length)
                    if length.isdigit() and not resp.headers.get("Content-Encoding")
                    else -1
                )
                with part.open("wb") as out:
                    for block in resp.iter_content(1 << 20):
                        out.write(block)
            if expected >= 0 and part.stat().st_size != expected:
                raise OSError(f"got {part.stat().st_size} of {expected} bytes")
            part.replace(target)
            return
        except (RequestException, OSError) as err:
            if attempt == READ_ATTEMPTS - 1:
                raise LandCoverTableError(f"Cannot download {href}: {err}") from err
            time.sleep(READ_BACKOFF_S * 2**attempt)
        finally:
            part.unlink(missing_ok=True)


def _prefetch(tasks: list[_Task], cache_dir: Path, workers: int) -> None:
    """Download the maps ``tasks`` read that ``cache_dir`` lacks, then point the tasks at them."""
    from concurrent.futures import ThreadPoolExecutor

    hrefs = {t.href for t in tasks} | {h for t in tasks for u in t.units for h in u.other_hrefs}
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = {h: cache_dir / h.split("?", 1)[0].rsplit("/", 1)[-1] for h in hrefs}
    if len(set(local.values())) != len(local):
        raise LandCoverTableError("Two IO maps have the same file name; cannot cache them")
    missing = [h for h, path in local.items() if not path.exists()]
    logger.info(f"Downloading {len(missing)} of {len(hrefs)} IO maps to {cache_dir}")
    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(lambda h: _download(h, local[h]), missing))
    for task in tasks:
        task.href = str(local[task.href])
        for unit in task.units:
            unit.other_hrefs = tuple(str(local[h]) for h in unit.other_hrefs)


def _execute(
    run: _Run,
    source: land_cover.TileSource | None,
    settings: _Settings,
    on_progress: Callable[[int, int], None] | None,
) -> LandCoverTableResult:
    writer = _Writer(run.parts_dir, settings.rows_per_part, _manifest(source))

    def progress() -> None:
        if on_progress is not None:
            on_progress(run.resumed + _keys_done(writer), run.total)

    if run.resumed:
        logger.info(f"Resuming: {run.resumed:,} of {run.total:,} keys already done")
    years, chips = _pending(run.con)
    if years:
        index = _index(source or land_cover.IOLulcSource(sign=False), _index_bbox(run.con))
        tasks, no_map = _plan(years, chips, index, settings.chips_per_read)
        if settings.cache_dir is not None:
            _prefetch(tasks, settings.cache_dir, settings.download_workers)
        n_keys = sum(len(y) for y in years.values())
        logger.info(
            f"Reading IO land cover for {n_keys:,} keys ({len(chips):,} chips, "
            f"{sum(len(t.units) for t in tasks):,} chip reads in {len(tasks):,} tasks)"
        )
        try:
            writer.add_no_map(no_map)
            progress()
            _read_all(tasks, writer, settings.workers, progress, settings.max_failed_tasks)
        finally:
            writer.flush()  # also on an interrupt: keep the rows done for the rerun
    writer.flush()
    _combine(run.con, run.parts_dir, run.output_path)
    return _finish(run, writer)


def _finish(run: _Run, writer: _Writer) -> LandCoverTableResult:
    failures_path = _write_failures(writer.failures, failures_path_for(run.output_path))
    if failures_path is None and run.parts_dir.exists():
        shutil.rmtree(run.parts_dir)
    result = LandCoverTableResult(
        output_path=run.output_path,
        keys_total=run.total,
        keys_resumed=run.resumed,
        keys_with_land_cover=writer.with_land_cover,
        keys_nearest_year=writer.nearest,
        keys_without_map=writer.no_map,
        failures=len(writer.failures),
        failures_path=failures_path,
    )
    logger.info(
        f"Land cover: {result.keys_with_land_cover:,} keys counted this run "
        f"({result.keys_nearest_year:,} from the nearest IO year, "
        f"{result.keys_without_map:,} without an IO map), {result.keys_resumed:,} resumed; "
        f"wrote {run.output_path}"
    )
    if result.failures:
        logger.warning(
            f"{result.failures:,} keys could not be read and are missing from the output; "
            f"listed in {failures_path}. Rerun the same command to retry them"
        )
    return result
