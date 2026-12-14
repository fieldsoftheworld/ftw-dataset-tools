"""Koppen-Geiger climate zone for every chip location of a chips table.

The root chips table has one row per dataset chip, so a location appears once per dataset
and year. A climate zone belongs to the location, so this module writes one row per
distinct chip ``id`` with:

- ``climate_zone``: the Koppen-Geiger symbol (``Cfb``, ``BWh``, ...), null where the map has
  no class (ocean) farther than the coastal reach below.
- ``climate_zone_code``: the class number of the map's legend (1 = Af ... 30 = EF).
- ``climate_zone_name``: the legend's description (``Temperate, no dry season, warm summer``).

Source: Beck, H. E. et al. (2023), High-resolution (1 km) Koppen-Geiger maps for 1901-2099
based on constrained CMIP6 projections, Scientific Data 10, 724, CC BY 4.0
(https://figshare.com/articles/dataset/21789074). The map used is the present-day 1991-2020
one at 0.00833 degrees (about 1 km at the equator), ``koppen_geiger_0p00833333.tif`` of
``koppen_geiger_tif.zip``; class 0 is its ocean / no-data value.

Which pixel gives the class (chips are 1-2.5 km, a few pixels across):

1. The pixels the chip's bounding box touches (all-touched, so a chip smaller than a pixel
   still gets one) are counted. Chip footprints are lon/lat quadrilaterals that are
   axis-aligned to within a fraction of a pixel, so the box stands in for the polygon.
2. The class is the majority of the *land* pixels among them (class 0 is not a candidate: a
   chip that is mostly sea and partly coast gets the coast's class). A tie goes to the class
   of the pixel nearest the chip's centre, then to the pixel first in row-major order.
3. A chip touching no land pixel gets the nearest land pixel within ``COAST_PIXELS`` (10)
   pixels of its box (about 10 km), nearest by pixel distance from the box, within a disc
   around the box. Beyond that it is null: background chips that lie at open sea legitimately have
   no zone.

A chip whose footprint spans more than ``MAX_CHIP_DEGREES`` of longitude or latitude (one
that crosses the antimeridian is stored as spanning the globe) gets null and is counted in
the result and the log.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from rasterio.windows import Window

from ftw_dataset_tools.api.chips_io import parquet_columns
from ftw_dataset_tools.api.geo import (
    detect_crs,
    detect_geometry_column,
    ensure_spatial_loaded,
    sql_path,
)
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "CLASSES",
    "COAST_PIXELS",
    "OUTPUT_COLUMNS",
    "VALUE_COLUMNS",
    "ClimateError",
    "ClimateResult",
    "chips_climate",
    "classify_boxes",
    "fetch_raster",
]

logger = get_logger(__name__)

#: The legend of ``koppen_geiger_tif.zip``: class code -> (symbol, description).
CLASSES: dict[int, tuple[str, str]] = {
    1: ("Af", "Tropical, rainforest"),
    2: ("Am", "Tropical, monsoon"),
    3: ("Aw", "Tropical, savannah"),
    4: ("BWh", "Arid, desert, hot"),
    5: ("BWk", "Arid, desert, cold"),
    6: ("BSh", "Arid, steppe, hot"),
    7: ("BSk", "Arid, steppe, cold"),
    8: ("Csa", "Temperate, dry summer, hot summer"),
    9: ("Csb", "Temperate, dry summer, warm summer"),
    10: ("Csc", "Temperate, dry summer, cold summer"),
    11: ("Cwa", "Temperate, dry winter, hot summer"),
    12: ("Cwb", "Temperate, dry winter, warm summer"),
    13: ("Cwc", "Temperate, dry winter, cold summer"),
    14: ("Cfa", "Temperate, no dry season, hot summer"),
    15: ("Cfb", "Temperate, no dry season, warm summer"),
    16: ("Cfc", "Temperate, no dry season, cold summer"),
    17: ("Dsa", "Cold, dry summer, hot summer"),
    18: ("Dsb", "Cold, dry summer, warm summer"),
    19: ("Dsc", "Cold, dry summer, cold summer"),
    20: ("Dsd", "Cold, dry summer, very cold winter"),
    21: ("Dwa", "Cold, dry winter, hot summer"),
    22: ("Dwb", "Cold, dry winter, warm summer"),
    23: ("Dwc", "Cold, dry winter, cold summer"),
    24: ("Dwd", "Cold, dry winter, very cold winter"),
    25: ("Dfa", "Cold, no dry season, hot summer"),
    26: ("Dfb", "Cold, no dry season, warm summer"),
    27: ("Dfc", "Cold, no dry season, cold summer"),
    28: ("Dfd", "Cold, no dry season, very cold winter"),
    29: ("ET", "Polar, tundra"),
    30: ("EF", "Polar, frost"),
}

OUTPUT_COLUMNS = ("id", "climate_zone", "climate_zone_code", "climate_zone_name")
#: The columns a chips table gets: everything but the ``id`` key.
VALUE_COLUMNS = OUTPUT_COLUMNS[1:]

#: How far from the chip's box (in pixels, about 1 km each) the nearest land pixel may be for a
#: coastal chip: a chip at sea within about 10 km of land takes the nearest land's class.
COAST_PIXELS = 10
#: A footprint wider than this (degrees) is not one chip's: it crosses the antimeridian.
MAX_CHIP_DEGREES = 1.0

SOURCE_URL = "https://ndownloader.figshare.com/files/61012822"
SOURCE_MD5 = "7fc2f5a15d4f5fe0ce59c9a9b502aa09"
ARCHIVE_MEMBER = "1991_2020/koppen_geiger_0p00833333.tif"
RASTER_NAME = "koppen_geiger_1991_2020_0p00833333.tif"
DEFAULT_CACHE_DIR = Path("~/.cache/ftwd/koppen_geiger")
SOURCE_METADATA_KEY = b"ftw:climate_source"
SOURCE_CITATION = (
    "Beck et al. (2023), Scientific Data 10, 724, CC BY 4.0; Koppen-Geiger 1991-2020, "
    "0.00833 degrees; https://figshare.com/articles/dataset/21789074"
)

_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("climate_zone", pa.string()),
        ("climate_zone_code", pa.int8()),
        ("climate_zone_name", pa.string()),
    ]
)
_N_CODES = max(CLASSES) + 1


class ClimateError(Exception):
    """The chips table, the raster or the download is unusable."""


@dataclass(frozen=True)
class ClimateResult:
    output_path: Path
    chips_total: int
    chips_known: int
    chips_with_zone: int
    chips_from_coast: int
    chips_without_zone: int
    chips_too_wide: int


# ---- the map ---------------------------------------------------------------


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_raster(
    cache_dir: Path | str = DEFAULT_CACHE_DIR, *, url: str = SOURCE_URL, md5: str = SOURCE_MD5
) -> Path:
    """The 1991-2020 1 km map in ``cache_dir``, downloading the figshare archive if needed.

    The 130 MB archive is checked against its published MD5; only the one map (12 MB) is
    kept. Raises :class:`ClimateError` on a failed download or a checksum mismatch.
    """
    cache = Path(cache_dir).expanduser()
    target = cache / RASTER_NAME
    if target.is_file():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "koppen_geiger_tif.zip.part"
    logger.info(f"Downloading the Koppen-Geiger maps (130 MB) from {url}")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        if _md5(archive) != md5:
            raise ClimateError(f"The download of {url} does not match its published checksum")
        part = target.with_name(target.name + ".part")
        with zipfile.ZipFile(archive) as zf, zf.open(ARCHIVE_MEMBER) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        part.replace(target)
    except (OSError, KeyError, zipfile.BadZipFile) as err:
        raise ClimateError(f"Cannot fetch the Koppen-Geiger map from {url}: {err}") from err
    finally:
        archive.unlink(missing_ok=True)
        target.with_name(target.name + ".part").unlink(missing_ok=True)
    return target


# ---- classification --------------------------------------------------------


def _majority(land: np.ndarray, rows: np.ndarray, cols: np.ndarray, centre: tuple[float, float]):
    """The most common class of the land pixels; a tie goes to the pixel nearest ``centre``."""
    counts = np.bincount(land, minlength=_N_CODES)
    tied = np.flatnonzero(counts == counts.max())
    if len(tied) == 1:
        return int(tied[0])
    keep = np.isin(land, tied)
    dist = (rows[keep] - centre[0]) ** 2 + (cols[keep] - centre[1]) ** 2
    return int(land[keep][np.argmin(dist)])


def _classify_box(
    grid: np.ndarray,
    box: tuple[int, int, int, int],
    centre: tuple[float, float],
    coast_pixels: int = COAST_PIXELS,
) -> tuple[int, bool]:
    """(class code or 0, whether it came from the coastal reach) for a box of pixels.

    ``box`` is (row0, row1, col0, col1), inclusive, in ``grid``; ``centre`` is the chip's
    centre in fractional pixel coordinates.
    """
    r0, r1, c0, c1 = box
    window = grid[max(r0, 0) : r1 + 1, max(c0, 0) : c1 + 1]
    rows, cols = np.mgrid[
        max(r0, 0) : max(r0, 0) + window.shape[0], max(c0, 0) : max(c0, 0) + window.shape[1]
    ]
    is_land = (window > 0) & (window < _N_CODES)
    if is_land.any():
        return _majority(window[is_land], rows[is_land], cols[is_land], centre), False
    return _nearest_land(grid, box, coast_pixels), True


def _nearest_land(
    grid: np.ndarray, box: tuple[int, int, int, int], coast_pixels: int = COAST_PIXELS
) -> int:
    """The land class nearest the box within ``coast_pixels`` of it, else 0."""
    r0, r1, c0, c1 = box
    top, left = max(r0 - coast_pixels, 0), max(c0 - coast_pixels, 0)
    window = grid[top : r1 + coast_pixels + 1, left : c1 + coast_pixels + 1]
    rows, cols = np.nonzero((window > 0) & (window < _N_CODES))
    if len(rows) == 0:
        return 0
    rows, cols = rows + top, cols + left
    dist = np.maximum(r0 - rows, 0).astype(float) ** 2 + np.maximum(rows - r1, 0) ** 2
    dist += np.maximum(c0 - cols, 0).astype(float) ** 2 + np.maximum(cols - c1, 0) ** 2
    reach = dist <= coast_pixels**2  # a disc around the box, not the square corners
    if not reach.any():
        return 0
    nearest = int(np.argmin(np.where(reach, dist, np.inf)))  # row-major first on a tie
    return int(grid[rows[nearest], cols[nearest]])


@dataclass(frozen=True)
class _Tally:
    codes: np.ndarray
    from_coast: int
    too_wide: int


def classify_boxes(
    raster: Path | str, bounds: np.ndarray, coast_pixels: int = COAST_PIXELS
) -> _Tally:
    """Climate class code per chip box (west, south, east, north), 0 where there is none.

    A box with no land pixel takes the nearest land within ``coast_pixels`` pixels of it.
    """
    codes = np.zeros(len(bounds), dtype=np.int16)
    wide = (bounds[:, 2] - bounds[:, 0] > MAX_CHIP_DEGREES) | (
        bounds[:, 3] - bounds[:, 1] > MAX_CHIP_DEGREES
    )
    todo = np.flatnonzero(~wide & np.isfinite(bounds).all(axis=1))  # empty footprints: NaN
    if len(todo) == 0:
        return _Tally(codes, 0, int(wide.sum()))
    with rasterio.open(raster) as src:
        if not src.crs or src.crs.to_epsg() != 4326 or src.transform.b or src.transform.d:
            raise ClimateError(f"{raster} is not a north-up EPSG:4326 raster")
        res_x, res_y = src.transform.a, -src.transform.e
        west, north = src.transform.c, src.transform.f
        b = bounds[todo]
        col0 = np.floor((b[:, 0] - west) / res_x).astype(int)
        col1 = np.floor((b[:, 2] - west) / res_x).astype(int)
        row0 = np.floor((north - b[:, 3]) / res_y).astype(int)
        row1 = np.floor((north - b[:, 1]) / res_y).astype(int)
        # the footprint's centre, in pixel coordinates where a pixel's centre is its index
        crow = (north - (b[:, 1] + b[:, 3]) / 2) / res_y - 0.5
        ccol = ((b[:, 0] + b[:, 2]) / 2 - west) / res_x - 0.5
        margin = coast_pixels + 1
        top, left = max(int(row0.min()) - margin, 0), max(int(col0.min()) - margin, 0)
        bottom = min(int(row1.max()) + margin + 1, src.height)
        right = min(int(col1.max()) + margin + 1, src.width)
        if bottom <= top or right <= left:
            return _Tally(codes, 0, int(wide.sum()))
        grid = src.read(1, window=Window(left, top, right - left, bottom - top))
    from_coast = 0
    boxes = zip(
        todo, row0 - top, row1 - top, col0 - left, col1 - left, crow - top, ccol - left, strict=True
    )
    for i, r0, r1, c0, c1, cr, cc in boxes:
        if r1 < 0 or c1 < 0 or r0 >= grid.shape[0] or c0 >= grid.shape[1]:
            continue
        code, coast = _classify_box(
            grid, (int(r0), int(r1), int(c0), int(c1)), (cr, cc), coast_pixels
        )
        codes[i] = code
        from_coast += coast and code > 0
    return _Tally(codes, from_coast, int(wide.sum()))


# ---- the chips table -------------------------------------------------------


def _read_boxes(chips: Path, id_col: str, known: Path | None) -> tuple[list[str], np.ndarray, int]:
    """Distinct chip ids with the union bounding box of their rows, and how many are known."""
    columns = parquet_columns(chips)
    if id_col not in columns:
        raise ClimateError(f"Chips table has no '{id_col}' column: {chips}")
    geom_col = detect_geometry_column(chips) or "geometry"
    if geom_col not in columns:
        raise ClimateError(f"Chips table has no geometry column: {chips}")
    crs = detect_crs(chips, geom_col).authority_code
    if crs is not None and crs.upper() not in {"EPSG:4326", "OGC:CRS84"}:
        raise ClimateError(f"Chips must be in EPSG:4326 (got {crs}): {chips}")
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        con.execute(f"""
            CREATE TABLE boxes AS
            SELECT CAST("{id_col}" AS VARCHAR) AS id,
                   min(ST_XMin("{geom_col}")) AS w, min(ST_YMin("{geom_col}")) AS s,
                   max(ST_XMax("{geom_col}")) AS e, max(ST_YMax("{geom_col}")) AS n
            FROM read_parquet('{sql_path(chips)}')
            WHERE "{id_col}" IS NOT NULL AND "{geom_col}" IS NOT NULL
            GROUP BY 1
        """)
        n_known = _drop_known(con, known, id_col)
        table = con.execute("SELECT * FROM boxes ORDER BY id").fetch_arrow_table()
    except duckdb.Error as err:
        raise ClimateError(f"Cannot read the chips table {chips}: {err}") from err
    finally:
        con.close()
    ids = table.column("id").to_pylist()
    bounds = np.column_stack([table.column(c).to_numpy() for c in ("w", "s", "e", "n")])
    return ids, bounds.astype(float), n_known


def _drop_known(con: duckdb.DuckDBPyConnection, known: Path | None, id_col: str) -> int:
    """Remove from ``boxes`` the ids ``known`` already has a ``climate_zone`` for."""
    if known is None:
        return 0
    if "climate_zone" not in parquet_columns(known):
        raise ClimateError(f"{known} has no climate_zone column")
    before = con.execute("SELECT count(*) FROM boxes").fetchone()[0]
    con.execute(f"""
        DELETE FROM boxes WHERE id IN (
            SELECT CAST("{id_col}" AS VARCHAR) FROM read_parquet('{sql_path(known)}')
            WHERE climate_zone IS NOT NULL)
    """)
    return before - con.execute("SELECT count(*) FROM boxes").fetchone()[0]


def _table(ids: list[str], codes: np.ndarray) -> pa.Table:
    symbols = [CLASSES[c][0] if c in CLASSES else None for c in codes.tolist()]
    names = [CLASSES[c][1] if c in CLASSES else None for c in codes.tolist()]
    valid = np.isin(codes, list(CLASSES))
    zone_code = pa.array(codes.astype(np.int8), mask=~valid, type=pa.int8())
    return pa.table(
        [
            pa.array(ids, pa.string()),
            pa.array(symbols, pa.string()),
            zone_code,
            pa.array(names, pa.string()),
        ],
        schema=_SCHEMA,
    ).replace_schema_metadata({SOURCE_METADATA_KEY: SOURCE_CITATION.encode()})


def chips_climate(
    chips_file: Path | str,
    output_file: Path | str,
    *,
    raster: Path | str | None = None,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    id_col: str = "id",
    known_file: Path | str | None = None,
    coast_pixels: int = COAST_PIXELS,
    on_progress: Callable[[int, int], None] | None = None,
) -> ClimateResult:
    """Write the Koppen-Geiger zone of every distinct chip id in a chips table to Parquet.

    Args:
        chips_file: (Geo)Parquet in EPSG:4326 with a chip id and a footprint. Rows with the
            same id (a location in several datasets or years) count once, over the union
            of their boxes.
        output_file: Parquet to write, one row per id, sorted by id, with ``OUTPUT_COLUMNS``.
        raster: The 1991-2020 0.00833 degree map; default: downloaded into ``cache_dir``.
        cache_dir: Where the map is downloaded to and reused from.
        id_col: Chip id column, written as ``id``.
        known_file: A chips table that already has ``climate_zone``: the ids it has a zone
            for are left out of this run.
        coast_pixels: How far (in pixels, about 1 km) a chip with no land pixel may be from the
            nearest land and still take its class; 0 turns the fallback off.
        on_progress: Called with (chips done, total chips); the run is a single pass, so
            it reports once, at the end.

    Raises:
        ClimateError: If the table lacks the columns or is not in lon/lat, the map cannot
            be fetched or is not an EPSG:4326 raster.
    """
    if coast_pixels < 0:
        raise ClimateError(f"coast_pixels must be 0 or more (got {coast_pixels})")
    chips = Path(chips_file)
    known = Path(known_file) if known_file else None
    ids, bounds, n_known = _read_boxes(chips, id_col, known)
    map_path = Path(raster) if raster else (fetch_raster(cache_dir) if ids else None)
    if map_path is not None and not map_path.is_file():
        raise ClimateError(f"Cannot read the climate map {map_path}: no such file")
    logger.info(f"Reading the climate zone of {len(ids):,} chips ({n_known:,} already known)")
    try:
        tally = (
            classify_boxes(map_path, bounds, coast_pixels)
            if map_path is not None
            else _Tally(np.zeros(0, dtype=np.int16), 0, 0)
        )
    except rasterio.errors.RasterioError as err:
        raise ClimateError(f"Cannot read the climate map {map_path}: {err}") from err
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(_table(ids, tally.codes), tmp)
    tmp.replace(out)
    result = ClimateResult(
        output_path=out,
        chips_total=len(ids),
        chips_known=n_known,
        chips_with_zone=int((tally.codes > 0).sum()),
        chips_from_coast=tally.from_coast,
        chips_without_zone=int((tally.codes == 0).sum()),
        chips_too_wide=tally.too_wide,
    )
    logger.info(
        f"Climate: {result.chips_with_zone:,} chips with a zone ({result.chips_from_coast:,} "
        f"from the nearest land pixel), {result.chips_without_zone:,} without "
        f"({result.chips_too_wide:,} across the antimeridian); wrote {out}"
    )
    if on_progress is not None:
        on_progress(len(ids), len(ids))
    return result
