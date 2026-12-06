"""Core API for calculating field coverage statistics on grid cells."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pyproj

from ftw_dataset_tools.api import chip_grid, dynamic_grid
from ftw_dataset_tools.api.chip_borders import (
    DEFAULT_BORDER_GAP_CHIPS,
    find_border_chips,
)
from ftw_dataset_tools.api.geo import (
    CRSMismatchError,
    configure_source_coop_s3,
    detect_crs,
    detect_geometry_column,
    ensure_spatial_loaded,
    reproject,
    sql_path,
    write_geoparquet,
)
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from ftw_dataset_tools.api.geo import CRSInfo

logger = get_logger(__name__)

# grid_source value that generates the FTW grid from MGRS math instead of fetching it.
DYNAMIC_GRID_SOURCE = dynamic_grid.DYNAMIC_GRID_SOURCE

# Default FTW grid source: generated, since the published grid (v0.2 on Source Cooperative)
# has misplaced cells in seven GZD files and no cells in 13 GZDs.
DEFAULT_FTW_GRID_SOURCE = DYNAMIC_GRID_SOURCE

# Last published FTW grid, for passing as grid_source explicitly.
PUBLISHED_FTW_GRID_SOURCE = (
    "s3://us-west-2.opendata.source.coop/ftw/ftw-grid/v0.2/partitioned/by_gzd/gzd=*/*.parquet"
)


def is_dynamic_source(grid_source: str) -> bool:
    """Whether ``grid_source`` asks for the generated grid ("dynamic", in any case)."""
    return grid_source.strip().lower() == DYNAMIC_GRID_SOURCE


# Cell number written once into grid_table before the coverage pass and carried into
# result. Rows are matched by it rather than by rowid: a checkpoint after the deletes
# above (bounds trim, undersized and band-piece drops) can compact the table and
# renumber its rowids between two statements, and DuckDB checkpoints on writes to any
# table, so the coverage batches and the border-chip delete cannot rely on rowid.
CELL_COLUMN = "_ftw_cell"

# Column holding the chip id. The written row order is pinned to it so that the
# downstream split assignment, which maps shuffled labels onto rows positionally,
# never depends on the order DuckDB happens to emit rows in.
CHIP_ID_COLUMN = "id"


# Grid cells per coverage batch (see _compute_coverage_in_batches).
DEFAULT_COVERAGE_BATCH_SIZE = 2000

# Cell size of the FTW grid, generated or published. It is cut to km_size when the two
# differ.
SOURCE_GRID_KM_SIZE = 2.0

# Chip edge length in km. A grid_file is used as-is, so it needs its own km_size or
# the size filter misjudges it.
DEFAULT_CHIP_KM_SIZE = SOURCE_GRID_KM_SIZE

# Minimum chip area, as a percentage of a full km_size x km_size cell, for a chip
# to be kept. Cells on a UTM zone boundary or an MGRS 100 km square edge are
# clipped short and can come out only metres wide. Full cells measure 99.74%-100.08%
# of nominal (the spread is UTM scale factor, not truncation; the low end is on the
# west edge of the widened zone 32V), so 99.5% clears every full cell.
DEFAULT_MIN_CHIP_AREA = 99.5

# Minimum field coverage for a chip to be kept, on the 0-100 scale of field_coverage_pct.
DEFAULT_MIN_COVERAGE = 1.0

# Re-export for convenience
__all__ = [
    "DEFAULT_CHIP_KM_SIZE",
    "DEFAULT_COVERAGE_BATCH_SIZE",
    "DEFAULT_FTW_GRID_SOURCE",
    "DEFAULT_MIN_CHIP_AREA",
    "DEFAULT_MIN_COVERAGE",
    "DYNAMIC_GRID_SOURCE",
    "PUBLISHED_FTW_GRID_SOURCE",
    "CRSMismatchError",
    "FieldStatsResult",
    "add_field_stats",
    "fetch_grid_cells",
]


@dataclass
class FieldStatsResult:
    """Result of field statistics calculation."""

    output_path: Path
    total_cells: int
    cells_with_coverage: int
    average_coverage: float
    max_coverage: float
    # Cells dropped for being truncated below the minimum chip area (0 when the
    # size filter is disabled).
    cells_dropped_undersized: int = 0

    @property
    def coverage_percentage(self) -> float:
        """Percentage of cells that have field coverage."""
        if self.total_cells == 0:
            return 0.0
        return 100 * self.cells_with_coverage / self.total_cells


def detect_bbox_column(
    conn: duckdb.DuckDBPyConnection, file_path: str | Path, geom_col: str
) -> str | None:
    """
    Detect bbox column for a parquet file.

    First checks GeoParquet metadata, then falls back to schema inspection.

    Args:
        conn: DuckDB connection with spatial extension loaded
        file_path: Path to the parquet file
        geom_col: Name of the geometry column

    Returns:
        The bbox column name if found, None otherwise.
    """
    file_path = str(file_path)

    # First: Check GeoParquet metadata for covering.bbox
    try:
        result = conn.execute(
            "SELECT value FROM parquet_kv_metadata(?) WHERE key = 'geo'", [file_path]
        ).fetchone()

        if result:
            geo_meta = json.loads(result[0])
            columns = geo_meta.get("columns", {})
            geom_info = columns.get(geom_col, {})
            covering = geom_info.get("covering", {})
            bbox_info = covering.get("bbox", {})

            if bbox_info:
                # GeoParquet 1.1+ uses covering.bbox with column references
                xmin_col = (
                    bbox_info.get("xmin", [None])[0]
                    if isinstance(bbox_info.get("xmin"), list)
                    else None
                )
                if xmin_col:
                    # Extract the parent column name (e.g., "bbox" from ["bbox", "xmin"])
                    return xmin_col
    except Exception:
        pass

    # Fallback: Check schema for bbox-like STRUCT columns
    try:
        schema = conn.execute(f"DESCRIBE SELECT * FROM '{sql_path(file_path)}'").fetchall()

        # Look for common bbox column names
        bbox_candidates = ["bbox", f"{geom_col}_bbox", "geometry_bbox"]

        for row in schema:
            col_name = row[0]
            col_type = row[1]

            if (
                col_name in bbox_candidates
                and "STRUCT" in col_type.upper()
                and all(coord in col_type.lower() for coord in ["xmin", "ymin", "xmax", "ymax"])
            ):
                return col_name
    except Exception:
        pass

    return None


def _build_coverage_batch_query(
    grid_geom_col: str,
    fields_geom_col: str,
    grid_bbox_col: str | None,
    fields_bbox_col: str | None,
    cell_lo: int,
    cell_hi: int,
) -> str:
    """Per-cell union of field intersections for grid cells numbered cell_lo..cell_hi.

    The intersections and their union are materialised for one window of grid
    cells at a time. On a country-sized input the single-statement form of this
    query holds every intersection geometry for every cell at once and runs the
    machine out of memory (Slovenia: 38k cells x 809k fields on 18 GB).
    """
    valid_grid_geom = f'ST_MakeValid(g."{grid_geom_col}")'
    valid_fields_geom = f'ST_MakeValid(f."{fields_geom_col}")'
    if grid_bbox_col and fields_bbox_col:
        join_condition = f"""
            g."{grid_bbox_col}".xmin <= f."{fields_bbox_col}".xmax
            AND g."{grid_bbox_col}".xmax >= f."{fields_bbox_col}".xmin
            AND g."{grid_bbox_col}".ymin <= f."{fields_bbox_col}".ymax
            AND g."{grid_bbox_col}".ymax >= f."{fields_bbox_col}".ymin
            AND ST_Intersects({valid_grid_geom}, {valid_fields_geom})
        """
    else:
        join_condition = f"ST_Intersects({valid_grid_geom}, {valid_fields_geom})"
    return f"""
    SELECT grid_cell, ST_Union_Agg(intersect_geom) AS total_coverage
    FROM (
        SELECT
            g.{CELL_COLUMN} AS grid_cell,
            ST_Intersection({valid_grid_geom}, {valid_fields_geom}) AS intersect_geom
        FROM grid_table g
        JOIN fields_table f ON {join_condition}
        WHERE g.{CELL_COLUMN} BETWEEN {cell_lo} AND {cell_hi}
    )
    GROUP BY grid_cell
    """


def _build_result_query(grid_geom_col: str, coverage_col: str) -> str:
    """Join the per-cell coverage table back onto every grid cell."""
    valid_grid_geom = f'ST_MakeValid(g."{grid_geom_col}")'
    return f"""
    SELECT
        g.*,
        COALESCE(
            ROUND(100.0 * ST_Area(c.total_coverage) / ST_Area({valid_grid_geom}), 2),
            0.0
        ) AS "{coverage_col}"
    FROM grid_table g
    LEFT JOIN coverage c ON g.{CELL_COLUMN} = c.grid_cell
    """


def _number_cells(conn: duckdb.DuckDBPyConnection, batch_size: int) -> list[tuple[int, int, int]]:
    """Write a cell number 1..n into grid_table and cut it into windows of ``batch_size``.

    Returns ``(cell_lo, cell_hi, cell_count)`` per window.
    """
    conn.execute(
        f"CREATE OR REPLACE TABLE grid_table AS "
        f"SELECT *, row_number() OVER () AS {CELL_COLUMN} FROM grid_table"
    )
    total = conn.execute("SELECT COUNT(*) FROM grid_table").fetchone()[0]
    return [
        (lo, min(lo + batch_size - 1, total), min(batch_size, total - lo + 1))
        for lo in range(1, total + 1, batch_size)
    ]


def _compute_coverage_in_batches(
    conn: duckdb.DuckDBPyConnection,
    *,
    grid_geom_col: str,
    fields_geom_col: str,
    grid_bbox_col: str | None,
    fields_bbox_col: str | None,
    coverage_col: str,
    batch_size: int,
) -> None:
    """Fill ``result`` with every grid cell and its coverage, ``batch_size`` cells at a time."""
    batches = _number_cells(conn, batch_size)
    total = sum(count for _, _, count in batches)
    conn.execute("CREATE TABLE coverage (grid_cell BIGINT, total_coverage GEOMETRY)")
    done = 0
    for cell_lo, cell_hi, count in batches:
        conn.execute(
            "INSERT INTO coverage "
            + _build_coverage_batch_query(
                grid_geom_col, fields_geom_col, grid_bbox_col, fields_bbox_col, cell_lo, cell_hi
            )
        )
        done += count
        logger.info(f"  Coverage: {done:,}/{total:,} grid cells")
    conn.execute(f"CREATE TABLE result AS {_build_result_query(grid_geom_col, coverage_col)}")
    conn.execute("DROP TABLE coverage")


def _chip_order_by(conn: duckdb.DuckDBPyConnection) -> str:
    """ORDER BY clause pinning the written row order to the chip id.

    ``assign_splits`` maps a shuffled label array onto the chip rows by position,
    so an output whose row order comes from engine internals (join strategy,
    parallelism, DuckDB version) is not reproducible at a fixed seed. Ordering
    once, here at the write, makes the order a property of the data instead.

    This clause is not sufficient on its own: with ``preserve_insertion_order``
    set to false DuckDB is free to ignore an ORDER BY when materialising a COPY,
    so that pragma must stay unset. Re-introducing it for speed silently
    un-does this ordering and with it the reproducibility of the splits.
    """
    columns = [row[0] for row in conn.execute("DESCRIBE result").fetchall()]
    if CHIP_ID_COLUMN in columns:
        return f' ORDER BY "{CHIP_ID_COLUMN}"'
    logger.warning(
        f"grid has no '{CHIP_ID_COLUMN}' column, so output row order "
        f"follows the grid file's own order"
    )
    return ""


def _is_geographic_crs(crs_info: CRSInfo) -> bool | None:
    """
    Report whether a CRS is lon/lat degrees rather than projected metres.

    Read from the CRS definition itself, so every geographic CRS counts - ETRS89
    (EPSG:4258), NAD83 (EPSG:4269) and the rest are degrees just as EPSG:4326 is.
    Returns None when the file carries no CRS to read, leaving the caller to sniff
    the coordinates instead.
    """
    for candidate in (crs_info.projjson, crs_info.authority_code, crs_info.wkt):
        if not candidate:
            continue
        try:
            return bool(pyproj.CRS.from_user_input(candidate).is_geographic)
        except Exception:
            continue
    return None


def _bounds_look_geographic(conn: duckdb.DuckDBPyConnection, geom_col: str) -> bool:
    """
    Guess from the coordinates whether a grid is in degrees.

    Only used when the file has no CRS metadata at all: anything inside the lon/lat
    ranges is treated as degrees, since a projected grid in metres is far outside them.
    """
    result = conn.execute(f"""
        SELECT
            MAX(ABS(ST_XMin("{geom_col}"))) AS max_x,
            MAX(ABS(ST_XMax("{geom_col}"))) AS max_x2,
            MAX(ABS(ST_YMin("{geom_col}"))) AS max_y,
            MAX(ABS(ST_YMax("{geom_col}"))) AS max_y2
        FROM grid_table
    """).fetchone()
    max_x = max((v for v in result[:2] if v is not None), default=0.0)
    max_y = max((v for v in result[2:] if v is not None), default=0.0)
    return max_x <= 180 and max_y <= 90


def _grid_uses_degrees(
    conn: duckdb.DuckDBPyConnection,
    grid_path: str | None,
    grid_geom_col: str,
) -> bool:
    """Decide how to measure grid areas: lon/lat degrees or projected metres."""
    if grid_path is None:
        return True  # the remote FTW grid is always EPSG:4326
    from_crs = _is_geographic_crs(detect_crs(grid_path, grid_geom_col))
    if from_crs is not None:
        return from_crs
    return _bounds_look_geographic(conn, grid_geom_col)


def _chip_area_expr(geom_col: str, is_geographic: bool) -> str:
    """
    Build a SQL expression for a chip's ground area in square metres.

    DuckDB's ST_Area_Spheroid reads coordinates as (latitude, longitude), so lon/lat
    geometry has to be flipped first. Without the flip the area is over-reported by
    19-41% depending on latitude, which silently lets badly truncated chips through.
    """
    if is_geographic:
        return f'ST_Area_Spheroid(ST_FlipCoordinates("{geom_col}"))'
    return f'ST_Area("{geom_col}")'


def _drop_undersized_chips(
    conn: duckdb.DuckDBPyConnection,
    grid_geom_col: str,
    min_chip_area: float,
    km_size: float,
    is_geographic: bool,
) -> int:
    """
    Remove grid cells truncated below min_chip_area percent of a full cell.

    MGRS cells are clipped at UTM zone boundaries and square edges, so a cell on a
    boundary covers only what survives the cut - sometimes a sliver a few metres
    across. Band-line pieces are joined before this, so the only ones left are those
    whose other piece lies in another zone (the Norway and Svalbard exceptions).
    Returns the number of cells removed.
    """
    nominal_area = km_size * km_size * 1_000_000
    cutoff = nominal_area * min_chip_area / 100
    area_expr = _chip_area_expr(grid_geom_col, is_geographic)

    # A NULL or NaN area cannot be compared, so those rows are kept and reported
    # rather than guessed at. It happens for a NULL geometry, or when the CRS metadata
    # disagrees with the coordinates (the spheroid area of projected metres is NaN).
    measurable = f"{area_expr} IS NOT NULL AND NOT ISNAN({area_expr})"
    unmeasurable = conn.execute(
        f"SELECT COUNT(*) FROM grid_table WHERE NOT ({measurable})"
    ).fetchone()[0]
    if unmeasurable:
        logger.warning(
            f"could not measure the area of {unmeasurable:,} grid cells, so those "
            "cells were kept unchecked. This usually means the grid's CRS metadata does "
            "not match its coordinates."
        )

    before_count = conn.execute("SELECT COUNT(*) FROM grid_table").fetchone()[0]
    conn.execute(f"DELETE FROM grid_table WHERE {measurable} AND {area_expr} < {cutoff}")
    after_count = conn.execute("SELECT COUNT(*) FROM grid_table").fetchone()[0]
    removed = before_count - after_count

    if removed == 0:
        logger.info(
            f"No undersized chips found (all cells at least {min_chip_area}% of {km_size}km)"
        )
        return 0

    logger.info(
        f"Removed {removed:,} undersized chips (below {min_chip_area}% of a "
        f"{km_size}x{km_size}km cell), {after_count:,} chips remaining"
    )
    if before_count and removed > before_count / 2:
        logger.warning(
            f"the size filter removed {100 * removed / before_count:.1f}% of cells. "
            f"Check that the grid really is {km_size}km; pass km_size to match a custom grid."
        )
    return removed


def _fetch_grid_cells(
    conn: duckdb.DuckDBPyConnection,
    grid_source: str,
    bounds: tuple[float, float, float, float],
    km_size: float,
    min_chip_area: float | None,
) -> None:
    """Load the remote or generated grid cells over ``bounds`` into grid_table, cut to ``km_size``.

    Cells up to two chips beyond ``bounds`` are fetched, then trimmed back: cutting
    the 2 km source grid to another size needs them to finish the chips on the edge,
    and a chip cut by a band line can have its other piece there (one chip is not
    always enough where the grid is rotated).
    """
    recut = km_size != SOURCE_GRID_KM_SIZE
    xmin, ymin, xmax, ymax = chip_grid.expand_bounds(
        chip_grid.expand_bounds(bounds, km_size), km_size
    )
    if is_dynamic_source(grid_source):
        dynamic_grid.load_dynamic_grid(conn, "grid_table", (xmin, ymin, xmax, ymax))
    else:
        _fetch_remote_cells(conn, grid_source, (xmin, ymin, xmax, ymax))
    if recut:
        _cut_remote_grid(conn, km_size)
    _join_band_pieces(conn, "geometry", min_chip_area, km_size, is_geographic=True)
    xmin, ymin, xmax, ymax = bounds
    conn.execute(f"""
        DELETE FROM grid_table
        WHERE NOT (bbox.xmin <= {xmax} AND bbox.xmax >= {xmin}
                   AND bbox.ymin <= {ymax} AND bbox.ymax >= {ymin})
    """)


def _fetch_remote_cells(
    conn: duckdb.DuckDBPyConnection,
    grid_source: str,
    bounds: tuple[float, float, float, float],
) -> None:
    """Load the cells of a published grid whose bbox overlaps ``bounds`` into grid_table.

    Cells with stray parts (a source defect of grid v0.2) are trimmed or dropped.
    """
    xmin, ymin, xmax, ymax = bounds
    configure_source_coop_s3(conn)
    logger.info("Fetching grid cells by bounding box...")
    conn.execute(f"""
        CREATE TABLE grid_table AS
        SELECT *
        FROM '{sql_path(grid_source)}'
        WHERE bbox.xmin <= {xmax}
          AND bbox.xmax >= {xmin}
          AND bbox.ymin <= {ymax}
          AND bbox.ymax >= {ymin}
    """)
    repaired, deleted = chip_grid.drop_stray_parts(conn, "grid_table")
    if repaired or deleted:
        logger.info(
            f"Grid cells with stray parts: {repaired:,} trimmed to their part in their GZD, "
            f"{deleted:,} with no part there dropped"
        )


def fetch_grid_cells(
    conn: duckdb.DuckDBPyConnection,
    bounds: tuple[float, float, float, float],
    *,
    grid_source: str = DEFAULT_FTW_GRID_SOURCE,
    km_size: float = DEFAULT_CHIP_KM_SIZE,
    min_chip_area: float | None = DEFAULT_MIN_CHIP_AREA,
) -> int:
    """Load the FTW grid's chips over lon/lat ``bounds`` into table grid_table.

    The chips are cut and joined as the chips stage does, and those below
    ``min_chip_area`` are dropped. Returns the number of chips loaded.
    """
    _fetch_grid_cells(conn, grid_source, bounds, km_size, min_chip_area)
    if min_chip_area is not None:
        _drop_undersized_chips(conn, "geometry", min_chip_area, km_size, is_geographic=True)
    return conn.execute("SELECT COUNT(*) FROM grid_table").fetchone()[0]


def _cut_remote_grid(conn: duckdb.DuckDBPyConnection, km_size: float) -> None:
    label = chip_grid.chip_size_label(km_size)
    logger.info(f"Cutting the {SOURCE_GRID_KM_SIZE:g} km grid into {label} chips...")
    chip_grid.cut_grid(conn, "grid_table", km_size)
    if chip_grid.SQUARE_M % chip_grid.chip_size_m(km_size):
        logger.warning(
            f"{label} does not divide an MGRS 100 km square evenly, so the last "
            "row and column of chips in each square are cut short (the minimum chip "
            "area filter drops them)."
        )


def _join_band_pieces(
    conn: duckdb.DuckDBPyConnection,
    geom_col: str,
    min_chip_area: float | None,
    km_size: float,
    is_geographic: bool,
) -> int:
    """Join the chips a latitude-band line cuts into two undersized pieces.

    Only with the minimum chip area filter on: without it both pieces are kept as
    they are. Returns the number of rows removed, one per joined chip.
    """
    if min_chip_area is None:
        return 0
    cutoff = km_size * km_size * 1_000_000 * min_chip_area / 100
    joined = chip_grid.join_band_pieces(
        conn, "grid_table", cutoff, _chip_area_expr("g", is_geographic), geom_col
    )
    if joined:
        logger.info(f"Joined {joined:,} chips cut in two by a latitude-band line")
    return joined


def _reproject_to_4326(path: Path, temp_files: list[Path]) -> Path:
    """Reproject a file to a tracked temp copy in EPSG:4326 and return the copy's path."""
    temp = Path(tempfile.mktemp(suffix=".parquet"))
    temp_files.append(temp)
    reproject(path, temp, "EPSG:4326")
    return temp


def _load_local_grid(
    conn: duckdb.DuckDBPyConnection,
    grid_path: Path,
    fields_path: Path,
    *,
    grid_geom_col: str | None,
    fields_geom_col: str,
    reproject_to_4326: bool,
    source_files: tuple[str | Path | None, str | Path],
    temp_files: list[Path],
) -> tuple[Path, Path, str]:
    """Load a local grid into grid_table, reprojecting both inputs on a CRS mismatch.

    Returns the grid path, fields path and grid geometry column actually loaded;
    the paths point at the reprojected copies when reprojection happened.

    Raises:
        CRSMismatchError: If the CRS differ and reproject_to_4326 is False.
    """
    if grid_geom_col is None:
        grid_geom_col = detect_geometry_column(grid_path) or "geometry"
        logger.info(f"Detected grid geometry column: {grid_geom_col}")

    grid_crs = detect_crs(grid_path, grid_geom_col)
    fields_crs = detect_crs(fields_path, fields_geom_col)
    logger.info(f"Grid CRS: {grid_crs}")
    logger.info(f"Fields CRS: {fields_crs}")

    if not grid_crs.is_equivalent_to(fields_crs):
        if not reproject_to_4326:
            raise CRSMismatchError(
                crs1=str(grid_crs),
                crs2=str(fields_crs),
                file1=str(source_files[0]),
                file2=str(source_files[1]),
            )
        logger.info("CRS mismatch detected, reprojecting to EPSG:4326...")

        if grid_crs.authority_code != "EPSG:4326":
            grid_path = _reproject_to_4326(grid_path, temp_files)
            logger.info(f"Reprojected grid to: {grid_path}")

        # Reprojected fields have to replace the already-loaded fields table
        if fields_crs.authority_code != "EPSG:4326":
            fields_path = _reproject_to_4326(fields_path, temp_files)
            logger.info(f"Reprojected fields to: {fields_path}")
            conn.execute("DROP TABLE fields_table")
            conn.execute(f"CREATE TABLE fields_table AS SELECT * FROM '{sql_path(fields_path)}'")

    logger.info("Loading grid data...")
    conn.execute(f"CREATE TABLE grid_table AS SELECT * FROM '{sql_path(grid_path)}'")
    return grid_path, fields_path, grid_geom_col


def _load_remote_grid(
    conn: duckdb.DuckDBPyConnection,
    fields_path: Path,
    fields_file: str | Path,
    *,
    grid_geom_col: str | None,
    fields_geom_col: str,
    grid_source: str,
    km_size: float,
    min_chip_area: float | None = None,
) -> str:
    """Fetch the grid cells overlapping the fields' bounds into grid_table, cut to km_size.

    Returns the grid geometry column.

    Raises:
        ValueError: If the fields are not in EPSG:4326 degrees, which the FTW grid needs.
    """
    fields_crs = detect_crs(fields_path, fields_geom_col)
    if fields_crs.authority_code is None or fields_crs.authority_code.upper() != "EPSG:4326":
        raise ValueError(
            f"Fields file must be in EPSG:4326 when using the FTW grid, "
            f"but has CRS '{fields_crs}'.\n"
            f"Please reproject first with:\n"
            f"  ftwd reproject {fields_file} --target-crs EPSG:4326"
        )

    if is_dynamic_source(grid_source):
        logger.info("Generating the FTW grid from MGRS (grid_source=dynamic)...")
    else:
        logger.info(f"Fetching grid from {grid_source}...")

    xmin, ymin, xmax, ymax = conn.execute(f"""
        SELECT
            MIN(ST_XMin("{fields_geom_col}")) as xmin,
            MIN(ST_YMin("{fields_geom_col}")) as ymin,
            MAX(ST_XMax("{fields_geom_col}")) as xmax,
            MAX(ST_YMax("{fields_geom_col}")) as ymax
        FROM fields_table
    """).fetchone()
    logger.info(f"Fields bounds: [{xmin:.6f}, {ymin:.6f}, {xmax:.6f}, {ymax:.6f}]")
    logger.info(
        f"BBox Finder URL: https://bboxfinder.com/#{ymin:.6f},{xmin:.6f},{ymax:.6f},{xmax:.6f}"
    )

    # Guard against mislabeled CRS (EPSG:4326 expected degrees)
    if abs(xmin) > 180 or abs(xmax) > 180 or abs(ymin) > 90 or abs(ymax) > 90:
        logger.warning(
            "Fields bounds are outside degree ranges for EPSG:4326. "
            "This suggests the file CRS metadata may be incorrect."
        )
        raise ValueError(
            "Fields bounds appear to be in projected units, but EPSG:4326 is required "
            "when using the FTW grid. Please fix the CRS metadata and reproject to "
            "EPSG:4326."
        )

    _fetch_grid_cells(conn, grid_source, (xmin, ymin, xmax, ymax), km_size, min_chip_area)

    if grid_geom_col is None:
        grid_geom_col = "geometry"
        logger.info(f"Using grid geometry column: {grid_geom_col}")
    return grid_geom_col


def _detect_join_bbox_columns(
    conn: duckdb.DuckDBPyConnection,
    grid_path: Path | None,
    fields_path: Path,
    *,
    grid_geom_col: str,
    fields_geom_col: str,
    grid_bbox_col: str | None,
    fields_bbox_col: str | None,
) -> tuple[str | None, str | None]:
    """Fill in whichever bbox columns were not given, for the coverage join's prefilter."""
    if grid_bbox_col is None:
        # The remote grid (grid_path None) always carries a "bbox" column
        grid_bbox_col = (
            detect_bbox_column(conn, str(grid_path), grid_geom_col)
            if grid_path is not None
            else "bbox"
        )
        if grid_bbox_col:
            logger.info(f"Detected grid bbox column: {grid_bbox_col}")
        else:
            logger.warning("grid has no bbox column, spatial queries may be slower")

    if fields_bbox_col is None:
        fields_bbox_col = detect_bbox_column(conn, str(fields_path), fields_geom_col)
        if fields_bbox_col:
            logger.info(f"Detected fields bbox column: {fields_bbox_col}")
        else:
            logger.warning(f"{fields_path.name} has no bbox column, spatial queries may be slower")

    if grid_bbox_col and fields_bbox_col:
        logger.info("Using bbox optimization for spatial joins")
    else:
        logger.info("Bbox optimization disabled (missing bbox columns)")
    return grid_bbox_col, fields_bbox_col


def _drop_low_coverage(
    conn: duckdb.DuckDBPyConnection,
    coverage_col: str,
    min_coverage: float,
) -> None:
    before_count = conn.execute("SELECT COUNT(*) FROM result").fetchone()[0]
    conn.execute(f"""
        DELETE FROM result WHERE "{coverage_col}" < {min_coverage}
    """)
    after_count = conn.execute("SELECT COUNT(*) FROM result").fetchone()[0]
    logger.info(
        f"Filtered out {before_count - after_count:,} cells with coverage < {min_coverage}%"
    )


def _drop_result_border_chips(
    conn: duckdb.DuckDBPyConnection,
    grid_geom_col: str,
    coverage_col: str,
    border_gap_chips: int,
    *,
    geographic: bool,
    km_size: float,
) -> None:
    logger.info("Identifying border chips to remove...")
    borders = find_border_chips(
        conn,
        "result",
        grid_geom_col,
        coverage_col,
        gap_chips=border_gap_chips,
        rowid_col=CELL_COLUMN,
        geographic=geographic,
        chip_size_m=km_size * 1000,
    )
    if borders.border_count == 0:
        logger.info(f"No border chips found across {borders.cluster_count:,} cluster(s)")
        return

    # list_contains() raises an internal error against a table holding a
    # GEOMETRY column, so match through unnest instead.
    conn.execute(
        f"DELETE FROM result WHERE {CELL_COLUMN} IN (SELECT unnest(?::BIGINT[]))",
        [borders.border_rowids],
    )
    remaining = conn.execute("SELECT COUNT(*) FROM result").fetchone()[0]
    logger.info(
        f"Removed {borders.border_count:,} border chips across "
        f"{borders.cluster_count:,} cluster(s), {remaining:,} chips remaining"
    )


def add_field_stats(
    fields_file: str | Path,
    grid_file: str | Path | None = None,
    output_file: str | Path | None = None,
    grid_geom_col: str | None = None,
    fields_geom_col: str | None = None,
    grid_bbox_col: str | None = None,
    fields_bbox_col: str | None = None,
    coverage_col: str = "field_coverage_pct",
    min_coverage: float | None = None,
    min_chip_area: float | None = None,
    km_size: float = DEFAULT_CHIP_KM_SIZE,
    reproject_to_4326: bool = False,
    drop_border_chips: bool = False,
    border_gap_chips: int = DEFAULT_BORDER_GAP_CHIPS,
    grid_source: str = DEFAULT_FTW_GRID_SOURCE,
    batch_size: int = DEFAULT_COVERAGE_BATCH_SIZE,
) -> FieldStatsResult:
    """
    Calculate field coverage percentage for each grid cell.

    This function computes what percentage of each grid cell is covered by
    field boundary polygons using DuckDB's spatial extension.

    If no grid file is provided, generates the FTW grid cells over the bounds of
    the fields file, or fetches them from ``grid_source``.

    Args:
        fields_file: Path to parquet file containing field boundary polygons
        grid_file: Path to parquet file containing grid geometries (e.g., MGRS cells).
            If None, the cells come from grid_source over the fields file bounds.
        output_file: Output file path. If None, creates chips_<fields_basename>.parquet.
        grid_geom_col: Column name for grid geometry (auto-detected from GeoParquet
            metadata if None, falls back to "geometry")
        fields_geom_col: Column name for fields geometry (auto-detected from GeoParquet
            metadata if None, falls back to "geometry")
        grid_bbox_col: Column name for grid bbox (auto-detected if None)
        fields_bbox_col: Column name for fields bbox (auto-detected if None)
        coverage_col: Name for the new coverage column (default: "field_coverage_pct")
        min_coverage: If set, exclude grid cells with coverage below this percentage
            (e.g., 0.01 to exclude cells with 0% coverage)
        min_chip_area: If set, exclude grid cells whose area is below this percentage of
            a full km_size x km_size cell (e.g., 99.5 to drop the slivers left where MGRS
            cells are clipped at UTM zone boundaries). None disables the check.
        km_size: Chip edge length in kilometres (default 2.0, the size of the FTW grid
            cells), e.g. 0.1 for 100 m chips. The FTW grid is cut to this size;
            a grid_file is used as-is, so km_size must match it. Also the reference for
            min_chip_area and the border step.
        reproject_to_4326: If True, reproject both inputs to EPSG:4326 before processing
        drop_border_chips: If True, remove chips on the edge of any labelled cluster
            (where fields may have partial coverage)
        border_gap_chips: Widest unlabelled gap, in chips, that still counts as interior;
            wider gaps are cluster edges
        grid_source: Where the cells come from when grid_file is None: "dynamic"
            (the default) generates them from MGRS math (see ``dynamic_grid``), or a
            URL/path of a published grid to fetch them from
        batch_size: Grid cells per coverage batch; the per-cell intersection
            union is materialised one batch at a time to bound memory.

    Returns:
        FieldStatsResult with statistics about the calculation

    Raises:
        ValueError: If batch_size is less than 1
        InvalidChipSizeError: If km_size is not a whole number of metres up to 100 km
        GridCutError: If the remote grid must be cut but its ids are not FTW chip ids
        FileNotFoundError: If input files don't exist
        CRSMismatchError: If input files have different CRS and reproject_to_4326 is False
        duckdb.Error: If there are issues with the spatial queries
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    chip_grid.chip_size_m(km_size)

    fields_path = Path(fields_file).resolve()

    if not fields_path.exists():
        raise FileNotFoundError(f"Fields file not found: {fields_path}")

    grid_path: Path | None = None
    if grid_file is not None:
        grid_path = Path(grid_file).resolve()
        if not grid_path.exists():
            raise FileNotFoundError(f"Grid file not found: {grid_path}")

    # km_size is easy to mistake for metres, so state it up front.
    logger.info(
        f"Chip size: {chip_grid.chip_size_label(km_size)} per side (km_size is in kilometres)"
    )

    # Auto-detect fields geometry column from GeoParquet metadata
    if fields_geom_col is None:
        fields_geom_col = detect_geometry_column(fields_path) or "geometry"
        logger.info(f"Detected fields geometry column: {fields_geom_col}")

    # Track temp files for cleanup
    temp_files: list[Path] = []

    try:
        # Create DuckDB connection and load spatial extension
        conn = duckdb.connect(":memory:")
        ensure_spatial_loaded(conn)

        # Load fields table first (its bounds select the grid cells)
        logger.info("Loading fields data...")
        conn.execute(f"CREATE TABLE fields_table AS SELECT * FROM '{sql_path(fields_path)}'")
        fields_count = conn.execute("SELECT COUNT(*) FROM fields_table").fetchone()[0]
        logger.info(f"Loaded {fields_count:,} field polygons")

        # Handle grid loading - either from local file or S3
        if grid_path is not None:
            grid_path, fields_path, grid_geom_col = _load_local_grid(
                conn,
                grid_path,
                fields_path,
                grid_geom_col=grid_geom_col,
                fields_geom_col=fields_geom_col,
                reproject_to_4326=reproject_to_4326,
                source_files=(grid_file, fields_file),
                temp_files=temp_files,
            )
        else:
            grid_geom_col = _load_remote_grid(
                conn,
                fields_path,
                fields_file,
                grid_geom_col=grid_geom_col,
                fields_geom_col=fields_geom_col,
                grid_source=grid_source,
                km_size=km_size,
                min_chip_area=min_chip_area,
            )

        # Get grid count
        grid_count = conn.execute("SELECT COUNT(*) FROM grid_table").fetchone()[0]
        logger.info(f"Loaded {grid_count:,} grid cells")

        # A remote grid was joined before it was trimmed to the fields' bounds.
        if grid_path is not None:
            grid_count -= _join_band_pieces(
                conn,
                grid_geom_col,
                min_chip_area,
                km_size,
                is_geographic=_grid_uses_degrees(conn, grid_path, grid_geom_col),
            )

        # Drop chips the MGRS grid truncated at a zone boundary. Done before
        # the coverage pass so no work is spent on cells that are about to go.
        cells_dropped_undersized = 0
        if min_chip_area is not None:
            # grid_path points at the reprojected copy when one was made, so this
            # reflects the CRS the grid_table geometry is actually in.
            cells_dropped_undersized = _drop_undersized_chips(
                conn,
                grid_geom_col=grid_geom_col,
                min_chip_area=min_chip_area,
                km_size=km_size,
                is_geographic=_grid_uses_degrees(conn, grid_path, grid_geom_col),
            )
            grid_count -= cells_dropped_undersized

        detected_grid_bbox, detected_fields_bbox = _detect_join_bbox_columns(
            conn,
            grid_path,
            fields_path,
            grid_geom_col=grid_geom_col,
            fields_geom_col=fields_geom_col,
            grid_bbox_col=grid_bbox_col,
            fields_bbox_col=fields_bbox_col,
        )

        # Build and execute coverage query
        logger.info("Calculating coverage...")
        _compute_coverage_in_batches(
            conn,
            grid_geom_col=grid_geom_col,
            fields_geom_col=fields_geom_col,
            grid_bbox_col=detected_grid_bbox,
            fields_bbox_col=detected_fields_bbox,
            coverage_col=coverage_col,
            batch_size=batch_size,
        )

        if min_coverage is not None:
            _drop_low_coverage(conn, coverage_col, min_coverage)

        # Border chips are dropped here, after coverage is known: the labelled region is
        # estimated from the chips that actually hold fields.
        if drop_border_chips:
            _drop_result_border_chips(
                conn,
                grid_geom_col,
                coverage_col,
                border_gap_chips,
                geographic=_grid_uses_degrees(conn, grid_path, grid_geom_col),
                km_size=km_size,
            )

        # Calculate summary statistics
        stats = conn.execute(f"""
            SELECT
                COUNT(*) as total,
                COUNT(*) FILTER (WHERE "{coverage_col}" > 0) as with_coverage,
                ROUND(AVG("{coverage_col}"), 2) as avg_coverage,
                ROUND(MAX("{coverage_col}"), 2) as max_coverage
            FROM result
        """).fetchone()

        total_grids, grids_with_coverage, avg_coverage, max_coverage = stats

        # Determine output path
        # Default: chips_<fields_basename>.parquet in same directory as fields file
        if output_file:
            out_path = Path(output_file).resolve()
        else:
            out_path = fields_path.parent / f"chips_{fields_path.stem}.parquet"

        # Write output with proper GeoParquet metadata
        logger.info(f"Writing output to: {out_path}")
        write_geoparquet(
            out_path,
            conn=conn,
            query=f"SELECT * EXCLUDE ({CELL_COLUMN}) FROM result{_chip_order_by(conn)}",
        )

        conn.close()

        return FieldStatsResult(
            output_path=out_path,
            total_cells=total_grids,
            cells_with_coverage=grids_with_coverage,
            average_coverage=avg_coverage or 0.0,
            max_coverage=max_coverage or 0.0,
            cells_dropped_undersized=cells_dropped_undersized,
        )
    finally:
        # Clean up temp files from reprojection
        for temp_file in temp_files:
            if temp_file.exists():
                temp_file.unlink()
