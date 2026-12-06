"""API for creating hierarchical FTW grids from 1km MGRS data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from ftw_dataset_tools.api.geo import get_bbox_column_name, has_bbox_column, sql_path
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyarrow as pa

logger = get_logger(__name__)

# Valid km sizes that divide 100 evenly
VALID_KM_SIZES = {1, 2, 4, 5, 10, 20, 25, 50, 100}

# Required columns (case-insensitive check)
REQUIRED_COLUMNS = {"gzd", "mgrs"}

# MGRS latitude bands, 8 degrees each from 80S; X, the last, runs from 72N to 84N.
BAND_LETTERS = "CDEFGHJKLMNPQRSTUVWX"

# Largest bbox side of an output cell, as a multiple of km_size. UTM squares are rotated
# against lat/lon by up to ~6 degrees (in 31X-37X), so a correct cell's bbox is wider than
# the cell: the widest in grid v0.3 is ftw-35XMN2254 at 2.188 km by _check_cells' measure
# (2.185 km for ftw-35XML0260 by a plain bbox-in-km measure), 0.5% under the limit. A cell
# that merged two places is far larger.
MAX_CELL_EXTENT = 1.1

# Largest 1km row that may be dropped as a sliver (km2). The Source Coop grid's slivers
# along 100km square edges reach 0.006 km2; a real 1km cell clipped by a GZD edge can be
# smaller, but those carry their own code, so they never reach the sliver test.
MAX_SLIVER_KM2 = 0.01

__all__ = [
    "CreateFTWGridResult",
    "GridCellError",
    "InvalidKmSizeError",
    "MGRSColumnMismatchError",
    "MGRSCoordinateError",
    "MultipleGZDError",
    "create_ftw_grid",
]


class InvalidKmSizeError(Exception):
    """Raised when km_size doesn't divide 100 evenly."""

    def __init__(self, km_size: int) -> None:
        self.km_size = km_size
        valid_sizes = ", ".join(str(s) for s in sorted(VALID_KM_SIZES))
        super().__init__(
            f"km_size must divide 100 evenly. Got {km_size}, valid values are: {valid_sizes}"
        )


class MultipleGZDError(Exception):
    """Raised when input file contains more than one GZD."""

    def __init__(self, gzd_count: int, gzds: list[str]) -> None:
        self.gzd_count = gzd_count
        self.gzds = gzds
        gzd_list = ", ".join(gzds[:10])
        if gzd_count > 10:
            gzd_list += f", ... ({gzd_count} total)"
        super().__init__(
            f"Input file must contain exactly one GZD, but found {gzd_count}: {gzd_list}"
        )


class MGRSCoordinateError(ValueError):
    """Raised when 1km cells have no easting/northing in their columns or MGRS code.

    Grouping them anyway would give 2km cells whose id has no digits.
    """

    def __init__(self, count: int, example: str | None) -> None:
        self.count = count
        self.example = example
        super().__init__(
            f"{count:,} 1km cell(s) have no valid 100km square or easting/northing in their "
            f"columns or MGRS code (e.g. {example!r})"
        )


class GridCellError(Exception):
    """Raised when cells would come out wrong: an output cell that is not a single polygon
    of about km_size across, or a 1km cell coded as another existing cell that is too big
    to be a sliver.

    Such a cell joins 1km cells from two places under one id. Writing it would publish a
    wrong id, and dropping it would remove the land it covers, so the build stops.
    """

    def __init__(self, count: int, examples: list[str], problem: str) -> None:
        self.count = count
        self.examples = examples
        super().__init__(f"{count:,} {problem} (e.g. {', '.join(examples)})")


class MGRSColumnMismatchError(ValueError):
    """Raised when a 1km cell's kmSQ_ID/EASTING/NORTHING columns disagree with its code.

    The id comes from the columns where they are filled, while the GZD and code fixes
    check the code against the geometry, so the two must agree.
    """

    def __init__(self, count: int, example: str | None) -> None:
        self.count = count
        self.example = example
        super().__init__(
            f"{count:,} 1km cell(s) have a 100km square or easting/northing in their columns "
            f"that differs from their MGRS code (e.g. {example!r})"
        )


@dataclass
class CreateFTWGridResult:
    """Result of FTW grid creation."""

    output_path: Path
    gzd: str | None  # None for partitioned output
    km_size: int
    total_cells: int
    gzd_count: int
    skipped_files: list[str] | None = None  # Files skipped due to missing columns


def _normalize_columns(conn: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """
    Get column name mapping for case-insensitive access.

    Returns a dict mapping lowercase names to actual column names.
    """
    columns = conn.execute("DESCRIBE mgrs_1km").fetchall()
    return {col[0].lower(): col[0] for col in columns}


def _check_required_columns(col_map: dict[str, str]) -> list[str]:
    """Check for required columns, return list of missing ones."""
    missing = []
    for required in REQUIRED_COLUMNS:
        if required not in col_map:
            missing.append(required.upper())
    return missing


def _get_column(col_map: dict[str, str], name: str) -> str:
    """Get actual column name from case-insensitive name."""
    return col_map.get(name.lower(), name)


def create_ftw_grid(
    input_path: str | Path,
    output_path: str | Path | None = None,
    km_size: int = 2,
    on_file_progress: Callable[[int, int, str], None] | None = None,
) -> CreateFTWGridResult:
    """
    Create a hierarchical FTW grid from 1km MGRS GeoParquet file(s).

    Groups 1km MGRS cells into larger grid cells and unions their geometries.
    Never crosses GZD or kmSQ_ID boundaries when aggregating.

    Each 1km cell's GZD comes from its geometry, not from its GZD column: the Source Coop
    MGRS grid files some cells under another GZD's label (e.g. 06K cells in the 18K file).
    A cell whose code points at another 100km square or 1km cell than its geometry is
    recoded from its geometry, or dropped if it is a sliver whose true cell is already
    there, leaving the strip it covered out of the grid (see ``_fix_source_cells``).

    Args:
        input_path: Path to either:
            - A single GeoParquet file (its GZD column must hold exactly one GZD)
            - A folder containing partitioned parquet files
        output_path: Output path.
            - For file input: If None, creates ftw_<gzd>.parquet
            - For folder input: Required, must be a folder for hive-partitioned output
        km_size: Grid cell size in km (must divide 100 evenly).
            Valid values: 1, 2, 4, 5, 10, 20, 25, 50, 100
        on_file_progress: Optional callback for folder input, called after each output
            GZD is written (current, total, gzd)

    Returns:
        CreateFTWGridResult with statistics about the operation

    Raises:
        FileNotFoundError: If input path doesn't exist
        InvalidKmSizeError: If km_size doesn't divide 100 evenly
        MultipleGZDError: If single file input contains more than one GZD
        GridCellError: If an output cell is not a single polygon of about km_size, or a
            miscoded 1km cell whose true cell exists is larger than a sliver
        MGRSColumnMismatchError: If kmSQ_ID/EASTING/NORTHING disagree with the MGRS code
        ValueError: If folder input but no output_path specified
    """
    input_p = Path(input_path).resolve()

    if not input_p.exists():
        raise FileNotFoundError(f"Input path not found: {input_p}")

    if km_size not in VALID_KM_SIZES:
        raise InvalidKmSizeError(km_size)

    # Determine if input is file or folder
    is_folder = input_p.is_dir()

    if is_folder:
        if output_path is None:
            raise ValueError("Output path is required when input is a folder")
        return _create_ftw_grid_partitioned(input_p, Path(output_path), km_size, on_file_progress)
    else:
        return _create_ftw_grid_single(input_p, output_path, km_size)


def _create_ftw_grid_single(
    input_path: Path,
    output_file: str | Path | None,
    km_size: int,
) -> CreateFTWGridResult:
    """Create FTW grid from a single file with exactly one GZD."""
    logger.info(f"Creating {km_size}x{km_size}km FTW grid from: {input_path.name}")

    # Create DuckDB connection with spatial extension
    conn = duckdb.connect(":memory:")
    conn.execute("INSTALL spatial; LOAD spatial;")

    # Load input file
    logger.info("Loading 1km MGRS data...")
    conn.execute(f"CREATE TABLE mgrs_1km AS SELECT * FROM '{sql_path(input_path)}'")

    input_count = conn.execute("SELECT COUNT(*) FROM mgrs_1km").fetchone()[0]
    logger.info(f"Loaded {input_count:,} 1km cells")

    # Get column mapping for case-insensitive access
    col_map = _normalize_columns(conn)

    # Check for required columns
    missing = _check_required_columns(col_map)
    if missing:
        conn.close()
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    gzd_col = _get_column(col_map, "GZD")

    # Check that input has exactly one GZD
    gzd_result = conn.execute(
        f'SELECT DISTINCT "{gzd_col}" FROM mgrs_1km ORDER BY "{gzd_col}"'
    ).fetchall()
    gzds = [row[0] for row in gzd_result]

    if len(gzds) != 1:
        conn.close()
        raise MultipleGZDError(len(gzds), gzds)

    gzd = gzds[0]
    logger.info(f"GZD: {gzd}")

    try:
        bbox_col = get_bbox_column_name(input_path)
        total_cells = _grid_from_table(conn, col_map, km_size, bbox_col, logging.INFO)
    except Exception:
        conn.close()
        raise

    # Determine output path
    if output_file:
        out_path = Path(output_file).resolve()
    else:
        out_path = input_path.parent / f"ftw_{gzd}.parquet"

    # Write output
    _write_output(conn, out_path, input_path)
    conn.close()

    return CreateFTWGridResult(
        output_path=out_path,
        gzd=gzd,
        km_size=km_size,
        total_cells=total_cells,
        gzd_count=1,
    )


def _create_ftw_grid_partitioned(
    input_folder: Path,
    output_folder: Path,
    km_size: int,
    on_file_progress: Callable[[int, int, str], None] | None = None,
) -> CreateFTWGridResult:
    """Create FTW grid from partitioned parquet files, output as hive partitions.

    Output is partitioned by the GZD each 1km cell's geometry lies in, so files are first
    mapped to the GZDs they hold: one file can feed two partitions, and one partition can
    collect cells from several files.
    """
    import geoparquet_io as gpio

    logger.info(f"Creating {km_size}x{km_size}km FTW grid from folder: {input_folder}")

    # Find all input parquet files
    input_files = sorted(input_folder.glob("**/*.parquet"))
    logger.info(f"Found {len(input_files)} parquet files to process")

    if not input_files:
        raise ValueError(f"No parquet files found in {input_folder}")

    files_by_gzd, skipped_files = _map_files_to_gzds(input_files)
    if not files_by_gzd:
        raise ValueError("No files were successfully processed")

    # Create output folder
    output_folder.mkdir(parents=True, exist_ok=True)

    total_cells = 0
    for i, (gzd, files) in enumerate(sorted(files_by_gzd.items())):
        conn = _load_gzd(gzd, files)
        bbox_col = _shared_bbox_column(files)
        try:
            col_map = _normalize_columns(conn)
            total_cells += _grid_from_table(conn, col_map, km_size, bbox_col, logging.DEBUG)
            arrow_table = _grid_arrow_table(conn)
        finally:
            conn.close()

        # Write to hive partition folder
        gzd_folder = output_folder / f"gzd={gzd}"
        gzd_folder.mkdir(parents=True, exist_ok=True)

        # Create gpio.Table and write with bbox if needed
        table = gpio.Table(arrow_table)
        if bbox_col is None:
            table = table.add_bbox()
        table.write(str(gzd_folder / f"ftw_{gzd}.parquet"))

        if on_file_progress:
            on_file_progress(i + 1, len(files_by_gzd), gzd)

    logger.info(f"Processed {len(files_by_gzd)} GZDs, skipped {len(skipped_files)} files")

    return CreateFTWGridResult(
        output_path=output_folder,
        gzd=None,  # Multiple GZDs
        km_size=km_size,
        total_cells=total_cells,
        gzd_count=len(files_by_gzd),
        skipped_files=skipped_files if skipped_files else None,
    )


def _map_files_to_gzds(input_files: list[Path]) -> tuple[dict[str, list[Path]], list[str]]:
    """Map each GZD to the files holding 1km cells whose geometry lies in it.

    Files missing the required columns, or with cells that have no easting/northing, are
    skipped and returned in the second element.
    """
    logger.info("Finding the GZDs each file's cells lie in...")
    files_by_gzd: dict[str, list[Path]] = {}
    skipped: list[str] = []
    for input_file in input_files:
        try:
            gzds = _file_gzds(input_file)
        except ValueError as e:
            logger.warning(f"Skipping {input_file.name}: {e}")
            gzds = None
        if gzds is None:
            skipped.append(str(input_file))
            continue
        for gzd in gzds:
            files_by_gzd.setdefault(gzd, []).append(input_file)
    return files_by_gzd, skipped


def _file_gzds(input_file: Path) -> list[str] | None:
    """The GZDs a file's 1km cells lie in, or None if it lacks the required columns.

    Raises MGRSCoordinateError (a ValueError) for cells without easting/northing.
    """
    conn = duckdb.connect(":memory:")
    try:
        conn.execute("INSTALL spatial; LOAD spatial;")
        conn.execute(f"CREATE VIEW mgrs_1km AS SELECT * FROM '{sql_path(input_file)}'")
        col_map = _normalize_columns(conn)
        if _check_required_columns(col_map):
            return None
        gzd_col, mgrs_col, kmsq_col, easting_col, northing_col = _source_columns(col_map)
        kmsq_expr, _ = _square_exprs(gzd_col, mgrs_col, kmsq_col)
        easting_expr, northing_expr = _coordinate_exprs(
            conn, gzd_col, mgrs_col, easting_col, northing_col, logging.DEBUG
        )
        _check_coordinates(conn, mgrs_col, kmsq_expr, easting_expr, northing_expr)
        true_gzd = _true_gzd_sql(f'"{gzd_col}"', _CENTROID_X, _CENTROID_Y)
        rows = conn.execute(f"SELECT DISTINCT {true_gzd} FROM mgrs_1km ORDER BY 1").fetchall()
        return [row[0] for row in rows]
    finally:
        conn.close()


def _load_gzd(gzd: str, files: list[Path]) -> duckdb.DuckDBPyConnection:
    """A connection whose mgrs_1km table holds the files' 1km cells that lie in ``gzd``.

    The caller is responsible for closing the connection.
    """
    conn = duckdb.connect(":memory:")
    conn.execute("INSTALL spatial; LOAD spatial;")
    if len(files) == 1:
        source = f"'{sql_path(files[0])}'"
    else:
        paths = ", ".join(f"'{sql_path(f)}'" for f in files)
        source = f"read_parquet([{paths}], union_by_name = true)"
    gzd_col = _get_column(_parquet_columns(conn, files[0]), "GZD")
    true_gzd = _true_gzd_sql(f'"{gzd_col}"', "_lon", "_lat")
    conn.execute(
        f"""CREATE TABLE mgrs_1km AS SELECT * EXCLUDE (_lon, _lat) FROM (
            SELECT *, {_CENTROID_X} AS _lon, {_CENTROID_Y} AS _lat FROM {source}
        ) WHERE {true_gzd} = ?""",
        [gzd],
    )
    return conn


def _shared_bbox_column(files: list[Path]) -> str | None:
    """The bbox column all the files declare, or None if any lacks it or they differ."""
    names = {get_bbox_column_name(f) for f in files}
    return names.pop() if len(names) == 1 else None


def _parquet_columns(conn: duckdb.DuckDBPyConnection, path: Path) -> dict[str, str]:
    """Lowercase to actual column names of a parquet file."""
    columns = conn.execute(f"DESCRIBE SELECT * FROM '{sql_path(path)}'").fetchall()
    return {col[0].lower(): col[0] for col in columns}


def _source_columns(
    col_map: dict[str, str],
) -> tuple[str, str, str | None, str | None, str | None]:
    """Actual names of the GZD, MGRS, kmSQ_ID, EASTING and NORTHING columns (None if absent)."""

    def optional(name: str) -> str | None:
        return _get_column(col_map, name) if name.lower() in col_map else None

    return (
        _get_column(col_map, "GZD"),
        _get_column(col_map, "MGRS"),
        optional("kmSQ_ID"),
        optional("EASTING"),
        optional("NORTHING"),
    )


def _grid_from_table(
    conn: duckdb.DuckDBPyConnection,
    col_map: dict[str, str],
    km_size: int,
    bbox_col: str | None,
    level: int,
) -> int:
    """Fix the mgrs_1km table's cells, aggregate them into ftw_grid and check the cells.

    Returns the number of grid cells. ``bbox_col`` is the input's bbox column, if every
    input file has it; ``level`` is the log level for progress lines.
    """
    gzd_col, mgrs_col, kmsq_col, easting_col, northing_col = _source_columns(col_map)
    _fix_source_cells(conn, gzd_col, mgrs_col, kmsq_col, easting_col, northing_col)
    total_cells, _ = _build_and_execute_query(
        conn,
        km_size,
        gzd_col,
        mgrs_col,
        kmsq_col,
        easting_col,
        northing_col,
        bbox_col,
        level,
    )
    _check_cells(conn, km_size)
    return total_cells


_CENTROID_X = "ST_X(ST_Centroid(geometry))"
# Cell number column _fix_source_cells adds to mgrs_1km while it works.
_CELL = "_ftw_cell"
_CENTROID_Y = "ST_Y(ST_Centroid(geometry))"


def _zone_sql(lon: str, lat: str) -> str:
    """SQL for the UTM zone of a point, with the 32V and 31X-37X exceptions."""
    return f"""(CASE
        WHEN {lat} >= 56 AND {lat} < 64 AND {lon} >= 3 AND {lon} < 12 THEN 32
        WHEN {lat} >= 72 AND {lon} >= 0 AND {lon} < 9 THEN 31
        WHEN {lat} >= 72 AND {lon} >= 9 AND {lon} < 21 THEN 33
        WHEN {lat} >= 72 AND {lon} >= 21 AND {lon} < 33 THEN 35
        WHEN {lat} >= 72 AND {lon} >= 33 AND {lon} < 42 THEN 37
        ELSE least(60, CAST(floor(({lon} + 180) / 6) AS INTEGER) + 1) END)"""


def _band_sql(lat: str) -> str:
    """SQL for the MGRS latitude band letter of a latitude."""
    index = f"least(20, greatest(1, CAST(floor(({lat} + 80) / 8) AS INTEGER) + 1))"
    return f"substr('{BAND_LETTERS}', {index}, 1)"


def _true_gzd_sql(label: str, lon: str, lat: str) -> str:
    """SQL for the GZD a point lies in, given the GZD it is labelled with.

    A label naming that GZD is kept as written (so an unpadded ``3X`` stays ``3X``); any
    other label is replaced by the zero-padded GZD of the point.
    """
    zone, band = _zone_sql(lon, lat), _band_sql(lat)
    return (
        f"(CASE WHEN TRY_CAST(regexp_extract({label}, '^([0-9]+)', 1) AS INTEGER) = {zone} "
        f"AND right({label}, 1) = {band} THEN {label} "
        f"ELSE lpad(CAST({zone} AS VARCHAR), 2, '0') || {band} END)"
    )


def _square_code_sql(zone: str, easting: str, northing: str) -> str:
    """SQL for the 100km square letters and 1km digits (e.g. ``PE0471``) of a UTM point."""

    def units(value: str, size: int) -> str:
        return f"CAST(floor({value} / {size}) AS INTEGER)"

    column_sets = "['ABCDEFGH', 'JKLMNPQR', 'STUVWXYZ']"
    col = f"substr({column_sets}[({zone} - 1) % 3 + 1], {units(easting, 100000)}, 1)"
    row_index = f"({units(northing, 100000)} + CASE WHEN {zone} % 2 = 0 THEN 5 ELSE 0 END) % 20"
    row = f"substr('ABCDEFGHJKLMNPQRSTUV', {row_index} + 1, 1)"
    digits = " || ".join(
        f"lpad(CAST({units(v, 1000)} % 100 AS VARCHAR), 2, '0')" for v in (easting, northing)
    )
    return f"{col} || {row} || {digits}"


def _fix_source_cells(
    conn: duckdb.DuckDBPyConnection,
    gzd_col: str,
    mgrs_col: str,
    kmsq_col: str | None,
    easting_col: str | None,
    northing_col: str | None,
) -> None:
    """Make each 1km cell's GZD and code those of its geometry, in the mgrs_1km table.

    The Source Coop MGRS grid has cells whose label disagrees with their geometry:

    - whole GZDs filed under another GZD's label, in both the GZD column and the code
      (06K cells in the 18K file, 33W in 33C, ...). They get the GZD of their centroid.
    - slivers along 100km square edges whose code names the neighbouring square (or
      another row of 1km cells), up to 0.006 km2, while the cell their centroid lies in
      exists as its own row. They are dropped, so they no longer land in a cell 100km
      away, and the true cell keeps its extent. No other row covers a sliver's strip, so
      the grid leaves it out (3.5 km2 in all over the Source Coop grid). A row like this
      bigger than MAX_SLIVER_KM2 raises GridCellError instead.
    - cells coded as another cell that does not exist elsewhere (195 cells in 21L all
      coded 21LYL5093). They get the code of their centroid.

    The centroid's code is computed in its UTM zone; cells whose code matches are left as
    they are, so the grid built from them is unchanged.
    """
    zone = _zone_sql("lon", "lat")
    epsg = f"'EPSG:' || CAST((CASE WHEN lat < 0 THEN 32700 ELSE 32600 END) + {zone} AS VARCHAR)"
    # Rows are matched by a cell number written once, not by rowid: a checkpoint after
    # a delete can compact the table and renumber rowids between two statements, and
    # DuckDB checkpoints on writes to any table (cell_fix and cell_recode included).
    conn.execute(f"ALTER TABLE mgrs_1km ADD COLUMN {_CELL} BIGINT")
    conn.execute(f"UPDATE mgrs_1km SET {_CELL} = rowid")
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE cell_fix AS
        WITH points AS (
            SELECT {_CELL} AS rid, "{gzd_col}" AS label, "{mgrs_col}" AS code,
                {_CENTROID_X} AS lon, {_CENTROID_Y} AS lat
            FROM mgrs_1km
        ),
        utm AS (
            SELECT *, {_true_gzd_sql("label", "lon", "lat")} AS gzd, {zone} AS utm_zone,
                ST_Transform(ST_Point(lon, lat), 'EPSG:4326', {epsg}, always_xy := true) AS p
            FROM points
        )
        SELECT rid, label, gzd, gzd || substr(code, length(label) + 1) AS code,
            {_square_code_sql("utm_zone", "ST_X(p)", "ST_Y(p)")} AS geo_code, {epsg} AS epsg
        FROM utm
    """)
    _relabel_gzds(conn, gzd_col, mgrs_col)
    _recode_cells(conn, mgrs_col, kmsq_col, easting_col, northing_col)
    conn.execute(f"ALTER TABLE mgrs_1km DROP COLUMN {_CELL}")


def _relabel_gzds(conn: duckdb.DuckDBPyConnection, gzd_col: str, mgrs_col: str) -> None:
    """Give cells labelled with another GZD the GZD of their geometry, in both columns."""
    moves = conn.execute(
        "SELECT label, gzd, count(*) FROM cell_fix WHERE gzd <> label GROUP BY ALL ORDER BY ALL"
    ).fetchall()
    if not moves:
        return
    conn.execute(f"""
        UPDATE mgrs_1km SET "{gzd_col}" = f.gzd, "{mgrs_col}" = f.code
        FROM cell_fix f WHERE mgrs_1km.{_CELL} = f.rid AND f.gzd <> f.label
    """)
    for label, gzd, count in moves:
        logger.warning(f"Moved {count:,} 1km cells labelled {label} to {gzd}, where they lie")


def _recode_cells(
    conn: duckdb.DuckDBPyConnection,
    mgrs_col: str,
    kmsq_col: str | None,
    easting_col: str | None,
    northing_col: str | None,
) -> None:
    """Drop or recode 1km cells whose code is not that of their geometry."""
    tail = "substr(code, length(gzd) + 1)"
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE cell_recode AS
        WITH bad AS (
            SELECT rid, code, gzd || geo_code AS true_code, epsg FROM cell_fix
            WHERE regexp_full_match({tail}, '[A-Z]{{2}}[0-9]{{4}}') AND {tail} <> geo_code
        )
        SELECT bad.*, true_code IN (
            SELECT code FROM cell_fix
            WHERE code IN (SELECT true_code FROM bad) AND {tail} = geo_code
        ) AS true_exists,
        ST_Area(ST_Transform(m.geometry, 'EPSG:4326', bad.epsg, always_xy := true)) / 1e6 AS km2
        FROM bad JOIN mgrs_1km m ON m.{_CELL} = bad.rid
    """)
    _refuse_large_duplicates(conn)
    slivers, km2, recoded, example, gzds = conn.execute(
        "SELECT count(*) FILTER (true_exists), coalesce(sum(km2) FILTER (true_exists), 0), "
        "count(*) FILTER (NOT true_exists), "
        "ANY_VALUE(code || ' -> ' || true_code) FILTER (NOT true_exists), "
        "string_agg(DISTINCT left(true_code, length(true_code) - 6), ', ') FROM cell_recode"
    ).fetchone()
    if slivers:
        conn.execute(
            f"DELETE FROM mgrs_1km WHERE {_CELL} IN (SELECT rid FROM cell_recode WHERE true_exists)"
        )
        logger.warning(
            f"Dropped {slivers:,} 1km slivers in {gzds}: strips along 100km square edges coded "
            "as the neighbouring square or cell. No other cell covers them, so the "
            f"{km2:.4f} km2 they covered is left out of the grid"
        )
    if recoded:
        sets = [f'"{mgrs_col}" = r.true_code']
        if kmsq_col:
            sets.append(f'"{kmsq_col}" = substr(r.true_code, length(r.true_code) - 5, 2)')
        sets += [f'"{col}" = NULL' for col in (easting_col, northing_col) if col]
        conn.execute(f"""
            UPDATE mgrs_1km SET {", ".join(sets)}
            FROM cell_recode r WHERE mgrs_1km.{_CELL} = r.rid AND NOT r.true_exists
        """)
        logger.warning(
            f"Recoded {recoded:,} 1km cells in {gzds} from their geometry, which their code "
            f"did not match (e.g. {example})"
        )


def _refuse_large_duplicates(conn: duckdb.DuckDBPyConnection) -> None:
    """Refuse miscoded rows whose true cell exists but which are too big to be slivers."""
    count, examples = conn.execute(
        f"SELECT count(*), list(code || ' -> ' || true_code ORDER BY code)[1:5] "
        f"FROM cell_recode WHERE true_exists AND km2 > {MAX_SLIVER_KM2}"
    ).fetchone()
    if count:
        raise GridCellError(
            count,
            examples,
            "1km cell(s) are coded as another cell, and the cell their geometry lies in "
            f"already exists, but they are larger than a sliver ({MAX_SLIVER_KM2} km2)",
        )


def _check_cells(conn: duckdb.DuckDBPyConnection, km_size: int) -> None:
    """Refuse grid cells that are not one polygon at most MAX_CELL_EXTENT * km_size across."""
    max_km = MAX_CELL_EXTENT * km_size
    # Width at the bbox's poleward edge, where its longitude span is measured.
    width = (
        "(ST_XMax(geometry) - ST_XMin(geometry)) * 111.32 "
        "* cos(radians(greatest(abs(ST_YMin(geometry)), abs(ST_YMax(geometry)))))"
    )
    height = "(ST_YMax(geometry) - ST_YMin(geometry)) * 111.32"
    count, examples = conn.execute(f"""
        SELECT count(*), list(id ORDER BY id)[1:5] FROM ftw_grid
        WHERE ST_NumGeometries(geometry) <> 1
            OR CAST(ST_GeometryType(geometry) AS VARCHAR) NOT IN ('POLYGON', 'MULTIPOLYGON')
            OR {width} > {max_km} OR {height} > {max_km}
    """).fetchone()
    if count:
        raise GridCellError(
            count, examples, f"grid cell(s) are not a single polygon at most {max_km:g} km across"
        )


def _mgrs_digits(gzd_col: str, mgrs_col: str, offset: int) -> str:
    """SQL for two digits of a 1km MGRS code (``<gzd><square><ee><nn>``), else NULL.

    Only a code of exactly that length with four digits after the square counts, so
    codes at another precision or with signs or spaces are not misread.
    """
    start = f'LENGTH("{gzd_col}") + 3'
    return (
        f'CASE WHEN LENGTH("{mgrs_col}") = LENGTH("{gzd_col}") + 6 '
        f"AND regexp_full_match(SUBSTRING(\"{mgrs_col}\", {start}, 4), '[0-9]{{4}}') "
        f'THEN CAST(SUBSTRING("{mgrs_col}", LENGTH("{gzd_col}") + {offset}, 2) AS INT) END'
    )


def _coordinate_exprs(
    conn: duckdb.DuckDBPyConnection,
    gzd_col: str,
    mgrs_col: str,
    easting_col: str | None,
    northing_col: str | None,
    level: int,
) -> tuple[str, str]:
    """SQL for each 1km cell's easting/northing index within its 100km square.

    Uses the EASTING/NORTHING columns where they are filled and falls back to the digits
    of the MGRS code (``<gzd><square><ee><nn>``) where they are null. Some GZDs of the
    Source Coop MGRS grid ship with those columns empty, so trusting them alone collapses
    every 100km square into one cell with no digits in its id.
    """
    mgrs_e, mgrs_n = (_mgrs_digits(gzd_col, mgrs_col, offset) for offset in (3, 5))
    if not (easting_col and northing_col):
        logger.log(level, "Parsing easting/northing from MGRS code")
        return mgrs_e, mgrs_n

    sample = conn.execute(
        f'SELECT "{easting_col}" FROM mgrs_1km WHERE "{easting_col}" IS NOT NULL LIMIT 1'
    ).fetchone()
    if sample is None:
        logger.log(level, "EASTING/NORTHING are empty; parsing them from the MGRS code")
        return mgrs_e, mgrs_n

    logger.log(level, f"Sample EASTING value: {sample[0]}")
    if "m" in str(sample[0]).lower():
        logger.log(
            level, "Detected full coordinate format (e.g., '706000mE'), extracting 1km indices"
        )
        col_e, col_n = (
            f"(TRY_CAST(REGEXP_REPLACE(\"{col}\", '[^0-9]', '', 'g') AS BIGINT) // 1000) % 100"
            for col in (easting_col, northing_col)
        )
    else:
        logger.log(level, "Detected simple index format")
        col_e, col_n = (f'TRY_CAST("{col}" AS INT)' for col in (easting_col, northing_col))
    return f"COALESCE({col_e}, {mgrs_e})", f"COALESCE({col_n}, {mgrs_n})"


def _square_exprs(gzd_col: str, mgrs_col: str, kmsq_col: str | None) -> tuple[str, str]:
    """SQL for each 1km cell's 100km square letters and 10km MGRS code.

    The square comes from kmSQ_ID where filled, else from the 1km MGRS code
    (``<gzd><square><ee><nn>``). The 10km code is always the GZD, the square and the first
    digit of each of easting and northing from that code: the Source Coop MGRS grid's own
    MGRS_10km column is wrong in some GZDs (it drops the leading zero of small northings
    near the equator, and has an extra digit in 03X).
    """
    gzd_len = f'LENGTH("{gzd_col}")'
    code_square = f'SUBSTRING("{mgrs_col}", {gzd_len} + 1, 2)'
    tenkm = (
        f'SUBSTRING("{mgrs_col}", 1, {gzd_len} + 3) || SUBSTRING("{mgrs_col}", {gzd_len} + 5, 1)'
    )
    square = f'COALESCE(CAST("{kmsq_col}" AS VARCHAR), {code_square})' if kmsq_col else code_square
    return square, tenkm


def _check_coordinates(
    conn: duckdb.DuckDBPyConnection,
    mgrs_col: str,
    kmsq_expr: str,
    easting_expr: str,
    northing_expr: str,
) -> None:
    """Refuse cells without a two-letter square and an easting/northing (0-99)."""
    count, example = conn.execute(
        f'SELECT COUNT(*), ANY_VALUE("{mgrs_col}") FROM mgrs_1km '
        f"WHERE NOT COALESCE(regexp_full_match({kmsq_expr}, '[A-Z]{{2}}'), FALSE) "
        f"OR ({easting_expr}) IS NULL OR ({northing_expr}) IS NULL "
        f"OR ({easting_expr}) NOT BETWEEN 0 AND 99 OR ({northing_expr}) NOT BETWEEN 0 AND 99"
    ).fetchone()
    if count:
        raise MGRSCoordinateError(count, example)


def _check_columns_match_code(
    conn: duckdb.DuckDBPyConnection,
    gzd_col: str,
    mgrs_col: str,
    kmsq_expr: str,
    easting_expr: str,
    northing_expr: str,
) -> None:
    """Refuse cells whose id from the columns differs from the id in their MGRS code.

    Ids come from kmSQ_ID/EASTING/NORTHING where filled, but the code is what
    _fix_source_cells checks against the geometry. Cells with no well-formed 1km code
    are not compared.
    """
    code_e, code_n = (_mgrs_digits(gzd_col, mgrs_col, offset) for offset in (3, 5))
    code_square = f'SUBSTRING("{mgrs_col}", LENGTH("{gzd_col}") + 1, 2)'
    count, example = conn.execute(f"""
        SELECT count(*), ANY_VALUE("{mgrs_col}") FROM mgrs_1km
        WHERE ({code_e}) IS NOT NULL AND (
            ({kmsq_expr}) <> {code_square} OR ({easting_expr}) <> ({code_e})
            OR ({northing_expr}) <> ({code_n})
        )
    """).fetchone()
    if count:
        raise MGRSColumnMismatchError(count, example)


def _build_and_execute_query(
    conn: duckdb.DuckDBPyConnection,
    km_size: int,
    gzd_col: str,
    mgrs_col: str,
    kmsq_col: str | None,
    easting_col: str | None,
    northing_col: str | None,
    bbox_col: str | None,
    level: int,
) -> tuple[int, int]:
    """Build and execute the aggregation query. Returns (total_cells, kmsq_count).

    ``level`` is the log level for progress lines; per-file runs pass DEBUG.
    """

    kmsq_expr, mgrs_10km_expr = _square_exprs(gzd_col, mgrs_col, kmsq_col)
    easting_expr, northing_expr = _coordinate_exprs(
        conn, gzd_col, mgrs_col, easting_col, northing_col, level
    )
    _check_coordinates(conn, mgrs_col, kmsq_expr, easting_expr, northing_expr)
    _check_columns_match_code(conn, gzd_col, mgrs_col, kmsq_expr, easting_expr, northing_expr)

    # Build bbox expressions if input has bbox
    bbox_parsed = ""
    bbox_with_parents = ""
    bbox_select = ""
    if bbox_col:
        bbox_parsed = f',\n            "{bbox_col}"'
        bbox_with_parents = f',\n            "{bbox_col}"'
        bbox_select = f""",
        STRUCT_PACK(
            xmin := MIN("{bbox_col}".xmin),
            ymin := MIN("{bbox_col}".ymin),
            xmax := MAX("{bbox_col}".xmax),
            ymax := MAX("{bbox_col}".ymax)
        ) AS bbox"""

    # Build the aggregation query
    logger.log(level, f"Aggregating into {km_size}x{km_size}km cells (this may take a while)...")

    query = f"""
    WITH parsed AS (
        SELECT
            "{gzd_col}" AS GZD,
            {kmsq_expr} AS kmSQ_ID,
            {mgrs_10km_expr} AS MGRS_10km,
            CAST({easting_expr} AS INT) AS e,
            CAST({northing_expr} AS INT) AS n,
            geometry{bbox_parsed}
        FROM mgrs_1km
    ),
    with_parents AS (
        SELECT
            GZD,
            kmSQ_ID,
            MGRS_10km,
            e,
            n,
            (e // {km_size}) * {km_size} AS parent_e,
            (n // {km_size}) * {km_size} AS parent_n,
            geometry{bbox_with_parents}
        FROM parsed
    )
    SELECT
        GZD AS gzd,
        ANY_VALUE(MGRS_10km) AS mgrs_10km,
        CONCAT(
            'ftw-', GZD, kmSQ_ID,
            LPAD(CAST(parent_e AS VARCHAR), 2, '0'),
            LPAD(CAST(parent_n AS VARCHAR), 2, '0')
        ) AS id,
        ST_Union_Agg(geometry) AS geometry{bbox_select}
    FROM with_parents
    GROUP BY
        GZD, kmSQ_ID, parent_e, parent_n
    ORDER BY
        GZD, kmSQ_ID, parent_e, parent_n
    """

    conn.execute(f"CREATE TABLE ftw_grid AS {query}")
    logger.log(level, "Aggregation complete")

    # Get statistics
    stats = conn.execute("""
        SELECT
            COUNT(*) as total_cells,
            COUNT(DISTINCT mgrs_10km) as kmsq_count
        FROM ftw_grid
    """).fetchone()

    total_cells, kmsq_count = stats
    logger.log(
        level,
        f"Created {total_cells:,} {km_size}x{km_size}km cells across {kmsq_count} 10km squares",
    )

    return total_cells, kmsq_count


def _grid_arrow_table(conn: duckdb.DuckDBPyConnection) -> pa.Table:
    """The ftw_grid table as Arrow, with the geometry as WKB.

    DuckDB hands GEOMETRY to Arrow in its own internal encoding, which readers then fail
    to parse as WKB, so convert it explicitly.
    """
    return conn.execute(
        "SELECT * REPLACE (ST_AsWKB(geometry) AS geometry) FROM ftw_grid"
    ).fetch_arrow_table()


def _write_output(
    conn: duckdb.DuckDBPyConnection,
    out_path: Path,
    input_path: Path,
) -> None:
    """Write output as GeoParquet with bbox."""
    import geoparquet_io as gpio

    logger.info(f"Writing output to: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrow_table = _grid_arrow_table(conn)

    # Create gpio.Table and write with bbox if needed
    table = gpio.Table(arrow_table)
    if not has_bbox_column(input_path):
        logger.info("Adding bbox column...")
        table = table.add_bbox()
    table.write(str(out_path))
