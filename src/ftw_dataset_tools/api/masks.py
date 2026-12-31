"""Core API for creating raster masks from vector boundaries."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import rasterio
import shapely
from rasterio import features
from rasterio.crs import CRS
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import transform_bounds

from ftw_dataset_tools.api import decode, field_stats
from ftw_dataset_tools.api.chip_grid import reprojector, utm_grid_for_cell
from ftw_dataset_tools.api.geo import detect_geometry_column, ensure_spatial_loaded, sql_path
from ftw_dataset_tools.api.label_extent import (
    INSTANCE_UNKNOWN_VALUE,
    OUTSIDE_EXTENT_VALUE,
    LabelExtent,
    extent_pieces,
    load_label_extent,
)
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.raster_stats import compute_band_stats, embed_band_stats

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable
    from concurrent.futures import Future

    from affine import Affine


class MaskType(str, Enum):
    """Type of mask to create."""

    INSTANCE = "instance"
    SEMANTIC_2_CLASS = "semantic_2_class"
    SEMANTIC_3_CLASS = "semantic_3_class"
    DECODE_BOUNDARY = "decode_boundary"
    DECODE_DISTANCE = "decode_distance"


logger = get_logger(__name__)


def get_mask_filename(grid_id: str, mask_type: MaskType, year: int | None = None) -> str:
    """
    Generate mask filename for a grid cell.

    Args:
        grid_id: The grid cell ID (e.g., "ftw-34UFF1628")
        mask_type: Type of mask
        year: Optional year to include in filename (e.g., 2024)

    Returns:
        Filename like "{grid_id}_{year}_{mask_type.value}.tif" if year provided,
        otherwise "{grid_id}_{mask_type.value}.tif"
    """
    if year is not None:
        return f"{grid_id}_{year}_{mask_type.value}.tif"
    return f"{grid_id}_{mask_type.value}.tif"


def get_item_id(grid_id: str, year: int | None = None) -> str:
    """
    Generate STAC item ID for a grid cell.

    Args:
        grid_id: The grid cell ID (e.g., "ftw-34UFF1628")
        year: Optional year to include in item ID (e.g., 2024)

    Returns:
        Item ID like "{grid_id}_{year}" if year provided,
        otherwise "{grid_id}"
    """
    if year is not None:
        return f"{grid_id}_{year}"
    return grid_id


# 2 to 5 digits per axis, the precision growing as chips shrink below 1 km.
_FTW_GRID_ID = re.compile(r"^ftw-(?P<square>.+?)(?:\d{2}){2,5}$")


def get_mgrs_square(grid_id: str) -> str:
    """MGRS 100 km square of an FTW grid id ('ftw-33UXP0410', 'ftw-33UXP041100' -> '33UXP').

    Ids that are not FTW grid ids (custom grids) return 'other' so they still
    get a sub-catalog.
    """
    match = _FTW_GRID_ID.match(grid_id)
    return match.group("square") if match else "other"


def chip_dirs_for_ids(
    grid_ids: Iterable[str],
    chips_base_dir: Path | str,
    year: int | None = None,
) -> dict[str, Path]:
    """Create one chip directory per grid id, nested by MGRS 100 km square.

    The single implementation of the ``<base>/<square>/<item_id>/`` layout. Callers
    that already hold the filtered grid ids use this directly; :func:`build_chip_dirs`
    queries them from a chips file first.

    Args:
        grid_ids: Grid cell ids to create directories for
        chips_base_dir: Base directory items live under (``<output>/chips``)
        year: Optional year folded into the item id

    Returns:
        Dict mapping item_id to its created directory.
    """
    base = Path(chips_base_dir)
    chip_dirs: dict[str, Path] = {}
    for grid_id in grid_ids:
        grid_id_str = str(grid_id)
        item_id = get_item_id(grid_id_str, year)
        chip_dir = base / get_mgrs_square(grid_id_str) / item_id
        chip_dir.mkdir(parents=True, exist_ok=True)
        chip_dirs[item_id] = chip_dir
    return chip_dirs


def build_chip_dirs(
    chips_file: str | Path,
    chips_base_dir: Path | str,
    min_coverage: float = field_stats.DEFAULT_MIN_COVERAGE,
    year: int | None = None,
    grid_id_col: str = "id",
    coverage_col: str | None = "field_coverage_pct",
    chip_ids: Collection[str] | None = None,
) -> dict[str, Path]:
    """Create per-chip directories for grids at or above the coverage threshold.

    Shared by the pipeline's mask stage and standalone ``create-masks`` so both
    write chips to the same paths.

    Args:
        chips_file: Path to chips GeoParquet file (from create-chips)
        chips_base_dir: Base directory items live under (``<output>/chips``)
        min_coverage: Minimum coverage percentage to include
        year: Optional year folded into the item id
        grid_id_col: Column name for grid cell ID
        coverage_col: Column name for field coverage percentage; falsy disables filtering
        chip_ids: Only these grid ids (``ftwd run --chip-ids``); None creates them all

    Returns:
        Dict mapping item_id to its created directory.

    Raises:
        ValueError: If grid_id_col or coverage_col is missing from the chips file.
    """
    conn = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(conn)
        # Checked up front so a missing column is a clear error rather than a
        # DuckDB BinderException from the SELECT below.
        schema = conn.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(chips_file)]
        ).fetchall()
        col_names = {row[0] for row in schema}
        if grid_id_col not in col_names:
            raise ValueError(f"Grid ID column '{grid_id_col}' not found in chips file")
        if coverage_col and coverage_col not in col_names:
            raise ValueError(f"Coverage column '{coverage_col}' not found in chips file")

        coverage_filter = f'WHERE "{coverage_col}" >= {min_coverage}' if coverage_col else ""
        rows = conn.execute(
            f"""
            SELECT "{grid_id_col}"
            FROM '{sql_path(chips_file)}'
            {coverage_filter}
            """
        ).fetchall()
    finally:
        conn.close()

    ids = (row[0] for row in rows)
    if chip_ids is not None:
        ids = (grid_id for grid_id in ids if str(grid_id) in chip_ids)
    return chip_dirs_for_ids(ids, chips_base_dir, year)


def get_mask_output_path(
    grid_id: str,
    mask_type: MaskType,
    chip_dirs: dict[str, Path],
    year: int | None = None,
) -> Path:
    """
    Get the output path for a mask file, next to its chip's STAC item.

    Args:
        grid_id: The grid cell ID
        mask_type: Type of mask
        chip_dirs: Dict mapping item_id (grid_id or grid_id_year) to chip directory.
                   The item_id MUST exist in the mapping.
        year: Optional year for year-based naming convention

    Returns:
        Full path for the mask file

    Raises:
        KeyError: If item_id is not in the mapping.
    """
    item_id = get_item_id(grid_id, year)
    if item_id not in chip_dirs:
        raise KeyError(
            f"Item ID '{item_id}' not found in chip_dirs mapping for mask type "
            f"'{mask_type.value}'. Caller should skip this grid cell or ensure "
            f"chip_dirs contains all expected item IDs."
        )
    return chip_dirs[item_id] / get_mask_filename(grid_id, mask_type, year)


@dataclass
class MaskResult:
    """Result of a single mask creation."""

    grid_id: str
    output_path: Path
    width: int
    height: int


@dataclass
class CreateMasksResult:
    """Result of mask creation operation."""

    masks_created: list[MaskResult]
    masks_skipped: list[tuple[str, str]]  # (grid_id, reason)
    field_dataset: str
    masks_existing: int = 0  # Cells skipped because an output file already existed.
    pool_restarts: int = 0  # Times the ProcessPoolExecutor had to be recreated.

    @property
    def total_created(self) -> int:
        """Total number of masks created."""
        return len(self.masks_created)

    @property
    def total_skipped(self) -> int:
        """Total number of masks skipped."""
        return len(self.masks_skipped)


def mask_run_summary_lines(results: Iterable[CreateMasksResult]) -> list[str]:
    """Report lines for outputs reused and worker-pool restarts, if any.

    Shared by every entry point that drives ``create_masks`` - the standalone
    ``create-masks`` command and the pipeline - so a run degraded by repeated
    worker deaths never looks clean from one of them and not the other. Callers
    print their own created/skipped counts, which they phrase differently.
    """
    results = list(results)
    lines: list[str] = []

    existing = sum(r.masks_existing for r in results)
    if existing > 0:
        lines.append(f"  Masks reused: {existing:,}")

    # Every mask type shares one worker pool, so take the count, not the sum.
    restarts = max((r.pool_restarts for r in results), default=0)
    if restarts > 0:
        lines.append(f"  Worker pool restarts: {restarts}")

    return lines


# (path, mtime_ns, geometry column) -> _bbox_covering's answer. Per process: each mask worker
# reads a file's footer once instead of once per chip; a rewritten file gets a new mtime.
_COVERING_CACHE: dict[tuple[str, int, str], dict[str, str] | None] = {}


def _cached_bbox_covering(path: Path, geom_col: str) -> dict[str, str] | None:
    key = (str(path), path.stat().st_mtime_ns, geom_col)
    if key not in _COVERING_CACHE:
        _COVERING_CACHE[key] = _bbox_covering(path, geom_col)
    return _COVERING_CACHE[key]


_BBOX_SIDES = ("xmin", "ymin", "xmax", "ymax")

# Rows checked to confirm a bbox column holds its geometry's envelope before it is trusted.
_BBOX_CHECK_ROWS = 2000

# Slack, relative to the coordinate, that the check allows a bbox side and the prefilter adds
# to each chip side. Equal, so a bbox the check accepts can never cost a geometry its chip.
_BBOX_REL_TOL = 1e-6


def _bbox_pad(value: float) -> float:
    return _BBOX_REL_TOL * (1 + abs(value))


def _geometry_is_geographic(schema, geom_col: str) -> bool:
    """Whether the GeoParquet metadata puts ``geom_col`` in lon/lat (absent crs = OGC:CRS84)."""
    import pyproj

    try:
        column = json.loads((schema.metadata or {}).get(b"geo", b"{}"))["columns"][geom_col]
    except (KeyError, TypeError, ValueError):
        return False
    if "crs" not in column:
        return True
    crs = column["crs"]
    if crs is None:
        return False
    try:
        return pyproj.CRS.from_user_input(
            json.dumps(crs) if isinstance(crs, dict) else crs
        ).is_geographic
    except pyproj.exceptions.CRSError:
        return False


def _bbox_footer_ok(path: Path, column: str, fields: dict[str, str], geographic: bool) -> bool:
    """Whole-file guard from the Parquet footer: no NULL bbox sides, and lon/lat in range.

    The row sample in ``_bbox_matches_geometry`` can't see rows past it; every row group's
    statistics can. A NULL side would make the prefilter drop its row. A projected value in
    a lon/lat file means some rows' bbox is stale.
    """
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    if meta.num_row_groups == 0:
        return False
    first = meta.row_group(0)
    index = {first.column(i).path_in_schema: i for i in range(first.num_columns)}
    limits = {"xmin": 180.0, "xmax": 180.0, "ymin": 90.0, "ymax": 90.0}
    for side, field in fields.items():
        i = index.get(f"{column}.{field}")
        if i is None:
            return False
        for rg in range(meta.num_row_groups):
            stats = meta.row_group(rg).column(i).statistics
            if stats is None or not stats.has_min_max or stats.null_count != 0:
                return False
            if geographic and not (
                -limits[side] - 1e-6 <= stats.min and stats.max <= limits[side] + 1e-6
            ):
                return False
    return True


def _declared_covering(schema, geom_col: str) -> dict[str, list[str]] | None:
    """The ``{side: [column, field]}`` bbox covering the GeoParquet metadata declares, if any."""
    try:
        geo = json.loads((schema.metadata or {}).get(b"geo", b"{}"))
        covering = geo["columns"][geom_col]["covering"]["bbox"]
        parts = {side: covering[side] for side in _BBOX_SIDES}
    except (KeyError, TypeError, ValueError):
        return None
    if not all(isinstance(p, list) and len(p) == 2 for p in parts.values()):
        return None
    return parts


def _struct_has_fields(schema, column: str, fields: set[str]) -> bool:
    import pyarrow as pa

    if column not in schema.names:
        return False
    kind = schema.field(column).type
    return pa.types.is_struct(kind) and {f.name for f in kind} >= fields


def _bbox_matches_geometry(path: Path, geom_col: str, sides: dict[str, str]) -> bool:
    """Whether the bbox columns contain each sampled geometry's envelope.

    Guards against a covering left stale by a reprojection (still in the source CRS),
    which would otherwise make every chip's query come back empty without an error.
    """
    conn = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(conn)
        # One thread: LIMIT then reads the file's first rows, the same in every worker.
        conn.execute("SET threads = 1")
        g = '"' + geom_col.replace('"', '""') + '"'
        # Covers float rounding of a correct bbox, not a different CRS.
        tol = f"{_BBOX_REL_TOL} * (1 + abs({{v}}))"
        outside = " OR ".join(
            f"{sides[s]} IS NULL OR {sides[s]} {op} {fn}({g}) {sign} " + tol.format(v=f"{fn}({g})")
            for s, op, fn, sign in (
                ("xmin", ">", "ST_XMin", "+"),
                ("ymin", ">", "ST_YMin", "+"),
                ("xmax", "<", "ST_XMax", "-"),
                ("ymax", "<", "ST_YMax", "-"),
            )
        )
        bad, total = conn.execute(
            f"""SELECT count(*) FILTER (WHERE coalesce({outside}, true)), count(*)
                FROM (SELECT * FROM '{sql_path(path)}' WHERE {g} IS NOT NULL
                      LIMIT {_BBOX_CHECK_ROWS})"""
        ).fetchone()
    except duckdb.Error:
        return False
    finally:
        conn.close()
    return total > 0 and bad == 0


def _bbox_covering(path: Path, geom_col: str) -> dict[str, str] | None:
    """SQL for each side of a bbox column that holds ``geom_col``'s envelope, or None.

    Tries the covering the GeoParquet metadata declares, then a plain ``bbox`` struct
    column (what ``add_bbox`` writes; a reprojection recomputes it but can leave another
    declared covering in the old CRS). Each candidate must exist as a struct with all four
    sides and match a sample of geometries; otherwise callers fall back to ``ST_Intersects``
    alone, which is slower but correct. Before the sample, the footer statistics must show
    no NULL sides anywhere and, for a lon/lat geometry, every side within ±180/±90.
    """
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    geographic = _geometry_is_geographic(schema, geom_col)
    candidates = []
    declared = _declared_covering(schema, geom_col)
    if declared is not None:
        candidates.append(declared)
    candidates.append({side: ["bbox", side] for side in _BBOX_SIDES})
    for parts in candidates:
        column = parts["xmin"][0]
        fields = {p[1] for p in parts.values()}
        if any(p[0] != column for p in parts.values()) or not _struct_has_fields(
            schema, column, fields
        ):
            continue
        if not _bbox_footer_ok(path, column, {s: parts[s][1] for s in _BBOX_SIDES}, geographic):
            continue
        sides = {
            side: ".".join('"' + str(p).replace('"', '""') + '"' for p in parts[side])
            for side in _BBOX_SIDES
        }
        if _bbox_matches_geometry(path, geom_col, sides):
            return sides
    return None


def _bbox_prefilter(
    file_path: Path, geom_col: str, bounds: tuple[float, float, float, float]
) -> str:
    """A bbox-column overlap test to AND before ``ST_Intersects``, or "" when there's none.

    The bbox columns carry Parquet row-group statistics, so DuckDB skips every row group
    that cannot overlap ``bounds`` and only decodes geometry for nearby rows. Without it
    each chip's query decodes the whole file (8 s vs 0.12 s per chip on Japan's 30M fields).
    """
    path = Path(file_path)
    if not path.is_file():
        return ""
    sides = _cached_bbox_covering(path, geom_col)
    if sides is None:
        return ""
    minx, miny, maxx, maxy = bounds
    # Widened by the slack the check allowed; ST_Intersects still decides exactly.
    minx, miny = minx - _bbox_pad(minx), miny - _bbox_pad(miny)
    maxx, maxy = maxx + _bbox_pad(maxx), maxy + _bbox_pad(maxy)
    return (
        f"{sides['xmax']} >= {minx!r} AND {sides['xmin']} <= {maxx!r} AND "
        f"{sides['ymax']} >= {miny!r} AND {sides['ymin']} <= {maxy!r} AND "
    )


# Rows per row group in the sorted copies: few enough that a chip's bbox test skips all
# but a group or two (0.06 s instead of 4 s a chip on France's 7.7M lines).
_SORTED_ROW_GROUP = 30_000

# Folder in the masks output dir that holds a run's sorted copies.
_SORTED_DIR_PREFIX = ".sorted-inputs-"


def _spatially_sorted_copy(
    path: Path, geom_col: str, dest: Path, memory_limit_mb: int
) -> Path | None:
    """Write ``path`` to ``dest`` in Hilbert order of its bboxes, or None if it can't be.

    Earlier stages write rows in no spatial order, so every row group can span the
    whole dataset; the bbox prefilter then skips nothing and each chip's query decodes
    the file. The copy keeps the source's ``geo`` metadata (CRS, bbox covering). None when
    the file has no trusted bbox column, no rows or a non-finite extent, the copy fails, or
    its bbox column isn't trusted either: the caller then keeps the original.
    """
    sides = _cached_bbox_covering(path, geom_col)
    if sides is None:
        return None
    try:
        written = _write_sorted_copy(path, sides, dest, memory_limit_mb)
    except (duckdb.Error, OSError) as exc:
        logger.warning(f"Reading {path.name} unsorted: its sorted copy failed ({exc})")
        written = False
    if written and _cached_bbox_covering(dest, geom_col) is not None:
        return dest
    dest.unlink(missing_ok=True)
    return None


def _write_sorted_copy(path: Path, sides: dict[str, str], dest: Path, memory_limit_mb: int) -> bool:
    """The copy ``_spatially_sorted_copy`` describes; False when the extent isn't finite."""
    import pyarrow.parquet as pq

    geo = (pq.read_schema(path).metadata or {}).get(b"geo", b"").decode()
    kv = ", KV_METADATA {geo: '" + geo.replace("'", "''") + "'}" if geo else ""
    conn = duckdb.connect(":memory:")
    try:
        conn.execute(f"SET memory_limit = '{memory_limit_mb}MB'")
        conn.execute(f"SET temp_directory = '{sql_path(dest.parent)}'")
        ensure_spatial_loaded(conn)
        source = f"read_parquet('{sql_path(path)}')"
        extent = conn.execute(
            f"SELECT min({sides['xmin']}), min({sides['ymin']}), "
            f"max({sides['xmax']}), max({sides['ymax']}) FROM {source}"
        ).fetchone()
        if extent is None or not all(v is not None and math.isfinite(v) for v in extent):
            return False
        box = "{{'min_x': {!r}, 'min_y': {!r}, 'max_x': {!r}, 'max_y': {!r}}}::BOX_2D".format(
            *extent
        )
        conn.execute(f"""
            COPY (
                SELECT *
                FROM {source}
                ORDER BY ST_Hilbert(
                    ({sides["xmin"]} + {sides["xmax"]}) / 2,
                    ({sides["ymin"]} + {sides["ymax"]}) / 2,
                    {box}
                )
            ) TO '{sql_path(dest)}' (FORMAT PARQUET, ROW_GROUP_SIZE {_SORTED_ROW_GROUP}{kv})
        """)
    finally:
        conn.close()
    return True


def _with_sorted_inputs(
    work_items: list[_MaskTask], tmp_dir: Path, memory_limit_mb: int
) -> list[_MaskTask]:
    """The tasks, reading Hilbert-sorted copies of their fields and lines in ``tmp_dir``.

    Every task shares the same two files. The order of the lines doesn't matter (they
    are all burned with one value), and the order of the fields is rebuilt by
    ``instance_paint_order`` in every query, so the sort doesn't change any mask.
    """
    if not work_items:
        return work_items
    logger.info("Sorting fields and lines by location for the chip queries...")
    first = work_items[0]
    changes: dict = {}
    fields = _spatially_sorted_copy(
        Path(first.boundaries_path),
        first.boundaries_geom_col,
        tmp_dir / "fields.parquet",
        memory_limit_mb,
    )
    if fields is not None:
        changes.update(boundaries_path=str(fields))
    lines = _spatially_sorted_copy(
        Path(first.boundary_lines_path),
        first.boundary_lines_geom_col,
        tmp_dir / "lines.parquet",
        memory_limit_mb,
    )
    if lines is not None:
        changes["boundary_lines_path"] = str(lines)
    return [replace(task, **changes) for task in work_items] if changes else work_items


def _remove_stale_sorted_dirs(output_dir: Path) -> None:
    """Remove sorted copies a killed run left in ``output_dir``; a live process keeps its own.

    Each run's folder is named ``<prefix><pid>-...``, so one that a run still going
    in the same folder is using is skipped.
    """
    for folder in output_dir.glob(f"{_SORTED_DIR_PREFIX}*"):
        pid = folder.name[len(_SORTED_DIR_PREFIX) :].split("-", 1)[0]
        if pid.isdigit() and _process_alive(int(pid)):
            continue
        shutil.rmtree(folder, ignore_errors=True)


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _get_geometries_in_bounds(
    conn: duckdb.DuckDBPyConnection,
    file_path: Path,
    geom_col: str,
    bounds: tuple[float, float, float, float],
    id_col: str | None = None,
    crop_column: str | None = None,
) -> list[tuple]:
    """Get geometries from a parquet file that intersect the given bounds.

    With ``id_col`` or ``crop_column`` (the instance mask) rows come back in
    :func:`instance_paint_order`.
    """
    minx, miny, maxx, maxy = bounds

    # Build query
    if id_col:
        select_cols = f'"{id_col}" as id, ST_AsText("{geom_col}") as wkt'
    else:
        select_cols = f'ST_AsText("{geom_col}") as wkt'

    if crop_column is not None:
        crop_sql = crop_column.replace('"', '""')
        if id_col is None:
            select_cols = f"NULL AS id, {select_cols}"
        select_cols += f', CAST("{crop_sql}" AS VARCHAR) AS crop'

    query = f"""
        SELECT {select_cols}
        FROM '{sql_path(file_path)}'
        WHERE {_bbox_prefilter(file_path, geom_col, bounds)}ST_Intersects(
            "{geom_col}",
            ST_GeomFromText('POLYGON(({minx} {miny}, {maxx} {miny}, {maxx} {maxy}, {minx} {maxy}, {minx} {miny}))')
        )
    """

    # Fields burned with an id or crop (the instance mask) come back in the order they
    # are burned in, which depends on the fields alone, never on their row order.
    if id_col or crop_column is not None:
        query += f" ORDER BY {instance_paint_order(id_col, geom_col, crop_column)}"

    return conn.execute(query).fetchall()


def _rounded_area_sql(g: str) -> str:
    """SQL for a field's area to 9 significant digits, so float noise ties and ids decide.

    9 digits is the 1e-9 relative slack hidden_fields uses, far below any real parcel
    difference (1 m² in 10 km² is 1e-7), and it works in metres or degrees alike.
    An invalid field counts by the area of its repaired shape, as hidden_fields judges it.
    """
    area = (
        f"coalesce(CASE WHEN ST_IsValid({g}) THEN ST_Area({g}) "
        f"ELSE ST_Area(ST_MakeValid({g})) END, 0)"
    )
    return (
        f"CASE WHEN {area} > 0 THEN round({area}, 8 - CAST(floor(log10({area})) AS INTEGER)) "
        f"ELSE 0 END"
    )


def instance_paint_order(id_col: str | None, geom_col: str, crop_column: str | None) -> str:
    """The ORDER BY in which the instance mask burns fields, a function of the fields only.

    Rows are burned in this order and a later row paints over an earlier one, so it
    decides which of two stacked fields shows. Larger fields come first, so a small
    field inside a large one (or a sliver in a parcel) ends up on top and keeps its
    pixels. Areas are rounded (see ``_rounded_area_sql``), and ties (duplicates, equal
    areas) go by id, then geometry, then crop, so the higher id of a duplicate pair
    shows. The row order of the file never enters, so reordering the fields leaves the
    masks alone. ``api/hidden_fields.py`` ranks the fields by it too. Raise
    ``PAINT_ORDER`` when changing it, so reruns rebuild what the old order made.
    """
    g = f'"{geom_col}"'
    area = f"{_rounded_area_sql(g)} DESC"
    order = [area]
    if id_col:
        order.append(f'"{id_col}"')
    order.append(f"ST_AsText({g})")
    if crop_column is not None:
        order.append(f'CAST("{crop_column.replace(chr(34), chr(34) * 2)}" AS VARCHAR)')
    return ", ".join(order)


def _wkt_to_geometry(wkt: str):
    """Convert WKT to a shapely geometry."""
    from shapely import wkt as shapely_wkt

    return shapely_wkt.loads(wkt)


# Instance masks give each connected piece of a field its own value, and say in this tag
# whether the values are field ids or need the lookup. Masks from before carry no tag,
# so a rerun with skip_existing writes them again; so does a lookup that went missing.
INSTANCE_VALUES_TAG = "ftw_instance_values"
INSTANCE_IDS = "piece-id"
INSTANCE_WITH_LOOKUP = "piece-lookup"

# Instance masks are stored as uint32. The largest value, INSTANCE_UNKNOWN_VALUE (see
# api/label_extent.py), marks unknown pixels in a dataset with a label extent or
# presence-only labels, wherever the 2-class mask is unknown (3) and no field is, so a raw
# id has to be below it to be burned in directly; an id of exactly 4294967295 is
# renumbered like any other unusable one. 0 stays "not a field".


_PLAIN_INTEGER = re.compile(r"([0-9]+)(?:\.0+)?")


def _instance_value(raw: object) -> int | None:
    """Coerce a raw field id into a usable instance mask value.

    Harmonized field datasets sometimes store ids as VARCHAR that look like
    floats (e.g. Austria's ``'111205887.0'``), so a plain ``int(raw)`` raises.
    A string must be plain digits, optionally with a ``.0`` fraction: ``float()``
    would read ``'5_1'`` (a renumbered duplicate id) as 51, which another field's id
    could be. Returns None when the value isn't a whole number written plainly.
    """
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        match = _PLAIN_INTEGER.fullmatch(raw)
        return int(match.group(1)) if match else None
    if isinstance(raw, float):
        # A fractional or infinite id can't be a pixel value without changing it.
        return int(raw) if raw.is_integer() else None
    return None


def _connected_pieces(geometry, extent) -> list:
    """The groups of a field's parts that touch each other, within ``extent``.

    Parts are grouped by whether they intersect, so parts sharing an edge or a corner
    stay one piece and no geometry is altered. Parts outside the raster ``extent`` are
    left out, so they don't make a chip renumber for an instance it can't show.
    """
    parts = [p for p in shapely.get_parts(geometry) if not p.is_empty and p.intersects(extent)]
    if len(parts) <= 1:
        return parts
    group = list(range(len(parts)))

    def root(k: int) -> int:
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k

    try:
        pairs = shapely.STRtree(parts).query(parts, predicate="intersects").T
    except shapely.errors.GEOSException:
        # A predicate GEOS can't evaluate on broken input: keep the field whole.
        pairs = [(0, k) for k in range(1, len(parts))]
    for a, b in pairs:
        group[root(int(b))] = root(int(a))
    members: dict[int, list] = {}
    for k, part in enumerate(parts):
        members.setdefault(root(k), []).append(part)
    return [ms[0] if len(ms) == 1 else shapely.GeometryCollection(ms) for ms in members.values()]


def _instance_shapes(
    boundaries: list[tuple], geometries: list, crop_column: str | None, extent
) -> tuple[list[tuple], list[dict] | None, bool]:
    """The (shape, value) pairs to burn into an instance mask, its lookup rows, and
    whether the values were renumbered.

    Each field's id is its value, so the mask joins back to the fields file. When a
    chip's ids cannot stand for one instance each (a repeated id, a field in parts
    that don't touch, or an id that isn't a usable uint32), every connected piece is
    numbered from 1 in paint order instead, and the lookup rows give each value's field
    id. Lookup rows are also returned whenever ``crop_column`` is set; otherwise None.
    ``extent`` is the raster's footprint, in the raster CRS the geometries are already in.
    """
    pieces = [_connected_pieces(geometry, extent) for geometry in geometries]
    shown = [(row, parts) for row, parts in zip(boundaries, pieces, strict=True) if parts]
    ids = [_instance_value(row[0]) for row, _ in shown]
    usable = all(v is not None and 0 < v < INSTANCE_UNKNOWN_VALUE for v in ids)
    renumber = not usable or len(set(ids)) != len(ids) or any(len(p) > 1 for _, p in shown)
    burned: list[tuple] = []  # (shape, value, boundary row)
    for (row, parts), field_value in zip(shown, ids, strict=True):
        for part in parts:
            burned.append((part, len(burned) + 1 if renumber else field_value, row))
    shapes = [(part, value) for part, value, _ in burned]
    if not renumber and crop_column is None:
        return shapes, None, False
    lookup = [
        {
            "instance_value": value,
            "field_id": str(row[0]) if row[0] is not None else None,
            **({"crop_value": row[2]} if crop_column is not None else {}),
        }
        for _, value, row in burned
    ]
    return shapes, lookup, renumber


def _compact_instances(mask: np.ndarray, lookup: list[dict]) -> np.ndarray:
    """Renumber a 1..n mask's visible values to 1..k, in order, and its lookup to match."""
    values = np.unique(mask[mask > 0])
    remap = {int(old): new for new, old in enumerate(values, start=1)}
    table = np.zeros(int(values.max()) + 1 if values.size else 1, dtype=mask.dtype)
    table[values] = np.arange(1, values.size + 1, dtype=mask.dtype)
    for row in lookup:
        row["instance_value"] = remap.get(row["instance_value"], row["instance_value"])
    return table[mask]


# Mask types derived from an already-rasterized semantic mask rather than burned
# in from vectors. See api/decode.py.
_DERIVED_MASK_TYPES = frozenset({MaskType.DECODE_BOUNDARY, MaskType.DECODE_DISTANCE})


def _source_mask_type(mask_type: MaskType) -> MaskType:
    """Return the mask type that must be rasterized to produce ``mask_type``."""
    if mask_type in _DERIVED_MASK_TYPES:
        return MaskType.SEMANTIC_2_CLASS
    return mask_type


def _group_by_source(mask_types: list[MaskType]) -> dict[MaskType, list[MaskType]]:
    """Bucket mask types by the single rasterization they can share.

    The DECODE layers are post-processed from the 2-class mask, so requesting
    them alongside it needs one burn rather than three. Every other type needs
    its own burn (``instance`` is uint32 and keyed by field id, ``semantic_3_class``
    keeps boundary lines as their own class), so it lands in a group of one.

    Output order follows ``mask_types`` so callers report groups predictably.
    """
    groups: dict[MaskType, list[MaskType]] = {}
    for mask_type in mask_types:
        groups.setdefault(_source_mask_type(mask_type), []).append(mask_type)
    return groups


class _PartialCellFailure(Exception):
    """A cell failed after part of its group was already written.

    ``results`` are the outputs that reached disk before the failure. Reporting
    them keeps a file that exists from being counted as skipped for its type.
    """

    def __init__(self, results: list[tuple[MaskType, MaskResult]], message: str) -> None:
        super().__init__(message)
        self.results = list(results)


@dataclass(frozen=True)
class _MaskTask:
    """One grid cell's worth of work: burn ``source_type`` once, write ``outputs``.

    Module-level and plain-data so ``ProcessPoolExecutor`` can pickle it. Frozen,
    with ``outputs`` a tuple, so it stays hashable: the pool-restart path in
    ``_run_work_items`` tracks finished tasks in a set.
    """

    grid_id: str
    bounds: tuple[float, float, float, float]
    crs_wkt: str
    boundaries_path: str
    boundary_lines_path: str
    boundaries_geom_col: str
    boundary_lines_geom_col: str
    source_type: MaskType
    outputs: tuple[tuple[MaskType, str], ...]
    resolution: float
    id_col: str | None
    background_class_value: int
    memory_limit_mb: int
    crop_column: str | None = None
    # Rasterize on a grid in the cell's UTM zone (see utm_crs_for_cell) instead of
    # the chips file's CRS: square pixels, and the native grid of the imagery.
    utm: bool = True
    # The cell polygon (UTM mode), so the grid covers the chip itself rather than
    # its lon/lat bounding box.
    cell_wkt: str | None = None
    # Where the labels are complete; the semantic masks mark unlabelled pixels
    # outside it as unknown. The path, not the geometry: each worker queries the
    # chip's own piece of it.
    label_extent: LabelExtent | None = None
    # Boundary lines buffered to this width in metres (UTM grids); None burns them
    # one pixel wide, whatever the resolution.
    boundary_width: float | None = None
    # HIDDEN_FIELDS_TAG and NARROW_FIELDS_TAG for the fields file, written on every output,
    # as (tag, value) pairs so the task stays hashable.
    fields_tags: tuple[tuple[str, str], ...] = ()


def _grid_raster_geometry(
    bounds: tuple[float, float, float, float],
    crs: CRS,
    resolution: float,
) -> tuple[Affine, int, int]:
    """Compute the raster transform and pixel dimensions for a grid cell."""
    minx, miny, maxx, maxy = bounds

    # Adjust resolution for geographic CRS (lat/long)
    # 10 meters is approximately 0.0001 degrees at the equator
    actual_resolution = resolution
    if crs.is_geographic:
        # Convert meters to approximate degrees (1 degree ~ 111,000 meters at equator)
        actual_resolution = resolution / 111000.0

    # Calculate dimensions based on resolution
    width = int((maxx - minx) / actual_resolution)
    height = int((maxy - miny) / actual_resolution)

    # Ensure minimum dimensions
    if width < 1 or height < 1:
        raise ValueError(
            f"Grid cell too small for resolution {resolution}m: calculated {width}x{height} pixels"
        )

    return from_bounds(minx, miny, maxx, maxy, width, height), width, height


def _rasterize_mask(
    conn: duckdb.DuckDBPyConnection,
    boundaries_path: Path,
    boundary_lines_path: Path,
    boundaries_geom_col: str,
    boundary_lines_geom_col: str,
    bounds: tuple[float, float, float, float],
    transform: Affine,
    width: int,
    height: int,
    mask_type: MaskType,
    id_col: str | None,
    background_class_value: int,
    crop_column: str | None = None,
    instance_labels: list[dict] | None = None,
    to_raster_crs: Callable | None = None,
    label_extent: LabelExtent | None = None,
    boundary_width: float | None = None,
    line_bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Burn field polygons and boundary lines into a label array.

    Lines are burned into every pixel they touch (``all_touched``, one to two pixels wide) unless ``boundary_width`` gives
    their width in the raster CRS's units; ``line_bounds`` then widens their query so a
    line just outside the raster still reaches into it.

    ``to_raster_crs`` (see ``chip_grid.reprojector``) reprojects the geometries from the
    source files' CRS into the raster's, for masks on a grid in another CRS.

    With a ``label_extent``, the semantic masks start as unknown outside it, before
    fields and lines are burned over it. The instance mask takes ``INSTANCE_UNKNOWN_VALUE``
    wherever the 2-class mask is unknown (outside the extent, or every unlabelled pixel
    of a presence-only ``background_class_value`` of 3) and no field is.
    """
    original_background = background_class_value
    unknown_source = mask_type == MaskType.INSTANCE and _has_unknown(
        label_extent, background_class_value
    )

    def shapes_of(wkts: list[str]) -> list:
        geometries = [_wkt_to_geometry(wkt) for wkt in wkts]
        if to_raster_crs is None:
            return geometries
        return list(shapely.transform(np.array(geometries, dtype=object), to_raster_crs))

    # Instance ids are always positive, so 0 is the only background that cannot
    # collide with one; presence-only is carried by the ftw:presence_only property.
    if mask_type == MaskType.INSTANCE:
        background_class_value = 0

    mask = _blank_mask(
        (height, width),
        mask_type,
        background_class_value,
        label_extent,
        bounds=bounds,
        transform=transform,
        to_raster_crs=to_raster_crs,
    )

    # Only an instance mask with an id or crop needs more than the shapes.
    numbered = mask_type == MaskType.INSTANCE and (id_col or crop_column is not None)
    if numbered:
        rows = _get_geometries_in_bounds(
            conn,
            boundaries_path,
            boundaries_geom_col,
            bounds,
            id_col=id_col,
            crop_column=crop_column,
        )
        geometries = shapes_of([row[1] for row in rows])
    else:
        rows = None
        found = _get_geometries_in_bounds(conn, boundaries_path, boundaries_geom_col, bounds)
        geometries = shapes_of([wkt for (wkt,) in found])
    boundary_lines = _get_geometries_in_bounds(
        conn, boundary_lines_path, boundary_lines_geom_col, line_bounds or bounds
    )
    mask = _burn_labels(
        mask,
        mask_type,
        geometries,
        shapes_of([wkt for (wkt,) in boundary_lines]),
        transform,
        rows=rows,
        crop_column=crop_column,
        instance_labels=instance_labels,
        boundary_width=boundary_width,
    )
    if unknown_source:
        semantic = _rasterize_mask(
            conn,
            boundaries_path,
            boundary_lines_path,
            boundaries_geom_col,
            boundary_lines_geom_col,
            bounds,
            transform,
            width,
            height,
            MaskType.SEMANTIC_2_CLASS,
            id_col,
            original_background,
            to_raster_crs=to_raster_crs,
            label_extent=label_extent,
            boundary_width=boundary_width,
            line_bounds=line_bounds,
        )
        mask[(semantic == OUTSIDE_EXTENT_VALUE) & (mask == 0)] = INSTANCE_UNKNOWN_VALUE
    return mask


def _burn_labels(
    mask: np.ndarray,
    mask_type: MaskType,
    geometries: list,
    lines: list,
    transform: Affine,
    *,
    rows: list[tuple] | None = None,
    crop_column: str | None = None,
    instance_labels: list[dict] | None = None,
    boundary_width: float | None = None,
) -> np.ndarray:
    """Burn fields, then boundary lines, over a blank ``mask``, in its CRS.

    ``rows`` are the fields' (id, geometry, crop) in paint order and number an instance
    mask; without them every field is 1. ``instance_labels`` is filled with the lookup of
    the instances that show. Returns the mask, a new array when it was renumbered.
    """
    renumbered = False
    if rows:
        extent = shapely.box(*array_bounds(*mask.shape, transform))
        shapes, lookup, renumbered = _instance_shapes(rows, geometries, crop_column, extent)
        if instance_labels is not None and lookup is not None:
            instance_labels.extend(lookup)
    else:
        shapes = [(geometry, 1) for geometry in geometries]
    if shapes:
        features.rasterize(shapes, out=mask, transform=transform, all_touched=False)

    if lines:
        # 3-class keeps the lines as their own class; every other type burns them
        # as background (0), which is what separates two adjacent fields. The lines
        # come from the labels, so they are known even in presence-only masks, where
        # only unlabelled pixels take the unknown value.
        line_value = 2 if mask_type == MaskType.SEMANTIC_3_CLASS else 0
        if boundary_width is not None:
            lines = [line for line in lines if not line.is_empty]
            lines = list(shapely.buffer(np.array(lines, dtype=object), boundary_width / 2))
        features.rasterize(
            [(line, line_value) for line in lines],
            out=mask,
            transform=transform,
            all_touched=boundary_width is None,
        )

    if instance_labels is not None:
        visible = set(np.unique(mask)) - {0}
        instance_labels[:] = [r for r in instance_labels if r["instance_value"] in visible]
        if renumbered:
            mask = _compact_instances(mask, instance_labels)
    return mask


def _blank_mask(
    shape: tuple[int, int],
    mask_type: MaskType,
    background_class_value: int,
    label_extent: LabelExtent | None,
    *,
    bounds: tuple[float, float, float, float],
    transform: Affine,
    to_raster_crs: Callable | None,
) -> np.ndarray:
    """The label array before any field is burned: background, and unknown outside the extent.

    Instance masks are uint32 ids on 0; their unknown pixels are set after burning.
    """
    if mask_type == MaskType.INSTANCE:
        return np.zeros(shape, dtype=np.uint32)
    mask = np.full(shape, background_class_value, dtype=np.uint8)
    if label_extent is not None:
        _burn_label_extent(mask, label_extent, bounds, transform, to_raster_crs)
    return mask


def _burn_label_extent(
    mask: np.ndarray,
    label_extent: LabelExtent,
    bounds: tuple[float, float, float, float],
    transform: Affine,
    to_raster_crs: Callable | None,
) -> None:
    """Set every pixel whose centre lies outside the label extent to unknown, in place.

    ``all_touched=False``: a pixel is inside only if its centre is, so a pixel the
    extent edge merely clips is unknown rather than claimed as background. The pieces
    come clipped and densified (``label_extent.extent_pieces``), so a long straight
    lon/lat edge keeps its place when reprojected onto the chip's UTM grid.
    """
    pieces = extent_pieces(label_extent, bounds)
    inside = np.zeros(mask.shape, dtype=np.uint8)
    if pieces:
        if to_raster_crs is not None:
            pieces = list(shapely.transform(np.array(pieces, dtype=object), to_raster_crs))
        features.rasterize(
            [(piece, 1) for piece in pieces], out=inside, transform=transform, all_touched=False
        )
    mask[inside == 0] = OUTSIDE_EXTENT_VALUE


# GDAL metadata tag on the semantic masks of a label-extent build, holding the extent
# file's sha256, so a skip_existing rerun can tell which extent (if any) a mask was
# burned with. Absent on every other mask, which keeps default builds unchanged.
LABEL_EXTENT_TAG = "FTW_LABEL_EXTENT"
# Set on masks whose boundary lines were buffered to a width in metres.
BOUNDARY_WIDTH_TAG = "FTW_BOUNDARY_WIDTH_M"
# Version of ``instance_paint_order``; raise it whenever that order changes. Instance masks
# and filtered fields files record it, so a rerun never mixes outputs of two orders. None
# recorded means the order before versions: file order, or by id with a crop column.
PAINT_ORDER = 2
PAINT_ORDER_TAG = "FTW_PAINT_ORDER"
# On masks burned from fields without their hidden fields: the share, crop column and
# paint order they were dropped with (see api/hidden_fields.py), so a change rebuilds them.
HIDDEN_FIELDS_TAG = "FTW_HIDDEN_FIELDS"
# The fields file's Parquet metadata key api/hidden_fields.py records the drop under.
HIDDEN_FIELDS_METADATA_KEY = "ftw:hidden_fields"
# On masks burned from fields without the ones narrower than min_field_width: the
# width in metres (see api/field_width.py), so a changed width rebuilds them.
NARROW_FIELDS_TAG = "FTW_MIN_FIELD_WIDTH_M"
# The fields file's Parquet metadata key api/field_width.py records the drop under.
NARROW_FIELDS_METADATA_KEY = "ftw:narrow_fields"
# On every mask: digests of the fields and boundary lines it was burned from and the value
# of its unlabelled pixels, so a rerun rebuilds it when the source, the class filter or
# presence_only changed.
FIELDS_TAG = "FTW_FIELDS"
# On masks api/mask_redraw.py drew from the chip's own outlines: the filter, as JSON. A
# rerun with skip_existing never keeps one.
REDRAWN_TAG = "FTW_REDRAWN"


def hidden_fields_tag(fields_file: str | Path) -> str | None:
    """The ``HIDDEN_FIELDS_TAG`` value for masks burned from ``fields_file``, or None."""
    import pyarrow.parquet as pq

    raw = (pq.read_schema(fields_file).metadata or {}).get(HIDDEN_FIELDS_METADATA_KEY.encode())
    if raw is None:
        return None
    record = json.loads(raw)
    return json.dumps(
        {key: record.get(key) for key in ("share", "crop_column", "paint_order")},
        sort_keys=True,
    )


def fields_tags(fields_file: str | Path) -> dict[str, str]:
    """The tags recording how the masks' fields were filtered, for masks burned from them.

    ``HIDDEN_FIELDS_TAG`` when hidden fields were dropped, ``NARROW_FIELDS_TAG`` when
    narrow ones were; empty for fields neither drop wrote.
    """
    import pyarrow.parquet as pq

    tags = {}
    hidden = hidden_fields_tag(fields_file)
    if hidden is not None:
        tags[HIDDEN_FIELDS_TAG] = hidden
    raw = (pq.read_schema(fields_file).metadata or {}).get(NARROW_FIELDS_METADATA_KEY.encode())
    if raw is not None:
        tags[NARROW_FIELDS_TAG] = f"{float(json.loads(raw)['min_width']):g}"
    return tags


def _file_digest(
    conn: duckdb.DuckDBPyConnection, path: Path, geom_col: str, columns: Iterable[str] = ()
) -> str:
    """A digest of every row's geometry and ``columns``, whatever the order of the rows.

    Overlapping fields are burned by area and id, never by row.
    """
    values = [f'md5(ST_AsWKB("{geom_col}"))', *(f"coalesce(\"{c}\"::VARCHAR, '')" for c in columns)]
    parts = ", ".join(values)
    rows, digest = conn.execute(
        f"""
        SELECT count(*), coalesce(bit_xor(md5_number(concat_ws('|', {parts}))), 0)
        FROM read_parquet('{sql_path(path)}')
        """
    ).fetchone()
    return f"{rows}:{digest:032x}"


def _fields_tag(
    conn: duckdb.DuckDBPyConnection,
    fields: tuple[Path, str],
    lines: tuple[Path, str],
    crop_column: str | None,
    background_class_value: int,
) -> str:
    """The ``FIELDS_TAG`` value; ``fields`` and ``lines`` are a path and geometry column."""
    columns = [c for c in (_instance_id_column(conn, fields[0]), crop_column) if c]
    return "/".join(
        [
            _file_digest(conn, *fields, columns),
            _file_digest(conn, *lines),
            str(background_class_value),
        ]
    )


def _width_tag(boundary_width: float | None) -> str | None:
    return None if boundary_width is None else f"{boundary_width:g}"


# On the instance and DECODE layers of a dataset with unknown pixels (label extent or
# presence-only): the value that marks them, so a rerun with skip_existing rebuilds
# layers written before they had one.
UNKNOWN_VALUE_TAG = "FTW_UNKNOWN_VALUE"


def _has_unknown(label_extent: LabelExtent | None, background_class_value: int) -> bool:
    """Whether the dataset's 2-class mask has unknown pixels (label extent or presence-only)."""
    return label_extent is not None or background_class_value == OUTSIDE_EXTENT_VALUE


def _unknown_value(mask_type: MaskType) -> float | None:
    """The value ``mask_type`` marks unknown pixels with, or None for the semantic masks."""
    return {
        MaskType.INSTANCE: INSTANCE_UNKNOWN_VALUE,
        MaskType.DECODE_BOUNDARY: decode.BOUNDARY_UNKNOWN_VALUE,
        MaskType.DECODE_DISTANCE: float("nan"),
    }.get(mask_type)


def _paint_order_tag(mask_type: MaskType) -> str | None:
    """The ``PAINT_ORDER_TAG`` value; only the instance mask shows which field is on top."""
    return str(PAINT_ORDER) if mask_type == MaskType.INSTANCE else None


def _unknown_tag(mask_type: MaskType, has_unknown: bool) -> str | None:
    """The ``UNKNOWN_VALUE_TAG`` value a ``mask_type`` raster carries, or None for none."""
    value = _unknown_value(mask_type)
    if not has_unknown or value is None:
        return None
    return "nan" if value != value else str(int(value))


def _extent_tag(label_extent: LabelExtent | None) -> str | None:
    """The ``LABEL_EXTENT_TAG`` value a mask raster carries, or None for none.

    Every mask type of an extent build carries it: the semantic masks are burned with it,
    the instance and DECODE layers take their unknown pixels from it.
    """
    if label_extent is None:
        return None
    return label_extent.fingerprint


def _output_layer(
    mask_type: MaskType,
    source: np.ndarray,
    label_extent: LabelExtent | None,
    background_class_value: int = 0,
) -> tuple[np.ndarray, dict[str, str]]:
    """The array to write for ``mask_type`` from the burned ``source``, and its raster tags."""
    if mask_type in _DERIVED_MASK_TYPES:
        # Both derivations copy before mutating, so `source` stays reusable.
        array, tags = _derive_decode_layer(mask_type, source)
    else:
        array, tags = source, {}
    extent_tag = _extent_tag(label_extent)
    if extent_tag is not None:
        tags[LABEL_EXTENT_TAG] = extent_tag
    unknown_tag = _unknown_tag(mask_type, _has_unknown(label_extent, background_class_value))
    if unknown_tag is not None:
        tags[UNKNOWN_VALUE_TAG] = unknown_tag
    paint_order_tag = _paint_order_tag(mask_type)
    if paint_order_tag is not None:
        tags[PAINT_ORDER_TAG] = paint_order_tag
    return array, tags


def _derive_decode_layer(
    mask_type: MaskType,
    source: np.ndarray,
) -> tuple[np.ndarray, dict[str, str]]:
    """
    Derive a DECODE layer from a rasterized 2-class mask.

    Returns:
        Tuple of (array to write, extra raster tags)
    """
    if mask_type == MaskType.DECODE_BOUNDARY:
        return decode.boundary_from_mask(source), {}

    distance, max_distance_px = decode.distance_from_mask(source)
    # Record the divisor used to normalize into [0, 1] so consumers that need
    # absolute distances can undo the per-chip scaling.
    return distance, {"decode_distance_max_px": f"{max_distance_px:.6f}"}


def _write_mask_raster(
    mask: np.ndarray,
    output_path: Path,
    crs: CRS,
    transform: Affine,
    tags: dict[str, str] | None = None,
    nodata: float | None = None,
    stats_exclude: int | None = None,
) -> None:
    """Write a label array to disk as a Cloud Optimized GeoTIFF with embedded band statistics.

    All layers use plain deflate. The floating-point predictor is tempting for
    the float32 DECODE distance map but measures about twice as large on real
    chips: a distance transform is mostly exact zeros and holds only a few
    dozen distinct values, so deflate is already compressing long byte runs
    that the predictor would shuffle apart.

    ``nodata``, when given, is declared on the band and excluded from the
    statistics, so the embedded minimum/maximum describe the labelled pixels only.
    ``stats_exclude`` leaves one more value out of the statistics (the instance mask's
    unknown). The class-valued masks pass no nodata -- their background is a class.
    """
    height, width = mask.shape
    stats = compute_band_stats(mask, nodata=nodata, exclude=stats_exclude)

    # Build the file somewhere else and rename it into place. The destination is
    # created the moment it is opened for writing, so a worker killed mid-write
    # (an OOM kill is the failure this module exists to survive) would otherwise
    # leave a non-empty but truncated file that a later skip_existing rerun
    # counts as finished. A rename within the directory is atomic, so the
    # destination only ever exists complete.
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")

    try:
        # The COG driver builds overviews for anything larger than one block (an
        # 800 px chip is four), and its default resampling averages: class values
        # blend into other classes and instance ids into ids no field has. Nearest
        # keeps every overview pixel a value of the full-resolution mask, which
        # matters because reduced-size reads such as the overlays use the overview.
        with rasterio.open(
            tmp_path,
            "w",
            driver="COG",
            height=height,
            width=width,
            count=1,
            dtype=mask.dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            compress="deflate",
            blocksize=512,
            overview_resampling="nearest",
        ) as dst:
            dst.write(mask, 1)
            if tags:
                dst.update_tags(**tags)
            embed_band_stats(dst, 1, stats)
        tmp_path.replace(output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _nodata(mask_type: MaskType, has_unknown: bool) -> float | None:
    """The nodata a ``mask_type`` raster declares.

    0 for instance masks (not a field), NaN for the DECODE distance of a dataset with
    unknown pixels, none for the class-valued masks.
    """
    if mask_type == MaskType.INSTANCE:
        return 0
    if mask_type == MaskType.DECODE_DISTANCE and has_unknown:
        return float("nan")
    return None


def instance_labels_path(mask_path: Path) -> Path:
    """Crop lookup co-located with its instance raster."""
    return mask_path.with_name(f"{mask_path.stem}_labels.json")


def _write_instance_labels(
    mask_path: Path, crop_column: str | None, background: int, rows: list
) -> None:
    path = instance_labels_path(mask_path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(
            json.dumps(
                {
                    "crop_column": crop_column,
                    "background_value": background,
                    "instances": rows,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _instance_reusable(mask_path: Path, crop_column: str | None) -> bool:
    """Whether an instance mask on disk, and the lookup its tag says it has, can be kept."""
    try:
        with rasterio.open(mask_path) as src:
            kind = src.tags().get(INSTANCE_VALUES_TAG)
    except rasterio.errors.RasterioIOError:
        return False
    path = instance_labels_path(mask_path)
    if kind == INSTANCE_IDS:
        return crop_column is None and not path.exists()
    if kind != INSTANCE_WITH_LOOKUP:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["crop_column"] == crop_column and isinstance(data["instances"], list)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _write_layer(
    mask_type: MaskType,
    output_path: Path,
    source: np.ndarray,
    crs: CRS,
    transform: Affine,
    *,
    label_extent: LabelExtent | None,
    background_class_value: int,
    boundary_width: float | None,
    extra_tags: dict[str, str] | None,
    crop_column: str | None,
    instance_labels: list[dict],
) -> None:
    """Write ``mask_type`` from the burned ``source``, with its tags and instance lookup."""
    mask, tags = _output_layer(mask_type, source, label_extent, background_class_value)
    has_unknown = _has_unknown(label_extent, background_class_value)
    if boundary_width is not None:
        tags = {**tags, BOUNDARY_WIDTH_TAG: _width_tag(boundary_width)}
    if extra_tags:
        tags = {**tags, **extra_tags}

    # Instance ids are arbitrary and often global, so a viewer needs the chip's own
    # id range to stretch over: keeping the background out of the embedded statistics
    # makes the render's rescale start at the smallest field id.
    write_lookup = crop_column is not None or bool(instance_labels)
    if mask_type == MaskType.INSTANCE:
        # Missing lookups trigger regeneration on resume; stale ones must not survive.
        instance_labels_path(output_path).unlink(missing_ok=True)
        kind = INSTANCE_WITH_LOOKUP if write_lookup else INSTANCE_IDS
        tags = {**tags, INSTANCE_VALUES_TAG: kind}
    _write_mask_raster(
        mask,
        output_path,
        crs,
        transform,
        tags=tags,
        nodata=_nodata(mask_type, has_unknown),
        stats_exclude=INSTANCE_UNKNOWN_VALUE
        if mask_type == MaskType.INSTANCE and has_unknown
        else None,
    )
    if mask_type == MaskType.INSTANCE and write_lookup:
        # Instance masks always use 0 as background, whatever the semantic masks use.
        _write_instance_labels(output_path, crop_column, 0, instance_labels)


def _create_masks_for_cell(
    conn: duckdb.DuckDBPyConnection,
    grid_id: str,
    bounds: tuple[float, float, float, float],
    crs: CRS,
    boundaries_path: Path,
    boundary_lines_path: Path,
    boundaries_geom_col: str,
    boundary_lines_geom_col: str,
    source_type: MaskType,
    outputs: list[tuple[MaskType, Path]],
    resolution: float = 10.0,
    id_col: str | None = None,
    background_class_value: int = 0,
    crop_column: str | None = None,
    utm: bool = True,
    cell_wkt: str | None = None,
    label_extent: LabelExtent | None = None,
    boundary_width: float | None = None,
    filter_tags: dict[str, str] | None = None,
) -> list[tuple[MaskType, MaskResult]]:
    """Rasterize ``source_type`` once for a grid cell and write every output from it.

    The DECODE layers are post-processed from the 2-class mask rather than
    rasterized directly, so a request for the 2-class mask plus either DECODE
    layer shares a single burn. Rasterizing per output instead would repeat the
    boundary queries, which dominate the cost of a chip.
    """
    raster_crs, transform, width, height = _cell_grid(
        grid_id, bounds, cell_wkt, crs=crs, resolution=resolution, utm=utm
    )
    to_raster_crs = reprojector(crs, raster_crs) if raster_crs != crs else None
    query_bounds = bounds
    if to_raster_crs is not None:
        # The grid snaps outward past the cell; query everything under its pixels.
        extent = array_bounds(height, width, transform)
        query_bounds = transform_bounds(raster_crs, crs, *extent, densify_pts=21)
    line_bounds = None
    if boundary_width is not None:
        pad = boundary_width / 2
        left, bottom, right, top = array_bounds(height, width, transform)
        padded = (left - pad, bottom - pad, right + pad, top + pad)
        line_bounds = (
            transform_bounds(raster_crs, crs, *padded, densify_pts=21)
            if to_raster_crs is not None
            else padded
        )
    instance_labels: list[dict] = []

    source = _rasterize_mask(
        conn=conn,
        boundaries_path=boundaries_path,
        boundary_lines_path=boundary_lines_path,
        boundaries_geom_col=boundaries_geom_col,
        boundary_lines_geom_col=boundary_lines_geom_col,
        bounds=query_bounds,
        transform=transform,
        width=width,
        height=height,
        mask_type=source_type,
        id_col=id_col,
        background_class_value=background_class_value,
        crop_column=crop_column,
        instance_labels=instance_labels if source_type == MaskType.INSTANCE else None,
        to_raster_crs=to_raster_crs,
        label_extent=label_extent,
        boundary_width=boundary_width,
        line_bounds=line_bounds,
    )

    results: list[tuple[MaskType, MaskResult]] = []
    for mask_type, output_path in outputs:
        try:
            _write_layer(
                mask_type,
                output_path,
                source,
                raster_crs,
                transform,
                label_extent=label_extent,
                background_class_value=background_class_value,
                boundary_width=boundary_width,
                extra_tags=filter_tags,
                crop_column=crop_column,
                instance_labels=instance_labels,
            )
        except Exception as e:
            # The earlier outputs are on disk; hand them back with the error.
            raise _PartialCellFailure(results, f"{mask_type.value}: {e}") from e

        results.append(
            (
                mask_type,
                MaskResult(
                    grid_id=grid_id,
                    output_path=output_path,
                    width=width,
                    height=height,
                ),
            )
        )

    return results


# Number of times to attempt a cell's group before giving up on it.
_MASK_CREATE_ATTEMPTS = 2


def _create_masks_with_retry(
    task: _MaskTask,
    crs: CRS,
) -> tuple[list[tuple[MaskType, MaskResult]], tuple[str, str] | None]:
    """Run one cell's group, retrying once with a fresh DuckDB connection on failure.

    A worker's DuckDB connection can be left unusable after a query error, so a
    bare retry with a brand-new connection clears transient failures without
    resubmitting the whole grid cell to the pool. A retry redoes the burn *and*
    every write, which is safe because the outputs are rewritten in place, so
    only the final attempt's results are reported.
    """
    outputs = [(mask_type, Path(path)) for mask_type, path in task.outputs]
    last_exc: Exception | None = None
    written: list[tuple[MaskType, MaskResult]] = []

    for _attempt in range(_MASK_CREATE_ATTEMPTS):
        conn = duckdb.connect(":memory:")
        # Each worker process defaults to its own 80%-of-RAM DuckDB budget and as
        # many threads as there are CPUs; with several worker processes running
        # at once that oversubscribes the machine and can OOM-kill a worker,
        # which breaks the whole ProcessPoolExecutor (see _run_work_items).
        conn.execute("SET threads = 1")
        conn.execute(f"SET memory_limit = '{task.memory_limit_mb}MB'")
        ensure_spatial_loaded(conn)
        try:
            results = _create_masks_for_cell(
                conn=conn,
                grid_id=task.grid_id,
                bounds=task.bounds,
                crs=crs,
                boundaries_path=Path(task.boundaries_path),
                boundary_lines_path=Path(task.boundary_lines_path),
                boundaries_geom_col=task.boundaries_geom_col,
                boundary_lines_geom_col=task.boundary_lines_geom_col,
                source_type=task.source_type,
                outputs=outputs,
                resolution=task.resolution,
                id_col=task.id_col,
                background_class_value=task.background_class_value,
                crop_column=task.crop_column,
                utm=task.utm,
                cell_wkt=task.cell_wkt,
                label_extent=task.label_extent,
                boundary_width=task.boundary_width,
                filter_tags=dict(task.fields_tags),
            )
            return (results, None)
        except _PartialCellFailure as exc:
            last_exc = exc
            written = exc.results
        except Exception as exc:
            last_exc = exc
            written = []
        finally:
            conn.close()

    reason = f"{type(last_exc).__name__}: {last_exc}"
    return (written, (task.grid_id, reason))


def _process_single_grid_cell(
    task: _MaskTask,
) -> tuple[list[tuple[MaskType, MaskResult]], tuple[str, str] | None]:
    """
    Worker function to process a single grid cell.

    This function is designed to be called from a ProcessPoolExecutor.
    It creates its own DuckDB connection since connections can't be shared across processes.

    Args:
        task: The cell's bounds, source mask type and every output to write from it.

    Returns:
        Tuple of ((mask_type, MaskResult) pairs, error tuple or None). A failed
        rasterization loses the whole group, since every output comes from that one
        burn; a failed write only loses the outputs not yet written, so the pairs
        already produced are returned alongside the error.
    """
    # Suppress stdout/stderr from GDAL/rasterio progress output at OS level
    # (GDAL writes to C file descriptors, not Python's sys.stdout/stderr)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)

    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)

        crs = CRS.from_wkt(task.crs_wkt)

        return _create_masks_with_retry(task, crs)
    finally:
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)
        os.close(devnull_fd)


# Cap so a many-core box doesn't spin up so many DuckDB workers that they
# oversubscribe memory (each defaults to 80% of RAM before we constrain it).
_DEFAULT_WORKER_CAP = 8

# Fallback per-worker DuckDB memory budget when total RAM can't be determined.
_FALLBACK_MEMORY_LIMIT_MB = 2048

# Only this fraction of total RAM is budgeted across all workers, leaving
# headroom for the main process, GDAL, and OS caches.
_WORKER_MEMORY_FRACTION = 0.6

# Never hand a worker less than this, even on a very constrained or
# heavily-parallel machine.
_MIN_WORKER_MEMORY_MB = 512

# How many times to recreate a broken ProcessPoolExecutor before giving up on
# the cells that were still pending.
_MAX_POOL_RESTARTS = 3


def _default_num_workers() -> int:
    """Default worker count when the caller doesn't pick one.

    Bounded well below the full CPU count: DuckDB's default settings make
    each worker greedy for both memory and threads, so using every core
    oversubscribes the machine on a real (non-toy) run and can OOM-kill a
    worker, breaking the whole pool.
    """
    return max(1, min(os.cpu_count() or 1, _DEFAULT_WORKER_CAP))


def _total_ram_bytes() -> int | None:
    """Total physical RAM in bytes, or None if it can't be determined."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _worker_memory_limit_mb(total_ram_bytes: int, workers: int) -> int:
    """DuckDB per-worker memory cap, in MB, so N processes don't oversubscribe RAM."""
    return max(
        _MIN_WORKER_MEMORY_MB,
        int(_WORKER_MEMORY_FRACTION * total_ram_bytes / workers / 2**20),
    )


def _run_work_items(
    work_items: list[_MaskTask],
    num_workers: int | None,
    total_tasks: int,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[
    list[tuple[MaskType, MaskResult]],
    list[tuple[_MaskTask, tuple[str, str], set[MaskType]]],
    int,
]:
    """Submit work items to a process pool, restarting it if a worker dies.

    A worker OOM (or any other abrupt crash) breaks the whole
    ProcessPoolExecutor; every future still pending at that point raises
    BrokenProcessPool. Without a restart, each of those futures would be
    caught by a broad exception handler and silently recorded as skipped -
    which is exactly how a full mask type went missing for thousands of
    chips in a real build. Instead, resubmit whatever didn't finish to a
    fresh pool, up to a few times, before giving up on the remainder.

    Submission is inside the handled region too: a pool that breaks while work
    is still being fed to it makes ``submit`` itself raise, and that must be a
    restart rather than an aborted stage. Each restart also halves the worker
    count, since the usual cause is a memory shortfall that coming back at the
    same width would just hit again.

    Returns:
        Tuple of (created (mask type, result) pairs, failures, pool restarts).
        A failure carries the task, the (grid id, reason) pair, and the mask
        types of that task that did reach disk before it failed, so the caller
        can attribute the failure to the rest of the group.
    """
    created: list[tuple[MaskType, MaskResult]] = []
    failures: list[tuple[_MaskTask, tuple[str, str], set[MaskType]]] = []
    completed = 0
    pool_restarts = 0
    pending = list(work_items)
    workers = num_workers or _default_num_workers()

    while pending:
        broke = False
        finished: set[_MaskTask] = set()
        executor = ProcessPoolExecutor(max_workers=workers)

        try:
            futures: dict[Future, _MaskTask] = {}
            for item in pending:
                try:
                    futures[executor.submit(_process_single_grid_cell, item)] = item
                except BrokenProcessPool:
                    # The pool died mid-submission. Drain whatever did get
                    # submitted; the rest stays in `pending` for the restart.
                    broke = True
                    break

            for future in as_completed(futures):
                item = futures[future]
                try:
                    results, error = future.result()
                except BrokenProcessPool:
                    # Keep draining this round instead of bailing out on the first
                    # broken future: as_completed's order isn't the submission
                    # order, and other futures here may have already finished
                    # fine and shouldn't be resubmitted.
                    broke = True
                    continue
                except Exception as exc:
                    completed += 1
                    if on_progress:
                        on_progress(completed, total_tasks)
                    failures.append((item, (item.grid_id, str(exc)), set()))
                    finished.add(item)
                    continue

                completed += 1
                if on_progress:
                    on_progress(completed, total_tasks)
                created.extend(results)
                if error:
                    failures.append((item, error, {mask_type for mask_type, _ in results}))
                finished.add(item)
        except KeyboardInterrupt:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            executor.shutdown(wait=not broke, cancel_futures=broke)

        pending = [item for item in pending if item not in finished]
        if not broke:
            break

        if pool_restarts >= _MAX_POOL_RESTARTS:
            for item in pending:
                reason = (item.grid_id, "BrokenProcessPool: worker died repeatedly")
                failures.append((item, reason, set()))
            pending = []
            break
        pool_restarts += 1
        # Come back narrower. A broken pool almost always means a worker was
        # OOM-killed, and restarting at the same width burns the restart budget
        # on the same shortfall; fewer concurrent workers (each keeping its
        # original DuckDB budget) lets a memory-bound run converge.
        workers = max(1, workers // 2)

    return created, failures, pool_restarts


def _read_grid_cells(
    conn: duckdb.DuckDBPyConnection,
    chips_path: Path,
    grid_id_col: str,
    grid_geom_col: str,
    coverage_col: str,
    min_coverage: float,
    with_geometry: bool = False,
) -> list[tuple]:
    """(grid_id, minx, miny, maxx, maxy) for each cell passing the coverage filter.

    With ``with_geometry`` each row also carries the cell polygon as WKT.

    Raises:
        ValueError: If the grid id or coverage column is missing from the chips file.
    """
    coverage_filter = ""
    if coverage_col:
        coverage_filter = f'WHERE "{coverage_col}" >= {min_coverage}'

    query = f"""
        SELECT
            "{grid_id_col}" as grid_id,
            ST_XMin("{grid_geom_col}") as minx,
            ST_YMin("{grid_geom_col}") as miny,
            ST_XMax("{grid_geom_col}") as maxx,
            ST_YMax("{grid_geom_col}") as maxy
            {f', ST_AsText("{grid_geom_col}") as wkt' if with_geometry else ""}
        FROM '{sql_path(chips_path)}'
        {coverage_filter}
    """

    try:
        return conn.execute(query).fetchall()
    except duckdb.BinderException as e:
        if grid_id_col in str(e):
            raise ValueError(f"Grid ID column '{grid_id_col}' not found in grid file") from e
        if coverage_col and coverage_col in str(e):
            raise ValueError(f"Coverage column '{coverage_col}' not found in grid file") from e
        raise


def _cell_grid(
    grid_id: str,
    bounds: tuple[float, float, float, float],
    cell_wkt: str | None,
    *,
    crs: CRS,
    resolution: float,
    utm: bool,
) -> tuple[CRS, Affine, int, int]:
    """The (CRS, transform, width, height) a cell's masks are written on."""
    if utm:
        cell = _wkt_to_geometry(cell_wkt) if cell_wkt is not None else None
        return utm_grid_for_cell(grid_id, bounds, crs, resolution, cell)
    transform, width, height = _grid_raster_geometry(bounds, crs, resolution)
    return crs, transform, width, height


def _grid_crs(conn: duckdb.DuckDBPyConnection, chips_path: Path, grid_geom_col: str) -> CRS:
    """CRS of the chips file's geometry column, from its GeoParquet metadata."""
    geo_meta_result = conn.execute(
        "SELECT value FROM parquet_kv_metadata(?) WHERE key = 'geo'", [str(chips_path)]
    ).fetchone()
    if not geo_meta_result:
        return CRS.from_epsg(4326)

    geo_meta = json.loads(geo_meta_result[0])
    crs_info = geo_meta.get("columns", {}).get(grid_geom_col, {}).get("crs")
    if crs_info and isinstance(crs_info, dict):
        # Convert PROJJSON to CRS
        return CRS.from_user_input(crs_info)
    # GeoParquet spec: missing CRS means WGS84 (and anything unreadable falls back to it too)
    return CRS.from_epsg(4326)


def _column_names(conn: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    schema = conn.execute(f"DESCRIBE SELECT * FROM '{sql_path(path)}'").fetchall()
    return {row[0] for row in schema}


#: The columns an instance mask can take its ids from, first match first.
ID_COLUMNS = ("id", "ID", "fid", "FID", "objectid", "OBJECTID")


def _instance_id_column(conn: duckdb.DuckDBPyConnection, boundaries_path: Path) -> str | None:
    """Find an ID column in the boundaries file to number instance masks by."""
    try:
        col_names = _column_names(conn, boundaries_path)
    except Exception:
        return None
    for candidate in ID_COLUMNS:
        if candidate in col_names:
            return candidate
    return None


def _outputs_to_write(
    grid_id: str,
    group: list[MaskType],
    *,
    chip_dirs: dict[str, Path],
    year: int | None,
    skip_existing: bool,
    existing: dict[MaskType, int],
    crop_column: str | None = None,
    grid: Callable[[], tuple[CRS, Affine, int, int]] | None = None,
    label_extent: LabelExtent | None = None,
    background_class_value: int = 0,
    boundary_width: float | None = None,
    filter_tags: dict[str, str] | None = None,
) -> list[tuple[MaskType, str]]:
    """The (mask type, path) outputs of one cell's group that still need writing.

    ``grid`` gives the grid this run writes the cell on; a mask already on disk is
    kept only when it matches it, and when it was burned with this run's label extent
    (or, without one, with none).
    """
    outputs: list[tuple[MaskType, str]] = []
    for mask_type in group:
        mask_path = get_mask_output_path(
            grid_id=grid_id, mask_type=mask_type, chip_dirs=chip_dirs, year=year
        )
        mask_path.parent.mkdir(parents=True, exist_ok=True)

        # Filter per output rather than per group: a group whose 2-class
        # mask is already on disk still has to burn when one of the
        # DECODE layers derived from it is missing.
        if (
            skip_existing
            and mask_path.exists()
            and mask_path.stat().st_size > 0
            and (mask_type != MaskType.INSTANCE or _instance_reusable(mask_path, crop_column))
            and _reusable(
                mask_path,
                grid,
                _extent_tag(label_extent),
                _width_tag(boundary_width),
                filter_tags,
                _unknown_tag(mask_type, _has_unknown(label_extent, background_class_value)),
                _paint_order_tag(mask_type),
            )
        ):
            existing[mask_type] += 1
            continue

        outputs.append((mask_type, str(mask_path)))
    return outputs


def _reusable(
    mask_path: Path,
    grid: Callable[[], tuple[CRS, Affine, int, int]] | None,
    extent_tag: str | None,
    width_tag: str | None = None,
    filter_tags: dict[str, str] | None = None,
    unknown_tag: str | None = None,
    paint_order_tag: str | None = None,
) -> bool:
    """Whether a mask already on disk can stand for the one this run would write.

    A rerun with ``skip_existing`` must not keep a mask from a build on another grid
    (lon/lat instead of UTM or the reverse, another resolution, another origin), nor
    one burned with another label extent, or with one where this run has none, nor
    one burned from other fields, or with hidden or narrow ones dropped another way (or
    not at all), nor an instance mask burned in another paint order, nor a redrawn one.
    """
    try:
        with rasterio.open(mask_path) as src:
            tags = src.tags()
            if (
                tags.get(LABEL_EXTENT_TAG) != extent_tag
                or tags.get(BOUNDARY_WIDTH_TAG) != width_tag
                or tags.get(UNKNOWN_VALUE_TAG) != unknown_tag
                or tags.get(PAINT_ORDER_TAG) != paint_order_tag
                or REDRAWN_TAG in tags
                or any(
                    tags.get(name) != (filter_tags or {}).get(name)
                    for name in (FIELDS_TAG, HIDDEN_FIELDS_TAG, NARROW_FIELDS_TAG)
                )
            ):
                return False
            return grid is None or _on_grid(src, grid())
    except rasterio.errors.RasterioIOError:
        return False


def _on_grid(src: rasterio.DatasetReader, grid: tuple[CRS, Affine, int, int]) -> bool:
    """Whether an open raster was written on ``grid`` (CRS, transform, size)."""
    crs, transform, width, height = grid
    return (
        src.crs == crs
        and (src.width, src.height) == (width, height)
        and src.transform.almost_equals(transform)
    )


def _build_work_items(
    grid_cells: list[tuple],
    groups: dict[MaskType, list[MaskType]],
    *,
    shared_task_fields: dict,
    existing: dict[MaskType, int],
    crop_column: str | None = None,
    **output_opts,
) -> list[_MaskTask]:
    """One task per (grid cell, group) that still has an output to write."""
    crs = CRS.from_wkt(shared_task_fields["crs_wkt"])
    grid_opts = {
        "crs": crs,
        "resolution": shared_task_fields["resolution"],
        "utm": shared_task_fields["utm"],
    }
    work_items: list[_MaskTask] = []
    for grid_id, minx, miny, maxx, maxy, *geometry in grid_cells:
        grid_id_str = str(grid_id)
        bounds = (minx, miny, maxx, maxy)
        cell_wkt = geometry[0] if geometry else None
        # Computed only when a mask is already on disk, and once per cell.
        grid = functools.cache(
            functools.partial(_cell_grid, grid_id_str, bounds, cell_wkt, **grid_opts)
        )
        for source_type, group in groups.items():
            outputs = _outputs_to_write(
                grid_id_str,
                group,
                existing=existing,
                crop_column=crop_column,
                grid=grid,
                **output_opts,
            )
            if not outputs:
                continue
            work_items.append(
                _MaskTask(
                    grid_id=grid_id_str,
                    bounds=bounds,
                    source_type=source_type,
                    outputs=tuple(outputs),
                    crop_column=crop_column if source_type == MaskType.INSTANCE else None,
                    cell_wkt=cell_wkt,
                    **shared_task_fields,
                )
            )
    return work_items


def create_masks(
    chips_file: str | Path,
    boundaries_file: str | Path,
    boundary_lines_file: str | Path,
    output_dir: str | Path = "./masks",
    field_dataset: str = "unknown",
    grid_id_col: str = "id",
    mask_types: list[MaskType] | None = None,
    coverage_col: str = "field_coverage_pct",
    min_coverage: float = field_stats.DEFAULT_MIN_COVERAGE,
    resolution: float = 10.0,
    num_workers: int | None = None,
    chip_dirs: dict[str, Path] | None = None,
    year: int | None = None,
    background_class_value: int = 0,
    skip_existing: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
    on_start: Callable[[int, int, int], None] | None = None,
    crop_column: str | None = None,
    utm: bool = True,
    label_extent_file: str | Path | None = None,
    boundary_width: float | None = None,
    chip_ids: Collection[str] | None = None,
) -> dict[MaskType, CreateMasksResult]:
    """
    Create raster masks from vector boundaries for each grid cell.

    Args:
        chips_file: Path to chips GeoParquet file (from create-chips)
        crop_column: Source crop column to save in the instance mask's JSON lookup.
        utm: Rasterize each cell on a grid in its own UTM zone (``resolution`` in
            metres, on the zone's pixel lattice), the default: pixels are square, and
            when ``resolution`` divides the chip size (10 m for 2 km chips) every full
            chip gets the same shape. Otherwise the shape varies by a pixel with where
            the chip sits on the lattice. False rasterizes in the chips file's
            CRS instead, where ``resolution`` metres become degrees on both axes.
        boundary_width: Width in metres to buffer boundary lines to before burning them
            (needs ``utm``). None burns them one pixel wide, so their width scales
            with ``resolution``.
        label_extent_file: Optional polygons (GeoParquet, in the chips file's CRS) inside
            which the labels are complete. The semantic masks mark unlabelled pixels
            outside it as unknown (3); fields and lines are burned as usual. Use it
            with ``background_class_value`` 0.
        boundaries_file: Path to boundaries GeoParquet file (polygons)
        boundary_lines_file: Path to boundary lines GeoParquet file
        output_dir: Output directory for masks (default: ./masks)
        field_dataset: Name of the field dataset (reported in the results)
        grid_id_col: Column name for grid cell ID (default: "id")
        mask_types: Types of mask to create (default: [semantic_2_class]). Types that
                    share a rasterization are burned once and written N times.
        coverage_col: Column name for field coverage percentage (to filter grids)
        min_coverage: Minimum coverage percentage (0-100) to process (default: 1.0)
        resolution: Pixel size in metres (default: 10.0); with ``utm=False``, that many
                    metres converted to degrees on both axes
        num_workers: Number of parallel workers (default: CPU count, capped at 8)
        chip_dirs: Optional dict mapping item_id (grid_id or grid_id_year) to output directory.
                   If None, one is built under ``output_dir/chips`` from the grid cells
                   that pass the coverage filter, matching the pipeline's layout.
        year: Optional year for year-based naming convention (e.g., 2024).
              When provided, item IDs and filenames include the year.
        background_class_value: Value to use for background pixels (default: 0). Use 3 for presence-only labels; instance masks always use 0.
        skip_existing: When True, a cell's output that already exists on the grid this
                       run writes (same CRS, origin and size) is not recreated (counted
                       in the result's masks_existing); one on another grid is rebuilt.
        on_progress: Optional callback (current, total) for progress updates
        on_start: Optional callback (total_grids, filtered_grids, total_tasks) called before
                  processing. total_tasks is the number of rasterizations actually queued
                  (filtered_grids x rasterization groups, less anything skip_existing
                  filtered out), which is what on_progress counts up to.
        chip_ids: Only these grid ids (``ftwd run --chip-ids``); None burns every cell
                  that passes the coverage filter.

    Returns:
        A CreateMasksResult per requested mask type, keyed by that type.

    Raises:
        FileNotFoundError: If input files don't exist
        ValueError: If required columns are missing
    """
    if mask_types is None:
        mask_types = [MaskType.SEMANTIC_2_CLASS]
    if not mask_types:
        raise ValueError("mask_types must name at least one mask type")
    # A repeated type would write the same path twice and double-count it.
    mask_types = list(dict.fromkeys(mask_types))
    if crop_column is not None and (
        not isinstance(crop_column, str)
        or not crop_column.strip()
        or MaskType.INSTANCE not in mask_types
    ):
        raise ValueError("crop_column requires a non-empty column name and the instance mask type")
    if boundary_width is not None and (boundary_width < 2 * resolution or not utm):
        # Narrower, a buffered line misses pixel centres and breaks up.
        raise ValueError(
            "boundary_width must be at least two pixels (2 x resolution) in metres, "
            "on a UTM grid; leave it unset for one-pixel lines"
        )

    chips_path = Path(chips_file).resolve()
    boundaries_path = Path(boundaries_file).resolve()
    boundary_lines_path = Path(boundary_lines_file).resolve()
    output_path = Path(output_dir).resolve()

    for path, name in [
        (chips_path, "Chips file"),
        (boundaries_path, "Boundaries file"),
        (boundary_lines_path, "Boundary lines file"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")

    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)

    # Detect geometry columns
    grid_geom_col = detect_geometry_column(chips_path) or "geometry"
    boundaries_geom_col = detect_geometry_column(boundaries_path) or "geometry"
    boundary_lines_geom_col = detect_geometry_column(boundary_lines_path) or "geometry"

    # Create DuckDB connection
    conn = duckdb.connect(":memory:")
    ensure_spatial_loaded(conn)

    # Get total grid count (before filtering)
    total_count_result = conn.execute(f"SELECT COUNT(*) FROM '{sql_path(chips_path)}'").fetchone()
    total_grids = total_count_result[0] if total_count_result else 0

    grid_cells = _read_grid_cells(
        conn, chips_path, grid_id_col, grid_geom_col, coverage_col, min_coverage, with_geometry=utm
    )
    if chip_ids is not None:
        grid_cells = [row for row in grid_cells if str(row[0]) in chip_ids]
    total_cells = len(grid_cells)

    if chip_dirs is None:
        # Derived from the already-filtered grid_cells rather than a second query, so
        # the keys cannot drift from the cells actually processed. Imported here
        # because api.stac imports this module.
        from ftw_dataset_tools.api.stac import chips_base_dir_for

        chip_dirs = chip_dirs_for_ids(
            (str(row[0]) for row in grid_cells), chips_base_dir_for(output_path), year
        )

    # One task per (grid cell, group of mask types sharing a rasterization).
    groups = _group_by_source(mask_types)

    crs = _grid_crs(conn, chips_path, grid_geom_col)

    id_col_for_instance = None
    if MaskType.INSTANCE in mask_types:
        id_col_for_instance = _instance_id_column(conn, boundaries_path)

    # Close the main connection - workers will create their own
    try:
        if crop_column is not None and crop_column not in _column_names(conn, boundaries_path):
            raise ValueError(f"Crop column '{crop_column}' not found in fields file")
        fields_tag = _fields_tag(
            conn,
            (boundaries_path, boundaries_geom_col),
            (boundary_lines_path, boundary_lines_geom_col),
            crop_column,
            background_class_value,
        )
    finally:
        conn.close()

    # Validated once here; each worker then queries only its own chip's piece.
    extent = (
        load_label_extent(label_extent_file, expected_crs=crs.to_wkt())
        if label_extent_file is not None
        else None
    )

    # Determine number of workers, and each one's DuckDB memory budget so a
    # many-worker run can't oversubscribe the machine's RAM (see
    # _run_work_items for why that matters).
    if num_workers is None:
        num_workers = _default_num_workers()

    total_ram = _total_ram_bytes()
    memory_limit_mb = (
        _worker_memory_limit_mb(total_ram, num_workers) if total_ram else _FALLBACK_MEMORY_LIMIT_MB
    )

    # Per-type tally of outputs left in place because skip_existing found them.
    existing: dict[MaskType, int] = dict.fromkeys(mask_types, 0)
    filter_tags = {FIELDS_TAG: fields_tag, **fields_tags(boundaries_path)}
    work_items = _build_work_items(
        grid_cells,
        groups,
        shared_task_fields={
            # WKT, since the task is pickled to the worker processes
            "crs_wkt": crs.to_wkt(),
            "boundaries_path": str(boundaries_path),
            "boundary_lines_path": str(boundary_lines_path),
            "boundaries_geom_col": boundaries_geom_col,
            "boundary_lines_geom_col": boundary_lines_geom_col,
            "resolution": resolution,
            "id_col": id_col_for_instance,
            "background_class_value": background_class_value,
            "memory_limit_mb": memory_limit_mb,
            "utm": utm,
            "label_extent": extent,
            "boundary_width": boundary_width,
            "fields_tags": tuple(sorted(filter_tags.items())),
        },
        chip_dirs=chip_dirs,
        year=year,
        skip_existing=skip_existing,
        existing=existing,
        crop_column=crop_column,
        label_extent=extent,
        background_class_value=background_class_value,
        boundary_width=boundary_width,
        filter_tags=filter_tags,
    )

    # Announce (and count progress against) the work that is actually queued:
    # taking the total before the skip_existing filter would leave a gap-filling
    # rerun showing a progress bar that stops a few percent in.
    total_tasks = len(work_items)
    if on_start:
        on_start(total_grids, total_cells, total_tasks)

    _remove_stale_sorted_dirs(output_path)
    # The sort runs before any worker starts, so it can have half the RAM.
    sort_memory_mb = total_ram // (2 * 1024 * 1024) if total_ram else memory_limit_mb
    prefix = f"{_SORTED_DIR_PREFIX}{os.getpid()}-"
    with tempfile.TemporaryDirectory(prefix=prefix, dir=output_path) as tmp_dir:
        work_items = _with_sorted_inputs(work_items, Path(tmp_dir), sort_memory_mb)
        results, failures, pool_restarts = _run_work_items(
            work_items, num_workers, total_tasks, on_progress
        )
    return _results_by_type(mask_types, results, failures, pool_restarts, existing, field_dataset)


def _results_by_type(
    mask_types: list[MaskType],
    results: list[tuple[MaskType, MaskResult]],
    failures: list[tuple[_MaskTask, tuple[str, str], set[MaskType]]],
    pool_restarts: int,
    existing: dict[MaskType, int],
    field_dataset: str,
) -> dict[MaskType, CreateMasksResult]:
    """Split the pooled run's outcomes back out into one result per mask type."""
    created: dict[MaskType, list[MaskResult]] = {mask_type: [] for mask_type in mask_types}
    skipped: dict[MaskType, list[tuple[str, str]]] = {mask_type: [] for mask_type in mask_types}

    for mask_type, result in results:
        created[mask_type].append(result)
    for task, error, written in failures:
        # Fail every output of the group that did not reach disk.
        for mask_type, _ in task.outputs:
            if mask_type not in written:
                skipped[mask_type].append(error)

    # pool_restarts is a run-level number; every type shares the same pool.
    return {
        mask_type: CreateMasksResult(
            masks_created=created[mask_type],
            masks_skipped=skipped[mask_type],
            field_dataset=field_dataset,
            masks_existing=existing[mask_type],
            pool_restarts=pool_restarts,
        )
        for mask_type in mask_types
    }
