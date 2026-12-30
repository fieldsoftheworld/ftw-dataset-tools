"""Per-chip administrative unit names (country, first and second level) from FAO GAUL 2024.

Each chip takes the GAUL level-2 unit that contains its centre. A chip whose centre
falls in no unit (offshore, or in a gap between units) takes the unit it overlaps most,
and keeps empty names only when it touches none. Where units overlap (disputed areas),
the lowest ``gaul2_code`` wins, so a rerun gives the same names.

With ``nearest`` (background chips, which include cells at sea), a chip that touches no
unit takes the nearest one within ``NEAREST_MAX_KM`` of its centre instead, and
``admin_nearest_km`` records the distance; it is empty for every chip named otherwise.
The column is written only with ``nearest``, so other datasets do not change.

The names are written back into the chips GeoParquet (``OUTPUT_COLUMNS``) and published
on every chip's STAC item as ``ftw:<column>``. GAUL marks units it has no name for as
"Administrative Unit Not Available" (once "Not Available"); those are left empty.

``admin0_iso3`` is GAUL's ``iso3_code``: ISO 3166-1 alpha-3 for countries, but GAUL gives
disputed areas and some territories its own codes starting with "x" (``xJK`` Jammu and
Kashmir, ``xxx`` disputed areas), with the area's name as ``admin0_name``. They are kept
as GAUL has them.

GAUL 2024 is published by FAO under CC BY 4.0. ftwd reads the GeoParquet copy on Source
Cooperative (nlebovits/gaul-l2-admin), one file per country with a bbox column, so only
the units near the chips are read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pyproj
import shapely

from ftw_dataset_tools.api.chip_grid import reprojector
from ftw_dataset_tools.api.chips_io import (
    drop_columns,
    parquet_columns,
    select_excluding,
    write_chips,
)
from ftw_dataset_tools.api.geo import (
    configure_source_coop_s3,
    detect_crs,
    detect_geometry_column,
    ensure_spatial_loaded,
    sql_path,
)
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.source import SourceFetchError

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = get_logger(__name__)

GAUL_SOURCE = "s3://us-west-2.opendata.source.coop/nlebovits/gaul-l2-admin/by_country/*.parquet"
GAUL_URL = "https://source.coop/nlebovits/gaul-l2-admin"
ATTRIBUTION = (
    "FAO Global Administrative Unit Layers (GAUL) 2024, CC-BY-4.0 "
    "(source of the ftw:admin* properties)"
)

#: Chips columns this step writes, mapped from the GAUL columns they come from.
SOURCE_COLUMNS = {
    "admin0_iso3": "iso3_code",
    "admin0_name": "gaul0_name",
    "admin1_name": "gaul1_name",
    "admin2_name": "gaul2_name",
}
OUTPUT_COLUMNS: tuple[str, ...] = tuple(SOURCE_COLUMNS)

#: Column holding the distance (km) from a chip's centre to the unit it was named after,
#: for chips named by the nearest-unit fallback only.
NEAREST_COLUMN = "admin_nearest_km"

#: How far from a chip's centre the nearest-unit fallback looks, in km.
NEAREST_MAX_KM = 25.0
_KM_PER_DEGREE = 111.0
_NEAREST_SQUARE_DEG = 5.0

#: GAUL's placeholders for a unit without a name.
UNNAMED = ("Administrative Unit Not Available", "Not Available")

#: Degrees added around the chips' bbox when selecting units, so a unit whose float32
#: bbox was rounded inwards is not missed.
BBOX_MARGIN = 0.01


class AdminNamesError(ValueError):
    """The chips cannot be given admin names (wrong CRS, or no id column)."""

    def __init__(self, path: Path, message: str) -> None:
        super().__init__(message)
        self.path = path


@dataclass(frozen=True)
class AdminNamesResult:
    """Outcome of :func:`add_admin_names`."""

    total_chips: int
    by_centre: int
    by_overlap: int
    countries: tuple[str, ...]
    by_nearest: int = 0

    @property
    def unnamed(self) -> int:
        return self.total_chips - self.by_centre - self.by_overlap - self.by_nearest


def admin_names_summary(result: AdminNamesResult) -> str:
    """One line for a run summary."""
    named = result.by_centre + result.by_overlap + result.by_nearest
    line = (
        f"Admin names: {named:,} of {result.total_chips:,} "
        f"chips named ({len(result.countries)} countries)"
    )
    if result.by_overlap:
        line += f", {result.by_overlap:,} by overlap because their centre is in no unit"
    if result.by_nearest:
        line += f", {result.by_nearest:,} after the nearest unit because they touch none"
    if result.unnamed:
        line += f", {result.unnamed:,} touch no unit"
    return line


def drop_admin_names(chips_file: Path | str) -> bool:
    """Remove the admin name columns from a chips GeoParquet; True when it had any."""
    return drop_columns(chips_file, (*OUTPUT_COLUMNS, NEAREST_COLUMN))


def keep_countries(chips_file: Path | str, countries: Sequence[str]) -> int:
    """Drop the chips named after a country not in ``countries``, in place; returns how many.

    ``countries`` are ``admin0_iso3`` codes. A chip without a country is kept.

    Raises:
        AdminNamesError: If a country names no chip, so a mistyped code never drops chips.
    """
    chips_path = Path(chips_file).resolve()
    con = connect(str(chips_path))
    try:
        con.execute(f"CREATE TABLE chips_table AS {select_excluding(chips_path, ())}")
        counts = dict(
            con.execute("SELECT admin0_iso3, count(*) FROM chips_table GROUP BY 1").fetchall()
        )
        found = ", ".join(sorted(c for c in counts if c)) or "none"
        if missing := [c for c in countries if c not in counts]:
            raise AdminNamesError(
                chips_path, f"no chip is in {', '.join(missing)} (countries found: {found})"
            )
        others = {c: n for c, n in counts.items() if c and c not in countries}
        if others:
            con.execute("CREATE TABLE kept_countries AS SELECT unnest(?) AS iso3", [[*countries]])
            write_chips(
                chips_path,
                con,
                "SELECT * FROM chips_table WHERE coalesce(admin0_iso3, '') = '' "
                "OR admin0_iso3 IN (SELECT iso3 FROM kept_countries)",
            )
    finally:
        con.close()
    dropped = sum(others.values())
    listed = ", ".join(f"{c} {n:,}" for c, n in sorted(others.items()))
    logger.info(
        f"Countries: dropped {dropped:,} of {sum(counts.values()):,} chips centred outside "
        f"{', '.join(countries)}" + (f" ({listed})" if listed else "")
    )
    return dropped


def _check_chips(chips_path: Path, id_col: str) -> str:
    """The chips' geometry column, after checking they are lon/lat and have ids."""
    geom_col = detect_geometry_column(chips_path)
    crs = detect_crs(chips_path, geom_col)
    if crs.authority_code not in (None, "EPSG:4326", "OGC:CRS84"):
        raise AdminNamesError(
            chips_path, f"{chips_path.name} is in {crs.authority_code}; admin names need EPSG:4326"
        )
    if id_col not in parquet_columns(chips_path):
        raise AdminNamesError(chips_path, f"{chips_path.name} has no '{id_col}' column")
    return geom_col


def _load_units(con: duckdb.DuckDBPyConnection, source: str) -> None:
    """Table ``_units``: the GAUL units whose bbox meets the chips' bbox."""
    xmin, ymin, xmax, ymax = con.execute(
        "SELECT min(ST_XMin(geom)), min(ST_YMin(geom)), max(ST_XMax(geom)), max(ST_YMax(geom)) "
        "FROM _chips"
    ).fetchone()
    m = BBOX_MARGIN
    _read_units(con, source, "_units", (xmin - m, ymin - m, xmax + m, ymax + m))


def _read_units(
    con: duckdb.DuckDBPyConnection,
    source: str,
    table: str,
    bounds: tuple[float, float, float, float],
) -> None:
    """Table ``table``: names, code and geometry of the GAUL units whose bbox meets ``bounds``."""
    xmin, ymin, xmax, ymax = bounds
    placeholders = ", ".join(f"'{p}'" for p in UNNAMED)
    names = ", ".join(
        f"CASE WHEN {src} IN ({placeholders}) THEN NULL ELSE {src} END AS {out}"
        for out, src in SOURCE_COLUMNS.items()
    )
    try:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE {table} AS
            SELECT {names}, gaul2_code, geometry AS geom
            FROM read_parquet('{sql_path(source)}')
            WHERE geometry_bbox.xmax >= {xmin} AND geometry_bbox.xmin <= {xmax}
              AND geometry_bbox.ymax >= {ymin} AND geometry_bbox.ymin <= {ymax}""")
    except (duckdb.IOException, duckdb.HTTPException) as err:
        raise SourceFetchError(
            f"Could not read the GAUL admin boundaries ({source}): {err}"
        ) from err


def _match(con: duckdb.DuckDBPyConnection) -> None:
    """Table ``_named``: per chip id, its unit's names and how it was matched.

    Only unit codes go through the spatial joins: carrying the names or geometries into
    the per-chip ranking copies a GAUL polygon onto every chip row (tens of GB for
    France). The names are joined on the winning code afterwards.
    """
    con.execute("""
        CREATE TEMP TABLE _picked AS
        SELECT c.id, min(u.gaul2_code) AS code, 'centre' AS how, NULL::DOUBLE AS distance_km
        FROM _chips c JOIN (SELECT gaul2_code, geom FROM _units) u
          ON ST_Contains(u.geom, c.centre)
        GROUP BY c.id""")
    con.execute("""
        INSERT INTO _picked
        WITH todo AS (
            SELECT id, geom FROM _chips c
            WHERE NOT EXISTS (SELECT 1 FROM _picked p WHERE p.id = c.id)),
        hits AS (
            SELECT t.id, u.gaul2_code AS code, ST_Area(ST_Intersection(u.geom, t.geom)) AS area
            FROM todo t JOIN (SELECT gaul2_code, geom FROM _units) u
              ON ST_Intersects(u.geom, t.geom))
        SELECT id, arg_min(code, (-area, code)), 'overlap', NULL FROM hits GROUP BY id""")


def _name_picked(con: duckdb.DuckDBPyConnection, units: str) -> None:
    """Table ``_named``: the names of each chip's picked unit (from table ``units``)."""
    cols = ", ".join(f"u.{c}" for c in OUTPUT_COLUMNS)
    con.execute(f"""
        CREATE TEMP TABLE _named AS
        SELECT p.id, {cols}, p.how, p.distance_km
        FROM _picked p JOIN (SELECT DISTINCT ON (gaul2_code) * FROM {units}) u
          ON u.gaul2_code = p.code""")


def _load_near_units(con: duckdb.DuckDBPyConnection, source: str) -> None:
    """Table ``_near_units``: the units within reach of the chips still without a unit."""
    bounds = con.execute("""
        SELECT min(ST_XMin(geom)), min(ST_YMin(geom)), max(ST_XMax(geom)), max(ST_YMax(geom)),
               count(*)
        FROM _chips c WHERE NOT EXISTS (SELECT 1 FROM _picked p WHERE p.id = c.id)""").fetchone()
    xmin, ymin, xmax, ymax, todo = bounds
    con.execute("CREATE TEMP TABLE _near_units AS SELECT * FROM _units WHERE false")
    if not todo:
        return
    lat = min(max(abs(ymin), abs(ymax)) + NEAREST_MAX_KM / _KM_PER_DEGREE, 89.0)
    dy = NEAREST_MAX_KM / _KM_PER_DEGREE
    dx = dy / math.cos(math.radians(lat))
    _read_units(con, source, "_near_units", (xmin - dx, ymin - dy, xmax + dx, ymax + dy))


def _near_hits(centres: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(centre index, unit index, metres) of every unit within NEAREST_MAX_KM of a centre.

    One azimuthal equidistant projection per 5-degree square of centres, centred on
    them, so the distances hold wherever the chips lie.
    """
    lonlat = shapely.get_coordinates(centres)
    squares = np.floor(lonlat / _NEAREST_SQUARE_DEG).astype(int)
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for square in np.unique(squares, axis=0):
        mine = np.flatnonzero((squares == square).all(axis=1))
        lon, lat = (float(v) for v in lonlat[mine].mean(axis=0))
        crs = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
        project = reprojector("EPSG:4326", crs)
        points = shapely.transform(centres[mine], project)
        geoms = shapely.transform(units, project)
        pi, ui = shapely.STRtree(geoms).query(
            points, predicate="dwithin", distance=NEAREST_MAX_KM * 1000
        )
        parts.append((mine[pi], ui, shapely.distance(points[pi], geoms[ui])))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))  # type: ignore[return-value]


def _pick_nearest(con: duckdb.DuckDBPyConnection) -> None:
    """Add the nearest unit within NEAREST_MAX_KM of each unnamed chip's centre to ``_picked``.

    Distances come from :func:`_near_hits`; ties (to the centimetre) go to the lowest
    ``gaul2_code``.
    """
    import pandas as pd

    todo = con.execute("""
        SELECT id, ST_AsWKB(centre) AS wkb FROM _chips c
        WHERE NOT EXISTS (SELECT 1 FROM _picked p WHERE p.id = c.id)""").fetchdf()
    units = con.execute("SELECT gaul2_code, ST_AsWKB(geom) AS wkb FROM _near_units").fetchdf()
    if todo.empty or units.empty:
        return
    centres = shapely.from_wkb(todo["wkb"].map(bytes).to_numpy())
    unit_geoms = shapely.from_wkb(units["wkb"].map(bytes).to_numpy())
    pi, ui, dist = _near_hits(centres, unit_geoms)
    if not len(pi):
        return
    # Rounded to the centimetre, so units that touch at the nearest point tie.
    hits = pd.DataFrame(
        {
            "id": todo["id"].to_numpy()[pi],
            "code": units["gaul2_code"].to_numpy()[ui],
            "d": np.round(dist, 2),
        }
    ).sort_values(["id", "d", "code"])
    best = hits.drop_duplicates("id")
    frame = pd.DataFrame(
        {
            "id": best["id"].to_numpy(),
            "code": best["code"].to_numpy(),
            "how": "nearest",
            "distance_km": np.round(best["d"].to_numpy() / 1000, 3),
        }
    )
    con.register("_nearest_df", frame)
    con.execute("INSERT INTO _picked SELECT id, code, how, distance_km FROM _nearest_df")
    con.unregister("_nearest_df")


def name_chips(
    con: duckdb.DuckDBPyConnection,
    chips_query: str,
    *,
    geom_col: str = "geometry",
    id_col: str = "id",
    source: str = GAUL_SOURCE,
    nearest: bool = False,
) -> None:
    """Fill table ``_named`` (id, ``OUTPUT_COLUMNS``, how, distance_km) for ``chips_query``.

    ``how`` is ``centre``, ``overlap`` or (with ``nearest``) ``nearest``; ``distance_km``
    is set for ``nearest`` only. The connection needs the spatial extension, and S3
    access to ``source`` when it is remote. Chips must be in lon/lat.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _chips AS
        SELECT "{id_col}" AS id, "{geom_col}" AS geom, ST_Centroid("{geom_col}") AS centre
        FROM ({chips_query})
        WHERE "{id_col}" IS NOT NULL AND "{geom_col}" IS NOT NULL""")
    for table in ("_units", "_near_units", "_picked", "_named"):
        con.execute(f"DROP TABLE IF EXISTS {table}")
    if con.execute("SELECT count(*) FROM _chips").fetchone()[0] == 0:
        con.execute(
            "CREATE TEMP TABLE _named AS SELECT NULL::VARCHAR AS id, "
            + ", ".join(f"NULL::VARCHAR AS {c}" for c in OUTPUT_COLUMNS)
            + ", NULL::VARCHAR AS how, NULL::DOUBLE AS distance_km WHERE false"
        )
        return
    _load_units(con, source)
    _match(con)
    if not nearest:
        _name_picked(con, "_units")
        return
    _load_near_units(con, source)
    _pick_nearest(con)
    _name_picked(con, "(SELECT * FROM _units UNION ALL SELECT * FROM _near_units)")


def connect(source: str = GAUL_SOURCE) -> duckdb.DuckDBPyConnection:
    """A connection ready for :func:`name_chips` against ``source``."""
    con = duckdb.connect(":memory:")
    con.execute("SET enable_progress_bar = false")
    ensure_spatial_loaded(con)
    if source.startswith("s3://"):
        configure_source_coop_s3(con)
    return con


def add_admin_names(
    chips_file: Path | str,
    *,
    source: str = GAUL_SOURCE,
    chips_id_col: str = "id",
    nearest: bool = False,
) -> AdminNamesResult:
    """Append the admin name columns to the chips GeoParquet, in place.

    Args:
        chips_file: Chips GeoParquet in EPSG:4326, rewritten in place.
        source: GAUL level-2 GeoParquet (path, URL or glob) with ``geometry_bbox``.
        chips_id_col: Chip id column.
        nearest: Name a chip that touches no unit after the nearest one within
            ``NEAREST_MAX_KM``, and write ``admin_nearest_km``.
    """
    chips_path = Path(chips_file).resolve()
    geom_col = _check_chips(chips_path, chips_id_col)
    con = connect(source)
    try:
        base = select_excluding(chips_path, (*OUTPUT_COLUMNS, NEAREST_COLUMN))
        con.execute(f"CREATE TABLE chips_table AS {base}")
        name_chips(
            con,
            "SELECT * FROM chips_table",
            geom_col=geom_col,
            id_col=chips_id_col,
            source=source,
            nearest=nearest,
        )
        cols = ", ".join(f"n.{c}" for c in OUTPUT_COLUMNS)
        if nearest:
            cols += f", n.distance_km AS {NEAREST_COLUMN}"
        write_chips(
            chips_path,
            con,
            f"""
            SELECT t.*, {cols} FROM chips_table t
            LEFT JOIN _named n ON t."{chips_id_col}" = n.id""",
        )
        result = _result(con, total=con.execute("SELECT count(*) FROM chips_table").fetchone()[0])
    finally:
        con.close()
    logger.info(admin_names_summary(result))
    return result


def _result(con: duckdb.DuckDBPyConnection, *, total: int) -> AdminNamesResult:
    how = dict(con.execute("SELECT how, count(*) FROM _named GROUP BY how").fetchall())
    countries: Sequence[str] = [
        c
        for (c,) in con.execute(
            "SELECT DISTINCT admin0_name FROM _named WHERE admin0_name IS NOT NULL ORDER BY 1"
        ).fetchall()
    ]
    return AdminNamesResult(
        total,
        how.get("centre", 0),
        how.get("overlap", 0),
        tuple(countries),
        by_nearest=how.get("nearest", 0),
    )
