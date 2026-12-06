"""Background chip candidates: grid cells of a dataset's region that hold no field.

A background chip is a grid cell with no field left after the class filter, so its masks
are all background. Candidates are found per source dataset (fieldsoftheworld/
benchmark-data-catalog#62):

* The region is a list of GAUL 2024 units: countries by ISO3 code (``AUT``), first and
  second level units by their GAUL code (``gaul1:1234``, ``gaul2:5678``). Codes are
  used rather than names because names repeat across countries and change spelling.
* A cell is in the region when its centre lies in the region or in a sea band of
  ``band_km`` around it. A cell overlapping land outside the region (another
  country, or for a regional dataset the rest of its country) is dropped, since
  its imagery would show fields the dataset has no labels for. A cell whose centre
  lies at sea is kept only when it is nearer the region's land than any other land,
  which cuts shared seas at the halfway line.
* A cell is a candidate when no field kept by the class filter overlaps it.
* Each candidate is classed by the share of it on land: ``land`` (at least 99%),
  ``coastal`` (some land) or ``ocean`` (none), with its distance to land.

The geometry steps run in a Lambert azimuthal equal-area projection centred on the
region, so areas and kilometre distances hold across a country.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pyproj
import shapely

from ftw_dataset_tools.api import chip_grid, class_filter, field_stats
from ftw_dataset_tools.api.admin_names import GAUL_SOURCE
from ftw_dataset_tools.api.geo import (
    configure_source_coop_s3,
    detect_geometry_column,
    ensure_spatial_loaded,
    geoparquet_crs,
    sql_path,
    write_geoparquet,
)
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.source import SourceFetchError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ftw_dataset_tools.api.config import ClassFilter

logger = get_logger(__name__)

#: Width of the sea band around the region, in km.
DEFAULT_SEA_BAND_KM = 2.0

#: Share of a cell on land from which it counts as a land cell.
LAND_SHARE = 0.99

#: Candidate classes, in the order sampling takes them.
CLASSES = ("land", "coastal", "ocean")

#: Columns of the candidates file besides ``id`` and ``geometry``.
CANDIDATE_COLUMNS = (
    "background_class",
    "land_pct",
    "distance_to_land_km",
    "source_polygons",
    "unfiltered_coverage_pct",
)

# Neighbouring land is read this far around the region: a band cell (centre within
# band_km of the region) can only be nearer land within 2 * band_km plus a cell.
_NEIGHBOUR_MARGIN_KM = 5.0
# Grid cells are fetched this far beyond the band, so no cell whose centre is in the
# band is missed.
_GRID_MARGIN_KM = 3.0
_KM_PER_DEGREE = 111.0

_UNIT_KEYS = ("iso3", "gaul1", "gaul2")
_UNIT = re.compile(r"^(?:(?P<level>gaul[12]):(?P<code>\d+)|(?P<iso3>[A-Za-z]{3}))$")


class BackgroundError(ValueError):
    """Background candidates or a selection cannot be made from the given inputs."""


@dataclass(frozen=True)
class RegionUnits:
    """GAUL units that make up a region: ISO3 codes and GAUL level-1 and level-2 codes."""

    iso3: tuple[str, ...] = ()
    gaul1: tuple[int, ...] = ()
    gaul2: tuple[int, ...] = ()

    @classmethod
    def parse(cls, specs: Sequence[str]) -> RegionUnits:
        """Read units written as ``AUT``, ``gaul1:1234`` or ``gaul2:5678``.

        Raises:
            BackgroundError: If there are none, or one is in neither form.
        """
        found: dict[str, list] = {"iso3": [], "gaul1": [], "gaul2": []}
        for spec in specs:
            key, value = _parse_unit(spec)
            found[key].append(value)
        if not any(found.values()):
            raise BackgroundError("The region needs at least one GAUL unit")
        return cls(*(tuple(dict.fromkeys(found[key])) for key in _UNIT_KEYS))

    def _codes(self) -> list[tuple[str, tuple]]:
        """(GAUL column, values) for each kind of unit."""
        return [
            ("iso3_code", self.iso3),
            ("gaul1_code", self.gaul1),
            ("gaul2_code", self.gaul2),
        ]

    def condition(self) -> str:
        """SQL condition matching the GAUL rows of these units."""
        terms = [
            f"{column} IN (" + ", ".join(repr(v) for v in values) + ")"
            for column, values in self._codes()
            if values
        ]
        return "(" + " OR ".join(terms) + ")"

    def missing(self, rows: pd.DataFrame) -> list[str]:
        """The units with no row in ``rows`` (GAUL rows with the code columns)."""
        return [
            _unit_label(column, value)
            for column, values in self._codes()
            for value in values
            if value not in set(rows[column])
        ]


def _parse_unit(spec: str) -> tuple[str, str | int]:
    """(kind, value) of one unit: ("iso3", "AUT"), ("gaul1", 1234) or ("gaul2", 5678)."""
    match = _UNIT.match(spec.strip())
    if match is None:
        raise BackgroundError(
            f"Region unit '{spec}' is not an ISO3 code (AUT) or a GAUL code "
            "(gaul1:1234, gaul2:5678)"
        )
    if match["iso3"]:
        return "iso3", match["iso3"]
    return match["level"], int(match["code"])


def _unit_label(column: str, value: str | int) -> str:
    """A unit as it is written in a region: AUT, gaul1:1234."""
    return str(value) if column == "iso3_code" else f"{column.removesuffix('_code')}:{value}"


@dataclass(frozen=True)
class Region:
    """A region's land and the land around it, as polygon parts in ``crs``."""

    own: np.ndarray
    other: np.ndarray
    crs: pyproj.CRS
    bounds: tuple[float, float, float, float]  # lon/lat bounds of the region's land


@dataclass(frozen=True)
class CandidatesResult:
    """Outcome of :func:`find_background_candidates`."""

    output_path: Path
    grid_cells: int
    in_region: int
    straddlers: int
    beyond_median: int
    with_field: int
    candidates: dict[str, int]
    class_filter_catch: int

    @property
    def total(self) -> int:
        return sum(self.candidates.values())


def candidates_summary(result: CandidatesResult) -> str:
    """One line for a run summary."""
    classes = ", ".join(f"{result.candidates.get(c, 0):,} {c}" for c in CLASSES)
    return (
        f"Background candidates: {result.total:,} ({classes}) of {result.in_region:,} cells "
        f"in the region; {result.with_field:,} hold a field, {result.straddlers:,} straddle "
        f"other land, {result.beyond_median:,} lie past the halfway line; "
        f"{result.class_filter_catch:,} candidates hold only polygons the class filter drops"
    )


def _pad(bounds: tuple[float, float, float, float], km: float) -> tuple[float, ...]:
    """Lon/lat bounds grown by at least ``km`` on every side."""
    xmin, ymin, xmax, ymax = bounds
    lat = min(max(abs(ymin), abs(ymax)) + km / _KM_PER_DEGREE, 89.0)
    dlon = km / (_KM_PER_DEGREE * np.cos(np.radians(lat)))
    dlat = km / _KM_PER_DEGREE
    return (xmin - dlon, ymin - dlat, xmax + dlon, ymax + dlat)


def _polygon_parts(geoms: np.ndarray) -> np.ndarray:
    """The valid polygon parts of ``geoms``, without the lines make_valid can leave."""
    parts = shapely.get_parts(shapely.get_parts(shapely.make_valid(geoms)))
    parts = parts[shapely.get_type_id(parts) == 3]
    shapely.prepare(parts)
    return parts


def _read_units(con: duckdb.DuckDBPyConnection, source: str, where: str) -> pd.DataFrame:
    try:
        return con.execute(f"""
            SELECT iso3_code, gaul1_code, gaul2_code, ST_AsWKB(geometry) AS wkb
            FROM read_parquet('{sql_path(source)}') WHERE {where}""").fetchdf()
    except (duckdb.IOException, duckdb.HTTPException) as err:
        raise SourceFetchError(
            f"Could not read the GAUL admin boundaries ({source}): {err}"
        ) from err


def _bbox_condition(bounds: tuple[float, ...]) -> str:
    xmin, ymin, xmax, ymax = bounds
    return (
        f"geometry_bbox.xmax >= {xmin} AND geometry_bbox.xmin <= {xmax} "
        f"AND geometry_bbox.ymax >= {ymin} AND geometry_bbox.ymin <= {ymax}"
    )


def _project(wkb: pd.Series, crs: pyproj.CRS) -> np.ndarray:
    geoms = shapely.from_wkb(wkb.map(bytes).to_numpy())
    return shapely.transform(geoms, chip_grid.reprojector("EPSG:4326", crs))


def load_region(
    con: duckdb.DuckDBPyConnection,
    units: RegionUnits,
    *,
    band_km: float = DEFAULT_SEA_BAND_KM,
    source: str = GAUL_SOURCE,
) -> Region:
    """The region's land and the other land near it, from the GAUL layer at ``source``.

    Raises:
        BackgroundError: If a unit is not in the GAUL layer.
        SourceFetchError: If the GAUL layer cannot be read.
    """
    own = _read_units(con, source, units.condition())
    missing = units.missing(own)
    if missing:
        raise BackgroundError(f"No GAUL unit matches {', '.join(missing)}")
    lonlat = shapely.from_wkb(own["wkb"].map(bytes).to_numpy())
    bounds = tuple(float(v) for v in shapely.total_bounds(lonlat))
    crs = pyproj.CRS.from_proj4(
        f"+proj=laea +lat_0={(bounds[1] + bounds[3]) / 2} "
        f"+lon_0={(bounds[0] + bounds[2]) / 2} +datum=WGS84 +units=m"
    )
    near = _pad(bounds, 2 * band_km + _NEIGHBOUR_MARGIN_KM)
    other = _read_units(con, source, f"NOT {units.condition()} AND {_bbox_condition(near)}")
    logger.info(
        f"Region: {len(own):,} GAUL units ({', '.join(sorted(set(own['iso3_code'])))}), "
        f"{len(other):,} other units around it"
    )
    return Region(
        own=_polygon_parts(_project(own["wkb"], crs)),
        other=_polygon_parts(_project(other["wkb"], crs)),
        crs=crs,
        bounds=bounds,
    )


def _nearest_distance(geoms: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Distance from each geometry to the nearest part (inf when there are no parts)."""
    out = np.full(len(geoms), np.inf)
    if len(geoms) and len(parts):
        (idx, _), dist = shapely.STRtree(parts).query_nearest(
            geoms, return_distance=True, all_matches=False
        )
        out[idx] = dist
    return out


def _inside(points: np.ndarray, parts: np.ndarray) -> np.ndarray:
    out = np.zeros(len(points), bool)
    if len(points) and len(parts):
        out[shapely.STRtree(parts).query(points, predicate="within")[0]] = True
    return out


def _overlaps_any(cells: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Whether each cell shares area with a part (touching along an edge does not count)."""
    out = np.zeros(len(cells), bool)
    if len(cells) and len(parts):
        ci, pi = shapely.STRtree(parts).query(cells, predicate="intersects")
        out[ci[~shapely.touches(cells[ci], parts[pi])]] = True
    return out


def _covered_share(cells: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Share of each cell the parts cover; the parts must not overlap each other."""
    cell_area = shapely.area(cells)
    covered = np.zeros(len(cells))
    if len(cells) and len(parts):
        ci, pi = shapely.STRtree(parts).query(cells, predicate="intersects")
        whole = shapely.contains_properly(parts[pi], cells[ci])
        np.add.at(covered, ci[whole], cell_area[ci[whole]])
        cut = ~whole
        pieces = shapely.intersection(cells[ci[cut]], parts[pi[cut]])
        np.add.at(covered, ci[cut], shapely.area(pieces))
    return np.clip(covered / cell_area, 0.0, 1.0)


def place_cells(cells: np.ndarray, region: Region, band_km: float) -> pd.DataFrame:
    """Where each cell (polygons in ``region.crs``) lies relative to the region.

    Returns per cell: ``in_region`` (centre within the region or its sea band),
    ``straddles`` (overlaps land outside the region), ``beyond_median`` (centre at sea
    and nearer other land), ``kept`` (in the region and neither of those), and for the
    kept cells ``land_share`` and ``distance_m`` (to the nearest land, 0 on land).
    """
    import pandas as pd

    n = len(cells)
    centres = shapely.centroid(cells)
    at_sea = ~_inside(centres, region.own)
    d_own = np.zeros(n)
    d_own[at_sea] = _nearest_distance(centres[at_sea], region.own)
    in_region = d_own <= band_km * 1000 + 1e-6
    straddles = np.zeros(n, bool)
    straddles[in_region] = _overlaps_any(cells[in_region], region.other)
    sea = in_region & ~straddles & at_sea
    beyond = np.zeros(n, bool)
    beyond[sea] = _nearest_distance(centres[sea], region.other) < d_own[sea]
    kept = in_region & ~straddles & ~beyond
    land = np.zeros(n)
    land[kept] = _covered_share(cells[kept], region.own)
    distance = np.zeros(n)
    off = kept & (land == 0)
    distance[off] = np.minimum(
        _nearest_distance(cells[off], region.own), _nearest_distance(cells[off], region.other)
    )
    return pd.DataFrame(
        {
            "in_region": in_region,
            "straddles": straddles,
            "beyond_median": beyond,
            "kept": kept,
            "land_share": land,
            "distance_m": distance,
        }
    )


def classify(land_share: np.ndarray) -> np.ndarray:
    """``land``, ``coastal`` or ``ocean`` for each share of a cell on land."""
    return np.where(land_share >= LAND_SHARE, "land", np.where(land_share > 0, "coastal", "ocean"))


def _kept_condition(fields_path: Path, cf: ClassFilter | None) -> str:
    """SQL condition true for the polygons the class filter keeps as fields."""
    if cf is None:
        return "TRUE"
    column = class_filter.resolve_column(fields_path, cf)
    cf.validate_against(class_filter.get_distinct_classes(fields_path, column))
    return class_filter.include_condition(cf, column)


def _load_fields(
    con: duckdb.DuckDBPyConnection, fields_path: Path, cells: np.ndarray, kept_sql: str
) -> None:
    """Tables ``_cells`` (idx, geom) and ``_fields`` (geom, kept), in the fields' CRS."""
    import pandas as pd

    geom_col = detect_geometry_column(fields_path) or "geometry"
    crs = geoparquet_crs(fields_path, geom_col)
    local = shapely.transform(cells, chip_grid.reprojector("EPSG:4326", crs))
    frame = pd.DataFrame({"idx": np.arange(len(cells)), "wkb": shapely.to_wkb(local)})
    con.register("_cells_df", frame)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _cells AS "
        "SELECT idx, ST_GeomFromWKB(wkb) AS geom FROM _cells_df"
    )
    con.unregister("_cells_df")
    xmin, ymin, xmax, ymax = shapely.total_bounds(local)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _fields AS
        SELECT "{geom_col}" AS geom, COALESCE(({kept_sql}), FALSE) AS kept
        FROM read_parquet('{sql_path(fields_path)}')
        WHERE ST_XMax("{geom_col}") >= {xmin} AND ST_XMin("{geom_col}") <= {xmax}
          AND ST_YMax("{geom_col}") >= {ymin} AND ST_YMin("{geom_col}") <= {ymax}""")


def _field_hits(
    con: duckdb.DuckDBPyConnection, fields_path: Path, cells: np.ndarray, kept_sql: str
) -> pd.DataFrame:
    """Per cell: polygons overlapping it, whether one is a kept field, and their coverage.

    The coverage (percent of the cell under any polygon) is measured only for cells
    without a kept field: those are the candidates, and they hold few polygons.
    """
    import pandas as pd

    n = len(cells)
    out = pd.DataFrame({"polygons": np.zeros(n, int), "kept_hit": False, "cover": 0.0})
    if n == 0:
        return out
    _load_fields(con, fields_path, cells, kept_sql)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _hits AS
        SELECT c.idx, count(*) AS polygons, bool_or(f.kept) AS kept_hit
        FROM _cells c JOIN _fields f ON ST_Intersects(c.geom, f.geom)
        GROUP BY c.idx""")
    cover = con.execute("""
        SELECT c.idx, 100 * ST_Area(ST_Union_Agg(ST_Intersection(c.geom, ST_MakeValid(f.geom))))
                      / ST_Area(any_value(c.geom)) AS cover
        FROM _cells c JOIN _fields f ON ST_Intersects(c.geom, f.geom)
        WHERE c.idx IN (SELECT idx FROM _hits WHERE NOT kept_hit)
        GROUP BY c.idx""").fetchdf()
    hits = con.execute("SELECT idx, polygons, kept_hit FROM _hits").fetchdf()
    out.loc[hits["idx"].to_numpy(), ["polygons", "kept_hit"]] = hits[
        ["polygons", "kept_hit"]
    ].to_numpy()
    out.loc[cover["idx"].to_numpy(), "cover"] = cover["cover"].to_numpy()
    return out


def _fetch_grid(
    con: duckdb.DuckDBPyConnection,
    bounds: tuple[float, ...],
    *,
    grid_source: str,
    km_size: float,
    min_chip_area: float | None,
) -> pd.DataFrame:
    con.execute("DROP TABLE IF EXISTS grid_table")
    field_stats.fetch_grid_cells(
        con, bounds, grid_source=grid_source, km_size=km_size, min_chip_area=min_chip_area
    )
    grid = con.execute("SELECT id, ST_AsWKB(geometry) AS wkb FROM grid_table ORDER BY id").fetchdf()
    con.execute("DROP TABLE grid_table")
    return grid


def _write_candidates(
    con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, output_path: Path
) -> Path:
    con.register("_candidates_df", frame)
    columns = ", ".join(CANDIDATE_COLUMNS)
    query = f"SELECT id, {columns}, ST_GeomFromWKB(wkb) AS geometry FROM _candidates_df ORDER BY id"
    try:
        return write_geoparquet(output_path, conn=con, query=query)
    finally:
        con.unregister("_candidates_df")


def _candidate_frame(grid: pd.DataFrame, placed: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """The kept grid rows without a kept field, with the candidate columns."""
    import pandas as pd

    kept = grid[placed["kept"].to_numpy()].reset_index(drop=True)
    kept_placed = placed[placed["kept"]].reset_index(drop=True)
    empty = ~hits["kept_hit"].to_numpy(bool)
    return pd.DataFrame(
        {
            "id": kept["id"][empty].to_numpy(),
            "background_class": classify(kept_placed["land_share"].to_numpy())[empty],
            "land_pct": np.round(100 * kept_placed["land_share"].to_numpy()[empty], 2),
            "distance_to_land_km": np.round(kept_placed["distance_m"].to_numpy()[empty] / 1000, 3),
            "source_polygons": hits["polygons"].to_numpy(int)[empty],
            "unfiltered_coverage_pct": np.round(hits["cover"].to_numpy(float)[empty], 4),
            "wkb": kept["wkb"][empty].map(bytes).to_numpy(),
        }
    )


def _connect(sources: Sequence[str]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET enable_progress_bar = false")
    ensure_spatial_loaded(con)
    if any(source.startswith("s3://") for source in sources):
        configure_source_coop_s3(con)
    return con


def find_background_candidates(
    fields_file: str | Path,
    region_units: Sequence[str] | RegionUnits,
    output_file: str | Path,
    *,
    class_filter: ClassFilter | None = None,
    band_km: float = DEFAULT_SEA_BAND_KM,
    km_size: float = field_stats.DEFAULT_CHIP_KM_SIZE,
    min_chip_area: float | None = field_stats.DEFAULT_MIN_CHIP_AREA,
    gaul_source: str = GAUL_SOURCE,
    grid_source: str = field_stats.DEFAULT_FTW_GRID_SOURCE,
) -> CandidatesResult:
    """Write the grid cells of a region that hold no field, with their class and distance.

    Args:
        fields_file: The dataset's field polygons (GeoParquet, any CRS). Either the
            source file with ``class_filter``, or a file that is already filtered
            (such as a pipeline run's ``<name>_fields_filtered.parquet``) without.
        region_units: GAUL units of the region (see :class:`RegionUnits`).
        output_file: Candidates GeoParquet to write (EPSG:4326, one row per cell).
        class_filter: Polygons outside its ``include`` classes do not count as fields.
        band_km: Width of the sea band around the region; 0 keeps cells on land.
        km_size, min_chip_area, grid_source: As for the chips stage.
        gaul_source: GAUL level-2 layer (the Source Coop copy by default).

    Raises:
        BackgroundError: If the inputs are unusable (missing file, unknown unit,
            negative band).
        ClassFilterError: If the class filter does not fit the fields file.
        SourceFetchError: If the GAUL layer cannot be read.
    """
    fields_path = Path(fields_file)
    if not fields_path.is_file():
        raise BackgroundError(f"Fields file not found: {fields_path}")
    if band_km < 0:
        raise BackgroundError(f"The sea band must be at least 0 km, got {band_km}")
    if not isinstance(region_units, RegionUnits):
        region_units = RegionUnits.parse(region_units)
    kept_sql = _kept_condition(fields_path, class_filter)
    con = _connect((gaul_source, grid_source))
    try:
        region = load_region(con, region_units, band_km=band_km, source=gaul_source)
        grid = _fetch_grid(
            con,
            _pad(region.bounds, band_km + _GRID_MARGIN_KM),
            grid_source=grid_source,
            km_size=km_size,
            min_chip_area=min_chip_area,
        )
        lonlat = shapely.from_wkb(grid["wkb"].map(bytes).to_numpy())
        placed = place_cells(
            shapely.transform(lonlat, chip_grid.reprojector("EPSG:4326", region.crs)),
            region,
            band_km,
        )
        kept = placed["kept"].to_numpy()
        logger.info(f"Grid cells in the region: {int(kept.sum()):,} of {len(grid):,} fetched")
        hits = _field_hits(con, fields_path, lonlat[kept], kept_sql)
        frame = _candidate_frame(grid, placed, hits)
        output_path = _write_candidates(con, frame, Path(output_file))
    finally:
        con.close()
    return CandidatesResult(
        output_path=output_path,
        grid_cells=len(grid),
        in_region=int(placed["in_region"].sum()),
        straddlers=int(placed["straddles"].sum()),
        beyond_median=int(placed["beyond_median"].sum()),
        with_field=int(hits["kept_hit"].sum()),
        candidates={c: int((frame["background_class"] == c).sum()) for c in CLASSES},
        class_filter_catch=int((frame["source_polygons"] > 0).sum()),
    )
