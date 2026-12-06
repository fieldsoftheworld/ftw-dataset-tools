"""Generate the FTW grid from MGRS math instead of fetching it.

The published FTW grid on Source Coop is built by ``create-ftw-grid`` from a 1 km MGRS
grid. This module computes the same 2 km cells directly: each cell is a square on the
2 km lattice of its UTM zone (aligned with the MGRS 100 km squares), drawn with a vertex
every kilometre like the published grid, and clipped to its grid zone designator (GZD) in
lon/lat. A square crossing a latitude-band line becomes one piece per band and a square
crossing a zone line belongs to the zone whose lattice it is on, as in the published
grid. The Norway (31V/32V) and Svalbard (31X-37X) zone exceptions are applied.

Generating the grid makes the source data's defects go away: some published GZD files
carry another GZD's cells under their own code (e.g. 33W cells as ftw-33C...). Based on
fieldsoftheworld/ftw-dataset-tools#18 by calebrob6.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import shapely
from pyproj import Transformer

from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    import duckdb

logger = get_logger(__name__)

__all__ = [
    "DYNAMIC_GRID_SOURCE",
    "InvalidGZDError",
    "generate_ftw_grid",
    "gzd_extent",
    "gzds_for_bounds",
    "load_dynamic_grid",
    "square_letters",
]

# grid_source value that selects the generated grid instead of a remote one.
DYNAMIC_GRID_SOURCE = "dynamic"

CELL_M = 2000
SQUARE_M = 100_000
# Vertex spacing along cell edges, as in the published grid (a 1 km MGRS cell per corner).
EDGE_STEP_M = 1000
# GZD outlines are drawn in UTM, where meridians and parallels curve, with a vertex every
# 1/512 degree as in the published grid; the chords stay well under a millimetre off.
_GZD_EDGE_STEP_DEG = 1 / 512
# Cells this close (degrees, about 10 cm) to a GZD edge are clipped against it.
_EDGE_MARGIN_DEG = 1e-6
# Pieces smaller than this (m2) are rounding noise where a lattice line falls on a GZD
# edge (the equator), not part of the GZD.
_MIN_PIECE_M2 = 0.01
_COLLECTION = 7

# MGRS latitude bands, south to north (no I or O); X is 12 degrees tall.
BANDS = "CDEFGHJKLMNPQRSTUVWX"
# 100 km square column letters, by zone set (zone % 3 == 1, 2, 0), for eastings 100-900 km.
_COLUMN_SETS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
# 100 km square row letters, repeating every 2,000 km; even zones start 5 letters on.
_ROW_LETTERS = "ABCDEFGHJKLMNPQRSTUV"
# GZDs whose lon/lat extent departs from the 6 degree zones: Norway and Svalbard.
_ZONE_EXCEPTIONS: dict[str, tuple[float, float]] = {
    "31V": (0.0, 3.0),
    "32V": (3.0, 12.0),
    "31X": (0.0, 9.0),
    "33X": (9.0, 21.0),
    "35X": (21.0, 33.0),
    "37X": (33.0, 42.0),
}
_MISSING_GZDS = frozenset({"32X", "34X", "36X"})


# Columns of the generated grid, as in the published one (geometry as lon/lat WKB).
# 64-bit offsets: the cells over a continent-wide bbox (GloCAB's fields span 166 degrees of
# longitude) hold more than 2 GiB of WKB, which 32-bit offsets cannot address once the
# sort concatenates the GZDs' tables.
GRID_SCHEMA = pa.schema(
    [
        ("gzd", pa.large_string()),
        ("mgrs_10km", pa.large_string()),
        ("id", pa.large_string()),
        ("geometry", pa.large_binary()),
        (
            "bbox",
            pa.struct([(k, pa.float64()) for k in ("xmin", "ymin", "xmax", "ymax")]),
        ),
    ]
)


class InvalidGZDError(ValueError):
    """A grid zone designator that does not exist (bad zone or band, or 32X/34X/36X)."""

    def __init__(self, gzd: str) -> None:
        super().__init__(
            f"{gzd!r} is not an MGRS grid zone designator (zone 1-60 and band C-X without "
            "I or O; 32X, 34X and 36X do not exist)"
        )
        self.gzd = gzd


def _parse_gzd(gzd: str) -> tuple[int, str]:
    """Zone and band of a GZD, given in any case and with or without a leading zero."""
    text = gzd.strip().upper()
    zone_text, band = text[:-1], text[-1:]
    if not zone_text.isdigit() or not band or band not in BANDS:
        raise InvalidGZDError(gzd)
    zone = int(zone_text)
    if not 1 <= zone <= 60 or f"{zone:02d}{band}" in _MISSING_GZDS:
        raise InvalidGZDError(gzd)
    return zone, band


def gzd_extent(gzd: str) -> tuple[float, float, float, float]:
    """A GZD's lon/lat box (west, south, east, north), with the Norway/Svalbard exceptions.

    Raises:
        InvalidGZDError: If ``gzd`` does not exist.
    """
    zone, band = _parse_gzd(gzd)
    south = -80.0 + 8.0 * BANDS.index(band)
    north = 84.0 if band == "X" else south + 8.0
    west, east = _ZONE_EXCEPTIONS.get(
        f"{zone:02d}{band}", (-180.0 + 6.0 * (zone - 1), -174.0 + 6.0 * (zone - 1))
    )
    return west, south, east, north


def _all_gzds() -> list[str]:
    return [
        f"{zone:02d}{band}"
        for zone in range(1, 61)
        for band in BANDS
        if f"{zone:02d}{band}" not in _MISSING_GZDS
    ]


def gzds_for_bounds(bounds: tuple[float, float, float, float]) -> list[str]:
    """The GZDs whose extent overlaps lon/lat ``bounds`` (touching counts)."""
    xmin, ymin, xmax, ymax = bounds
    result = []
    for gzd in _all_gzds():
        west, south, east, north = gzd_extent(gzd)
        if west <= xmax and east >= xmin and south <= ymax and north >= ymin:
            result.append(gzd)
    return result


def _utm_epsg(zone: int, band: str) -> int:
    return (32600 if band >= "N" else 32700) + zone


def square_letters(zone: int, easting: np.ndarray, northing: np.ndarray) -> np.ndarray:
    """The MGRS 100 km square letters (e.g. ``"XF"``) at UTM metres, for one zone.

    WGS84 lettering ("AA" scheme). ``northing`` includes the southern false northing.
    """
    columns = np.array(list(_COLUMN_SETS[(zone - 1) % 3]))
    rows = np.array(list(_ROW_LETTERS))
    col_index = np.asarray(easting, dtype=np.int64) // SQUARE_M - 1
    row_index = (
        np.asarray(northing, dtype=np.int64) // SQUARE_M + (5 if zone % 2 == 0 else 0)
    ) % 20
    return np.char.add(columns[col_index], rows[row_index])


def _box_ring(
    extent: tuple[float, float, float, float], n_lon: int, n_lat: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lon/lat of a closed ring round a box, with n_lon and n_lat segments per edge."""
    west, south, east, north = extent
    lons = np.linspace(west, east, n_lon + 1)
    lats = np.linspace(south, north, n_lat + 1)
    lon = np.concatenate([lons[:-1], np.full(n_lat, east), lons[:0:-1], np.full(n_lat + 1, west)])
    lat = np.concatenate([np.full(n_lon, south), lats[:-1], np.full(n_lon, north), lats[::-1]])
    return lon, lat


def _utm_window(
    extent: tuple[float, float, float, float], to_utm: Transformer
) -> tuple[int, int, int, int]:
    """Lattice cell index range (columns, rows) covering a lon/lat box in a UTM zone.

    The box edges are curves in UTM, so they are densified before taking the extremes,
    and the range is grown by a cell on every side for what densifying misses.
    """
    x, y = to_utm.transform(*_box_ring(extent, 64, 64))
    return (
        math.floor(np.min(x) / CELL_M) - 1,
        math.ceil(np.max(x) / CELL_M) + 1,
        math.floor(np.min(y) / CELL_M) - 1,
        math.ceil(np.max(y) / CELL_M) + 1,
    )


def _cell_rings(x0: np.ndarray, y0: np.ndarray) -> np.ndarray:
    """UTM rings of the cells with south-west corners (x0, y0), a vertex every EDGE_STEP_M.

    Counter-clockwise from the south-west corner, shape (cells, vertices, 2).
    """
    steps = CELL_M // EDGE_STEP_M
    f = np.arange(steps) * EDGE_STEP_M
    full = np.full(steps, CELL_M)
    zero = np.zeros(steps)
    dx = np.concatenate([f, full, CELL_M - f, zero, [0]])
    dy = np.concatenate([zero, f, full, CELL_M - f, [0]])
    x0 = np.asarray(x0, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    return np.stack([x0[:, None] + dx[None, :], y0[:, None] + dy[None, :]], axis=-1)


def _lattice_corners(
    zone: int, band: str, window: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """South-west UTM corners of the lattice cells that may overlap a lon/lat ``window``."""
    to_utm = Transformer.from_crs(4326, _utm_epsg(zone, band), always_xy=True)
    c0, c1, r0, r1 = _utm_window(window, to_utm)
    cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1), indexing="ij")
    x0 = cols.ravel() * CELL_M
    y0 = rows.ravel() * CELL_M
    # Squares are lettered for eastings 100-900 km only; no GZD reaches past them.
    inside = (x0 >= SQUARE_M) & (x0 < 9 * SQUARE_M)
    return x0[inside], y0[inside]


def _to_lonlat(geoms: np.ndarray, zone: int, band: str) -> np.ndarray:
    """UTM geometries of a zone in lon/lat, kept on the zone's side of the antimeridian."""
    to_lonlat = Transformer.from_crs(_utm_epsg(zone, band), 4326, always_xy=True)
    meridian = -183.0 + 6.0 * zone

    def apply(xy: np.ndarray) -> np.ndarray:
        lon, lat = to_lonlat.transform(xy[:, 0], xy[:, 1])
        return np.column_stack([(lon - meridian + 180.0) % 360.0 - 180.0 + meridian, lat])

    return shapely.transform(geoms, apply)


def _polygonal(geoms: np.ndarray) -> np.ndarray:
    """Overlay results without the lines and points left where shapes only touch."""
    out = geoms.copy()
    for i in np.flatnonzero(shapely.get_type_id(geoms) == _COLLECTION):
        parts = [p for p in shapely.get_parts(geoms[i]) if shapely.area(p) > 0]
        out[i] = shapely.union_all(parts) if parts else shapely.Polygon()
    return out


def _clip_to_gzd(
    gzd: str, x0: np.ndarray, y0: np.ndarray, cells: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's part inside its GZD, and whether that part is more than rounding noise.

    Cells near a GZD edge are clipped in UTM, against the GZD outline drawn with a vertex
    every 1/512 degree, so a piece's sides stay on the cell's UTM square (clipping in
    lon/lat would bow them out by millimetres and widen the chip's raster by a pixel).
    ``cells`` are the lon/lat cell polygons; those wholly inside are returned as they are.
    """
    zone, band = _parse_gzd(gzd)
    west, south, east, north = gzd_extent(gzd)
    m = _EDGE_MARGIN_DEG
    inner = shapely.box(west + m, south + m, east - m, north - m)
    shapely.prepare(inner)
    edge = ~shapely.contains_properly(inner, cells)
    clipped = cells.copy()
    keep = np.ones(len(cells), dtype=bool)
    if not edge.any():
        return clipped, keep
    n_lon = round((east - west) / _GZD_EDGE_STEP_DEG)
    n_lat = round((north - south) / _GZD_EDGE_STEP_DEG)
    to_utm = Transformer.from_crs(4326, _utm_epsg(zone, band), always_xy=True)
    outline = shapely.Polygon(
        np.column_stack(to_utm.transform(*_box_ring((west, south, east, north), n_lon, n_lat)))
    )
    shapely.prepare(outline)
    pieces = _polygonal(
        shapely.intersection(shapely.polygons(_cell_rings(x0[edge], y0[edge])), outline)
    )
    keep[edge] = shapely.area(pieces) >= _MIN_PIECE_M2
    clipped[edge] = _to_lonlat(pieces, zone, band)
    return clipped, keep


def _overlaps(geoms: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Whether each geometry's bbox overlaps ``bounds`` (touching counts), as the remote fetch."""
    b = shapely.bounds(geoms)
    return (
        (b[:, 0] <= bounds[2])
        & (b[:, 2] >= bounds[0])
        & (b[:, 1] <= bounds[3])
        & (b[:, 3] >= bounds[1])
    )


def _gzd_cells(gzd: str, bounds: tuple[float, float, float, float] | None) -> pa.Table | None:
    """The cells of one GZD overlapping lon/lat ``bounds`` (all of them for None)."""
    zone, band = _parse_gzd(gzd)
    extent = gzd_extent(gzd)
    window = extent
    if bounds is not None:
        window = (
            max(extent[0], bounds[0]),
            max(extent[1], bounds[1]),
            min(extent[2], bounds[2]),
            min(extent[3], bounds[3]),
        )
        if window[0] > window[2] or window[1] > window[3]:
            return None
    x0, y0 = _lattice_corners(zone, band, window)
    cells = _to_lonlat(shapely.polygons(_cell_rings(x0, y0)), zone, band)
    m = _EDGE_MARGIN_DEG
    near = _overlaps(cells, (window[0] - m, window[1] - m, window[2] + m, window[3] + m))
    cells, x0, y0 = cells[near], x0[near], y0[near]
    clipped, keep = _clip_to_gzd(gzd, x0, y0, cells)
    if bounds is not None:
        keep &= _overlaps(clipped, bounds)
    if not keep.any():
        return None
    return _cells_table(gzd, zone, clipped[keep], x0[keep], y0[keep])


def _cells_table(
    gzd: str, zone: int, geoms: np.ndarray, x0: np.ndarray, y0: np.ndarray
) -> pa.Table:
    """The published grid's columns for cells with south-west corners (x0, y0)."""
    prefix = np.char.add(gzd, square_letters(zone, x0, y0))
    east_km = (x0 % SQUARE_M) // 1000
    north_km = (y0 % SQUARE_M) // 1000
    digits = np.char.add(
        np.char.zfill(east_km.astype(str), 2), np.char.zfill(north_km.astype(str), 2)
    )
    tenkm = np.char.add(
        np.char.add(prefix, (east_km // 10).astype(str)), (north_km // 10).astype(str)
    )
    b = shapely.bounds(geoms)
    bbox = pa.StructArray.from_arrays(
        [pa.array(b[:, i], pa.float64()) for i in range(4)],
        names=["xmin", "ymin", "xmax", "ymax"],
    )
    return pa.table(
        [
            pa.array(np.full(len(geoms), gzd), pa.large_string()),
            pa.array(tenkm, pa.large_string()),
            pa.array(np.char.add("ftw-", np.char.add(prefix, digits)), pa.large_string()),
            pa.array(shapely.to_wkb(geoms), pa.large_binary()),
            bbox,
        ],
        schema=GRID_SCHEMA,
    )


def generate_ftw_grid(
    bounds: tuple[float, float, float, float] | None = None,
    gzds: list[str] | None = None,
) -> pa.Table:
    """Generate the 2 km FTW grid cells overlapping lon/lat ``bounds`` or in ``gzds``.

    Returns a table with the published grid's columns (``gzd``, ``mgrs_10km``, ``id``,
    ``geometry`` as WKB in lon/lat, ``bbox``), ordered by GZD and id. With both
    arguments, only cells of ``gzds`` overlapping ``bounds``; with neither, the world.

    Raises:
        InvalidGZDError: If a GZD in ``gzds`` does not exist.
    """
    if gzds is None:
        gzds = gzds_for_bounds(bounds) if bounds is not None else _all_gzds()
    canonical = sorted({"{:02d}{}".format(*_parse_gzd(g)) for g in gzds})
    tables = [t for t in (_gzd_cells(g, bounds) for g in canonical) if t is not None]
    if not tables:
        return GRID_SCHEMA.empty_table()
    table = pa.concat_tables(tables)
    return table.sort_by([("gzd", "ascending"), ("id", "ascending")])


def load_dynamic_grid(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    bounds: tuple[float, float, float, float],
) -> int:
    """Create ``table`` in DuckDB with the generated cells overlapping ``bounds``.

    The table has the remote grid's columns, with a GEOMETRY column. Returns its row count.
    """
    cells = generate_ftw_grid(bounds)
    logger.info(f"Generated {len(cells):,} FTW grid cells")
    conn.register("_dynamic_cells", cells)
    conn.execute(f"""
        CREATE TABLE "{table}" AS
        SELECT gzd, mgrs_10km, id, ST_GeomFromWKB(geometry) AS geometry, bbox
        FROM _dynamic_cells
    """)
    conn.unregister("_dynamic_cells")
    return len(cells)
