"""Identify chips lying on the edge of a labelled cluster.

Source label collections are sampled as separate blocks, and labelling stops at a
block edge without following the chip grid. A chip straddling that edge is only
partly labelled: its unlabelled side rasterises to the background class, so real
fields are recorded as "not a field". Such chips have to go.

The labelled region is estimated from the chips that hold fields, on the chip lattice:
every labelled chip is grown by half of ``gap_chips`` on each side, which bridges gaps
of up to ``gap_chips``, and enclosed holes (lakes, forests, towns) are filled so
they never register as edges. A chip is a border chip when its 3x3 neighbourhood, grown
by the same half gap, is not inside that region; this is the morphological closing of
the labelled chips followed by an erosion by one chip.

Each chip is grown by scaling it about its own centroid, so the test follows the grid's
own shape and rotation at every latitude, and a chip's fate depends only on the chips
around it, never on the rest of the dataset. A piece under half a chip (a cell cut at a
UTM zone line, kept when the minimum chip area filter is off) is grown as an upright box
of a full chip around it instead, so it cannot slip through the test by being small.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import duckdb

__all__ = [
    "DEFAULT_BORDER_GAP_CHIPS",
    "BorderChipResult",
    "find_border_chips",
]

# Widest unlabelled gap, in chips, that still counts as interior; wider gaps are edges.
DEFAULT_BORDER_GAP_CHIPS = 2


@dataclass
class BorderChipResult:
    """Chips on a cluster edge, and how many clusters were found."""

    border_rowids: list[int]
    cluster_count: int

    @property
    def border_count(self) -> int:
        return len(self.border_rowids)


# Slack, in chips, that keeps the tests off exact coincidences between chip edges. A gap
# of up to gap_chips is bridged (the seams the minimum chip area filter leaves along a
# UTM zone line are just under two chips wide), and the grown neighbourhood stops short
# of the far edge of the outermost grown chips. Gaps on the lattice are whole chips, so
# any slack well under half a chip gives the same answer there.
_GAP_SLACK = 0.05
_EDGE_SLACK = 0.1

# Metres per degree of latitude, to turn a chip size in metres into degrees.
_M_PER_DEG = 111_320.0


def _looks_geographic(conn: duckdb.DuckDBPyConnection, table: str, geom_col: str) -> bool:
    """Whether every chip lies within lon/lat ranges (a projected grid is far outside)."""
    xmax, ymax = conn.execute(f"""
        SELECT MAX(GREATEST(ABS(ST_XMin("{geom_col}")), ABS(ST_XMax("{geom_col}")))),
               MAX(GREATEST(ABS(ST_YMin("{geom_col}")), ABS(ST_YMax("{geom_col}"))))
        FROM "{table}"
    """).fetchone()
    return (xmax or 0) <= 180 and (ymax or 0) <= 90


def _grown(factor: float) -> str:
    """SQL growing a row of ``_border_chips`` to ``factor`` chips across.

    A chip is scaled about its centroid, which keeps the shape and rotation of the
    grid; a piece under half a chip becomes an upright box of a full chip instead.
    Gaps next to such pieces are measured from that box, so they are bridged up to
    about half a chip more or less than ``gap_chips``.
    """
    half_x, half_y = f"({factor} * nom / 2 / xs)", f"({factor} * nom / 2)"
    return f"""CASE WHEN NOT piece
        THEN ST_Affine(g, {factor}, 0, 0, {factor}, cx * (1 - {factor}), cy * (1 - {factor}))
        ELSE ST_MakeEnvelope(mx - {half_x}, my - {half_y}, mx + {half_x}, my + {half_y})
        END"""


def _create_border_chips(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    geom_col: str,
    coverage_col: str,
    rowid_col: str,
    geographic: bool,
    chip_size_m: float | None,
) -> None:
    """Copy each chip's key, coverage and geometry into ``_border_chips``, with the
    measures ``_grown`` needs: centroid, bbox centre, the cosine-of-latitude x scale,
    the nominal chip size in y units and whether the chip is a piece under half of it.
    """
    g = f'"{geom_col}"'
    x_scale = f"COS(RADIANS(ST_Y(ST_Centroid({g}))))" if geographic else "1.0"
    # Without a nominal size, a chip's larger extent stands in for it.
    nominal = "GREATEST(w * xs, h)"
    if chip_size_m:
        nominal = str(chip_size_m / _M_PER_DEG if geographic else chip_size_m)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _border_chips AS
        WITH m AS (
            SELECT
                "{rowid_col}" AS key, "{coverage_col}" AS cov, {g} AS g,
                ST_X(ST_Centroid({g})) AS cx, ST_Y(ST_Centroid({g})) AS cy,
                (ST_XMin({g}) + ST_XMax({g})) / 2 AS mx,
                (ST_YMin({g}) + ST_YMax({g})) / 2 AS my,
                ST_XMax({g}) - ST_XMin({g}) AS w,
                ST_YMax({g}) - ST_YMin({g}) AS h,
                ST_Area({g}) AS area,
                {x_scale} AS xs
            FROM "{table}"
        ), n AS (SELECT *, {nominal} AS nom FROM m)
        SELECT *, area * xs < 0.5 * nom * nom AS piece FROM n
    """)


def find_border_chips(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    geom_col: str,
    coverage_col: str,
    *,
    gap_chips: int = DEFAULT_BORDER_GAP_CHIPS,
    rowid_col: str = "rowid",
    geographic: bool | None = None,
    chip_size_m: float | None = None,
) -> BorderChipResult:
    """Find chips on the edge of any labelled cluster.

    Args:
        conn: DuckDB connection with the spatial extension loaded
        table: Table holding one row per chip
        geom_col: Chip geometry column
        coverage_col: Field coverage column; chips above zero define the labelled region
        gap_chips: Widest unlabelled gap, in chips, that still counts as interior; wider
            gaps are cluster edges
        rowid_col: Column identifying a row, returned in ``border_rowids``. Pass a stable
            column when rows are later deleted by these values: a checkpoint after
            earlier deletes can renumber ``rowid``.
        geographic: Whether the chips are in lon/lat degrees; None guesses from the
            coordinates
        chip_size_m: Edge of a full chip on the ground in metres (projected units for a
            projected table). Chips under half of it are grown as a full chip; None
            compares each chip with its own larger extent, which assumes square chips

    Raises:
        ValueError: If ``gap_chips`` is negative
    """
    if gap_chips < 0:
        raise ValueError(f"gap_chips must be 0 or greater, got {gap_chips}")

    occupied = conn.execute(
        f'SELECT COUNT(*) FROM "{table}" WHERE "{coverage_col}" > 0'
    ).fetchone()[0]
    if occupied == 0:
        return BorderChipResult(border_rowids=[], cluster_count=0)

    if geographic is None:
        geographic = _looks_geographic(conn, table, geom_col)
    _create_border_chips(conn, table, geom_col, coverage_col, rowid_col, geographic, chip_size_m)

    # Growing a chip by half the gap on each side makes it 1 + gap chips across.
    reach = gap_chips + _GAP_SLACK if gap_chips else 0.0
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _border_region AS
        WITH grown AS (
            SELECT ST_Union_Agg({_grown(1 + reach)}) AS geom
            FROM _border_chips WHERE cov > 0
        ), parts AS (
            SELECT UNNEST(ST_Dump(geom)).geom AS geom FROM grown
        )
        SELECT ST_MakePolygon(ST_ExteriorRing(geom)) AS geom FROM parts
    """)

    cluster_count = conn.execute("SELECT COUNT(*) FROM _border_region").fetchone()[0]

    # The 3x3 neighbourhood grown by half the gap: 3 + gap chips across. Chips with no
    # fields are outside every cluster, so they fail this test too and are dropped
    # along with the edges.
    rows = conn.execute(f"""
        WITH c AS (SELECT key, {_grown(3 + reach - _EDGE_SLACK)} AS hood FROM _border_chips)
        SELECT key FROM c
        WHERE NOT EXISTS (SELECT 1 FROM _border_region r WHERE ST_Within(c.hood, r.geom))
    """).fetchall()

    conn.execute("DROP TABLE IF EXISTS _border_region")
    conn.execute("DROP TABLE IF EXISTS _border_chips")

    return BorderChipResult(
        border_rowids=[row[0] for row in rows],
        cluster_count=cluster_count,
    )
