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

Each chip is grown about its own centroid in its own size, so the test holds in lon/lat
at every latitude, and a chip's fate depends only on the chips around it, never on the
rest of the dataset.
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

# How wide an unlabelled gap must be, in chips, before it counts as a cluster edge.
DEFAULT_BORDER_GAP_CHIPS = 2


@dataclass
class BorderChipResult:
    """Chips on a cluster edge, and how many clusters were found."""

    border_rowids: list[int]
    cluster_count: int

    @property
    def border_count(self) -> int:
        return len(self.border_rowids)


# Slack, in chips, that keeps the tests off exact coincidences between chip edges, and
# covers chips the minimum chip area filter let through up to 0.5% short, which grow
# that much less. A gap of up to gap_chips is bridged (the seams that filter leaves
# along a UTM zone line are just under two chips wide), and the grown neighbourhood
# stops short of the far edge of the outermost grown chips. Gaps on the lattice are
# whole chips, so any slack well under half a chip gives the same answer there.
_GAP_SLACK = 0.05
_EDGE_SLACK = 0.1


def _grown(geom: str, factor: float) -> str:
    """SQL for ``geom`` scaled by ``factor`` about its own centroid."""
    centroid = f"ST_Centroid({geom})"
    return (
        f"ST_Affine({geom}, {factor}, 0, 0, {factor}, "
        f"ST_X({centroid}) * {1 - factor}, ST_Y({centroid}) * {1 - factor})"
    )


def find_border_chips(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    geom_col: str,
    coverage_col: str,
    *,
    gap_chips: int = DEFAULT_BORDER_GAP_CHIPS,
    rowid_col: str = "rowid",
) -> BorderChipResult:
    """Find chips on the edge of any labelled cluster.

    Args:
        conn: DuckDB connection with the spatial extension loaded
        table: Table holding one row per chip
        geom_col: Chip geometry column
        coverage_col: Field coverage column; chips above zero define the labelled region
        gap_chips: How wide an unlabelled gap must be, in chips, to count as a cluster edge
        rowid_col: Expression identifying a row, returned in ``border_rowids``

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

    # Growing a chip by half the gap on each side scales it by 1 + gap about its centre.
    reach = gap_chips + _GAP_SLACK if gap_chips else 0.0
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _border_region AS
        WITH grown AS (
            SELECT ST_Union_Agg({_grown(f'"{geom_col}"', 1 + reach)}) AS geom
            FROM "{table}"
            WHERE "{coverage_col}" > 0
        ), parts AS (
            SELECT UNNEST(ST_Dump(geom)).geom AS geom FROM grown
        )
        SELECT ST_MakePolygon(ST_ExteriorRing(geom)) AS geom FROM parts
    """)

    cluster_count = conn.execute("SELECT COUNT(*) FROM _border_region").fetchone()[0]

    # The 3x3 neighbourhood grown by half the gap: 3 + gap chips across. Chips with no
    # fields are outside every cluster, so they fail this test too and are dropped
    # along with the edges.
    neighbourhood = _grown(f'c."{geom_col}"', 3 + reach - _EDGE_SLACK)
    rows = conn.execute(f"""
        SELECT c."{rowid_col}"
        FROM "{table}" c
        WHERE NOT EXISTS (
            SELECT 1 FROM _border_region r
            WHERE ST_Within({neighbourhood}, r.geom)
        )
    """).fetchall()

    conn.execute("DROP TABLE IF EXISTS _border_region")

    return BorderChipResult(
        border_rowids=[row[0] for row in rows],
        cluster_count=cluster_count,
    )
