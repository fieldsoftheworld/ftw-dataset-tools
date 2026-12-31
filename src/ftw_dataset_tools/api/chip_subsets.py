"""Nested training subsets of a chips table, as ranks within each split.

``chip_subsets`` adds, per (dataset, id) row of a chips table, the ``continent`` of its
country and seven rank columns. A subset of ``n`` chips of a split is the rows of that split
with ``rank < n``, so subsets are nested: the 10k subset is part of the 30k one, and so on.

Columns (a rank is 0-based within the row's ``split_admin2_v1`` split, so each split is
ranked on its own; null where the row is outside the variant's pool):

- ``subset_random_rank``: random order, open licenses only.
- ``subset_country_open_rank``, ``subset_country_all_rank``: equal numbers of chips per country
  (``admin0_iso3``), until a country runs out. A null country is not a stratum (see rule 3).
- ``subset_climate_open_rank``, ``subset_climate_all_rank``: the same per Koppen-Geiger zone
  (``climate_zone``; null is not a stratum).
- ``subset_landcover_open_rank``: the same per share of crops, ``landcover_crops_pct``
  in 0-25, 25-50, 50-75 and 75-100 (the lower bound belongs to the bin, 100 to the last; null
  is not a stratum).

- ``subset_diversity_open_rank`` (only when the chips table has ``aef_cluster``, from
  ``chips-clusters``): equal numbers of chips per AlphaEarth embedding cluster. A location's
  stratum is the cluster of its round-1 row, so repeat years of a location inherit it; a null
  cluster is not a stratum (see rule 3).

"Open" is ``license_category`` in ``OPEN_LICENSES`` (public-domain and attribution); the
``*_open_rank`` columns and the random rank are null for the other licenses, the ``*_all_rank``
columns rank every row.

Rules, applied per variant and split:

1. **Locations first.** A location is a chip ``id``: it appears once per dataset (year). Each
   location's rows are ordered by the hash below. The first row of every location is in round
   1, the second in round 2, and so on, and every row of a round is ranked before any row of
   the next: a subset holds a second year of a location only once every location of the
   pool has a chip in it. The year of a location is chosen by hash.
2. **Hash.** The first 16 hex digits of ``sha256("<strategy>:<dataset>:<id>")``, where
   ``strategy`` is the column's middle part (``random``, ``country_open``, ``country_all``,
   ``climate_open``, ``climate_all``, ``landcover_open``); ordered as a string, ties broken
   by (dataset, id). Rerunning on the same table gives the same ranks, whatever its row order.
3. **Two streams.** In a round, background chips (``background`` true) and field chips are
   ordered separately: by (index within stratum, hash), where the index counts the stratum's
   rows of that stream in hash order. This is round-robin over strata, so every prefix holds
   equal numbers per stratum until a stratum runs out. ``random`` has a single stratum. Rows
   whose stratum key is null (no country, no climate zone, no crops share) are not a stratum:
   within their stream and round they come after every row with a key, ordered by hash, so
   they enter a subset only once the strata of their round have run out. A stream whose keys
   are all null is ranked by hash alone.
4. **Background share.** The two streams of a round are merged so that position ``k`` of the
   split (0-based) is a background chip where ``round(0.11 * (k + 1))`` (halves up) exceeds
   ``round(0.11 * k)``, and a field chip elsewhere: every prefix of ``n`` chips holds
   ``round(0.11 * n)`` background chips, within half a chip. A stream that runs out in a
   round leaves the other to continue, and a share lost that way is not made up later.

``continent`` is the UN M49 region of ``admin0_iso3`` from ``data/continents.csv`` (Africa,
Americas, Asia, Europe, Oceania; Antarctica for ATA), null for a null or unknown code. The file
was built from the UN Statistics Division's "Standard country or area codes for statistical
use (M49)" overview, https://unstats.un.org/unsd/methodology/m49/overview/, retrieved
2026-12-13 (``source`` = ``m49``; ``subregion`` is M49's sub-region). Codes the chips table
can carry that M49 does not list were added by hand (``source`` = ``ftwd``): ATA (Antarctica),
TWN (Asia), XKX (Kosovo, Europe) and the Natural Earth codes xAP and xJK (Asia).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from ftw_dataset_tools.api.chips_io import parquet_columns
from ftw_dataset_tools.api.geo import sql_path
from ftw_dataset_tools.api.logging_config import get_logger

__all__ = [
    "BACKGROUND_PERCENT",
    "CONTINENT_COLUMN",
    "OPEN_LICENSES",
    "OUTPUT_COLUMNS",
    "RANK_COLUMNS",
    "ROUND_ONE_COLUMNS",
    "ROUND_ONE_STRATEGY",
    "STRATEGIES",
    "ChipSubsetsError",
    "chip_subsets",
    "round_one_rows",
    "write_chip_subsets",
]

logger = get_logger(__name__)

OPEN_LICENSES = ("public-domain", "attribution")
#: Background chips are this many percent of every prefix of a subset.
BACKGROUND_PERCENT = 11
CONTINENT_COLUMN = "continent"
SPLIT_COLUMN = "split_admin2_v1"
REQUIRED_COLUMNS = (
    "dataset",
    "id",
    SPLIT_COLUMN,
    "license_category",
    "admin0_iso3",
    "climate_zone",
    "landcover_crops_pct",
)
CROPS_BINS = (25, 50, 75)


@dataclass(frozen=True)
class Strategy:
    """One rank column: its name in the hash, its pool and how it stratifies."""

    name: str
    open_only: bool
    stratum: str  # SQL over the chips table's columns
    #: Rows of a location take the stratum of its round-1 row (the others' own is ignored).
    inherit: bool = False

    @property
    def column(self) -> str:
        return f"subset_{self.name}_rank"


def _crops_bin() -> str:
    whens = " ".join(
        f"WHEN landcover_crops_pct < {edge} THEN {i}" for i, edge in enumerate(CROPS_BINS)
    )
    return f"CASE WHEN landcover_crops_pct IS NULL OR isnan(landcover_crops_pct) THEN NULL {whens} ELSE {len(CROPS_BINS)} END"


STRATEGIES = (
    Strategy("random", True, "0"),
    Strategy("country_open", True, "admin0_iso3"),
    Strategy("country_all", False, "admin0_iso3"),
    Strategy("climate_open", True, "climate_zone"),
    Strategy("climate_all", False, "climate_zone"),
    Strategy("landcover_open", True, _crops_bin()),
)
#: Computed only when the chips table has an ``aef_cluster`` column. Round 1 of a location is
#: its first open row in hash order, and the later rows take its cluster.
DIVERSITY = Strategy("diversity_open", True, "aef_cluster", inherit=True)
CLUSTER_COLUMN = "aef_cluster"
RANK_COLUMNS = tuple(s.column for s in STRATEGIES)
OUTPUT_COLUMNS = ("dataset", "id", CONTINENT_COLUMN, *RANK_COLUMNS)
DIVERSITY_COLUMN = DIVERSITY.column


class ChipSubsetsError(Exception):
    """The chips table lacks a column or has duplicate (dataset, id) rows."""


def _check(
    con: duckdb.DuckDBPyConnection, source: str, required: tuple[str, ...] = REQUIRED_COLUMNS
) -> None:
    columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
    missing = [c for c in required if c not in columns]
    if missing:
        raise ChipSubsetsError(f"The chips table has no {', '.join(missing)} column")
    dupes = con.execute(
        f"SELECT count(*) FROM (SELECT 1 FROM {source} GROUP BY dataset, id HAVING count(*) > 1)"
    ).fetchone()[0]
    if dupes:
        raise ChipSubsetsError(f"The chips table has {dupes:,} duplicate (dataset, id) rows")
    no_split = con.execute(
        f"SELECT count(*) FROM {source} WHERE {SPLIT_COLUMN} IS NULL"
    ).fetchone()[0]
    if no_split:
        raise ChipSubsetsError(f"The chips table has {no_split:,} rows without a {SPLIT_COLUMN}")


def _col(name: str, columns: set[str], missing: str) -> str:
    return name if name in columns else missing


def _base(con: duckdb.DuckDBPyConnection, source: str) -> None:
    """Create ``subset_base``, the columns the ranks need."""
    columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
    background = "coalesce(background, false)" if "background" in columns else "false"
    open_list = ", ".join(f"'{lic}'" for lic in OPEN_LICENSES)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE subset_base AS
        SELECT dataset, id, {SPLIT_COLUMN} AS split, {background} AS is_bg,
               coalesce(license_category IN ({open_list}), false) AS is_open,
               {_col("admin0_iso3", columns, "NULL::VARCHAR")}::VARCHAR AS admin0_iso3,
               {_col("climate_zone", columns, "NULL::VARCHAR")}::VARCHAR AS climate_zone,
               {_col("landcover_crops_pct", columns, "NULL::DOUBLE")} AS landcover_crops_pct,
               {_col(CLUSTER_COLUMN, columns, "NULL::INTEGER")}::INTEGER AS aef_cluster
        FROM {source}
    """)


def _pool_rounds_cte(strategy: Strategy) -> str:
    """The ``pool`` and ``rounds`` CTEs of one variant: its rows, each with its round.

    Shared by the ranks and by :func:`round_one_rows`, so both pick the same row of a
    location: the one first in the hash order of the strategy's name.
    """
    name = strategy.name
    pool = "AND is_open" if strategy.open_only else ""
    replace = "REPLACE (first_value(stratum) OVER w AS stratum)" if strategy.inherit else ""
    return f"""pool AS (
            SELECT dataset, id, split, is_bg, {strategy.stratum} AS stratum,
                   substr(sha256('{name}:' || dataset || ':' || id), 1, 16) AS h
            FROM subset_base WHERE true {pool}
        ), rounds AS (
            SELECT * {replace}, row_number() OVER w AS rnd
            FROM pool WINDOW w AS (PARTITION BY split, id ORDER BY h, dataset)
        )"""


def _rank_sql(strategy: Strategy) -> str:
    """The ranks of one variant: (dataset, id, rank), the rules in the module docstring.

    A round's chips start at position ``k0`` of the split (the chips of earlier rounds). The
    j-th background chip of the round takes the background slot ``round(0.11 * k0)`` + j and the
    f-th field chip the field slot ``k0 - round(0.11 * k0)`` + f, slots being the positions
    where ``round(0.11 * (k + 1))`` does or does not step up from ``round(0.11 * k)``: slot
    i of background is position ``ceil((100 i + 50) / 11) - 1`` and slot i of fields is
    ``(100 i + 50) // 89``. Ordering by (round, slot) then closes the gaps a stream that ran out
    leaves.
    """
    name, pct = strategy.name, BACKGROUND_PERCENT
    return f"""
        CREATE OR REPLACE TEMP TABLE subset_rank_{name} AS
        WITH {_pool_rounds_cte(strategy)}, strata AS (
            SELECT *, stratum IS NULL AS no_stratum, row_number() OVER (
                PARTITION BY split, rnd, is_bg, stratum ORDER BY h, dataset, id) AS idx
            FROM rounds
        ), streams AS (
            SELECT *, row_number() OVER (
                PARTITION BY split, rnd, is_bg ORDER BY no_stratum, idx, h, dataset, id) - 1 AS sidx
            FROM strata
        ), starts AS (
            SELECT split, rnd, sum(count(*)) OVER (PARTITION BY split ORDER BY rnd) - count(*) AS k0
            FROM rounds GROUP BY split, rnd
        ), slotted AS (
            SELECT s.dataset, s.id, s.split, s.rnd,
                   CASE WHEN s.is_bg
                        THEN (100 * ((({pct} * k0 + 50) // 100) + s.sidx) + {50 + pct - 1}) // {pct} - 1
                        ELSE (100 * (k0 - (({pct} * k0 + 50) // 100) + s.sidx) + 50)
                             // {100 - pct}
                   END AS k
            FROM streams s JOIN starts USING (split, rnd)
        )
        SELECT dataset, id,
               (row_number() OVER (PARTITION BY split ORDER BY rnd, k) - 1)::INTEGER AS rank
        FROM slotted
    """


#: The strategy whose round-1 rows get a chip embedding: the diversity strategy's, so the rows
#: ``chips-embeddings`` embeds are the ones whose cluster the other rows of a location inherit.
ROUND_ONE_STRATEGY = DIVERSITY
ROUND_ONE_COLUMNS = ("dataset", "id", SPLIT_COLUMN, "license_category")


def round_one_rows(
    con: duckdb.DuckDBPyConnection,
    source: str,
    strategy: Strategy = ROUND_ONE_STRATEGY,
) -> duckdb.DuckDBPyRelation:
    """The round-1 row of every location of ``strategy``'s pool: (dataset, id, split).

    These are exactly the rows :func:`chip_subsets` ranks first for the strategy (rule 1):
    the first row of each (split, id) in hash order. ``source`` needs only ``dataset``, ``id``,
    ``split_admin2_v1`` and ``license_category`` (and optionally ``background``). Rows come
    sorted by (dataset, id).

    Raises:
        ChipSubsetsError: If a column is missing, a (dataset, id) is repeated or a row has no
            split.
    """
    _check(con, source, ROUND_ONE_COLUMNS)
    _base(con, source)
    return con.sql(
        f"WITH {_pool_rounds_cte(strategy)} "
        "SELECT dataset, id, split FROM rounds WHERE rnd = 1 ORDER BY dataset, id"
    )


def chip_subsets(con: duckdb.DuckDBPyConnection, source: str) -> duckdb.DuckDBPyRelation:
    """The continent and the subset ranks of every row of the chips table ``source``.

    ``source`` names a table or view of ``con`` with ``dataset``, ``id``, ``split_admin2_v1``,
    ``license_category``, ``admin0_iso3``, ``climate_zone`` and ``landcover_crops_pct`` (and
    optionally ``background``, false where absent, and ``aef_cluster``). Returns a relation with
    ``OUTPUT_COLUMNS``, plus ``DIVERSITY_COLUMN`` when ``source`` has ``aef_cluster``, one row per (dataset, id), sorted by both, to join onto the chips table or write as a
    sidecar. Every row must have a split.

    Raises:
        ChipSubsetsError: If a column is missing, a (dataset, id) is repeated or a row has no
            ``split_admin2_v1``.
    """
    _check(con, source)
    _base(con, source)
    columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
    strategies = (*STRATEGIES, DIVERSITY) if CLUSTER_COLUMN in columns else STRATEGIES
    for strategy in strategies:
        con.execute(_rank_sql(strategy))
    ranks = ", ".join(f"subset_rank_{s.name}.rank AS {s.column}" for s in strategies)
    joins = " ".join(f"LEFT JOIN subset_rank_{s.name} USING (dataset, id)" for s in strategies)
    with as_file(files("ftw_dataset_tools.api.data").joinpath("continents.csv")) as csv_path:
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE chip_subsets AS
            SELECT b.dataset, b.id, c.continent AS {CONTINENT_COLUMN}, {ranks}
            FROM subset_base b
            LEFT JOIN read_csv('{csv_path}', header = true) c ON c.iso3 = b.admin0_iso3
            {joins}
            ORDER BY b.dataset, b.id
        """)
    return con.table("chip_subsets")


def write_chip_subsets(
    chips_file: Path | str,
    output_file: Path | str,
    clusters_file: Path | str | None = None,
) -> int:
    """Write :func:`chip_subsets` of a chips Parquet file to ``output_file``; returns its rows.

    The output is a sidecar keyed by (dataset, id) with ``OUTPUT_COLUMNS``. A chips table
    without one of the columns the ranks need (see :func:`chip_subsets`) is an error.
    ``clusters_file`` (from ``chips-clusters``, with dataset, id and ``aef_cluster``) is joined
    onto the chips table and adds the diversity rank; a chips table that already has
    ``aef_cluster`` gets it too.
    """
    chips, out = Path(chips_file), Path(output_file)
    columns = parquet_columns(chips)
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise ChipSubsetsError(f"{chips} has no {', '.join(missing)} column")
    keep = [c for c in (*REQUIRED_COLUMNS, "background") if c in columns]
    clusters = Path(clusters_file) if clusters_file else None
    if clusters is not None:
        missing = [
            c for c in ("dataset", "id", CLUSTER_COLUMN) if c not in parquet_columns(clusters)
        ]
        if missing:
            raise ChipSubsetsError(f"{clusters} has no {', '.join(missing)} column")
    elif CLUSTER_COLUMN in columns:
        keep.append(CLUSTER_COLUMN)
    con = duckdb.connect(":memory:")
    try:
        select = ", ".join(f'c."{c}"' for c in keep)
        if clusters is None:
            sql = f"SELECT {select} FROM read_parquet('{sql_path(chips)}') c"
        else:
            sql = (
                f"SELECT {select}, k.{CLUSTER_COLUMN} FROM read_parquet('{sql_path(chips)}') c "
                f"LEFT JOIN read_parquet('{sql_path(clusters)}') k USING (dataset, id)"
            )
        con.execute(f"CREATE TEMP VIEW chips AS {sql}")
        table: pa.Table = chip_subsets(con, "chips").fetch_arrow_table()
    except duckdb.Error as err:
        raise ChipSubsetsError(f"Cannot rank the chips table {chips}: {err}") from err
    finally:
        con.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(out)
    logger.info(f"Wrote the subset ranks of {table.num_rows:,} chips to {out}")
    return table.num_rows
