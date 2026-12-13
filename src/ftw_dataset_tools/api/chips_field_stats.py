"""Field size and density of every chip in a chips table, from each dataset's fields file.

The root chips table has one row per (dataset, chip). This module writes one row per
(dataset, id) with how many fields the chip holds and how large they are, for error
analysis and as a target for a model that predicts the field size distribution:

- ``field_count``: the fields that overlap the chip by at least ``MIN_OVERLAP_M2`` (1 m2).
  A field counts once however many pieces it has (a multipolygon is one field).
- ``field_coverage_pct``: the area of the union of the fields' overlaps with the chip, as a
  percentage of the chip's area, as a whole number (``uint8``, 0-100): rounded to the nearest
  percent, but at least 1 wherever a field overlaps the chip, so a chip with fields never shows
  0. Overlapping fields are not counted twice.
- ``field_area_mean_m2``, ``field_area_p25_m2``, ``field_area_median_m2``,
  ``field_area_p75_m2``: statistics of the **full** area, in m2, of the fields counted in
  ``field_count``: the whole field polygon, also the part outside the chip, not the clipped
  piece. A field is one value per chip however much of it the chip holds, so a 300 ha field
  seen through a 4 ha chip is a 300 ha field. Percentiles interpolate linearly between the
  two nearest values (DuckDB ``quantile_cont``). Null when the chip holds no field.
- ``field_area_hist_ha``: ``list<int32>`` of ``len(BIN_EDGES_HA) + 1`` counts of those full
  areas. Bin ``i`` holds the areas in ``[edges[i-1], edges[i])`` hectares (bin 0 is below
  the first edge, the last bin is at or above the last edge): below 0.1, 0.1-0.5, 0.5-1,
  1-2, 2-5, 5-10, 10-20, 20-50, 50-100 and 100 ha and above. The edges follow a 1-2-5
  progression (steps of about 0.3 in log10) from 0.1 ha, a few smallholder plots at the 6 m2
  pixel of the 2.5 m masks, to 100 ha, a quarter of a 2 km chip; the last bin takes the
  larger ones. The edges are stored in the file's metadata (``ftw:field_area_hist_edges_ha``).

All areas are computed after projecting to EPSG:6933 (a cylindrical equal-area projection:
areas are exact on the WGS 84 ellipsoid anywhere), never in degrees. A field's polygon is
repaired (``ST_MakeValid``) when it is invalid, so a self-intersecting one still has an
area.

A background chip (a dataset of the chips table with ``background`` true, or whose name ends
in ``_background``) holds no field by definition: count 0, coverage 0, null areas and an
all-zero histogram, without a fields file. So does a chip that no field overlaps.

Which fields: the file the masks were burned from. A dataset with a class filter, hidden or
narrow fields dropped has ``<dataset>_fields_filtered.parquet``, which the chips, masks and
chip coverage were built from, so the counts match the masks; the others have
``<dataset>_fields.parquet``. For a presence-only dataset (``presence_only`` true) the fields
are only the labelled ones, so its counts and coverage are lower bounds of what is on the
ground, and the areas are of the labelled fields only.

The chip footprint is the chips table's polygon (EPSG:4326). Rows of a dataset sharing an id
count once.

The run is resumable per dataset: each is written to ``<output>.parts/<dataset>.parquet``
as it finishes, and a rerun reuses a part written from the same fields file (same size and
modification time) and the same code. A finished run deletes the parts.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyproj

from ftw_dataset_tools.api.chips_io import parquet_columns
from ftw_dataset_tools.api.geo import (
    detect_crs,
    detect_geometry_column,
    ensure_spatial_loaded,
    geoparquet_crs,
    sql_path,
)
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "BIN_EDGES_HA",
    "OUTPUT_COLUMNS",
    "VALUE_COLUMNS",
    "ChipFieldStatsError",
    "ChipFieldStatsResult",
    "chips_field_stats",
    "find_fields_file",
]

logger = get_logger(__name__)

#: The bin edges of ``field_area_hist_ha``, in hectares; ``len(BIN_EDGES_HA) + 1`` bins.
BIN_EDGES_HA = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
N_BINS = len(BIN_EDGES_HA) + 1
VALUE_COLUMNS = (
    "field_count",
    "field_coverage_pct",
    "field_area_mean_m2",
    "field_area_p25_m2",
    "field_area_median_m2",
    "field_area_p75_m2",
    "field_area_hist_ha",
)
OUTPUT_COLUMNS = ("dataset", "id", *VALUE_COLUMNS)

#: The projection areas are computed in: cylindrical equal-area, exact on the ellipsoid.
EQUAL_AREA_CRS = "EPSG:6933"
#: A field counts for a chip when it overlaps it by at least this (m2); a shared edge does not.
MIN_OVERLAP_M2 = 1.0
HIST_METADATA_KEY = b"ftw:field_area_hist_edges_ha"
# Bump when a code change alters the values, so older parts are never resumed.
FORMAT_VERSION = 3

_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("id", pa.string()),
        ("field_count", pa.int32()),
        ("field_coverage_pct", pa.uint8()),
        ("field_area_mean_m2", pa.int32()),
        ("field_area_p25_m2", pa.int32()),
        ("field_area_median_m2", pa.int32()),
        ("field_area_p75_m2", pa.int32()),
        ("field_area_hist_ha", pa.list_(pa.int32())),
    ]
)


class ChipFieldStatsError(Exception):
    """The chips table or a fields file is unusable, or a dataset has no fields file."""


@dataclass(frozen=True)
class ChipFieldStatsResult:
    output_path: Path
    chips_total: int
    chips_known: int
    datasets: int
    datasets_resumed: int
    chips_with_fields: int


# ---- locating fields files -------------------------------------------------


def find_fields_file(dataset: str, fields_dir: Path | str, group: str | None = None) -> Path | None:
    """The fields file the dataset's masks were burned from, or None.

    Looks in ``<dir>/<group>/<dataset>/`` (a catalog checkout), ``<dir>/<dataset>/`` (a
    build's ``staging`` folder) and ``<dir>/``, taking ``<dataset>_fields_filtered.parquet``
    before ``<dataset>_fields.parquet`` in the first folder that has either.
    """
    base = Path(fields_dir)
    folders = [base / group / dataset] if group else []
    for folder in [*folders, base / dataset, base]:
        for suffix in ("_fields_filtered.parquet", "_fields.parquet"):
            path = folder / f"{dataset}{suffix}"
            if path.is_file():
                return path
    return None


# ---- the chips table -------------------------------------------------------


def _load_chips(con: duckdb.DuckDBPyConnection, chips: Path, id_col: str, dataset_col: str) -> None:
    """Create ``chips_all`` (dataset, id, group, background, geom) from the chips table."""
    columns = parquet_columns(chips)
    for col in (id_col, dataset_col):
        if col not in columns:
            raise ChipFieldStatsError(f"Chips table has no '{col}' column: {chips}")
    geom_col = detect_geometry_column(chips) or "geometry"
    if geom_col not in columns:
        raise ChipFieldStatsError(f"Chips table has no geometry column: {chips}")
    crs = detect_crs(chips, geom_col).authority_code
    if crs is not None and crs.upper() not in {"EPSG:4326", "OGC:CRS84"}:
        raise ChipFieldStatsError(f"Chips must be in EPSG:4326 (got {crs}): {chips}")
    group = '"group"' if "group" in columns else "NULL"
    background = 'coalesce("background", false)' if "background" in columns else "false"
    con.execute(f"""
        CREATE TABLE chips_all AS
        SELECT CAST("{dataset_col}" AS VARCHAR) AS dataset, CAST("{id_col}" AS VARCHAR) AS id,
               any_value(CAST({group} AS VARCHAR)) AS grp,
               bool_or({background}) OR regexp_matches(CAST("{dataset_col}" AS VARCHAR), '_background$') AS background,
               any_value("{geom_col}") AS geom
        FROM read_parquet('{sql_path(chips)}')
        WHERE "{id_col}" IS NOT NULL AND "{dataset_col}" IS NOT NULL AND "{geom_col}" IS NOT NULL
        GROUP BY 1, 2
    """)


def _drop_known(con: duckdb.DuckDBPyConnection, known: Path, id_col: str, dataset_col: str) -> int:
    """Remove from ``chips_all`` the chips ``known`` has a ``field_count`` for."""
    columns = parquet_columns(known)
    missing = [c for c in (id_col, dataset_col, "field_count") if c not in columns]
    if missing:
        raise ChipFieldStatsError(f"{known} has no {', '.join(missing)} column")
    before = con.execute("SELECT count(*) FROM chips_all").fetchone()[0]
    con.execute(f"""
        DELETE FROM chips_all WHERE (dataset, id) IN (
            SELECT CAST("{dataset_col}" AS VARCHAR), CAST("{id_col}" AS VARCHAR)
            FROM read_parquet('{sql_path(known)}') WHERE field_count IS NOT NULL)
    """)
    return before - con.execute("SELECT count(*) FROM chips_all").fetchone()[0]


def _datasets(
    con: duckdb.DuckDBPyConnection, only: Sequence[str] | None
) -> list[tuple[str, str | None, bool]]:
    """(dataset, group, is background) for every dataset still to do, sorted by name."""
    rows = con.execute(
        "SELECT dataset, any_value(grp), bool_and(background), bool_or(background) "
        "FROM chips_all GROUP BY 1 ORDER BY 1"
    ).fetchall()
    if only is not None:
        unknown = sorted(set(only) - {r[0] for r in rows})
        if unknown:
            raise ChipFieldStatsError(
                f"Not in the chips table (or all known): {', '.join(unknown)}"
            )
        rows = [r for r in rows if r[0] in set(only)]
    mixed = [r[0] for r in rows if r[2] != r[3]]
    if mixed:
        raise ChipFieldStatsError(
            f"Datasets with both background and field chips: {', '.join(mixed)}"
        )
    return [(name, group, background) for name, group, background, _ in rows]


def _locate(
    datasets: list[tuple[str, str | None, bool]], fields_dir: Path | None
) -> dict[str, Path | None]:
    """The fields file of every non-background dataset; an error if one has none."""
    files: dict[str, Path | None] = {}
    missing = []
    for dataset, group, background in datasets:
        if background:
            files[dataset] = None
        elif fields_dir is not None and (path := find_fields_file(dataset, fields_dir, group)):
            files[dataset] = path
        else:
            missing.append(dataset)
    if missing:
        shown = ", ".join(missing[:10]) + (
            f" and {len(missing) - 10} more" if len(missing) > 10 else ""
        )
        where = f"in {fields_dir}" if fields_dir is not None else "(no --fields-dir given)"
        raise ChipFieldStatsError(f"No fields file {where} for {len(missing)} datasets: {shown}")
    return files


# ---- one dataset -----------------------------------------------------------


def _crs_sql(path: Path, geom_col: str) -> str:
    """The fields file's CRS as a string ST_Transform accepts."""
    crs = geoparquet_crs(path, geom_col)
    epsg = crs.to_epsg()
    return f"EPSG:{epsg}" if epsg else crs.to_wkt()


def _bin_sql(area: str) -> str:
    """SQL for the histogram bin of ``area`` (m2): edges are in ha, so m2 = ha * 10000."""
    whens = " ".join(
        f"WHEN {area} < {edge * 1e4!r} THEN {i}" for i, edge in enumerate(BIN_EDGES_HA)
    )
    return f"CASE {whens} ELSE {len(BIN_EDGES_HA)} END"


def _hist_sql() -> str:
    counts = ", ".join(f"count(*) FILTER (WHERE bin = {i})::INTEGER" for i in range(N_BINS))
    return f"[{counts}]"


def _pairs_sql(fields: Path, geom_col: str) -> str:
    """Every (chip id, field geometry) whose bounding boxes and shapes intersect.

    A statement of its own, with nothing but the join condition: DuckDB runs it as a spatial
    join (an R-tree over the chips) only while no other predicate is pushed into it.
    """
    return f"""
        CREATE OR REPLACE TEMP TABLE pairs AS
        SELECT c.id, f."{geom_col}" AS fg
        FROM read_parquet('{sql_path(fields)}') f
        JOIN chip_geoms c ON ST_Intersects(f."{geom_col}", c.g_src)
    """


def _stats_query(src_crs: str) -> str:
    """Per chip id: count, union overlap area and the full-area statistics of its fields."""
    to_ea = f"ST_Transform(p.fg, '{src_crs}', '{EQUAL_AREA_CRS}', always_xy := true)"
    return f"""
        WITH projected AS (
            SELECT p.id, {to_ea} AS fa, c.g_ea AS ca
            FROM pairs p JOIN chip_geoms c USING (id)
        ), valid AS (
            SELECT id, CASE WHEN ST_IsValid(fa) THEN fa ELSE ST_MakeValid(fa) END AS fa, ca
            FROM projected
        ), clipped AS (
            SELECT id, ST_Area(fa) AS area, ST_Intersection(fa, ca) AS part FROM valid
        ), hits AS (
            SELECT id, area, part, {_bin_sql("area")} AS bin
            FROM clipped WHERE ST_Area(part) >= {MIN_OVERLAP_M2}
        )
        SELECT id, count(*)::INTEGER AS n, ST_Area(ST_Union_Agg(part)) AS union_area,
               avg(area) AS mean_area,
               quantile_cont(area, [0.25, 0.5, 0.75]) AS q, {_hist_sql()} AS hist
        FROM hits GROUP BY id
    """


def _empty_stats() -> str:
    return "SELECT NULL::VARCHAR AS id, 0::INTEGER AS n, 0.0 AS union_area, 0.0 AS mean_area, NULL::DOUBLE[] AS q, NULL::INTEGER[] AS hist WHERE false"


def _fields_geometry_column(path: Path) -> str:
    geom_col = detect_geometry_column(path)
    if geom_col is None:
        raise ChipFieldStatsError(f"{path} has no GeoParquet geometry column")
    return geom_col


INT32_MAX = 2**31 - 1
_AREA_COLUMNS = tuple(c for c in VALUE_COLUMNS if c.startswith("field_area_") and c.endswith("_m2"))


def _to_schema(table: pa.Table, dataset: str) -> pa.Table:
    """``table`` in the output types; a field area beyond int32 (2,147 km2) is an error."""
    for column in _AREA_COLUMNS:
        top = pc.max(table.column(column)).as_py()
        if top is not None and top > INT32_MAX:
            raise ChipFieldStatsError(
                f"{dataset}: {column} is {top:,.0f} m2, more than the int32 maximum; "
                "a field this large is probably an error in the fields file"
            )
    return table.cast(_SCHEMA)


def _dataset_table(con: duckdb.DuckDBPyConnection, dataset: str, fields: Path | None) -> pa.Table:
    """The output rows of one dataset."""
    geom_col, src_crs = "", "EPSG:4326"
    if fields is not None:
        geom_col = _fields_geometry_column(fields)
        src_crs = _crs_sql(fields, geom_col)
    to_src = (
        "geom"
        if src_crs == "EPSG:4326"
        else f"ST_Transform(geom, 'EPSG:4326', '{src_crs}', always_xy := true)"
    )
    con.execute("DROP TABLE IF EXISTS chip_geoms")
    con.execute(
        f"""
        CREATE TEMP TABLE chip_geoms AS
        SELECT id, {to_src} AS g_src,
               ST_Transform(geom, 'EPSG:4326', '{EQUAL_AREA_CRS}', always_xy := true) AS g_ea
        FROM chips_all WHERE dataset = ?
        """,
        [dataset],
    )
    if fields is not None:
        con.execute(_pairs_sql(fields, geom_col))
        stats = _stats_query(src_crs)
    else:
        stats = _empty_stats()
    zeros = f"[{', '.join(['0'] * N_BINS)}]::INTEGER[]"
    query = f"""
        SELECT ? AS dataset, c.id,
               coalesce(s.n, 0)::INTEGER AS field_count,
               CASE WHEN s.union_area > 0
                    THEN least(greatest(round(100 * s.union_area / ST_Area(c.g_ea)), 1), 100)
                    ELSE 0 END AS field_coverage_pct,
               round(s.mean_area) AS field_area_mean_m2, round(s.q[1]) AS field_area_p25_m2,
               round(s.q[2]) AS field_area_median_m2, round(s.q[3]) AS field_area_p75_m2,
               coalesce(s.hist, {zeros}) AS field_area_hist_ha
        FROM chip_geoms c LEFT JOIN ({stats}) s USING (id) ORDER BY c.id
    """
    try:
        return _to_schema(con.execute(query, [dataset]).fetch_arrow_table(), dataset)
    finally:
        con.execute("DROP TABLE IF EXISTS pairs")


# ---- parts -----------------------------------------------------------------


def _signature(fields: Path | None, chips: tuple) -> dict:
    """What a part is valid for: the code's format and the fields file it was read from."""
    stat = fields.stat() if fields is not None else None
    return {
        "format": FORMAT_VERSION,
        "chips": list(chips),
        "edges_ha": list(BIN_EDGES_HA),
        "fields": str(fields) if fields is not None else None,
        "size": stat.st_size if stat else None,
        "mtime_ns": stat.st_mtime_ns if stat else None,
    }


def _part_is_current(part: Path, signature: dict) -> bool:
    if not part.is_file():
        return False
    try:
        meta = pq.read_schema(part).metadata or {}
        return json.loads(meta.get(b"ftw:part_signature", b"null")) == signature
    except (OSError, ValueError, pa.ArrowException):
        return False


def _write_part(table: pa.Table, part: Path, signature: dict) -> None:
    tmp = part.with_name(part.name + ".tmp")
    table = table.replace_schema_metadata({b"ftw:part_signature": json.dumps(signature).encode()})
    pq.write_table(table, tmp)
    tmp.replace(part)


def _combine(con: duckdb.DuckDBPyConnection, parts: list[Path], output: Path) -> tuple[int, int]:
    """Write the parts' rows, sorted by dataset and id; returns (rows, rows with fields)."""
    files = ", ".join(f"'{sql_path(p)}'" for p in parts)
    table = (
        con.execute(f"SELECT * FROM read_parquet([{files}]) ORDER BY dataset, id")
        .fetch_arrow_table()
        .cast(_SCHEMA)
        if parts
        else _SCHEMA.empty_table()
    )
    meta = {
        HIST_METADATA_KEY: json.dumps(list(BIN_EDGES_HA)).encode(),
        b"ftw:field_area_hist_note": (
            b"field_area_hist_ha[i] counts full field areas in [edges[i-1], edges[i]) ha; "
            b"bin 0 is below the first edge, the last bin is at or above the last edge"
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    pq.write_table(table.replace_schema_metadata(meta), tmp)
    tmp.replace(output)
    with_fields = sum(1 for n in table.column("field_count").to_pylist() if n)
    return table.num_rows, with_fields


def parts_dir_for(output: Path | str) -> Path:
    out = Path(output)
    return out.with_name(out.name + ".parts")


# ---- entry point -----------------------------------------------------------


def _connect(parts_dir: Path, threads: int | None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    ensure_spatial_loaded(con)
    con.execute(f"SET temp_directory = '{sql_path(parts_dir / 'tmp')}'")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    return con


def _run_datasets(
    con: duckdb.DuckDBPyConnection,
    todo: list[tuple[str, str | None, bool]],
    files: dict[str, Path | None],
    parts_dir: Path,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[list[Path], int]:
    """Compute (or reuse) each dataset's part; returns the part paths and how many were reused."""
    parts, reused = [], 0
    total = con.execute("SELECT count(*) FROM chips_all").fetchone()[0]
    done = 0
    for dataset, _group, _bg in todo:
        part = parts_dir / f"{dataset}.parquet"
        n_chips, chips_hash = con.execute(
            "SELECT count(*), bit_xor(hash(id, ST_AsWKB(geom))) FROM chips_all WHERE dataset = ?",
            [dataset],
        ).fetchone()
        signature = _signature(files[dataset], (n_chips, str(chips_hash)))
        if _part_is_current(part, signature):
            reused += 1
        else:
            started = time.monotonic()
            _write_part(_dataset_table(con, dataset, files[dataset]), part, signature)
            logger.info(f"{dataset}: {n_chips:,} chips in {time.monotonic() - started:.1f} s")
        parts.append(part)
        done += n_chips
        if on_progress is not None:
            on_progress(done, total)
    return parts, reused


def chips_field_stats(
    chips_file: Path | str,
    output_file: Path | str,
    *,
    fields_dir: Path | str | None = None,
    datasets: Sequence[str] | None = None,
    id_col: str = "id",
    dataset_col: str = "dataset",
    known_file: Path | str | None = None,
    threads: int | None = None,
    resume: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
) -> ChipFieldStatsResult:
    """Write the field count, coverage and area statistics of every chip to Parquet.

    Args:
        chips_file: (Geo)Parquet in EPSG:4326 with ``dataset``, ``id`` and the chip footprint
            (and optionally ``group`` and ``background``), such as the root chips table.
        output_file: Parquet to write, one row per (dataset, id), sorted by both, with
            ``OUTPUT_COLUMNS``.
        fields_dir: Where each dataset's fields file is (see :func:`find_fields_file`).
            Not needed for a table of background datasets only.
        datasets: Only these datasets of the table.
        id_col: Chip id column, written as ``id``.
        dataset_col: Dataset column, written as ``dataset``.
        known_file: A chips table that already has ``field_count``: its chips are left out.
        threads: DuckDB threads (default: all cores).
        resume: Reuse the parts an earlier run into the same output finished.
        on_progress: Called with (chips done, chips to do) after each dataset.

    Raises:
        ChipFieldStatsError: If the table lacks the columns or is not in lon/lat, a dataset
            has no fields file, or a file cannot be read.
    """
    chips = Path(chips_file)
    output = Path(output_file)
    known = Path(known_file) if known_file else None
    parts_dir = parts_dir_for(output)
    if not resume and parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    con = _connect(parts_dir, threads)
    try:
        _load_chips(con, chips, id_col, dataset_col)
        n_known = _drop_known(con, known, id_col, dataset_col) if known else 0
        todo = _datasets(con, datasets)
        files = _locate(todo, Path(fields_dir) if fields_dir else None)
        logger.info(f"Field statistics for {len(todo)} datasets ({n_known:,} chips already known)")
        parts, reused = _run_datasets(con, todo, files, parts_dir, on_progress)
        rows, with_fields = _combine(con, parts, output)
    except (duckdb.Error, pa.ArrowException, pyproj.exceptions.ProjError) as err:
        raise ChipFieldStatsError(f"Cannot compute the field statistics: {err}") from err
    finally:
        con.close()
    shutil.rmtree(parts_dir, ignore_errors=True)
    logger.info(f"Field statistics: {rows:,} chips, {with_fields:,} with fields; wrote {output}")
    return ChipFieldStatsResult(output, rows, n_known, len(todo), reused, with_fields)
