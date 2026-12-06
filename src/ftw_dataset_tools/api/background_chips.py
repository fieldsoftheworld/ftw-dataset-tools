"""Build selected background cells as chips with the normal pipeline.

With ``stages.chips.background_cells`` set to a selection file written by
:func:`~ftw_dataset_tools.api.background_sample.select_background`, the chips stage
takes the selection's cells of the run's year as its grid instead of the FTW grid
around the fields (fieldsoftheworld/benchmark-data-catalog#62):

* Every selected cell of the year becomes a chip, offshore ones included: the grid is
  not cut to the fields' bounds, and no cell is dropped for its coverage or as a
  border chip. The config must say so (``min_coverage: 0``, ``drop_border_chips:
  false``) rather than have this mode override it.
* A pooled source's selection can hold several datasets in one year (regional
  registers); the run's name then picks one: the dataset it equals or starts with.
* A selection with a stale chip (no longer a candidate, or now excluded) is refused:
  it needs a decision (keep it out through the exclude record) before it is built.
* Each chip carries ``background`` (true), ``source_dataset`` and ``background_class``
  from the selection; the run's year is the item's ``ftw:calendar_year`` as for any chip.
* A cell that holds a field after all (the register changed since the candidates were
  found) is not background: it is dropped from the chips with a warning naming it.
* Admin names fall back to the nearest GAUL unit for chips that touch none (ocean
  cells), so the admin2 split can place them.

Masks, STAC and imagery then run as for any chip; the masks of a cell without fields
are all background. A field just outside a cell can still reach its masks where the
mask grid snaps outward past the cell or boundary lines are burned wide; the masks
stage names every background chip whose masks are not all background, for the review.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import rasterio

from ftw_dataset_tools.api.chips_io import parquet_columns, write_chips
from ftw_dataset_tools.api.geo import ensure_spatial_loaded, sql_path, write_geoparquet
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

logger = get_logger(__name__)

#: Selection columns the chips stage needs.
REQUIRED_COLUMNS = ("id", "source_dataset", "year", "background_class", "geometry", "stale")

#: Chips columns this mode adds, besides the coverage the chips stage measures.
CHIP_COLUMNS = ("background", "source_dataset", "background_class")

#: Ids named in a log line before the rest are counted.
_IDS_SHOWN = 10


class BackgroundCellsError(ValueError):
    """The background selection cannot be built as chips."""


@dataclass(frozen=True)
class BackgroundGrid:
    """The grid written from a selection: its path, cell count and source dataset."""

    path: Path
    cells: int
    source_dataset: str


def _ids(ids: Sequence[str]) -> str:
    shown = ", ".join(ids[:_IDS_SHOWN])
    more = len(ids) - _IDS_SHOWN
    return shown + (f" and {more:,} more" if more > 0 else "")


def _check_columns(path: Path) -> None:
    try:
        columns = parquet_columns(path)
    except duckdb.Error as err:
        raise BackgroundCellsError(
            f"Could not read the background selection {path}: {err}"
        ) from err
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        raise BackgroundCellsError(
            f"{path} is not a select-background output: it has no {', '.join(missing)} column"
        )


def _rows_condition(year: int, dataset: str | None) -> tuple[str, list]:
    """SQL condition and parameters for the selection's rows of the year (and dataset)."""
    if dataset is None:
        return "year = ?", [year]
    return "year = ? AND CAST(source_dataset AS VARCHAR) = ?", [year, dataset]


def _year_datasets(con: duckdb.DuckDBPyConnection, source: str, year: int) -> list[str]:
    return [
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT CAST(source_dataset AS VARCHAR) FROM {source} WHERE year = ? "
            "ORDER BY 1",
            [year],
        ).fetchall()
    ]


def _pick_dataset(datasets: list[str], run: str | None, name: str, year: int) -> str | None:
    """The dataset whose rows to build, or None to build all of the year (there is one).

    With several datasets in the year, the run's name picks one: the dataset it equals or
    starts with (``es_cat_2024`` for a run named ``es_cat_2024_background``).
    """
    if not datasets:
        raise BackgroundCellsError(f"{name} selects no background cells in {year}")
    if len(datasets) == 1:
        if run is not None and run != datasets[0] and not run.startswith(f"{datasets[0]}_"):
            logger.warning(
                f"{name}: the run's name ({run}) is not its dataset of {year} ({datasets[0]}); "
                f"the chips carry source_dataset {datasets[0]}"
            )
        return None
    matches = [d for d in datasets if run is not None and (run == d or run.startswith(f"{d}_"))]
    if matches:
        return max(matches, key=len)
    raise BackgroundCellsError(
        f"{name} has background cells of several datasets in {year} ({', '.join(datasets)}) "
        f"and the run's name ({run}) is none of them; name the run after one"
    )


def _check_rows(
    con: duckdb.DuckDBPyConnection, path: Path, year: int, dataset: str | None
) -> tuple[str, bool]:
    """The source dataset to build, and whether to take only its rows of the year.

    The rows are the year's, of ``dataset`` when the year holds several datasets (a
    pooled source, whose datasets of one year have different regions).
    """
    source = f"read_parquet('{sql_path(path)}')"
    datasets = _year_datasets(con, source, year)
    picked = _pick_dataset(datasets, dataset, path.name, year)
    where, params = _rows_condition(year, picked)
    stale = [
        r[0]
        for r in con.execute(
            f"SELECT CAST(id AS VARCHAR) FROM {source} WHERE {where} AND stale ORDER BY 1",
            params,
        ).fetchall()
    ]
    if stale:
        raise BackgroundCellsError(
            f"{len(stale):,} background cells of {year} in {path.name} are stale (no longer "
            f"a candidate, or now excluded): {_ids(stale)}. Decide them first: add them to the "
            "exclude record and select again with --drop-stale, or rebuild the candidates."
        )
    repeated = con.execute(
        f"SELECT count(*) - count(DISTINCT id) FROM {source} WHERE {where}", params
    ).fetchone()[0]
    if repeated:
        raise BackgroundCellsError(f"{path.name} lists {repeated:,} cells of {year} twice")
    return picked or datasets[0], picked is not None


def write_background_grid(
    selection_file: str | Path,
    year: int | None,
    output_file: str | Path,
    dataset: str | None = None,
) -> BackgroundGrid:
    """Write the selection's cells of ``year`` as a grid for the chips stage.

    A selection of a pooled source can hold several datasets in one year (regional
    registers); the cells of ``dataset`` (the run's name) are then taken.

    The grid holds ``id``, ``geometry`` and :data:`CHIP_COLUMNS`, in EPSG:4326 like the
    selection.

    Raises:
        BackgroundCellsError: If there is no year, the file is missing or not a
            selection, or its cells of the year are none, stale, repeated or of
            several source datasets none of which is ``dataset``.
    """
    path = Path(selection_file)
    if year is None:
        raise BackgroundCellsError("Background cells need the dataset year: set year")
    if not path.is_file():
        raise BackgroundCellsError(f"Background selection not found: {path}")
    _check_columns(path)
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        dataset, only_dataset = _check_rows(con, path, year, dataset)
        where = f"year = {int(year)}"
        if only_dataset:
            where += " AND CAST(source_dataset AS VARCHAR) = '" + dataset.replace("'", "''") + "'"
        out = write_geoparquet(
            output_file,
            conn=con,
            query=f"""
                SELECT CAST(id AS VARCHAR) AS id, TRUE AS background,
                       CAST(source_dataset AS VARCHAR) AS source_dataset,
                       CAST(background_class AS VARCHAR) AS background_class, geometry
                FROM read_parquet('{sql_path(path)}') WHERE {where} ORDER BY id""",
        )
        cells = con.execute(f"SELECT count(*) FROM read_parquet('{sql_path(out)}')").fetchone()[0]
    finally:
        con.close()
    logger.info(f"Background cells: {cells:,} of {dataset} in {year} from {path.name}")
    return BackgroundGrid(path=out, cells=cells, source_dataset=dataset)


def drop_cells_with_fields(
    chips_file: str | Path, coverage_col: str = "field_coverage_pct"
) -> list[str]:
    """Remove the chips that hold a field from a background chips file; returns their ids.

    A cell selected as background holds no field kept by the class filter, so one with
    coverage now has a field the register gained since: it is not background.
    """
    path = Path(chips_file)
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        source = f"read_parquet('{sql_path(path)}')"
        hit = [
            r[0]
            for r in con.execute(
                f'SELECT CAST(id AS VARCHAR) FROM {source} WHERE "{coverage_col}" > 0 ORDER BY 1'
            ).fetchall()
        ]
        if hit:
            write_chips(path, con, f'SELECT * FROM {source} WHERE NOT "{coverage_col}" > 0')
    finally:
        con.close()
    if hit:
        logger.warning(
            f"Dropped {len(hit):,} background cells that hold a field (not background any "
            f"more; keep them out through the exclude record): {_ids(hit)}"
        )
    return hit


def chips_with_labels(mask_paths: Iterable[tuple[str, Path]]) -> list[str]:
    """The chip ids (sorted) whose masks hold any pixel other than 0.

    ``mask_paths`` gives (chip id, mask file). Background is 0 in every mask type of a
    background chip: presence-only and label-extent configs are refused.
    """
    hit = set()
    for chip_id, path in mask_paths:
        if chip_id in hit:
            continue
        with rasterio.open(path) as src:
            if np.any(src.read(1)):
                hit.add(chip_id)
    return sorted(hit)


def warn_labelled_chips(mask_paths: Iterable[tuple[str, Path]]) -> list[str]:
    """Log the background chips whose masks are not all background; returns their ids."""
    hit = chips_with_labels(mask_paths)
    if hit:
        logger.warning(
            f"{len(hit):,} background chips have field pixels in their masks (a field next to "
            f"the cell); check them in the review: {_ids(hit)}"
        )
    return hit
