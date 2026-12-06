"""Select the background chips of a source from its yearly candidates.

The candidates of one source (one file per year, from
:func:`~ftw_dataset_tools.api.background.find_background_candidates`) are sampled to
about ``target_fraction`` of each year's chips (fieldsoftheworld/benchmark-data-catalog#62):

* Each cell gets one year, chosen by rendezvous hashing of its id over the source's
  years (the year with the largest hash of ``year:id``), so a cell that is empty every
  year appears once, the years are mixed evenly, and adding a year to a source moves
  only the cells that the new year wins (about 1 in n + 1).
* A cell that is not a candidate in its year stays out; it is not moved to another
  year. This favours cells that never hold a field over land that is a field in some
  years (rotation, fallow), which is intended: they make cleaner negatives.
* Cells listed as excluded for their year (chips of another dataset that year) stay out.
* Each year takes land cells first, then coastal, then ocean, with ocean capped at
  the land and coastal cells taken, up to its target.
* Within a class, cells are taken in the order of a hash of their id, so a rerun picks
  the same cells, and new candidates only displace picked cells they outrank.

Hashes are sha256 of a salted chip id.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from ftw_dataset_tools.api.background import CANDIDATE_COLUMNS, CLASSES, BackgroundError
from ftw_dataset_tools.api.geo import ensure_spatial_loaded, sql_path, write_geoparquet
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    import pandas as pd

logger = get_logger(__name__)

#: Share of a dataset's chips to add as background chips.
DEFAULT_TARGET_FRACTION = 0.05

_YEAR_SALT = "background-year"
_ORDER_SALT = "background-order"


@dataclass(frozen=True)
class DatasetCandidates:
    """One dataset (a source in one year): its candidates file and its chip count."""

    dataset: str
    year: int
    candidates_file: Path
    chip_count: int


@dataclass(frozen=True)
class DatasetSelection:
    """What was available to and taken for one dataset."""

    dataset: str
    year: int
    target: int
    available: dict[str, int]
    selected: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.selected.values())


@dataclass(frozen=True)
class SelectionResult:
    """Outcome of :func:`select_background`."""

    output_path: Path
    datasets: tuple[DatasetSelection, ...]

    @property
    def total(self) -> int:
        return sum(d.total for d in self.datasets)


def selection_summary(selection: DatasetSelection) -> str:
    """One line per dataset for a run summary."""
    taken = ", ".join(f"{selection.selected[c]:,}/{selection.available[c]:,} {c}" for c in CLASSES)
    return (
        f"{selection.dataset}: {selection.total:,} background chips of a target of "
        f"{selection.target:,} ({taken})"
    )


def hash_key(chip_id: str, salt: str) -> int:
    """A stable 64-bit integer for ``chip_id``: the start of sha256 of ``salt:chip_id``."""
    digest = hashlib.sha256(f"{salt}:{chip_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def assigned_year(chip_id: str, years: Sequence[int]) -> int:
    """The one year of ``years`` a cell may be a background chip in (rendezvous hashing)."""
    return max(years, key=lambda year: (hash_key(f"{year}:{chip_id}", _YEAR_SALT), year))


def target_count(chip_count: int, fraction: float) -> int:
    """Background chips wanted for a dataset of ``chip_count`` chips (rounded half up)."""
    return int(chip_count * fraction + 0.5)


def take(pool: pd.DataFrame, target: int) -> pd.DataFrame:
    """Up to ``target`` rows of ``pool``: land, then coastal, then ocean up to land + coastal.

    ``pool`` needs ``id`` and ``background_class``; rows are taken by the hash of the id.
    """
    import pandas as pd

    pool = pool.assign(_order=[hash_key(i, _ORDER_SALT) for i in pool["id"]])
    pool = pool.sort_values(["_order", "id"])
    by_class = {cls: pool[pool["background_class"] == cls] for cls in CLASSES}
    land = by_class["land"].head(target)
    coastal = by_class["coastal"].head(target - len(land))
    taken = len(land) + len(coastal)
    ocean = by_class["ocean"].head(min(target - taken, taken))
    return pd.concat([land, coastal, ocean]).drop(columns="_order")


def _check(datasets: Sequence[DatasetCandidates], target_fraction: float) -> None:
    if not datasets:
        raise BackgroundError("No candidates to select from")
    if not 0 < target_fraction <= 1:
        raise BackgroundError(f"The target fraction must be in (0, 1], got {target_fraction}")
    _check_years([d.year for d in datasets])
    for d in datasets:
        _check_dataset(d)


def _check_years(years: list[int]) -> None:
    if len(set(years)) != len(years):
        raise BackgroundError(f"One dataset per year, got years {sorted(years)}")


def _check_dataset(d: DatasetCandidates) -> None:
    if d.chip_count < 0:
        raise BackgroundError(f"{d.dataset}: chip count must be at least 0")
    if not Path(d.candidates_file).is_file():
        raise BackgroundError(f"{d.dataset}: candidates file not found: {d.candidates_file}")


def _read_candidates(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    try:
        return con.execute(
            f"SELECT id, background_class FROM read_parquet('{sql_path(path)}')"
        ).fetchdf()
    except duckdb.BinderException as err:
        raise BackgroundError(f"{path} is not a background candidates file: {err}") from err
    except duckdb.Error as err:
        raise BackgroundError(f"Could not read the candidates file {path}: {err}") from err


def _pool(
    candidates: pd.DataFrame, year: int, years: Sequence[int], excluded: Collection[str]
) -> pd.DataFrame:
    """The candidates whose year is ``year`` and that are not excluded."""
    mine = [assigned_year(i, years) == year for i in candidates["id"]]
    pool = candidates[mine]
    return pool[~pool["id"].isin(excluded)]


def _select_dataset(
    con: duckdb.DuckDBPyConnection,
    d: DatasetCandidates,
    years: Sequence[int],
    excluded: Collection[str],
    fraction: float,
) -> tuple[pd.DataFrame, DatasetSelection]:
    import pandas as pd

    pool = _pool(_read_candidates(con, Path(d.candidates_file)), d.year, years, excluded)
    target = target_count(d.chip_count, fraction)
    picked = take(pool, target)
    counts = {
        name: frame["background_class"].value_counts().reindex(CLASSES, fill_value=0)
        for name, frame in (("available", pool), ("selected", picked))
    }
    selection = DatasetSelection(
        dataset=d.dataset,
        year=d.year,
        target=target,
        available={c: int(n) for c, n in counts["available"].items()},
        selected={c: int(n) for c, n in counts["selected"].items()},
    )
    logger.info(selection_summary(selection))
    rows = pd.DataFrame({"id": picked["id"].to_numpy(), "source_dataset": d.dataset})
    return rows.assign(year=d.year), selection


def _write_selection(
    con: duckdb.DuckDBPyConnection,
    datasets: Sequence[DatasetCandidates],
    picked: pd.DataFrame,
    output_path: Path,
) -> Path:
    con.register("_picked", picked)
    columns = ", ".join(f"c.{c}" for c in CANDIDATE_COLUMNS)
    union = " UNION ALL BY NAME ".join(
        f"SELECT '{d.dataset.replace(chr(39), chr(39) * 2)}' AS source_dataset, * "
        f"FROM read_parquet('{sql_path(d.candidates_file)}')"
        for d in datasets
    )
    query = f"""
        SELECT p.id, p.source_dataset, p.year, {columns}, c.geometry
        FROM _picked p JOIN ({union}) c
          ON c.id = p.id AND c.source_dataset = p.source_dataset
        ORDER BY p.source_dataset, p.id"""
    try:
        return write_geoparquet(output_path, conn=con, query=query)
    finally:
        con.unregister("_picked")


def select_background(
    datasets: Sequence[DatasetCandidates],
    output_file: str | Path,
    *,
    target_fraction: float = DEFAULT_TARGET_FRACTION,
    exclude: Mapping[int | None, Collection[str]] | None = None,
) -> SelectionResult:
    """Write the background chips selected from one source's candidates across its years.

    Args:
        datasets: The source's datasets, one per year; their years are the years the
            cells are spread over.
        output_file: GeoParquet of the selected cells: ``id``, ``source_dataset``,
            ``year``, the candidate columns and ``geometry``.
        target_fraction: Background chips per dataset as a share of its chips.
        exclude: Chip ids to leave out, by year; ids under ``None`` are left out in
            every year.

    Raises:
        BackgroundError: If the inputs are unusable (no datasets, two in one year, a
            missing or malformed candidates file, a fraction outside (0, 1]).
    """
    import pandas as pd

    _check(datasets, target_fraction)
    exclude = exclude or {}
    years = sorted(d.year for d in datasets)
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        frames, selections = [], []
        for d in sorted(datasets, key=lambda d: d.year):
            excluded = set(exclude.get(d.year, ())) | set(exclude.get(None, ()))
            rows, selection = _select_dataset(con, d, years, excluded, target_fraction)
            frames.append(rows)
            selections.append(selection)
        output_path = _write_selection(con, datasets, pd.concat(frames), Path(output_file))
    finally:
        con.close()
    return SelectionResult(output_path=output_path, datasets=tuple(selections))


def read_exclude_file(path: str | Path) -> dict[int | None, set[str]]:
    """Excluded chip ids by year from a Parquet or CSV file with ``id`` and optional ``year``.

    Rows without a year (or a file without a ``year`` column) exclude the id in every year.

    Raises:
        BackgroundError: If the file is missing or has no ``id`` column.
    """
    path = Path(path)
    if not path.is_file():
        raise BackgroundError(f"Exclude file not found: {path}")
    reader = "read_csv" if path.suffix.lower() == ".csv" else "read_parquet"
    con = duckdb.connect(":memory:")
    try:
        return _excluded_ids(con, path, reader)
    finally:
        con.close()


def _excluded_ids(
    con: duckdb.DuckDBPyConnection, path: Path, reader: str
) -> dict[int | None, set[str]]:
    source = f"{reader}('{sql_path(path)}')"
    columns = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    if "id" not in columns:
        raise BackgroundError(f"{path} has no 'id' column")
    year = "CAST(year AS BIGINT)" if "year" in columns else "NULL::BIGINT"
    rows = con.execute(
        f"SELECT {year} AS y, list(DISTINCT CAST(id AS VARCHAR)) FROM {source} GROUP BY y"
    ).fetchall()
    return {y: set(ids) for y, ids in rows}
