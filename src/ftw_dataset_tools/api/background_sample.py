"""Select the background chips of a source from its yearly candidates.

The candidates of one source (one file per year, from
:func:`~ftw_dataset_tools.api.background.find_background_candidates`) are selected
(fieldsoftheworld/benchmark-data-catalog#62). There is no default share of background
chips: by default every candidate is taken (with the ocean cap below), and
``target_fraction`` caps each year at a share of its chips. The share is to be decided
by an experiment.

* The selection is frozen: given the previous selection (the committed record), every
  chip in it is kept with its year, whatever the hashes would pick now, and new picks
  come only from cells not in it in any year. Adding a year or topping up never
  changes a chip already chosen. A previous chip that is no longer a candidate (the
  register now has a field there) or is now excluded is kept and reported as needing
  a decision; it is left out only when asked (``drop_stale``).
* Cells that must stay out for good (dropped stale chips, chips rejected in the visual
  review) go into the committed exclude record (``exclude``, by year or for every year),
  so no later run picks them again.
* Each new cell gets one year, chosen by rendezvous hashing of its id over the years of
  the source's datasets that cover it (the year with the largest hash of ``year:id``),
  so a cell that is empty every year appears once and the years are mixed evenly. A
  dataset covers every cell unless it has a coverage file (the cells of its region,
  from ``find_background_candidates(region_cells_file=...)``): datasets of one source
  can then have different regions, such as a national register and regional ones of
  another year. Where several datasets of the chosen year cover a cell, a second hash
  (of ``dataset:id``) gives it to one of them.
* A cell is taken only if it is a candidate of every dataset covering it, in every
  year: a background chip has no field in any register of its source that covers it
  (land that is a field in some years, rotation or fallow, stays out), and a cell that
  is not a candidate in its own year is not moved to another year. A previous chip with
  a field in a covering dataset is stale.
* Cells listed as excluded for their year (chips of another dataset that year) stay out.
* Each year takes land cells first, then coastal, then ocean, with ocean capped at
  the land and coastal cells, up to its target if there is one; previous chips count
  toward both.
* Within a class, cells are taken in the order of a hash of their id, so a rerun picks
  the same cells.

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
    from collections.abc import Collection, Iterable, Mapping, Sequence

    import pandas as pd

logger = get_logger(__name__)

#: Columns of the selection file, which is also the record a later run freezes.
OUTPUT_COLUMNS = ("id", "source_dataset", "year", *CANDIDATE_COLUMNS, "geometry", "stale")

_YEAR_SALT = "background-year"
_DATASET_SALT = "background-dataset"
_ORDER_SALT = "background-order"


@dataclass(frozen=True)
class DatasetCandidates:
    """One dataset of a source: its year, candidates file and chip count.

    ``coverage_file`` lists the cells of the dataset's region (column ``id``); None
    when the dataset covers the source's whole region.
    """

    dataset: str
    year: int
    candidates_file: Path
    chip_count: int
    coverage_file: Path | None = None


@dataclass(frozen=True)
class DatasetSelection:
    """What was available to and taken for one dataset.

    ``selected`` counts every chip in the output for the dataset, the ``carried`` ones
    from the previous selection included. ``needs_decision`` lists the previous chips
    that are no longer candidates or are now excluded, with the reason.
    """

    dataset: str
    year: int
    target: int | None
    available: dict[str, int]
    selected: dict[str, int]
    carried: int = 0
    needs_decision: tuple[tuple[str, str], ...] = ()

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

    @property
    def needs_decision(self) -> tuple[tuple[str, int, str], ...]:
        """(id, year, reason) of every previous chip that needs a decision."""
        return tuple((i, d.year, why) for d in self.datasets for i, why in d.needs_decision)


def selection_summary(selection: DatasetSelection) -> str:
    """One line per dataset for a run summary."""
    taken = ", ".join(f"{selection.selected[c]:,}/{selection.available[c]:,} {c}" for c in CLASSES)
    target = "no target" if selection.target is None else f"a target of {selection.target:,}"
    line = (
        f"{selection.dataset}: {selection.total:,} background chips of {target} "
        f"({taken}), {selection.carried:,} kept from the previous selection"
    )
    if selection.needs_decision:
        line += f"; {len(selection.needs_decision):,} previous chips need a decision"
    return line


def hash_key(chip_id: str, salt: str) -> int:
    """A stable 64-bit integer for ``chip_id``: the start of sha256 of ``salt:chip_id``."""
    digest = hashlib.sha256(f"{salt}:{chip_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def assigned_year(chip_id: str, years: Sequence[int]) -> int:
    """The one year of ``years`` a cell may be a background chip in (rendezvous hashing)."""
    return max(years, key=lambda year: (hash_key(f"{year}:{chip_id}", _YEAR_SALT), year))


class Owners:
    """Which dataset of a source each cell may be a background chip of."""

    def __init__(
        self,
        datasets: Sequence[DatasetCandidates],
        coverage: Mapping[str, set[str]],
        candidates: Mapping[str, set[str]] | None = None,
    ):
        self._datasets = sorted(datasets, key=lambda d: (d.year, d.dataset))
        self._coverage = coverage
        self._candidates = candidates

    def fields_in(self, chip_id: str) -> list[str]:
        """The datasets covering the cell that have a field in it (it is not their candidate).

        Empty when the candidates of every dataset are not known.
        """
        if self._candidates is None:
            return []
        return [
            d.dataset
            for d in self.covering(chip_id)
            if chip_id not in self._candidates.get(d.dataset, set())
        ]

    def covering(self, chip_id: str) -> list[DatasetCandidates]:
        """The datasets whose region holds the cell."""
        return [
            d
            for d in self._datasets
            if d.dataset not in self._coverage or chip_id in self._coverage[d.dataset]
        ]

    def uncovered(self, d: DatasetCandidates, chip_ids: Iterable[str]) -> list[str]:
        """The ids of ``d``'s candidates that its own coverage leaves out."""
        coverage = self._coverage.get(d.dataset)
        return [] if coverage is None else [i for i in chip_ids if i not in coverage]

    def owner(self, chip_id: str) -> str:
        """The dataset the cell goes to: computed over every dataset covering it."""
        covering = self.covering(chip_id)
        year = assigned_year(chip_id, sorted({d.year for d in covering}))
        same_year = [d.dataset for d in covering if d.year == year]
        return max(same_year, key=lambda name: (hash_key(f"{name}:{chip_id}", _DATASET_SALT), name))


def target_count(chip_count: int, fraction: float | None) -> int | None:
    """Background chips wanted for a dataset of ``chip_count`` chips (rounded half up).

    None (no cap) when there is no fraction.
    """
    return None if fraction is None else int(chip_count * fraction + 0.5)


def take(
    pool: pd.DataFrame, target: int | None, already: Mapping[str, int] | None = None
) -> pd.DataFrame:
    """Up to ``target`` rows of ``pool``: land, then coastal, then ocean up to land + coastal.

    With no ``target``, every land and coastal row is taken, and ocean up to the cap.

    ``pool`` needs ``id`` and ``background_class``; rows are taken by the hash of the id.
    ``already`` counts chips per class that are selected already: they fill the target
    and count toward the ocean cap.
    """
    import pandas as pd

    already = already or {}
    pool = pool.assign(_order=[hash_key(i, _ORDER_SALT) for i in pool["id"]])
    pool = pool.sort_values(["_order", "id"])
    by_class = {cls: pool[pool["background_class"] == cls] for cls in CLASSES}
    room = len(pool) if target is None else target - sum(already.values())
    land = by_class["land"].head(max(room, 0))
    coastal = by_class["coastal"].head(max(room - len(land), 0))
    room -= len(land) + len(coastal)
    cap = already.get("land", 0) + already.get("coastal", 0) + len(land) + len(coastal)
    ocean = by_class["ocean"].head(max(min(room, cap - already.get("ocean", 0)), 0))
    return pd.concat([land, coastal, ocean]).drop(columns="_order")


def _check(datasets: Sequence[DatasetCandidates], target_fraction: float | None) -> None:
    if not datasets:
        raise BackgroundError("No candidates to select from")
    _check_fraction(target_fraction)
    _check_names([d.dataset for d in datasets])
    for d in datasets:
        _check_dataset(d)
    _check_coverage(datasets)


def _check_fraction(fraction: float | None) -> None:
    if fraction is not None and not 0 < fraction <= 1:
        raise BackgroundError(f"The target fraction must be in (0, 1], got {fraction}")


def _check_coverage(datasets: Sequence[DatasetCandidates]) -> None:
    """All datasets have a coverage file or none: one without would cover every cell, so
    a cell outside its candidates would count as a field in it."""
    without = [d.dataset for d in datasets if d.coverage_file is None]
    if without and len(without) < len(datasets):
        raise BackgroundError(
            f"Coverage files for some datasets but not for {', '.join(without)}: give every "
            "dataset of the source one, or none"
        )


def _check_names(names: list[str]) -> None:
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise BackgroundError(f"Each dataset once, got {', '.join(repeated)} more than once")


def _check_dataset(d: DatasetCandidates) -> None:
    if d.chip_count < 0:
        raise BackgroundError(f"{d.dataset}: chip count must be at least 0")
    if not Path(d.candidates_file).is_file():
        raise BackgroundError(f"{d.dataset}: candidates file not found: {d.candidates_file}")
    if d.coverage_file is not None and not Path(d.coverage_file).is_file():
        raise BackgroundError(f"{d.dataset}: coverage file not found: {d.coverage_file}")


def _read_candidates(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    try:
        return con.execute(
            f"SELECT CAST(id AS VARCHAR) AS id, background_class FROM read_parquet('{sql_path(path)}')"
        ).fetchdf()
    except duckdb.BinderException as err:
        raise BackgroundError(f"{path} is not a background candidates file: {err}") from err
    except duckdb.Error as err:
        raise BackgroundError(f"Could not read the candidates file {path}: {err}") from err


def _read_coverage(con: duckdb.DuckDBPyConnection, d: DatasetCandidates) -> set[str]:
    path = Path(d.coverage_file)
    reader = "read_csv" if path.suffix.lower() == ".csv" else "read_parquet"
    try:
        rows = con.execute(
            f"SELECT DISTINCT CAST(id AS VARCHAR) FROM {reader}('{sql_path(path)}')"
        ).fetchall()
    except duckdb.Error as err:
        raise BackgroundError(
            f"{d.dataset}: could not read the coverage file {path} (column id): {err}"
        ) from err
    return {row[0] for row in rows}


def _pool(
    candidates: pd.DataFrame, d: DatasetCandidates, owners: Owners, excluded: Collection[str]
) -> pd.DataFrame:
    """The candidates that go to dataset ``d``, that no covering dataset has a field in
    (in any year), and that are not excluded.

    Raises:
        BackgroundError: If ``d``'s coverage leaves out some of its candidates (a stale
            or foreign coverage file), as the cell's owner would then be ambiguous.
    """
    uncovered = owners.uncovered(d, candidates["id"])
    if uncovered:
        raise BackgroundError(
            f"{d.dataset}: {len(uncovered):,} candidates are not in its coverage file "
            f"(e.g. {uncovered[0]}); write both from the same background-candidates run"
        )
    # A boolean Series: an empty list would select columns, not rows.
    mine = (
        candidates["id"]
        .map(lambda i: owners.owner(i) == d.dataset and not owners.fields_in(i))
        .astype(bool)
    )
    pool = candidates[mine]
    return pool[~pool["id"].isin(excluded)]


@dataclass(frozen=True)
class _Previous:
    """The previous selection's chips of one year, and every id it holds."""

    rows: pd.DataFrame  # id, source_dataset, background_class (None when not recorded)
    all_ids: frozenset[str]


def _carry(
    previous: _Previous, candidates: pd.DataFrame, excluded: Collection[str], owners: Owners
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """The previous chips with their current class and a ``stale`` flag, and the reasons."""
    rows = previous.rows.drop(columns="background_class").merge(candidates, on="id", how="left")
    reasons = []
    for chip_id, cls in zip(rows["id"], rows["background_class"], strict=True):
        fields = owners.fields_in(chip_id)
        if chip_id in excluded:
            reasons.append((chip_id, "excluded"))
        elif not isinstance(cls, str):
            reasons.append((chip_id, "no longer a candidate"))
        elif fields:
            reasons.append((chip_id, f"a field in {', '.join(fields)}"))
    stale_ids = {i for i, _ in reasons}
    rows = rows.assign(stale=rows["id"].isin(stale_ids))
    old_class = previous.rows.set_index("id")["background_class"]
    rows["background_class"] = rows["background_class"].fillna(rows["id"].map(old_class))
    return rows, reasons


def _counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["background_class"].value_counts().reindex(CLASSES, fill_value=0)
    return {c: int(n) for c, n in counts.items()}


def _select_dataset(
    candidates: pd.DataFrame,
    d: DatasetCandidates,
    owners: Owners,
    excluded: Collection[str],
    fraction: float | None,
    previous: _Previous,
    drop_stale: bool,
) -> tuple[pd.DataFrame, DatasetSelection]:
    import pandas as pd

    carried, reasons = _carry(previous, candidates, excluded, owners)
    if drop_stale:
        carried = carried[~carried["stale"]]
    pool = _pool(candidates, d, owners, excluded)
    pool = pool[~pool["id"].isin(previous.all_ids)]
    target = target_count(d.chip_count, fraction)
    new = take(pool, target, _counts(carried)).assign(source_dataset=d.dataset, stale=False)
    picked = pd.concat([carried, new], ignore_index=True)
    selection = DatasetSelection(
        dataset=d.dataset,
        year=d.year,
        target=target,
        available=_counts(pool),
        selected=_counts(picked),
        carried=len(carried),
        needs_decision=tuple(reasons),
    )
    logger.info(selection_summary(selection))
    rows = picked[["id", "source_dataset", "stale"]].assign(year=d.year)
    return rows, selection


def _write_selection(
    con: duckdb.DuckDBPyConnection,
    datasets: Sequence[DatasetCandidates],
    picked: pd.DataFrame,
    output_path: Path,
    previous_columns: Collection[str],
) -> Path:
    """Write the picks: current chips from their candidates file, stale ones as recorded."""
    con.register("_picked", picked)
    columns = ", ".join(f"c.{c}" for c in CANDIDATE_COLUMNS)
    union = " UNION ALL BY NAME ".join(
        f"SELECT '{_sql_text(d.dataset)}' AS _dataset, * "
        f"FROM read_parquet('{sql_path(d.candidates_file)}')"
        for d in datasets
    )
    stale = _stale_query(previous_columns) if picked["stale"].any() else ""
    query = f"""
        SELECT id, source_dataset, year, {", ".join(CANDIDATE_COLUMNS)}, geometry, stale
        FROM (
            SELECT p.id, p.source_dataset, p.year, p.stale, {columns}, c.geometry
            FROM _picked p JOIN ({union}) c ON c.id = p.id AND c._dataset = p.source_dataset
            WHERE NOT p.stale
            {stale}
        )
        ORDER BY source_dataset, year, id"""
    try:
        return write_geoparquet(output_path, conn=con, query=query)
    finally:
        con.unregister("_picked")


def _sql_text(value: str) -> str:
    return value.replace("'", "''")


def _stale_query(previous_columns: Collection[str]) -> str:
    """UNION part for the stale previous chips, with the columns the previous file records."""
    recorded = [c for c in (*CANDIDATE_COLUMNS, "geometry") if c in previous_columns]
    columns = "".join(f", v.{c}" for c in recorded)
    return f"""UNION ALL BY NAME
        SELECT p.id, p.source_dataset, p.year, p.stale{columns}
        FROM _picked p JOIN _previous v ON v.id = p.id AND v.year = p.year WHERE p.stale"""


def _load_previous(
    con: duckdb.DuckDBPyConnection, path: str | Path | None, datasets: Sequence[DatasetCandidates]
) -> list[str]:
    """Table ``_previous`` from the previous selection file; returns its columns.

    The file must be this function's own earlier output (GeoParquet with every output
    column), so a stale chip is written back, and counted, as it was recorded.

    Raises:
        BackgroundError: If the file is missing, lacks an output column, repeats an id,
            or holds a dataset or year not being selected.
    """
    if path is None:
        con.execute(
            "CREATE TEMP TABLE _previous (id VARCHAR, year BIGINT, source_dataset VARCHAR, "
            "background_class VARCHAR)"
        )
        return ["id", "year", "source_dataset", "background_class"]
    path = Path(path)
    if not path.is_file():
        raise BackgroundError(f"Previous selection not found: {path}")
    try:
        con.execute(
            f"CREATE TEMP TABLE _previous AS SELECT * FROM read_parquet('{sql_path(path)}')"
        )
    except duckdb.Error as err:
        raise BackgroundError(
            f"Could not read the previous selection {path} (an earlier select-background "
            f"output): {err}"
        ) from err
    columns = [row[0] for row in con.execute("DESCRIBE _previous").fetchall()]
    _check_previous(con, path, columns, datasets)
    return columns


def _check_previous(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    columns: list[str],
    datasets: Sequence[DatasetCandidates],
) -> None:
    _check_previous_columns(path, columns)
    repeated = con.execute("SELECT count(*) - count(DISTINCT id) FROM _previous").fetchone()[0]
    if repeated:
        raise BackgroundError(f"{path} lists {repeated:,} chip ids more than once")
    recorded = con.execute(
        "SELECT list(DISTINCT (CAST(source_dataset AS VARCHAR), year)) FROM _previous"
    ).fetchone()[0]
    known = {(d.dataset, d.year) for d in datasets}
    other = sorted(f"{n} {y}" for n, y in map(_pair, recorded or ()) if (n, y) not in known)
    if other:
        raise BackgroundError(
            f"{path} has chips of datasets without a candidates file: {', '.join(other)}; "
            "pass every dataset of the source"
        )


def _check_previous_columns(path: Path, columns: list[str]) -> None:
    missing = [c for c in OUTPUT_COLUMNS if c not in columns]
    if missing:
        raise BackgroundError(
            f"{path} is not an earlier select-background output: it has no "
            f"{', '.join(missing)} column"
        )


def _pair(row) -> tuple[str, int]:
    """(dataset, year) from a DuckDB struct, which comes back as a dict or a tuple."""
    values = list(row.values()) if isinstance(row, dict) else list(row)
    return str(values[0]), int(values[1])


def _previous_for(con: duckdb.DuckDBPyConnection, dataset: str) -> _Previous:
    rows = con.execute(
        "SELECT CAST(id AS VARCHAR) AS id, CAST(source_dataset AS VARCHAR) AS source_dataset, "
        "CAST(background_class AS VARCHAR) AS background_class FROM _previous "
        "WHERE CAST(source_dataset AS VARCHAR) = ? ORDER BY id",
        [dataset],
    ).fetchdf()
    ids = {row[0] for row in con.execute("SELECT CAST(id AS VARCHAR) FROM _previous").fetchall()}
    return _Previous(rows=rows, all_ids=frozenset(ids))


def select_background(
    datasets: Sequence[DatasetCandidates],
    output_file: str | Path,
    *,
    target_fraction: float | None = None,
    exclude: Mapping[int | None, Collection[str]] | None = None,
    previous: str | Path | None = None,
    drop_stale: bool = False,
) -> SelectionResult:
    """Write the background chips selected from one source's candidates across its years.

    Args:
        datasets: The source's datasets; a cell's year is picked from the years of
            those that cover it (all, unless they have coverage files).
        output_file: GeoParquet of the selected cells: ``id``, ``source_dataset``,
            ``year``, the candidate columns, ``geometry`` and ``stale`` (a previous
            chip that is no longer a candidate or is now excluded).
        target_fraction: Cap on background chips per dataset, as a share of its chips.
            None (the default) takes every candidate: there is no default share, as it
            is to be decided by an experiment.
        exclude: Chip ids to leave out, by year; ids under ``None`` are left out in
            every year.
        previous: The previous selection: this function's earlier output, the committed
            record. Its chips are kept as they are and no new pick repeats one of its
            ids. Stale chips are written as the file records them.
        drop_stale: Leave the stale previous chips out instead of keeping them. A
            dropped id is blocked only in this run: add it to the committed exclude
            record, as for chips rejected in the visual review, to keep it out.

    Raises:
        BackgroundError: If the inputs are unusable (no datasets, two in one year, a
            missing or malformed candidates, coverage or previous file, a fraction
            outside (0, 1]).
    """
    import pandas as pd

    _check(datasets, target_fraction)
    exclude = exclude or {}
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        coverage = {d.dataset: _read_coverage(con, d) for d in datasets if d.coverage_file}
        frames_by_dataset = {
            d.dataset: _read_candidates(con, Path(d.candidates_file)) for d in datasets
        }
        candidate_ids = {name: set(frame["id"]) for name, frame in frames_by_dataset.items()}
        owners = Owners(datasets, coverage, candidate_ids)
        previous_columns = _load_previous(con, previous, datasets)
        frames, selections = [], []
        for d in sorted(datasets, key=lambda d: (d.year, d.dataset)):
            excluded = set(exclude.get(d.year, ())) | set(exclude.get(None, ()))
            rows, selection = _select_dataset(
                frames_by_dataset[d.dataset],
                d,
                owners,
                excluded,
                target_fraction,
                _previous_for(con, d.dataset),
                drop_stale,
            )
            frames.append(rows)
            selections.append(selection)
        picked = pd.concat(frames)
        repeated = sorted(set(picked["id"][picked["id"].duplicated()]))
        if repeated:  # a guard: ownership and the frozen ids should make this impossible
            raise BackgroundError(f"{len(repeated):,} cells picked twice, e.g. {repeated[0]}")
        output_path = _write_selection(con, datasets, picked, Path(output_file), previous_columns)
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
