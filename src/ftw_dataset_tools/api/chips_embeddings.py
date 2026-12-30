"""One AlphaEarth embedding per chip: the mean and std of the chip's 10 m AEF pixels.

For each chip the annual AlphaEarth Foundations (AEF) embedding of the chip's year is read
and summarised over the chip's 2 km footprint: ``aef_mean`` and ``aef_std`` (64 float32
each, per dimension, over the valid pixels) and ``aef_pixels`` (how many pixels that was).
The result is a sidecar keyed by (dataset, id) for the catalog to publish, and the input of
``chips-clusters`` for the diversity subset.

Which rows: by default the round-1 row of every location, as :func:`round_one_rows` of
``chip_subsets`` picks it (the row ranked first for the diversity strategy; only rows of the
open pool). ``all_rows`` embeds every row of the chips table instead.

Pixels and grid: as for field embeddings (``field_embeddings.py``). The chip polygon
(EPSG:4326 in the chips table) is projected into the UTM zone of its centre, in the
northern-hemisphere CRS ``EPSG:326NN`` (negative northings south of the equator), and a pixel
belongs to the chip when its centre is inside the polygon. Pixels with no data (-128) are
left out; values are dequantised first, ``sign(q) * (|q| / 127.5) ** 2``. The std is the
population std over the chip's valid pixels. A chip with no valid pixel has 0 pixels and null
vectors.

Year: the chips table's ``year`` column, else the ``_YYYY`` of the dataset name
(``at_2021``, ``at_2021_background``).

Work is grouped by AEF COG: the chips whose centre lies in one COG form a task (split into
chunks), which opens that COG once and reads the chips in north-south order so GDAL's block
cache serves neighbours. The tasks of all datasets share one pool of ``workers`` threads, so
small datasets, with a task or two each, run side by side. Datasets are loaded only as the pool
needs tasks: at most ``2 * workers`` tasks are submitted and not finished, so at most that many
datasets, plus the one being submitted, are in memory.

Memory: almost all of it is GDAL's block cache, which holds decoded COG blocks for the whole
process. An AEF COG is 8192 x 8192 pixels in 64 bands, so 1024 rows of it take 512 MB and all of
it 4 GB; GDAL's default limit is 5% of the machine's memory whatever the number of workers. The
run limits it to ``BLOCK_CACHE_PER_WORKER`` per worker, and to half of the memory available.
``GDAL_CACHEMAX`` in the environment replaces that limit.

The run is resumable per dataset: each is written to ``<output>.parts/<dataset>.parquet`` as it
finishes, and a rerun reuses a part written for the same chips and code. When a dataset fails,
no new tasks start, the running ones finish, the datasets that this completes are written, and
the error is raised. A finished run deletes the parts.

AlphaEarth Foundations Satellite Embedding dataset: Google and Google DeepMind, CC BY 4.0
(https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL),
read from the copy on Source Cooperative (tge-labs/aef). The attribution is in the output's
metadata.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
import rasterio
import shapely
from pyproj import CRS
from rasterio.features import geometry_mask
from rasterio.transform import from_origin

from ftw_dataset_tools.api import chip_subsets, field_embeddings
from ftw_dataset_tools.api.chips_io import parquet_columns
from ftw_dataset_tools.api.field_embeddings import (
    AEF_INDEX,
    BANDS,
    NODATA,
    PIXEL_M,
    AefSource,
    Window,
    _to_zone,
    _usable,
    _vectors,
    _with_retries,
    available_memory,
    dequantize,
    utm_zone,
)
from ftw_dataset_tools.api.geo import (
    detect_crs,
    detect_geometry_column,
    ensure_spatial_loaded,
    sql_path,
)
from ftw_dataset_tools.api.land_cover_table import YEAR_FROM_DATASET
from ftw_dataset_tools.api.logging_config import capture_logs, get_logger, replay

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from contextlib import AbstractContextManager

__all__ = [
    "DEFAULT_WORKERS",
    "METADATA_KEY",
    "OUTPUT_COLUMNS",
    "ChipEmbeddingsError",
    "ChipEmbeddingsResult",
    "chips_embeddings",
]

logger = get_logger(__name__)

DEFAULT_WORKERS = 8
#: Chips per task: bounds how long a task holds its COG handles and how much work a failure loses.
TASK_CHIPS = 2000
#: GDAL block cache per worker, in bytes. A task goes through its COG from north to south, so it
#: needs the row of blocks it is in and, for chips on the edge, the next: 2 rows of 512 MB. With
#: less, blocks are read and decoded again.
BLOCK_CACHE_PER_WORKER = 1024**3
#: A chip wider or taller than this (m, in its zone) is not a chip footprint (an antimeridian
#: polygon, say); it is left empty instead of reading a huge window.
MAX_CHIP_M = 20_000.0
#: Key of the JSON description (attribution included) in the output's key-value metadata.
METADATA_KEY = b"ftw:chips_embeddings"
#: Bump when a code change alters the values, so older parts are not reused.
FORMAT_VERSION = 1
AEF_YEARS = range(2017, 2026)
ATTRIBUTION = (
    "AlphaEarth Foundations Satellite Embedding dataset (annual), Google and Google DeepMind, "
    "CC BY 4.0"
)

OUTPUT_COLUMNS = ("dataset", "id", "aef_year", "aef_pixels", "aef_mean", "aef_std")
_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("id", pa.string()),
        ("aef_year", pa.int32()),
        ("aef_pixels", pa.int32()),
        ("aef_mean", pa.list_(pa.float32())),
        ("aef_std", pa.list_(pa.float32())),
    ]
)


class ChipEmbeddingsError(Exception):
    """The chips table is unusable, or a dataset has no year."""


@dataclass(frozen=True)
class ChipEmbeddingsResult:
    output_path: Path
    chips: int
    chips_with_pixels: int
    datasets: int
    datasets_resumed: int


# ---- the chips to embed ----------------------------------------------------


def _load_chips(con: duckdb.DuckDBPyConnection, chips: Path, all_rows: bool) -> None:
    """Create ``todo`` (dataset, id, year, wkb) with the rows to embed."""
    columns = parquet_columns(chips)
    geom_col = detect_geometry_column(chips) or "geometry"
    needed = ["dataset", "id", geom_col]
    if not all_rows:
        needed += [*chip_subsets.ROUND_ONE_COLUMNS[2:]]
    missing = [c for c in dict.fromkeys(needed) if c not in columns]
    if missing:
        raise ChipEmbeddingsError(f"{chips} has no {', '.join(missing)} column")
    crs = detect_crs(chips, geom_col).authority_code
    if crs is not None and crs.upper() not in {"EPSG:4326", "OGC:CRS84"}:
        raise ChipEmbeddingsError(f"Chips must be in EPSG:4326 (got {crs}): {chips}")
    from_name = f"TRY_CAST(regexp_extract(dataset, '{YEAR_FROM_DATASET}', 1) AS INTEGER)"
    year = f'COALESCE(TRY_CAST("year" AS INTEGER), {from_name})' if "year" in columns else from_name
    optional = ("background", "split_admin2_v1", "license_category", "year")
    keep = ["dataset", "id", geom_col, *[c for c in optional if c in columns]]
    con.execute(
        "CREATE TEMP VIEW chips_src AS SELECT "
        + ", ".join(f'"{c}"' for c in keep)
        + f" FROM read_parquet('{sql_path(chips)}')"
    )
    if all_rows:
        dupes = con.execute(
            "SELECT count(*) FROM (SELECT 1 FROM chips_src GROUP BY dataset, id HAVING count(*) > 1)"
        ).fetchone()[0]
        if dupes:
            raise ChipEmbeddingsError(f"{chips} has {dupes:,} duplicate (dataset, id) rows")
        selected = "(SELECT dataset, id FROM chips_src)"
    else:
        try:
            selected = "(" + chip_subsets.round_one_rows(con, "chips_src").sql_query() + ")"
        except chip_subsets.ChipSubsetsError as err:
            raise ChipEmbeddingsError(str(err)) from err
    con.execute(f"""
        CREATE TEMP TABLE todo AS
        SELECT s.dataset::VARCHAR AS dataset, s.id::VARCHAR AS id, {year} AS year,
               ST_AsWKB(s."{geom_col}") AS wkb
        FROM chips_src s JOIN {selected} r USING (dataset, id)
        WHERE s."{geom_col}" IS NOT NULL
    """)
    no_year = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT dataset FROM todo WHERE year IS NULL ORDER BY 1"
        ).fetchall()
    ]
    if no_year:
        raise ChipEmbeddingsError(
            f"No year (no year column, and no _YYYY in the name) for: {', '.join(no_year)}"
        )
    mixed = [
        r[0]
        for r in con.execute(
            "SELECT dataset FROM todo GROUP BY dataset HAVING count(DISTINCT year) > 1 ORDER BY 1"
        ).fetchall()
    ]
    if mixed:
        raise ChipEmbeddingsError(f"More than one year within a dataset: {', '.join(mixed)}")


# ---- reading ---------------------------------------------------------------


class _Borrowed:
    """A dataset handle lent for one read: leaving the ``with`` does not close it."""

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def __enter__(self) -> Any:
        return self.dataset

    def __exit__(self, *_exc: object) -> None:
        return None


class _Handles:
    """The COGs a task has opened, kept for its chips and closed together.

    A handle belongs to the thread that opened it; a task runs on one thread.
    """

    def __init__(self) -> None:
        self._open: dict[str, Any] = {}

    def open(self, path: str) -> _Borrowed:
        if path not in self._open:
            self._open[path] = rasterio.open(path)
        return _Borrowed(self._open[path])

    def close(self) -> None:
        for dataset in self._open.values():
            dataset.close()
        self._open.clear()


@dataclass
class _Task:
    zone: int
    index: np.ndarray  # positions in the dataset's rows
    geoms: np.ndarray  # chip polygons in the zone's CRS
    logs: list = field(default_factory=list)


def _chip_window(box: np.ndarray, zone: int) -> Window:
    x0 = np.floor(box[0] / PIXEL_M) * PIXEL_M
    y1 = np.ceil(box[3] / PIXEL_M) * PIXEL_M
    x1 = np.ceil(box[2] / PIXEL_M) * PIXEL_M
    y0 = np.floor(box[1] / PIXEL_M) * PIXEL_M
    return Window(
        zone,
        float(x0),
        float(y1),
        max(round((x1 - x0) / PIXEL_M), 1),
        max(round((y1 - y0) / PIXEL_M), 1),
    )


def chip_statistics(
    codes: np.ndarray, geom: object, window: Window
) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    """Valid pixel count, mean and population std (float64, 64 values) of a chip.

    ``codes`` are the window's int8 codes, shaped (BANDS, height, width). A pixel counts when
    its centre is inside ``geom`` and it has data in every band. Without such a pixel, the
    count is 0 and mean and std are None.
    """
    inside = ~geometry_mask(
        [geom],
        out_shape=(window.height, window.width),
        transform=from_origin(window.x0, window.y1, PIXEL_M, PIXEL_M),
        all_touched=False,
    )
    flat = codes[:, inside]
    flat = flat[:, (flat != NODATA).all(axis=0)]
    if flat.shape[1] == 0:
        return 0, None, None
    values = dequantize(flat).astype(np.float64)
    return flat.shape[1], values.mean(axis=1), values.std(axis=1)


class _Results:
    """The statistics of a dataset's rows, filled in by the tasks."""

    def __init__(self, n: int) -> None:
        self.pixels = np.zeros(n, np.int32)
        self.mean = np.full((n, BANDS), np.nan, np.float32)
        self.std = np.full((n, BANDS), np.nan, np.float32)

    def set(self, i: int, pixels: int, mean: np.ndarray | None, std: np.ndarray | None) -> None:
        self.pixels[i] = pixels
        if mean is not None:
            self.mean[i], self.std[i] = mean, std


def _read(view: AefSource, handles: _Handles, window: Window) -> np.ndarray:
    """One window; a failed read drops the task's handles so the retry reopens the COGs."""
    try:
        return view.read(window)
    except Exception:
        handles.close()
        raise


def _run_task(task: _Task, source: AefSource, results: _Results) -> None:
    """Embed one task's chips, reading each COG once through a shared handle."""
    with capture_logs(task.logs):
        handles = _Handles()
        view = source.with_opener(handles.open)
        try:
            boxes = shapely.bounds(task.geoms)
            size = boxes[:, 2:] - boxes[:, :2]
            usable = _usable(boxes) & np.all(size < MAX_CHIP_M, axis=1)
            for j, i in enumerate(task.index):
                if not usable[j]:
                    continue
                window = _chip_window(boxes[j], task.zone)
                codes = _with_retries(lambda w=window: _read(view, handles, w), f"AEF {window}")
                results.set(int(i), *chip_statistics(codes, task.geoms[j], window))
        finally:
            handles.close()


def _tasks(source: AefSource, geoms: np.ndarray) -> list[_Task]:
    """Group chips by the AEF COG holding their centre; chips outside every COG are dropped.

    Chips of a COG are ordered north to south, then west to east, for the block cache.
    """
    lon = shapely.bounds(geoms)[:, [0, 2]]
    geoms = np.where((lon[:, 1] - lon[:, 0]) <= 180, geoms, None)  # across the antimeridian
    centres = shapely.centroid(geoms)
    valid = ~shapely.is_missing(geoms) & ~shapely.is_empty(geoms)
    zones = np.where(valid, utm_zone(np.nan_to_num(shapely.get_x(centres))), 0)
    tasks: list[_Task] = []
    for zone in np.unique(zones[valid]):
        rows = np.flatnonzero(zones == zone)
        tiles = source.tiles(int(zone))
        if not tiles:
            continue
        projected = _to_zone(geoms[rows], CRS.from_epsg(4326), int(zone))
        pts = shapely.centroid(projected)
        # Tile bounds are in the tile's own CRS; southern zones sit 10,000 km north of 326NN.
        boxes = shapely.box(
            [t.west for t in tiles],
            [t.south_edge - (10_000_000.0 if t.south else 0.0) for t in tiles],
            [t.east for t in tiles],
            [t.north - (10_000_000.0 if t.south else 0.0) for t in tiles],
        )
        hit_pt, hit_tile = shapely.STRtree(boxes).query(pts, predicate="intersects")
        _, first = np.unique(hit_pt, return_index=True)  # a point on a tile edge: first tile
        hit_pt, hit_tile = hit_pt[first], hit_tile[first]
        if hit_pt.size < rows.size:
            logger.info(f"{rows.size - hit_pt.size:,} chips of zone {zone} have no AEF tile")
        for tile in np.unique(hit_tile):
            mine = hit_pt[hit_tile == tile]
            order = np.lexsort((shapely.get_x(pts[mine]), -shapely.get_y(pts[mine])))
            mine = mine[order]
            for start in range(0, mine.size, TASK_CHIPS):
                part = mine[start : start + TASK_CHIPS]
                tasks.append(_Task(int(zone), rows[part], projected[part]))
    return tasks


def _vector_column(values: np.ndarray, pixels: np.ndarray) -> pa.Array:
    return _vectors(values, pixels == 0)


@dataclass
class _Job:
    """A dataset to embed. Its rows are loaded by :func:`_load`, just before its tasks run."""

    dataset: str
    year: int
    chips: int
    source: AefSource | None  # None: the year has no AEF tiles
    part: Path
    signature: dict
    ids: list[str] = field(default_factory=list)
    tasks: list[_Task] = field(default_factory=list)
    results: _Results = field(default_factory=lambda: _Results(0))
    unfinished: int = 0  # tasks that have not succeeded
    failed: bool = False
    logs: list = field(default_factory=list)

    def replay_logs(self) -> None:
        """Emit what loading and the tasks logged, in task order, once."""
        for logs in (self.logs, *(task.logs for task in self.tasks)):
            replay(logs)
            logs.clear()

    def fail(self, err: Exception) -> None:
        """Log the dataset's first error, after its logs."""
        if not self.failed:
            self.failed = True
            self.replay_logs()
            logger.error(f"{self.dataset} failed: {err}")


def _load(con: duckdb.DuckDBPyConnection, job: _Job) -> _Job:
    """Read the dataset's rows from ``todo`` and split them into tasks."""
    data = con.execute(
        "SELECT id, wkb FROM todo WHERE dataset = ? ORDER BY id", [job.dataset]
    ).fetchall()
    job.ids = [r[0] for r in data]
    job.results = _Results(len(data))
    if job.source is not None:
        with capture_logs(job.logs):
            job.tasks = _tasks(job.source, np.asarray(shapely.from_wkb([r[1] for r in data])))
    job.unfinished = len(job.tasks)
    return job


def _dataset_table(job: _Job) -> pa.Table:
    """The output rows of a dataset whose tasks are done."""
    n, results = len(job.ids), job.results
    return pa.table(
        {
            "dataset": pa.array([job.dataset] * n, pa.string()),
            "id": pa.array(job.ids, pa.string()),
            "aef_year": pa.array(np.full(n, job.year), pa.int32()),
            "aef_pixels": pa.array(results.pixels, pa.int32()),
            "aef_mean": _vector_column(results.mean, results.pixels),
            "aef_std": _vector_column(results.std, results.pixels),
        },
        schema=_SCHEMA,
    )


# ---- running datasets concurrently -----------------------------------------


def _block_cache(workers: int) -> AbstractContextManager:
    """Limit GDAL's block cache for the run (see the module docstring)."""
    if "GDAL_CACHEMAX" in os.environ:
        return nullcontext()
    size = workers * BLOCK_CACHE_PER_WORKER
    memory = available_memory()
    if memory is not None and size > memory // 2:
        size = memory // 2
        enough = size // BLOCK_CACHE_PER_WORKER
        logger.warning(
            f"The block cache for {workers} worker(s) is more than half of the memory, so COG "
            f"blocks may be read more than once{f'; {enough} would have enough' if enough else ''}"
        )
    logger.info(f"GDAL block cache: at most {size / 1024**3:.1f} GB for {workers} workers")
    return rasterio.Env(GDAL_CACHEMAX=size)


class _Runner:
    """Runs the tasks of many datasets on one pool, calling ``finish`` as each dataset is done.

    ``finish`` and the loading of datasets run on the calling thread; only tasks are concurrent.
    """

    def __init__(self, workers: int, finish: Callable[[_Job], None]) -> None:
        self._limit = 2 * workers
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._finish = finish
        self._pending: dict[Future, _Job] = {}
        self._errors: list[Exception] = []

    def run(self, jobs: Iterable[_Job]) -> None:
        """Run all jobs; raises the first error after the running tasks have finished."""
        try:
            self._submit(jobs)
            while self._pending and not self._errors:
                self._settle(wait(self._pending, return_when=FIRST_COMPLETED).done)
        except Exception as err:  # loading a dataset failed
            self._errors.append(err)
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._settle({f for f in self._pending if not f.cancelled()})
        if self._errors:
            raise self._errors[0]

    def _submit(self, jobs: Iterable[_Job]) -> None:
        """Submit every task, waiting for room; stops at the first error."""
        for job in jobs:
            if not job.tasks:
                try:
                    self._finish(job)
                except Exception as err:
                    job.fail(err)
                    raise
            for task in job.tasks:
                if len(self._pending) >= self._limit:
                    self._settle(wait(self._pending, return_when=FIRST_COMPLETED).done)
                if self._errors:
                    return
                future = self._pool.submit(_run_task, task, job.source, job.results)
                self._pending[future] = job

    def _settle(self, done: set[Future]) -> None:
        """Take finished tasks, in the order they were submitted."""
        for future in [f for f in self._pending if f in done]:
            job = self._pending.pop(future)
            try:
                future.result()
                job.unfinished -= 1
                if job.unfinished == 0:
                    self._finish(job)
            except Exception as err:
                self._errors.append(err)
                job.fail(err)


# ---- parts -----------------------------------------------------------------


def parts_dir_for(output: Path | str) -> Path:
    out = Path(output)
    return out.with_name(out.name + ".parts")


def _signature(year: int, index: str, all_rows: bool, chips: tuple, tiles: int) -> dict:
    return {
        "format": FORMAT_VERSION,
        "algorithm": field_embeddings.ALGORITHM_VERSION,
        "year": year,
        "index": index,
        "all_rows": all_rows,
        "tiles": tiles,
        "chips": list(chips),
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
    pq.write_table(
        table.replace_schema_metadata({b"ftw:part_signature": json.dumps(signature).encode()}), tmp
    )
    tmp.replace(part)


def _description(index: str, all_rows: bool) -> dict:
    return {
        "product": "AlphaEarth Foundations Satellite Embedding (annual)",
        "attribution": ATTRIBUTION,
        "license": "CC BY 4.0",
        "source": index,
        "dequantization": field_embeddings.DEQUANTIZATION,
        "pixels": "10 m pixels whose centre is inside the chip's 2 km footprint, in the "
        "UTM zone of its centre; pixels with no data are left out",
        "statistics": "per-dimension mean and population std over the valid pixels",
        "rows": "every row" if all_rows else "the round-1 row of each location (chip_subsets)",
        "format_version": FORMAT_VERSION,
    }


def _combine(parts: list[Path], output: Path, index: str, all_rows: bool) -> pa.Table:
    con = duckdb.connect(":memory:")
    try:
        files = ", ".join(f"'{sql_path(p)}'" for p in parts)
        table = (
            con.execute(f"SELECT * FROM read_parquet([{files}]) ORDER BY dataset, id")
            .fetch_arrow_table()
            .cast(_SCHEMA)
            if parts
            else _SCHEMA.empty_table()
        )
    finally:
        con.close()
    meta = {METADATA_KEY: json.dumps(_description(index, all_rows)).encode()}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    pq.write_table(table.replace_schema_metadata(meta), tmp)
    tmp.replace(output)
    return table


# ---- entry point -----------------------------------------------------------


def _open_source(year: int, index: str) -> AefSource | None:
    if year not in AEF_YEARS:
        logger.warning(f"AlphaEarth has no embeddings for {year}; its chips are left empty")
        return None
    source = _with_retries(lambda: AefSource.open(year, index), f"AlphaEarth index {year}")
    if not any(source.tiles(z) for z in range(1, 61)):
        logger.warning(f"The AlphaEarth index has no tiles for {year}; its chips are left empty")
        return None
    return source


def chips_embeddings(
    chips_file: Path | str,
    output_file: Path | str,
    *,
    all_rows: bool = False,
    datasets: Sequence[str] | None = None,
    workers: int = DEFAULT_WORKERS,
    resume: bool = True,
    index: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> ChipEmbeddingsResult:
    """Write the AlphaEarth chip embeddings (see the module docstring) to ``output_file``.

    Args:
        chips_file: Chips (Geo)Parquet in EPSG:4326 with ``dataset``, ``id`` and the footprint;
            for the round-1 rows also ``split_admin2_v1`` and ``license_category``.
        output_file: Parquet to write, sorted by (dataset, id), with ``OUTPUT_COLUMNS``.
        all_rows: Embed every row instead of the round-1 row of each location.
        datasets: Only these datasets (after the round-1 choice, which uses the whole table).
        workers: Threads reading COGs, for the whole run: all datasets share them.
        resume: Reuse the parts an earlier run into the same output finished.
        index: The AEF index Parquet (default: ``AEF_INDEX``, on Source Cooperative).
        on_progress: Called with (chips done, chips to do) after each dataset, in the order
            they finish.

    Raises:
        ChipEmbeddingsError: If the table lacks a column, is not in lon/lat, or a dataset has no
            year. ``SourceFetchError`` if the index or a COG cannot be read after retries.
    """
    chips, output = Path(chips_file), Path(output_file)
    index = index or AEF_INDEX
    parts_dir = parts_dir_for(output)
    if not resume and parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(con)
        _load_chips(con, chips, all_rows)
        rows = con.execute(
            "SELECT dataset, any_value(year), count(*), sum(hash(id, wkb)::HUGEINT) "
            "FROM todo GROUP BY 1 ORDER BY 1"
        ).fetchall()
        if datasets is not None:
            unknown = sorted(set(datasets) - {r[0] for r in rows})
            if unknown:
                raise ChipEmbeddingsError(f"Not in the chips to embed: {', '.join(unknown)}")
            rows = [r for r in rows if r[0] in set(datasets)]
        parts, reused = _run_datasets(con, rows, parts_dir, workers, index, all_rows, on_progress)
        table = _combine(parts, output, index, all_rows)
    except (duckdb.Error, pa.ArrowException, pyproj.exceptions.ProjError) as err:
        raise ChipEmbeddingsError(f"Cannot compute the chip embeddings: {err}") from err
    finally:
        con.close()
    shutil.rmtree(parts_dir, ignore_errors=True)
    with_pixels = int((table.column("aef_pixels").to_numpy() > 0).sum())
    logger.info(
        f"Chip embeddings: {table.num_rows:,} chips, {with_pixels:,} with pixels; wrote {output}"
    )
    return ChipEmbeddingsResult(output, table.num_rows, with_pixels, len(rows), reused)


def _plan(rows: list[tuple], parts_dir: Path, index: str, all_rows: bool) -> list[_Job]:
    """A job per dataset, not loaded yet."""
    sources = {year: _open_source(year, index) for year in dict.fromkeys(r[1] for r in rows)}
    tiles = {
        year: sum(len(source.tiles(z)) for z in range(1, 61)) if source else 0
        for year, source in sources.items()
    }
    return [
        _Job(
            dataset,
            year,
            n,
            sources[year],
            parts_dir / f"{dataset}.parquet",
            _signature(year, index, all_rows, (n, str(digest)), tiles[year]),
        )
        for dataset, year, n, digest in rows
    ]


def _run_datasets(
    con: duckdb.DuckDBPyConnection,
    rows: list[tuple],
    parts_dir: Path,
    workers: int,
    index: str,
    all_rows: bool,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[list[Path], int]:
    """Compute (or reuse) each dataset's part; returns the part paths and how many were reused."""
    jobs = _plan(rows, parts_dir, index, all_rows)
    total = sum(job.chips for job in jobs)
    todo = [job for job in jobs if not _part_is_current(job.part, job.signature)]
    reused = done = total - sum(job.chips for job in todo)
    if reused and on_progress is not None:
        on_progress(done, total)
    started = time.monotonic()

    def finish(job: _Job) -> None:
        nonlocal done
        job.replay_logs()
        _write_part(_dataset_table(job), job.part, job.signature)
        done += job.chips
        rate = (done - reused) / max(time.monotonic() - started, 1e-9)
        logger.info(
            f"{job.dataset}: {job.chips:,} chips done "
            f"({done:,} of {total:,}, {rate:.1f} chips/s over all datasets)"
        )
        if on_progress is not None:
            on_progress(done, total)

    def loaded() -> Iterator[_Job]:
        while todo:  # popped, so a finished dataset's rows are freed
            job = todo.pop(0)
            try:
                _load(con, job)
            except Exception as err:
                job.fail(err)
                raise
            yield job

    parts, resumed = [job.part for job in jobs], len(jobs) - len(todo)
    del jobs
    if todo:
        with _block_cache(workers):
            _Runner(workers, finish).run(loaded())
    return parts, resumed
