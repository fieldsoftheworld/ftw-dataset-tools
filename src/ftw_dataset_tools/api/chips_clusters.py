"""k-means clusters of the chip AlphaEarth embeddings, the strata of the diversity subset.

``chips-clusters`` reads the output of ``chips-embeddings`` and gives every embedded row an
``aef_cluster``, the index of its nearest centroid:

1. Vectors: ``aef_mean`` scaled to unit length. AEF pixels are unit vectors, but a chip's mean
   of them is shorter (0.8-0.95 on the pilot chips, by how much the pixels agree), and
   the clustering should follow direction, not how uniform a chip is.
2. Training pool: the embedded round-1 rows of the open pool's ``train`` split, as
   ``chip_subsets`` defines them (``license_category`` public-domain or attribution, the row
   first in the hash order of the diversity strategy). Background chips are part of it.
3. k-means with ``k`` centroids (default 10,000), Euclidean on the unit vectors, with FAISS
   (``niter`` iterations, one start, fixed ``seed``).
4. Every embedded row, val, test, other licenses and background included, is assigned to its
   nearest centroid by exact search. Rows without an embedding get a null cluster.

The centroids are written to their own Parquet (``aef_cluster``, ``centroid``) so the clusters
can be reproduced without training again (``centroids_in``): the assignment is a pure function
of the vectors and the centroids. Training itself is seeded, but FAISS's multithreaded sums are
not guaranteed bit-identical across machines, so keep the centroids file with the clusters.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ftw_dataset_tools.api import chip_subsets
from ftw_dataset_tools.api.chips_io import parquet_columns
from ftw_dataset_tools.api.geo import sql_path
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "BANDS",
    "DEFAULT_K",
    "METADATA_KEY",
    "ChipClustersError",
    "ChipClustersResult",
    "assign_clusters",
    "chips_clusters",
    "train_centroids",
    "unit_normalise",
]

logger = get_logger(__name__)

BANDS = 64
DEFAULT_K = 10_000
DEFAULT_SEED = 1234
DEFAULT_NITER = 20
#: Vectors assigned per search call, which bounds the memory of the distance search.
ASSIGN_CHUNK = 50_000
METADATA_KEY = b"ftw:chips_clusters"
CLUSTER_COLUMN = chip_subsets.CLUSTER_COLUMN
_SCHEMA = pa.schema([("dataset", pa.string()), ("id", pa.string()), (CLUSTER_COLUMN, pa.int32())])
_CENTROID_SCHEMA = pa.schema([(CLUSTER_COLUMN, pa.int32()), ("centroid", pa.list_(pa.float32()))])


class ChipClustersError(Exception):
    """An input is missing a column, the pool is too small for ``k``, or centroids do not fit."""


@dataclass(frozen=True)
class ChipClustersResult:
    output_path: Path
    centroids_path: Path
    rows: int
    clustered: int
    train_rows: int
    k: int
    clusters_used: int


def unit_normalise(vectors: np.ndarray) -> np.ndarray:
    """Float32 vectors scaled to length 1; an all-zero vector stays zero."""
    v = np.asarray(vectors, dtype=np.float32)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(norm, np.finfo(np.float32).tiny)


def train_centroids(
    vectors: np.ndarray, k: int, *, seed: int = DEFAULT_SEED, niter: int = DEFAULT_NITER
) -> np.ndarray:
    """``k`` k-means centroids (k, d) of unit ``vectors`` with FAISS, seeded."""
    import faiss

    if vectors.shape[0] < k:
        raise ChipClustersError(f"Cannot make {k:,} clusters from {vectors.shape[0]:,} vectors")
    kmeans = faiss.Kmeans(
        vectors.shape[1],
        k,
        niter=niter,
        nredo=1,
        seed=seed,
        verbose=False,
        max_points_per_centroid=vectors.shape[0],  # never subsample the pool
    )
    kmeans.train(np.ascontiguousarray(vectors, dtype=np.float32))
    return kmeans.centroids.astype(np.float32)


def assign_clusters(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """The index of the nearest centroid (Euclidean, exact) of each vector, int32."""
    import faiss

    index = faiss.IndexFlatL2(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    out = np.empty(vectors.shape[0], np.int32)
    for start in range(0, vectors.shape[0], ASSIGN_CHUNK):
        chunk = np.ascontiguousarray(vectors[start : start + ASSIGN_CHUNK], dtype=np.float32)
        out[start : start + chunk.shape[0]] = index.search(chunk, 1)[1][:, 0]
    return out


# ---- inputs ----------------------------------------------------------------


def _embedded(con: duckdb.DuckDBPyConnection, embeddings: Path) -> tuple[pa.Table, np.ndarray]:
    """All rows of the embeddings file (dataset, id) and the unit vectors of those that have one.

    Returns the table of every row with a ``has_vector`` flag, and vectors for the flagged rows
    in table order.
    """
    columns = parquet_columns(embeddings)
    missing = [c for c in ("dataset", "id", "aef_mean") if c not in columns]
    if missing:
        raise ChipClustersError(f"{embeddings} has no {', '.join(missing)} column")
    table = con.execute(
        f"""SELECT dataset, id, aef_mean IS NOT NULL AND len(aef_mean) = {BANDS} AS has_vector,
                   aef_mean
            FROM read_parquet('{sql_path(embeddings)}') ORDER BY dataset, id"""
    ).fetch_arrow_table()
    present = table.column("has_vector").to_numpy(zero_copy_only=False)
    means = table.column("aef_mean").filter(pa.array(present))
    flat = means.combine_chunks().flatten().to_numpy(zero_copy_only=False)
    vectors = flat.reshape(-1, BANDS).astype(np.float32)
    finite = np.isfinite(vectors).all(axis=1)
    if not finite.all():
        # a vector with a NaN or inf is treated as having no embedding
        logger.warning(
            f"{int((~finite).sum()):,} embeddings have non-finite values; left unclustered"
        )
        present = present.copy()
        present[np.flatnonzero(present)[~finite]] = False
        vectors = vectors[finite]
    table = table.set_column(
        table.schema.get_field_index("has_vector"), "has_vector", pa.array(present)
    )
    return table.drop(["aef_mean"]), unit_normalise(vectors)


def _train_mask(con: duckdb.DuckDBPyConnection, chips: Path, rows: pa.Table) -> np.ndarray:
    """Which rows of ``rows`` (dataset, id) are round-1 rows of the open pool's train split."""
    needed = chip_subsets.ROUND_ONE_COLUMNS
    columns = parquet_columns(chips)
    missing = [c for c in needed if c not in columns]
    if missing:
        raise ChipClustersError(f"{chips} has no {', '.join(missing)} column")
    keep = [c for c in (*needed, "background") if c in columns]
    con.execute(
        "CREATE TEMP VIEW chips_src AS SELECT "
        + ", ".join(f'"{c}"' for c in keep)
        + f" FROM read_parquet('{sql_path(chips)}')"
    )
    try:
        pool = chip_subsets.round_one_rows(con, "chips_src")
        con.execute(
            f"CREATE TEMP TABLE pool AS SELECT dataset, id FROM ({pool.sql_query()}) "
            f"WHERE split = 'train'"
        )
    except chip_subsets.ChipSubsetsError as err:
        raise ChipClustersError(str(err)) from err
    keyed = rows.select(["dataset", "id"]).append_column(
        "rn", pa.array(np.arange(rows.num_rows), pa.int64())
    )
    con.register("emb_rows", keyed)
    flagged = con.execute(
        "SELECT p.dataset IS NOT NULL FROM emb_rows e LEFT JOIN pool p USING (dataset, id) "
        "ORDER BY e.rn"
    ).fetch_arrow_table()
    return flagged.column(0).to_numpy(zero_copy_only=False).astype(bool)


def _read_centroids(path: Path) -> np.ndarray:
    columns = parquet_columns(path)
    if "centroid" not in columns:
        raise ChipClustersError(f"{path} has no centroid column")
    if CLUSTER_COLUMN not in columns:
        raise ChipClustersError(f"{path} has no {CLUSTER_COLUMN} column")
    table = pq.read_table(path).sort_by(CLUSTER_COLUMN)
    column = table.column("centroid").combine_chunks()
    lengths = set(pc.list_value_length(column).to_pylist())
    if table.num_rows == 0 or lengths != {BANDS}:
        raise ChipClustersError(
            f"{path} must hold centroids of exactly {BANDS} values, not {lengths or 'none'}"
        )
    if table.column(CLUSTER_COLUMN).to_pylist() != list(range(table.num_rows)):
        raise ChipClustersError(f"{path}: {CLUSTER_COLUMN} must be 0 to {table.num_rows - 1}")
    flat = column.flatten().to_numpy(zero_copy_only=False)
    return flat.reshape(table.num_rows, BANDS).astype(np.float32)


# ---- outputs ---------------------------------------------------------------


def _write(table: pa.Table, path: Path, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if meta is not None:
        table = table.replace_schema_metadata({METADATA_KEY: json.dumps(meta).encode()})
    pq.write_table(table, tmp)
    tmp.replace(path)


def _centroid_table(centroids: np.ndarray) -> pa.Table:
    k = centroids.shape[0]
    offsets = pa.array(np.arange(0, (k + 1) * BANDS, BANDS, dtype=np.int32))
    values = pa.array(centroids.reshape(-1), pa.float32())
    return pa.table(
        {
            CLUSTER_COLUMN: pa.array(np.arange(k), pa.int32()),
            "centroid": pa.ListArray.from_arrays(offsets, values),
        },
        schema=_CENTROID_SCHEMA,
    )


def default_centroids_path(output: Path | str) -> Path:
    out = Path(output)
    return out.with_name(out.stem + "_centroids.parquet")


def chips_clusters(
    embeddings_file: Path | str,
    chips_file: Path | str,
    output_file: Path | str,
    *,
    centroids_file: Path | str | None = None,
    centroids_in: Path | str | None = None,
    k: int = DEFAULT_K,
    seed: int = DEFAULT_SEED,
    niter: int = DEFAULT_NITER,
    on_progress: Callable[[str], None] | None = None,
) -> ChipClustersResult:
    """Cluster the chip embeddings and write ``aef_cluster`` per (dataset, id).

    Args:
        embeddings_file: Output of ``chips-embeddings`` (dataset, id, aef_mean).
        chips_file: The chips table, for the open train round-1 pool (``dataset``, ``id``,
            ``split_admin2_v1``, ``license_category``, optionally ``background``).
        output_file: Parquet with dataset, id and ``aef_cluster`` (null without an embedding)
            for every row of ``embeddings_file``, sorted by (dataset, id).
        centroids_file: Where to write the centroids (default ``<output>_centroids.parquet``).
        centroids_in: Assign to these centroids (a ``centroids_file`` of an earlier run)
            instead of training.
        k: Number of clusters when training.
        seed: Seed of the k-means start.
        niter: k-means iterations.
        on_progress: Called with a short message at each step.

    Raises:
        ChipClustersError: If a file lacks a column, the pool has fewer than ``k`` vectors, or
            given centroids do not have 64 values.
    """
    emb, chips, out = Path(embeddings_file), Path(chips_file), Path(output_file)
    centroids_out = Path(centroids_file) if centroids_file else default_centroids_path(out)
    say = on_progress or (lambda _msg: None)
    if centroids_out.resolve() == out.resolve():
        raise ChipClustersError("The centroids file must differ from the output file")
    con = duckdb.connect(":memory:")
    try:
        rows, vectors = _embedded(con, emb)
        has_vector = rows.column("has_vector").to_numpy(zero_copy_only=False).astype(bool)
        if centroids_in is None:
            train = _train_mask(con, chips, rows)[has_vector]
            say(f"Clustering {int(train.sum()):,} train vectors into {k:,} clusters")
            started = time.monotonic()
            centroids = train_centroids(vectors[train], k, seed=seed, niter=niter)
            logger.info(
                f"k-means: {int(train.sum()):,} x {BANDS}, k={k:,}, {time.monotonic() - started:.1f} s"
            )
            n_train = int(train.sum())
        else:
            centroids, n_train = _read_centroids(Path(centroids_in)), 0
    except duckdb.Error as err:
        raise ChipClustersError(f"Cannot read the inputs: {err}") from err
    finally:
        con.close()
    say(f"Assigning {vectors.shape[0]:,} vectors")
    labels = np.full(rows.num_rows, -1, np.int32)
    labels[has_vector] = assign_clusters(vectors, centroids)
    table = pa.table(
        {
            "dataset": rows.column("dataset"),
            "id": rows.column("id"),
            CLUSTER_COLUMN: pa.array(labels, pa.int32(), mask=labels < 0),
        },
        schema=_SCHEMA,
    )
    meta = {
        "k": int(centroids.shape[0]),
        "seed": seed if centroids_in is None else None,
        "niter": niter if centroids_in is None else None,
        "library": "faiss-cpu",
        "normalisation": "aef_mean scaled to unit length",
        "training_pool": (
            "open (public-domain, attribution) train round-1 rows (chip_subsets)"
            if centroids_in is None
            else "given centroids"
        ),
        "train_rows": n_train,
        "centroids": centroids_out.name if centroids_in is None else Path(centroids_in).name,
    }
    if centroids_in is None:
        _write(_centroid_table(centroids), centroids_out, meta)
    _write(table, out, meta)
    used = int(np.unique(labels[labels >= 0]).size)
    logger.info(
        f"Clusters: {int((labels >= 0).sum()):,} of {rows.num_rows:,} rows, {used:,} used; wrote {out}"
    )
    return ChipClustersResult(
        out,
        centroids_out,
        rows.num_rows,
        int((labels >= 0).sum()),
        n_train,
        int(centroids.shape[0]),
        used,
    )
