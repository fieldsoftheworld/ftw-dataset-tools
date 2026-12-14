"""Tests for the k-means clusters of the chip embeddings."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ftw_dataset_tools.api import chips_clusters as cc
from ftw_dataset_tools.api.chips_clusters import (
    ChipClustersError,
    assign_clusters,
    chips_clusters,
    unit_normalise,
)

if TYPE_CHECKING:
    from pathlib import Path

K = 4


@pytest.fixture(autouse=True)
def one_thread():
    import faiss

    faiss.omp_set_num_threads(1)


def blobs(n_per: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Vectors around K well-separated axes (scaled by 0.5-0.9, like chip means) and labels."""
    rng = np.random.default_rng(seed)
    axes = np.eye(64, dtype=np.float32)[:K]
    labels = np.repeat(np.arange(K), n_per)
    noise = 0.03 * rng.normal(size=(K * n_per, 64)).astype(np.float32)
    scale = rng.uniform(0.5, 0.9, size=(K * n_per, 1)).astype(np.float32)
    return (axes[labels] + noise) * scale, labels


def write_inputs(
    tmp_path: Path, n_per: int = 40, *, extra: dict | None = None
) -> tuple[Path, Path, np.ndarray]:
    """An embeddings file and a chips table: train, val and test rows, one repeat year."""
    vectors, labels = blobs(n_per)
    n = len(labels)
    rng = np.random.default_rng(1)
    split = rng.choice(["train", "val", "test"], size=n, p=[0.7, 0.15, 0.15])
    license_ = np.where(rng.random(n) < 0.8, "attribution", "share-alike")
    ids = [f"l{i:04d}" for i in range(n)]
    chips = pd.DataFrame(
        {
            "dataset": "ds_2021",
            "id": ids,
            "split_admin2_v1": split,
            "license_category": license_,
        }
    )
    # a second year of every tenth location: not a round-1 row for any location
    again = chips.iloc[::10].assign(dataset="ds_2022")
    chips = pd.concat([chips, again], ignore_index=True)
    emb_ids = chips["id"].tolist()
    emb = pd.DataFrame({"dataset": chips["dataset"], "id": emb_ids})
    by_id = dict(zip(ids, vectors, strict=True))
    emb["aef_mean"] = [by_id[i].tolist() for i in emb_ids]
    if extra:
        for key, value in extra.items():
            emb[key] = value
    chips_path, emb_path = tmp_path / "chips.parquet", tmp_path / "emb.parquet"
    chips.to_parquet(chips_path)
    emb.to_parquet(emb_path)
    return emb_path, chips_path, labels


def clusters_of(path: Path) -> pd.DataFrame:
    return duckdb.sql(f"SELECT * FROM '{path}' ORDER BY dataset, id").df()


class TestHelpers:
    def test_unit_normalise_gives_length_one_and_keeps_zero(self) -> None:
        out = unit_normalise(np.array([[3.0, 4.0], [0.0, 0.0], [0.2, 0.0]]))

        np.testing.assert_allclose(out[[0, 2]], [[0.6, 0.8], [1.0, 0.0]], atol=1e-6)
        assert (out[1] == 0).all()
        assert out.dtype == np.float32

    def test_assign_is_the_nearest_centroid_in_chunks(self, monkeypatch) -> None:
        monkeypatch.setattr(cc, "ASSIGN_CHUNK", 7)
        rng = np.random.default_rng(0)
        centroids = rng.normal(size=(5, 8)).astype(np.float32)
        x = rng.normal(size=(30, 8)).astype(np.float32)

        got = assign_clusters(x, centroids)

        want = ((x[:, None, :] - centroids[None]) ** 2).sum(-1).argmin(1)
        assert got.tolist() == want.tolist()

    def test_training_needs_k_vectors(self) -> None:
        with pytest.raises(ChipClustersError, match="Cannot make"):
            cc.train_centroids(np.zeros((3, 64), np.float32), 5)


class TestClusters:
    def run(self, tmp_path: Path, emb: Path, chips: Path, **kwargs):
        kwargs.setdefault("seed", 0)  # a seed whose k-means start finds all four blobs
        return chips_clusters(emb, chips, tmp_path / "clusters.parquet", k=K, **kwargs)

    def test_blobs_become_clusters_for_every_row(self, tmp_path: Path) -> None:
        emb, chips, labels = write_inputs(tmp_path)

        result = self.run(tmp_path, emb, chips)

        out = clusters_of(tmp_path / "clusters.parquet")
        assert result.rows == len(out) == len(labels) + len(labels[::10])
        assert out["aef_cluster"].notna().all()
        assert result.clusters_used == K
        first = out[out["dataset"] == "ds_2021"]
        # each blob is one cluster and no two blobs share one (val, test, share-alike too)
        assert first.groupby(labels)["aef_cluster"].nunique().tolist() == [1] * K
        assert first["aef_cluster"].nunique() == K

    def test_the_pool_is_open_train_round_one_rows_only(self, tmp_path: Path) -> None:
        emb, chips_path, _ = write_inputs(tmp_path)
        con = duckdb.connect()
        want = con.execute(
            f"""SELECT count(*) FROM (
                  SELECT dataset, id, row_number() OVER (
                    PARTITION BY id ORDER BY
                    substr(sha256('diversity_open:' || dataset || ':' || id), 1, 16), dataset) rn,
                    split_admin2_v1 s, license_category l
                  FROM '{chips_path}' WHERE license_category = 'attribution')
                WHERE rn = 1 AND s = 'train'"""
        ).fetchone()[0]

        result = self.run(tmp_path, emb, chips_path)

        assert result.train_rows == want
        assert want < len(pd.read_parquet(chips_path))

    def test_scaling_the_vectors_does_not_change_the_clusters(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        df = pd.read_parquet(emb)
        df["aef_mean"] = [[v * 0.3 for v in row] for row in df["aef_mean"]]
        (tmp_path / "scaled").mkdir()
        df.to_parquet(tmp_path / "scaled" / "emb.parquet")

        a = self.run(tmp_path, emb, chips)
        b = chips_clusters(
            tmp_path / "scaled" / "emb.parquet",
            chips,
            tmp_path / "scaled" / "c.parquet",
            k=K,
            seed=0,
        )

        assert a.clusters_used == b.clusters_used == K
        pd.testing.assert_frame_equal(
            clusters_of(tmp_path / "clusters.parquet"),
            clusters_of(tmp_path / "scaled" / "c.parquet"),
        )

    def test_rows_without_an_embedding_get_a_null_cluster(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        df = pd.read_parquet(emb)
        df["aef_mean"] = df["aef_mean"].astype(object)
        df.loc[df.index[:5], "aef_mean"] = None
        df.to_parquet(emb)

        result = self.run(tmp_path, emb, chips)

        out = clusters_of(tmp_path / "clusters.parquet")
        assert out["aef_cluster"].isna().sum() == 5
        assert result.clustered == len(out) - 5
        assert result.train_rows <= result.clustered

    def test_same_seed_same_clusters_and_centroids(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        first = chips_clusters(emb, chips, tmp_path / "a.parquet", k=K, seed=7)
        second = chips_clusters(emb, chips, tmp_path / "b.parquet", k=K, seed=7)

        pd.testing.assert_frame_equal(
            clusters_of(tmp_path / "a.parquet"), clusters_of(tmp_path / "b.parquet")
        )
        a = pq.read_table(first.centroids_path)
        b = pq.read_table(second.centroids_path)
        assert a.equals(b)

    def test_stored_centroids_reproduce_the_clusters(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        first = self.run(tmp_path, emb, chips)

        again = chips_clusters(
            emb, chips, tmp_path / "again.parquet", centroids_in=first.centroids_path
        )

        assert again.k == K
        pd.testing.assert_frame_equal(
            clusters_of(tmp_path / "clusters.parquet"), clusters_of(tmp_path / "again.parquet")
        )
        assert not (tmp_path / "again_centroids.parquet").exists()

    def test_centroids_and_metadata_are_written(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)

        result = self.run(tmp_path, emb, chips, seed=11)

        assert result.centroids_path == tmp_path / "clusters_centroids.parquet"
        table = pq.read_table(result.centroids_path)
        assert table.column("aef_cluster").to_pylist() == list(range(K))
        assert {len(v) for v in table.column("centroid").to_pylist()} == {64}
        meta = json.loads(pq.read_schema(tmp_path / "clusters.parquet").metadata[cc.METADATA_KEY])
        assert meta["k"] == K
        assert meta["seed"] == 11
        assert meta["library"] == "faiss-cpu"

    def test_val_and_test_rows_do_not_move_the_centroids(self, tmp_path: Path) -> None:
        emb, chips_path, _ = write_inputs(tmp_path)
        df = pd.read_parquet(emb)
        chips = pd.read_parquet(chips_path)
        key = chips.set_index(["dataset", "id"])["split_admin2_v1"]
        license_ = chips.set_index(["dataset", "id"])["license_category"]
        held = [
            key[(d, i)] != "train" or license_[(d, i)] != "attribution"
            for d, i in zip(df["dataset"], df["id"], strict=True)
        ]
        base = self.run(tmp_path, emb, chips_path)
        df.loc[held, "aef_mean"] = pd.Series([[1.0] + [0.0] * 63] * sum(held), index=df.index[held])
        (tmp_path / "moved").mkdir()
        df.to_parquet(tmp_path / "moved" / "emb.parquet")

        moved = chips_clusters(
            tmp_path / "moved" / "emb.parquet",
            chips_path,
            tmp_path / "moved" / "c.parquet",
            k=K,
            seed=0,
        )

        assert pq.read_table(base.centroids_path).equals(pq.read_table(moved.centroids_path))


class TestErrors:
    def test_a_pool_smaller_than_k_is_refused(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path, n_per=3)

        with pytest.raises(ChipClustersError, match="Cannot make"):
            chips_clusters(emb, chips, tmp_path / "o.parquet", k=500)

    def test_missing_embedding_column_is_refused(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        pq.write_table(pa.table({"dataset": ["a"], "id": ["b"]}), emb)

        with pytest.raises(ChipClustersError, match="aef_mean"):
            chips_clusters(emb, chips, tmp_path / "o.parquet", k=K)

    def test_missing_chips_column_is_refused(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        pd.read_parquet(chips).drop(columns=["license_category"]).to_parquet(chips)

        with pytest.raises(ChipClustersError, match="license_category"):
            chips_clusters(emb, chips, tmp_path / "o.parquet", k=K)

    def test_centroids_of_the_wrong_width_are_refused(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        bad = tmp_path / "bad.parquet"
        cc._write(
            pa.table(
                {
                    "aef_cluster": pa.array([0], pa.int32()),
                    "centroid": pa.array([[1.0, 2.0]], pa.list_(pa.float32())),
                }
            ),
            bad,
        )

        with pytest.raises(ChipClustersError, match="exactly 64"):
            chips_clusters(emb, chips, tmp_path / "o.parquet", centroids_in=bad)

    def test_centroids_with_gaps_in_the_ids_are_refused(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        bad = tmp_path / "gaps.parquet"
        cc._write(
            pa.table(
                {
                    "aef_cluster": pa.array([0, 2], pa.int32()),
                    "centroid": pa.array([[0.0] * 64, [1.0] * 64], pa.list_(pa.float32())),
                }
            ),
            bad,
        )

        with pytest.raises(ChipClustersError, match="0 to 1"):
            chips_clusters(emb, chips, tmp_path / "o.parquet", centroids_in=bad)

    def test_the_centroids_file_may_not_be_the_output(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)

        with pytest.raises(ChipClustersError, match="differ"):
            chips_clusters(
                emb, chips, tmp_path / "o.parquet", centroids_file=tmp_path / "o.parquet", k=K
            )

    def test_non_finite_embeddings_are_left_unclustered(self, tmp_path: Path) -> None:
        emb, chips, _ = write_inputs(tmp_path)
        df = pd.read_parquet(emb)
        df.at[0, "aef_mean"] = [float("nan")] + [0.0] * 63
        df.to_parquet(emb)

        chips_clusters(emb, chips, tmp_path / "o.parquet", k=K, seed=0)

        out = clusters_of(tmp_path / "o.parquet")
        assert out["aef_cluster"].isna().sum() == 1
