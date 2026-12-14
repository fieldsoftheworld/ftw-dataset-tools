"""Tests for the chips-clusters CLI command and chips-subsets --clusters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
from click.testing import CliRunner

from ftw_dataset_tools.cli import cli
from tests.test_api.test_chips_clusters import K, write_inputs

if TYPE_CHECKING:
    from pathlib import Path


def test_help() -> None:
    result = CliRunner().invoke(cli, ["chips-clusters", "--help"])

    assert result.exit_code == 0
    assert "--use-centroids" in result.output


def test_clusters_then_diversity_ranks(tmp_path: Path) -> None:
    emb, chips, _ = write_inputs(tmp_path, n_per=40)
    out = tmp_path / "clusters.parquet"

    result = CliRunner().invoke(
        cli, ["chips-clusters", str(emb), str(chips), str(out), "--k", str(K), "--seed", "0"]
    )

    assert result.exit_code == 0, result.output
    assert "Done!" in result.output
    assert (tmp_path / "clusters_centroids.parquet").exists()
    n = duckdb.sql(f"SELECT count(DISTINCT aef_cluster) FROM '{out}'").fetchone()[0]
    assert n == K


def test_pool_too_small_is_a_click_error(tmp_path: Path) -> None:
    emb, chips, _ = write_inputs(tmp_path, n_per=3)

    result = CliRunner().invoke(
        cli, ["chips-clusters", str(emb), str(chips), str(tmp_path / "o.parquet"), "--k", "500"]
    )

    assert result.exit_code != 0
    assert "Cannot make" in result.output


def test_subsets_take_the_clusters(tmp_path: Path) -> None:
    import pandas as pd

    emb, chips_path, _ = write_inputs(tmp_path, n_per=40)
    chips = pd.read_parquet(chips_path).assign(
        admin0_iso3="AAA", climate_zone="Cfb", landcover_crops_pct=10.0
    )
    chips.to_parquet(chips_path)
    clusters, subsets = tmp_path / "clusters.parquet", tmp_path / "subsets.parquet"
    runner = CliRunner()
    assert (
        runner.invoke(
            cli, ["chips-clusters", str(emb), str(chips_path), str(clusters), "--k", str(K)]
        ).exit_code
        == 0
    )

    plain = runner.invoke(cli, ["chips-subsets", str(chips_path), str(tmp_path / "plain.parquet")])
    result = runner.invoke(
        cli, ["chips-subsets", str(chips_path), str(subsets), "--clusters", str(clusters)]
    )

    assert plain.exit_code == result.exit_code == 0, result.output
    cols = duckdb.sql(f"DESCRIBE SELECT * FROM '{subsets}'").fetchall()
    assert "subset_diversity_open_rank" in [c[0] for c in cols]
    assert "subset_diversity_open_rank" not in [
        c[0]
        for c in duckdb.sql(f"DESCRIBE SELECT * FROM '{tmp_path / 'plain.parquet'}'").fetchall()
    ]
    open_rows = duckdb.sql(
        f"SELECT count(*) FROM '{subsets}' WHERE subset_diversity_open_rank IS NOT NULL"
    ).fetchone()[0]
    assert (
        open_rows
        == duckdb.sql(
            f"SELECT count(*) FROM '{subsets}' WHERE subset_random_rank IS NOT NULL"
        ).fetchone()[0]
    )
