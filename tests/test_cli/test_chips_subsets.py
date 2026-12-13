"""Tests for the chips-subsets CLI command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
from click.testing import CliRunner

from ftw_dataset_tools.cli import cli
from tests.test_api.test_chip_subsets import make_chips

if TYPE_CHECKING:
    from pathlib import Path


def test_help() -> None:
    result = CliRunner().invoke(cli, ["chips-subsets", "--help"])

    assert result.exit_code == 0
    assert "CHIPS_FILE" in result.output


def test_writes_the_sidecar(tmp_path: Path) -> None:
    chips = make_chips(n_locations=200)
    path = tmp_path / "chips.parquet"
    chips.to_parquet(path)
    out = tmp_path / "subsets.parquet"

    result = CliRunner().invoke(cli, ["chips-subsets", str(path), str(out)])

    assert result.exit_code == 0, result.output
    assert "Done!" in result.output
    assert duckdb.sql(f"SELECT count(*) FROM '{out}'").fetchone()[0] == len(chips)
    columns = [d[0] for d in duckdb.sql(f"SELECT * FROM '{out}'").description]
    assert columns[:3] == ["dataset", "id", "continent"]
    assert "subset_landcover_open_rank" in columns


def test_missing_column_is_a_click_error(tmp_path: Path) -> None:
    path = tmp_path / "chips.parquet"
    make_chips(n_locations=20).drop(columns=["admin0_iso3"]).to_parquet(path)

    result = CliRunner().invoke(cli, ["chips-subsets", str(path), str(tmp_path / "o.parquet")])

    assert result.exit_code != 0
    assert "admin0_iso3" in result.output


def test_null_split_is_a_click_error(tmp_path: Path) -> None:
    chips = make_chips(n_locations=20)
    chips.loc[chips.index[0], "split_admin2_v1"] = None
    path = tmp_path / "chips.parquet"
    chips.to_parquet(path)

    result = CliRunner().invoke(cli, ["chips-subsets", str(path), str(tmp_path / "o.parquet")])

    assert result.exit_code != 0
    assert "without a split_admin2_v1" in result.output
