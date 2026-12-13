"""Tests for the chips-field-stats CLI command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
from click.testing import CliRunner

from ftw_dataset_tools.cli import cli
from tests.test_api.test_chips_field_stats import CHIP, square, write_chips, write_fields

if TYPE_CHECKING:
    from pathlib import Path


def test_help() -> None:
    result = CliRunner().invoke(cli, ["chips-field-stats", "--help"])

    assert result.exit_code == 0
    assert "--fields-dir" in result.output


def test_writes_stats_per_chip(tmp_path: Path) -> None:
    (tmp_path / "staging" / "ds_2021").mkdir(parents=True)
    write_fields(
        tmp_path / "staging" / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, 100)]
    )
    chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])
    out = tmp_path / "o.parquet"

    result = CliRunner().invoke(
        cli, ["chips-field-stats", str(chips), str(out), "--fields-dir", str(tmp_path / "staging")]
    )

    assert result.exit_code == 0, result.output
    assert "Done!" in result.output
    assert duckdb.sql(f"SELECT dataset, id, field_count FROM '{out}'").fetchall() == [
        ("ds_2021", "a", 1)
    ]


def test_missing_fields_dir_is_a_click_error(tmp_path: Path) -> None:
    chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

    result = CliRunner().invoke(cli, ["chips-field-stats", str(chips), str(tmp_path / "o.parquet")])

    assert result.exit_code != 0
    assert "ds_2021" in result.output
