"""Tests for the chips-embeddings CLI command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
from click.testing import CliRunner

from ftw_dataset_tools.api import chips_embeddings as ce
from ftw_dataset_tools.cli import cli
from tests.test_api.test_chips_embeddings import aef, chip_box, chips  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path


def test_help() -> None:
    result = CliRunner().invoke(cli, ["chips-embeddings", "--help"])

    assert result.exit_code == 0
    assert "--all-rows" in result.output
    assert "--workers" in result.output


def test_writes_embeddings(tmp_path: Path, aef: str, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(ce, "AEF_INDEX", aef)
    path = chips(tmp_path, [("ds_2022", "a", chip_box(1000, 1000))])
    out = tmp_path / "o.parquet"

    result = CliRunner().invoke(cli, ["chips-embeddings", str(path), str(out), "--workers", "2"])

    assert result.exit_code == 0, result.output
    assert "Done!" in result.output
    assert duckdb.sql(f"SELECT dataset, id, aef_pixels FROM '{out}'").fetchall() == [
        ("ds_2022", "a", 400)
    ]


def test_a_dataset_without_a_year_is_a_click_error(tmp_path: Path) -> None:
    path = chips(tmp_path, [("noyear", "a", chip_box(1000, 1000))])

    result = CliRunner().invoke(cli, ["chips-embeddings", str(path), str(tmp_path / "o.parquet")])

    assert result.exit_code != 0
    assert "noyear" in result.output
