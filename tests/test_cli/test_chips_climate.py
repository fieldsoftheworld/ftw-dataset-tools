"""Tests for the chips-climate CLI command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import numpy as np
from click.testing import CliRunner

from ftw_dataset_tools.cli import cli
from tests.test_api.test_chips_climate import pixel_box, write_chips, write_raster

if TYPE_CHECKING:
    from pathlib import Path


def test_help() -> None:
    result = CliRunner().invoke(cli, ["chips-climate", "--help"])

    assert result.exit_code == 0
    assert "--raster" in result.output
    assert "CHIPS_FILE" in result.output


def test_writes_the_zone_per_chip(tmp_path: Path) -> None:
    raster = write_raster(tmp_path / "r.tif", np.full((10, 10), 15))
    chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(2, 3, 2, 3)})
    out = tmp_path / "o.parquet"

    result = CliRunner().invoke(
        cli, ["chips-climate", str(chips), str(out), "--raster", str(raster)]
    )

    assert result.exit_code == 0, result.output
    assert "Done!" in result.output
    assert duckdb.sql(f"SELECT id, climate_zone FROM '{out}'").fetchall() == [("a", "Cfb")]


def test_bad_chips_table_is_a_click_error(tmp_path: Path) -> None:
    raster = write_raster(tmp_path / "r.tif", np.full((10, 10), 15))
    chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(2, 3, 2, 3)})

    result = CliRunner().invoke(
        cli,
        [
            "chips-climate",
            str(chips),
            str(tmp_path / "o.parquet"),
            "--raster",
            str(raster),
            "--id-col",
            "x",
        ],
    )

    assert result.exit_code != 0
    assert "no 'x' column" in result.output


def test_coast_pixels_option(tmp_path: Path) -> None:
    grid = np.zeros((30, 60))
    grid[:, 30:] = 15
    raster = write_raster(tmp_path / "r.tif", grid)
    chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(5, 6, 19, 20)})
    default, narrow = tmp_path / "d.parquet", tmp_path / "n.parquet"

    for out, extra in ((default, []), (narrow, ["--coast-pixels", "5"])):
        result = CliRunner().invoke(
            cli, ["chips-climate", str(chips), str(out), "--raster", str(raster), *extra]
        )
        assert result.exit_code == 0, result.output

    assert duckdb.sql(f"SELECT climate_zone FROM '{default}'").fetchall() == [("Cfb",)]
    assert duckdb.sql(f"SELECT climate_zone FROM '{narrow}'").fetchall() == [(None,)]
