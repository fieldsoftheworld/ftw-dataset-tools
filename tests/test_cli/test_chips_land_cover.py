"""Tests for the chips-land-cover CLI command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import pytest
from click.testing import CliRunner

from ftw_dataset_tools.api import land_cover, land_cover_table
from ftw_dataset_tools.cli import cli
from tests.test_api.test_land_cover import LocalSource, write_tile
from tests.test_api.test_land_cover_table import A, B, write_table

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def chips(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A chips table over a local tile, with IO swapped for a source with 2021 and 2023 maps."""
    tile = write_tile(tmp_path / "tile.tif")
    source = LocalSource({"33U": {2021: str(tile), 2023: str(tmp_path / "gone.tif")}})
    monkeypatch.setattr(land_cover, "IOLulcSource", lambda **_kwargs: source)
    monkeypatch.setattr(land_cover_table, "READ_BACKOFF_S", 0.0)
    return write_table(
        tmp_path / "chips.parquet",
        [(A, "at_2021", 2021), (A, "be_2021", 2021), (B, "at_2021", 2021)],
    )


class TestChipsLandCoverCommand:
    def test_help(self) -> None:
        result = CliRunner().invoke(cli, ["chips-land-cover", "--help"])

        assert result.exit_code == 0
        assert "CHIPS_FILE" in result.output
        assert "--no-resume" in result.output

    def test_writes_one_row_per_id_and_year(self, chips: Path, tmp_path: Path) -> None:
        out = tmp_path / "lc.parquet"

        result = CliRunner().invoke(cli, ["chips-land-cover", str(chips), str(out)])

        assert result.exit_code == 0, result.output
        assert "Done!" in result.output
        rows = duckdb.sql(
            f"SELECT id, year, landcover_dominant FROM '{out}' ORDER BY id"
        ).fetchall()
        assert rows == [(A, 2021, "Trees"), (B, 2021, "Crops")]

    def test_known_chip_years_are_skipped(self, chips: Path, tmp_path: Path) -> None:
        first = tmp_path / "first.parquet"
        CliRunner().invoke(cli, ["chips-land-cover", str(chips), str(first)])
        root = tmp_path / "root.parquet"
        duckdb.sql(
            f"COPY (SELECT id, dataset, landcover_year FROM '{chips}' JOIN '{first}' USING (id) "
            f"WHERE id = '{A}') TO '{root}' (FORMAT parquet)"
        )
        out = tmp_path / "lc.parquet"

        result = CliRunner().invoke(
            cli, ["chips-land-cover", str(chips), str(out), "--known", str(root)]
        )

        assert result.exit_code == 0, result.output
        assert duckdb.sql(f"SELECT id FROM '{out}'").fetchall() == [(B,)]

    def test_known_matches_background_datasets_by_year(self, chips: Path, tmp_path: Path) -> None:
        first = tmp_path / "first.parquet"
        CliRunner().invoke(cli, ["chips-land-cover", str(chips), str(first)])
        root = tmp_path / "root.parquet"
        duckdb.sql(
            f"COPY (SELECT id, 'at_2021_background' AS dataset, landcover_year FROM '{first}' "
            f"WHERE id = '{A}') TO '{root}' (FORMAT parquet)"
        )
        out = tmp_path / "lc.parquet"

        result = CliRunner().invoke(
            cli, ["chips-land-cover", str(chips), str(out), "--known", str(root)]
        )

        assert result.exit_code == 0, result.output
        assert duckdb.sql(f"SELECT id FROM '{out}'").fetchall() == [(B,)]

    def test_known_without_land_cover_is_a_clean_error(self, chips: Path, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli,
            ["chips-land-cover", str(chips), str(tmp_path / "o.parquet"), "--known", str(chips)],
        )

        assert result.exit_code == 1
        assert "has no landcover_year" in result.output

    @pytest.mark.usefixtures("chips")
    def test_unreadable_chips_fail_the_command(self, tmp_path: Path) -> None:
        more = write_table(tmp_path / "more.parquet", [(A, "at_2021", 2021), (A, "at_2023", 2023)])
        out = tmp_path / "lc.parquet"

        result = CliRunner().invoke(cli, ["chips-land-cover", str(more), str(out)])

        assert result.exit_code == 1
        assert "1 chip years could not be read" in result.output
        assert "lc_failures.parquet" in result.output
        assert duckdb.sql(f"SELECT count(*) FROM '{out}'").fetchone() == (1,)

    def test_bad_input_is_a_clean_error(self, chips: Path, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli,
            ["chips-land-cover", str(chips), str(tmp_path / "lc.parquet"), "--id-col", "nope"],
        )

        assert result.exit_code == 1
        assert "Error: Chips file has no 'nope' column" in result.output
        assert "Traceback" not in result.output

    def test_workers_are_bounded(self, chips: Path, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli, ["chips-land-cover", str(chips), str(tmp_path / "o.parquet"), "--workers", "0"]
        )

        assert result.exit_code == 2

    def test_an_unreadable_chips_file_is_a_clean_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "chips.parquet"
        bad.write_text("not parquet")

        result = CliRunner().invoke(
            cli, ["chips-land-cover", str(bad), str(tmp_path / "o.parquet")]
        )

        assert result.exit_code == 1
        assert "Error: Cannot read the chips table" in result.output
        assert "Traceback" not in result.output
