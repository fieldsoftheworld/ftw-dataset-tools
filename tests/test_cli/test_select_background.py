"""CLI tests for select-background."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
from click.testing import CliRunner

from ftw_dataset_tools.api.background_sample import assigned_year
from ftw_dataset_tools.cli import cli
from tests.test_api.test_background_sample import ids, write_candidates

if TYPE_CHECKING:
    from pathlib import Path


def test_selects_across_years(tmp_path: Path) -> None:
    classes = dict.fromkeys(ids("00", 200), "land")
    a = write_candidates(tmp_path / "a.parquet", classes)
    b = write_candidates(tmp_path / "b.parquet", classes)
    excluded = next(i for i in classes if assigned_year(i, [2020, 2021]) == 2021)
    exclude = tmp_path / "exclude.csv"
    exclude.write_text(f"id,year\n{excluded},2021\n")
    out = tmp_path / "out.parquet"

    result = CliRunner().invoke(
        cli,
        [
            "select-background",
            "--candidates",
            "xx_2020",
            "2020",
            str(a),
            "10000",
            "--candidates",
            "xx_2021",
            "2021",
            str(b),
            "10000",
            "--exclude",
            str(exclude),
            "-o",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Wrote 199 background chips" in result.output
    frame = gpd.read_parquet(out)
    assert excluded not in set(frame["id"])
    assert set(frame["source_dataset"]) == {"xx_2020", "xx_2021"}


def test_two_datasets_in_one_year_is_a_click_error(tmp_path: Path) -> None:
    a = write_candidates(tmp_path / "a.parquet", {"x": "land"})

    result = CliRunner().invoke(
        cli,
        [
            "select-background",
            "--candidates",
            "xx_a",
            "2020",
            str(a),
            "10",
            "--candidates",
            "xx_b",
            "2020",
            str(a),
            "10",
            "-o",
            str(tmp_path / "out.parquet"),
        ],
    )

    assert result.exit_code == 1
    assert "One dataset per year" in result.output
