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


def test_previous_chip_needing_a_decision_is_listed(tmp_path: Path) -> None:
    classes = dict.fromkeys(ids("00", 50), "land")
    a = write_candidates(tmp_path / "a.parquet", classes)
    base = ["select-background", "--candidates", "xx_2020", "2020", str(a), "1000"]
    first = tmp_path / "first.parquet"
    assert CliRunner().invoke(cli, [*base, "-o", str(first)]).exit_code == 0
    previous = gpd.read_parquet(first)
    previous.loc[0, "id"] = "ftw-gone"
    previous.to_parquet(tmp_path / "previous.parquet")
    out = tmp_path / "out.parquet"
    args = [*base, "--previous", str(tmp_path / "previous.parquet"), "-o", str(out)]

    kept = CliRunner().invoke(cli, args)
    dropped = CliRunner().invoke(cli, [*args, "--drop-stale"])

    assert kept.exit_code == 0, kept.output
    assert "Needs a decision: ftw-gone (2020) is no longer a candidate; kept" in kept.output
    assert "ftw-gone (2020) is no longer a candidate; left out" in dropped.output
    assert "ftw-gone,2020" in dropped.output
    assert "ftw-gone" not in set(gpd.read_parquet(out)["id"])


def test_target_fraction_caps_and_default_takes_all(tmp_path: Path) -> None:
    a = write_candidates(tmp_path / "a.parquet", dict.fromkeys(ids("00", 200), "land"))
    base = ["select-background", "--candidates", "xx_2020", "2020", str(a), "1000"]

    capped = CliRunner().invoke(
        cli, [*base, "--target-fraction", "0.05", "-o", str(tmp_path / "c.parquet")]
    )
    every = CliRunner().invoke(cli, [*base, "-o", str(tmp_path / "e.parquet")])

    assert capped.exit_code == 0, capped.output
    assert "Wrote 50 background chips" in capped.output
    assert "Wrote 200 background chips" in every.output
    assert "of no target" in every.output
