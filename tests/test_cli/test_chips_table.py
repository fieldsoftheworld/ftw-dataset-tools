"""Tests for the chips-table command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import pytest
from click.testing import CliRunner

from ftw_dataset_tools.api import chips_table
from ftw_dataset_tools.cli import cli
from tests.test_api.test_chips_table import AA, BB, STAGED_ROWS, World, write_previous

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def world(tmp_path: Path) -> World:
    w = World(tmp_path)
    w.write_catalog({"aa_2021": ("zz", "block3x3"), "bb_2022": ("bb", "predefined")})
    w.publish_chips("zz", "aa_2021", AA)
    w.publish_chips("bb", "bb_2022", BB, admin=False)
    write_previous(
        tmp_path / "boot.parquet",
        [("aa_2021", "block3x3", AA, True), ("bb_2022", "predefined", BB, False)],
    )
    return w


def _args(world: World, *extra: str) -> list[str]:
    return [
        "chips-table",
        str(world.catalog / "catalog.json"),
        "--data-base-url",
        str(world.base),
        "--previous",
        str(world.root / "boot.parquet"),
        "--out",
        str(world.root / "out" / "chips.parquet"),
        "--workers",
        "2",
        *extra,
    ]


def test_chips_table(world: World) -> None:
    world.local("aa_2021", STAGED_ROWS)
    world.local("dd_2024", [("ftw-33TUN8080", "train")])
    result = CliRunner().invoke(
        cli,
        _args(
            world,
            "--local",
            str(world.staging / "aa_2021"),
            "--local",
            str(world.staging / "dd_2024"),
            "--group",
            "dd_2024=dd",
        ),
    )
    assert result.exit_code == 0, result.output
    assert "7 chips from 3 datasets" in result.output
    out = world.root / "out" / "chips.parquet"
    groups = duckdb.sql(f"SELECT DISTINCT dataset, \"group\" FROM '{out}' ORDER BY 1").fetchall()
    assert groups == [("aa_2021", "zz"), ("bb_2022", "bb"), ("dd_2024", "dd")]


def test_chips_table_refusal_is_a_click_error(world: World) -> None:
    world.write_catalog({"aa_2021": ("zz", "block3x3")})
    result = CliRunner().invoke(cli, _args(world))
    assert result.exit_code == 1
    assert "Error: the previous table has bb_2022, which this build leaves out" in result.output
    result = CliRunner().invoke(cli, [*_args(world), "--drop", "bb_2022"])
    assert result.exit_code == 0, result.output


def test_chips_table_drop_chips_file(world: World) -> None:
    world.write_catalog({"aa_2021": ("zz", "block3x3")})
    bad = world.root / "bad.csv"
    bad.write_text("id\nftw-33TUN0000\n")
    result = CliRunner().invoke(cli, [*_args(world), "--drop-chips", str(bad)])
    assert result.exit_code == 1
    assert "needs dataset and id columns" in result.output
    good = world.root / "good.csv"
    good.write_text("dataset,id\naa_2021,ftw-33TUN0000\n")
    result = CliRunner().invoke(
        cli, [*_args(world), "--drop", "bb_2022", "--drop-chips", str(good)]
    )
    assert result.exit_code == 0, result.output


def test_chips_table_move_to_train(world: World) -> None:
    """bb_2022 is presence-only and its two units are frozen as test here."""
    boot = world.root / "boot.parquet"
    changed = world.root / "changed.parquet"
    duckdb.sql(
        f"COPY (SELECT * REPLACE (CASE WHEN id IN ('{BB[0][0]}', '{BB[1][0]}') THEN 'test' "
        f"ELSE split_admin2_v1 END AS split_admin2_v1) FROM '{boot}') "
        f"TO '{changed}' (FORMAT parquet)"
    )
    changed.replace(boot)
    result = CliRunner().invoke(cli, _args(world))
    assert result.exit_code == 1
    assert "--move-to-train" in result.output
    result = CliRunner().invoke(cli, _args(world, "--move-to-train", "bb_2022"))
    assert result.exit_code == 0, result.output
    assert "moved to train" in result.output
    assert "bb_2022: 2 test chips" in result.output
    result = CliRunner().invoke(cli, _args(world, "--move-to-train", "aa_2021"))
    assert result.exit_code == 1
    assert "aa_2021: not a presence-only dataset of this build" in result.output


def test_chips_table_new_local_needs_group(world: World) -> None:
    world.local("dd_2024", [("ftw-33TUN8080", "train")])
    result = CliRunner().invoke(cli, _args(world, "--local", str(world.staging / "dd_2024")))
    assert result.exit_code == 1
    assert "--group dd_2024=<group>" in result.output


def test_chips_table_bad_group(world: World) -> None:
    result = CliRunner().invoke(cli, _args(world, "--group", "dd_2024"))
    assert result.exit_code == 2
    assert "is not <id>=<group>" in result.output


def test_chips_table_missing_catalog(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "chips-table",
            str(tmp_path / "catalog.json"),
            "--previous",
            "p.parquet",
            "--out",
            str(tmp_path / "o.parquet"),
        ],
    )
    assert result.exit_code == 1
    assert "No such file" in result.output


def test_chips_table_needs_previous(world: World) -> None:
    result = CliRunner().invoke(
        cli, ["chips-table", str(world.catalog / "catalog.json"), "--out", "x.parquet"]
    )
    assert result.exit_code == 2
    assert "--previous" in result.output


def test_chips_table_land_cover_option(world: World, tmp_path: Path) -> None:
    sidecar = tmp_path / "lc.parquet"
    duckdb.sql(
        "COPY (SELECT 'ftw-33TUN0000' AS id, 2021 AS year, 2021 AS landcover_year, "
        "true AS landcover_year_exact, 'Trees' AS landcover_dominant, "
        + ", ".join(f"1.0 AS {c}" for c in chips_table._LAND_COVER[3:])
        + f") TO '{sidecar}' (FORMAT parquet)"
    )
    result = CliRunner().invoke(cli, _args(world, "--land-cover", str(sidecar)))
    assert result.exit_code == 0, result.output
    out = world.root / "out" / "chips.parquet"
    got = duckdb.sql(
        f"SELECT dataset, landcover_dominant FROM '{out}' WHERE id = 'ftw-33TUN0000' ORDER BY 1"
    ).fetchall()
    assert got == [("aa_2021", "Trees"), ("bb_2022", None)]


def test_chips_table_bad_land_cover_is_a_click_error(world: World, tmp_path: Path) -> None:
    bad = tmp_path / "bad.parquet"
    bad.write_text("x")
    result = CliRunner().invoke(cli, _args(world, "--land-cover", str(bad)))
    assert result.exit_code == 1
    assert "land cover file" in result.output
