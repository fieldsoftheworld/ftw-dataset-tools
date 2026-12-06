"""CLI tests for background-candidates, on the synthetic coast of the API tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import yaml
from click.testing import CliRunner

from ftw_dataset_tools.cli import cli
from tests.test_api.test_background import (  # noqa: F401 (autouse fixture)
    cell_id,
    local_sources,
    write_fields,
    write_gaul,
    write_grid,
)

if TYPE_CHECKING:
    from pathlib import Path


def sources(tmp_path: Path) -> list[str]:
    return [
        "--gaul-source",
        str(write_gaul(tmp_path / "gaul.parquet")),
        "--grid-source",
        str(write_grid(tmp_path / "grid.parquet")),
    ]


def test_writes_candidates(tmp_path: Path) -> None:
    fields = write_fields(tmp_path / "fields.parquet")
    flt = tmp_path / "filter.yaml"
    flt.write_text(yaml.safe_dump({"column": "crop", "include": ["wheat"], "exclude": ["forest"]}))
    out = tmp_path / "out.parquet"

    result = CliRunner().invoke(
        cli,
        [
            "background-candidates",
            str(fields),
            "--region",
            "AAA",
            "--class-filter",
            str(flt),
            "--band-km",
            "5",
            "-o",
            str(out),
            "--region-cells",
            str(tmp_path / "cells.parquet"),
            *sources(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Background candidates: 6 (2 land, 1 coastal, 3 ocean)" in result.output
    assert cell_id(2, 0) in set(gpd.read_parquet(out)["id"])
    assert f"Wrote {tmp_path / 'cells.parquet'}" in result.output


def test_unknown_unit_is_a_click_error(tmp_path: Path) -> None:
    fields = write_fields(tmp_path / "fields.parquet")

    result = CliRunner().invoke(
        cli,
        [
            "background-candidates",
            str(fields),
            "--region",
            "AAA,gaul1:77",
            "-o",
            str(tmp_path / "out.parquet"),
            *sources(tmp_path),
        ],
    )

    assert result.exit_code == 1
    assert "No GAUL unit matches gaul1:77" in result.output


def test_bad_unit_is_a_click_error(tmp_path: Path) -> None:
    fields = write_fields(tmp_path / "fields.parquet")

    result = CliRunner().invoke(
        cli,
        ["background-candidates", str(fields), "--region", "Austria", "-o", "o.parquet"],
    )

    assert result.exit_code == 1
    assert "not an ISO3 code" in result.output


def test_exclude_region(tmp_path: Path) -> None:
    fields = write_fields(tmp_path / "fields.parquet")
    out = tmp_path / "out.parquet"

    result = CliRunner().invoke(
        cli,
        [
            "background-candidates",
            str(fields),
            "--region",
            "AAA",
            "--exclude-region",
            "gaul2:12",
            "-o",
            str(out),
            *sources(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert not set(gpd.read_parquet(out)["id"]) & {cell_id(0, 2), cell_id(2, 2)}
