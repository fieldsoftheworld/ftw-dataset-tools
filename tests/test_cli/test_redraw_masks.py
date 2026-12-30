"""Tests for the redraw-masks CLI command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import rasterio
from click.testing import CliRunner

from ftw_dataset_tools.api.chip_fields import write_chip_fields
from ftw_dataset_tools.api.geo import write_geoparquet
from ftw_dataset_tools.cli import cli
from tests.test_api.test_chip_fields import UTM, X0, Y0, _mask

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import Result


def _dataset(tmp_path: Path, chips: int = 2) -> Path:
    from shapely.geometry import box

    root = tmp_path / "ds"
    dirs = [root / "chips" / "32UMA" / f"ftw-32UMA000{k}_2024" for k in range(chips)]
    for chip_dir in dirs:
        _mask(chip_dir)
    shapes = [box(X0 + 11, Y0 + 11, X0 + 41, Y0 + 41), box(X0 + 51, Y0 + 51, X0 + 91, Y0 + 91)]
    gdf = gpd.GeoDataFrame(
        {"id": ["1", "2"], "crop:code": ["265", "259"], "metrics:area": [900.0, 1600.0]},
        geometry=shapes,
        crs=UTM,
    )
    write_chip_fields(write_geoparquet(tmp_path / "f.parquet", gdf=gdf.to_crs(4326)), root, dirs)
    return root


def _run(*args: object) -> Result:
    return CliRunner().invoke(cli, ["redraw-masks", *map(str, args)])


def test_redraws_a_dataset_into_a_new_folder(tmp_path: Path) -> None:
    root, out = _dataset(tmp_path), tmp_path / "out"

    result = _run(root, "--min-area", 1000, "--mask-type", "instance", "-o", out, "--workers", 2)

    assert result.exit_code == 0, result.output
    assert "Redrew 2 mask(s) of 2 chip(s), without 2 of 4 outlines" in result.output
    drawn = sorted(out.rglob("*.tif"))
    assert [p.name for p in drawn] == [f"ftw-32UMA000{k}_2024_instance.tif" for k in range(2)]
    with rasterio.open(drawn[0]) as src:
        assert set(src.read(1).ravel().tolist()) == {0, 2}


def test_a_chip_folder_and_an_unknown_crop(tmp_path: Path) -> None:
    root = _dataset(tmp_path, chips=1)
    chip = next((root / "chips" / "32UMA").iterdir())
    result = _run(chip, "--exclude-crop", "265", "--exclude-crop", "nope")
    assert result.exit_code == 0, result.output
    assert "No outline has crop nope" in result.output
    assert (chip / f"{chip.name}_semantic_2_class_redrawn.tif").is_file()


def test_errors_fail_the_command(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    assert "neither a chip folder" in _run(tmp_path).output
    result = _run(root, "--resolution", 2)
    assert result.exit_code != 0
    assert "2 chip(s) failed" in result.output
