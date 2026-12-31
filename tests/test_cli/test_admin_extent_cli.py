"""CLI tests for --admin-extent, --exclude-admin-extent and --label-extent."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import rasterio
from click.testing import CliRunner
from shapely.geometry import LineString, box

from ftw_dataset_tools.api import admin_extent
from ftw_dataset_tools.api.label_extent import OUTSIDE_EXTENT_VALUE
from ftw_dataset_tools.cli import cli

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _gaul_fixture(base_dir: Path) -> str:
    by_country = base_dir / "by_country"
    by_country.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {
            "iso3_code": ["NLD", "NLD", "DEU"],
            "gaul0_name": ["Netherlands", "Netherlands", "Germany"],
            "gaul1_code": [9001, 9002, 3465],
            "gaul1_name": ["Main", "Island", "Nordrhein-Westfalen"],
            "gaul2_code": [9101, 9201, 34651],
            "gaul2_name": ["Main", "Island", "Heinsberg"],
        },
        geometry=[
            box(5.45, 50.95, 5.51, 51.05),
            box(4.50, 53.00, 4.55, 53.05),
            box(5.51, 50.95, 5.70, 51.05),
        ],
        crs="EPSG:4326",
    ).to_parquet(by_country / "NLD.parquet")
    return str(by_country / "*.parquet")


def _mask_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    # First chip straddles NLD/DEU (5.50..5.52); second chip is wholly outside NLD (5.60..5.62).
    chips = tmp_path / "chips.parquet"
    gpd.GeoDataFrame(
        {"id": ["ftw-31UGS0652", "ftw-31UGS1652"], "field_coverage_pct": [25.0, 25.0]},
        geometry=[box(5.50, 50.99, 5.52, 51.01), box(5.60, 50.99, 5.62, 51.01)],
        crs="EPSG:4326",
    ).to_parquet(chips)

    f1 = box(5.502, 50.995, 5.506, 51.005)
    f2 = box(5.602, 50.995, 5.606, 51.005)
    fields = tmp_path / "fields.parquet"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=[f1, f2], crs="EPSG:4326").to_parquet(fields)

    lines = tmp_path / "lines.parquet"
    gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[LineString(f1.exterior.coords), LineString(f2.exterior.coords)],
        crs="EPSG:4326",
    ).to_parquet(lines)
    return chips, fields, lines


class TestAdminExtentCli:
    """CLI coverage for create-masks and create-dataset administrative extents."""

    def test_create_masks_with_admin_extent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(admin_extent, "GAUL_SOURCE", _gaul_fixture(tmp_path / "gaul"))
        chips, fields, lines = _mask_inputs(tmp_path)
        out_dir = tmp_path / "out_masks"

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(chips),
                str(fields),
                str(lines),
                "--output-dir",
                str(out_dir),
                "--field-dataset",
                "nl_test",
                "--year",
                "2024",
                "--admin-extent",
                "NLD",
                "--exclude-admin-extent",
                "gaul1:9002",
                "--workers",
                "1",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "kept 1 of 2 chips" in result.output
        # Input chips file stays untouched; wholly-outside chip gets no folder or STAC item.
        assert len(gpd.read_parquet(chips)) == 2
        assert not (out_dir / "chips/31UGS/ftw-31UGS1652_2024").exists()

        tif = out_dir / "chips/31UGS/ftw-31UGS0652_2024/ftw-31UGS0652_2024_semantic_3_class.tif"
        with rasterio.open(tif) as src:
            arr = src.read(1)
        assert (arr[:, -10:] == OUTSIDE_EXTENT_VALUE).all()

        import json

        coll = json.loads((out_dir / "collection.json").read_text())
        assert coll["ftw:label_extent"] is True
        derived = [lk for lk in coll["links"] if lk["rel"] == "derived_from"]
        assert len(derived) == 1 and "administrative label extent" in derived[0]["title"]
        item = json.loads(
            (out_dir / "chips/31UGS/ftw-31UGS0652_2024/ftw-31UGS0652_2024.json").read_text()
        )
        assert 45.0 <= item["properties"]["ftw:label_extent_pct"] <= 55.0

    def test_create_masks_rejects_conflicting_extent_flags(self, tmp_path: Path) -> None:
        chips, fields, lines = _mask_inputs(tmp_path)
        runner = CliRunner()

        res1 = runner.invoke(
            cli,
            [
                "create-masks",
                str(chips),
                str(fields),
                str(lines),
                "--field-dataset",
                "nl_test",
                "--year",
                "2024",
                "--presence-only",
                "--admin-extent",
                "NLD",
            ],
        )
        assert res1.exit_code != 0
        assert "alternatives" in res1.output

        res2 = runner.invoke(
            cli,
            [
                "create-masks",
                str(chips),
                str(fields),
                str(lines),
                "--field-dataset",
                "nl_test",
                "--year",
                "2024",
                "--exclude-admin-extent",
                "gaul1:9002",
            ],
        )
        assert res2.exit_code != 0
        assert "requires --admin-extent" in res2.output

    def test_create_dataset_with_admin_extent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(admin_extent, "GAUL_SOURCE", _gaul_fixture(tmp_path / "gaul"))
        _, fields, _ = _mask_inputs(tmp_path)
        out_dir = tmp_path / "out_ds"

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-dataset",
                str(fields),
                "--output-dir",
                str(out_dir),
                "--field-dataset",
                "nl_ds",
                "--year",
                "2024",
                "--skip-images",
                "--min-coverage",
                "0.01",
                "--admin-extent",
                "NLD",
                "--exclude-admin-extent",
                "gaul1:9002",
                "--workers",
                "1",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Label extent:" in result.output
        assert (out_dir / "nl_ds_admin_extent.parquet").is_file()
