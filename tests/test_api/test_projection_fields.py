"""Projection extension fields of the chip items and their rasters."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pystac
import pytest
import rasterio
from pystac.extensions.projection import SCHEMA_URI
from rasterio.transform import from_origin

from ftw_dataset_tools.api.assets import add_raster_bands, share_projection_code
from ftw_dataset_tools.api.imagery.stac_child_items import _scene_crs, attach_season_to_parent
from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item, _write_items_parquet

if TYPE_CHECKING:
    from pathlib import Path

CHIP = "ftw-32UMA0101"
UTM = "EPSG:32632"
NO_CODE = "+proj=laea +lat_0=51.3 +lon_0=9.7 +datum=WGS84 +units=m"


def _raster(path: Path, crs: str | None = UTM, resolution: float = 10.0) -> Path:
    """A 40 m wide, 20 m high raster at the same corner whatever its resolution."""
    width, height = round(40 / resolution), round(20 / resolution)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=from_origin(500_000, 5_540_020, resolution, resolution),
    ) as dst:
        dst.write(np.ones((1, height, width), dtype="uint8"))
    return path


def _item(item_id: str = CHIP, **properties) -> pystac.Item:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    return pystac.Item(item_id, None, None, start, properties)


def _described(item: pystac.Item, key: str, path: Path) -> dict:
    asset = pystac.Asset(f"./{path.name}")
    item.add_asset(key, asset)
    add_raster_bands(asset, path)
    return asset.extra_fields


def _chip_item(chip_dir: Path) -> pystac.Item:
    info = ChipInfo(
        grid_id=CHIP,
        geometry={"type": "Point", "coordinates": [9.0, 50.0]},
        bbox=(9.0, 50.0, 9.001, 50.001),
    )
    extent = (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC))
    item = _create_chip_item(info, extent, chip_dir)
    assert item is not None
    return item


def _season_child(chip_dir: Path, scene_id: str, crs: str = UTM) -> pystac.Item:
    """A child item with a downloaded 10 m image and a remote true-colour scene."""
    image = _raster(chip_dir / f"{CHIP}_planting_image_s2.tif", crs)
    child = _item(f"{CHIP}_planting_s2")
    child.add_asset("visual", pystac.Asset("https://example.com/TCI.tif"))
    child.add_link(pystac.Link("via", f"https://example.com/items/{scene_id}"))
    _described(child, "image", image)
    return child


async def _read_items(path: Path) -> list[dict]:
    import rustac

    return (await rustac.read(str(path)))["features"]


class TestRasterFields:
    def test_grid_of_the_file(self, tmp_path: Path) -> None:
        item = _item()

        fields = _described(item, "a", _raster(tmp_path / "a.tif"))

        assert fields["proj:code"] == UTM
        assert fields["proj:bbox"] == [500_000, 5_540_000, 500_040, 5_540_020]
        assert fields["proj:shape"] == [2, 4]
        assert fields["proj:transform"] == [10, 0, 500_000, 0, -10, 5_540_020]
        assert "proj:wkt2" not in fields
        assert item.stac_extensions.count(SCHEMA_URI) == 1

    def test_crs_without_a_code_is_given_as_wkt2(self, tmp_path: Path) -> None:
        fields = _described(_item(), "a", _raster(tmp_path / "a.tif", NO_CODE))

        assert fields["proj:code"] is None
        assert rasterio.CRS.from_wkt(fields["proj:wkt2"]) == rasterio.CRS.from_string(NO_CODE)

    def test_no_crs(self, tmp_path: Path) -> None:
        fields = _described(_item(), "a", _raster(tmp_path / "a.tif", None))

        assert fields["proj:code"] is None
        assert "proj:wkt2" not in fields
        assert fields["proj:shape"] == [2, 4]

    @pytest.mark.parametrize(("item_code", "own"), [(UTM, False), ("EPSG:4326", True)])
    def test_code_only_where_it_differs_from_the_item(
        self, tmp_path: Path, item_code: str, own: bool
    ) -> None:
        item = _item(**{"proj:code": item_code})

        fields = _described(item, "a", _raster(tmp_path / "a.tif"))

        assert ("proj:code" in fields) is own

    def test_differing_codes_are_not_shared(self, tmp_path: Path) -> None:
        item = _item()
        a = _described(item, "a", _raster(tmp_path / "a.tif"))
        b = _described(item, "b", _raster(tmp_path / "b.tif", "EPSG:32633"))

        share_projection_code(item)

        assert "proj:code" not in item.properties
        assert (a["proj:code"], b["proj:code"]) == (UTM, "EPSG:32633")


class TestChipItem:
    def test_finer_masks_and_imagery_from_the_next_zone(self, tmp_path: Path) -> None:
        _raster(tmp_path / f"{CHIP}_semantic_2_class.tif", resolution=2.5)
        _raster(tmp_path / f"{CHIP}_instance.tif", resolution=2.5)
        item = _chip_item(tmp_path)

        attach_season_to_parent(
            item, _season_child(tmp_path, "S2B_T31UGS_20240501T103000_L2A"), "planting", tmp_path
        )

        assert item.properties["proj:code"] == UTM
        mask = item.assets["semantic_2class_mask"].extra_fields
        image = item.assets["planting_image"].extra_fields
        assert "proj:code" not in mask
        assert "proj:code" not in image
        assert mask["proj:bbox"] == image["proj:bbox"]
        assert (mask["proj:shape"], image["proj:shape"]) == ([8, 16], [2, 4])
        assert (mask["proj:transform"][0], image["proj:transform"][0]) == (2.5, 10)
        visual = item.assets["planting_visual"].extra_fields
        assert visual["proj:code"] == "EPSG:32631"
        assert "proj:bbox" not in visual

    def test_items_parquet_round_trip(self, tmp_path: Path) -> None:
        chip_dir = tmp_path / "chip"
        chip_dir.mkdir()
        _raster(chip_dir / f"{CHIP}_semantic_2_class.tif")
        described = _chip_item(chip_dir)
        # A chip whose masks disagree on their CRS has no item-level code.
        _raster(chip_dir / f"{CHIP}_instance.tif", "EPSG:4326")
        mixed = _chip_item(chip_dir)
        mixed.id = "mixed"
        path = tmp_path / "items.parquet"

        _write_items_parquet([described, mixed], path)

        rows = duckdb.sql(
            f'SELECT id, "proj:code", assets.semantic_2class_mask."proj:shape" '
            f"FROM read_parquet('{path}') ORDER BY id"
        ).fetchall()
        assert rows == [(CHIP, UTM, [2, 4]), ("mixed", None, [2, 4])]
        by_id = {feature["id"]: feature for feature in asyncio.run(_read_items(path))}
        assert SCHEMA_URI in by_id[CHIP]["stac_extensions"]
        written = described.to_dict()["assets"]["semantic_2class_mask"]
        read = by_id[CHIP]["assets"]["semantic_2class_mask"]
        for key in ("proj:bbox", "proj:shape", "proj:transform"):
            assert read[key] == written[key]

    def test_download_onto_an_item_built_before_the_fields(self, tmp_path: Path) -> None:
        old = {**_item().to_dict(), "links": []}
        path = tmp_path / f"{CHIP}.json"
        path.write_text(json.dumps(old))
        item = pystac.Item.from_file(str(path))
        assert "proj:code" not in item.properties

        attach_season_to_parent(item, _season_child(tmp_path, "unknown"), "planting", tmp_path)

        assert item.assets["planting_image"].extra_fields["proj:code"] == UTM
        assert "proj:code" not in item.assets["planting_visual"].extra_fields


@pytest.mark.parametrize(
    ("scene_id", "expected"),
    [
        ("S2B_T33UXP_20240615T101559_L2A", "EPSG:32633"),
        ("S2A_36MZE_20240615_0_L2A", "EPSG:32736"),
        ("S2A_MSIL2A_20240615T101559_R065_T08VNK_20240615T160000", "EPSG:32608"),
        ("S2A_TILE_20240615_test", None),
    ],
)
def test_scene_crs(scene_id: str, expected: str | None) -> None:
    assert _scene_crs(scene_id) == expected
