"""Tests for the STAC API."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest


def _write_mask(path: Path, values: list[list[int]], dtype: str = "uint8") -> None:
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    from ftw_dataset_tools.api.raster_stats import compute_band_stats, embed_band_stats

    data = np.array(values, dtype=dtype)
    with rasterio.open(
        path,
        "w",
        driver="COG",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_bounds(0, 0, 1, 1, data.shape[1], data.shape[0]),
        compress="deflate",
    ) as dst:
        dst.write(data, 1)
        embed_band_stats(dst, 1, compute_band_stats(data))


class TestChipInfoWithYear:
    """Tests for ChipInfo year-based naming."""

    def test_item_id_without_year(self) -> None:
        """Test item_id property without year returns grid_id."""
        from ftw_dataset_tools.api.stac import ChipInfo

        chip_info = ChipInfo(
            grid_id="ftw-34UFF1628",
            geometry={"type": "Polygon", "coordinates": []},
            bbox=(0.0, 0.0, 1.0, 1.0),
        )

        assert chip_info.item_id == "ftw-34UFF1628"
        assert chip_info.dir_name == "ftw-34UFF1628"

    def test_item_id_with_year(self) -> None:
        """Test item_id property with year includes year suffix."""
        from ftw_dataset_tools.api.stac import ChipInfo

        chip_info = ChipInfo(
            grid_id="ftw-34UFF1628",
            geometry={"type": "Polygon", "coordinates": []},
            bbox=(0.0, 0.0, 1.0, 1.0),
            year=2024,
        )

        assert chip_info.item_id == "ftw-34UFF1628_2024"
        assert chip_info.dir_name == "ftw-34UFF1628_2024"

    def test_year_property_stored(self) -> None:
        """Test that year property is stored correctly."""
        from ftw_dataset_tools.api.stac import ChipInfo

        chip_info = ChipInfo(
            grid_id="grid_001",
            geometry={"type": "Polygon", "coordinates": []},
            bbox=(0.0, 0.0, 1.0, 1.0),
            year=2023,
        )

        assert chip_info.year == 2023


class TestChipItemAssetHrefs:
    """Tests for STAC item asset href generation."""

    def test_asset_href_colocated(self, tmp_path: Path) -> None:
        """Test asset hrefs are relative to item directory when co-located."""
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        # Create chip directory with mask files
        chip_dir = tmp_path / "chips" / "grid_001"
        chip_dir.mkdir(parents=True)

        # Create dummy mask files with NEW naming convention (no dataset prefix)
        _write_mask(chip_dir / "grid_001_instance.tif", [[0, 1], [1, 0]], dtype="uint32")
        _write_mask(chip_dir / "grid_001_semantic_2_class.tif", [[0, 1], [1, 0]])
        _write_mask(chip_dir / "grid_001_semantic_3_class.tif", [[0, 1], [2, 0]])

        chip_info = ChipInfo(
            grid_id="grid_001",
            geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            bbox=(0.0, 0.0, 1.0, 1.0),
        )

        temporal_extent = (
            datetime(2023, 1, 1, tzinfo=UTC),
            datetime(2023, 12, 31, tzinfo=UTC),
        )

        # Call with chip_dir for co-located assets
        item = _create_chip_item(
            chip_info=chip_info,
            chip_dir=chip_dir,
            temporal_extent=temporal_extent,
        )

        assert item is not None
        # Verify relative paths are simple (same directory)
        assert item.assets["instance_mask"].href == "./grid_001_instance.tif"
        assert item.assets["semantic_2class_mask"].href == "./grid_001_semantic_2_class.tif"
        assert item.assets["semantic_3class_mask"].href == "./grid_001_semantic_3_class.tif"

    def test_chip_field_outlines_are_an_asset(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import ChipInfo, _build_item_assets, _create_chip_item

        chip_dir = tmp_path / "chips" / "grid_001"
        chip_dir.mkdir(parents=True)
        _write_mask(chip_dir / "grid_001_semantic_2_class.tif", [[0, 1], [1, 0]])
        (chip_dir / "grid_001_fields.parquet").write_bytes(b"PAR1")
        chip_info = ChipInfo(
            grid_id="grid_001",
            geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            bbox=(0.0, 0.0, 1.0, 1.0),
        )
        extent = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 12, 31, tzinfo=UTC))

        item = _create_chip_item(chip_info=chip_info, chip_dir=chip_dir, temporal_extent=extent)

        asset = item.assets["field_boundaries"]
        assert asset.href == "./grid_001_fields.parquet"
        assert asset.media_type == "application/vnd.apache.parquet"
        assert "field_boundaries" in _build_item_assets(chip_fields=True)
        assert "field_boundaries" not in _build_item_assets()

    def test_decode_masks_registered_as_assets(self, tmp_path: Path) -> None:
        """DECODE layers become STAC assets with their own titles when present."""
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        chip_dir = tmp_path / "chips" / "grid_001"
        chip_dir.mkdir(parents=True)
        _write_mask(chip_dir / "grid_001_semantic_2_class.tif", [[0, 1], [1, 0]])
        _write_mask(chip_dir / "grid_001_decode_boundary.tif", [[0, 1], [1, 0]])
        _write_mask(
            chip_dir / "grid_001_decode_distance.tif",
            [[0.0, 0.5], [1.0, 0.0]],
            dtype="float32",
        )

        item = _create_chip_item(
            chip_info=ChipInfo(
                grid_id="grid_001",
                geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
                bbox=(0.0, 0.0, 1.0, 1.0),
            ),
            chip_dir=chip_dir,
            temporal_extent=(
                datetime(2023, 1, 1, tzinfo=UTC),
                datetime(2023, 12, 31, tzinfo=UTC),
            ),
        )

        assert item is not None
        assert item.assets["decode_boundary_mask"].href == "./grid_001_decode_boundary.tif"
        assert item.assets["decode_distance_mask"].href == "./grid_001_decode_distance.tif"
        # Titles are specific, not the generic "<name> mask" fallback.
        assert item.assets["decode_boundary_mask"].title == "DECODE field boundary mask"
        assert item.assets["decode_distance_mask"].title == (
            "DECODE normalized distance-to-boundary map"
        )
        # Mask types that were not written must not appear.
        assert "instance_mask" not in item.assets

    def test_decode_masks_absent_when_not_generated(self, tmp_path: Path) -> None:
        """A dataset built without the DECODE layers gets no DECODE assets."""
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        chip_dir = tmp_path / "chips" / "grid_001"
        chip_dir.mkdir(parents=True)
        _write_mask(chip_dir / "grid_001_semantic_2_class.tif", [[0, 1], [1, 0]])

        item = _create_chip_item(
            chip_info=ChipInfo(
                grid_id="grid_001",
                geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
                bbox=(0.0, 0.0, 1.0, 1.0),
            ),
            chip_dir=chip_dir,
            temporal_extent=(
                datetime(2023, 1, 1, tzinfo=UTC),
                datetime(2023, 12, 31, tzinfo=UTC),
            ),
        )

        assert item is not None
        assert "decode_boundary_mask" not in item.assets
        assert "decode_distance_mask" not in item.assets

    def test_returns_none_when_no_masks_exist(self, tmp_path: Path) -> None:
        """Test that None is returned when no mask files exist."""
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        # Create empty chip directory
        chip_dir = tmp_path / "chips" / "grid_001"
        chip_dir.mkdir(parents=True)

        chip_info = ChipInfo(
            grid_id="grid_001",
            geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            bbox=(0.0, 0.0, 1.0, 1.0),
        )

        temporal_extent = (
            datetime(2023, 1, 1, tzinfo=UTC),
            datetime(2023, 12, 31, tzinfo=UTC),
        )

        # Call with chip_dir but no mask files
        item = _create_chip_item(
            chip_info=chip_info,
            chip_dir=chip_dir,
            temporal_extent=temporal_extent,
        )

        assert item is None

    def test_asset_href_with_year(self, tmp_path: Path) -> None:
        """Test asset hrefs include year in filenames when year is set."""
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        # Create chip directory with year-based mask files
        chip_dir = tmp_path / "chips" / "grid_001_2024"
        chip_dir.mkdir(parents=True)

        # Create dummy mask files with year in filename
        _write_mask(chip_dir / "grid_001_2024_instance.tif", [[0, 1], [1, 0]], dtype="uint32")
        _write_mask(chip_dir / "grid_001_2024_semantic_2_class.tif", [[0, 1], [1, 0]])

        chip_info = ChipInfo(
            grid_id="grid_001",
            geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            bbox=(0.0, 0.0, 1.0, 1.0),
            year=2024,
        )

        temporal_extent = (
            datetime(2024, 1, 1, tzinfo=UTC),
            datetime(2024, 12, 31, tzinfo=UTC),
        )

        item = _create_chip_item(
            chip_info=chip_info,
            chip_dir=chip_dir,
            temporal_extent=temporal_extent,
        )

        assert item is not None
        # Verify item ID includes year
        assert item.id == "grid_001_2024"
        # Verify asset hrefs include year
        assert item.assets["instance_mask"].href == "./grid_001_2024_instance.tif"
        assert item.assets["semantic_2class_mask"].href == "./grid_001_2024_semantic_2_class.tif"
        # Verify FTW extension property
        assert item.properties.get("ftw:calendar_year") == 2024


class TestGenerateStacCatalogSignature:
    """Tests for generate_stac_catalog function signature."""

    def test_chips_base_dir_is_derived_not_a_parameter(self) -> None:
        """The chip layout is fixed, so no caller can point it somewhere else.

        CHIP_LAYOUT writes every item to ``<output_dir>/chips/...``; a caller
        that could pass a different base would produce dangling asset hrefs.
        """
        import inspect

        from ftw_dataset_tools.api.stac import chips_base_dir_for, generate_stac_catalog

        sig = inspect.signature(generate_stac_catalog)
        assert "chips_base_dir" not in sig.parameters
        assert chips_base_dir_for(Path("/data/out")) == Path("/data/out/chips")


class TestChipItemAssetMetadata:
    def _chip_item(self, tmp_path: Path, checksums: bool = False):
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        chip_dir = tmp_path / "ftw-1"
        chip_dir.mkdir()
        _write_mask(chip_dir / "ftw-1_semantic_3_class.tif", [[0, 1], [2, 0]])
        _write_mask(chip_dir / "ftw-1_instance.tif", [[0, 4], [4, 0]], dtype="uint32")
        _write_mask(chip_dir / "ftw-1_decode_boundary.tif", [[0, 1], [1, 0]])
        _write_mask(
            chip_dir / "ftw-1_decode_distance.tif",
            [[0.0, 0.5], [1.0, 0.0]],
            dtype="float32",
        )

        chip_info = ChipInfo(
            grid_id="ftw-1",
            geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            bbox=(0.0, 0.0, 1.0, 1.0),
        )
        return _create_chip_item(
            chip_info=chip_info,
            temporal_extent=(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC)),
            chip_dir=chip_dir,
            checksums=checksums,
        )

    def test_mask_assets_have_size_type_roles_and_bands(self, tmp_path: Path) -> None:
        item = self._chip_item(tmp_path)
        assert item is not None

        semantic = item.assets["semantic_3class_mask"]
        assert semantic.media_type == "image/tiff; application=geotiff; profile=cloud-optimized"
        assert semantic.roles == ["labels"]
        assert semantic.extra_fields["file:size"] > 0
        assert "file:checksum" not in semantic.extra_fields
        band = semantic.extra_fields["raster:bands"][0]
        assert band["data_type"] == "uint8"
        assert band["statistics"]["maximum"] == 2
        assert [c["value"] for c in band["classification:classes"]] == [0, 1, 2]

        instance = item.assets["instance_mask"]
        iband = instance.extra_fields["raster:bands"][0]
        assert iband["data_type"] == "uint32"
        assert "classification:classes" not in iband

    def test_checksums_when_enabled(self, tmp_path: Path) -> None:
        item = self._chip_item(tmp_path, checksums=True)
        assert item is not None

        checksum = item.assets["semantic_3class_mask"].extra_fields["file:checksum"]
        assert checksum.startswith("1220")
        assert len(checksum) == 4 + 64

    def test_extensions_registered_on_item(self, tmp_path: Path) -> None:
        item = self._chip_item(tmp_path)
        assert item is not None

        assert "https://stac-extensions.github.io/file/v2.1.0/schema.json" in item.stac_extensions
        assert "https://stac-extensions.github.io/raster/v1.1.0/schema.json" in item.stac_extensions
        assert (
            "https://stac-extensions.github.io/classification/v2.0.0/schema.json"
            in item.stac_extensions
        )

    def test_corrupt_mask_raises_mask_read_error_naming_the_file(self, tmp_path: Path) -> None:
        """A mask truncated by a killed run must fail loudly, not with a traceback."""
        import pytest
        from rasterio.errors import RasterioError

        from ftw_dataset_tools.api.assets import MaskReadError
        from ftw_dataset_tools.api.stac import ChipInfo, _create_chip_item

        chip_dir = tmp_path / "ftw-1"
        chip_dir.mkdir()
        mask_path = chip_dir / "ftw-1_semantic_3_class.tif"
        _write_mask(mask_path, [[0, 1], [2, 0]])
        with mask_path.open("r+b") as handle:
            handle.truncate(16)

        chip_info = ChipInfo(
            grid_id="ftw-1",
            geometry={"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            bbox=(0.0, 0.0, 1.0, 1.0),
        )

        with pytest.raises(MaskReadError) as excinfo:
            _create_chip_item(
                chip_info=chip_info,
                temporal_extent=(
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 12, 31, tzinfo=UTC),
                ),
                chip_dir=chip_dir,
            )

        assert "ftw-1_semantic_3_class.tif" in str(excinfo.value)
        assert excinfo.value.path == mask_path
        assert not isinstance(excinfo.value, RasterioError)

    def test_decode_assets_classified_or_described(self, tmp_path: Path) -> None:
        item = self._chip_item(tmp_path)
        assert item is not None

        boundary = item.assets["decode_boundary_mask"].extra_fields["raster:bands"][0]
        assert [c["name"] for c in boundary["classification:classes"]] == ["background", "boundary"]
        # The overlay draws from these hints, with the background left transparent.
        hints = {c["name"]: c.get("color_hint") for c in boundary["classification:classes"]}
        assert hints == {"background": None, "boundary": "D55E00"}
        assert item.properties["renders"]["decode_boundary"]["colormap"] == {
            "0": [0, 0, 0, 0],
            "1": [213, 94, 0, 255],
        }
        assert "nodata" not in item.properties["renders"]["decode_boundary"]

        distance = item.assets["decode_distance_mask"].extra_fields["raster:bands"][0]
        assert distance["data_type"] == "float32"
        assert "classification:classes" not in distance
        assert "decode_distance_max_px" in distance["description"]


@pytest.mark.parametrize(("background", "label_extent"), [(0, False), (3, False), (0, True)])
def test_collection_item_assets_match_the_item_classes(
    tmp_path: Path, background: int, label_extent: bool
) -> None:
    """A built collection's item_assets carry the very class list its items carry."""
    build_catalog(
        tmp_path,
        background_class_value=background,
        label_extent=label_extent,
        crop_calendar=False,
    )
    collection = json.loads((tmp_path / "collection.json").read_text())
    item = json.loads(
        (
            tmp_path / "chips" / "33UXP" / "ftw-33UXP0410_2024" / "ftw-33UXP0410_2024.json"
        ).read_text()
    )
    key = "semantic_2class_mask"
    assert (
        collection["item_assets"][key]["classification:classes"]
        == item["assets"][key]["classification:classes"]
    )
    assert (
        "https://stac-extensions.github.io/classification/v2.0.0/schema.json"
        in collection["stac_extensions"]
    )


def build_catalog(
    tmp_path: Path,
    checksums: bool = False,
    config=None,
    provenance=None,
    filtered: bool = False,
    with_masks: bool = True,
    grid_id: str = "ftw-33UXP0410",
    chips_path: Path | None = None,
    fields_path: Path | None = None,
    background_class_value: int = 0,
    crop_calendar: bool = True,
    label_extent: bool = False,
    field_embeddings_file: Path | None = None,
):
    """Build a one-chip STAC catalog in ``tmp_path``; safe to call again on the same tree."""
    import geopandas as gpd
    from shapely.geometry import box

    from ftw_dataset_tools.api.masks import get_mgrs_square
    from ftw_dataset_tools.api.stac import generate_stac_catalog

    fields = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:4326",
    )
    if fields_path is None:
        fields_path = tmp_path / "ds_fields.parquet"
        fields.to_parquet(fields_path)
    lines_path = tmp_path / "ds_boundary_lines.parquet"
    fields.to_parquet(lines_path)
    if chips_path is None:
        chips = gpd.GeoDataFrame(
            {"id": [grid_id], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        )
        chips_path = tmp_path / "ds_chips.parquet"
        chips.to_parquet(chips_path)

    filtered_fields_path = None
    if filtered:
        filtered_fields_path = tmp_path / "ds_fields_filtered.parquet"
        fields.to_parquet(filtered_fields_path)

    chips_base = tmp_path / "chips"
    square = get_mgrs_square(grid_id)
    chip_dir = chips_base / square / f"{grid_id}_2024"
    chip_dir.mkdir(parents=True, exist_ok=True)
    if with_masks:
        _write_mask(chip_dir / f"{grid_id}_2024_semantic_2_class.tif", [[0, 1], [1, 0]])

    return generate_stac_catalog(
        output_dir=tmp_path,
        field_dataset="ds",
        fields_file=fields_path,
        chips_file=chips_path,
        boundary_lines_file=lines_path,
        filtered_fields_file=filtered_fields_path,
        field_embeddings_file=field_embeddings_file,
        year=2024,
        checksums=checksums,
        config=config,
        provenance=provenance,
        background_class_value=background_class_value,
        crop_calendar=crop_calendar,
        label_extent=label_extent,
    )


class TestCropCalendarExtent:
    def _item(self, tmp_path: Path) -> dict:
        import json

        chip_id = "ftw-33UXP0410_2024"
        return json.loads((tmp_path / "chips" / "33UXP" / chip_id / f"{chip_id}.json").read_text())

    def _use_season(self, lookup, planting_day: int, harvest_day: int) -> None:
        from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates

        lookup.return_value = {"summer": CropCalendarDates(planting_day, harvest_day)}

    def test_item_spans_crop_season(self, tmp_path: Path, stac_crop_calendar) -> None:
        self._use_season(stac_crop_calendar, 100, 250)

        result = build_catalog(tmp_path)

        props = self._item(tmp_path)["properties"]
        assert props["start_datetime"] == "2024-04-09T00:00:00+00:00"
        assert props["end_datetime"] == "2024-09-06T23:59:59+00:00"
        assert result.temporal_extent == (
            datetime(2024, 1, 1, tzinfo=UTC),
            datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC),
        )

    def test_both_seasons_are_recorded_on_the_chip(
        self, tmp_path: Path, stac_crop_calendar
    ) -> None:
        """Whatever imagery the chip gets: a mosaics-only chip keeps its calendar."""
        from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates

        stac_crop_calendar.return_value = {
            "summer": CropCalendarDates(101, 297),
            "winter": CropCalendarDates(280, 204),
        }
        build_catalog(tmp_path)

        props = self._item(tmp_path)["properties"]
        assert props["ftw:summer_planting_day"] == 101
        assert props["ftw:summer_harvest_day"] == 297
        assert props["ftw:winter_planting_day"] == 280
        assert props["ftw:winter_harvest_day"] == 204
        assert props["start_datetime"].startswith("2024-04-10")  # the summer season

    def test_a_season_without_data_is_left_out(self, tmp_path: Path, stac_crop_calendar) -> None:
        from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates

        stac_crop_calendar.return_value = {"winter": CropCalendarDates(280, 204)}
        build_catalog(tmp_path)

        props = self._item(tmp_path)["properties"]
        assert props["ftw:winter_planting_day"] == 280
        assert "ftw:summer_planting_day" not in props
        assert props["start_datetime"].startswith("2024-01-01")  # no summer: the year

    def test_next_year_harvest_widens_collection(self, tmp_path: Path, stac_crop_calendar) -> None:
        import json

        self._use_season(stac_crop_calendar, 300, 60)

        result = build_catalog(tmp_path)

        assert self._item(tmp_path)["properties"]["end_datetime"] == "2025-03-01T23:59:59+00:00"
        assert result.temporal_extent[1] == datetime(2025, 3, 1, 23, 59, 59, tzinfo=UTC)
        coll = json.loads(result.collection_path.read_text())
        assert coll["extent"]["temporal"]["interval"][0][1] == "2025-03-01T23:59:59Z"

    def _narrow_to_imagery(self, tmp_path: Path) -> None:
        """What selection does to the chip: its range becomes its imagery's (Q1-Q4 2024)."""
        import json

        chip_id = "ftw-33UXP0410_2024"
        path = tmp_path / "chips" / "33UXP" / chip_id / f"{chip_id}.json"
        item = json.loads(path.read_text())
        item["properties"]["start_datetime"] = "2024-01-01T00:00:00Z"
        item["properties"]["end_datetime"] = "2024-12-31T23:59:59Z"
        path.write_text(json.dumps(item))

    def test_extent_follows_the_chips_once_imagery_narrows_them(
        self, tmp_path: Path, stac_crop_calendar
    ) -> None:
        """lacuna_2019 kept the stac stage's 2020-06-21 end after mosaics made it 2019."""
        import json

        from ftw_dataset_tools.api.stac import refresh_temporal_extent

        self._use_season(stac_crop_calendar, 300, 60)
        result = build_catalog(tmp_path, provenance={"config": {"year": 2024}})
        self._narrow_to_imagery(tmp_path)

        assert refresh_temporal_extent(tmp_path) is True
        coll = json.loads(result.collection_path.read_text())
        assert coll["extent"]["temporal"]["interval"] == [
            ["2024-01-01T00:00:00Z", "2024-12-31T23:59:59Z"]
        ]
        assert refresh_temporal_extent(tmp_path) is False  # already current

    def test_extent_is_kept_without_the_fields_extent(
        self, tmp_path: Path, stac_crop_calendar
    ) -> None:
        """No dates and no year to start from: the stac stage's extent is left alone."""
        import json

        from ftw_dataset_tools.api.stac import refresh_temporal_extent

        self._use_season(stac_crop_calendar, 300, 60)
        result = build_catalog(tmp_path)  # no ftw:config, so no year
        self._narrow_to_imagery(tmp_path)

        assert refresh_temporal_extent(tmp_path) is False
        after = json.loads(result.collection_path.read_text())
        assert after["extent"]["temporal"]["interval"][0][1] == "2025-03-01T23:59:59Z"

    def test_extent_keeps_the_fields_dates(self, tmp_path: Path, stac_crop_calendar) -> None:
        """The fields' own dates stay in the extent, as the stac stage starts from them."""
        import json

        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import box

        from ftw_dataset_tools.api.stac import refresh_temporal_extent

        fields_path = tmp_path / "ds_fields.parquet"
        gpd.GeoDataFrame(
            {
                "id": [1, 2],
                "determination_datetime": pd.to_datetime(
                    ["2023-11-15T00:00:00Z", "2024-08-01T00:00:00Z"]
                ),
            },
            geometry=[box(0, 0, 1, 1), box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(fields_path)
        self._use_season(stac_crop_calendar, 300, 60)
        result = build_catalog(tmp_path, fields_path=fields_path)
        self._narrow_to_imagery(tmp_path)

        refresh_temporal_extent(tmp_path)
        coll = json.loads(result.collection_path.read_text())
        assert coll["extent"]["temporal"]["interval"] == [
            ["2023-11-15T00:00:00Z", "2024-12-31T23:59:59Z"]
        ]

    def test_selection_refreshes_the_extent(self, tmp_path: Path, stac_crop_calendar) -> None:
        import json
        from unittest.mock import patch

        from ftw_dataset_tools.api.imagery import selection_workflow

        self._use_season(stac_crop_calendar, 300, 60)
        result = build_catalog(tmp_path, provenance={"config": {"year": 2024}})

        def select(**_kwargs: object) -> object:
            self._narrow_to_imagery(tmp_path)
            return selection_workflow.SelectionWorkflowResult()

        with patch.object(selection_workflow, "_select_mode", side_effect=select):
            selection_workflow.select_imagery_modes_for_catalog(tmp_path, "scenes", year=2024)

        coll = json.loads(result.collection_path.read_text())
        assert coll["extent"]["temporal"]["interval"][0][1] == "2024-12-31T23:59:59Z"

    def test_outside_calendar_keeps_year(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level("INFO")

        build_catalog(tmp_path)

        props = self._item(tmp_path)["properties"]
        assert props["start_datetime"] == "2024-01-01T00:00:00+00:00"
        assert props["end_datetime"] == "2024-12-31T23:59:59+00:00"
        assert any("outside the crop calendar" in m for m in caplog.messages)

    def test_disabled_skips_lookup(self, tmp_path: Path, stac_crop_calendar) -> None:
        self._use_season(stac_crop_calendar, 100, 250)

        build_catalog(tmp_path, crop_calendar=False)

        stac_crop_calendar.assert_not_called()
        assert self._item(tmp_path)["properties"]["start_datetime"] == "2024-01-01T00:00:00+00:00"


class TestCollectionAssetMetadata:
    def test_parquet_and_items_assets(self, tmp_path: Path) -> None:
        result = build_catalog(tmp_path)
        fields_path = tmp_path / "ds_fields.parquet"
        chips_path = tmp_path / "ds_chips.parquet"

        import pystac

        coll = pystac.Collection.from_file(str(result.collection_path))
        assert coll.assets["fields"].extra_fields["file:size"] == fields_path.stat().st_size
        assert coll.assets["fields"].media_type == "application/vnd.apache.parquet"

        items_asset = coll.assets["items"]
        assert items_asset.media_type == "application/vnd.apache.parquet"
        assert items_asset.roles == ["collection-mirror"]
        assert items_asset.extra_fields["file:size"] == result.items_parquet_path.stat().st_size
        assert coll.assets["chips"].extra_fields["file:size"] == chips_path.stat().st_size

    def test_collections_have_no_self_link(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)
        rels = [link["rel"] for link in json.loads(result.collection_path.read_text())["links"]]
        assert "self" not in rels

    def test_checksums_on_collection_and_items_assets(self, tmp_path: Path) -> None:
        import pystac

        result = build_catalog(tmp_path, checksums=True)

        coll = pystac.Collection.from_file(str(result.collection_path))
        assert coll.assets["fields"].extra_fields["file:checksum"].startswith("1220")
        assert coll.assets["boundary_lines"].extra_fields["file:checksum"].startswith("1220")
        assert coll.assets["chips"].extra_fields["file:checksum"].startswith("1220")
        assert coll.assets["items"].extra_fields["file:checksum"].startswith("1220")


class TestSingleCollectionLayout:
    def test_tree_and_links(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)

        assert result.collection_path == tmp_path / "collection.json"
        assert not (tmp_path / "catalog.json").exists()
        assert not any(p.name.endswith("-source") for p in tmp_path.iterdir())
        assert result.subcatalog_paths == {"33UXP": tmp_path / "chips" / "33UXP" / "catalog.json"}

        coll = json.loads(result.collection_path.read_text())
        assert coll["id"] == "ds"
        children = [link["href"] for link in coll["links"] if link["rel"] == "child"]
        assert children == ["./chips/33UXP/catalog.json"]
        assert not [link for link in coll["links"] if link["rel"] == "item"]
        assert set(coll["assets"]) >= {"fields", "boundary_lines", "chips", "items"}
        assert coll["assets"]["fields"]["href"] == "./ds_fields.parquet"
        assert coll["assets"]["items"]["href"] == "./items.parquet"
        assert "ftw:config" not in coll

        sub = json.loads(result.subcatalog_paths["33UXP"].read_text())
        items = [link["href"] for link in sub["links"] if link["rel"] == "item"]
        assert items == ["./ftw-33UXP0410_2024/ftw-33UXP0410_2024.json"]
        parent_links = [link["href"] for link in sub["links"] if link["rel"] == "parent"]
        assert parent_links == ["../../collection.json"]
        item_path = tmp_path / "chips" / "33UXP" / "ftw-33UXP0410_2024" / "ftw-33UXP0410_2024.json"
        assert item_path.exists()
        item = json.loads(item_path.read_text())
        assert (
            item["assets"]["semantic_2class_mask"]["href"]
            == "./ftw-33UXP0410_2024_semantic_2_class.tif"
        )
        assert item["collection"] == "ds"
        collection_links = [link["href"] for link in item["links"] if link["rel"] == "collection"]
        assert collection_links == ["../../../collection.json"]

        import duckdb

        con = duckdb.connect()
        con.install_extension("spatial")
        con.load_extension("spatial")
        distinct_collections = con.execute(
            f"SELECT DISTINCT collection FROM read_parquet('{result.items_parquet_path}')"
        ).fetchall()
        assert distinct_collections == [("ds",)]

    def test_items_parquet_links_are_relative(self, tmp_path: Path) -> None:
        """The mirror ships inside the collection, so its links must travel.

        items.parquet is a root asset of a self-contained collection. Any
        absolute href in it is a path on the build machine that resolves
        nowhere for whoever downloads the collection.
        """
        import duckdb

        result = build_catalog(tmp_path)

        con = duckdb.connect()
        con.install_extension("spatial")
        con.load_extension("spatial")
        rows = con.execute(
            f"SELECT links FROM read_parquet('{result.items_parquet_path}')"
        ).fetchall()
        hrefs = [link["href"] for (links,) in rows for link in links]

        assert hrefs
        assert [href for href in hrefs if href.startswith("/")] == []
        assert not any(str(tmp_path) in href for href in hrefs)
        assert "../../../collection.json" in hrefs

    def test_filtered_fields_asset(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path, filtered=True)

        coll = json.loads(result.collection_path.read_text())
        assert coll["assets"]["fields_filtered"]["href"] == "./ds_fields_filtered.parquet"
        assert coll["assets"]["fields_filtered"]["roles"] == ["data"]

    def test_filtered_fields_asset_counts_dropped_hidden_fields(self, tmp_path: Path) -> None:
        from datetime import UTC, datetime

        import geopandas as gpd
        import pystac
        from shapely.geometry import box

        from ftw_dataset_tools.api import hidden_fields
        from ftw_dataset_tools.api.stac import HIDDEN_FIELDS_DROPPED, _add_filtered_fields

        def collection() -> pystac.Collection:
            extent = pystac.Extent(
                pystac.SpatialExtent([[0, 0, 1, 1]]),
                pystac.TemporalExtent([[datetime(2024, 1, 1, tzinfo=UTC), None]]),
            )
            return pystac.Collection("ds", "d", extent)

        path = tmp_path / "ds_fields_filtered.parquet"
        gpd.GeoDataFrame(
            {"id": [1, 2]}, geometry=[box(0, 0, 1, 1)] * 2, crs="EPSG:4326"
        ).to_parquet(path)
        plain = collection()
        _add_filtered_fields(plain, path, checksums=False)
        asset = plain.assets["fields_filtered"]
        assert asset.title == "Field polygons after the class filter"
        assert HIDDEN_FIELDS_DROPPED not in asset.extra_fields

        hidden_fields.drop_hidden_fields(path, path)
        dropped = collection()
        _add_filtered_fields(dropped, path, checksums=False)
        asset = dropped.assets["fields_filtered"]
        assert asset.title == "Field polygons the masks were drawn from"
        assert asset.extra_fields[HIDDEN_FIELDS_DROPPED] == 1

    def test_filtered_fields_asset_counts_dropped_narrow_fields(self, tmp_path: Path) -> None:
        from datetime import UTC, datetime

        import geopandas as gpd
        import pystac
        from shapely.geometry import box

        from ftw_dataset_tools.api import field_width
        from ftw_dataset_tools.api.stac import (
            HIDDEN_FIELDS_DROPPED,
            NARROW_FIELDS_DROPPED,
            _add_filtered_fields,
        )

        extent = pystac.Extent(
            pystac.SpatialExtent([[0, 0, 1, 1]]),
            pystac.TemporalExtent([[datetime(2024, 1, 1, tzinfo=UTC), None]]),
        )
        path = tmp_path / "ds_fields_filtered.parquet"
        gpd.GeoDataFrame(
            {"id": [1, 2]}, geometry=[box(0, 0, 1, 1), box(1, 0, 1.00001, 1)], crs="EPSG:4326"
        ).to_parquet(path)
        field_width.drop_narrow_fields(path, path, min_width=1.5)
        collection = pystac.Collection("ds", "d", extent)
        _add_filtered_fields(collection, path, checksums=False)

        asset = collection.assets["fields_filtered"]
        assert asset.title == "Field polygons the masks were drawn from"
        assert asset.extra_fields[NARROW_FIELDS_DROPPED] == 1
        assert HIDDEN_FIELDS_DROPPED not in asset.extra_fields

    def test_no_items_means_no_mirror(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path, with_masks=False)

        assert result.items_parquet_path is None
        assert result.subcatalog_paths == {}
        coll = json.loads(result.collection_path.read_text())
        assert "items" not in coll["assets"]

    def test_item_assets_on_collection(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)

        coll = json.loads(result.collection_path.read_text())
        ia = coll["item_assets"]
        assert set(ia) >= {
            "instance_mask",
            "semantic_2class_mask",
            "semantic_3class_mask",
            "thumbnail",
        }
        # No imagery selected or held: no imagery slots are advertised.
        assert not {key for key in ia if key.endswith(("_image", "_visual"))}
        assert ia["semantic_3class_mask"]["roles"] == ["labels"]
        assert ia["semantic_3class_mask"]["type"].startswith("image/tiff")
        assert "item-assets" not in " ".join(coll.get("stac_extensions", []))

    def test_item_assets_declare_only_the_selected_modes(self) -> None:
        from ftw_dataset_tools.api.stac import _build_item_assets

        mosaics = _build_item_assets(("mosaics",))
        assert {"q1_image", "q2_image", "q3_image", "q4_image"} <= set(mosaics)
        assert not {k for k in mosaics if k.startswith(("planting", "harvest"))}
        scenes = _build_item_assets(("scenes",))
        assert {"planting_image", "planting_visual", "harvest_image", "harvest_visual"} <= set(
            scenes
        )
        assert "q1_image" not in scenes

    @pytest.mark.parametrize(("background", "label_extent"), [(0, False), (3, False), (0, True)])
    def test_item_assets_carry_the_items_class_lists(self, background, label_extent) -> None:
        # Portolan PTL-CLS-006: the collection's template matches its items.
        from ftw_dataset_tools.api.assets import mask_class_list
        from ftw_dataset_tools.api.stac import _build_item_assets

        defs = _build_item_assets(background_value=background, label_extent=label_extent)
        for name in ("semantic_2class", "semantic_3class", "decode_boundary"):
            assert defs[f"{name}_mask"].properties["classification:classes"] == mask_class_list(
                name, background, label_extent=label_extent
            )
        for name in ("instance", "decode_distance"):
            assert "classification:classes" not in defs[f"{name}_mask"].properties

    def test_item_assets_declare_only_the_built_masks(self) -> None:
        """A presence-only build writes the semantic masks only, so only those are declared."""
        from ftw_dataset_tools.api.stac import _build_item_assets

        masks = {
            k
            for k in _build_item_assets((), ["semantic_2_class", "semantic_3_class"])
            if k.endswith("_mask")
        }
        assert masks == {"semantic_2class_mask", "semantic_3class_mask"}
        every = {k for k in _build_item_assets(()) if k.endswith("_mask")}
        assert every == {
            "instance_mask",
            "semantic_2class_mask",
            "semantic_3class_mask",
            "decode_boundary_mask",
            "decode_distance_mask",
        }

    def test_declared_modes_are_the_configured_ones_plus_any_held(self) -> None:
        from types import SimpleNamespace

        import pystac

        from ftw_dataset_tools.api.stac import _declared_imagery_modes

        def config(enabled: bool, modes: tuple[str, ...]) -> SimpleNamespace:
            select = SimpleNamespace(enabled=enabled, imagery_modes=modes)
            return SimpleNamespace(stages=SimpleNamespace(select_images=select))

        chip = pystac.Item("c", None, None, datetime(2024, 1, 1, tzinfo=UTC), {})
        assert _declared_imagery_modes(config(True, ("mosaics",)), [chip]) == ("mosaics",)
        assert _declared_imagery_modes(config(False, ("mosaics",)), [chip]) == ()
        assert _declared_imagery_modes(None, [chip]) == ()
        held = chip.clone()
        held.add_asset("planting_image", pystac.Asset(href="./p.tif"))
        assert _declared_imagery_modes(config(True, ("mosaics",)), [held]) == (
            "scenes",
            "mosaics",
        )
        assert _declared_imagery_modes(None, [held]) == ("scenes",)
        previewed = chip.clone()  # preview mode: the scene is linked, never clipped
        previewed.add_asset("harvest_visual", pystac.Asset(href="https://x/tci.tif"))
        assert _declared_imagery_modes(None, [previewed]) == ("scenes",)

    def test_refresh_declares_what_the_chips_hold_now(self, tmp_path: Path) -> None:
        """Selection lands after the stac stage; clearing a mode takes its slots away."""
        import json

        import pystac

        from ftw_dataset_tools.api.stac import refresh_item_assets

        result = build_catalog(tmp_path)
        chip_path = next((tmp_path / "chips").glob("*/*/ftw-*_2024.json"))
        chip = pystac.Item.from_file(str(chip_path))
        chip.add_link(pystac.Link(rel="ftw:q1", target="./x_q1_s2.json"))
        chip.save_object(include_self_link=False, dest_href=str(chip_path))

        refresh_item_assets(tmp_path)
        declared = json.loads(result.collection_path.read_text())["item_assets"]
        assert {"q1_image", "q4_image"} <= set(declared)
        assert "planting_image" not in declared
        assert "semantic_2class_mask" in declared  # untouched

        chip.links = [link for link in chip.links if link.rel != "ftw:q1"]
        chip.save_object(include_self_link=False, dest_href=str(chip_path))
        refresh_item_assets(tmp_path)
        declared = json.loads(result.collection_path.read_text())["item_assets"]
        assert not {key for key in declared if key.endswith(("_image", "_visual"))}

    def test_custom_grid_ids_go_under_other(self, tmp_path: Path) -> None:
        result = build_catalog(tmp_path, grid_id="grid_001")

        assert list(result.subcatalog_paths) == ["other"]
        assert (tmp_path / "chips" / "other" / "grid_001_2024" / "grid_001_2024.json").exists()

    def test_portolan_schema_on_every_object(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api.stac import PORTOLAN_SCHEMA_URI

        result = build_catalog(tmp_path)

        docs = [
            result.collection_path,
            *result.subcatalog_paths.values(),
            *(tmp_path / "chips").glob("*/*/*.json"),
        ]
        assert len(docs) >= 3
        for path in docs:
            exts = json.loads(path.read_text()).get("stac_extensions", [])
            assert exts.count(PORTOLAN_SCHEMA_URI) == 1, path


class TestCollectionMetadata:
    def _config(self, **metadata):
        from ftw_dataset_tools.api.config import DatasetConfig

        data = {
            "fields_file": "unused.parquet",
            "stages": {"splits": {"split_type": "block3x3", "random_seed": 7}},
        }
        if metadata:
            data["metadata"] = metadata
        return DatasetConfig.from_dict(data)

    def test_metadata_lands_on_collections(self, tmp_path: Path) -> None:
        import json

        config = self._config(
            title="Austria",
            description="Chips for Austria",
            license="CC-BY-4.0",
            version="2.0.0-alpha.1",
            keywords=["austria"],
            providers=[
                {
                    "name": "Agrarmarkt Austria",
                    "roles": ["producer", "licensor"],
                    "url": "https://x",
                }
            ],
        )
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        assert coll["title"] == "Austria"
        assert coll["description"] == "Chips for Austria"
        assert coll["license"] == "CC-BY-4.0"
        assert coll["keywords"] == ["austria"]
        assert coll["version"] == "2.0.0-alpha.1"
        assert (
            "https://stac-extensions.github.io/version/v1.2.0/schema.json"
            in coll["stac_extensions"]
        )
        assert [p["name"] for p in coll["providers"]] == ["Agrarmarkt Austria"]
        assert coll["providers"][0]["roles"] == ["producer", "licensor"]
        assert all(p["roles"] != ["host"] for p in coll["providers"])
        assert coll["updated"].endswith("Z")

    def test_metadata_without_title_keeps_the_default_title(self, tmp_path: Path) -> None:
        """A metadata block carrying no title must leave the title alone.

        Asserted against a run with no metadata at all rather than against the
        default's current text, so the guard survives a change to what that
        default is. What must not happen is the absent title being written
        through, which would leave the collection untitled.
        """
        import json

        config = self._config(license="CC-BY-4.0")
        licensed_dir = tmp_path / "licensed"
        bare_dir = tmp_path / "bare"
        licensed_dir.mkdir()
        bare_dir.mkdir()
        with_license = build_catalog(licensed_dir, config=config)
        without_metadata = build_catalog(bare_dir)

        titled = json.loads(with_license.collection_path.read_text())
        default = json.loads(without_metadata.collection_path.read_text())

        assert default["title"]
        assert titled["title"] == default["title"]
        assert titled["license"] == "CC-BY-4.0"

    def test_license_link_when_other(self, tmp_path: Path) -> None:
        import json

        config = self._config(license="other", license_url="https://rkg.gov.si/vstop/")
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        assert coll["license"] == "other"
        links = [link for link in coll["links"] if link["rel"] == "license"]
        assert links and links[0]["href"] == "https://rkg.gov.si/vstop/"
        assert links[0]["title"] == (
            "Public data, no use restrictions, cite the source "
            "(Javno dostopni podatki, ni omejitve uporabe, citiranje vira obvezno)"
        )

    def test_license_link_keeps_a_generic_title_for_unnamed_terms(self, tmp_path: Path) -> None:
        import json

        config = self._config(license="other", license_url="https://example.com/terms")
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        links = [link for link in coll["links"] if link["rel"] == "license"]
        assert links[0]["title"] == "License"

    def test_a_rebuild_without_config_names_the_restored_license(self, tmp_path: Path) -> None:
        import json

        config = self._config(license="other", license_url="https://rkg.gov.si/vstop/")
        first = build_catalog(tmp_path, config=config)
        coll = json.loads(first.collection_path.read_text())
        for link in coll["links"]:
            if link["rel"] == "license":
                link["title"] = "License"  # as builds before the names titled it
        first.collection_path.write_text(json.dumps(coll))

        result = build_catalog(tmp_path)

        coll = json.loads(result.collection_path.read_text())
        links = [link for link in coll["links"] if link["rel"] == "license"]
        assert [link["title"] for link in links] == [
            "Public data, no use restrictions, cite the source "
            "(Javno dostopni podatki, ni omejitve uporabe, citiranje vira obvezno)"
        ]

    def test_a_rebuild_without_config_titles_an_spdx_license_with_its_id(
        self, tmp_path: Path
    ) -> None:
        import json

        config = self._config(license="CC-BY-4.0", license_url="https://x.example/terms")
        first = build_catalog(tmp_path, config=config)
        coll = json.loads(first.collection_path.read_text())
        olmoearth = "https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/LICENSE.txt"
        for link in coll["links"]:
            if link["rel"] == "license":
                link["title"] = "License"
        # An OlmoEarth link as builds before ftw:applies_to wrote it
        coll["links"].append({"rel": "license", "href": olmoearth, "title": "OlmoEarth"})
        first.collection_path.write_text(json.dumps(coll))

        result = build_catalog(tmp_path)

        coll = json.loads(result.collection_path.read_text())
        links = [link for link in coll["links"] if link["rel"] == "license"]
        assert [(link["href"], link["title"]) for link in links] == [
            ("https://x.example/terms", "CC-BY-4.0")
        ]

    def test_license_link_names_a_non_commercial_limit(self, tmp_path: Path) -> None:
        import json

        config = self._config(license="other", license_url="https://go.planet.com/nicfi-pla-2024")
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        links = [link for link in coll["links"] if link["rel"] == "license"]
        assert links[0]["title"] == (
            "Non-commercial use only (Planet NICFI Participant License Agreement 2024)"
        )

    def test_boundary_width_on_collection(self) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig
        from ftw_dataset_tools.api.stac import _collection_ftw_properties

        config = DatasetConfig.from_dict(
            {
                "fields_file": "unused.parquet",
                "stages": {"masks": {"resolution": 2.5, "boundary_width_m": 10}},
            }
        )

        props = _collection_ftw_properties(config)

        assert (props["ftw:mask_resolution_m"], props["ftw:mask_boundary_width_m"]) == (2.5, 10)

    def test_ftw_properties_and_provenance_on_collection(self, tmp_path: Path) -> None:
        import json

        config = self._config(license="CC0-1.0")
        provenance = config.provenance_dict()
        result = build_catalog(tmp_path, config=config, provenance=provenance)

        coll = json.loads(result.collection_path.read_text())
        assert coll["ftw:split_type"] == "block3x3"
        assert coll["ftw:split_seed"] == 7
        assert coll["ftw:split_percents"] == [80, 10, 10]
        assert coll["ftw:mask_types"] == ["instance", "semantic_2_class", "semantic_3_class"]
        assert coll["ftw:mask_resolution_m"] == 10.0
        assert "ftw:mask_boundary_width_m" not in coll
        assert coll["ftw:chip_size_km"] == 2.0
        assert "ftw:cloud_cover_chip_threshold" in coll  # select_images enabled by default
        assert coll["ftw:config"]["config"]["metadata"]["license"] == "CC0-1.0"
        assert coll["updated"] == provenance["generated_at"].replace("+00:00", "Z")

    def test_table_columns_on_parquet_assets(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)

        coll = json.loads(result.collection_path.read_text())
        chip_cols = {c["name"]: c["type"] for c in coll["assets"]["chips"]["table:columns"]}
        assert chip_cols["id"] == "varchar"
        assert chip_cols["field_coverage_pct"] == "double"
        assert chip_cols["geometry"] == "geometry"
        assert coll["assets"]["chips"]["table:row_count"] == 1

        assert coll["assets"]["fields"]["table:row_count"] == 1
        assert (
            "https://stac-extensions.github.io/table/v1.2.0/schema.json" in coll["stac_extensions"]
        )

        assert coll["assets"]["items"]["table:row_count"] == 1
        items_cols = {c["name"] for c in coll["assets"]["items"]["table:columns"]}
        assert "id" in items_cols

    def test_no_split_type_omitted_from_ftw_properties(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict({"fields_file": "unused.parquet"})
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        assert "ftw:split_type" not in coll
        assert "ftw:split_seed" not in coll
        assert "ftw:split_percents" not in coll

    def test_predefined_split_has_no_percents(self) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig
        from ftw_dataset_tools.api.stac import _collection_ftw_properties

        config = DatasetConfig.from_dict(
            {"fields_file": "unused.parquet", "stages": {"splits": {"split_type": "predefined"}}}
        )

        props = _collection_ftw_properties(config)

        assert props["ftw:split_type"] == "predefined"
        assert "ftw:split_percents" not in props

    def test_no_split_or_boundary_width_in_config_echo(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict({"fields_file": "unused.parquet"})
        result = build_catalog(tmp_path, config=config, provenance=config.provenance_dict())

        stages = json.loads(result.collection_path.read_text())["ftw:config"]["config"]["stages"]
        assert "splits" not in stages
        assert "boundary_width_m" not in stages["masks"]

    def test_scale_properties_only_for_scaled_datasets(self) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig
        from ftw_dataset_tools.api.stac import _collection_ftw_properties

        full = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert "ftw:scale_percent" not in _collection_ftw_properties(full)

        scaled = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"scale": {"percent": 10}}}
        )
        props = _collection_ftw_properties(scaled)
        assert props["ftw:scale_percent"] == 10
        assert props["ftw:scale_min_blocks_per_square"] == 1
        assert props["ftw:scale_version"] == "ftw-scale-v1"

    def test_scene_settings_only_when_scenes_are_selected(self) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig
        from ftw_dataset_tools.api.stac import _collection_ftw_properties

        def props(modes):
            select = {"enabled": True, "imagery_mode": modes, "nodata_max": 100.0}
            return _collection_ftw_properties(
                DatasetConfig.from_dict(
                    {"fields_file": "f.parquet", "stages": {"select_images": select}}
                )
            )

        mosaics = props("mosaics")
        assert mosaics["ftw:nodata_max"] == 100.0
        assert "ftw:buffer_days" not in mosaics
        assert "ftw:cloud_cover_chip_threshold" not in mosaics
        assert props(["scenes", "mosaics"])["ftw:buffer_days"] == 14

    def test_warns_without_license(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        build_catalog(tmp_path)

        assert any(
            r.levelname == "WARNING" and "not Portolan-publishable" in r.message
            for r in caplog.records
        )

    def test_via_link_from_source_via(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {
                "fields_file": "unused.parquet",
                "source_via": "https://x/collection.json",
                "metadata": {"license": "CC0-1.0"},
            }
        )
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        via = [link for link in coll["links"] if link["rel"] == "via"]
        assert via == [
            {
                "rel": "via",
                "href": "https://x/collection.json",
                "type": "application/json",
                "title": "Field boundary collection the chips were cut from",
            }
        ]

    def test_via_link_takes_the_configured_source_title(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {
                "fields_file": "unused.parquet",
                "source_via": "https://x/collection.json",
                "source_title": "Mapping Africa: crop field boundary labels",
                "metadata": {"license": "CC0-1.0"},
            }
        )
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        titles = [link["title"] for link in coll["links"] if link["rel"] == "via"]
        assert titles == ["Mapping Africa: crop field boundary labels"]

    @pytest.mark.parametrize("enabled", [True, False])
    def test_land_cover_product_and_source_link(self, tmp_path: Path, enabled: bool) -> None:
        import json

        from ftw_dataset_tools.api import land_cover
        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {"fields_file": "unused.parquet", "stages": {"chips": {"land_cover": enabled}}}
        )
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        derived = [link for link in coll["links"] if link["rel"] == "derived_from"]
        if enabled:
            assert coll["ftw:landcover_product"] == "io-lulc-annual-v02"
            assert [link["href"] for link in derived] == [land_cover.COLLECTION_URL]
            assert "CC-BY-4.0" in derived[0]["title"]
        else:
            assert "ftw:landcover_product" not in coll
            assert derived == []


class TestConfiglessRerunPreservesMetadata:
    """create-masks rebuilds the catalog without a config over a pipeline output."""

    def _config(self):
        from ftw_dataset_tools.api.config import DatasetConfig

        return DatasetConfig.from_dict(
            {
                "fields_file": "unused.parquet",
                "source_via": "https://x/collection.json",
                "stages": {"splits": {"split_type": "block3x3", "random_seed": 7}},
                "metadata": {
                    "title": "Austria",
                    "license": "other",
                    "license_url": "https://x/license",
                    "version": "1.0.0",
                    "keywords": ["austria"],
                    "providers": [{"name": "AMA", "roles": ["producer"]}],
                },
            }
        )

    def _pipeline_build(self, tmp_path: Path) -> dict:
        import json

        config = self._config()
        result = build_catalog(
            tmp_path, config=config, provenance=config.provenance_dict(), filtered=True
        )
        return json.loads(result.collection_path.read_text())

    def test_metadata_survives_a_configless_rebuild(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import json

        before = self._pipeline_build(tmp_path)
        caplog.set_level("INFO")
        result = build_catalog(tmp_path)
        after = json.loads(result.collection_path.read_text())

        for key in ("title", "license", "keywords", "providers", "version", "ftw:config"):
            assert after[key] == before[key], key
        assert after["ftw:split_type"] == "block3x3"
        assert (
            "https://stac-extensions.github.io/version/v1.2.0/schema.json"
            in after["stac_extensions"]
        )
        rels = [link["rel"] for link in after["links"]]
        assert rels.count("via") == 1
        assert rels.count("license") == 1
        assert after["assets"]["fields_filtered"]["href"] == "./ds_fields_filtered.parquet"
        assert not any("not Portolan-publishable" in m for m in caplog.messages)

    def test_config_rebuild_does_not_inherit(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api.config import DatasetConfig

        self._pipeline_build(tmp_path)
        config = DatasetConfig.from_dict({"fields_file": "unused.parquet"})
        result = build_catalog(tmp_path, config=config)
        after = json.loads(result.collection_path.read_text())

        assert "keywords" not in after
        assert "ftw:config" not in after
        assert "fields_filtered" not in after["assets"]
        assert not [link for link in after["links"] if link["rel"] == "via"]

    def test_other_dataset_is_not_inherited(self, tmp_path: Path) -> None:
        import json

        self._pipeline_build(tmp_path)
        path = tmp_path / "collection.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "id": "other"}))

        after = json.loads(build_catalog(tmp_path).collection_path.read_text())

        assert "keywords" not in after
        assert "ftw:config" not in after

    def test_unlicensed_rebuild_still_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        build_catalog(tmp_path)
        caplog.clear()
        build_catalog(tmp_path)

        assert any("not Portolan-publishable" in m for m in caplog.messages)

    def test_corrupt_collection_is_rebuilt(self, tmp_path: Path) -> None:
        import json

        (tmp_path / "collection.json").write_text("{not json")

        after = json.loads(build_catalog(tmp_path).collection_path.read_text())

        assert after["id"] == "ds"


class TestChipProperties:
    def test_split_coverage_and_hcat_on_items(self, tmp_path: Path) -> None:
        import json

        import duckdb
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.crop_stats import add_crop_stats

        chips = gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0410"], "field_coverage_pct": [66.67], "split": ["test"]},
            geometry=[box(0, 0, 2, 2)],
            crs="EPSG:4326",
        )
        chips_path = tmp_path / "ds_chips.parquet"
        chips.to_parquet(chips_path)
        fields = gpd.GeoDataFrame(
            {
                "id": [1, 2],
                "hcat:code": [3301010101, 3302000000],
                "hcat:name_en": ["Winter wheat", "Pasture"],
            },
            geometry=[box(0, 0, 2, 1), box(0, 1, 1, 2)],
            crs="EPSG:4326",
        )
        fields_path = tmp_path / "ds_fields.parquet"
        fields.to_parquet(fields_path)
        add_crop_stats(chips_path, fields_path)

        result = build_catalog(tmp_path, chips_path=chips_path, fields_path=fields_path)

        item_path = tmp_path / "chips" / "33UXP" / "ftw-33UXP0410_2024" / "ftw-33UXP0410_2024.json"
        props = json.loads(item_path.read_text())["properties"]
        assert props["ftw:split"] == "test"
        assert props["ftw:field_coverage_pct"] == 66.67
        assert props["ftw:hcat_dominant_code"] == 3301010101
        assert props["ftw:hcat_dominant_name_en"] == "Winter wheat"
        assert props["ftw:hcat_dominant_pct"] == pytest.approx(66.67, abs=0.01)
        assert [e["code"] for e in props["ftw:hcat_top"]] == [3301010101, 3302000000]

        con = duckdb.connect()
        row = con.execute(
            'SELECT "ftw:split", "ftw:hcat_dominant_code", "ftw:hcat_top" '
            f"FROM read_parquet('{result.items_parquet_path}')"
        ).fetchone()
        assert row[:2] == ("test", 3301010101)
        assert [entry["code"] for entry in row[2]] == [3301010101, 3302000000]
        assert row[2][0]["name_en"] == "Winter wheat"
        con.close()

    def test_nan_values_are_not_published(self, tmp_path: Path) -> None:
        """JSON has no NaN; a NaN column value must be omitted like a NULL."""
        import json

        import duckdb
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.geo import ensure_spatial_loaded, write_geoparquet

        chips_path = tmp_path / "ds_chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0410"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(chips_path)
        con = duckdb.connect()
        ensure_spatial_loaded(con)
        con.execute(
            "CREATE TABLE chips AS SELECT * EXCLUDE (field_coverage_pct), "
            "CAST('NaN' AS DOUBLE) AS field_coverage_pct "
            f"FROM read_parquet('{chips_path}')"
        )
        write_geoparquet(chips_path, conn=con, query="SELECT * FROM chips")
        con.close()

        build_catalog(tmp_path, chips_path=chips_path)

        item_path = tmp_path / "chips" / "33UXP" / "ftw-33UXP0410_2024" / "ftw-33UXP0410_2024.json"
        props = json.loads(item_path.read_text())["properties"]
        assert "ftw:field_coverage_pct" not in props

    def test_absent_columns_produce_no_properties(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)

        item_path = next((tmp_path / "chips").glob("*/*/*.json"))
        props = json.loads(item_path.read_text())["properties"]
        assert "ftw:hcat_dominant_code" not in props
        assert "ftw:landcover_year" not in props
        assert "ftw:split" not in props  # the default fixture has no split column

    def _land_cover_chips(self, tmp_path: Path, *, blank: bool = False) -> Path:
        """One chip carrying land cover columns as ``add_land_cover`` writes them."""
        import duckdb
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.geo import ensure_spatial_loaded, write_geoparquet

        chips_path = tmp_path / "ds_chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0410"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(chips_path)
        classes_type = "STRUCT(code BIGINT, name VARCHAR, pct DOUBLE)[]"
        values = {
            "landcover_year": "2023::INTEGER",
            "landcover_year_exact": "false",
            "landcover_dominant_code": "5::BIGINT",
            "landcover_dominant_name": "'Crops'",
            "landcover_dominant_pct": "71.43::DOUBLE",
            "landcover_classes": (
                "[{'code': 5, 'name': 'Crops', 'pct': 71.43}, "
                f"{{'code': 2, 'name': 'Trees', 'pct': 28.57}}]::{classes_type}"
            ),
        }
        if blank:
            types = ["INTEGER", "BOOLEAN", "BIGINT", "VARCHAR", "DOUBLE", classes_type]
            values = {name: f"NULL::{t}" for name, t in zip(values, types, strict=True)}
        selected = ", ".join(f"{expr} AS {name}" for name, expr in values.items())

        con = duckdb.connect()
        ensure_spatial_loaded(con)
        con.execute(f"CREATE TABLE chips AS SELECT *, {selected} FROM read_parquet('{chips_path}')")
        write_geoparquet(chips_path, conn=con, query="SELECT * FROM chips")
        con.close()
        return chips_path

    def test_land_cover_on_items(self, tmp_path: Path) -> None:
        import json

        import duckdb

        result = build_catalog(tmp_path, chips_path=self._land_cover_chips(tmp_path))

        item_path = tmp_path / "chips" / "33UXP" / "ftw-33UXP0410_2024" / "ftw-33UXP0410_2024.json"
        props = json.loads(item_path.read_text())["properties"]
        assert props["ftw:landcover_year"] == 2023
        assert props["ftw:landcover_year_exact"] is False
        assert props["ftw:landcover_dominant_code"] == 5
        assert props["ftw:landcover_dominant_name"] == "Crops"
        assert props["ftw:landcover_dominant_pct"] == pytest.approx(71.43)
        assert [c["code"] for c in props["ftw:landcover_classes"]] == [5, 2]

        con = duckdb.connect()
        row = con.execute(
            'SELECT "ftw:landcover_year_exact", "ftw:landcover_classes" '
            f"FROM read_parquet('{result.items_parquet_path}')"
        ).fetchone()
        con.close()
        assert row[0] is False
        assert row[1][1]["name"] == "Trees"

    def test_blank_land_cover_is_not_published(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path, chips_path=self._land_cover_chips(tmp_path, blank=True))

        item_path = next((tmp_path / "chips").glob("*/*/*.json"))
        props = json.loads(item_path.read_text())["properties"]
        assert not [key for key in props if key.startswith("ftw:landcover_")]


def _write_field_embeddings(path: Path, products: tuple[str, ...]) -> Path:
    import json

    import duckdb

    from ftw_dataset_tools.api import field_embeddings

    meta = json.dumps(field_embeddings.describe(2024, "id", products)).replace("'", "''")
    duckdb.sql(
        f"COPY (SELECT 1 AS id, 4 AS pixels, [0.5]::FLOAT[] AS aef_mean) TO '{path}' "
        f"(FORMAT parquet, KV_METADATA {{'{field_embeddings.METADATA_KEY}': '{meta}'}})"
    )
    return path


class TestFieldEmbeddings:
    def test_asset_and_a_link_per_included_product(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api import field_embeddings

        path = _write_field_embeddings(tmp_path / "ds_field_embeddings.parquet", ("aef",))
        result = build_catalog(tmp_path, field_embeddings_file=path)

        coll = json.loads(result.collection_path.read_text())
        asset = coll["assets"]["field_embeddings"]
        assert asset["href"] == "./ds_field_embeddings.parquet"
        assert asset["table:row_count"] == 1
        assert "joins onto the fields by `id`" in asset["description"]
        assert "Google DeepMind" in asset["description"]
        assert "Ai2" not in asset["description"]
        derived = [link["href"] for link in coll["links"] if link["rel"] == "derived_from"]
        assert derived == [field_embeddings.AEF.url]
        assert asset["ftw:embedding_products"] == ["aef"]
        assert asset["title"] == "Per-field embedding statistics (AlphaEarth Foundations)"
        assert field_embeddings.OLMOEARTH.license not in [link["href"] for link in coll["links"]]

    def test_olmoearth_columns_get_a_license_link(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api import field_embeddings

        path = _write_field_embeddings(
            tmp_path / "ds_field_embeddings.parquet", ("aef", "olmoearth")
        )
        result = build_catalog(tmp_path, field_embeddings_file=path)

        coll = json.loads(result.collection_path.read_text())
        licenses = [link for link in coll["links"] if link["rel"] == "license"]
        assert [link["href"] for link in licenses] == [field_embeddings.OLMOEARTH.license]
        assert "Section 2" in licenses[0]["title"]
        assert licenses[0]["ftw:applies_to"] == "field_embeddings"

    def test_the_asset_license_is_not_the_dataset_license(self, tmp_path: Path) -> None:
        import json

        from ftw_dataset_tools.api import stac
        from ftw_dataset_tools.api.docs import _license_link

        path = _write_field_embeddings(
            tmp_path / "ds_field_embeddings.parquet", ("aef", "olmoearth")
        )
        build_catalog(tmp_path, field_embeddings_file=path)
        result = build_catalog(tmp_path)  # a rebuild without config restores links

        coll = json.loads(result.collection_path.read_text())
        licenses = [link for link in coll["links"] if link["rel"] == "license"]
        assert len(licenses) == 1
        assert not stac._has_license(coll)
        assert "OlmoEarth" not in _license_link({**coll, "license": "other"})

    def test_without_the_file_there_is_no_asset(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)

        assert "field_embeddings" not in json.loads(result.collection_path.read_text())["assets"]

    def test_a_rebuild_without_config_keeps_the_published_asset(self, tmp_path: Path) -> None:
        import json

        path = _write_field_embeddings(
            tmp_path / "ds_field_embeddings.parquet", ("aef", "olmoearth")
        )
        build_catalog(tmp_path, field_embeddings_file=path)
        result = build_catalog(tmp_path)

        coll = json.loads(result.collection_path.read_text())
        assert "field_embeddings" in coll["assets"]
        assert "Section 2" in coll["assets"]["field_embeddings"]["description"]


class TestAdminNames:
    @pytest.mark.parametrize("enabled", [True, False])
    def test_gaul_link(self, tmp_path: Path, enabled: bool) -> None:
        import json

        from ftw_dataset_tools.api import admin_names
        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {"fields_file": "unused.parquet", "stages": {"chips": {"admin_names": enabled}}}
        )
        result = build_catalog(tmp_path, config=config)

        coll = json.loads(result.collection_path.read_text())
        derived = [link for link in coll["links"] if link["rel"] == "derived_from"]
        if enabled:
            assert [link["href"] for link in derived] == [admin_names.GAUL_URL]
            assert "CC-BY-4.0" in derived[0]["title"]
        else:
            assert derived == []

    def test_names_on_items(self, tmp_path: Path) -> None:
        import json

        import duckdb
        import geopandas as gpd
        from shapely.geometry import box

        chips_path = tmp_path / "ds_chips.parquet"
        gpd.GeoDataFrame(
            {
                "id": ["ftw-33UXP0410"],
                "field_coverage_pct": [50.0],
                "admin0_iso3": ["BRA"],
                "admin0_name": ["Brazil"],
                "admin1_name": ["Mato Grosso"],
                "admin2_name": [None],
            },
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(chips_path)

        result = build_catalog(tmp_path, chips_path=chips_path)

        item_path = tmp_path / "chips" / "33UXP" / "ftw-33UXP0410_2024" / "ftw-33UXP0410_2024.json"
        props = json.loads(item_path.read_text())["properties"]
        assert props["ftw:admin0_iso3"] == "BRA"
        assert props["ftw:admin0_name"] == "Brazil"
        assert props["ftw:admin1_name"] == "Mato Grosso"
        assert "ftw:admin2_name" not in props
        row = duckdb.sql(
            f"SELECT \"ftw:admin1_name\" FROM read_parquet('{result.items_parquet_path}')"
        ).fetchone()
        assert row == ("Mato Grosso",)


class TestChipsPathEscaping:
    def test_path_containing_a_single_quote(self, tmp_path: Path) -> None:
        """A quote in the output path must not break out of the SQL string literal."""
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.stac import _extract_chips_info

        odd_dir = tmp_path / "o'brien"
        odd_dir.mkdir()
        chips_path = odd_dir / "ds_chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0410"], "field_coverage_pct": [66.67], "split": ["test"]},
            geometry=[box(0, 0, 2, 2)],
            crs="EPSG:4326",
        ).to_parquet(chips_path)

        chips = _extract_chips_info(chips_path, year=2024)

        assert [chip.grid_id for chip in chips] == ["ftw-33UXP0410"]
        assert chips[0].properties["ftw:split"] == "test"


class TestBackgroundChipProperties:
    def test_background_and_nearest_admin_columns_reach_the_item(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.stac import _extract_chips_info

        chips_path = tmp_path / "bg_chips.parquet"
        gpd.GeoDataFrame(
            {
                "id": ["ftw-32VNH0101", "ftw-32VNH0102"],
                "field_coverage_pct": [0.0, 0.0],
                "background": [True, True],
                "source_dataset": ["dk_2023", "dk_2023"],
                "background_class": ["ocean", "land"],
                "admin_nearest_km": [1.25, None],
            },
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs="EPSG:4326",
        ).to_parquet(chips_path)

        sea, land = _extract_chips_info(chips_path, year=2023)

        assert sea.properties["ftw:background"] is True
        assert sea.properties["ftw:source_dataset"] == "dk_2023"
        assert sea.properties["ftw:background_class"] == "ocean"
        assert sea.properties["ftw:admin_nearest_km"] == 1.25
        assert "ftw:admin_nearest_km" not in land.properties


RENDER_SCHEMA_URI = "https://stac-extensions.github.io/render/v2.0.0/schema.json"
MEDIA_TYPE_COG = "image/tiff; application=geotiff; profile=cloud-optimized"
CHIP_ID = "ftw-33UXP0410_2024"


def _write_season_child(
    chip_dir: Path, chip_id: str, season: str, with_image: bool = False
) -> None:
    """Write a season child item of the kind the imagery stages leave on disk."""
    import json

    scene_id = f"S2B_T33UXP_2024{season[0].upper()}_L2A"
    child = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": f"{chip_id}_{season}_s2",
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "properties": {"ftw:season": season, "datetime": "2024-06-15T10:00:00Z"},
        "links": [
            {
                "rel": "via",
                "href": f"https://earth-search.aws.element84.com/v1/items/{scene_id}",
                "type": "application/json",
            }
        ],
        "assets": {
            "visual": {
                "href": f"https://example.com/{scene_id}/TCI.tif",
                "type": MEDIA_TYPE_COG,
                "roles": ["visual"],
            }
        },
    }
    if with_image:
        child["assets"]["image"] = {
            "href": f"./{chip_id}_{season}_image_s2.tif",
            "type": MEDIA_TYPE_COG,
            "roles": ["data"],
        }
    (chip_dir / f"{chip_id}_{season}_s2.json").write_text(json.dumps(child))


class TestRendersOnCatalog:
    """Render definitions and the visual item-asset declarations."""

    def test_item_carries_renders_once(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)
        item_path = tmp_path / "chips" / "33UXP" / CHIP_ID / f"{CHIP_ID}.json"

        item = json.loads(item_path.read_text())
        renders = item["properties"]["renders"]
        assert set(renders) == {"semantic_2class"}
        assert renders["semantic_2class"]["assets"] == ["semantic_2class_mask"]
        assert "nodata" not in renders["semantic_2class"]
        assert renders["semantic_2class"]["colormap"] == {
            "0": [0, 0, 0, 0],
            "1": [0, 158, 115, 255],
        }
        assert item["stac_extensions"].count(RENDER_SCHEMA_URI) == 1
        assert result.total_items == 1

    def test_item_renders_live_under_properties_per_the_schema(self, tmp_path: Path) -> None:
        """render v2.0.0 requires ``properties.renders`` on a Feature, not a top-level key."""
        import json

        build_catalog(tmp_path)
        item_path = tmp_path / "chips" / "33UXP" / CHIP_ID / f"{CHIP_ID}.json"

        item = json.loads(item_path.read_text())
        assert "renders" in item["properties"]
        assert "renders" not in item

    def test_collection_renders_stay_top_level(self, tmp_path: Path) -> None:
        """The same schema requires a top-level ``renders`` on a Collection."""
        import json

        result = build_catalog(tmp_path)

        assert "renders" in json.loads(result.collection_path.read_text())

    def test_presence_only_background_reaches_the_renders(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path, background_class_value=3)
        item_path = tmp_path / "chips" / "33UXP" / CHIP_ID / f"{CHIP_ID}.json"

        item = json.loads(item_path.read_text())
        assert item["properties"]["renders"]["semantic_2class"]["colormap"]["3"] == [0, 0, 0, 0]
        assert "nodata" not in item["properties"]["renders"]["semantic_2class"]
        coll = json.loads(result.collection_path.read_text())
        assert coll["renders"]["semantic_2class_mask"]["colormap"]["3"] == [0, 0, 0, 0]
        assert "nodata" not in coll["renders"]["semantic_2class_mask"]
        assert coll["renders"]["instance_mask"]["nodata"] == 0

    def test_label_extent_classes_and_renders(self, tmp_path: Path) -> None:
        """With a label extent the 2-class mask lists unknown; the render draws it grey, 0 transparent."""
        import json

        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": {"label_extent": "e.parquet"}}}
        )
        result = build_catalog(tmp_path, config=config, label_extent=True)
        item_path = tmp_path / "chips" / "33UXP" / CHIP_ID / f"{CHIP_ID}.json"

        item = json.loads(item_path.read_text())
        band = item["assets"]["semantic_2class_mask"]["raster:bands"][0]
        assert [(c["value"], c["name"]) for c in band["classification:classes"]] == [
            (0, "background"),
            (1, "field"),
            (3, "unknown"),
        ]
        grey = [153, 153, 153, 255]
        assert item["properties"]["renders"]["semantic_2class"]["colormap"]["0"] == [0, 0, 0, 0]
        assert item["properties"]["renders"]["semantic_2class"]["colormap"]["3"] == grey
        coll = json.loads(result.collection_path.read_text())
        assert coll["ftw:label_extent"] is True
        assert coll["ftw:presence_only"] is False
        assert coll["renders"]["semantic_2class_mask"]["colormap"]["3"] == grey

    def test_collection_renders_keyed_by_asset_name(self, tmp_path: Path) -> None:
        import json

        result = build_catalog(tmp_path)

        coll = json.loads(result.collection_path.read_text())
        assert "semantic_2class_mask" in coll["renders"]
        assert coll["renders"]["instance_mask"]["colormap_name"] == "viridis"
        assert coll["stac_extensions"].count(RENDER_SCHEMA_URI) == 1

    def test_visual_season_item_assets_declared(self) -> None:
        from ftw_dataset_tools.api.stac import _build_item_assets

        ia = {k: v.to_dict() for k, v in _build_item_assets(("scenes",)).items()}
        assert ia["planting_visual"]["roles"] == ["visual"]
        assert ia["harvest_visual"]["type"] == MEDIA_TYPE_COG
        assert ia["planting_image"]["roles"] == ["data"]


def _write_season_image(
    path: Path, bands: tuple[str, ...] = ("red", "green", "blue", "nir")
) -> None:
    """Write a clipped season image the way ``imagery.image_download`` writes one.

    Bands are stored in the requested order, each named by its GDAL description,
    with 0 declared as the reflectance fill and per-band statistics embedded.
    """
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    from ftw_dataset_tools.api.raster_stats import compute_band_stats, embed_band_stats

    data = np.array(
        [
            [[100 * (index + 1), 200 * (index + 1)], [300 * (index + 1), 0]]
            for index in range(len(bands))
        ],
        dtype="uint16",
    )
    with rasterio.open(
        path,
        "w",
        driver="COG",
        width=data.shape[2],
        height=data.shape[1],
        count=len(bands),
        dtype="uint16",
        crs="EPSG:4326",
        transform=from_bounds(0, 0, 1, 1, data.shape[2], data.shape[1]),
        compress="deflate",
        nodata=0,
    ) as dst:
        dst.write(data)
        for index, name in enumerate(bands, start=1):
            dst.set_band_description(index, name)
            embed_band_stats(dst, index, compute_band_stats(data[index - 1], nodata=0))


class TestRenderOrderOnCatalog:
    """The default layer stack survives the full stac stage, not just the unit builder."""

    def _chip_dir(self, tmp_path: Path) -> Path:
        return tmp_path / "chips" / "33UXP" / CHIP_ID

    def _item(self, tmp_path: Path) -> dict:
        import json

        return json.loads((self._chip_dir(tmp_path) / f"{CHIP_ID}.json").read_text())

    def test_local_image_backs_the_stack(self, tmp_path: Path) -> None:
        build_catalog(tmp_path)
        chip_dir = self._chip_dir(tmp_path)
        _write_season_child(chip_dir, CHIP_ID, "planting", with_image=True)
        _write_season_image(chip_dir / f"{CHIP_ID}_planting_image_s2.tif")

        build_catalog(tmp_path)

        item = self._item(tmp_path)
        assert item["properties"]["portolan:render_order"] == ["planting_rgb", "semantic_2class"]
        render = item["properties"]["renders"]["planting_rgb"]
        assert render["assets"] == ["planting_image"]
        assert render["bidx"] == [1, 2, 3]
        assert render["nodata"] == 0
        # The stretch comes from the file's own embedded statistics, clipped to
        # mean +/- 2 sigma; it is never the fixed 0-255 stretch of a scene asset.
        bands = item["assets"]["planting_image"]["raster:bands"]
        assert len(render["rescale"]) == 3
        for (lower, upper), band in zip(render["rescale"], bands[:3], strict=True):
            statistics = band["statistics"]
            assert statistics["minimum"] <= lower < upper <= statistics["maximum"]

    def test_selection_alone_backs_the_stack_with_the_scene_asset(self, tmp_path: Path) -> None:
        build_catalog(tmp_path)
        _write_season_child(self._chip_dir(tmp_path), CHIP_ID, "planting")

        build_catalog(tmp_path)

        item = self._item(tmp_path)
        assert item["properties"]["portolan:render_order"] == ["planting_rgb", "semantic_2class"]
        render = item["properties"]["renders"]["planting_rgb"]
        assert render["assets"] == ["planting_visual"]
        assert render["rescale"] == [[0, 255], [0, 255], [0, 255]]
        assert item["assets"]["planting_visual"]["href"].startswith("https://")

    def test_harvest_only_falls_back_to_harvest(self, tmp_path: Path) -> None:
        build_catalog(tmp_path)
        _write_season_child(self._chip_dir(tmp_path), CHIP_ID, "harvest")

        build_catalog(tmp_path)

        assert self._item(tmp_path)["properties"]["portolan:render_order"] == [
            "harvest_rgb",
            "semantic_2class",
        ]

    def test_chip_without_imagery_carries_no_stack(self, tmp_path: Path) -> None:
        build_catalog(tmp_path)

        properties = self._item(tmp_path)["properties"]
        assert "portolan:render_order" not in properties
        assert "planting_rgb" not in properties["renders"]

    def test_the_overlay_colour_reaches_the_published_mask(self, tmp_path: Path) -> None:
        build_catalog(tmp_path)
        _write_season_child(self._chip_dir(tmp_path), CHIP_ID, "planting")

        build_catalog(tmp_path)

        item = self._item(tmp_path)
        overlay_key = item["properties"]["portolan:render_order"][1]
        overlay = item["properties"]["renders"][overlay_key]
        assert "nodata" not in overlay
        assert overlay["colormap"]["0"] == [0, 0, 0, 0]
        classes = item["assets"][overlay["assets"][0]]["raster:bands"][0]["classification:classes"]
        by_name = {entry["name"]: entry for entry in classes}
        assert by_name["field"]["color_hint"] == "009E73"
        assert "color_hint" not in by_name["background"]


class TestImageryReattachedOnStacRerun:
    """A STAC rerun must not drop imagery that earlier stages attached."""

    def test_links_and_assets_come_back(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / CHIP_ID
        item_path = chip_dir / f"{CHIP_ID}.json"
        assert "planting_visual" not in json.loads(item_path.read_text())["assets"]

        _write_season_child(chip_dir, CHIP_ID, "planting", with_image=True)
        _write_season_child(chip_dir, CHIP_ID, "harvest")
        _write_mask(chip_dir / f"{CHIP_ID}_planting_image_s2.tif", [[1, 2], [3, 4]], dtype="uint16")

        build_catalog(tmp_path)

        item = json.loads(item_path.read_text())
        rels = {link["rel"]: link["href"] for link in item["links"]}
        assert rels["ftw:planting"] == f"./{CHIP_ID}_planting_s2.json"
        assert rels["ftw:harvest"] == f"./{CHIP_ID}_harvest_s2.json"

        assets = item["assets"]
        assert assets["planting_visual"]["href"].startswith("https://")
        assert assets["planting_visual"]["roles"] == ["visual"]
        assert assets["harvest_visual"]["href"].startswith("https://")
        assert assets["planting_visual"]["ftw:scene"] == "S2B_T33UXP_2024P_L2A"
        assert assets["planting_image"]["href"] == f"./{CHIP_ID}_planting_image_s2.tif"
        assert assets["planting_image"]["roles"] == ["data"]
        assert assets["planting_image"]["file:size"] > 0
        assert assets["planting_image"]["raster:bands"][0]["data_type"] == "uint16"
        assert "harvest_image" not in assets

    def test_overlay_thumbnail_comes_back(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / CHIP_ID
        _write_season_child(chip_dir, CHIP_ID, "planting")
        (chip_dir / f"{CHIP_ID}_overlay.webp").write_bytes(b"RIFF")

        build_catalog(tmp_path)

        thumbnail = json.loads((chip_dir / f"{CHIP_ID}.json").read_text())["assets"]["thumbnail"]
        assert thumbnail["href"] == f"./{CHIP_ID}_overlay.webp"
        assert thumbnail["roles"] == ["thumbnail"]
        assert thumbnail["type"] == "image/webp"
        assert thumbnail["file:size"] == 4

    def test_plain_season_thumbnail_is_the_fallback(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / CHIP_ID
        _write_season_child(chip_dir, CHIP_ID, "planting")
        (chip_dir / f"{CHIP_ID}_planting_image_s2.webp").write_bytes(b"RIFF")

        build_catalog(tmp_path)

        item = json.loads((chip_dir / f"{CHIP_ID}.json").read_text())
        assert item["assets"]["thumbnail"]["href"] == f"./{CHIP_ID}_planting_image_s2.webp"

    def test_no_thumbnail_file_means_no_thumbnail_asset(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / CHIP_ID
        _write_season_child(chip_dir, CHIP_ID, "planting")

        build_catalog(tmp_path)

        item = json.loads((chip_dir / f"{CHIP_ID}.json").read_text())
        assert "thumbnail" not in item["assets"]

    def test_checksums_reach_the_reattached_assets(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / CHIP_ID
        _write_season_child(chip_dir, CHIP_ID, "planting", with_image=True)
        _write_mask(chip_dir / f"{CHIP_ID}_planting_image_s2.tif", [[1, 2], [3, 4]], dtype="uint16")
        (chip_dir / f"{CHIP_ID}_overlay.webp").write_bytes(b"RIFF")

        build_catalog(tmp_path, checksums=True)

        assets = json.loads((chip_dir / f"{CHIP_ID}.json").read_text())["assets"]
        assert assets["planting_image"]["file:checksum"].startswith("1220")
        assert assets["thumbnail"]["file:checksum"].startswith("1220")

    def test_rerun_does_not_duplicate_links(self, tmp_path: Path) -> None:
        import json

        build_catalog(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / CHIP_ID
        _write_season_child(chip_dir, CHIP_ID, "planting")

        build_catalog(tmp_path)
        build_catalog(tmp_path)

        item = json.loads((chip_dir / f"{CHIP_ID}.json").read_text())
        rels = [link["rel"] for link in item["links"]]
        assert rels.count("ftw:planting") == 1


@pytest.mark.parametrize(
    ("suffixes", "expected"),
    [
        (("_planting_image_s2.webp",), "_planting_image_s2.webp"),
        (("_overlay.webp", "_planting_image_s2.webp"), "_overlay.webp"),
    ],
)
def test_thumbnail_prefers_the_overlay(tmp_path, suffixes, expected):
    import pystac

    from ftw_dataset_tools.api.imagery.chip_preview import refresh_chip_preview
    from ftw_dataset_tools.api.stac import _build_item_assets

    item = pystac.Item("chip_a", None, None, datetime(2024, 1, 1, tzinfo=UTC), {})
    for suffix in suffixes:
        (tmp_path / f"chip_a{suffix}").write_bytes(b"preview")

    refresh_chip_preview(item, tmp_path)

    asset = item.assets["thumbnail"]
    assert asset.href == f"./chip_a{expected}"
    assert asset.media_type == "image/webp"
    definition = _build_item_assets()["thumbnail"].to_dict()
    assert definition["type"] == "image/webp"
    assert definition["roles"] == ["thumbnail"]
    assert definition["title"] == "Chip preview"


def _write_fields(path: Path, datetimes: list | None) -> Path:
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box

    data: dict = {"id": [1, 2, 3]}
    if datetimes is not None:
        data["determination_datetime"] = pd.Series(
            pd.to_datetime(datetimes), dtype="datetime64[ns]"
        )
    gpd.GeoDataFrame(data, geometry=[box(0, 0, 1, 1)] * 3, crs="EPSG:4326").to_parquet(path)
    return path


class TestResolveYear:
    def test_explicit_year_wins(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import resolve_year

        path = _write_fields(tmp_path / "f.parquet", ["2021-06-01"] * 3)
        assert resolve_year(path, 2024) == 2024

    def test_derives_most_common_year(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import resolve_year

        path = _write_fields(tmp_path / "f.parquet", ["2021-06-01", "2022-06-01", "2022-07-01"])
        assert resolve_year(path) == 2022

    def test_none_without_datetime_column(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import resolve_year

        assert resolve_year(_write_fields(tmp_path / "f.parquet", None)) is None

    def test_all_null_column_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import TemporalExtentError, resolve_year

        path = _write_fields(tmp_path / "f.parquet", [None, None, None])
        with pytest.raises(TemporalExtentError, match="no usable values") as exc:
            resolve_year(path)
        assert exc.value.path == path

    def test_all_null_column_with_year_uses_year_for_extent(self, tmp_path: Path) -> None:
        fields = _write_fields(tmp_path / "ds_fields.parquet", [None, None, None])
        result = build_catalog(tmp_path, fields_path=fields)
        start, end = result.temporal_extent
        assert (start.year, end.year) == (2024, 2024)
