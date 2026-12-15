"""Tests for STAC asset decoration helpers."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pystac
import pytest
import rasterio
from rasterio.errors import RasterioError
from rasterio.transform import from_bounds


def _write_cog(
    path: Path,
    data: np.ndarray,
    nodata: int | float | None = None,
    crs: str = "EPSG:4326",
    transform: rasterio.Affine | None = None,
) -> None:
    from ftw_dataset_tools.api.raster_stats import compute_band_stats, embed_band_stats

    profile = {
        "driver": "COG",
        "width": data.shape[1],
        "height": data.shape[0],
        "count": 1,
        "dtype": data.dtype,
        "crs": crs,
        "transform": transform or from_bounds(10, 50, 10.02, 50.02, data.shape[1], data.shape[0]),
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        embed_band_stats(dst, 1, compute_band_stats(data, nodata=nodata))


def _item_with_asset(href_path: Path, roles: list[str]) -> tuple[pystac.Item, pystac.Asset]:
    item = pystac.Item(
        id="x",
        geometry={"type": "Point", "coordinates": [10, 50]},
        bbox=[10, 50, 10, 50],
        datetime=None,
        properties={
            "start_datetime": "2024-01-01T00:00:00Z",
            "end_datetime": "2024-12-31T00:00:00Z",
        },
    )
    asset = pystac.Asset(href=f"./{href_path.name}", media_type="image/tiff", roles=roles)
    item.add_asset("a", asset)
    return item, asset


class TestMultihash:
    def test_sha256_multihash_prefix(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import multihash_sha256

        p = tmp_path / "f.bin"
        p.write_bytes(b"hello")
        expected = "1220" + hashlib.sha256(b"hello").hexdigest()

        assert multihash_sha256(p) == expected


class TestAddFileInfo:
    def test_size_only_by_default(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_file_info

        p = tmp_path / "f.bin"
        p.write_bytes(b"abc")
        item, asset = _item_with_asset(p, ["data"])

        add_file_info(asset, p)

        assert asset.extra_fields["file:size"] == 3
        assert "file:checksum" not in asset.extra_fields
        assert "https://stac-extensions.github.io/file/v2.1.0/schema.json" in item.stac_extensions

    def test_checksum_when_requested(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_file_info, multihash_sha256

        p = tmp_path / "f.bin"
        p.write_bytes(b"abc")
        _, asset = _item_with_asset(p, ["data"])

        add_file_info(asset, p, checksum=True)

        assert asset.extra_fields["file:checksum"] == multihash_sha256(p)


class TestAddRasterBands:
    def test_band_fields_from_file(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_raster_bands

        p = tmp_path / "r.tif"
        _write_cog(p, np.array([[0, 1], [2, 0]], dtype=np.uint8))
        item, asset = _item_with_asset(p, ["labels"])

        add_raster_bands(asset, p)

        bands = asset.extra_fields["raster:bands"]
        assert len(bands) == 1
        assert bands[0]["data_type"] == "uint8"
        assert "nodata" not in bands[0]
        # 0.01 degrees at EPSG:4326, converted to metres per the raster extension's
        # spatial_resolution contract (matching masks._grid_raster_geometry's factor).
        assert abs(bands[0]["spatial_resolution"] - 1110.0) < 1e-6
        assert bands[0]["statistics"]["minimum"] == 0
        assert bands[0]["statistics"]["maximum"] == 2
        assert "https://stac-extensions.github.io/raster/v1.1.0/schema.json" in item.stac_extensions

    def test_spatial_resolution_projected_crs_stays_in_metres(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_raster_bands

        p = tmp_path / "utm.tif"
        _write_cog(
            p,
            np.array([[0, 1], [2, 0]], dtype=np.uint8),
            crs="EPSG:32633",
            transform=from_bounds(500000, 5000000, 500020, 5000020, 2, 2),
        )
        _, asset = _item_with_asset(p, ["data"])

        add_raster_bands(asset, p)

        band = asset.extra_fields["raster:bands"][0]
        assert band["spatial_resolution"] == 10.0

    def test_nodata_and_valid_percent(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_raster_bands

        p = tmp_path / "n.tif"
        _write_cog(p, np.array([[9, 1], [2, 9]], dtype=np.uint8), nodata=9)
        _, asset = _item_with_asset(p, ["data"])

        add_raster_bands(asset, p)

        band = asset.extra_fields["raster:bands"][0]
        assert band["nodata"] == 9
        assert band["statistics"]["valid_percent"] == 50.0

    def test_nan_nodata_serializes_as_string(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_raster_bands

        p = tmp_path / "nan.tif"
        _write_cog(
            p,
            np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float32),
            nodata=float("nan"),
        )
        _, asset = _item_with_asset(p, ["data"])

        add_raster_bands(asset, p)

        band = asset.extra_fields["raster:bands"][0]
        assert band["nodata"] == "nan"


class TestUnreadableRaster:
    """An unreadable raster is a corrupt output: loud, but without a traceback."""

    def test_truncated_file_raises_mask_read_error_naming_the_file(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import MaskReadError, add_raster_bands

        p = tmp_path / "truncated.tif"
        _write_cog(p, np.array([[0, 1], [1, 0]], dtype=np.uint8))
        # Simulate a run killed mid-write or a full disk: keep the TIFF magic but
        # drop everything the IFD points at.
        with p.open("r+b") as handle:
            handle.truncate(16)
        _, asset = _item_with_asset(p, ["labels"])

        with pytest.raises(MaskReadError) as excinfo:
            add_raster_bands(asset, p)

        assert "truncated.tif" in str(excinfo.value)
        assert excinfo.value.path == p
        assert not isinstance(excinfo.value, RasterioError)
        assert "raster:bands" not in asset.extra_fields

    def test_garbage_file_raises_mask_read_error(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import MaskReadError, add_raster_bands

        p = tmp_path / "garbage.tif"
        p.write_bytes(b"this is not a GeoTIFF")
        _, asset = _item_with_asset(p, ["labels"])

        with pytest.raises(MaskReadError, match=re.escape("garbage.tif")):
            add_raster_bands(asset, p)


class TestAddMaskClassification:
    def test_semantic_3class_classes(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m.tif"
        _write_cog(p, np.array([[0, 1], [2, 0]], dtype=np.uint8))
        item, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "semantic_3class")

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (1, "field"),
            (2, "boundary"),
        ]
        assert (
            "https://stac-extensions.github.io/classification/v2.0.0/schema.json"
            in item.stac_extensions
        )

    @pytest.mark.parametrize(
        ("kind", "background", "label_extent", "titles"),
        [
            ("semantic_2class", 0, False, ["Background", "Field"]),
            ("semantic_2class", 3, False, ["Field boundary line", "Field", "Unknown"]),
            ("semantic_2class", 0, True, ["Background", "Field", "Unknown"]),
            ("semantic_3class", 3, False, ["Field", "Field boundary", "Unknown"]),
            ("semantic_3class", 0, True, ["Background", "Field", "Field boundary", "Unknown"]),
            ("decode_boundary", 0, False, ["Background", "Field boundary"]),
        ],
    )
    def test_classes_have_titles_and_sit_on_the_asset(
        self, tmp_path: Path, kind: str, background: int, label_extent: bool, titles: list
    ) -> None:
        # Portolan v0.3: each class has a title (PTL-CLS-002), and a single-band
        # asset carries the list itself (PTL-CLS-005); the band copy stays for old readers.
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m.tif"
        _write_cog(p, np.array([[0, 1], [3, 0]], dtype=np.uint8))
        item, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, kind, background_value=background, label_extent=label_extent)

        on_asset = asset.extra_fields["classification:classes"]
        assert on_asset == asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert sorted(c["title"] for c in on_asset) == sorted(titles)
        reread = pystac.Item.from_dict(item.to_dict())
        assert (
            reread.assets[next(iter(reread.assets))].extra_fields["classification:classes"]
            == on_asset
        )

    @pytest.mark.parametrize("kind", ["instance", "decode_distance"])
    def test_masks_without_classes_get_no_list(self, tmp_path: Path, kind: str) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m.tif"
        _write_cog(p, np.array([[0, 1], [3, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)
        add_mask_classification(asset, kind)
        assert "classification:classes" not in asset.extra_fields

    def test_presence_only_background_value(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m.tif"
        _write_cog(p, np.array([[3, 1], [1, 3]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "semantic_2class", background_value=3)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (3, "unknown"),
            (1, "field"),
        ]
        assert "presence-only" in classes[1]["description"]
        # Presence-only renders hide 3, so unknown keeps no colour there.
        assert "color_hint" not in classes[1]
        assert "boundary line" in classes[0]["description"]

    def test_presence_only_3class_has_no_zero_class(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m3.tif"
        _write_cog(p, np.array([[3, 1], [2, 3]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "semantic_3class", background_value=3)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (3, "unknown"),
            (1, "field"),
            (2, "boundary"),
        ]

    def test_label_extent_2class_has_background_and_unknown(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m.tif"
        _write_cog(p, np.array([[0, 1], [3, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "semantic_2class", label_extent=True)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (1, "field"),
            (3, "unknown"),
        ]
        assert "inside the label extent" in classes[0]["description"]
        assert "boundary line" in classes[0]["description"]
        assert "outside the label extent" in classes[2]["description"]
        # Background is hidden by the render; the unknown area is drawn, so it is coloured.
        assert "color_hint" not in classes[0]
        assert classes[2]["color_hint"] == "999999"

    def test_label_extent_3class_has_all_four_classes(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "m3.tif"
        _write_cog(p, np.array([[0, 1], [2, 3]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "semantic_3class", label_extent=True)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (1, "field"),
            (2, "boundary"),
            (3, "unknown"),
        ]

    def test_label_extent_adds_unknown_to_decode_boundary(self, tmp_path: Path) -> None:
        """The DECODE boundary marks unknown with 3, like the semantic masks."""
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "d.tif"
        _write_cog(p, np.array([[0, 1], [1, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "decode_boundary", label_extent=True)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (1, "boundary"),
            (3, "unknown"),
        ]

    def test_presence_only_decode_boundary_keeps_background(self, tmp_path: Path) -> None:
        """0 stays named background in the DECODE boundary; unknown 3 is added."""
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "d.tif"
        _write_cog(p, np.array([[0, 1], [1, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "decode_boundary", background_value=3)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (1, "boundary"),
            (3, "unknown"),
        ]

    @pytest.mark.parametrize("kind", ["instance", "decode_distance"])
    def test_unknown_value_is_described_where_there_is_one(self, tmp_path: Path, kind: str) -> None:
        """Instance and distance masks name their unknown value only when the dataset has one."""
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "x.tif"
        _write_cog(p, np.array([[0, 5], [7, 0]], dtype=np.uint32))
        descriptions = []
        for kwargs in ({}, {"label_extent": True}, {"background_value": 3}):
            _, asset = _item_with_asset(p, ["labels"])
            add_raster_bands(asset, p)
            add_mask_classification(asset, kind, **kwargs)
            descriptions.append(asset.extra_fields["raster:bands"][0]["description"])

        assert "nknown" not in descriptions[0]
        assert descriptions[1] == descriptions[2]
        assert "nknown" in descriptions[1]
        assert ("4294967295" in descriptions[1]) == (kind == "instance")

    def test_instance_gets_description_not_classes(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "i.tif"
        _write_cog(p, np.array([[0, 5], [7, 0]], dtype=np.uint32))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "instance")

        band = asset.extra_fields["raster:bands"][0]
        assert "classification:classes" not in band
        assert "instance" in band["description"].lower()


class TestDecodeMaskClassification:
    def test_decode_boundary_classes_follow_presence_only_background_value(
        self, tmp_path: Path
    ) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "b.tif"
        _write_cog(p, np.array([[0, 1], [1, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "decode_boundary", background_value=3)

        classes = asset.extra_fields["raster:bands"][0]["classification:classes"]
        assert [(c["value"], c["name"]) for c in classes] == [
            (0, "background"),
            (1, "boundary"),
            (3, "unknown"),
        ]

    def test_decode_distance_gets_description_not_classes(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "d.tif"
        _write_cog(p, np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        add_mask_classification(asset, "decode_distance")

        band = asset.extra_fields["raster:bands"][0]
        assert "classification:classes" not in band
        assert "decode_distance_max_px" in band["description"]
        assert band["data_type"] == "float32"

    def test_unknown_kind_raises(self, tmp_path: Path) -> None:
        import pytest

        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / "u.tif"
        _write_cog(p, np.array([[0, 1], [1, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)

        with pytest.raises(ValueError, match="Unknown mask kind"):
            add_mask_classification(asset, "bogus")


class TestClassColorHints:
    """Colour hints are the primary rendering mechanism for the categorical masks."""

    def _classes(self, tmp_path: Path, kind: str, data: np.ndarray) -> list[dict]:
        from ftw_dataset_tools.api.assets import add_mask_classification, add_raster_bands

        p = tmp_path / f"{kind}.tif"
        _write_cog(p, data)
        _, asset = _item_with_asset(p, ["labels"])
        add_raster_bands(asset, p)
        add_mask_classification(asset, kind)
        return asset.extra_fields["raster:bands"][0]["classification:classes"]

    def test_semantic_3class_colour_hints(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import LABEL_COLORS

        classes = self._classes(tmp_path, "semantic_3class", np.array([[0, 1], [2, 0]], np.uint8))
        hints = {c["name"]: c.get("color_hint") for c in classes}

        assert hints == {
            "background": None,
            "field": LABEL_COLORS["field"],
            "boundary": LABEL_COLORS["boundary"],
        }
        assert "color_hint" not in classes[0]

    def test_semantic_2class_colour_hints(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import LABEL_COLORS

        classes = self._classes(tmp_path, "semantic_2class", np.array([[0, 1], [1, 0]], np.uint8))

        assert [c.get("color_hint") for c in classes] == [None, LABEL_COLORS["field"]]

    def test_decode_boundary_colour_hint(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import LABEL_COLORS

        classes = self._classes(tmp_path, "decode_boundary", np.array([[0, 1], [1, 0]], np.uint8))

        assert [c.get("color_hint") for c in classes] == [None, LABEL_COLORS["boundary"]]

    def test_names_and_descriptions_are_unchanged(self, tmp_path: Path) -> None:
        classes = self._classes(tmp_path, "semantic_3class", np.array([[0, 1], [2, 0]], np.uint8))

        assert [(c["value"], c["name"], c["description"]) for c in classes] == [
            (0, "background", "Not a field"),
            (1, "field", "Field polygon interior"),
            (2, "boundary", "Field boundary line"),
        ]


class TestMaskKindRegistry:
    """Drift guard: every STAC mask asset kind must be classifiable or described."""

    def test_every_stac_mask_asset_kind_is_handled(self) -> None:
        from ftw_dataset_tools.api.assets import MASK_CLASSES, MASK_DESCRIPTIONS
        from ftw_dataset_tools.api.stac import _MASK_TYPE_BY_ASSET_NAME

        assert set(_MASK_TYPE_BY_ASSET_NAME) == set(MASK_CLASSES) | set(MASK_DESCRIPTIONS)
        assert not set(MASK_CLASSES) & set(MASK_DESCRIPTIONS)


class TestAddTableColumns:
    def _parquet(self, tmp_path: Path) -> Path:
        import geopandas as gpd
        from shapely.geometry import box

        gdf = gpd.GeoDataFrame(
            {"id": [1, 2], "crop:code": ["105", "106"], "area": [1.5, 2.5]},
            geometry=[box(0, 0, 1, 1), box(1, 1, 2, 2)],
            crs="EPSG:4326",
        )
        path = tmp_path / "fields.parquet"
        gdf.to_parquet(path)
        return path

    def test_columns_and_row_count(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_table_columns

        path = self._parquet(tmp_path)
        item, asset = _item_with_asset(path, ["data"])

        add_table_columns(asset, path, geometry_column="geometry")

        columns = {c["name"]: c["type"] for c in asset.extra_fields["table:columns"]}
        assert columns["id"] == "bigint"
        assert columns["crop:code"] == "varchar"
        assert columns["area"] == "double"
        assert columns["geometry"] == "geometry"
        assert asset.extra_fields["table:row_count"] == 2
        assert "https://stac-extensions.github.io/table/v1.2.0/schema.json" in item.stac_extensions

    def test_crop_name_columns_are_described(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.assets import CROP_NAME_NOTES, add_table_columns

        path = tmp_path / "named.parquet"
        gpd.GeoDataFrame(
            {"crop:code": ["10"], "crop:name": ["Weizen"], "crop:name_en": ["wheat"]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(path)
        _, asset = _item_with_asset(path, ["data"])

        add_table_columns(asset, path)

        notes = {c["name"]: c.get("description") for c in asset.extra_fields["table:columns"]}
        assert notes["crop:name"] == CROP_NAME_NOTES["crop:name"]
        assert notes["crop:name_en"] == CROP_NAME_NOTES["crop:name_en"]
        assert notes["crop:code"] is None

    def test_geometry_column_detected_when_not_given(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_table_columns

        path = self._parquet(tmp_path)
        _, asset = _item_with_asset(path, ["data"])

        add_table_columns(asset, path)

        columns = {c["name"]: c["type"] for c in asset.extra_fields["table:columns"]}
        assert columns["geometry"] == "geometry"

    def test_zero_row_parquet(self, tmp_path: Path) -> None:
        import geopandas as gpd

        from ftw_dataset_tools.api.assets import add_table_columns

        gdf = gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:4326")
        path = tmp_path / "empty.parquet"
        gdf.to_parquet(path)
        _, asset = _item_with_asset(path, ["data"])

        add_table_columns(asset, path, geometry_column="geometry")

        columns = {c["name"] for c in asset.extra_fields["table:columns"]}
        assert "id" in columns
        assert asset.extra_fields["table:row_count"] == 0


class TestAddRasterBandsOpensOnce:
    def test_single_open(self, tmp_path: Path, monkeypatch) -> None:
        import rasterio

        from ftw_dataset_tools.api import assets

        p = tmp_path / "r.tif"
        _write_cog(p, np.array([[0, 1], [2, 0]], dtype=np.uint8))
        _, asset = _item_with_asset(p, ["labels"])

        opens = []
        real_open = rasterio.open

        def counting_open(*args, **kwargs):
            opens.append(args[0])
            return real_open(*args, **kwargs)

        monkeypatch.setattr(assets.rasterio, "open", counting_open)

        assets.add_raster_bands(asset, p)

        assert len(opens) == 1
        assert asset.extra_fields["raster:bands"][0]["statistics"]["maximum"] == 2


class TestTableColumnTypes:
    """Nested DuckDB types are truncated and paths are escaped, not interpolated raw."""

    def _nested_parquet(self, path: Path) -> None:
        import duckdb

        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "COPY (SELECT 1 AS id, {'href': 'a.tif', 'type': 'image/tiff'} AS asset) "
                f"TO '{path!s}' (FORMAT PARQUET)"
            )
        finally:
            con.close()

    def test_nested_type_truncated_to_top_level_name(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.assets import add_table_columns

        path = tmp_path / "nested.parquet"
        self._nested_parquet(path)
        _, asset = _item_with_asset(path, ["data"])

        add_table_columns(asset, path)

        columns = {c["name"]: c["type"] for c in asset.extra_fields["table:columns"]}
        assert columns["asset"] == "struct"
        assert all("(" not in c["type"] for c in asset.extra_fields["table:columns"])

    def test_path_with_single_quote(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.assets import add_table_columns

        quoted_dir = tmp_path / "o'brien"
        quoted_dir.mkdir()
        path = quoted_dir / "fields.parquet"
        gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(path)
        _, asset = _item_with_asset(path, ["data"])

        add_table_columns(asset, path, geometry_column="geometry")

        columns = {c["name"] for c in asset.extra_fields["table:columns"]}
        assert columns == {"id", "geometry"}
        assert asset.extra_fields["table:row_count"] == 1
