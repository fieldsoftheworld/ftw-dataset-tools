"""Tests for the Koppen-Geiger climate zone of a chips table."""

from __future__ import annotations

import hashlib
import zipfile
from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from ftw_dataset_tools.api import chips_climate
from ftw_dataset_tools.api.chips_climate import CLASSES, ClimateError
from ftw_dataset_tools.api.chips_climate import chips_climate as run

if TYPE_CHECKING:
    from pathlib import Path

RES = 1 / 120  # 0.00833 degrees
WEST, NORTH = 10.0, 50.0


def pixel_box(row0: int, row1: int, col0: int, col1: int, inset: float = 0.1) -> object:
    """A footprint inside the pixels row0..row1, col0..col1 (inclusive), from their edges."""
    return box(
        WEST + (col0 + inset) * RES,
        NORTH - (row1 + 1 - inset) * RES,
        WEST + (col1 + 1 - inset) * RES,
        NORTH - (row0 + inset) * RES,
    )


def write_raster(path: Path, grid: np.ndarray) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(WEST, NORTH, RES, RES),
        nodata=0,
    ) as dst:
        dst.write(grid.astype("uint8"), 1)
    return path


def write_chips(
    path: Path, footprints: dict[str, object], datasets: list[str] | None = None
) -> Path:
    """A chips table with one row per id (or per (id, dataset))."""
    rows = [(i, d) for i in footprints for d in (datasets or ["at_2021"])]
    gdf = gpd.GeoDataFrame(
        {"id": [r[0] for r in rows], "dataset": [r[1] for r in rows]},
        geometry=[footprints[r[0]] for r in rows],
        crs="EPSG:4326",
    )
    gdf.to_parquet(path)
    return path


@pytest.fixture
def grid() -> np.ndarray:
    """20x20 pixels: land 15 (Cfb) with 26 (Dfb) in the east, sea (0) in the south-west."""
    g = np.full((20, 20), 15, dtype="uint8")
    g[:, 12:] = 26
    g[12:, :6] = 0
    g[0, 0] = 14
    return g


def read(path: Path) -> dict[str, tuple]:
    rows = duckdb.sql(
        f"SELECT id, climate_zone, climate_zone_code, climate_zone_name FROM '{path}'"
    ).fetchall()
    return {r[0]: r[1:] for r in rows}


class TestClassify:
    def test_majority_of_touched_land_pixels(self, tmp_path: Path, grid: np.ndarray) -> None:
        # 3x3 pixels at rows 3-5, cols 10-12: 6 pixels of 15, 3 of 26
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 5, 10, 12)})
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", grid))

        assert read(out) == {"a": ("Cfb", 15, CLASSES[15][1])}
        assert result.chips_with_zone == 1
        assert result.chips_from_coast == 0

    def test_a_chip_smaller_than_a_pixel_takes_its_pixel(
        self, tmp_path: Path, grid: np.ndarray
    ) -> None:
        small = box(WEST + 13.2 * RES, NORTH - 5.8 * RES, WEST + 13.6 * RES, NORTH - 5.2 * RES)
        chips = write_chips(tmp_path / "c.parquet", {"a": small})
        out = tmp_path / "o.parquet"

        run(chips, out, raster=write_raster(tmp_path / "r.tif", grid))

        assert read(out)["a"][:2] == ("Dfb", 26)

    def test_tie_goes_to_the_class_nearest_the_centre(self, tmp_path: Path) -> None:
        g = np.full((10, 10), 15, dtype="uint8")
        g[:, 5:] = (
            26  # a chip over cols 4-5 holds 2 + 2 pixels; its centre, shifted east, is nearer col 5
        )
        # footprint slightly shifted east: its centre is nearer col 5 than col 4
        shifted = box(
            WEST + 4.6 * RES,
            NORTH - 6 * RES + 0.05 * RES,
            WEST + 6 * RES - 0.05 * RES,
            NORTH - 4 * RES,
        )
        chips = write_chips(tmp_path / "c.parquet", {"a": shifted})
        out = tmp_path / "o.parquet"

        run(chips, out, raster=write_raster(tmp_path / "r.tif", g))

        assert read(out)["a"][0] == "Dfb"

    def test_sea_pixels_do_not_outvote_land(self, tmp_path: Path, grid: np.ndarray) -> None:
        # rows 12-14, cols 4-6: 6 sea pixels (cols 4-5) and 3 land (col 6)
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(12, 14, 4, 6)})
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", grid))

        assert read(out)["a"][:2] == ("Cfb", 15)
        assert result.chips_from_coast == 0

    def test_coastal_chip_at_sea_takes_the_nearest_land(
        self, tmp_path: Path, grid: np.ndarray
    ) -> None:
        # rows 13-14, cols 2-3 are all sea; the nearest land is row 11, two pixels away
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(13, 14, 2, 3)})
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", grid))

        assert read(out)["a"][0] == "Cfb"
        assert result.chips_from_coast == 1

    def test_chip_beyond_the_coastal_reach_is_null(self, tmp_path: Path, grid: np.ndarray) -> None:
        # rows 16-17, cols 1-2: the nearest land is 4 pixels away (col 6)
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(16, 17, 1, 2)})
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", grid), coast_pixels=2)

        assert read(out)["a"] == (None, None, None)
        assert result.chips_without_zone == 1

    def test_the_default_reach_is_ten_pixels(self, tmp_path: Path) -> None:
        assert chips_climate.COAST_PIXELS == 10
        sea = np.zeros((30, 60), dtype="uint8")
        sea[:, 30:] = 15  # land from col 30
        chips = write_chips(
            tmp_path / "c.parquet",
            {
                "near": pixel_box(5, 6, 19, 20),  # 9 pixels of sea between: land 10 away
                "far": pixel_box(5, 6, 18, 19),  # land 11 pixels away
            },
        )
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", sea))

        zones = read(out)
        assert zones["near"][0] == "Cfb"
        assert zones["far"][0] is None
        assert result.chips_from_coast == 1

    def test_the_reach_is_a_disc_not_a_square(self, tmp_path: Path) -> None:
        sea = np.zeros((40, 40), dtype="uint8")
        sea[20:, 20:] = 15  # a land corner at row 20, col 20
        # the box's corner is at (row 9, col 9): the land is 11 rows and 11 cols away,
        # inside the square of 10 + 1 but 15.6 pixels away
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(8, 9, 8, 9)})
        out = tmp_path / "o.parquet"

        run(chips, out, raster=write_raster(tmp_path / "r.tif", sea), coast_pixels=11)

        assert read(out)["a"][0] is None

    def test_zero_coast_pixels_turns_the_fallback_off(
        self, tmp_path: Path, grid: np.ndarray
    ) -> None:
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(13, 14, 2, 3)})
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", grid), coast_pixels=0)

        assert read(out)["a"] == (None, None, None)
        assert result.chips_from_coast == 0

    def test_negative_coast_pixels_is_an_error(self, tmp_path: Path, grid: np.ndarray) -> None:
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(13, 14, 2, 3)})

        with pytest.raises(ClimateError, match="coast_pixels"):
            run(
                chips,
                tmp_path / "o.parquet",
                raster=write_raster(tmp_path / "r.tif", grid),
                coast_pixels=-1,
            )

    def test_chip_outside_the_map_is_null(self, tmp_path: Path, grid: np.ndarray) -> None:
        far = box(WEST + 50, NORTH + 5, WEST + 50.01, NORTH + 5.01)
        chips = write_chips(tmp_path / "c.parquet", {"a": far, "b": pixel_box(3, 5, 1, 3)})
        out = tmp_path / "o.parquet"

        run(chips, out, raster=write_raster(tmp_path / "r.tif", grid))

        assert read(out)["a"] == (None, None, None)
        assert read(out)["b"][0] == "Cfb"

    def test_chip_across_the_antimeridian_is_null_and_counted(
        self, tmp_path: Path, grid: np.ndarray
    ) -> None:
        chips = write_chips(
            tmp_path / "c.parquet", {"a": box(-180, 10, 180, 10.01), "b": pixel_box(3, 5, 1, 3)}
        )

        result = run(chips, tmp_path / "o.parquet", raster=write_raster(tmp_path / "r.tif", grid))

        assert result.chips_too_wide == 1
        assert read(tmp_path / "o.parquet")["a"] == (None, None, None)


class TestTable:
    def test_one_row_per_id_sorted_with_metadata(self, tmp_path: Path, grid: np.ndarray) -> None:
        chips = write_chips(
            tmp_path / "c.parquet",
            {"b": pixel_box(3, 5, 1, 3), "a": pixel_box(3, 5, 14, 16)},
            datasets=["at_2021", "at_2022"],
        )
        out = tmp_path / "o.parquet"

        result = run(chips, out, raster=write_raster(tmp_path / "r.tif", grid))

        table = pq.read_table(out)
        assert table.column_names == list(chips_climate.OUTPUT_COLUMNS)
        assert table.column("id").to_pylist() == ["a", "b"]
        assert table.schema.field("climate_zone_code").type == "int8"
        assert b"CC BY 4.0" in table.schema.metadata[chips_climate.SOURCE_METADATA_KEY]
        assert result.chips_total == 2

    def test_known_ids_are_skipped(self, tmp_path: Path, grid: np.ndarray) -> None:
        raster = write_raster(tmp_path / "r.tif", grid)
        chips = write_chips(
            tmp_path / "c.parquet", {"a": pixel_box(3, 5, 1, 3), "b": pixel_box(3, 5, 14, 16)}
        )
        first = tmp_path / "first.parquet"
        run(chips, first, raster=raster)
        root = tmp_path / "root.parquet"
        duckdb.sql(
            f"COPY (SELECT id, climate_zone FROM '{first}' WHERE id = 'a') TO '{root}' (FORMAT parquet)"
        )

        result = run(chips, tmp_path / "o.parquet", raster=raster, known_file=root)

        assert list(read(tmp_path / "o.parquet")) == ["b"]
        assert result.chips_known == 1

    def test_known_table_without_a_zone_column_is_an_error(
        self, tmp_path: Path, grid: np.ndarray
    ) -> None:
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 5, 1, 3)})

        with pytest.raises(ClimateError, match="no climate_zone column"):
            run(
                chips,
                tmp_path / "o.parquet",
                raster=write_raster(tmp_path / "r.tif", grid),
                known_file=chips,
            )

    def test_missing_id_column(self, tmp_path: Path, grid: np.ndarray) -> None:
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 5, 1, 3)})

        with pytest.raises(ClimateError, match="no 'chip' column"):
            run(
                chips,
                tmp_path / "o.parquet",
                raster=write_raster(tmp_path / "r.tif", grid),
                id_col="chip",
            )

    def test_projected_chips_are_refused(self, tmp_path: Path, grid: np.ndarray) -> None:
        path = tmp_path / "c.parquet"
        gpd.GeoDataFrame({"id": ["a"]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:32633").to_parquet(
            path
        )

        with pytest.raises(ClimateError, match="EPSG:4326"):
            run(path, tmp_path / "o.parquet", raster=write_raster(tmp_path / "r.tif", grid))

    def test_raster_not_in_lonlat_is_refused(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.tif"
        with rasterio.open(
            bad,
            "w",
            driver="GTiff",
            height=4,
            width=4,
            count=1,
            dtype="uint8",
            crs="EPSG:32633",
            transform=from_origin(0, 100, 10, 10),
        ) as dst:
            dst.write(np.ones((4, 4), dtype="uint8"), 1)
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 5, 1, 3)})

        with pytest.raises(ClimateError, match="north-up EPSG:4326"):
            run(chips, tmp_path / "o.parquet", raster=bad)

    def test_missing_raster(self, tmp_path: Path) -> None:
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 5, 1, 3)})

        with pytest.raises(ClimateError, match="no such file"):
            run(chips, tmp_path / "o.parquet", raster=tmp_path / "gone.tif")


class TestFetchRaster:
    def archive(self, tmp_path: Path, grid: np.ndarray) -> tuple[Path, str]:
        tif = write_raster(tmp_path / "member.tif", grid)
        zpath = tmp_path / "kg.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.write(tif, chips_climate.ARCHIVE_MEMBER)
            zf.writestr("legend.txt", "legend")
        return zpath, hashlib.md5(zpath.read_bytes()).hexdigest()

    def test_downloads_extracts_and_reuses(self, tmp_path: Path, grid: np.ndarray) -> None:
        zpath, md5 = self.archive(tmp_path, grid)
        cache = tmp_path / "cache"

        path = chips_climate.fetch_raster(cache, url=zpath.as_uri(), md5=md5)

        assert path.name == chips_climate.RASTER_NAME
        assert sorted(p.name for p in cache.iterdir()) == [path.name]
        zpath.unlink()
        assert chips_climate.fetch_raster(cache, url=zpath.as_uri(), md5=md5) == path

    def test_checksum_mismatch(self, tmp_path: Path, grid: np.ndarray) -> None:
        zpath, _ = self.archive(tmp_path, grid)

        with pytest.raises(ClimateError, match="checksum"):
            chips_climate.fetch_raster(tmp_path / "cache", url=zpath.as_uri(), md5="0" * 32)
        assert not list((tmp_path / "cache").iterdir())

    def test_unreachable_source(self, tmp_path: Path) -> None:
        with pytest.raises(ClimateError, match="Cannot fetch"):
            chips_climate.fetch_raster(tmp_path / "cache", url=(tmp_path / "none.zip").as_uri())

    def test_archive_without_the_map(self, tmp_path: Path) -> None:
        zpath = tmp_path / "kg.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("legend.txt", "legend")
        md5 = hashlib.md5(zpath.read_bytes()).hexdigest()

        with pytest.raises(ClimateError, match="Cannot fetch"):
            chips_climate.fetch_raster(tmp_path / "cache", url=zpath.as_uri(), md5=md5)


def test_legend_has_the_thirty_classes() -> None:
    assert sorted(CLASSES) == list(range(1, 31))
    assert CLASSES[15][0] == "Cfb"
    assert CLASSES[29][0] == "ET"


class TestReviewFindings:
    def test_all_known_needs_no_download(
        self, tmp_path: Path, grid: np.ndarray, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 5, 1, 3)})
        first = tmp_path / "first.parquet"
        run(chips, first, raster=write_raster(tmp_path / "r.tif", grid))

        def no_download(*_a: object, **_k: object) -> Path:
            raise AssertionError("downloaded")

        monkeypatch.setattr(chips_climate, "fetch_raster", no_download)
        result = run(chips, tmp_path / "o.parquet", known_file=first)

        assert result.chips_total == 0
        assert read(tmp_path / "o.parquet") == {}

    def test_codes_outside_the_legend_are_not_land(self, tmp_path: Path) -> None:
        g = np.full((10, 10), 255, dtype="uint8")
        g[:, 7:] = 15
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(3, 4, 2, 3)})

        result = run(
            chips,
            tmp_path / "o.parquet",
            raster=write_raster(tmp_path / "r.tif", g),
            coast_pixels=2,
        )

        assert read(tmp_path / "o.parquet")["a"] == (None, None, None)
        assert result.chips_with_zone == 0

    def test_land_beyond_the_corner_of_the_reach_is_not_reached(self, tmp_path: Path) -> None:
        g = np.zeros((12, 12), dtype="uint8")
        g[7, 7] = 15  # the box is pixel (4, 4): this is (2, 2) away, 2.83 pixels
        chips = write_chips(tmp_path / "c.parquet", {"a": pixel_box(4, 4, 4, 4)})

        run(
            chips,
            tmp_path / "o.parquet",
            raster=write_raster(tmp_path / "r.tif", g),
            coast_pixels=2,
        )

        assert read(tmp_path / "o.parquet")["a"] == (None, None, None)

    def test_empty_footprint_is_null(self, tmp_path: Path, grid: np.ndarray) -> None:
        from shapely.geometry import Polygon

        chips = write_chips(tmp_path / "c.parquet", {"a": Polygon(), "b": pixel_box(3, 5, 1, 3)})

        run(chips, tmp_path / "o.parquet", raster=write_raster(tmp_path / "r.tif", grid))

        assert read(tmp_path / "o.parquet").get("a", (None,))[0] is None
        assert read(tmp_path / "o.parquet")["b"][0] == "Cfb"
