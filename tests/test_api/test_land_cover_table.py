"""Tests for land cover keyed by (id, year) over a chips table."""

from __future__ import annotations

from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Transformer
from rasterio.errors import RasterioIOError
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from ftw_dataset_tools.api import land_cover, land_cover_table
from ftw_dataset_tools.api.land_cover_table import (
    CLASS_COLUMNS,
    OUTPUT_COLUMNS,
    LandCoverTableError,
    class_shares,
    failures_path_for,
    parts_dir_for,
)
from ftw_dataset_tools.api.land_cover_table import (
    land_cover_table as run_table,
)
from tests.test_api.test_land_cover import (
    CROPS,
    TILE_PX,
    TREES,
    UTM,
    WATER,
    LocalSource,
    chip_polygon,
    write_tile,
)

A, B = "ftw-33UXP0001", "ftw-33UXP0002"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(land_cover_table, "READ_BACKOFF_S", 0.0)


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the chip geometry reads, as the bounds of each footprint."""
    calls: list[str] = []
    real = land_cover.chip_class_counts

    def counting(src: rasterio.io.DatasetReader, geometry: dict) -> np.ndarray:
        calls.append(src.name)
        return real(src, geometry)

    monkeypatch.setattr(land_cover, "chip_class_counts", counting)
    return calls


def write_table(path: Path, rows: list[tuple[str, str, int | None]], **extra: list) -> Path:
    """A root-chips-like table: (id, dataset, year) per row, footprints from CHIPS."""
    footprints = {A: chip_polygon(0, 0, 70, 100), B: chip_polygon(80, 0, 20, 100)}
    data: dict[str, list] = {
        "id": [r[0] for r in rows],
        "dataset": [r[1] for r in rows],
        "year": [r[2] for r in rows],
        **extra,
    }
    geoms = [footprints.get(r[0], chip_polygon(0, 0, 10, 10)) for r in rows]
    gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:4326").to_parquet(path)
    return path


def read_output(path: Path) -> dict[tuple[str, int], dict]:
    con = duckdb.connect()
    try:
        rel = con.execute(f"SELECT * FROM read_parquet('{path}') ORDER BY id, year")
        names = [d[0] for d in rel.description]
        return {(r[0], r[1]): dict(zip(names, r, strict=True)) for r in rel.fetchall()}
    finally:
        con.close()


@pytest.fixture
def tile(tmp_path: Path) -> Path:
    return write_tile(tmp_path / "tile.tif")


def band_setup(tmp_path: Path, north_shift: int = 0) -> tuple[Path, str, str]:
    """A chip across 48 N, and 33U / 33T tiles valid only on their side of it (Trees / Crops).

    The chip spans 500 m either side of the line, moved ``north_shift`` metres north.
    """
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    edge = round(to_utm.transform(15.0, 48.0)[1] / 10) * 10

    def band_tile(name: str, top: float, value: int, valid_rows: slice) -> str:
        data = np.zeros((TILE_PX, TILE_PX), dtype="uint8")
        data[valid_rows] = value
        path = tmp_path / f"{name}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", height=TILE_PX, width=TILE_PX, count=1,
            dtype="uint8", crs=UTM, transform=from_origin(500_000, top, 10, 10), nodata=0,
        ) as dst:  # fmt: skip
            dst.write(data, 1)
        return str(path)

    south = band_tile("33T", edge + 300, CROPS, slice(30, None))  # valid below the edge
    north = band_tile("33U", edge + 700, TREES, slice(None, 70))  # valid above it
    to_lonlat = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    x0, x1 = 500_000, 501_000
    y0, y1 = edge - 500 + north_shift, edge + 500 + north_shift
    footprint = Polygon(
        [to_lonlat.transform(x, y) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    )
    path = tmp_path / "chips.parquet"
    gpd.GeoDataFrame({"id": [A], "year": [2021]}, geometry=[footprint], crs="EPSG:4326").to_parquet(
        path
    )
    return path, north, south


class TestClassShares:
    def test_shares_of_valid_pixels_and_nodata(self) -> None:
        row = class_shares(np.bincount([0, 2, 2, 2, 5]))

        assert row["landcover_trees_pct"] == 75.0
        assert row["landcover_crops_pct"] == 25.0
        assert row["landcover_water_pct"] == 0.0
        assert row["landcover_nodata_pct"] == 20.0
        assert row["landcover_dominant"] == "Trees"

    def test_tie_goes_to_the_lower_code(self) -> None:
        assert class_shares(np.bincount([5, 2]))["landcover_dominant"] == "Trees"

    def test_unknown_values_count_as_nodata(self) -> None:
        row = class_shares(np.bincount([3, 1]))

        assert row["landcover_water_pct"] == 100.0
        assert row["landcover_nodata_pct"] == 50.0

    @pytest.mark.parametrize("counts", [np.bincount([0, 0]), np.zeros(0, dtype=np.int64)])
    def test_no_valid_pixel(self, counts: np.ndarray) -> None:
        row = class_shares(counts)

        assert row["landcover_nodata_pct"] == 100.0
        assert row["landcover_dominant"] is None
        assert all(row[c] is None for c in CLASS_COLUMNS)

    def test_rounded_shares_sum_to_100(self) -> None:
        row = class_shares(np.bincount([1, 2, 2, 4, 4, 4, 5, 7, 8, 9, 10, 11, 11]))

        assert sum(row[c] for c in CLASS_COLUMNS) == pytest.approx(100.0, abs=0.05)


class TestColumns:
    def test_one_column_per_io_class(self) -> None:
        assert CLASS_COLUMNS == (
            "landcover_water_pct",
            "landcover_trees_pct",
            "landcover_flooded_vegetation_pct",
            "landcover_crops_pct",
            "landcover_built_area_pct",
            "landcover_bare_ground_pct",
            "landcover_snow_ice_pct",
            "landcover_clouds_pct",
            "landcover_rangeland_pct",
        )
        assert OUTPUT_COLUMNS[:5] == (
            "id",
            "year",
            "landcover_year",
            "landcover_year_exact",
            "landcover_dominant",
        )
        assert OUTPUT_COLUMNS[-1] == "landcover_nodata_pct"


class TestLandCoverTable:
    def test_one_row_per_id_and_year(self, tmp_path: Path, tile: Path, reads: list) -> None:
        chips = write_table(
            tmp_path / "chips.parquet",
            [(A, "x_2021", 2021), (A, "y_2021", 2021), (B, "x_2021", 2021), (A, "x_2022", 2022)],
        )
        tile_2022 = write_tile(tmp_path / "2022.tif")
        source = LocalSource({"33U": {2021: str(tile), 2022: str(tile_2022)}})

        result = run_table(chips, tmp_path / "lc.parquet", source=source)

        rows = read_output(tmp_path / "lc.parquet")
        assert list(rows) == [(A, 2021), (A, 2022), (B, 2021)]
        assert len(reads) == 3
        a = rows[(A, 2021)]
        assert (a["landcover_year"], a["landcover_year_exact"]) == (2021, True)
        assert a["landcover_dominant"] == "Trees"
        assert a["landcover_trees_pct"] == pytest.approx(71.43, abs=0.01)
        assert a["landcover_crops_pct"] == pytest.approx(28.57, abs=0.01)
        assert a["landcover_nodata_pct"] == 0.0
        assert rows[(B, 2021)]["landcover_crops_pct"] == 100.0
        assert (result.keys_total, result.keys_with_land_cover, result.failures) == (3, 3, 0)
        assert result.failures_path is None
        assert not parts_dir_for(tmp_path / "lc.parquet").exists()

    def test_cache_dir_downloads_the_maps_and_reads_them_locally(
        self, tmp_path: Path, tile: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (B, "x_2021", 2021)])
        fetched: list[str] = []

        def fake_download(href: str, target: Path) -> None:
            fetched.append(href)
            target.write_bytes(Path(href).read_bytes())

        monkeypatch.setattr(land_cover_table, "_download", fake_download)
        cache = tmp_path / "cache"
        source = LocalSource({"33U": {2021: str(tile)}})

        run_table(chips, tmp_path / "lc.parquet", source=source, cache_dir=cache)
        tile.unlink()  # the second run must read the cached copy
        run_table(chips, tmp_path / "lc2.parquet", source=source, cache_dir=cache)

        assert fetched == [str(tile)], "one download, reused by the second run"
        assert [p.name for p in cache.iterdir()] == [tile.name]
        assert read_output(tmp_path / "lc.parquet") == read_output(tmp_path / "lc2.parquet")
        assert read_output(tmp_path / "lc.parquet")[(B, 2021)]["landcover_crops_pct"] == 100.0

    def test_failed_download_is_an_error(self, tmp_path: Path, monkeypatch) -> None:
        import requests

        def refuse(*_args, **_kwargs):
            raise requests.ConnectionError("down")

        monkeypatch.setattr(requests, "get", refuse)
        monkeypatch.setattr(land_cover, "signed_href", lambda href: href)
        monkeypatch.setattr(land_cover_table, "READ_BACKOFF_S", 0.0)

        with pytest.raises(LandCoverTableError, match="Cannot download"):
            land_cover_table._download("https://x/y/33U_2021.tif", tmp_path / "33U_2021.tif")

    def test_short_download_is_not_kept(self, tmp_path: Path, monkeypatch) -> None:
        import requests

        class Short:
            def __init__(self) -> None:
                self.headers = {"Content-Length": "10"}

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def raise_for_status(self) -> None:
                pass

            def iter_content(self, _size):
                return [b"abc"]

        monkeypatch.setattr(requests, "get", lambda *_a, **_k: Short())
        monkeypatch.setattr(land_cover, "signed_href", lambda href: href)
        monkeypatch.setattr(land_cover_table, "READ_BACKOFF_S", 0.0)

        with pytest.raises(LandCoverTableError, match="got 3 of 10 bytes"):
            land_cover_table._download("https://x/y/33U_2021.tif", tmp_path / "33U_2021.tif")

        assert list(tmp_path.iterdir()) == [], "neither the target nor a partial file is left"

    def test_class_columns_sum_to_100(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (B, "x_2021", 2021)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}}))

        for row in read_output(tmp_path / "lc.parquet").values():
            assert sum(row[c] for c in CLASS_COLUMNS) == pytest.approx(100.0, abs=0.05)

    def test_years_on_the_same_map_share_one_read(
        self, tmp_path: Path, tile: Path, reads: list
    ) -> None:
        chips = write_table(
            tmp_path / "chips.parquet",
            [(A, "x_2023", 2023), (A, "x_2024", 2024), (A, "x_2025", 2025)],
        )

        result = run_table(
            chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2023: str(tile)}})
        )

        rows = read_output(tmp_path / "lc.parquet")
        assert len(reads) == 1
        assert [(r["landcover_year"], r["landcover_year_exact"]) for r in rows.values()] == [
            (2023, True),
            (2023, False),
            (2023, False),
        ]
        assert rows[(A, 2025)]["landcover_trees_pct"] == rows[(A, 2023)]["landcover_trees_pct"]
        assert result.keys_nearest_year == 2

    def test_nearest_year_picks_the_closest_map(self, tmp_path: Path) -> None:
        early = write_tile(tmp_path / "2017.tif", np.full((TILE_PX, TILE_PX), WATER, "uint8"))
        late = write_tile(tmp_path / "2020.tif")
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2016", 2016), (A, "x_2022", 2022)])

        run_table(
            chips,
            tmp_path / "lc.parquet",
            source=LocalSource({"33U": {2017: str(early), 2020: str(late)}}),
        )

        rows = read_output(tmp_path / "lc.parquet")
        assert (rows[(A, 2016)]["landcover_year"], rows[(A, 2016)]["landcover_dominant"]) == (
            2017,
            "Water",
        )
        assert (rows[(A, 2022)]["landcover_year"], rows[(A, 2022)]["landcover_dominant"]) == (
            2020,
            "Trees",
        )
        assert not any(r["landcover_year_exact"] for r in rows.values())

    def test_nodata_share(self, tmp_path: Path) -> None:
        data = np.zeros((TILE_PX, TILE_PX), dtype="uint8")
        data[:, :35] = TREES
        tile = write_tile(tmp_path / "tile.tif", data)
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (B, "x_2021", 2021)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}}))

        rows = read_output(tmp_path / "lc.parquet")
        a, b = rows[(A, 2021)], rows[(B, 2021)]
        assert (a["landcover_trees_pct"], a["landcover_nodata_pct"]) == (100.0, 50.0)
        assert b["landcover_nodata_pct"] == 100.0
        assert b["landcover_dominant"] is None
        assert b["landcover_year"] == 2021

    def test_no_map_for_the_tile_leaves_nulls(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021)])

        result = run_table(
            chips, tmp_path / "lc.parquet", source=LocalSource({"34U": {2021: str(tile)}})
        )

        (row,) = read_output(tmp_path / "lc.parquet").values()
        assert row["id"] == A
        assert all(row[c] is None for c in OUTPUT_COLUMNS[2:])
        assert (result.keys_without_map, result.failures) == (1, 0)

    def test_year_from_the_dataset_name(self, tmp_path: Path, tile: Path) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": [A, A], "dataset": ["at_2021_background", "es_po_2022"]},
            geometry=[chip_polygon(0, 0, 70, 100)] * 2,
            crs="EPSG:4326",
        ).to_parquet(path)

        run_table(
            path,
            tmp_path / "lc.parquet",
            source=LocalSource({"33U": {2021: str(tile), 2022: str(tile)}}),
        )

        assert list(read_output(tmp_path / "lc.parquet")) == [(A, 2021), (A, 2022)]

    def test_a_null_year_falls_back_to_the_dataset_name(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "at_2021", None), (B, "x", 2021)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}}))

        assert list(read_output(tmp_path / "lc.parquet")) == [(A, 2021), (B, 2021)]

    def test_rows_without_a_year_are_left_out(
        self, tmp_path: Path, tile: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (B, "x", None)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}}))

        assert list(read_output(tmp_path / "lc.parquet")) == [(A, 2021)]
        assert any("1 rows have no year" in m for m in caplog.messages)

    def test_tile_comes_from_the_chip_id(self, tmp_path: Path, tile: Path) -> None:
        """The id's grid zone wins over the centroid, which here lies in 33U."""
        chips = write_table(tmp_path / "chips.parquet", [("ftw-34UXP0001", "x_2021", 2021)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"34U": {2021: str(tile)}}))

        (row,) = read_output(tmp_path / "lc.parquet").values()
        assert row["landcover_year"] == 2021

    def test_band_comes_from_the_centroid_not_the_id(self, tmp_path: Path, tile: Path) -> None:
        """Some published ids carry a wrong band letter (here C at 48.3 N, which is U)."""
        chips = write_table(tmp_path / "chips.parquet", [("ftw-33CXP0001", "x_2021", 2021)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}}))

        (row,) = read_output(tmp_path / "lc.parquet").values()
        assert row["landcover_year"] == 2021

    def test_other_ids_use_the_centroid(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [("glocab-17", "x_2021", 2021)])

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}}))

        assert read_output(tmp_path / "lc.parquet")[("glocab-17", 2021)]["landcover_year"] == 2021

    def test_antimeridian_chip(self, tmp_path: Path) -> None:
        """A chip across 180 degrees reads its zone 1 tile instead of failing or going blank."""
        utm1 = "EPSG:32601"
        x0, y0 = 165_600.0, 12_000.0
        data = np.full((TILE_PX, TILE_PX), CROPS, dtype="uint8")
        data[:, 50:] = WATER
        tile = tmp_path / "01N.tif"
        with rasterio.open(
            tile, "w", driver="GTiff", height=TILE_PX, width=TILE_PX, count=1, dtype="uint8",
            crs=utm1, transform=from_origin(x0, y0, 10.0, 10.0), nodata=0,
        ) as dst:  # fmt: skip
            dst.write(data, 1)
        to_lonlat = Transformer.from_crs(utm1, "EPSG:4326", always_xy=True)
        corners = [(x0, y0 - 1000), (x0 + 1000, y0 - 1000), (x0 + 1000, y0), (x0, y0)]
        footprint = Polygon([to_lonlat.transform(x, y) for x, y in corners])
        assert footprint.bounds[2] - footprint.bounds[0] > 180  # stored across the antimeridian
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["pacific-1"], "year": [2021]}, geometry=[footprint], crs="EPSG:4326"
        ).to_parquet(path)
        source = LocalSource({"01N": {2021: str(tile)}})

        run_table(path, tmp_path / "lc.parquet", source=source)

        row = read_output(tmp_path / "lc.parquet")[("pacific-1", 2021)]
        assert (row["landcover_crops_pct"], row["landcover_water_pct"]) == (50.0, 50.0)
        west, _, east, _ = source.calls[0]
        assert -180 <= west <= east <= 180

    def test_chip_across_a_latitude_band_reads_both_tiles(self, tmp_path: Path) -> None:
        """IO masks 33T north of 48 N and 33U south of it; a chip across 48 N needs both."""
        path, north, south = band_setup(tmp_path)

        run_table(
            path,
            tmp_path / "lc.parquet",
            source=LocalSource({"33U": {2021: north}, "33T": {2021: south}}),
        )

        row = read_output(tmp_path / "lc.parquet")[(A, 2021)]
        assert (row["landcover_trees_pct"], row["landcover_crops_pct"]) == (50.0, 50.0)
        assert row["landcover_nodata_pct"] == 0.0

    def test_other_tile_without_the_map_year_counts_as_nodata(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The chip's main tile is 33U; 33T has no 2021 map, so 40% of the chip is nodata.

        That includes the 10 m rows south of the 33U raster's edge.
        """
        caplog.set_level("INFO")
        path, north, south = band_setup(tmp_path, north_shift=100)

        run_table(
            path,
            tmp_path / "lc.parquet",
            source=LocalSource({"33U": {2021: north}, "33T": {2020: south}}),
        )

        row = read_output(tmp_path / "lc.parquet")[(A, 2021)]
        assert (row["landcover_trees_pct"], row["landcover_nodata_pct"]) == (100.0, 40.0)
        assert any("1 chip reads reach into a tile with no IO map" in m for m in caplog.messages)

    def test_output_from_many_parts_is_sorted_and_unique(self, tmp_path: Path, tile: Path) -> None:
        ids = [f"ftw-33UXP{n:04d}" for n in (7, 3, 9, 1, 5)]
        rows = [(i, f"d_{y}", y) for i in ids for y in (2022, 2021)]
        chips = write_table(tmp_path / "chips.parquet", rows + rows[:3])  # with repeats
        source = LocalSource({"33U": {2021: str(tile), 2022: str(write_tile(tmp_path / "b.tif"))}})
        parts: list[int] = []
        real_flush = land_cover_table._Writer.flush

        def counting_flush(writer: land_cover_table._Writer) -> None:
            parts.append(len(writer.rows))
            real_flush(writer)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(land_cover_table._Writer, "flush", counting_flush)
            run_table(chips, tmp_path / "lc.parquet", source=source, rows_per_part=3, workers=3)

        keys = list(read_output(tmp_path / "lc.parquet"))
        assert sum(n > 0 for n in parts) >= 3
        assert keys == sorted({(i, y) for i in ids for y in (2021, 2022)})

    def test_hrefs_are_signed_when_opened(
        self, tmp_path: Path, tile: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Signatures expire within the run, so each open signs (not the index, once)."""
        signed = tmp_path / "signed.tif"
        tile.replace(signed)
        asked: list[str] = []

        def sign(href: str) -> str:
            asked.append(href)
            return str(signed)

        monkeypatch.setattr(land_cover, "signed_href", sign)
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021)])
        unsigned = str(tmp_path / "unsigned.tif")

        run_table(chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: unsigned}}))

        assert asked == [unsigned]
        assert read_output(tmp_path / "lc.parquet")[(A, 2021)]["landcover_dominant"] == "Trees"

    def test_the_default_source_is_indexed_unsigned(
        self, tmp_path: Path, tile: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        made: list[dict] = []

        def io_source(**kwargs: object) -> LocalSource:
            made.append(kwargs)
            return LocalSource({"33U": {2021: str(tile)}})

        monkeypatch.setattr(land_cover, "IOLulcSource", io_source)
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021)])

        run_table(chips, tmp_path / "lc.parquet")

        assert made == [{"sign": False}]


class TestFailures:
    def test_a_transient_error_is_retried(
        self, tmp_path: Path, tile: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = land_cover.chip_class_counts
        calls = []

        def flaky(src: rasterio.io.DatasetReader, geometry: dict) -> np.ndarray:
            calls.append(src.closed)
            if len(calls) == 1:
                raise RasterioIOError("Read failed: HTTP 503")
            return real(src, geometry)

        monkeypatch.setattr(land_cover, "chip_class_counts", flaky)
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021)])

        result = run_table(
            chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: str(tile)}})
        )

        assert len(calls) == 2
        assert result.failures == 0
        assert read_output(tmp_path / "lc.parquet")[(A, 2021)]["landcover_dominant"] == "Trees"

    def test_a_persistent_error_is_recorded_and_retried_by_the_next_run(
        self, tmp_path: Path, tile: Path
    ) -> None:
        gone = tmp_path / "gone.tif"
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (A, "x_2022", 2022)])
        source = LocalSource({"33U": {2021: str(tile), 2022: str(gone)}})
        output = tmp_path / "lc.parquet"

        result = run_table(chips, output, source=source)

        assert result.failures == 1
        assert list(read_output(output)) == [(A, 2021)]
        failures = read_output(result.failures_path)
        assert list(failures) == [(A, 2022)]
        assert "gone.tif" in failures[(A, 2022)]["error"]
        assert parts_dir_for(output).exists()

        tile.replace(gone)  # the read works now; 2021 must not be read again
        rerun = run_table(chips, output, source=source)

        assert (rerun.keys_resumed, rerun.failures, rerun.failures_path) == (1, 0, None)
        assert list(read_output(output)) == [(A, 2021), (A, 2022)]
        assert not failures_path_for(output).exists()
        assert not parts_dir_for(output).exists()

    def test_a_non_io_error_raises_the_domain_error_and_keeps_finished_rows(
        self, tmp_path: Path, tile: Path, monkeypatch: pytest.MonkeyPatch, reads: list
    ) -> None:
        counting = land_cover.chip_class_counts

        def broken_for_b(src: rasterio.io.DatasetReader, geometry: dict) -> np.ndarray:
            if len(reads) == 1:
                raise ValueError("bad geometry")
            return counting(src, geometry)

        monkeypatch.setattr(land_cover, "chip_class_counts", broken_for_b)
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (B, "x_2021", 2021)])
        source = LocalSource({"33U": {2021: str(tile)}})
        output = tmp_path / "lc.parquet"

        with pytest.raises(LandCoverTableError, match=f"chip {B} .*bad geometry"):
            run_table(chips, output, source=source, workers=1, rows_per_part=1, chips_per_read=1)

        assert not output.exists()
        monkeypatch.setattr(land_cover, "chip_class_counts", counting)
        result = run_table(chips, output, source=source)
        assert result.keys_resumed == 1
        assert reads == [str(tile), str(tile)]  # A once in the first run, B in the rerun
        assert list(read_output(output)) == [(A, 2021), (B, 2021)]

    def test_a_map_that_cannot_be_opened_fails_the_rest_of_its_task_at_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opens: list[str] = []
        monkeypatch.setattr(land_cover, "signed_href", lambda href: opens.append(href) or href)
        chips = write_table(
            tmp_path / "chips.parquet",
            [(A, "x_2021", 2021), (B, "x_2021", 2021), ("ftw-33UXP0003", "x_2021", 2021)],
        )
        gone = str(tmp_path / "gone.tif")

        result = run_table(
            chips, tmp_path / "lc.parquet", source=LocalSource({"33U": {2021: gone}})
        )

        assert opens == [gone] * land_cover_table.READ_ATTEMPTS  # the first chip's attempts only
        assert result.failures == 3
        assert all("gone.tif" in r["error"] for r in read_output(result.failures_path).values())

    def test_a_bad_other_tile_fails_only_its_seam_chip(self, tmp_path: Path) -> None:
        """33T can't be opened: the chip across 48 N fails; B, in the same task, is still read."""
        path, north, _south = band_setup(tmp_path, north_shift=100)  # main tile 33U
        seam = gpd.read_parquet(path)
        plain = gpd.GeoDataFrame(
            {"id": [B], "year": [2021]}, geometry=[chip_polygon(0, 0, 50, 50)], crs="EPSG:4326"
        )
        gpd.GeoDataFrame(pd.concat([seam, plain]), crs="EPSG:4326").to_parquet(path)
        source = LocalSource({"33U": {2021: north}, "33T": {2021: str(tmp_path / "gone.tif")}})

        result = run_table(path, tmp_path / "lc.parquet", source=source)

        assert result.failures == 1
        assert list(read_output(result.failures_path)) == [(A, 2021)]
        assert list(read_output(tmp_path / "lc.parquet")) == [(B, 2021)]

    def test_an_outage_stops_the_run_and_keeps_finished_rows(self, tmp_path: Path) -> None:
        """Tasks on 20 different maps fail in a row: IO is down, so the run stops."""
        good = write_tile(tmp_path / "a.tif")
        years = range(2001, 2021)
        chips = write_table(
            tmp_path / "chips.parquet", [(A, "x_2021", 2021)] + [(B, f"x_{y}", y) for y in years]
        )
        maps = {2021: str(good)} | {y: str(tmp_path / f"z_gone_{y}.tif") for y in years}
        output = tmp_path / "lc.parquet"

        with pytest.raises(LandCoverTableError, match="20 different IO maps in a row"):
            run_table(chips, output, source=LocalSource({"33U": maps}), workers=1)

        assert not output.exists()
        parts = list(parts_dir_for(output).glob("part-*.parquet"))
        rows = duckdb.sql(f"SELECT id, year FROM read_parquet({[str(p) for p in parts]})")
        assert rows.fetchall() == [(A, 2021)]

    def test_many_failed_tasks_on_one_bad_map_do_not_stop_the_run(self, tmp_path: Path) -> None:
        good = write_tile(tmp_path / "a.tif")
        bad_ids = [f"ftw-33UXP{n:04d}" for n in range(10, 35)]
        chips = write_table(
            tmp_path / "chips.parquet",
            [(i, "x_2022", 2022) for i in bad_ids] + [(A, "x_2021", 2021), (B, "x_2021", 2021)],
        )
        source = LocalSource({"33U": {2021: str(good), 2022: str(tmp_path / "z_gone.tif")}})

        result = run_table(
            chips, tmp_path / "lc.parquet", source=source, workers=1, chips_per_read=1
        )

        assert result.failures == 25
        assert sorted(i for i, _ in read_output(result.failures_path)) == bad_ids
        assert list(read_output(tmp_path / "lc.parquet")) == [(A, 2021), (B, 2021)]

    @pytest.mark.parametrize("change", ["format", "manifest gone"])
    def test_parts_from_other_code_or_settings_are_not_resumed(
        self, tmp_path: Path, tile: Path, monkeypatch: pytest.MonkeyPatch, change: str
    ) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (A, "x_2022", 2022)])
        source = LocalSource({"33U": {2021: str(tile), 2022: str(tmp_path / "gone.tif")}})
        output = tmp_path / "lc.parquet"
        run_table(chips, output, source=source)  # leaves the 2021 row in the parts
        if change == "format":
            monkeypatch.setattr(land_cover_table, "FORMAT_VERSION", 99)
        else:
            (parts_dir_for(output) / land_cover_table.MANIFEST_NAME).unlink()

        with pytest.raises(LandCoverTableError, match=r"can.t be resumed.*--no-resume"):
            run_table(chips, output, source=source)

        assert run_table(chips, output, source=source, resume=False).keys_resumed == 0

    def test_a_stale_manifest_without_parts_is_replaced(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (A, "x_2022", 2022)])
        source = LocalSource({"33U": {2021: str(tile), 2022: str(tmp_path / "gone.tif")}})
        output = tmp_path / "lc.parquet"
        parts_dir_for(output).mkdir()
        (parts_dir_for(output) / land_cover_table.MANIFEST_NAME).write_text('{"format": 0}')

        run_table(chips, output, source=source)  # leaves the 2021 row in the parts

        assert run_table(chips, output, source=source).keys_resumed == 1

    def test_format_version_is_past_the_value_change(self) -> None:
        """26e883f changed nodata for chips whose other tile lacks the year."""
        assert land_cover_table.FORMAT_VERSION >= 2

    def test_matching_parts_are_resumed(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (A, "x_2022", 2022)])
        source = LocalSource({"33U": {2021: str(tile), 2022: str(tmp_path / "gone.tif")}})
        output = tmp_path / "lc.parquet"
        run_table(chips, output, source=source)

        manifest = (parts_dir_for(output) / land_cover_table.MANIFEST_NAME).read_text()

        assert '"source": "LocalSource"' in manifest
        assert run_table(chips, output, source=source).keys_resumed == 1

    def test_an_interrupt_keeps_the_rows_done(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (B, "x_2021", 2021)])
        output = tmp_path / "lc.parquet"

        def interrupt(done: int, _total: int) -> None:
            if done:
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_table(
                chips,
                output,
                source=LocalSource({"33U": {2021: str(tile)}}),
                workers=1,
                chips_per_read=1,
                on_progress=interrupt,
            )

        parts = [str(p) for p in parts_dir_for(output).glob("part-*.parquet")]
        assert duckdb.sql(f"SELECT id FROM read_parquet({parts})").fetchall() == [(A,)]

    def test_no_resume_starts_over(self, tmp_path: Path, tile: Path, reads: list) -> None:
        gone = tmp_path / "gone.tif"
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021), (A, "x_2022", 2022)])
        source = LocalSource({"33U": {2021: str(tile), 2022: str(gone)}})
        run_table(chips, tmp_path / "lc.parquet", source=source)
        reads.clear()

        result = run_table(chips, tmp_path / "lc.parquet", source=source, resume=False)

        assert result.keys_resumed == 0
        assert reads == [str(tile)]  # 2021 again; 2022 fails to open

    def test_index_errors_are_retried_then_reported(self, tmp_path: Path) -> None:
        class Down:
            calls = 0

            def index(self, _bbox: tuple) -> dict:
                Down.calls += 1
                raise OSError("connection reset")

        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021)])

        with pytest.raises(LandCoverTableError, match=r"IO tile index.*connection reset"):
            run_table(chips, tmp_path / "lc.parquet", source=Down())

        assert Down.calls == land_cover_table.READ_ATTEMPTS


class TestInput:
    def test_needs_a_year_or_dataset_column(self, tmp_path: Path) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": [A]}, geometry=[chip_polygon(0, 0, 10, 10)], crs="EPSG:4326"
        ).to_parquet(path)

        with pytest.raises(LandCoverTableError, match="neither a 'year' nor a 'dataset'"):
            run_table(path, tmp_path / "lc.parquet", source=LocalSource({}))

    def test_needs_the_id_column(self, tmp_path: Path) -> None:
        chips = write_table(tmp_path / "chips.parquet", [(A, "x_2021", 2021)])

        with pytest.raises(LandCoverTableError, match="no 'chip_id' column"):
            run_table(chips, tmp_path / "lc.parquet", source=LocalSource({}), id_col="chip_id")

    def test_rejects_projected_chips(self, tmp_path: Path) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": [A], "year": [2021]}, geometry=[box(0, 0, 100, 100)], crs="EPSG:32633"
        ).to_parquet(path)

        with pytest.raises(LandCoverTableError, match="EPSG:4326"):
            run_table(path, tmp_path / "lc.parquet", source=LocalSource({}))

    def test_empty_table_writes_an_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame({"id": [], "year": []}, geometry=[], crs="EPSG:4326").to_parquet(path)
        source = LocalSource({})

        result = run_table(path, tmp_path / "lc.parquet", source=source)

        assert result.keys_total == 0
        assert source.calls == []
        cols = [r[0] for r in duckdb.sql(f"DESCRIBE FROM '{tmp_path / 'lc.parquet'}'").fetchall()]
        assert tuple(cols) == OUTPUT_COLUMNS

    def test_progress_reaches_the_total(self, tmp_path: Path, tile: Path) -> None:
        chips = write_table(
            tmp_path / "chips.parquet",
            [(A, "x_2021", 2021), (B, "x_2021", 2021), (A, "x_2030", 2030)],
        )
        seen: list[tuple[int, int]] = []

        run_table(
            chips,
            tmp_path / "lc.parquet",
            source=LocalSource({"33U": {2021: str(tile)}}),
            chips_per_read=1,
            on_progress=lambda done, total: seen.append((done, total)),
        )

        assert seen[-1] == (3, 3)
        assert [d for d, _ in seen] == sorted(d for d, _ in seen)


@pytest.mark.network
class TestPlanetaryComputer:
    def test_alpine_chip_years(self, tmp_path: Path) -> None:
        """A 2 km chip in the Hohe Tauern, Austria: mountain classes, and 2025 uses IO 2023."""
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["ftw-33TUN0001"] * 2, "dataset": ["at_2021", "at_2025"]},
            geometry=[box(12.69, 47.07, 12.72, 47.09)] * 2,
            crs="EPSG:4326",
        ).to_parquet(path)

        run_table(path, tmp_path / "lc.parquet")

        rows = read_output(tmp_path / "lc.parquet")
        exact = rows[("ftw-33TUN0001", 2021)]
        nearest = rows[("ftw-33TUN0001", 2025)]
        assert (exact["landcover_year"], exact["landcover_year_exact"]) == (2021, True)
        assert (nearest["landcover_year"], nearest["landcover_year_exact"]) == (2023, False)
        assert sum(exact[c] for c in CLASS_COLUMNS) == pytest.approx(100.0, abs=0.05)
        assert exact["landcover_crops_pct"] < 10
