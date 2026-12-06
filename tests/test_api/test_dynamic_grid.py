"""Tests for the dynamic FTW grid, against small extracts of the published grid v0.2."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pytest
import shapely
from pyproj import Transformer

from ftw_dataset_tools.api import chip_grid, dynamic_grid, field_stats
from ftw_dataset_tools.api.dynamic_grid import (
    InvalidGZDError,
    generate_ftw_grid,
    gzd_extent,
    gzds_for_bounds,
)

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "ftw_grid_v02"

# Each fixture has the v0.2 cells (s3://us-west-2.opendata.source.coop/ftw/ftw-grid/v0.2/)
# whose bbox overlaps the window grown by two 2 km chips on every side (as
# _fetch_grid_cells does, chip_grid.expand_bounds twice) and whose geometry intersects
# that grown window, as published (stray parts not trimmed), ordered by id.
WINDOWS = {
    "mid_latitude_33U": (16.30, 48.15, 16.36, 48.19),
    "zone_and_band_edge_32U_33U": (11.97, 47.98, 12.03, 48.02),
    "norway_31V_32V": (2.97, 59.98, 3.03, 60.02),
    "norway_32V_32W": (5.97, 63.98, 6.03, 64.02),
    "svalbard_31X_33X": (8.92, 77.99, 9.08, 78.01),
    "svalbard_33X_35X": (20.92, 79.0, 21.08, 79.02),
    "top_of_band_X_33X": (15.0, 83.97, 15.15, 84.0),
    "southern_19H": (-70.68, -33.47, -70.62, -33.43),
    "equator_zone_edge_35_36": (29.97, -0.02, 30.03, 0.02),
    "antimeridian_60W": (179.9, 65.0, 180.0, 65.03),
    "antimeridian_01W": (-180.0, 65.0, -179.9, 65.03),
}

# GZDs that grid v0.2 leaves out (open sea), which the dynamic grid fills.
NOT_PUBLISHED = {"31V", "31X"}

# Geometry tolerance in metres, in the cell's UTM zone. v0.2 vertices are within 0.3 mm
# of the UTM lattice (float noise), so 1 cm leaves a wide margin and is 1/1000 of a 10 m
# pixel. Pieces cut by a GZD edge are compared more loosely: the source draws zone lines
# up to 5e-6 degrees off (22 cm at 64N, in the Norway exception).
TOL_M = 0.01
EDGE_TOL_M = 0.5
# v0.2 draws the top of band X (84N) about 21 m too far north.
TOP_OF_X_TOL_M = 25.0
FULL_PCT = 99.5


def _published(name: str) -> dict[str, shapely.Geometry]:
    con = duckdb.connect()
    con.execute("LOAD spatial")
    rows = con.execute(f"SELECT id, ST_AsWKB(geometry) FROM '{FIXTURES / name}.parquet'").fetchall()
    return {cell_id: shapely.from_wkb(bytes(wkb)) for cell_id, wkb in rows}


def _dynamic(bounds: tuple[float, float, float, float]) -> dict[str, shapely.Geometry]:
    table = generate_ftw_grid(bounds).to_pydict()
    return {
        cell_id: shapely.from_wkb(wkb)
        for cell_id, wkb in zip(table["id"], table["geometry"], strict=True)
    }


def _in_window(cells: dict, bounds: tuple[float, float, float, float]) -> dict:
    window = shapely.box(*bounds)
    return {k: g for k, g in cells.items() if g.intersects(window)}


def _utm(cell_id: str, geom: shapely.Geometry) -> shapely.Geometry:
    zone, band = int(cell_id[4:6]), cell_id[6]
    epsg = (32600 if band >= "N" else 32700) + zone
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    return shapely.transform(geom, lambda xy: np.column_stack(to_utm.transform(*xy.T)))


def _area_pct(cell_id: str, geom: shapely.Geometry) -> float:
    return _utm(cell_id, geom).area / 40_000


def _grid(cell_id: str, geom: shapely.Geometry) -> tuple:
    return chip_grid.utm_grid_for_cell(cell_id, geom.bounds, "EPSG:4326", 10.0, geom)[1:]


class TestGzds:
    def test_standard_extent(self) -> None:
        assert gzd_extent("33U") == (12.0, 48.0, 18.0, 56.0)
        assert gzd_extent("01C") == (-180.0, -80.0, -174.0, -72.0)

    def test_band_x_is_12_degrees_tall(self) -> None:
        assert gzd_extent("60X") == (174.0, 72.0, 180.0, 84.0)

    @pytest.mark.parametrize(
        ("gzd", "west", "east"),
        [
            ("31V", 0, 3),
            ("32V", 3, 12),
            ("31X", 0, 9),
            ("33X", 9, 21),
            ("35X", 21, 33),
            ("37X", 33, 42),
        ],
    )
    def test_norway_and_svalbard_exceptions(self, gzd: str, west: float, east: float) -> None:
        extent = gzd_extent(gzd)
        assert (extent[0], extent[2]) == (west, east)

    @pytest.mark.parametrize("gzd", ["32X", "34X", "36X", "61U", "00U", "33I", "33O", "33Y", "U"])
    def test_invalid_gzd(self, gzd: str) -> None:
        with pytest.raises(InvalidGZDError, match="grid zone designator"):
            gzd_extent(gzd)

    def test_gzd_spelling_is_normalised(self) -> None:
        table = generate_ftw_grid((9.0, 48.0, 9.01, 48.01), gzds=["32u", "32U", " 32U"])
        assert set(table.column("gzd").to_pylist()) == {"32U"}
        assert table.num_rows == len(set(table.column("id").to_pylist()))
        assert all(i.startswith("ftw-32U") for i in table.column("id").to_pylist())
        assert gzd_extent("1c") == gzd_extent("01C")

    def test_generate_rejects_invalid_gzd(self) -> None:
        with pytest.raises(InvalidGZDError):
            generate_ftw_grid(gzds=["34X"])

    def test_gzds_for_bounds_skips_missing_svalbard_zones(self) -> None:
        assert gzds_for_bounds((8.0, 78.0, 10.0, 79.0)) == ["31X", "33X"]
        assert "32X" not in gzds_for_bounds((0.0, 80.0, 42.0, 81.0))


class TestGenerate:
    def test_whole_gzd_count(self) -> None:
        # v0.2 has 92,240 cells in 33U; the dynamic grid adds 14 slivers the source lacks.
        table = generate_ftw_grid(gzds=["33U"])
        assert table.num_rows == 92_254
        assert set(table.column("gzd").to_pylist()) == {"33U"}
        assert table.column("id").to_pylist() == sorted(table.column("id").to_pylist())

    def test_columns_match_the_published_grid(self) -> None:
        table = generate_ftw_grid((16.30, 48.15, 16.31, 48.16))
        assert table.column_names == ["gzd", "mgrs_10km", "id", "geometry", "bbox"]
        row = table.to_pylist()[0]
        assert row["id"].startswith("ftw-33U")
        assert row["mgrs_10km"] == row["id"][4:9] + row["id"][9] + row["id"][11]
        geom = shapely.from_wkb(row["geometry"])
        assert tuple(row["bbox"].values()) == pytest.approx(geom.bounds)

    def test_columns_have_64_bit_offsets(self) -> None:
        """Sorting a continent's cells concatenates over 2 GiB of WKB (glocab_2019).

        With 32-bit offsets that raised ArrowInvalid ("offset overflow while concatenating
        arrays") in generate_ftw_grid's sort.
        """
        table = generate_ftw_grid((16.30, 48.15, 16.31, 48.16))
        for name in ("gzd", "mgrs_10km", "id"):
            assert table.schema.field(name).type == pa.large_string(), name
        assert table.schema.field("geometry").type == pa.large_binary()

    def test_empty_where_there_is_no_grid(self) -> None:
        # South of 80S is UPS, outside MGRS bands C-X.
        table = generate_ftw_grid((10.0, -89.0, 11.0, -88.0))
        assert table.num_rows == 0
        assert table.schema == dynamic_grid.GRID_SCHEMA

    @pytest.mark.slow
    def test_bounded_cells_equal_the_gzd_cells(self) -> None:
        bounds = (11.9, 47.9, 12.1, 48.1)
        bounded = _dynamic(bounds)
        whole = generate_ftw_grid(gzds=["32T", "32U", "33T", "33U"]).to_pydict()
        window = shapely.box(*bounds)
        expected = {
            cell_id
            for cell_id, wkb in zip(whole["id"], whole["geometry"], strict=True)
            if shapely.from_wkb(wkb).intersects(window)
        }
        assert set(_in_window(bounded, bounds)) == expected

    def test_cells_across_the_antimeridian_stay_on_their_side(self) -> None:
        for bounds, sign in (((179.9, 65.0, 180.0, 65.03), 1), ((-180.0, 65.0, -179.9, 65.03), -1)):
            for geom in _dynamic(bounds).values():
                assert all(sign * x >= 179.0 for x in shapely.get_coordinates(geom)[:, 0])

    def test_band_line_pieces_share_their_edge(self) -> None:
        # 48N cuts ftw-33TWP0016 / ftw-33UWP0016 (see test_field_stats); the pieces fit.
        cells = _dynamic((15.0, 47.99, 15.05, 48.01))
        south, north = cells["ftw-33TWP0016"], cells["ftw-33UWP0016"]
        assert shapely.intersection(south, north).length > 0
        assert shapely.intersection(south, north).area == pytest.approx(0, abs=1e-15)
        whole = _utm("ftw-33TWP0016", shapely.union_all([south, north]))
        assert whole.area == pytest.approx(4_000_000, rel=2e-3)


@pytest.mark.parametrize("name", sorted(WINDOWS))
class TestMatchesPublished:
    """The dynamic grid reproduces grid v0.2 over each fixture window."""

    def test_ids(self, name: str) -> None:
        bounds = WINDOWS[name]
        published = _in_window(_published(name), bounds)
        dynamic = _in_window(_dynamic(bounds), bounds)
        only_published = set(published) - set(dynamic)
        only_dynamic = {k for k in set(dynamic) - set(published) if k[4:7] not in NOT_PUBLISHED}
        # Ids on one side only are slivers on a GZD edge: v0.2 drops some 1 km pieces
        # there and draws its zone lines slightly off.
        assert all(_area_pct(k, published[k]) < 1 for k in only_published)
        assert all(_area_pct(k, dynamic[k]) < 1 for k in only_dynamic)

    def test_gzd_and_mgrs_10km(self, name: str) -> None:
        con = duckdb.connect()
        published = {
            cell_id: (gzd, tenkm)
            for cell_id, gzd, tenkm in con.execute(
                f"SELECT id, gzd, mgrs_10km FROM '{FIXTURES / name}.parquet'"
            ).fetchall()
        }
        table = generate_ftw_grid(WINDOWS[name]).to_pydict()
        dynamic = dict(
            zip(table["id"], zip(table["gzd"], table["mgrs_10km"], strict=True), strict=True)
        )
        shared = set(published) & set(dynamic)
        assert shared
        assert {k: published[k] for k in shared} == {k: dynamic[k] for k in shared}

    def test_geometry_and_chip_grid(self, name: str) -> None:
        bounds = WINDOWS[name]
        published = _in_window(_published(name), bounds)
        dynamic = _in_window(_dynamic(bounds), bounds)
        for cell_id in set(published) & set(dynamic):
            pub, dyn = _utm(cell_id, published[cell_id]), _utm(cell_id, dynamic[cell_id])
            distance = shapely.hausdorff_distance(pub, dyn, densify=0.25)
            if _area_pct(cell_id, dynamic[cell_id]) >= FULL_PCT:
                assert distance <= TOL_M, cell_id
                assert _grid(cell_id, published[cell_id]) == _grid(cell_id, dynamic[cell_id])
            elif dynamic[cell_id].bounds[3] > 84 - 1e-6:
                assert distance <= TOP_OF_X_TOL_M, cell_id
            else:
                assert distance <= EDGE_TOL_M, cell_id


class TestSourceDefect:
    """v0.2's file for 33C has Swedish 33W cells under 33C ids; the dynamic grid does not."""

    BOUNDS = (16.35, 64.60, 16.42, 64.64)

    def test_cells_get_their_own_gzd(self) -> None:
        published = _in_window(_published("source_defect_33W"), self.BOUNDS)
        dynamic = _in_window(_dynamic(self.BOUNDS), self.BOUNDS)
        assert {k[4:7] for k in published} == {"33C"}
        assert {k.replace("ftw-33C", "ftw-33W") for k in published} == set(dynamic)
        for cell_id, geom in published.items():
            corrected = cell_id.replace("ftw-33C", "ftw-33W")
            distance = shapely.hausdorff_distance(
                _utm(corrected, geom), _utm(corrected, dynamic[corrected]), densify=0.25
            )
            assert distance <= TOL_M, cell_id

    def test_remote_chips_have_the_wrong_gzd(self, monkeypatch) -> None:
        # The misplaced cells are single-part, so drop_stray_parts leaves them as they are.
        monkeypatch.setattr(field_stats, "configure_source_coop_s3", lambda _conn: None)
        remote = _fetch(str(FIXTURES / "source_defect_33W.parquet"), self.BOUNDS, 2.0)
        dynamic = _fetch(field_stats.DYNAMIC_GRID_SOURCE, self.BOUNDS, 2.0)
        assert remote
        assert all(k.startswith("ftw-33CWM") for k in remote)
        assert {k.replace("ftw-33C", "ftw-33W") for k in remote} == set(dynamic)


def _crosses_band_line(geom: shapely.Geometry) -> bool:
    _, south, _, north = geom.bounds
    return any(south < -80 + 8 * i < north for i in range(1, 20))


def _fetch(source: str, bounds: tuple, km_size: float) -> dict[str, shapely.Geometry]:
    """The chips _fetch_grid_cells keeps over ``bounds``, with the minimum chip area filter."""
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    field_stats._fetch_grid_cells(con, source, bounds, km_size, field_stats.DEFAULT_MIN_CHIP_AREA)
    field_stats._drop_undersized_chips(
        con, "geometry", field_stats.DEFAULT_MIN_CHIP_AREA, km_size, is_geographic=True
    )
    rows = con.execute("SELECT id, ST_AsWKB(geometry) FROM grid_table").fetchall()
    return {cell_id: shapely.from_wkb(bytes(wkb)) for cell_id, wkb in rows}


class TestFetchGridCells:
    """grid_source='dynamic' gives the same chips as the remote grid, cut and joined alike."""

    @pytest.mark.parametrize(
        ("name", "km_size"),
        [
            ("mid_latitude_33U", 2.0),
            ("mid_latitude_33U", 0.5),
            ("mid_latitude_33U", 5),
            ("zone_and_band_edge_32U_33U", 2.0),
            ("zone_and_band_edge_32U_33U", 1),
            ("southern_19H", 0.1),
        ],
    )
    def test_same_chips_as_remote(self, name: str, km_size: float, monkeypatch) -> None:
        monkeypatch.setattr(field_stats, "configure_source_coop_s3", lambda _conn: None)
        bounds = WINDOWS[name]
        remote = _fetch(str(FIXTURES / f"{name}.parquet"), bounds, km_size)
        dynamic = _fetch(field_stats.DYNAMIC_GRID_SOURCE, bounds, km_size)
        assert remote
        assert set(remote) == set(dynamic)
        for cell_id, geom in remote.items():
            pub, dyn = _utm(cell_id, geom), _utm(cell_id, dynamic[cell_id])
            assert _grid(cell_id, geom) == _grid(cell_id, dynamic[cell_id])
            if _crosses_band_line(dynamic[cell_id]):
                # Joining v0.2's band pieces leaves zero-width spikes in some rings,
                # where the source drops 1 km pieces on the line; the area agrees.
                assert shapely.symmetric_difference(pub, dyn).area < 1.0, cell_id
            else:
                assert shapely.hausdorff_distance(pub, dyn, densify=0.25) <= TOL_M, cell_id

    def test_band_line_chips_are_joined(self) -> None:
        chips = _fetch(field_stats.DYNAMIC_GRID_SOURCE, (15.0, 47.99, 15.05, 48.01), 2.0)
        assert "ftw-33TWP0016" in chips
        assert "ftw-33UWP0016" not in chips
        assert _grid("ftw-33TWP0016", chips["ftw-33TWP0016"])[1:] == (200, 200)


@pytest.mark.parametrize("source", ["dynamic", " Dynamic "])
def test_add_field_stats_with_dynamic_grid(tmp_path: Path, source: str) -> None:
    import geopandas as gpd
    import geoparquet_io as gpio

    field = shapely.box(16.31, 48.16, 16.33, 48.17)
    fields = tmp_path / "fields.parquet"
    gpd.GeoDataFrame({"fid": [1]}, geometry=[field], crs="EPSG:4326").to_parquet(fields)
    gpio.read(str(fields)).add_bbox().write(str(fields))
    result = field_stats.add_field_stats(
        fields_file=fields,
        output_file=tmp_path / "chips.parquet",
        grid_source=source,
        min_coverage=1.0,
        min_chip_area=99.5,
    )
    con = duckdb.connect()
    ids = [r[0] for r in con.execute(f"SELECT id FROM '{result.output_path}'").fetchall()]
    assert ids
    assert all(i.startswith("ftw-33U") for i in ids)
    assert result.total_cells == len(ids)
