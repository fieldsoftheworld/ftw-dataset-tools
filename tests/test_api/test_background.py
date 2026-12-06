"""Tests for background chip candidates, on a small synthetic coast (no network).

The world, in km east and north of a corner of UTM zone 33N:

* country AAA (the region) is land west of x = 9.5 and south of y = 5.5, split into
  two level-2 units at y = 3;
* country CCC is land west of x = 9.5 north of y = 5.5;
* country BBB is land east of x = 16;
* the grid is 2 km cells for x in 0-24 and y in 0-6 (three rows).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import geoparquet_io as gpio
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

from ftw_dataset_tools.api import background
from ftw_dataset_tools.api.background import (
    BackgroundError,
    RegionUnits,
    candidates_summary,
    classify,
    find_background_candidates,
)
from ftw_dataset_tools.api.config import ClassFilter, ClassFilterError
from ftw_dataset_tools.api.geo import ensure_spatial_loaded, write_geoparquet

if TYPE_CHECKING:
    from pathlib import Path

UTM = "EPSG:32633"
X0, Y0 = 500_000, 5_400_000
KM = 1000


def utm_box(x0: float, y0: float, x1: float, y1: float):
    """A box given in km from the corner, in UTM metres."""
    return box(X0 + x0 * KM, Y0 + y0 * KM, X0 + x1 * KM, Y0 + y1 * KM)


def cell_id(e: int, n: int) -> str:
    return f"ftw-33UXQ{e:02d}{n:02d}"


def cell(e: int, n: int):
    return utm_box(e, n, e + 2, n + 2)


# (iso3, gaul1_code, gaul2_code, geometry in UTM)
UNITS = [
    ("AAA", 1, 11, utm_box(-20, -20, 9.5, 3)),
    ("AAA", 1, 12, utm_box(-20, 3, 9.5, 5.5)),
    ("CCC", 3, 31, utm_box(-20, 5.5, 9.5, 30)),
    ("BBB", 2, 21, utm_box(16, -20, 40, 30)),
]


def write_gaul(path: Path, units: list[tuple] = UNITS) -> Path:
    """A GAUL-shaped GeoParquet in lon/lat with a float bbox struct."""
    geoms = gpd.GeoSeries([u[3] for u in units], crs=UTM).to_crs(4326)
    con = duckdb.connect()
    ensure_spatial_loaded(con)
    rows = ", ".join(
        f"('{iso}', {g1}, {g2}, ST_GeomFromText('{geom.wkt}'))"
        for (iso, g1, g2, _), geom in zip(units, geoms, strict=True)
    )
    con.execute(f"""
        CREATE TABLE gaul AS SELECT iso3_code, gaul1_code, gaul2_code, geometry,
            {{'xmin': ST_XMin(geometry)::FLOAT, 'ymin': ST_YMin(geometry)::FLOAT,
              'xmax': ST_XMax(geometry)::FLOAT, 'ymax': ST_YMax(geometry)::FLOAT}}
              AS geometry_bbox
        FROM (VALUES {rows}) AS t(iso3_code, gaul1_code, gaul2_code, geometry)""")
    write_geoparquet(path, conn=con, query="SELECT * FROM gaul")
    con.close()
    return path


def write_grid(path: Path) -> Path:
    """A stand-in for the remote FTW grid: 2 km cells for x 0-24, y 0-6, with bbox."""
    keys = [(e, n) for e in range(0, 24, 2) for n in (0, 2, 4)]
    gdf = gpd.GeoDataFrame(
        {"gzd": "33U", "mgrs_10km": "33UXQ00", "id": [cell_id(e, n) for e, n in keys]},
        geometry=[cell(e, n) for e, n in keys],
        crs=UTM,
    ).to_crs(4326)
    gdf.to_parquet(path)
    gpio.read(str(path)).add_bbox().write(str(path))
    return path


# Row 0: a wheat field in cell 0, forest over a quarter of cell 2, nothing in cell 4,
# wheat and forest in cell 6. Row 2: wheat in every land cell and in the coastal cell 8.
FIELDS = [
    ("wheat", utm_box(0.5, 0.5, 1.5, 1.5)),
    ("forest", utm_box(2, 0, 3, 1)),
    ("wheat", utm_box(6.5, 0.5, 7, 1)),
    ("forest", utm_box(7, 1, 7.5, 1.5)),
    *[("wheat", utm_box(e + 0.5, 2.5, e + 1.5, 3.5)) for e in (0, 2, 4, 6, 8)],
]


def write_fields(path: Path, fields: list[tuple] = FIELDS, crs: str = UTM) -> Path:
    gdf = gpd.GeoDataFrame(
        {"crop": [c for c, _ in fields]},
        geometry=[g for _, g in fields],
        crs=UTM,
    ).to_crs(crs)
    gdf.to_parquet(path)
    return path


def write_filter(path: Path) -> ClassFilter:
    path.write_text(yaml.safe_dump({"column": "crop", "include": ["wheat"], "exclude": ["forest"]}))
    return ClassFilter.from_file(path)


@pytest.fixture(autouse=True)
def local_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in grid and GAUL layer are local files, so S3 setup is not needed."""
    from ftw_dataset_tools.api import field_stats

    monkeypatch.setattr(field_stats, "configure_source_coop_s3", lambda _conn: None)


@pytest.fixture
def world(tmp_path: Path) -> dict:
    return {
        "gaul_source": str(write_gaul(tmp_path / "gaul.parquet")),
        "grid_source": str(write_grid(tmp_path / "grid.parquet")),
    }


def read(path: Path) -> dict[str, dict]:
    frame = gpd.read_parquet(path)
    return (
        frame.set_index("id").drop(columns=["geometry", "bbox"], errors="ignore").to_dict("index")
    )


class TestRegionUnits:
    def test_parses_iso3_and_gaul_codes(self) -> None:
        units = RegionUnits.parse(["AUT", "gaul1:12", "gaul2:345", " DEU ", "AUT"])
        assert units == RegionUnits(iso3=("AUT", "DEU"), gaul1=(12,), gaul2=(345,))

    @pytest.mark.parametrize("spec", ["Austria", "gaul3:1", "gaul1:x", "AU"])
    def test_rejects_other_forms(self, spec: str) -> None:
        with pytest.raises(BackgroundError, match="not an ISO3 code"):
            RegionUnits.parse([spec])

    def test_needs_a_unit(self) -> None:
        with pytest.raises(BackgroundError, match="at least one"):
            RegionUnits.parse([])


def test_classify_by_land_share() -> None:
    shares = np.array([1.0, 0.99, 0.989, 0.01, 0.0])
    assert list(classify(shares)) == ["land", "land", "coastal", "coastal", "ocean"]


class TestFindBackgroundCandidates:
    def test_candidates_classes_and_coverage(self, tmp_path: Path, world: dict) -> None:
        cf = write_filter(tmp_path / "filter.yaml")
        fields = write_fields(tmp_path / "fields.parquet")

        result = find_background_candidates(
            fields, ["AAA"], tmp_path / "out.parquet", class_filter=cf, band_km=5, **world
        )

        rows = read(result.output_path)
        assert sorted(rows) == sorted(
            [
                cell_id(2, 0),  # forest only: the class filter drops it
                cell_id(4, 0),
                cell_id(8, 0),
                cell_id(10, 0),
                cell_id(10, 2),
                cell_id(10, 4),
            ]
        )
        assert rows[cell_id(2, 0)]["background_class"] == "land"
        assert rows[cell_id(2, 0)]["source_polygons"] == 1
        assert rows[cell_id(2, 0)]["unfiltered_coverage_pct"] == pytest.approx(25, abs=0.01)
        assert rows[cell_id(4, 0)]["source_polygons"] == 0
        assert rows[cell_id(8, 0)]["background_class"] == "coastal"
        assert rows[cell_id(8, 0)]["land_pct"] == pytest.approx(75, abs=0.5)
        ocean = rows[cell_id(10, 0)]
        assert ocean["background_class"] == "ocean"
        assert ocean["land_pct"] == 0
        assert ocean["distance_to_land_km"] == pytest.approx(0.5, abs=0.02)
        assert result.candidates == {"land": 2, "coastal": 1, "ocean": 3}
        assert result.class_filter_catch == 1
        assert result.with_field == 7

    def test_region_cells_hold_every_cell_in_the_region(self, tmp_path: Path, world: dict) -> None:
        cf = write_filter(tmp_path / "filter.yaml")
        fields = write_fields(tmp_path / "fields.parquet")
        cells = tmp_path / "sub" / "cells.parquet"

        result = find_background_candidates(
            fields,
            ["AAA"],
            tmp_path / "out.parquet",
            class_filter=cf,
            band_km=5,
            region_cells_file=cells,
            **world,
        )

        frame = pd.read_parquet(cells)
        assert list(frame.columns) == ["id"]
        region = frame["id"]
        assert region.is_unique
        assert len(region) == result.with_field + result.total == 13
        assert set(read(result.output_path)) < set(region)

    def test_excludes_straddlers_and_cells_past_the_halfway_line(
        self, tmp_path: Path, world: dict
    ) -> None:
        fields = write_fields(tmp_path / "fields.parquet")

        result = find_background_candidates(
            fields, ["AAA"], tmp_path / "out.parquet", band_km=5, **world
        )

        ids = set(read(result.output_path))
        # Row 4 on land straddles CCC; cell 12 is nearer BBB (3 km) than AAA (3.5 km).
        assert not ids & {cell_id(e, 4) for e in (0, 2, 4, 6, 8)}
        assert cell_id(12, 0) not in ids
        assert result.straddlers == 5
        assert result.beyond_median == 3

    def test_band_width(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")

        result = find_background_candidates(
            fields, ["AAA"], tmp_path / "out.parquet", band_km=1, **world
        )

        # Ocean cell centres are 1.5 km offshore, outside a 1 km band.
        assert result.candidates["ocean"] == 0
        assert result.beyond_median == 0

    def test_without_class_filter_every_polygon_is_a_field(
        self, tmp_path: Path, world: dict
    ) -> None:
        fields = write_fields(tmp_path / "fields.parquet", crs="EPSG:4326")

        result = find_background_candidates(
            fields, ["AAA"], tmp_path / "out.parquet", band_km=2, **world
        )

        ids = set(read(result.output_path))
        assert cell_id(2, 0) not in ids
        assert cell_id(4, 0) in ids
        assert result.class_filter_catch == 0

    def test_regional_unit_excludes_the_rest_of_the_country(
        self, tmp_path: Path, world: dict
    ) -> None:
        fields = write_fields(tmp_path / "fields.parquet")

        result = find_background_candidates(
            fields, ["gaul2:11"], tmp_path / "out.parquet", band_km=2, **world
        )

        # Rows 2 and 4 on land overlap unit 12, north of y = 3.
        ids = set(read(result.output_path))
        assert {cell_id(4, 0), cell_id(8, 0), cell_id(10, 0)} <= ids
        assert not ids & {cell_id(e, n) for e in (0, 2, 4, 6, 8) for n in (2, 4)}

    def test_writes_lon_lat_geoparquet(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")

        result = find_background_candidates(fields, ["AAA"], tmp_path / "out.parquet", **world)

        frame = gpd.read_parquet(result.output_path)
        assert frame.crs.equals("OGC:CRS84")
        assert list(frame["id"]) == sorted(frame["id"])
        assert set(background.CANDIDATE_COLUMNS) <= set(frame.columns)
        assert "Background candidates:" in candidates_summary(result)

    def test_unknown_unit(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")
        with pytest.raises(BackgroundError, match="gaul2:99"):
            find_background_candidates(
                fields, ["AAA", "gaul2:99"], tmp_path / "out.parquet", **world
            )

    def test_missing_fields_file(self, tmp_path: Path, world: dict) -> None:
        with pytest.raises(BackgroundError, match="not found"):
            find_background_candidates(
                tmp_path / "none.parquet", ["AAA"], tmp_path / "out.parquet", **world
            )

    def test_negative_band(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")
        with pytest.raises(BackgroundError, match="at least 0"):
            find_background_candidates(
                fields, ["AAA"], tmp_path / "out.parquet", band_km=-1, **world
            )

    def test_class_filter_must_cover_the_data(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet", [("rye", utm_box(0, 0, 1, 1))])
        cf = write_filter(tmp_path / "filter.yaml")
        with pytest.raises(ClassFilterError, match="rye"):
            find_background_candidates(
                fields, ["AAA"], tmp_path / "out.parquet", class_filter=cf, **world
            )


def test_polygons_with_a_null_class_are_background(tmp_path: Path, world: dict) -> None:
    # Only polygon in cell 4 has no class: NULL classes are background, as in the masks.
    fields = write_fields(tmp_path / "fields.parquet", [*FIELDS, (None, utm_box(4.5, 0.5, 5, 1))])
    cf = write_filter(tmp_path / "filter.yaml")

    result = find_background_candidates(
        fields, ["AAA"], tmp_path / "out.parquet", class_filter=cf, **world
    )

    rows = read(result.output_path)
    assert rows[cell_id(4, 0)]["source_polygons"] == 1
    assert result.with_field == 7


def test_iso3_codes_in_any_case(tmp_path: Path, world: dict) -> None:
    assert RegionUnits.parse(["aut", "xJK"]).iso3 == ("AUT", "xJK")
    fields = write_fields(tmp_path / "fields.parquet")

    result = find_background_candidates(fields, ["aaa"], tmp_path / "out.parquet", **world)

    assert result.total > 0


def test_fields_in_another_projected_crs(tmp_path: Path, world: dict) -> None:
    cf = write_filter(tmp_path / "filter.yaml")
    fields = write_fields(tmp_path / "fields.parquet", crs="EPSG:31287")

    result = find_background_candidates(
        fields, ["AAA"], tmp_path / "out.parquet", class_filter=cf, band_km=5, **world
    )

    rows = read(result.output_path)
    assert result.candidates == {"land": 2, "coastal": 1, "ocean": 3}
    assert rows[cell_id(2, 0)]["unfiltered_coverage_pct"] == pytest.approx(25, abs=0.05)


def test_cell_touching_other_land_along_an_edge_is_kept() -> None:
    region = background.Region(
        own=background._polygon_parts(np.array([box(0, 0, 10_000, 10_000)])),
        other=background._polygon_parts(np.array([box(10_000, 0, 20_000, 10_000)])),
        crs=None,
        bounds=(0, 0, 1, 1),
    )
    cells = np.array([box(8_000, 0, 10_000, 2_000), box(9_000, 2_000, 11_000, 4_000)])

    placed = background.place_cells(cells, region, band_km=2)

    assert list(placed["straddles"]) == [False, True]
    assert list(placed["kept"]) == [True, False]


class TestDistanceToField:
    def test_distance_to_the_nearest_polygon(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")
        cf = write_filter(tmp_path / "filter.yaml")

        result = find_background_candidates(
            fields, ["AAA"], tmp_path / "out.parquet", class_filter=cf, band_km=5, **world
        )

        rows = read(result.output_path)
        # Cell centre to the nearest field's bbox centre: cell 4 (5, 1) to the wheat at
        # (6.75, 0.75); ocean cell 10 (11, 1) to the wheat of row 2 at (9, 3). Cell 2
        # holds forest.
        assert rows[cell_id(4, 0)]["distance_to_field_km"] == pytest.approx(1.768, abs=0.01)
        assert rows[cell_id(2, 0)]["distance_to_field_km"] == 0
        assert rows[cell_id(10, 0)]["distance_to_field_km"] == pytest.approx(2.828, abs=0.01)
        assert result.far_land == 0

    def test_counts_land_far_from_any_polygon(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet", [("wheat", utm_box(-41, 0, -40, 1))])

        result = find_background_candidates(fields, ["AAA"], tmp_path / "out.parquet", **world)

        assert result.far_land == result.candidates["land"] > 0
        assert "land candidates lie over 20 km from any polygon" in candidates_summary(result)


class TestExcludeUnits:
    def test_excluded_unit_counts_as_other_land(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")

        result = find_background_candidates(
            fields, ["AAA"], tmp_path / "out.parquet", exclude_units=["gaul2:12"], **world
        )

        ids = set(read(result.output_path))
        assert cell_id(4, 0) in ids
        assert not ids & {cell_id(e, n) for e in (0, 2, 4, 6, 8) for n in (2, 4)}

    def test_excluded_unit_must_be_in_the_region(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")
        with pytest.raises(BackgroundError, match="not part of the region: gaul2:21"):
            find_background_candidates(
                fields, ["AAA"], tmp_path / "o.parquet", exclude_units=["gaul2:21"], **world
            )

    def test_cannot_exclude_the_whole_region(self, tmp_path: Path, world: dict) -> None:
        fields = write_fields(tmp_path / "fields.parquet")
        with pytest.raises(BackgroundError, match="whole region"):
            find_background_candidates(
                fields, ["gaul2:11"], tmp_path / "o.parquet", exclude_units=["AAA"], **world
            )


def test_region_across_the_antimeridian_is_refused(tmp_path: Path) -> None:
    from shapely.geometry import MultiPolygon

    fiji = MultiPolygon([box(179.5, -17, 180, -16), box(-180, -17, -179.5, -16)])
    gaul = tmp_path / "gaul.parquet"
    con = duckdb.connect()
    ensure_spatial_loaded(con)
    con.execute(f"""
        CREATE TABLE gaul AS SELECT 'FJI' AS iso3_code, 1 AS gaul1_code, 2 AS gaul2_code,
            ST_GeomFromText('{fiji.wkt}') AS geometry""")
    con.execute("""
        CREATE TABLE g2 AS SELECT *, {'xmin': ST_XMin(geometry)::FLOAT,
            'ymin': ST_YMin(geometry)::FLOAT, 'xmax': ST_XMax(geometry)::FLOAT,
            'ymax': ST_YMax(geometry)::FLOAT} AS geometry_bbox FROM gaul""")
    write_geoparquet(gaul, conn=con, query="SELECT * FROM g2")
    fields = write_fields(tmp_path / "fields.parquet")

    with pytest.raises(BackgroundError, match="antimeridian"):
        find_background_candidates(
            fields, ["FJI"], tmp_path / "o.parquet", gaul_source=str(gaul), grid_source="none"
        )


def test_land_counts_as_far_when_the_fields_file_is_empty(
    tmp_path: Path, world: dict, caplog: pytest.LogCaptureFixture
) -> None:
    fields = write_fields(tmp_path / "fields.parquet", [])

    result = find_background_candidates(fields, ["AAA"], tmp_path / "out.parquet", **world)

    assert result.far_land == result.candidates["land"] > 0
    assert "has no polygons" in caplog.text
