"""Tests for dropping the fields narrower than a width (api/field_width.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Polygon, box

from ftw_dataset_tools.api import field_width, hidden_fields

if TYPE_CHECKING:
    from pathlib import Path

# In metres (UTM 31N): a strip 1 m wide, one 2 m wide, and a 10 m square (width 5 m).
STRIP_1M = box(500_000, 5_700_000, 500_100, 5_700_001)
STRIP_2M = box(500_000, 5_700_010, 500_100, 5_700_012)
SQUARE = box(500_200, 5_700_000, 500_210, 5_700_010)


def _write(tmp_path: Path, shapes: list, crs: str = "EPSG:32631", **kwargs) -> Path:
    path = tmp_path / "fields.parquet"
    gpd.GeoDataFrame(
        {"id": [f"f{i}" for i in range(len(shapes))], "crop": ["x"] * len(shapes)},
        geometry=shapes,
        crs=crs,
    ).to_parquet(path, **kwargs)
    return path


def _ids(path: Path) -> list[str]:
    return pq.read_table(path, columns=["id"]).column("id").to_pylist()


class TestFindNarrowFields:
    def test_width_is_twice_the_area_over_the_perimeter(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [STRIP_1M, STRIP_2M, SQUARE])
        # 2 * 100 / 202 = 0.99 m; 2 * 200 / 204 = 1.96 m; 2 * 100 / 40 = 5 m.
        rows, area = field_width.find_narrow_fields(path, min_width=1.5)
        assert rows.tolist() == [0]
        assert area == pytest.approx(100)
        assert field_width.find_narrow_fields(path, min_width=2.0)[0].tolist() == [0, 1]
        assert field_width.find_narrow_fields(path, min_width=5.0)[0].tolist() == [0, 1]
        assert field_width.find_narrow_fields(path, min_width=5.01)[0].tolist() == [0, 1, 2]

    def test_lon_lat_fields_are_measured_in_metres(self, tmp_path: Path) -> None:
        """At 52 N a degree of longitude is about 69 km, not 111 km: the ellipsoid decides."""
        # About 0.9 m (north-south) by 100 m, and 1.4 m (east-west) by 100 m.
        north_south = box(5.0, 52.0, 5.0 + 100 / 68_700, 52.0 + 0.9 / 111_250)
        east_west = box(5.001, 52.0, 5.001 + 1.4 / 68_700, 52.0 + 100 / 111_250)
        wide = box(5.002, 52.0, 5.002 + 2.2 / 68_700, 52.0 + 100 / 111_250)
        path = _write(tmp_path, [north_south, east_west, wide], crs="EPSG:4326")
        assert field_width.find_narrow_fields(path, min_width=1.5)[0].tolist() == [0, 1]
        assert field_width.find_narrow_fields(path, min_width=1.0)[0].tolist() == [0]

    def test_a_field_without_a_perimeter_stays(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [None, Polygon(), STRIP_1M])
        assert field_width.find_narrow_fields(path, min_width=1.5)[0].tolist() == [2]

    def test_projected_crs_not_in_metres_is_an_error(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [box(0, 0, 3, 100)], crs="EPSG:2263")  # US survey feet
        with pytest.raises(field_width.FieldWidthError, match="not metres"):
            field_width.find_narrow_fields(path, min_width=1.5)


class TestDropNarrowFields:
    def test_writes_the_rest_in_order_and_records_the_count(self, tmp_path: Path) -> None:
        src = _write(tmp_path, [STRIP_1M, SQUARE, STRIP_2M, STRIP_1M])
        dst = tmp_path / "out.parquet"

        result = field_width.drop_narrow_fields(src, dst, min_width=1.5)

        assert (result.rows_in, result.dropped, result.dropped_ids) == (4, 2, ["f0", "f3"])
        assert _ids(dst) == ["f1", "f2"]
        assert pq.read_schema(dst).metadata[b"geo"] == pq.read_schema(src).metadata[b"geo"]
        assert field_width.recorded(dst) == {
            "dropped": 2,
            "min_width": 1.5,
            "rows_in": 4,
            "dropped_area_m2": 200.0,
        }
        assert field_width.recorded(src) is None
        # pandas' range index follows the rows left.
        assert gpd.read_parquet(dst)["id"].tolist() == ["f1", "f2"]

    def test_streams_row_groups(self, tmp_path: Path) -> None:
        shapes = [STRIP_1M if i % 3 == 0 else SQUARE for i in range(20)]
        src = _write(tmp_path, shapes, row_group_size=4)
        dst = tmp_path / "out.parquet"
        result = field_width.drop_narrow_fields(src, dst, min_width=1.5)
        assert result.dropped == 7
        assert result.dropped_ids == ["f0", "f3", "f6", "f9", "f12"]
        assert _ids(dst) == [f"f{i}" for i in range(20) if i % 3]

    def test_in_place_and_nothing_narrow(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [SQUARE, STRIP_2M])
        result = field_width.drop_narrow_fields(path, path, min_width=1.5)
        assert result.dropped == 0
        assert _ids(path) == ["f0", "f1"]
        assert field_width.recorded(path)["dropped"] == 0

    def test_the_record_survives_dropping_hidden_fields(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [STRIP_1M, SQUARE, SQUARE])
        field_width.drop_narrow_fields(path, path, min_width=1.5)
        hidden_fields.drop_hidden_fields(path, path)
        assert _ids(path) == ["f2"]
        assert field_width.recorded(path)["dropped"] == 1
        assert hidden_fields.recorded(path)["dropped"] == 1

    def test_error_leaves_no_output(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [box(0, 0, 3, 100)], crs="EPSG:2263")
        with pytest.raises(field_width.FieldWidthError):
            field_width.drop_narrow_fields(path, tmp_path / "out.parquet", min_width=1.5)
        assert not (tmp_path / "out.parquet").exists()

    def test_logs_the_summary(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        path = _write(tmp_path, [STRIP_1M, SQUARE])
        with caplog.at_level("INFO"):
            field_width.drop_narrow_fields(path, tmp_path / "out.parquet", min_width=1.5)
        assert "Dropped 1 of 2 fields narrower than 1.5 m (0.0 ha) (e.g. id f0)" in caplog.text
