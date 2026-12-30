"""Tests for dropping the fields the instance mask cannot show (api/hidden_fields.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import box

from ftw_dataset_tools.api import hidden_fields
from ftw_dataset_tools.api.masks import PAINT_ORDER

if TYPE_CHECKING:
    from pathlib import Path

HOST = box(0, 0, 10, 10)
SLIVER = box(4, 4, 4.5, 4.2)  # inside HOST


def _write(tmp_path: Path, rows: list[tuple[str, object]], **columns: list) -> Path:
    path = tmp_path / "fields.parquet"
    gpd.GeoDataFrame(
        {"id": [fid for fid, _ in rows], **columns},
        geometry=[shape for _, shape in rows],
        crs="EPSG:4326",
    ).to_parquet(path, write_covering_bbox=True)
    return path


def _ids(path: Path) -> list[str]:
    return pq.read_table(path, columns=["id"]).column("id").to_pylist()


class TestFindHiddenFields:
    def test_duplicate_pair_keeps_the_one_burned_last(self, tmp_path: Path) -> None:
        # Equal areas tie on id: "b" paints over "a", so "a" can't show.
        path = _write(tmp_path, [("a", HOST), ("b", HOST), ("c", box(20, 0, 30, 10))])
        assert hidden_fields.find_hidden_fields(path) == [0]

    def test_exact_duplicate_group_keeps_only_the_last(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [("a", HOST), ("b", HOST), ("c", HOST)])
        assert hidden_fields.find_hidden_fields(path) == [0, 1]

    def test_duplicates_keep_the_higher_id_whatever_the_row_order(self, tmp_path: Path) -> None:
        """Ties go by id, with or without a crop column; the rows' order never counts."""
        for ids in (["a", "b"], ["b", "a"]):
            path = _write(tmp_path, [(ids[0], HOST), (ids[1], HOST)], crop=["wheat", "maize"])
            expected = [ids.index("a")]
            assert hidden_fields.find_hidden_fields(path) == expected
            assert hidden_fields.find_hidden_fields(path, crop_column="crop") == expected

    def test_without_ids_duplicates_tie_on_the_crop(self, tmp_path: Path) -> None:
        path = tmp_path / "fields.parquet"
        gpd.GeoDataFrame(
            {"crop": ["wheat", "maize"]}, geometry=[HOST, HOST], crs="EPSG:4326"
        ).to_parquet(path)
        assert hidden_fields.find_hidden_fields(path, crop_column="crop") == [1]

    @pytest.mark.parametrize("sliver_first", [True, False])
    def test_nested_sliver_shows_over_its_host_whatever_the_row_order(
        self, tmp_path: Path, sliver_first: bool
    ) -> None:
        """Larger fields are burned first, so the sliver paints over the host and stays."""
        rows = [("sliver", SLIVER), ("host", HOST)]
        path = _write(tmp_path, rows if sliver_first else rows[::-1])
        assert hidden_fields.find_hidden_fields(path) == []

    def test_partial_overlap_stays(self, tmp_path: Path) -> None:
        # 40% of the first field lies under the second.
        path = _write(tmp_path, [("a", HOST), ("b", box(6, 0, 16, 10))])
        assert hidden_fields.find_hidden_fields(path) == []

    def test_covered_by_several_later_fields_together(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path, [("big", HOST), ("west", box(0, 0, 5, 10)), ("east", box(5, 0, 10, 10))]
        )
        assert hidden_fields.find_hidden_fields(path) == [0]

    def test_share_is_the_threshold(self, tmp_path: Path) -> None:
        # 90% of the first field lies under the second.
        path = _write(tmp_path, [("a", HOST), ("b", box(1, 0, 11, 10))])
        assert hidden_fields.find_hidden_fields(path) == []
        assert hidden_fields.find_hidden_fields(path, share=0.9) == [0]

    def test_a_dropped_field_hides_nothing(self, tmp_path: Path) -> None:
        """Only fields that are kept and burned later count as cover."""
        # "b" is hidden under "c" (96%), so it is dropped; "a" lay only under the part
        # of "b" that "c" leaves uncovered, so "a" shows once "b" is gone.
        path = _write(
            tmp_path,
            [("a", box(1, 9.7, 2, 9.9)), ("b", HOST), ("c", box(0, 0, 10, 9.6))],
        )
        assert hidden_fields.find_hidden_fields(path) == [1]

    def test_touching_fields_stay(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [("a", HOST), ("b", box(10, 0, 20, 10)), ("c", box(0, 10, 10, 20))])
        assert hidden_fields.find_hidden_fields(path) == []

    def test_null_geometries_are_ignored(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [("a", None), ("b", HOST), ("c", HOST)])
        assert hidden_fields.find_hidden_fields(path) == [1]

    def test_exact_duplicates_at_share_one(self, tmp_path: Path) -> None:
        """Area rounding must not keep a duplicate when every bit of it is covered."""
        rng = np.random.default_rng(1)
        rows = []
        for k in range(30):
            ring = rng.uniform(0, 1, (7, 2)) * 0.01 + [k * 0.02, 45.0]
            shape = shapely.convex_hull(shapely.multipoints(ring))
            rows += [(f"{k}a", shape), (f"{k}b", shape)]
        path = _write(tmp_path, rows)
        assert hidden_fields.find_hidden_fields(path, share=1.0) == list(range(0, 60, 2))

    def test_invalid_field_is_judged_by_its_valid_shape(self, tmp_path: Path) -> None:
        bow_tie = shapely.from_wkt("POLYGON ((0 0, 10 10, 10 0, 0 10, 0 0))")
        # Its repaired shape has half the host's area, so it is burned last and shows.
        for rows in ([("bow", bow_tie), ("host", HOST)], [("host", HOST), ("bow", bow_tie)]):
            assert hidden_fields.find_hidden_fields(_write(tmp_path, rows)) == []

    def test_many_chunks_and_row_groups(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(hidden_fields, "_CHUNK", 3)
        rows = []
        for k in range(10):
            cell = box(k * 20, 0, k * 20 + 10, 10)
            rows += [(f"{k}a", cell), (f"{k}b", cell)]
        path = tmp_path / "fields.parquet"
        gpd.GeoDataFrame(
            {"id": [fid for fid, _ in rows]}, geometry=[s for _, s in rows], crs="EPSG:4326"
        ).to_parquet(path, row_group_size=3)
        dst = tmp_path / "out.parquet"
        result = hidden_fields.drop_hidden_fields(path, dst)
        assert result.dropped == 10
        assert _ids(dst) == [f"{k}b" for k in range(10)]

    def test_unknown_crop_column_is_an_error(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [("a", HOST), ("b", HOST)])
        with pytest.raises(hidden_fields.HiddenFieldsError, match="Cannot rank"):
            hidden_fields.find_hidden_fields(path, crop_column="crop")


class TestDropHiddenFields:
    def test_writes_the_rest_in_order_and_records_the_count(self, tmp_path: Path) -> None:
        src = _write(
            tmp_path,
            [("sliver", SLIVER), ("a", HOST), ("b", HOST), ("far", box(20, 0, 30, 10))],
            crop=["x", "y", "z", "w"],
        )
        dst = tmp_path / "out.parquet"

        result = hidden_fields.drop_hidden_fields(src, dst)

        assert (result.rows_in, result.dropped) == (4, 1)
        assert result.dropped_ids == ["a"]
        assert _ids(dst) == ["sliver", "b", "far"]
        assert pq.read_schema(dst).metadata[b"geo"] == pq.read_schema(src).metadata[b"geo"]
        assert hidden_fields.recorded(dst) == {
            "dropped": 1,
            "share": 0.95,
            "crop_column": None,
            "rows_in": 4,
            "paint_order": PAINT_ORDER,
        }
        assert hidden_fields.recorded(src) is None
        # pandas' range index follows the rows left.
        assert gpd.read_parquet(dst)["crop"].tolist() == ["x", "z", "w"]

    def test_in_place_and_nothing_hidden(self, tmp_path: Path) -> None:
        path = _write(tmp_path, [("a", HOST), ("b", box(20, 0, 30, 10))])
        result = hidden_fields.drop_hidden_fields(path, path)
        assert result.dropped == 0
        assert _ids(path) == ["a", "b"]
        assert hidden_fields.recorded(path) == {
            "dropped": 0,
            "share": 0.95,
            "crop_column": None,
            "rows_in": 2,
            "paint_order": PAINT_ORDER,
        }

    def test_logs_the_summary(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        path = _write(tmp_path, [("a", HOST), ("b", HOST)])
        with caplog.at_level("INFO"):
            hidden_fields.drop_hidden_fields(path, tmp_path / "out.parquet")
        assert "Dropped 1 of 2 fields with at least 95% of their area" in caplog.text
