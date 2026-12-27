"""Masks do not depend on the row order of the fields file (issue 196)."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from shapely.geometry import box

from ftw_dataset_tools.api import boundaries, hidden_fields
from ftw_dataset_tools.api.geo import ensure_spatial_loaded
from ftw_dataset_tools.api.masks import (
    MaskType,
    _grid_raster_geometry,
    _output_layer,
    _rasterize_mask,
)

if TYPE_CHECKING:
    from pathlib import Path

CRS_M = "EPSG:3035"
X0, Y0 = 4000000, 3000000
BOUNDS = (X0, Y0, X0 + 700, Y0 + 300)


def _rect(x: int, y: int, w: int, h: int):
    return box(X0 + x, Y0 + y, X0 + x + w, Y0 + y + h)


# (id, geometry): a small parcel inside a large one, a pair of exact duplicates under
# two ids, a small parcel nested in a duplicate pair, and a lone field.
ROWS = [
    ("10", _rect(0, 0, 200, 200)),  # large
    ("11", _rect(50, 50, 40, 40)),  # inside "10"
    ("20", _rect(250, 0, 100, 100)),  # duplicate pair
    ("21", _rect(250, 0, 100, 100)),
    ("30", _rect(250, 150, 100, 100)),  # lone
    ("40", _rect(400, 0, 200, 200)),  # large
    ("41", _rect(450, 50, 20, 20)),  # inside "40"
]


def _orders(n: int = 6) -> list[list[int]]:
    """The identity, its reverse and some shuffles of the row numbers."""
    orders = [list(range(len(ROWS))), list(reversed(range(len(ROWS))))]
    for seed in range(n):
        order = list(range(len(ROWS)))
        random.Random(seed).shuffle(order)
        orders.append(order)
    return orders


def _write(tmp_path: Path, order: list[int], name: str = "fields.parquet", **columns) -> Path:
    path = tmp_path / name
    gpd.GeoDataFrame(
        {
            "id": [ROWS[i][0] for i in order],
            **{k: [v[i] for i in order] for k, v in columns.items()},
        },
        geometry=[ROWS[i][1] for i in order],
        crs=CRS_M,
    ).to_parquet(path, write_covering_bbox=True)
    return path


def _burn(fields: Path, lines: Path, mask_type: MaskType, crop_column: str | None = None):
    conn = duckdb.connect(":memory:")
    ensure_spatial_loaded(conn)
    transform, width, height = _grid_raster_geometry(
        bounds=BOUNDS, crs=CRS.from_epsg(3035), resolution=5.0
    )
    return _rasterize_mask(
        conn=conn,
        boundaries_path=fields,
        boundary_lines_path=lines,
        boundaries_geom_col="geometry",
        boundary_lines_geom_col="geometry",
        bounds=BOUNDS,
        transform=transform,
        width=width,
        height=height,
        mask_type=mask_type,
        background_class_value=0,
        id_col="id" if mask_type == MaskType.INSTANCE else None,
        crop_column=crop_column,
    )


def _lines(fields: Path, tmp_path: Path) -> Path:
    result = boundaries.create_boundaries(fields, output_dir=tmp_path / "lines")
    return result.files_processed[0].output_path


def _dropped_ids(tmp_path: Path, order: list[int], **kwargs) -> set[str]:
    src = _write(tmp_path, order, **kwargs.pop("columns", {}))
    dst = tmp_path / "kept.parquet"
    hidden_fields.drop_hidden_fields(src, dst, share=0.9, **kwargs)
    kept = set(gpd.read_parquet(dst)["id"])
    return {fid for fid, _ in ROWS} - kept


class TestInstanceMask:
    @pytest.mark.parametrize("crop", [False, True])
    def test_shuffled_fields_give_the_same_mask(self, tmp_path: Path, crop: bool) -> None:
        crops = {"crop": ["wheat", "maize", "wheat", "maize", "rye", "wheat", "maize"]}
        masks = []
        for k, order in enumerate(_orders()):
            work = tmp_path / str(k)
            work.mkdir()
            fields = _write(work, order, **(crops if crop else {}))
            masks.append(
                _burn(fields, _lines(fields, work), MaskType.INSTANCE, "crop" if crop else None)
            )
        for mask in masks[1:]:
            np.testing.assert_array_equal(mask, masks[0])

    def test_small_parcel_in_a_large_one_shows_on_top(self, tmp_path: Path) -> None:
        # The large parcel comes last in this file, so file order would hide the small one.
        fields = _write(tmp_path, [1, 0, 3, 2, 4, 6, 5])
        mask = _burn(fields, _lines(fields, tmp_path), MaskType.INSTANCE)
        # pixel (row, col) at 5 m: the small parcel "11" spans x 50-90, y 50-90 from the origin
        assert mask[300 // 5 - 14, 14] == 11
        assert mask[300 // 5 - 30, 5] == 10

    def test_exact_duplicates_show_the_higher_id(self, tmp_path: Path) -> None:
        for k, order in enumerate([[2, 3], [3, 2]]):
            work = tmp_path / str(k)
            work.mkdir()
            fields = _write(work, order)
            mask = _burn(fields, _lines(fields, work), MaskType.INSTANCE)
            assert mask[300 // 5 - 10, 260 // 5] == 21


class TestHiddenFields:
    def test_dropped_fields_do_not_depend_on_row_order(self, tmp_path: Path) -> None:
        dropped = []
        for k, order in enumerate(_orders()):
            work = tmp_path / str(k)
            work.mkdir()
            dropped.append(_dropped_ids(work, order))
        assert dropped[0] == {"20"}  # the duplicate burned first; nothing nested is dropped
        assert all(d == dropped[0] for d in dropped)

    def test_dropped_fields_with_a_crop_column_do_not_depend_on_row_order(
        self, tmp_path: Path
    ) -> None:
        crops = {"crop": ["wheat", "maize", "wheat", "maize", "rye", "wheat", "maize"]}
        dropped = []
        for k, order in enumerate(_orders()):
            work = tmp_path / str(k)
            work.mkdir()
            dropped.append(_dropped_ids(work, order, columns=crops, crop_column="crop"))
        assert all(d == dropped[0] for d in dropped)

    @pytest.mark.parametrize(
        "mask_type",
        [
            MaskType.SEMANTIC_2_CLASS,
            MaskType.SEMANTIC_3_CLASS,
            MaskType.DECODE_BOUNDARY,
            MaskType.DECODE_DISTANCE,
        ],
    )
    def test_semantic_and_decode_masks_do_not_depend_on_row_order(
        self, tmp_path: Path, mask_type: MaskType
    ) -> None:
        masks = []
        for k, order in enumerate(_orders()):
            work = tmp_path / str(k)
            work.mkdir()
            src = _write(work, order)
            kept = work / "kept.parquet"
            hidden_fields.drop_hidden_fields(src, kept, share=0.9)
            lines = _lines(kept, work)
            source_type = (
                MaskType.SEMANTIC_3_CLASS
                if mask_type == MaskType.SEMANTIC_3_CLASS
                else MaskType.SEMANTIC_2_CLASS
            )
            source = _burn(kept, lines, source_type)
            masks.append(_output_layer(mask_type, source, None)[0])
        for mask in masks[1:]:
            np.testing.assert_array_equal(mask, masks[0])


def _write_rows(tmp_path: Path, rows: list[tuple[str, object]]) -> Path:
    path = tmp_path / "fields.parquet"
    gpd.GeoDataFrame(
        {"id": [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=CRS_M
    ).to_parquet(path, write_covering_bbox=True)
    return path


# A 200 m square tiled by four quarters, plus the square itself under id "99".
TILED = [
    ("99", _rect(0, 0, 200, 200)),
    ("1", _rect(0, 0, 100, 100)),
    ("2", _rect(100, 0, 100, 100)),
    ("3", _rect(0, 100, 100, 100)),
    ("4", _rect(100, 100, 100, 100)),
]


class TestCoveredAndNearDuplicate:
    @pytest.mark.parametrize("rows", [TILED, TILED[::-1]])
    def test_quarters_show_and_the_covered_field_is_dropped(
        self, tmp_path: Path, rows: list
    ) -> None:
        fields = _write_rows(tmp_path, rows)
        mask = _burn(fields, _lines(fields, tmp_path), MaskType.INSTANCE)
        assert set(np.unique(mask[mask > 0])) == {1, 2, 3, 4}
        dst = tmp_path / "kept.parquet"
        result = hidden_fields.drop_hidden_fields(fields, dst, share=0.9)
        assert result.dropped == 1
        assert set(gpd.read_parquet(dst)["id"]) == {"1", "2", "3", "4"}

    def test_near_duplicates_do_not_depend_on_row_order(self, tmp_path: Path) -> None:
        # Same outline, areas apart by float noise only: the id decides, not the noise.
        a = _rect(250, 0, 100, 100)
        b = box(X0 + 250, Y0, X0 + 350, Y0 + 100 + 1e-9)
        outputs = []
        for k, rows in enumerate([[("5", a), ("6", b)], [("6", b), ("5", a)]]):
            work = tmp_path / str(k)
            work.mkdir()
            fields = _write_rows(work, rows)
            mask = _burn(fields, _lines(fields, work), MaskType.INSTANCE)
            dst = work / "kept.parquet"
            hidden_fields.drop_hidden_fields(fields, dst, share=0.9)
            outputs.append((mask, set(gpd.read_parquet(dst)["id"])))
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        assert outputs[0][1] == outputs[1][1]
        assert outputs[0][1] == {"6"}
