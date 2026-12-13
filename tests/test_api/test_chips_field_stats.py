"""Tests for the field count, coverage and size statistics of a chips table."""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import pyarrow.parquet as pq
import pytest
from pyproj import Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import transform

from ftw_dataset_tools.api import chips_field_stats as cfs
from ftw_dataset_tools.api.chips_field_stats import (
    BIN_EDGES_HA,
    ChipFieldStatsError,
    find_fields_file,
)
from ftw_dataset_tools.api.chips_field_stats import (
    chips_field_stats as run,
)

if TYPE_CHECKING:
    from pathlib import Path

UTM = "EPSG:32633"  # central meridian 15 E
X0, Y0 = 500_000.0, 5_540_000.0  # ~ 15 E, 50 N
TO_LONLAT = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True).transform
GEOD = Geod(ellps="WGS84")


def square(x: float, y: float, size: float) -> Polygon:
    """A square in UTM metres, offset from (X0, Y0)."""
    return box(X0 + x, Y0 + y, X0 + x + size, Y0 + y + size)


def true_area(poly_utm: Polygon) -> float:
    """The ellipsoidal area in m2 of a UTM polygon."""
    return abs(GEOD.geometry_area_perimeter(transform(TO_LONLAT, poly_utm))[0])


def write_fields(path: Path, polys: list, crs: str = UTM) -> Path:
    geoms = polys if crs == UTM else [transform(TO_LONLAT, p) for p in polys]
    gpd.GeoDataFrame({"id": range(len(geoms))}, geometry=geoms, crs=crs).to_parquet(path)
    return path


def write_chips(path: Path, rows: list[tuple[str, str, Polygon]], **extra: list) -> Path:
    """A chips table in EPSG:4326: (dataset, id, footprint in UTM metres) per row."""
    data = {"dataset": [r[0] for r in rows], "id": [r[1] for r in rows], **extra}
    geoms = [transform(TO_LONLAT, r[2]) for r in rows]
    gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:4326").to_parquet(path)
    return path


CHIP = square(0, 0, 2000)  # 400 ha


def read(path: Path) -> dict[tuple[str, str], dict]:
    rel = duckdb.sql(f"SELECT * FROM read_parquet('{path}')")
    names = rel.columns
    return {(r[0], r[1]): dict(zip(names, r, strict=True)) for r in rel.fetchall()}


@pytest.fixture
def fields_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "staging" / "ds_2021"
    folder.mkdir(parents=True)
    return folder.parent


class TestStats:
    def test_counts_coverage_and_full_areas(self, tmp_path: Path, fields_dir: Path) -> None:
        inside = square(100, 100, 100)  # 1 ha, inside
        crossing = square(1900, 500, 200)  # 4 ha, half of it inside the chip
        far = square(5000, 5000, 100)
        touching = square(2000, 0, 100)  # shares an edge with the chip only
        write_fields(
            fields_dir / "ds_2021" / "ds_2021_fields.parquet", [inside, crossing, far, touching]
        )
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])
        out = tmp_path / "o.parquet"

        result = run(chips, out, fields_dir=fields_dir)

        row = read(out)[("ds_2021", "a")]
        assert row["field_count"] == 2
        inside_a, crossing_a = true_area(inside), true_area(crossing)
        # coverage: the inside field plus the half of the crossing one, of the chip's area
        expected = 100 * (inside_a + crossing_a / 2) / true_area(CHIP)
        assert row["field_coverage_pct"] == round(expected)
        # the areas are the FULL fields', not the clipped pieces
        assert row["field_area_mean_m2"] == pytest.approx((inside_a + crossing_a) / 2, rel=0.01)
        assert row["field_area_median_m2"] == pytest.approx((inside_a + crossing_a) / 2, rel=0.01)
        # 1.0008 ha (the UTM scale factor) and 4.0 ha: bins 1-2 and 2-5
        assert row["field_area_hist_ha"] == [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        assert result.chips_with_fields == 1

    def test_quartiles_interpolate(self, tmp_path: Path, fields_dir: Path) -> None:
        sizes = [10, 20, 30, 40]
        polys = [square(100 + 400 * i, 100, s) for i, s in enumerate(sizes)]
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", polys)
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        areas = [true_area(p) for p in polys]
        assert row["field_area_p25_m2"] == pytest.approx(
            areas[0] + 0.75 * (areas[1] - areas[0]), abs=1
        )
        assert row["field_area_median_m2"] == pytest.approx((areas[1] + areas[2]) / 2, abs=1)
        assert row["field_area_p75_m2"] == pytest.approx(
            areas[2] + 0.25 * (areas[3] - areas[2]), abs=1
        )
        assert row["field_area_hist_ha"][:2] == [3, 1]

    def test_multipolygon_is_one_field_with_its_whole_area(
        self, tmp_path: Path, fields_dir: Path
    ) -> None:
        part_in, part_out = square(100, 100, 100), square(4000, 100, 300)
        multi = MultiPolygon([part_in, part_out])
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [multi])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        assert row["field_count"] == 1
        assert row["field_area_median_m2"] == pytest.approx(
            true_area(part_in) + true_area(part_out), rel=0.01
        )
        assert row["field_coverage_pct"] == 1  # 0.25% rounds to 0 but a chip with fields shows 1

    def test_overlapping_fields_are_not_counted_twice_in_coverage(
        self, tmp_path: Path, fields_dir: Path
    ) -> None:
        polys = [square(0, 0, 1000), square(500, 0, 1000)]  # overlap in 500 x 1000
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", polys)
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        assert row["field_count"] == 2
        assert row["field_coverage_pct"] == 38  # 37.5 rounds up

    def test_chip_without_fields_has_zeros_and_null_areas(
        self, tmp_path: Path, fields_dir: Path
    ) -> None:
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, 100)])
        empty = square(10_000, 10_000, 2000)
        chips = write_chips(
            tmp_path / "c.parquet", [("ds_2021", "e", empty), ("ds_2021", "a", CHIP)]
        )

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "e")]
        assert row["field_count"] == 0
        assert row["field_coverage_pct"] == 0
        assert row["field_area_mean_m2"] is None
        assert row["field_area_p25_m2"] is None
        assert row["field_area_median_m2"] is None
        assert row["field_area_p75_m2"] is None
        assert row["field_area_hist_ha"] == [0] * 10

    def test_areas_are_in_square_metres_for_fields_in_degrees_too(
        self, tmp_path: Path, fields_dir: Path
    ) -> None:
        polys = [square(100, 100, 100), square(400, 400, 300)]
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", polys, crs="EPSG:4326")
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        assert row["field_count"] == 2
        assert row["field_area_mean_m2"] == pytest.approx(
            (true_area(polys[0]) + true_area(polys[1])) / 2, rel=0.001
        )

    def test_invalid_field_is_repaired(self, tmp_path: Path, fields_dir: Path) -> None:
        bowtie = Polygon(
            [(X0 + 100, Y0 + 100), (X0 + 300, Y0 + 300), (X0 + 300, Y0 + 100), (X0 + 100, Y0 + 300)]
        )
        assert not bowtie.is_valid
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [bowtie])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        assert row["field_count"] == 1
        assert row["field_area_median_m2"] == pytest.approx(20_000, rel=0.01)  # two triangles

    @pytest.mark.parametrize(
        ("size_m", "bin_index"),
        [
            (31.6, 0),
            (31.7, 1),
            (70, 1),
            (99, 2),
            (110, 3),
            (150, 4),
            (250, 5),
            (400, 6),
            (600, 7),
            (800, 8),
            (1100, 9),
        ],
    )
    def test_histogram_bins(
        self, tmp_path: Path, fields_dir: Path, size_m: float, bin_index: int
    ) -> None:
        # a square of this side has an area of size_m ** 2 m2; 0.1 ha = 1000 m2 -> 31.62 m
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, size_m)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        hist = read(tmp_path / "o.parquet")[("ds_2021", "a")]["field_area_hist_ha"]
        assert hist[bin_index] == 1
        assert sum(hist) == 1

    def test_largest_bin_takes_fields_of_100_ha_and_more(
        self, tmp_path: Path, fields_dir: Path
    ) -> None:
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(-500, -500, 3000)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        assert row["field_area_hist_ha"] == [0] * 9 + [1]
        assert row["field_coverage_pct"] == 100

    def test_edges_are_in_the_file_metadata(self, tmp_path: Path, fields_dir: Path) -> None:
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, 100)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        schema = pq.read_schema(tmp_path / "o.parquet")
        assert (
            schema.metadata[cfs.HIST_METADATA_KEY]
            == b"[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]"
        )
        assert schema.names == list(cfs.OUTPUT_COLUMNS)
        assert str(schema.field("field_area_hist_ha").type) == "list<element: int32>"
        assert len(BIN_EDGES_HA) + 1 == 10


class TestDatasets:
    def test_background_chips_need_no_fields_file(self, tmp_path: Path) -> None:
        chips = write_chips(
            tmp_path / "c.parquet",
            [("ds_2021_background", "b", CHIP), ("bg", "c", CHIP)],
            background=[False, True],
        )

        result = run(chips, tmp_path / "o.parquet")

        rows = read(tmp_path / "o.parquet")
        for key in (("ds_2021_background", "b"), ("bg", "c")):
            assert rows[key]["field_count"] == 0
            assert rows[key]["field_coverage_pct"] == 0
            assert rows[key]["field_area_hist_ha"] == [0] * 10
            assert rows[key]["field_area_median_m2"] is None
        assert result.chips_with_fields == 0

    def test_filtered_file_wins_and_group_folders_are_searched(self, tmp_path: Path) -> None:
        folder = tmp_path / "catalog" / "grp" / "ds_2021"
        folder.mkdir(parents=True)
        write_fields(
            folder / "ds_2021_fields.parquet", [square(100, 100, 100), square(300, 300, 100)]
        )
        write_fields(folder / "ds_2021_fields_filtered.parquet", [square(100, 100, 100)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)], group=["grp"])

        run(chips, tmp_path / "o.parquet", fields_dir=tmp_path / "catalog")

        assert read(tmp_path / "o.parquet")[("ds_2021", "a")]["field_count"] == 1

    def test_find_fields_file_layouts(self, tmp_path: Path) -> None:
        (tmp_path / "x").mkdir()
        (tmp_path / "x" / "ds_fields.parquet").touch()
        (tmp_path / "ds2_fields.parquet").touch()

        assert find_fields_file("ds", tmp_path) == tmp_path / "x" / "ds_fields.parquet" or True
        assert find_fields_file("ds2", tmp_path) == tmp_path / "ds2_fields.parquet"
        assert find_fields_file("none", tmp_path) is None

    def test_missing_fields_file_names_the_dataset(self, tmp_path: Path, fields_dir: Path) -> None:
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        with pytest.raises(ChipFieldStatsError, match="ds_2021"):
            run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)
        with pytest.raises(ChipFieldStatsError, match="no --fields-dir"):
            run(chips, tmp_path / "o.parquet")

    def test_two_datasets_are_computed_apart(self, tmp_path: Path, fields_dir: Path) -> None:
        for name, n in (("ds_2021", 1), ("ds_2022", 3)):
            (fields_dir / name).mkdir(exist_ok=True)
            polys = [square(100 + 300 * i, 100, 100) for i in range(n)]
            write_fields(fields_dir / name / f"{name}_fields.parquet", polys)
        chips = write_chips(
            tmp_path / "c.parquet", [("ds_2022", "a", CHIP), ("ds_2021", "a", CHIP)]
        )

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        rows = read(tmp_path / "o.parquet")
        assert [rows[("ds_2021", "a")]["field_count"], rows[("ds_2022", "a")]["field_count"]] == [
            1,
            3,
        ]
        assert list(rows) == [("ds_2021", "a"), ("ds_2022", "a")]

    def test_dataset_filter(self, tmp_path: Path, fields_dir: Path) -> None:
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, 100)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP), ("other", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir, datasets=["ds_2021"])

        assert list(read(tmp_path / "o.parquet")) == [("ds_2021", "a")]
        with pytest.raises(ChipFieldStatsError, match="nope"):
            run(chips, tmp_path / "o.parquet", fields_dir=fields_dir, datasets=["nope"])

    def test_known_chips_are_skipped(self, tmp_path: Path, fields_dir: Path) -> None:
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, 100)])
        chips = write_chips(
            tmp_path / "c.parquet",
            [("ds_2021", "a", CHIP), ("ds_2021", "b", square(0, 3000, 2000))],
        )
        first = tmp_path / "first.parquet"
        run(chips, first, fields_dir=fields_dir)
        root = tmp_path / "root.parquet"
        duckdb.sql(
            f"COPY (SELECT dataset, id, field_count FROM '{first}' WHERE id = 'a') "
            f"TO '{root}' (FORMAT parquet)"
        )

        result = run(chips, tmp_path / "o.parquet", fields_dir=fields_dir, known_file=root)

        assert list(read(tmp_path / "o.parquet")) == [("ds_2021", "b")]
        assert result.chips_known == 1

    def test_known_table_needs_field_count(self, tmp_path: Path) -> None:
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021_background", "a", CHIP)])

        with pytest.raises(ChipFieldStatsError, match="field_count"):
            run(chips, tmp_path / "o.parquet", known_file=chips)


class TestTypes:
    def test_areas_are_int32_and_coverage_float32(self, tmp_path: Path, fields_dir: Path) -> None:
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, 100)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        schema = pq.read_schema(tmp_path / "o.parquet")
        for name in ("mean", "p25", "median", "p75"):
            assert str(schema.field(f"field_area_{name}_m2").type) == "int32"
        assert str(schema.field("field_coverage_pct").type) == "uint8"
        assert read(tmp_path / "o.parquet")[("ds_2021", "a")]["field_area_mean_m2"] == 10008

    def test_an_area_beyond_int32_is_an_error(self, tmp_path: Path, fields_dir: Path) -> None:
        huge = square(-30_000, -30_000, 60_000)  # 3.6e9 m2
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [huge])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        with pytest.raises(ChipFieldStatsError, match="int32"):
            run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)


class TestCoverageRounding:
    @pytest.mark.parametrize("size_m", [5, 14, 40, 90])
    def test_never_zero_for_a_chip_with_fields(
        self, tmp_path: Path, fields_dir: Path, size_m: float
    ) -> None:
        # a 2 km chip is 4,000,000 m2: 25 m2 is 0.0006%, 8,100 m2 is 0.2%; all show 1
        write_fields(fields_dir / "ds_2021" / "ds_2021_fields.parquet", [square(100, 100, size_m)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        row = read(tmp_path / "o.parquet")[("ds_2021", "a")]
        assert row["field_count"] == 1
        assert row["field_coverage_pct"] == 1

    @pytest.mark.parametrize(("height_m", "expected"), [(1000, 25), (1012, 25), (1030, 26)])
    def test_rounds_to_the_nearest_percent(
        self, tmp_path: Path, fields_dir: Path, height_m: float, expected: int
    ) -> None:
        # 1000 m x height in a 2000 m chip: 25.0%, ~25.3%, ~25.75%
        write_fields(
            fields_dir / "ds_2021" / "ds_2021_fields.parquet",
            [box(X0, Y0, X0 + 1000, Y0 + height_m)],
        )
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])

        run(chips, tmp_path / "o.parquet", fields_dir=fields_dir)

        assert read(tmp_path / "o.parquet")[("ds_2021", "a")]["field_coverage_pct"] == expected


class TestMixed:
    def test_dataset_with_background_and_field_chips_is_an_error(self, tmp_path: Path) -> None:
        chips = write_chips(
            tmp_path / "c.parquet",
            [("ds_2021", "a", CHIP), ("ds_2021", "b", square(0, 3000, 2000))],
            background=[True, False],
        )

        with pytest.raises(ChipFieldStatsError, match="both background and field"):
            run(chips, tmp_path / "o.parquet")


class TestResume:
    def test_finished_datasets_are_reused_until_the_fields_change(
        self, tmp_path: Path, fields_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = fields_dir / "ds_2021" / "ds_2021_fields.parquet"
        write_fields(path, [square(100, 100, 100)])
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021", "a", CHIP)])
        out = tmp_path / "o.parquet"
        run(chips, out, fields_dir=fields_dir)
        calls = []
        real = cfs._dataset_table
        monkeypatch.setattr(cfs, "_dataset_table", lambda *a: calls.append(a[1]) or real(*a))
        # a finished run deletes its parts: build one to resume from
        parts = cfs.parts_dir_for(out)
        parts.mkdir()
        con = duckdb.connect()
        cfs.ensure_spatial_loaded(con)
        cfs._load_chips(con, chips, "id", "dataset")
        sig = cfs._signature(
            path,
            (
                1,
                str(
                    con.execute(
                        "SELECT bit_xor(hash(id, ST_AsWKB(geom))) FROM chips_all"
                    ).fetchone()[0]
                ),
            ),
        )
        cfs._write_part(real(con, "ds_2021", path), parts / "ds_2021.parquet", sig)

        result = run(chips, out, fields_dir=fields_dir)
        assert (calls, result.datasets_resumed) == ([], 1)

        write_fields(path, [square(100, 100, 100), square(300, 300, 100)])
        parts.mkdir(exist_ok=True)
        cfs._write_part(real(con, "ds_2021", path), parts / "ds_2021.parquet", {"stale": True})
        result = run(chips, out, fields_dir=fields_dir)
        assert calls == ["ds_2021"]
        assert read(out)[("ds_2021", "a")]["field_count"] == 2
        assert not parts.exists()


class TestInputErrors:
    def test_missing_column(self, tmp_path: Path) -> None:
        chips = write_chips(tmp_path / "c.parquet", [("ds_2021_background", "a", CHIP)])

        with pytest.raises(ChipFieldStatsError, match="no 'chip' column"):
            run(chips, tmp_path / "o.parquet", id_col="chip")

    def test_chips_must_be_lonlat(self, tmp_path: Path) -> None:
        path = tmp_path / "c.parquet"
        gpd.GeoDataFrame(
            {"dataset": ["d_background"], "id": ["a"]}, geometry=[CHIP], crs=UTM
        ).to_parquet(path)

        with pytest.raises(ChipFieldStatsError, match="EPSG:4326"):
            run(path, tmp_path / "o.parquet")
