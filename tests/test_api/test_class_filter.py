"""Tests for the class filter schema, validation, and data-plane helpers."""

from __future__ import annotations

from pathlib import Path

import duckdb
import geopandas as gpd
import pytest
import yaml
from shapely.geometry import box

from ftw_dataset_tools.api import class_filter as cf_module
from ftw_dataset_tools.api.config import ClassFilter, ClassFilterError, DatasetConfig


@pytest.fixture
def fields_with_classes(tmp_path: Path) -> Path:
    """Fields file with a 'crop' column across four classes."""
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3, 4], "crop": ["wheat", "water", "maize", "urban"]},
        geometry=[
            box(10.0, 50.0, 10.01, 50.01),
            box(10.02, 50.0, 10.03, 50.01),
            box(10.0, 50.02, 10.01, 50.03),
            box(10.02, 50.02, 10.03, 50.03),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "fields_crop.parquet"
    gdf.to_parquet(path)
    return path


class TestClassFilterFromFile:
    def _write(self, tmp_path: Path, data: dict) -> Path:
        path = tmp_path / "filter.yaml"
        path.write_text(yaml.safe_dump(data))
        return path

    def test_valid(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"column": "crop", "include": ["wheat"], "exclude": ["water"]})
        cf = ClassFilter.from_file(path)
        assert cf.column == "crop"
        assert cf.include == ["wheat"]
        assert cf.exclude == ["water"]
        assert cf.source == str(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ClassFilterError, match="not found"):
            ClassFilter.from_file(tmp_path / "nope.yaml")

    def test_missing_column(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"include": ["wheat"]})
        with pytest.raises(ClassFilterError, match="'column'"):
            ClassFilter.from_file(path)

    def test_overlap_rejected(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"column": "crop", "include": ["wheat"], "exclude": ["wheat"]})
        with pytest.raises(ClassFilterError, match="both include and exclude"):
            ClassFilter.from_file(path)

    def test_empty_lists_rejected(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"column": "crop", "include": [], "exclude": []})
        with pytest.raises(ClassFilterError, match="at least one class"):
            ClassFilter.from_file(path)

    def test_unknown_key_rejected(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"column": "crop", "include": ["wheat"], "bogus": 1})
        with pytest.raises(ClassFilterError, match="Unknown key"):
            ClassFilter.from_file(path)

    def test_numeric_codes_coerced_to_strings(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"column": "code", "include": [1, 2], "exclude": [9]})
        cf = ClassFilter.from_file(path)
        assert cf.include == ["1", "2"]
        assert cf.exclude == ["9"]

    def test_column_list_becomes_primary_plus_aliases(self, tmp_path: Path) -> None:
        path = self._write(
            tmp_path, {"column": ["crop_code", "crop:code"], "include": ["1"], "exclude": ["2"]}
        )
        cf = ClassFilter.from_file(path)
        assert cf.column == "crop_code"
        assert cf.column_aliases == ["crop:code"]
        assert cf.column_candidates() == ["crop_code", "crop:code"]

    def test_empty_column_list_rejected(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"column": [], "include": ["1"], "exclude": ["2"]})
        with pytest.raises(ClassFilterError, match="column"):
            ClassFilter.from_file(path)


class TestResolveColumn:
    def test_picks_first_available(self) -> None:
        cf = ClassFilter("crop_code", ["1"], ["2"], column_aliases=["crop:code"])
        assert cf.resolve_column(["id", "crop:code", "geom"]) == "crop:code"
        assert cf.resolve_column(["id", "crop_code", "geom"]) == "crop_code"

    def test_errors_when_no_candidate_present(self) -> None:
        cf = ClassFilter("crop_code", ["1"], ["2"], column_aliases=["crop:code"])
        with pytest.raises(ClassFilterError, match="None of the class filter columns"):
            cf.resolve_column(["id", "geometry"])

    def test_dataplane_resolve_column(self, fields_with_classes: Path) -> None:
        # fields_with_classes has a 'crop' column; primary is missing, alias matches.
        cf = ClassFilter("crop_code", ["wheat"], ["water"], column_aliases=["crop"])
        assert cf_module.resolve_column(fields_with_classes, cf) == "crop"


class TestValidateAgainst:
    def test_full_coverage_passes(self) -> None:
        cf = ClassFilter("crop", ["wheat", "maize"], ["water", "urban"])
        cf.validate_against({"wheat", "maize", "water", "urban"})  # no raise

    def test_unlisted_value_errors(self) -> None:
        cf = ClassFilter("crop", ["wheat"], ["water"])
        with pytest.raises(ClassFilterError, match="not covered"):
            cf.validate_against({"wheat", "water", "rye"})

    def test_null_treated_as_background(self, caplog: pytest.LogCaptureFixture) -> None:
        cf = ClassFilter("crop", ["wheat"], ["water"])
        # NULL is background, not an error.
        cf.validate_against({"wheat", "water", None})
        assert any("null" in m.lower() and "background" in m.lower() for m in caplog.messages)

    def test_absent_listed_class_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        cf = ClassFilter("crop", ["wheat", "rye"], ["water"])
        cf.validate_against({"wheat", "water"})
        assert any(
            r.levelname == "WARNING" and "not present" in r.message and "rye" in r.message
            for r in caplog.records
        )


class TestDataPlane:
    def test_get_distinct_classes(self, fields_with_classes: Path) -> None:
        assert cf_module.get_distinct_classes(fields_with_classes, "crop") == {
            "wheat",
            "water",
            "maize",
            "urban",
        }

    def test_missing_column_errors(self, fields_with_classes: Path) -> None:
        with pytest.raises(ClassFilterError, match="not found"):
            cf_module.get_distinct_classes(fields_with_classes, "nope")

    def test_write_filtered_fields_keeps_only_include(
        self, fields_with_classes: Path, tmp_path: Path
    ) -> None:
        cf = ClassFilter("crop", ["wheat", "maize"], ["water", "urban"])
        out = tmp_path / "filtered.parquet"
        cf_module.write_filtered_fields(fields_with_classes, out, cf)
        assert out.exists()
        rows = duckdb.connect().execute(f"SELECT DISTINCT crop FROM '{out}'").fetchall()
        assert {r[0] for r in rows} == {"wheat", "maize"}

    def test_bad_column_name_rejected(self, fields_with_classes: Path) -> None:
        with pytest.raises(ClassFilterError, match="Invalid class filter column"):
            cf_module.get_distinct_classes(fields_with_classes, 'crop"; DROP')


class TestCropNameColumn:
    """A colon-named text column (crop:name) with special-character/quoted values.

    Estonia has no numeric crop:code; it filters on the Estonian crop:name text,
    whose values include embedded double quotes (e.g. kartul "Ando") and diacritics.
    """

    @pytest.fixture
    def fields_crop_name(self, tmp_path: Path) -> Path:
        gdf = gpd.GeoDataFrame(
            {"crop:name": ['kartul "Ando"', "suvinisu", "rohumaa", "kõrvits"]},
            geometry=[box(i, i, i + 1, i + 1) for i in range(4)],
            crs="EPSG:4326",
        )
        path = tmp_path / "ee_fields.parquet"
        gdf.to_parquet(path)
        return path

    def _filter(self) -> ClassFilter:
        return ClassFilter(
            column="crop:name",
            include=['kartul "Ando"', "suvinisu", "kõrvits"],
            exclude=["rohumaa"],
            column_aliases=["crop_name"],
        )

    def test_resolve_and_distinct(self, fields_crop_name: Path) -> None:
        cf = self._filter()
        assert cf_module.resolve_column(fields_crop_name, cf) == "crop:name"
        assert cf_module.get_distinct_classes(fields_crop_name, "crop:name") == {
            'kartul "Ando"',
            "suvinisu",
            "rohumaa",
            "kõrvits",
        }

    def test_write_filtered_keeps_only_include(
        self, fields_crop_name: Path, tmp_path: Path
    ) -> None:
        cf = self._filter()
        out = tmp_path / "filtered.parquet"
        cf_module.write_filtered_fields(fields_crop_name, out, cf, column="crop:name")
        rows = duckdb.connect().execute(f"SELECT DISTINCT \"crop:name\" FROM '{out}'").fetchall()
        assert {r[0] for r in rows} == {'kartul "Ando"', "suvinisu", "kõrvits"}  # rohumaa dropped


class TestBundledFilters:
    def test_de_mv_accepts_both_spellings_of_forest(self) -> None:
        """MV's service writes WA; fiboa-cli after fiboa/cli#352 writes the code list's Wa."""
        path = Path(__file__).resolve().parents[2] / "configs" / "filters" / "de-mv-filter.yaml"
        cf = ClassFilter.from_file(path)
        cf.validate_against({"AF", "WA"})  # no raise
        cf.validate_against({"AF", "Wa"})  # no raise
        assert "Wa" in cf.exclude
        assert "WA" in cf.exclude


class TestBlankColumnAndMaxArea:
    """A class read from a second column, and classes that are fields only up to a size."""

    @pytest.fixture
    def fields(self, tmp_path: Path) -> Path:
        gdf = gpd.GeoDataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6, 7],
                "code": ["1", "", " ", None, "", "2", "2"],
                "name": ["olives", "silage", "scrub", "silage", None, "x", "x"],
            },
            # About 71 m x 111 m per 0.001 degree at 50 N: 0.8 ha, and 78 ha for the last.
            geometry=[box(10 + i, 50, 10.001 + i, 50.001) for i in range(6)]
            + [box(10, 50, 10.01, 50.01)],
            crs="EPSG:4326",
        )
        path = tmp_path / "fields.parquet"
        gdf.to_parquet(path)
        return path

    def _filter(self, **kwargs: object) -> ClassFilter:
        return ClassFilter(
            "code", ["1", "2", "silage"], ["", " ", "scrub"], blank_column="name", **kwargs
        )

    def _kept(self, fields: Path, cf: ClassFilter) -> list[int]:
        out = cf_module.write_filtered_fields(fields, fields.with_name("out.parquet"), cf)
        return sorted(gpd.read_parquet(out)["id"])

    def test_blank_codes_take_the_name(self, fields: Path) -> None:
        distinct = cf_module.get_distinct_classes(fields, "code", "name")
        assert distinct == {"1", "2", "silage", "scrub", ""}
        assert self._kept(fields, self._filter()) == [1, 2, 4, 6, 7]

    def test_missing_blank_column(self, fields: Path) -> None:
        with pytest.raises(ClassFilterError, match="'nope' not found"):
            cf_module.get_distinct_classes(fields, "code", "nope")

    @pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:32632"])
    def test_larger_polygons_of_a_class_are_background(self, fields: Path, crs: str) -> None:
        gdf = gpd.read_parquet(fields)
        gdf[gdf["id"].isin([1, 2, 7])].to_crs(crs).to_parquet(fields)
        assert self._kept(fields, self._filter(max_area_ha={"2": 77.0})) == [1, 2]
        assert self._kept(fields, self._filter(max_area_ha={"2": 81.0})) == [1, 2, 7]
        assert self._kept(fields, self._filter(max_area_ha={"1": 0.5})) == [2, 7]

    def test_read_from_file(self, tmp_path: Path) -> None:
        path = tmp_path / "f.yaml"
        data = {"column": "code", "include": [2], "blank_column": "name", "max_area_ha": {2: 100}}
        path.write_text(yaml.safe_dump(data))
        cf = ClassFilter.from_file(path)
        assert cf.blank_column == "name"
        assert cf.max_area_ha == {"2": 100.0}

    def test_recorded_only_when_set(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        for cf, keys in (
            (ClassFilter("code", ["1"], []), set()),
            (self._filter(max_area_ha={"2": 1.0}), {"blank_column", "max_area_ha"}),
        ):
            config.class_filter = cf
            written = config.config_dict()["class_filter"]
            assert set(written) & {"blank_column", "max_area_ha"} == keys

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("blank_column", ["a"], "column name"),
            ("max_area_ha", [1], "map classes"),
            ("max_area_ha", {"other": 1}, "not in 'include'"),
            ("max_area_ha", {"a": 0}, "positive"),
            ("max_area_ha", {"a": float("inf")}, "positive"),
            ("max_area_ha", {"a": True}, "positive"),
            ("max_area_ha", {"a": "ten"}, "positive"),
        ],
    )
    def test_malformed(self, tmp_path: Path, key: str, value: object, match: str) -> None:
        path = tmp_path / "f.yaml"
        path.write_text(yaml.safe_dump({"column": "c", "include": ["a"], key: value}))
        with pytest.raises(ClassFilterError, match=match):
            ClassFilter.from_file(path)
