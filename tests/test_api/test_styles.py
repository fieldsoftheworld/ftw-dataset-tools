"""Tests for style generation."""

import json
from pathlib import Path
from typing import ClassVar

import geopandas as gpd
from shapely.geometry import box


def _chips(tmp_path: Path, *, hcat: bool = True, split: bool = True) -> Path:
    data = {
        "id": [f"ftw-33UXP000{i}" for i in range(6)],
        "split": ["train", "train", "train", "val", "test", "test"],
        "field_coverage_pct": [1.0, 12.0, 35.0, 60.0, 88.0, 99.0],
    }
    if not split:
        del data["split"]
    if hcat:
        data["hcat_dominant_code"] = [
            3301010101,
            3301010101,
            3302000000,
            3302000000,
            3301160000,
            None,
        ]
        data["hcat_dominant_name_en"] = [
            "Winter wheat",
            "Winter wheat",
            "Pasture",
            "Pasture",
            "Soy",
            None,
        ]
    gdf = gpd.GeoDataFrame(data, geometry=[box(i, 0, i + 1, 1) for i in range(6)], crs="EPSG:4326")
    path = tmp_path / "chips.parquet"
    gdf.to_parquet(path)
    return path


def _fields(tmp_path: Path, *, geom_col: str = "geometry") -> Path:
    gdf = gpd.GeoDataFrame(
        {
            "id": [1, 2, 3],
            "hcat:code": [3301010101, 3302000000, 3301010101],
            "hcat:name_en": ["Winter wheat", "Pasture", "Winter wheat"],
            geom_col: [box(0, 0, 2, 1), box(0, 1, 1, 2), box(1, 1, 2, 2)],
        },
        geometry=geom_col,
        crs="EPSG:4326",
    )
    path = tmp_path / "fields.parquet"
    gdf.to_parquet(path)
    return path


def _fill_match_values(style: dict) -> list:
    layer = next(lyr for lyr in style["layers"] if lyr["type"] == "fill")
    expr = layer["paint"]["fill-color"]
    assert expr[0] in ("match", "step")
    return expr


class TestPalette:
    def test_loads_by_code(self) -> None:
        from ftw_dataset_tools.api.styles import load_palette

        palette = load_palette()
        assert palette["3301010101"]["color"] == "#cda737"
        assert len(palette) > 300

    def test_distinct_color_avoids_generic_and_close(self) -> None:
        from ftw_dataset_tools.api.styles import distinct_color

        assert distinct_color("#cc8c32", set()) != "#cc8c32"  # generic arable default
        first = distinct_color("#1f77b4", set())
        assert first == "#1f77b4"
        # too close to an existing legend colour
        assert distinct_color("#1f78b5", {"#1f77b4"}) != "#1f78b5"


class TestMeasurements:
    def test_split_counts_and_coverage_stops(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import coverage_quantiles, split_counts

        chips = _chips(tmp_path)
        assert split_counts(chips) == {"train": 3, "val": 1, "test": 2}
        stops = coverage_quantiles(chips)
        assert stops == sorted(stops) and len(set(stops)) == len(stops) and 1 <= len(stops) <= 4
        assert all(0 < s < 100 for s in stops)

    def test_top_codes_by_count_and_area(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import top_codes

        by_count = top_codes(
            _chips(tmp_path), "hcat_dominant_code", "hcat_dominant_name_en", weight="count"
        )
        assert [c for c, _, _ in by_count] == [3301010101, 3302000000, 3301160000]
        by_area = top_codes(_fields(tmp_path), "hcat:code", "hcat:name_en", weight="area")
        assert [c for c, _, _ in by_area] == [3301010101, 3302000000]
        assert by_area[0][1] == "Winter wheat"

    def test_top_codes_names_a_code_by_its_most_common_name(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import top_codes

        names = ["Sweet corn", "Popcorn", "Sweet corn", "Seed corn", "Seed corn", "Sweet corn"]
        gdf = gpd.GeoDataFrame(
            {"hcat:code": [3301010600] * len(names), "hcat:name_en": names},
            geometry=[box(i, 0, i + 1, 1) for i in range(len(names))],
            crs="EPSG:4326",
        )
        path = tmp_path / "fields.parquet"
        gdf.to_parquet(path)
        assert top_codes(path, "hcat:code", "hcat:name_en")[0][1] == "Sweet corn"
        majority = path.with_name("majority.parquet")
        gdf.iloc[1:5].to_parquet(majority)  # Popcorn, Sweet corn, Seed corn x2 -> Seed corn
        assert top_codes(majority, "hcat:code", "hcat:name_en")[0][1] == "Seed corn"
        tie = path.with_name("tie.parquet")
        gdf.iloc[[0, 3]].to_parquet(tie)  # one each -> alphabetical
        assert top_codes(tie, "hcat:code", "hcat:name_en")[0][1] == "Seed corn"

    def test_top_codes_by_area_detects_non_default_geometry_column(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import top_codes

        fields = _fields(tmp_path, geom_col="geom")
        by_area = top_codes(fields, "hcat:code", "hcat:name_en", weight="area")
        assert [c for c, _, _ in by_area] == [3301010101, 3302000000]
        assert by_area[0][1] == "Winter wheat"


class TestBuilders:
    def test_split_style_has_legend_for_present_splits_only(self) -> None:
        from ftw_dataset_tools.api.styles import split_style

        style_id, style, legend = split_style(
            {"train": 3, "test": 2}, tiles_href="../chips.pmtiles", layer="chips"
        )

        assert style_id == "split"
        expr = _fill_match_values(style)
        assert expr[0] == "match" and expr[1] == ["get", "split"]
        assert "train" in expr and "test" in expr and "val" not in expr
        assert [row["label"] for row in legend] == ["train", "test"]
        assert style["sources"]["data"]["url"] == "pmtiles://../chips.pmtiles"

    def test_coverage_style_is_step(self) -> None:
        from ftw_dataset_tools.api.styles import coverage_style

        _, style, legend = coverage_style(
            [10.0, 40.0, 80.0], tiles_href="../chips.pmtiles", layer="chips"
        )

        expr = _fill_match_values(style)
        assert expr[0] == "step" and expr[1] == ["get", "field_coverage_pct"]
        assert list(expr[3::2]) == [10.0, 40.0, 80.0]
        assert len(legend) == 4

    def test_crop_styles_use_palette_and_other(self) -> None:
        from ftw_dataset_tools.api.styles import crops_style, dominant_crop_style

        rows = [(3301010101, "Winter wheat", 2.0), (3302000000, "Pasture", 1.0)]
        _, dom, legend = dominant_crop_style(rows, tiles_href="../chips.pmtiles", layer="chips")
        expr = _fill_match_values(dom)
        assert expr[1][1] == ["get", "hcat_dominant_code"]  # inner match on the code
        assert 3301010101 in expr[1] and "#cda737" in expr
        assert legend[-1]["label"] == "Other"

        _, crops, _ = crops_style(rows, tiles_href="../fields.pmtiles", layer="fields")
        assert _fill_match_values(crops)[1][1] == ["to-string", ["get", "hcat:code"]]

    def test_outline_style_has_no_fill_legend(self) -> None:
        from ftw_dataset_tools.api.styles import outline_style

        style_id, style, legend = outline_style(
            "lu", tiles_href="../fields.pmtiles", layer="fields"
        )

        assert style_id == "outline" and legend == []
        assert all(
            lyr["type"] != "fill" or "match" not in str(lyr["paint"]) for lyr in style["layers"]
        )


class TestWriteStyles:
    def test_writes_applicable_styles_and_marks_default(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import write_styles

        results = write_styles(
            tmp_path,
            "lu",
            _chips(tmp_path),
            _fields(tmp_path),
            chips_tiles="../chips.pmtiles",
            fields_tiles="../fields.pmtiles",
        )

        ids = [r.style_id for r in results]
        assert ids == ["split", "field-coverage", "dominant-crop", "crops", "outline"]
        assert [r.default for r in results] == [True, False, False, False, False]
        for r in results:
            assert r.path == tmp_path / "styles" / f"{r.style_id}.json"
            assert json.loads(r.path.read_text())["version"] == 8

    def test_no_split_style_without_a_split_column(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import split_counts, write_styles

        chips = _chips(tmp_path, split=False)
        results = write_styles(
            tmp_path, "lu", chips, None, chips_tiles="../chips.pmtiles", fields_tiles=None
        )

        assert split_counts(chips) == {}
        assert [r.style_id for r in results] == ["field-coverage", "dominant-crop"]
        assert [r.default for r in results] == [True, False]
        assert not (tmp_path / "styles" / "split.json").exists()

    def test_skips_crop_styles_without_hcat_and_fields_styles_without_tiles(
        self, tmp_path: Path
    ) -> None:
        from ftw_dataset_tools.api.styles import write_styles

        results = write_styles(
            tmp_path,
            "lu",
            _chips(tmp_path, hcat=False),
            _fields(tmp_path),
            chips_tiles="../chips.pmtiles",
            fields_tiles=None,
        )

        assert [r.style_id for r in results] == ["split", "field-coverage"]


def _background_chips(tmp_path: Path) -> Path:
    gdf = gpd.GeoDataFrame(
        {
            "id": [f"ftw-33UXP000{i}" for i in range(3)],
            "field_coverage_pct": [0.0, 0.0, 0.0],
            "background": [True, True, True],
            "background_class": ["land", "land", "ocean"],
        },
        geometry=[box(i, 0, i + 1, 1) for i in range(3)],
        crs="EPSG:4326",
    )
    path = tmp_path / "bg_chips.parquet"
    gdf.to_parquet(path)
    return path


class TestBackgroundStyle:
    def test_background_chips_get_the_class_style_alone(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import BACKGROUND_CLASS_COLORS, write_styles

        results = write_styles(
            tmp_path,
            "xx_background",
            _background_chips(tmp_path),
            None,
            chips_tiles="../chips.pmtiles",
            fields_tiles=None,
        )

        assert [(r.style_id, r.default) for r in results] == [("background", True)]
        assert results[0].legend_rows == [
            {"label": "land", "color": BACKGROUND_CLASS_COLORS["land"], "count": 2},
            {"label": "ocean", "color": BACKGROUND_CLASS_COLORS["ocean"], "count": 1},
        ]
        style = json.loads(results[0].path.read_text())
        assert _fill_match_values(style)[1] == ["get", "background_class"]

    def test_field_chips_have_no_background_counts(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.styles import background_class_counts

        assert background_class_counts(_chips(tmp_path)) == {}
        assert background_class_counts(_background_chips(tmp_path)) == {"land": 2, "ocean": 1}


class TestCropCodeTypes:
    """A MapLibre ``match`` compares by type, so the labels must match the property.

    fiboa types ``hcat:code`` as a string; crop_stats writes ``hcat_dominant_code``
    as a BIGINT. Matching integers against the string property paints every field
    grey behind a full legend, which reads as a rendering bug rather than a type
    mismatch, so both styles are pinned here.
    """

    ROWS: ClassVar[list] = [(3301010101, "Winter wheat", 2.0), (3302000000, "Pasture", 1.0)]

    def _inner(self, style: dict) -> list:
        return _fill_match_values(style)[1]

    def test_crops_style_matches_string_codes(self) -> None:
        from ftw_dataset_tools.api.styles import crops_style

        _, style, _ = crops_style(self.ROWS, tiles_href="../fields.pmtiles", layer="fields")

        inner = self._inner(style)
        assert inner[1] == ["to-string", ["get", "hcat:code"]]
        labels = inner[2:-1:2]
        assert labels == ["3301010101", "3302000000"]
        assert all(isinstance(label, str) for label in labels)

    def test_dominant_crop_style_matches_integer_codes(self) -> None:
        from ftw_dataset_tools.api.styles import dominant_crop_style

        _, style, _ = dominant_crop_style(self.ROWS, tiles_href="../chips.pmtiles", layer="chips")

        inner = self._inner(style)
        assert inner[1] == ["get", "hcat_dominant_code"]
        labels = inner[2:-1:2]
        assert labels == [3301010101, 3302000000]
        assert all(isinstance(label, int) for label in labels)
