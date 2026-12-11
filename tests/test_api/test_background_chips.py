"""Tests for building selected background cells as chips with the normal pipeline."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from ftw_dataset_tools.api import admin_names, pipeline
from ftw_dataset_tools.api.background_chips import (
    BackgroundCellsError,
    drop_cells_with_fields,
    write_background_grid,
)
from ftw_dataset_tools.api.background_sample import DatasetCandidates, select_background
from ftw_dataset_tools.api.config import ConfigError, DatasetConfig
from ftw_dataset_tools.api.pipeline import StageInputError

if TYPE_CHECKING:
    from pathlib import Path

# Two fields near (9.5, 50.0), in UTM zone 32 like the chip ids below.
FIELDS = [box(9.500, 50.000, 9.505, 50.003), box(9.510, 50.000, 9.515, 50.003)]
CELLS = {
    # Land next to the fields, holding none.
    "ftw-32UNA0001": ("land", box(9.520, 50.000, 9.530, 50.010)),
    # At sea, far outside the fields' bounds: a grid cut to them would lose it.
    "ftw-32UNA0002": ("ocean", box(9.900, 50.300, 9.910, 50.310)),
    # Holds a field the candidates did not know of.
    "ftw-32UNA0003": ("land", box(9.500, 50.000, 9.510, 50.010)),
}
# Many empty land cells, so a selection over two years has cells in each.
MANY = {
    f"ftw-32UNA{k:02d}50": ("land", box(9.6 + k * 0.02, 50.1, 9.61 + k * 0.02, 50.11))
    for k in range(20)
}
ALL_MASKS = [
    "instance",
    "semantic_2_class",
    "semantic_3_class",
    "decode_boundary",
    "decode_distance",
]


def write_selection(
    tmp_path: Path, cells: dict = CELLS, years: tuple[int, ...] = (2023,), name: str = "sel"
) -> Path:
    """A select-background output from one candidates file per year with ``cells``."""
    datasets = []
    for year in years:
        path = tmp_path / f"{name}_cand_{year}.parquet"
        gpd.GeoDataFrame(
            {
                "id": list(cells),
                "background_class": [c for c, _ in cells.values()],
                "land_pct": 100.0,
                "distance_to_land_km": 0.0,
                "source_polygons": 0,
                "unfiltered_coverage_pct": 0.0,
                "distance_to_field_km": 0.0,
            },
            geometry=[g for _, g in cells.values()],
            crs="EPSG:4326",
        ).to_parquet(path)
        datasets.append(DatasetCandidates(f"xx_{year}", year, path, 100))
    out = tmp_path / f"{name}.parquet"
    select_background(datasets, out)
    return out


def write_fields(tmp_path: Path) -> Path:
    path = tmp_path / "fields.parquet"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=FIELDS, crs="EPSG:4326").to_parquet(path)
    return path


def background_config(tmp_path: Path, selection: Path, **stages: dict) -> DatasetConfig:
    chips = {"min_coverage": 0, "crop_stats": False, **stages.pop("chips", {})}
    data = {
        "fields_file": str(write_fields(tmp_path)),
        "output_dir": str(tmp_path / "out"),
        "name": "xx_2023_background",
        "year": 2023,
        "stages": {
            "chips": {"background_cells": str(selection), **chips},
            "masks": {
                "mask_types": ALL_MASKS,
                "workers": 1,
                "field_vectors": False,
                **stages.pop("masks", {}),
            },
            "stac": {"crop_calendar": False},
            **stages,
        },
    }
    return DatasetConfig.from_dict(data)


def chip_ids(path: Path) -> list[str]:
    return [r[0] for r in duckdb.sql(f"SELECT id FROM '{path}' ORDER BY id").fetchall()]


class TestWriteBackgroundGrid:
    def test_writes_the_cells_of_the_year_with_their_columns(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path, MANY, years=(2022, 2023))
        grid = write_background_grid(selection, 2023, tmp_path / "grid.parquet")

        frame = gpd.read_parquet(grid.path)
        expected = json.loads(
            duckdb.sql(
                f"SELECT to_json(list(id ORDER BY id)) FROM '{selection}' WHERE year = 2023"
            ).fetchone()[0]
        )
        assert sorted(frame["id"]) == expected
        assert grid.cells == len(expected) > 0
        assert grid.source_dataset == "xx_2023"
        assert set(frame["source_dataset"]) == {"xx_2023"}
        assert frame["background"].all()
        assert frame.crs.to_string() in ("EPSG:4326", "OGC:CRS84")
        assert set(frame.columns) >= {"id", "background", "source_dataset", "background_class"}
        assert "year" not in frame.columns  # the item's ftw:calendar_year says it

    def test_needs_a_year(self, tmp_path: Path) -> None:
        with pytest.raises(BackgroundCellsError, match="year"):
            write_background_grid(write_selection(tmp_path), None, tmp_path / "g.parquet")

    def test_refuses_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(BackgroundCellsError, match="not found"):
            write_background_grid(tmp_path / "nope.parquet", 2023, tmp_path / "g.parquet")

    def test_refuses_a_file_that_is_not_a_selection(self, tmp_path: Path) -> None:
        path = tmp_path / "grid.parquet"
        gpd.GeoDataFrame({"id": ["a"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            path
        )
        with pytest.raises(BackgroundCellsError, match="source_dataset"):
            write_background_grid(path, 2023, tmp_path / "g.parquet")

    def test_refuses_a_year_without_cells(self, tmp_path: Path) -> None:
        with pytest.raises(BackgroundCellsError, match="no background cells in 2019"):
            write_background_grid(write_selection(tmp_path), 2019, tmp_path / "g.parquet")

    def test_refuses_stale_cells(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path)
        frame = gpd.read_parquet(selection)
        frame.loc[frame["id"] == "ftw-32UNA0003", "stale"] = True
        frame.to_parquet(selection)
        with pytest.raises(BackgroundCellsError, match=r"stale.*ftw-32UNA0003"):
            write_background_grid(selection, 2023, tmp_path / "g.parquet")

    def test_refuses_a_cell_listed_twice(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path)
        frame = gpd.read_parquet(selection)
        pd.concat([frame, frame.iloc[:1]]).to_parquet(selection)
        with pytest.raises(BackgroundCellsError, match="twice"):
            write_background_grid(selection, 2023, tmp_path / "g.parquet")

    def test_refuses_several_datasets_in_a_year(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path)
        frame = gpd.read_parquet(selection)
        frame.loc[frame["id"] == "ftw-32UNA0003", "source_dataset"] = "yy_2023"
        frame.to_parquet(selection)
        with pytest.raises(BackgroundCellsError, match="several datasets"):
            write_background_grid(selection, 2023, tmp_path / "g.parquet")
        with pytest.raises(BackgroundCellsError, match=r"run's name \(zz_2023\)"):
            write_background_grid(selection, 2023, tmp_path / "g.parquet", dataset="zz_2023")

    def test_the_run_name_picks_a_dataset_of_a_pooled_year(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path, MANY)
        frame = gpd.read_parquet(selection)
        moved = sorted(frame["id"])[:2]
        frame.loc[frame["id"].isin(moved), "source_dataset"] = "xx_cat_2023"
        frame.to_parquet(selection)

        cat = write_background_grid(
            selection, 2023, tmp_path / "cat.parquet", dataset="xx_cat_2023_background"
        )
        rest = write_background_grid(selection, 2023, tmp_path / "rest.parquet", dataset="xx_2023")

        assert (cat.source_dataset, chip_ids(cat.path)) == ("xx_cat_2023", moved)
        assert rest.source_dataset == "xx_2023"
        assert set(chip_ids(rest.path)) == set(frame["id"]) - set(moved)

    def test_a_single_dataset_year_warns_of_another_run_name(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        selection = write_selection(tmp_path)
        grid = write_background_grid(selection, 2023, tmp_path / "g.parquet", dataset="other")
        assert grid.source_dataset == "xx_2023"
        assert "run's name (other) is not its dataset" in caplog.text


class TestDropCellsWithFields:
    def test_drops_only_the_cells_with_coverage(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["a", "b"], "field_coverage_pct": [0.0, 3.5]},
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs="EPSG:4326",
        ).to_parquet(path)
        with caplog.at_level(logging.WARNING):
            assert drop_cells_with_fields(path) == ["b"]
        assert chip_ids(path) == ["a"]
        assert any("hold a field" in m and "b" in m for m in caplog.messages)

    def test_leaves_a_clean_file_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame(
            {"id": ["a"], "field_coverage_pct": [0.0]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
        ).to_parquet(path)
        before = path.stat().st_mtime_ns
        assert drop_cells_with_fields(path) == []
        assert path.stat().st_mtime_ns == before


class TestBackgroundConfig:
    @staticmethod
    def _data(**chips: object) -> dict:
        return {
            "fields_file": "f.parquet",
            "year": 2023,
            "stages": {
                "chips": {"background_cells": "sel.parquet", "min_coverage": 0, **chips},
                "masks": {"field_vectors": False},
            },
        }

    def test_accepts_the_background_settings(self) -> None:
        config = DatasetConfig.from_dict(self._data())
        assert config.stages.chips.background_cells == "sel.parquet"
        assert config.config_dict()["stages"]["chips"]["background_cells"] == "sel.parquet"

    def test_unset_it_stays_out_of_the_resolved_config(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert "background_cells" not in config.config_dict()["stages"]["chips"]

    @pytest.mark.parametrize(
        ("chips", "masks", "match"),
        [
            ({"min_coverage": 0.01}, {}, "min_coverage"),
            ({"drop_border_chips": True}, {}, "drop_border_chips"),
            ({"grid_file": "grid.parquet"}, {}, "grid_file"),
            ({}, {"presence_only": True}, "presence_only"),
            ({}, {"label_extent": "extent.parquet"}, "label_extent"),
            ({"field_embeddings": True}, {}, "field_embeddings"),
            ({}, {"field_vectors": True}, "field_vectors"),
        ],
    )
    def test_refuses_settings_that_drop_or_blur_background(
        self, chips: dict, masks: dict, match: str
    ) -> None:
        data = self._data(**chips)
        data["stages"]["masks"].update(masks)
        with pytest.raises(ConfigError, match=match):
            DatasetConfig.from_dict(data)

    def test_refuses_a_scale(self) -> None:
        data = self._data()
        data["stages"]["scale"] = {"percent": 50}
        with pytest.raises(ConfigError, match=r"stages\.scale"):
            DatasetConfig.from_dict(data)

    def test_needs_a_year(self) -> None:
        data = self._data()
        del data["year"]
        with pytest.raises(ConfigError, match="needs year"):
            DatasetConfig.from_dict(data)

    def test_path_resolves_against_the_config_file(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.config import load_config

        path = tmp_path / "cfg" / "bg.yaml"
        path.parent.mkdir()
        path.write_text(
            "fields_file: f.parquet\nyear: 2023\nstages:\n  chips:\n"
            "    background_cells: ../work/sel.parquet\n    min_coverage: 0\n"
            "  masks:\n    field_vectors: false\n"
        )
        config = load_config(path)
        assert config.stages.chips.background_cells == str(tmp_path / "work/sel.parquet")
        # The provenance keeps the reference as written.
        written = config.config_dict()["stages"]["chips"]["background_cells"]
        assert written == "../work/sel.parquet"


class TestBackgroundPipeline:
    """reproject -> chips -> boundaries -> masks -> stac on selected background cells."""

    def _run(self, tmp_path: Path, **stages: dict) -> pipeline.PipelineContext:
        selection = write_selection(tmp_path)
        ctx = pipeline.build_context(background_config(tmp_path, selection, **stages))
        pipeline.run_pipeline(ctx, ["reproject", "chips", "boundaries", "masks", "stac"])
        return ctx

    def test_every_empty_cell_becomes_a_chip_offshore_included(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path)
        # The offshore cell lies far outside the fields' bounds; the cell with a field
        # is not background and is dropped.
        assert chip_ids(ctx.chips_path) == ["ftw-32UNA0001", "ftw-32UNA0002"]
        frame = gpd.read_parquet(ctx.chips_path)
        assert frame["background"].all()
        assert (frame["field_coverage_pct"] == 0).all()
        assert dict(zip(frame["id"], frame["background_class"], strict=True)) == {
            "ftw-32UNA0001": "land",
            "ftw-32UNA0002": "ocean",
        }

    def test_chips_result_counts_the_kept_cells(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path)
        assert ctx.chips_result.total_cells == 2
        assert ctx.chips_result.cells_with_coverage == 0

    def test_a_field_next_to_a_cell_is_reported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A cell a few metres east of the second field: no coverage, but the mask grid
        # snaps outward past the cell and reaches the field's boundary.
        cells = {"ftw-32UNA0001": ("land", box(9.51505, 50.000, 9.52505, 50.010))}
        selection = write_selection(tmp_path, cells)
        ctx = pipeline.build_context(background_config(tmp_path, selection))
        with caplog.at_level(logging.WARNING):
            pipeline.run_pipeline(ctx, ["reproject", "chips", "boundaries", "masks"])
        assert chip_ids(ctx.chips_path) == ["ftw-32UNA0001"]
        assert ctx.labelled_background_chips == ["ftw-32UNA0001_2023"]
        assert any("field pixels" in m and "ftw-32UNA0001" in m for m in caplog.messages)

    def test_clean_masks_report_nothing(self, tmp_path: Path) -> None:
        assert self._run(tmp_path).labelled_background_chips == []

    def test_a_selection_whose_cells_all_hold_fields_builds_no_chip(self, tmp_path: Path) -> None:
        cells = {"ftw-32UNA0003": CELLS["ftw-32UNA0003"]}
        selection = write_selection(tmp_path, cells)
        ctx = pipeline.build_context(background_config(tmp_path, selection))
        pipeline.run_pipeline(ctx, ["reproject", "chips", "boundaries", "masks", "stac"])
        assert chip_ids(ctx.chips_path) == []
        assert ctx.stac_result.total_items == 0

    def test_masks_of_every_type_are_all_background(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path)
        for subdir, result in ctx.masks_results.items():
            assert result.total_created == 2, (subdir, result.masks_skipped)
            assert result.total_skipped == 0
            for made in result.masks_created:
                with rasterio.open(made.output_path) as src:
                    assert not np.any(src.read(1)), made.output_path
        assert set(ctx.masks_results) == {
            "instance",
            "semantic_2class",
            "semantic_3class",
            "decode_boundary",
            "decode_distance",
        }

    def test_skip_existing_keeps_the_all_zero_masks(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path, masks={"skip_existing": True})
        pipeline.run_pipeline(ctx, ["masks"])
        for result in ctx.masks_results.values():
            assert result.total_created == 0
            assert result.masks_existing == 2

    def test_items_say_they_are_background(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path)
        items = sorted(ctx.output_dir.glob("chips/*/*/*_2023.json"))
        assert [p.stem for p in items] == ["ftw-32UNA0001_2023", "ftw-32UNA0002_2023"]
        props = json.loads(items[1].read_text())["properties"]
        assert props["ftw:background"] is True
        assert props["ftw:source_dataset"] == "xx_2023"
        assert props["ftw:background_class"] == "ocean"
        assert props["ftw:calendar_year"] == 2023
        assert props["ftw:field_coverage_pct"] == 0
        collection = json.loads((ctx.output_dir / "collection.json").read_text())
        assert collection["ftw:background"] is True
        assert collection["ftw:min_coverage_pct"] == 0

    def test_the_collection_lists_no_register_files(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path)
        collection = json.loads((ctx.output_dir / "collection.json").read_text())
        # The fields files hold the whole register; its field collection publishes them.
        assert set(collection["assets"]) == {"chips", "items"}
        assert "field_boundaries" not in collection["item_assets"]
        # The extent is the chips', which reach the offshore cell far from the fields.
        xmin, ymin, xmax, ymax = collection["extent"]["spatial"]["bbox"][0]
        assert (xmin, ymin) == pytest.approx((9.52, 50.0))
        assert (xmax, ymax) == pytest.approx((9.91, 50.31))
        for path in ctx.output_dir.glob("chips/*/*/*_2023.json"):
            assert "field_boundaries" not in json.loads(path.read_text())["assets"]
        assert not list(ctx.output_dir.glob("chips/*/*/*_fields.parquet"))

    def test_the_extent_is_the_year_and_widens_to_the_imagery(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import refresh_temporal_extent

        ctx = self._run(tmp_path)
        path = ctx.output_dir / "collection.json"
        interval = json.loads(path.read_text())["extent"]["temporal"]["interval"][0]
        assert interval == ["2023-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]
        # A chip dated past the year (as its imagery can be) widens it, without a fields asset.
        item_path = sorted(ctx.output_dir.glob("chips/*/*/*_2023.json"))[0]
        item = json.loads(item_path.read_text())
        item["properties"]["end_datetime"] = "2024-02-01T00:00:00Z"
        item_path.write_text(json.dumps(item))
        # Without the build's year (the provenance `ftwd run` embeds) the extent stays.
        assert refresh_temporal_extent(ctx.output_dir) is False
        collection = json.loads(path.read_text())
        collection["ftw:config"] = {"config": {"year": 2023}}
        path.write_text(json.dumps(collection))
        assert refresh_temporal_extent(ctx.output_dir) is True
        widened = json.loads(path.read_text())["extent"]["temporal"]["interval"][0]
        assert widened == ["2023-01-01T00:00:00Z", "2024-02-01T00:00:00Z"]

    def test_a_build_without_chips_falls_back_to_the_fields_extent(self, tmp_path: Path) -> None:
        cells = {"ftw-32UNA0003": CELLS["ftw-32UNA0003"]}
        ctx = pipeline.build_context(background_config(tmp_path, write_selection(tmp_path, cells)))
        pipeline.run_pipeline(ctx, ["reproject", "chips", "boundaries", "masks", "stac"])
        collection = json.loads((ctx.output_dir / "collection.json").read_text())
        assert collection["extent"]["spatial"]["bbox"][0] == pytest.approx(
            [9.5, 50.0, 9.515, 50.003]
        )

    def test_docs_build_the_chip_tiles_and_the_background_style_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api import tiles

        built: list[str] = []

        def fake_build(_source: Path, out: Path, _spec: object) -> Path:
            built.append(out.name)
            out.write_bytes(b"pmtiles")
            return out

        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: True)
        monkeypatch.setattr(tiles, "build_pmtiles", fake_build)
        ctx = self._run(tmp_path)
        pipeline.run_pipeline(ctx, ["docs"])
        assert built == ["chips.pmtiles"]
        assert sorted(p.name for p in (ctx.output_dir / "styles").iterdir()) == ["background.json"]
        readme = (ctx.output_dir / "README.md").read_text()
        assert (
            "**Chips by where they lie** (the default view): background chips coloured by" in readme
        )
        collection = json.loads((ctx.output_dir / "collection.json").read_text())
        assert "fields_tiles" not in collection["assets"]
        assert "chips_tiles" in collection["assets"]

    def test_docs_describe_the_background_chips(self, tmp_path: Path) -> None:
        ctx = self._run(tmp_path, docs={"pmtiles": False})
        # The docs read the chips alone: they run without the fields file.
        ctx.output_fields_path.unlink()
        pipeline.run_pipeline(ctx, ["docs"])
        readme = (ctx.output_dir / "README.md").read_text()
        agents = (ctx.output_dir / "AGENTS.md").read_text()
        assert "2 background chips of the source dataset `xx_2023`" in readme
        assert "| land (at least 99% on land) | 1 |" in readme
        assert "| ocean (no land: sea, or a lake outside every admin unit) | 1 |" in readme
        assert "all of them 0: `instance_mask`" in readme
        assert "field polygon" not in readme.lower()
        assert "## Crops" not in readme
        assert "### Chips by where they lie" in agents
        assert "-- result: land | 1" in agents
        assert "Field polygons intersecting" not in agents
        assert "`ftw:background_class`: for a background chip, where it lies" in agents
        # All-zero masks: nothing about boundary lines or the DECODE ring.
        for text in (readme, agents):
            assert "boundary line" not in text.lower() and "DECODE" not in text.replace(
                "decode_", ""
            )
        assert "- Masks are 10 m per pixel, on each chip's own UTM zone grid" in readme
        assert "all of them 0: `instance_mask`" in agents
        collection = json.loads((ctx.output_dir / "collection.json").read_text())
        assert collection["assets"]["chips"]["title"] == "Chip definitions"

    def test_the_download_stage_redraws_the_previews_at_the_fixed_stretch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.imagery import background_previews

        calls: list[Path] = []
        monkeypatch.setattr(pipeline, "download_imagery_for_catalog", lambda **_kw: None)
        monkeypatch.setattr(
            background_previews,
            "restretch_background_previews",
            lambda out, **_kw: calls.append(out) or background_previews.RestretchResult(),
        )
        ctx = self._run(tmp_path)
        pipeline.stage_download_images(ctx)
        assert calls == [ctx.output_dir]

    def test_other_years_are_not_built(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path, {**CELLS, **MANY}, years=(2022, 2023))
        config = background_config(tmp_path, selection)
        ctx = pipeline.build_context(config)
        pipeline.run_pipeline(ctx, ["reproject", "chips"])
        in_2023 = duckdb.sql(
            f"SELECT list(id ORDER BY id) FROM '{selection}' WHERE year = 2023"
        ).fetchone()[0]
        assert chip_ids(ctx.chips_path) == [i for i in in_2023 if i != "ftw-32UNA0003"]

    def test_a_stale_selection_stops_the_chips_stage(self, tmp_path: Path) -> None:
        selection = write_selection(tmp_path)
        frame = gpd.read_parquet(selection)
        frame["stale"] = True
        frame.to_parquet(selection)
        ctx = pipeline.build_context(background_config(tmp_path, selection))
        with pytest.raises(StageInputError, match="stale"):
            pipeline.run_pipeline(ctx, ["reproject", "chips"])

    def test_admin_names_fall_back_to_the_nearest_unit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict] = []
        monkeypatch.setattr(admin_names, "add_admin_names", lambda _path, **kw: calls.append(kw))
        self._run(tmp_path, chips={"admin_names": True})
        assert calls == [{"nearest": True}]


class TestNormalChipsUnchanged:
    def test_admin_names_without_the_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict] = []
        monkeypatch.setattr(admin_names, "add_admin_names", lambda _path, **kw: calls.append(kw))
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(write_fields(tmp_path)),
                "output_dir": str(tmp_path / "out"),
                "year": 2023,
                "stages": {
                    "chips": {"admin_names": True, "crop_stats": False},
                },
            }
        )
        ctx = pipeline.build_context(config)
        grid = tmp_path / "grid.parquet"
        gpd.GeoDataFrame(
            {"id": ["ftw-32UNA0003"]}, geometry=[CELLS["ftw-32UNA0003"][1]], crs="EPSG:4326"
        ).to_parquet(grid)
        ctx.config.stages.chips.grid_file = str(grid)
        pipeline.run_pipeline(ctx, ["reproject", "chips"])
        assert calls == [{"nearest": False}]
        columns = set(gpd.read_parquet(ctx.chips_path).columns)
        assert not columns & {"background", "source_dataset", "background_class"}

    def test_the_download_stage_keeps_field_previews_as_they_are(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.imagery import background_previews

        calls: list[Path] = []
        monkeypatch.setattr(pipeline, "download_imagery_for_catalog", lambda **_kw: None)
        monkeypatch.setattr(
            background_previews,
            "restretch_background_previews",
            lambda out, **_kw: calls.append(out),
        )
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(write_fields(tmp_path)),
                "output_dir": str(tmp_path / "out"),
                "year": 2023,
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        (ctx.output_dir / "collection.json").write_text("{}")
        pipeline.stage_download_images(ctx)
        assert calls == []
