"""Tests for the stage-based pipeline orchestration."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import duckdb
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from ftw_dataset_tools.api import crop_stats, field_ids, field_stats, pipeline
from ftw_dataset_tools.api import tiles as tiles_module
from ftw_dataset_tools.api.config import ClassFilter, ClassFilterError, DatasetConfig
from ftw_dataset_tools.api.geo import detect_crs
from ftw_dataset_tools.api.pipeline import StageInputError


def _config(fields_file: Path, output_dir: Path, **kwargs: object) -> DatasetConfig:
    data: dict = {"fields_file": str(fields_file), "output_dir": str(output_dir)}
    data.update(kwargs)  # type: ignore[arg-type]
    return DatasetConfig.from_dict(data)


class TestMaskTypeRegistries:
    """A mask type has to be registered in several places to actually work.

    Adding one to VALID_MASK_TYPES but forgetting the pipeline mapping makes
    ``create-dataset`` silently skip it; forgetting the STAC map makes the file
    get written but never referenced by any item. These guard that drift.
    """

    def test_every_valid_mask_type_is_in_the_pipeline_mapping(self) -> None:
        from ftw_dataset_tools.api.config import VALID_MASK_TYPES
        from ftw_dataset_tools.api.pipeline import _MASK_TYPE_MAPPING

        mapped = {type_name for _, _, type_name in _MASK_TYPE_MAPPING}
        assert mapped == set(VALID_MASK_TYPES)

    def test_every_valid_mask_type_is_a_mask_type_enum_member(self) -> None:
        from ftw_dataset_tools.api.config import VALID_MASK_TYPES
        from ftw_dataset_tools.api.masks import MaskType

        assert {m.value for m in MaskType} == set(VALID_MASK_TYPES)

    def test_every_mask_type_can_become_a_stac_asset(self) -> None:
        from ftw_dataset_tools.api.pipeline import _MASK_TYPE_MAPPING
        from ftw_dataset_tools.api.stac import _get_mask_title

        for mask_type, subdir_name, _ in _MASK_TYPE_MAPPING:
            title = _get_mask_title(subdir_name)
            # The fallback title means the type was never given a real one.
            assert title != f"{subdir_name} mask", f"{mask_type.value} has no STAC title"

    def test_defaults_are_a_subset_of_valid_types(self) -> None:
        from ftw_dataset_tools.api.config import DEFAULT_MASK_TYPES, VALID_MASK_TYPES

        assert set(DEFAULT_MASK_TYPES) <= set(VALID_MASK_TYPES)

    def test_derived_mask_types_agree_between_config_and_masks(self) -> None:
        # config.py holds the string copy so validation need not import api.masks;
        # a mismatch means config would enforce a dependency masks does not honour.
        from ftw_dataset_tools.api.config import DERIVED_MASK_SOURCE, DERIVED_MASK_TYPES
        from ftw_dataset_tools.api.masks import _DERIVED_MASK_TYPES, MaskType

        assert {m.value for m in _DERIVED_MASK_TYPES} == set(DERIVED_MASK_TYPES)
        assert MaskType.SEMANTIC_2_CLASS.value == DERIVED_MASK_SOURCE

    def test_derived_mask_types_are_valid_types(self) -> None:
        from ftw_dataset_tools.api.config import (
            DERIVED_MASK_SOURCE,
            DERIVED_MASK_TYPES,
            VALID_MASK_TYPES,
        )

        assert set(DERIVED_MASK_TYPES) <= set(VALID_MASK_TYPES)
        assert DERIVED_MASK_SOURCE in VALID_MASK_TYPES

    def test_every_mask_type_is_in_the_stac_asset_registry(self) -> None:
        from ftw_dataset_tools.api.pipeline import _MASK_TYPE_MAPPING
        from ftw_dataset_tools.api.stac import _MASK_TYPE_BY_ASSET_NAME

        # A mask type missing here gets written to disk but silently dropped
        # from the STAC items.
        expected = {subdir_name: mask_type for mask_type, subdir_name, _ in _MASK_TYPE_MAPPING}
        assert expected == _MASK_TYPE_BY_ASSET_NAME


class TestResolveStages:
    """Tests for stage selection logic."""

    def test_full_run_gates_disabled_imagery(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        stages = pipeline.resolve_stages(config=config)
        # select_images defaults enabled; download_images and splits default disabled.
        assert stages == [
            "reproject",
            "chips",
            "boundaries",
            "masks",
            "stac",
            "select_images",
            "docs",
        ]

    def test_download_enabled_included(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"download_images": {"enabled": True}}}
        )
        assert "download_images" in pipeline.resolve_stages(config=config)

    def test_only_forces_single_stage(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"download_images": {"enabled": False}}}
        )
        # --only forces a stage even if its config is disabled.
        assert pipeline.resolve_stages(only="download_images", config=config) == ["download_images"]

    def test_from_and_through(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert pipeline.resolve_stages(from_stage="masks", config=config) == [
            "masks",
            "stac",
            "select_images",
            "docs",
        ]
        assert pipeline.resolve_stages(through_stage="chips", config=config) == [
            "reproject",
            "chips",
        ]

    def test_unknown_stage_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown stage"):
            pipeline.resolve_stages(only="bogus")

    def test_splits_run_only_with_a_split_type(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert "splits" not in pipeline.resolve_stages(config=config)
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"splits": {"split_type": "predefined"}}}
        )
        assert "splits" in pipeline.resolve_stages(config=config)

    def test_scale_runs_only_below_100_percent(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"scale": {"percent": 10}, "splits": {"split_type": "block3x3-hash"}},
            }
        )
        assert pipeline.resolve_stages(through_stage="splits", config=config) == [
            "reproject",
            "chips",
            "scale",
            "splits",
        ]


class TestBuildContext:
    """Tests for context construction and temporal detection."""

    def test_missing_input_raises(self, tmp_path: Path) -> None:
        config = _config(tmp_path / "nope.parquet", tmp_path / "out")
        with pytest.raises(FileNotFoundError, match="Fields file not found"):
            pipeline.build_context(config)

    def test_derived_paths_and_name(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        out = tmp_path / "out"
        config = _config(sample_geoparquet_4326, out, name="myds", year=2023)
        ctx = pipeline.build_context(config)
        assert ctx.field_dataset == "myds"
        assert ctx.output_fields_path == out.resolve() / "myds_fields.parquet"
        assert ctx.chips_path == out.resolve() / "myds_chips.parquet"
        assert ctx.boundary_lines_path == out.resolve() / "myds_boundary_lines.parquet"
        assert ctx.chips_base_dir == out.resolve() / "chips"
        assert ctx.effective_year == 2023
        assert ctx.has_temporal is True

    def test_name_defaults_to_stem(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        assert ctx.field_dataset == sample_geoparquet_4326.stem

    def test_no_temporal_without_year_or_column(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out")
        ctx = pipeline.build_context(config)
        assert ctx.has_temporal is False
        assert ctx.effective_year is None

    def test_all_null_datetime_column_fails_before_year_stages(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.stac import TemporalExtentError

        fields = tmp_path / "lu.parquet"
        gpd.GeoDataFrame(
            {"id": [1], "determination_datetime": [None]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).astype({"determination_datetime": "datetime64[ns]"}).to_parquet(fields)
        ctx = pipeline.build_context(_config(fields, tmp_path / "out"))

        assert ctx.has_temporal is False
        with pytest.raises(TemporalExtentError, match="no usable values"):
            pipeline.run_pipeline(ctx, ["reproject", "masks"])
        assert not (tmp_path / "out").exists()
        # Stages that need no year are not blocked.
        pipeline._validate_stage_selection(ctx, ["reproject", "chips"])

    def test_build_context_does_not_create_output_dir(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        config = _config(sample_geoparquet_4326, out, year=2023)
        pipeline.build_context(config)
        # Directory creation is deferred to run_pipeline (after validation).
        assert not out.exists()


class TestStageValidation:
    """Tests for front-loaded validation in run_pipeline."""

    def test_forced_splits_without_split_type(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        with pytest.raises(ValueError, match="The splits stage is off"):
            pipeline.run_pipeline(ctx, ["splits"])

    def test_year_stage_requires_temporal(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out")
        ctx = pipeline.build_context(config)
        with pytest.raises(ValueError, match="Cannot determine temporal extent"):
            pipeline.run_pipeline(ctx, ["stac"])

    def test_validation_runs_before_output_dir_created(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        config = _config(sample_geoparquet_4326, out)
        ctx = pipeline.build_context(config)
        with pytest.raises(ValueError, match="Cannot determine temporal extent"):
            pipeline.run_pipeline(ctx, ["masks"])
        assert not out.exists()


class TestStageInputErrors:
    """Standalone stages should error clearly when inputs are missing."""

    def test_chips_requires_reprojected_fields(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        with pytest.raises(StageInputError, match="reproject"):
            pipeline.stage_chips(ctx)

    def test_masks_requires_chips(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        with pytest.raises(StageInputError, match="chips"):
            pipeline.stage_masks(ctx)


class TestMasksSkippedReporting:
    """Per-cell mask failures must be logged and accumulated on the context."""

    def test_boundary_width_reaches_create_masks(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import masks
        from ftw_dataset_tools.api.config import DatasetConfig

        seen: dict = {}

        def fake_create_masks(**kwargs):
            seen.update(kwargs)
            return {}

        monkeypatch.setattr(masks, "create_masks", fake_create_masks)
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "name": "ds",
                "year": 2024,
                "stages": {
                    "masks": {"resolution": 2.5, "boundary_width_m": 10, "field_vectors": False}
                },
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()
        gpd.GeoDataFrame(
            {"id": ["g1"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        pipeline.stage_masks(ctx)

        assert (seen["resolution"], seen["boundary_width"]) == (2.5, 10)

    def test_skipped_masks_are_logged_and_accumulated(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        from ftw_dataset_tools.api import masks
        from ftw_dataset_tools.api.config import DatasetConfig

        recurring_reason = "ValueError: invalid literal for int() with base 10: '1.0'"

        def fake_create_masks(**_kwargs):
            return {
                masks.MaskType.INSTANCE: masks.CreateMasksResult(
                    masks_created=[],
                    masks_skipped=[
                        ("g1", recurring_reason),
                        ("g2", recurring_reason),
                        ("g3", recurring_reason),
                        ("g4", "TimeoutError: boom"),
                    ],
                    field_dataset="ds",
                )
            }

        monkeypatch.setattr(masks, "create_masks", fake_create_masks)

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "name": "ds",
                "year": 2024,
                "stages": {"masks": {"mask_types": ["instance"], "field_vectors": False}},
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()

        gpd.GeoDataFrame(
            {"id": ["g1"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        pipeline.stage_masks(ctx)

        skip_logs = [r for r in caplog.records if r.message.startswith("Skipped")]
        assert all(r.levelname == "WARNING" for r in skip_logs)
        skip_logs = [r.message for r in skip_logs]
        # Two distinct reasons -> two log lines (well under the top-3 cap).
        assert len(skip_logs) == 2
        assert any(
            f"Skipped 4 instance mask(s): {recurring_reason} (x3)" in msg for msg in skip_logs
        )
        assert any(
            "Skipped 4 instance mask(s): TimeoutError: boom (x1)" in msg for msg in skip_logs
        )

    def test_no_skipped_log_when_nothing_was_skipped(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        from ftw_dataset_tools.api import masks
        from ftw_dataset_tools.api.config import DatasetConfig

        def fake_create_masks(**_kwargs):
            return {
                masks.MaskType.INSTANCE: masks.CreateMasksResult(
                    masks_created=[], masks_skipped=[], field_dataset="ds"
                )
            }

        monkeypatch.setattr(masks, "create_masks", fake_create_masks)

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "name": "ds",
                "year": 2024,
                "stages": {"masks": {"mask_types": ["instance"], "field_vectors": False}},
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()

        gpd.GeoDataFrame(
            {"id": ["g1"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        pipeline.stage_masks(ctx)

        assert not any(msg.startswith("Skipped") for msg in caplog.messages)

    def test_pool_restarts_are_logged(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        from ftw_dataset_tools.api import masks
        from ftw_dataset_tools.api.config import DatasetConfig

        def fake_create_masks(**_kwargs):
            return {
                masks.MaskType.INSTANCE: masks.CreateMasksResult(
                    masks_created=[], masks_skipped=[], field_dataset="ds", pool_restarts=2
                )
            }

        monkeypatch.setattr(masks, "create_masks", fake_create_masks)

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "name": "ds",
                "year": 2024,
                "stages": {"masks": {"mask_types": ["instance"], "field_vectors": False}},
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()

        gpd.GeoDataFrame(
            {"id": ["g1"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        pipeline.stage_masks(ctx)

        assert any(
            "Worker pool restarted 2 time(s)" in msg and "stages.masks.workers" in msg
            for msg in caplog.messages
        )

    def test_no_restart_log_when_zero(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        from ftw_dataset_tools.api import masks
        from ftw_dataset_tools.api.config import DatasetConfig

        def fake_create_masks(**_kwargs):
            return {
                masks.MaskType.INSTANCE: masks.CreateMasksResult(
                    masks_created=[], masks_skipped=[], field_dataset="ds"
                )
            }

        monkeypatch.setattr(masks, "create_masks", fake_create_masks)

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "name": "ds",
                "year": 2024,
                "stages": {"masks": {"mask_types": ["instance"], "field_vectors": False}},
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()

        gpd.GeoDataFrame(
            {"id": ["g1"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        pipeline.stage_masks(ctx)

        assert not any("Worker pool restarted" in msg for msg in caplog.messages)


class TestReprojectStage:
    """Tests for the reproject stage (no network required)."""

    def test_copies_4326_input(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        pipeline.stage_reproject(ctx)
        assert ctx.output_fields_path.exists()
        assert ctx.was_reprojected is False

    def test_explicit_4326_is_written_with_the_default_crs(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        """A declared EPSG:4326 won't intersect the chips' default OGC:CRS84 in DuckDB."""
        assert detect_crs(sample_geoparquet_4326).projjson is not None
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        pipeline.stage_reproject(ctx)
        written = detect_crs(ctx.output_fields_path)
        assert written.projjson is None
        assert written.authority_code == "EPSG:4326"
        assert ctx.was_reprojected is False
        source = gpd.read_parquet(sample_geoparquet_4326)
        rewritten = gpd.read_parquet(ctx.output_fields_path)
        assert list(rewritten.geometry.to_wkb()) == list(source.geometry.to_wkb())
        assert list(rewritten.columns) == list(source.columns)

    def test_reprojected_output_carries_the_default_crs(
        self,
        sample_geoparquet_3035: Path,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """geoparquet-io's reproject declares EPSG:4326 explicitly; the stage drops it."""

        def fake_reproject(_src, dst, target_crs):
            assert target_crs == "EPSG:4326"
            Path(dst).write_bytes(sample_geoparquet_4326.read_bytes())

        monkeypatch.setattr(pipeline, "reproject", fake_reproject)
        config = _config(sample_geoparquet_3035, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        pipeline.stage_reproject(ctx)
        written = detect_crs(ctx.output_fields_path)
        assert ctx.was_reprojected is True
        assert written.projjson is None
        assert written.authority_code == "EPSG:4326"
        assert not list(ctx.output_dir.glob("*.default-crs.parquet"))

    def test_default_crs_input_is_copied(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        default = tmp_path / "default.parquet"
        pipeline._write_default_crs(sample_geoparquet_4326, default)
        config = _config(default, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        pipeline.stage_reproject(ctx)
        assert ctx.output_fields_path.read_bytes() == default.read_bytes()

    def test_skip_reproject_errors_on_non_4326(
        self, sample_geoparquet_3035: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_3035, tmp_path / "out", year=2023, skip_reproject=True)
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        with pytest.raises(ValueError, match="EPSG:4326 is required"):
            pipeline.stage_reproject(ctx)


class TestInvalidFieldGeometries:
    """Invalid source polygons are repaired once, so no line crosses a field's interior."""

    # A spike runs from the left edge into the field and back: ST_Boundary of the
    # invalid ring draws it as a line across the field.
    SPIKE = (
        "POLYGON ((18.002 40.002, 18.006 40.002, 18.006 40.006, 18.002 40.006, "
        "18.002 40.004, 18.0045 40.004, 18.002 40.004, 18.002 40.002))"
    )
    BOW_TIE = (
        "POLYGON ((18.007 40.002, 18.009 40.004, 18.009 40.002, 18.007 40.004, 18.007 40.002))"
    )

    def _ctx(self, tmp_path: Path) -> pipeline.PipelineContext:
        import shapely

        fields = tmp_path / "src.parquet"
        gpd.GeoDataFrame(
            {"id": [1, 2]},
            geometry=[shapely.from_wkt(self.SPIKE), shapely.from_wkt(self.BOW_TIE)],
            crs="EPSG:4326",
        ).to_parquet(fields)
        config = _config(
            fields,
            tmp_path / "out",
            year=2024,
            stages={
                "masks": {
                    "mask_types": ["instance", "semantic_3_class"],
                    "resolution": 2.5,
                    "workers": 1,
                }
            },
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        ctx.chips_base_dir.mkdir()
        gpd.GeoDataFrame(
            {"id": ["cell_001"], "field_coverage_pct": [20.0]},
            geometry=[box(18.0, 40.0, 18.01, 40.01)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        return ctx

    def test_hidden_fields_are_found_on_the_repaired_shapes(self, tmp_path: Path) -> None:
        import shapely

        fields = tmp_path / "dup.parquet"
        spike = shapely.from_wkt(self.SPIKE)
        gpd.GeoDataFrame(
            {"id": [1, 2]}, geometry=[spike, box(18.002, 40.002, 18.006, 40.006)], crs="EPSG:4326"
        ).to_parquet(fields)
        config = _config(
            fields, tmp_path / "out", year=2024, stages={"masks": {"drop_hidden_fields": True}}
        )
        ctx = pipeline.build_context(config)
        pipeline.run_pipeline(ctx, ["reproject", "filter"])

        # Repaired, field 1 is field 2's square, which is burned over it.
        assert ctx.repair_result.repaired == 1
        assert ctx.hidden_result.dropped == 1
        kept = gpd.read_parquet(ctx.field_polygons_path)
        assert kept["id"].tolist() == [2]
        assert kept.is_valid.all()

    def test_reproject_repairs_the_fields(self, tmp_path: Path) -> None:
        import shapely

        ctx = self._ctx(tmp_path)
        pipeline.stage_reproject(ctx)
        assert ctx.repair_result is not None
        assert ctx.repair_result.repaired == 2
        written = gpd.read_parquet(ctx.output_fields_path)
        assert written.is_valid.all()
        assert written.geometry[0].equals(box(18.002, 40.002, 18.006, 40.006))
        assert shapely.get_num_geometries(written.geometry[1]) == 2

    def test_no_line_pixels_inside_a_repaired_field(self, tmp_path: Path) -> None:
        import numpy as np
        import rasterio
        import shapely
        from rasterio.features import geometry_mask

        from ftw_dataset_tools.api.chip_grid import reprojector

        ctx = self._ctx(tmp_path)
        pipeline.run_pipeline(ctx, ["reproject", "boundaries", "masks"])

        chip = next(ctx.chips_base_dir.rglob("*_semantic_3_class.tif")).parent
        with rasterio.open(next(chip.glob("*_semantic_3_class.tif"))) as src:
            semantic, transform, crs = src.read(1), src.transform, src.crs
        with rasterio.open(next(chip.glob("*_instance.tif"))) as src:
            instance = src.read(1)
        # The shapes the repair gives: the field without its spike, the bow tie's triangles.
        expected = {
            1: box(18.002, 40.002, 18.006, 40.006),
            2: shapely.from_wkt(
                "MULTIPOLYGON (((18.007 40.002, 18.008 40.003, 18.007 40.004, 18.007 40.002)), "
                "((18.009 40.002, 18.009 40.004, 18.008 40.003, 18.009 40.002)))"
            ),
        }
        to_mask = reprojector("EPSG:4326", crs)
        for field_id, shape in expected.items():
            # Two pixels in from the field's edge: no boundary line may reach here.
            interior = shapely.transform(shape, to_mask).buffer(-5.0)
            inside = ~geometry_mask([interior], semantic.shape, transform)
            assert inside.sum() > 100
            assert not (semantic[inside] == 2).any(), field_id
            assert (instance[inside] == field_id).all(), field_id
        assert np.isin(np.unique(instance), [0, 1, 2]).all()


class TestRunPipelineProvenance:
    """End-to-end (no network): run only the reproject stage via run_pipeline."""

    def test_writes_provenance_and_runs_reproject(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        config = _config(sample_geoparquet_4326, out, name="ds", year=2023)
        provenance = config.provenance_dict()
        ctx = pipeline.build_context(config, provenance=provenance)
        pipeline.run_pipeline(ctx, ["reproject"])

        assert ctx.output_fields_path.exists()
        prov_file = ctx.output_dir / "ftwd-config.resolved.yaml"
        assert prov_file.exists()


def _fields_with_classes(tmp_path: Path) -> Path:
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3], "crop": ["wheat", "water", "maize"]},
        geometry=[
            box(10.0, 50.0, 10.01, 50.01),
            box(10.02, 50.0, 10.03, 50.01),
            box(10.0, 50.02, 10.01, 50.03),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "fields_crop.parquet"
    gdf.to_parquet(path)
    return path


class TestLocalGridSubset:
    """Tests for bbox-subsetting a local grid before chips loads it."""

    def _ctx(self, fields_path: Path, out_dir: Path) -> pipeline.PipelineContext:
        config = DatasetConfig.from_dict({"fields_file": str(fields_path)})
        ctx = pipeline.PipelineContext(
            config=config,
            fields_input=fields_path,
            output_dir=out_dir,
            field_dataset="t",
            effective_year=None,
            has_temporal=False,
        )
        ctx.field_polygons_path = fields_path  # fields file carries a bbox column
        out_dir.mkdir(parents=True, exist_ok=True)
        return ctx

    def _write_grid(self, path: Path) -> None:
        import duckdb

        conn = duckdb.connect()
        # Three cells; only the first overlaps the fields' [0.2,0.2,0.8,0.8] extent.
        conn.execute(
            f"""
            COPY (
                SELECT * FROM (VALUES
                    ('a', {{'xmin': 0.0, 'ymin': 0.0, 'xmax': 1.0, 'ymax': 1.0}}),
                    ('b', {{'xmin': 1.0, 'ymin': 0.0, 'xmax': 2.0, 'ymax': 1.0}}),
                    ('c', {{'xmin': 5.0, 'ymin': 5.0, 'xmax': 6.0, 'ymax': 6.0}})
                ) AS t(id, bbox)
            ) TO '{path}' (FORMAT PARQUET)
            """
        )
        conn.close()

    def _write_fields(self, path: Path) -> None:
        import duckdb

        conn = duckdb.connect()
        conn.execute(
            f"""
            COPY (SELECT 1 AS id, {{'xmin': 0.2, 'ymin': 0.2, 'xmax': 0.8, 'ymax': 0.8}} AS bbox)
            TO '{path}' (FORMAT PARQUET)
            """
        )
        conn.close()

    def test_subset_keeps_only_overlapping_cells(self, tmp_path: Path) -> None:
        import duckdb

        fields = tmp_path / "fields.parquet"
        grid = tmp_path / "grid.parquet"
        self._write_fields(fields)
        self._write_grid(grid)
        ctx = self._ctx(fields, tmp_path / "out")

        subset = pipeline._subset_local_grid(ctx, str(grid))
        ids = [r[0] for r in duckdb.connect().execute(f"SELECT id FROM '{subset}'").fetchall()]
        assert ids == ["a"]  # only the overlapping cell survives

    def test_grid_without_bbox_is_passed_through(self, tmp_path: Path) -> None:
        import duckdb

        fields = tmp_path / "fields.parquet"
        self._write_fields(fields)
        grid = tmp_path / "nobbox.parquet"
        duckdb.connect().execute(f"COPY (SELECT 'a' AS id) TO '{grid}' (FORMAT PARQUET)")
        ctx = self._ctx(fields, tmp_path / "out")
        # No bbox column -> return the original path unchanged (no subset written).
        assert pipeline._subset_local_grid(ctx, str(grid)) == str(grid)


class TestFilterStage:
    """Tests for the optional class-filter stage (no network required)."""

    def test_field_polygons_path_switches_with_filter(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", name="ds", year=2023)
        # Without a filter, downstream reads the full reprojected fields file.
        ctx = pipeline.build_context(config)
        assert ctx.field_polygons_path == ctx.output_fields_path
        assert ctx.field_polygons_producer == "reproject"

        # With a filter, downstream reads the filtered file.
        config.class_filter = ClassFilter("crop", ["wheat"], ["water"])
        ctx2 = pipeline.build_context(config)
        assert ctx2.field_polygons_path.name == "ds_fields_filtered.parquet"
        assert ctx2.field_polygons_producer == "filter"

    def test_resolve_stages_gates_filter_on_config(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        assert "filter" not in pipeline.resolve_stages(config=config)
        config.class_filter = ClassFilter("crop", ["wheat"], ["water"])
        assert "filter" in pipeline.resolve_stages(config=config)

    def test_run_reproject_then_filter_writes_filtered(self, tmp_path: Path) -> None:
        fields = _fields_with_classes(tmp_path)
        config = _config(fields, tmp_path / "out", name="ds", year=2023)
        config.class_filter = ClassFilter("crop", ["wheat", "maize"], ["water"])
        ctx = pipeline.build_context(config)
        pipeline.run_pipeline(ctx, ["reproject", "filter"])

        assert ctx.output_fields_path.exists()  # full source preserved
        assert ctx.field_polygons_path.exists()  # filtered field polygons
        import duckdb

        rows = (
            duckdb.connect()
            .execute(f"SELECT DISTINCT crop FROM '{ctx.field_polygons_path}'")
            .fetchall()
        )
        assert {r[0] for r in rows} == {"wheat", "maize"}

    def test_unhandled_class_aborts(self, tmp_path: Path) -> None:
        fields = _fields_with_classes(tmp_path)  # has wheat/water/maize
        config = _config(fields, tmp_path / "out", name="ds", year=2023)
        config.class_filter = ClassFilter("crop", ["wheat"], ["water"])  # maize unhandled
        ctx = pipeline.build_context(config)
        with pytest.raises(ClassFilterError, match="not covered"):
            pipeline.run_pipeline(ctx, ["reproject", "filter"])

    def test_masks_requires_filtered_fields_when_configured(self, tmp_path: Path) -> None:
        fields = _fields_with_classes(tmp_path)
        config = _config(fields, tmp_path / "out", name="ds", year=2023)
        config.class_filter = ClassFilter("crop", ["wheat", "maize"], ["water"])
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        ctx.chips_path.touch()  # chips present so we reach the field-polygons check
        # filtered fields do not exist yet -> error points at the filter stage.
        with pytest.raises(StageInputError, match="filter"):
            pipeline.stage_masks(ctx)

    def test_stac_requires_filtered_fields_when_configured(self, tmp_path: Path) -> None:
        """A missing filtered-fields file must name the stage that produces it."""
        fields = _fields_with_classes(tmp_path)
        config = _config(fields, tmp_path / "out", name="ds", year=2023)
        config.class_filter = ClassFilter("crop", ["wheat", "maize"], ["water"])
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        for path in (ctx.chips_path, ctx.output_fields_path, ctx.boundary_lines_path):
            path.touch()
        # filtered fields do not exist yet -> error points at the filter stage.
        with pytest.raises(StageInputError, match="filter"):
            pipeline.stage_stac(ctx)


class TestDropHiddenFields:
    """stages.masks.drop_hidden_fields: fields the instance mask can't show get no lines."""

    HOST = box(18.002, 40.002, 18.006, 40.006)
    # Nested inside HOST: burned after it (larger fields go first), so it shows and stays.
    SLIVER = box(18.0035, 40.0035, 18.0045, 40.0045)
    DUPLICATE = box(18.007, 40.002, 18.009, 40.004)

    def _ctx(
        self, tmp_path: Path, name: str, ids: tuple = (1, 2, 3, 4), **masks: object
    ) -> pipeline.PipelineContext:
        fields = tmp_path / f"src_{name}.parquet"
        gpd.GeoDataFrame(
            {"id": list(ids), "crop": ["wheat", "wheat", "maize", "rye"]},
            geometry=[self.SLIVER, self.HOST, self.DUPLICATE, self.DUPLICATE],
            crs="EPSG:4326",
        ).to_parquet(fields)
        mask_cfg = {
            "mask_types": ["instance", "semantic_3_class"],
            "resolution": 2.5,
            "workers": 1,
            **masks,
        }
        config = _config(fields, tmp_path / name, name="ds", year=2024, stages={"masks": mask_cfg})
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        ctx.chips_base_dir.mkdir()
        gpd.GeoDataFrame(
            {"id": ["cell_001"], "field_coverage_pct": [20.0]},
            geometry=[box(18.0, 40.0, 18.01, 40.01)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        return ctx

    @staticmethod
    def _masks(ctx: pipeline.PipelineContext) -> dict:
        import rasterio

        chip = next(ctx.chips_base_dir.rglob("*_instance.tif")).parent
        out = {"dir": chip}
        for kind in ("instance", "semantic_3_class"):
            with rasterio.open(next(chip.glob(f"*_{kind}.tif"))) as src:
                out[kind], out["transform"], out["crs"] = src.read(1), src.transform, src.crs
        return out

    @staticmethod
    def _inside(masks: dict, shape, inset_m: float = 5.0):
        import shapely
        from rasterio.features import geometry_mask

        from ftw_dataset_tools.api.chip_grid import reprojector

        interior = shapely.transform(shape, reprojector("EPSG:4326", masks["crs"]))
        interior = interior.buffer(-inset_m)
        return ~geometry_mask([interior], masks["instance"].shape, masks["transform"])

    def test_off_changes_nothing(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "off")
        assert ctx.field_polygons_path == ctx.output_fields_path
        assert "filter" not in pipeline.resolve_stages(config=ctx.config)
        masks = ctx.config.config_dict()["stages"]["masks"]
        assert "drop_hidden_fields" not in masks
        assert "hidden_field_share" not in masks

    def test_filter_stage_drops_hidden_fields(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "on", drop_hidden_fields=True)
        assert ctx.field_polygons_path.name == "ds_fields_filtered.parquet"
        assert ctx.field_polygons_producer == "filter"
        assert "filter" in pipeline.resolve_stages(config=ctx.config)

        pipeline.run_pipeline(ctx, ["reproject", "filter"])

        assert ctx.hidden_result is not None
        assert ctx.hidden_result.dropped == 1
        assert gpd.read_parquet(ctx.field_polygons_path)["id"].tolist() == [1, 2, 4]
        assert gpd.read_parquet(ctx.output_fields_path)["id"].tolist() == [1, 2, 3, 4]

    def test_later_stages_refuse_fields_filtered_with_another_setting(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "stale")
        ctx.config.class_filter = ClassFilter("crop", ["wheat", "maize", "rye"], [])
        pipeline.run_pipeline(ctx, ["reproject", "filter"])
        pipeline.stage_boundaries(ctx)  # class filter only: nothing recorded, matches

        # Turned on without rerunning the filter stage.
        ctx.config.stages.masks.drop_hidden_fields = True
        with pytest.raises(StageInputError, match="without dropping hidden fields"):
            pipeline.stage_boundaries(ctx)
        pipeline.run_pipeline(ctx, ["filter", "boundaries"])

        # A different share, or turned off again.
        ctx.config.stages.masks.hidden_field_share = 0.5
        with pytest.raises(StageInputError, match="Rerun from the 'filter' stage"):
            pipeline.stage_masks(ctx)
        ctx.config.stages.masks.drop_hidden_fields = False
        ctx.config.stages.masks.hidden_field_share = 0.95
        with pytest.raises(StageInputError, match="Rerun from the 'filter' stage"):
            pipeline.stage_chips(ctx)

    def test_class_filter_runs_first(self, tmp_path: Path) -> None:
        """A field the class filter drops is never burned, so it hides nothing."""
        ctx = self._ctx(tmp_path, "both", drop_hidden_fields=True)
        ctx.config.class_filter = ClassFilter("crop", ["wheat", "maize"], ["rye"])
        pipeline.run_pipeline(ctx, ["reproject", "filter"])
        # Without "rye" (id 4) over it, the duplicate with id 3 shows and stays.
        assert gpd.read_parquet(ctx.field_polygons_path)["id"].tolist() == [1, 2, 3]

    def test_hidden_fields_get_no_lines_and_visible_pixels_stay(self, tmp_path: Path) -> None:
        stages = ["reproject", "filter", "boundaries", "masks"]
        off = self._ctx(tmp_path, "off")
        pipeline.run_pipeline(off, [s for s in stages if s != "filter"])
        on = self._ctx(tmp_path, "on", drop_hidden_fields=True)
        pipeline.run_pipeline(on, stages)
        before, after = self._masks(off), self._masks(on)

        host = self._inside(after, self.HOST)
        # The sliver is burned over its host, so it shows with its outline, off or on.
        sliver = self._inside(after, self.SLIVER, inset_m=3.0)
        assert (after["instance"][sliver] == 1).all()
        assert (after["semantic_3_class"][host] == 2).any()
        assert (after["semantic_3_class"] == before["semantic_3_class"]).all()
        # The duplicate that shows keeps every pixel it had.
        dup = self._inside(after, self.DUPLICATE, inset_m=0.0)
        assert (before["instance"][dup] == 4).sum() > 100
        assert (after["instance"][dup] == before["instance"][dup]).all()
        # And the dropped fields are not among the chip's outlines.
        outlines = next(after["dir"].glob("*_fields.parquet"))
        assert sorted(gpd.read_parquet(outlines)["id"]) == [1, 2, 4]

    def test_skip_existing_rebuilds_masks_when_the_setting_changes(self, tmp_path: Path) -> None:
        import rasterio

        from ftw_dataset_tools.api import masks as masks_module

        off = self._ctx(tmp_path, "run", skip_existing=True)
        pipeline.run_pipeline(off, ["reproject", "boundaries", "masks"])
        before = self._masks(off)
        outlines = next(before["dir"].glob("*_fields.parquet"))
        assert sorted(gpd.read_parquet(outlines)["id"]) == [1, 2, 3, 4]

        config = off.config
        config.stages.masks.drop_hidden_fields = True
        on = pipeline.build_context(config)
        pipeline.run_pipeline(on, ["filter", "boundaries", "masks"])
        after = self._masks(on)

        outlines = next(after["dir"].glob("*_fields.parquet"))
        assert sorted(gpd.read_parquet(outlines)["id"]) == [1, 2, 4]
        tif = next(after["dir"].glob("*_instance.tif"))
        with rasterio.open(tif) as src:
            tag = src.tags()[masks_module.HIDDEN_FIELDS_TAG]
        assert json.loads(tag) == {
            "crop_column": None,
            "paint_order": masks_module.PAINT_ORDER,
            "share": 0.95,
        }
        assert on.masks_results["instance"].masks_existing == 0

        # Rerun unchanged: every mask is kept.
        pipeline.run_pipeline(on, ["masks"])
        assert on.masks_results["instance"].total_created == 0
        assert on.masks_results["instance"].masks_existing == 1

    def test_fields_dropped_in_an_older_paint_order_are_refused(self, tmp_path: Path) -> None:
        """A rebuild from a later stage must not reuse what an older ftwd dropped."""
        import pyarrow.parquet as pq

        from ftw_dataset_tools.api import hidden_fields

        ctx = self._ctx(tmp_path, "old", drop_hidden_fields=True)
        pipeline.run_pipeline(ctx, ["reproject", "filter", "boundaries"])
        path = ctx.field_polygons_path
        table = pq.read_table(path)
        record = hidden_fields.recorded(path)
        del record["paint_order"]  # as written before the order had a version
        metadata = {
            **table.schema.metadata,
            hidden_fields.METADATA_KEY.encode(): json.dumps(record),
        }
        pq.write_table(table.replace_schema_metadata(metadata), path)

        for stage in (pipeline.stage_chips, pipeline.stage_boundaries, pipeline.stage_masks):
            with pytest.raises(StageInputError, match=r"another order\. Rerun from the 'filter'"):
                stage(ctx)
        # Stages that only describe the outputs still run on an older build.
        for name in ("splits", "stac", "docs"):
            pipeline._require_hidden_fields_match(ctx, stage=name)

        pipeline.run_pipeline(ctx, ["filter", "boundaries", "masks"])
        assert ctx.masks_results["instance"].total_created == 1

    @pytest.mark.parametrize("drop_hidden", [False, True])
    def test_skip_existing_rebuilds_masks_of_an_older_paint_order(
        self, tmp_path: Path, drop_hidden: bool
    ) -> None:
        import rasterio

        from ftw_dataset_tools.api import masks as masks_module

        ctx = self._ctx(tmp_path, "run", skip_existing=True, drop_hidden_fields=drop_hidden)
        stages = ["reproject", *(["filter"] if drop_hidden else []), "boundaries", "masks"]
        pipeline.run_pipeline(ctx, stages)

        # Tag the masks as a build from before the order had a version.
        chip = self._masks(ctx)["dir"]
        for kind in ("instance", "semantic_3_class"):
            with rasterio.open(
                next(chip.glob(f"*_{kind}.tif")), "r+", IGNORE_COG_LAYOUT_BREAK="YES"
            ) as dst:
                if kind == "instance":
                    assert dst.tags()[masks_module.PAINT_ORDER_TAG] == str(masks_module.PAINT_ORDER)
                    dst.update_tags(**{masks_module.PAINT_ORDER_TAG: ""})
                else:
                    assert masks_module.PAINT_ORDER_TAG not in dst.tags()
                if drop_hidden:
                    old = json.dumps({"crop_column": None, "share": 0.95})
                    dst.update_tags(**{masks_module.HIDDEN_FIELDS_TAG: old})
        pipeline.run_pipeline(ctx, ["masks"])

        assert ctx.masks_results["instance"].masks_existing == 0
        # The semantic masks only depend on the order through the fields that were dropped.
        assert ctx.masks_results["semantic_3class"].masks_existing == (0 if drop_hidden else 1)

    def test_with_a_crop_column_the_field_that_shows_stays(self, tmp_path: Path) -> None:
        """With a crop column the masks burn by id; the kept duplicate is the one shown."""
        stages = ["reproject", "filter", "boundaries", "masks"]
        # The duplicates are in the file as id 4, then id 3: by id, 4 is burned last.
        ids = (1, 2, 4, 3)
        off = self._ctx(tmp_path, "off", ids, crop_column="crop")
        pipeline.run_pipeline(off, [s for s in stages if s != "filter"])
        on = self._ctx(tmp_path, "on", ids, crop_column="crop", drop_hidden_fields=True)
        pipeline.run_pipeline(on, stages)
        before, after = self._masks(off), self._masks(on)

        dup = self._inside(after, self.DUPLICATE, inset_m=0.0)
        assert (after["instance"][dup] == before["instance"][dup]).all()
        labels = json.loads(next(after["dir"].glob("*_instance_labels.json")).read_text())
        shown = {row["field_id"] for row in labels["instances"]}
        assert shown == {"1", "2", "4"}


class TestMinFieldWidth:
    """stages.masks.min_field_width: fields narrower than it leave the masks."""

    # A field 94.6% under the next one; with the 1.1 m strip burned after both, 95.1%.
    FIELD = box(18.007, 40.002, 18.009, 40.004)
    OVER = box(18.007, 40.002, 18.009, 40.003892)
    STRIP = box(18.007, 40.003892, 18.009, 40.003902)
    WIDE = box(18.002, 40.002, 18.006, 40.006)

    def _ctx(self, tmp_path: Path, name: str, **masks: object) -> pipeline.PipelineContext:
        fields = tmp_path / f"src_{name}.parquet"
        gpd.GeoDataFrame(
            {"id": [1, 2, 3, 4], "crop": ["wheat", "wheat", "wheat", "rye"]},
            geometry=[self.FIELD, self.OVER, self.STRIP, self.WIDE],
            crs="EPSG:4326",
        ).to_parquet(fields)
        mask_cfg = {"mask_types": ["instance", "semantic_3_class"], "resolution": 2.5}
        config = _config(
            fields,
            tmp_path / name,
            name="ds",
            year=2024,
            stages={"masks": {**mask_cfg, "workers": 1, **masks}},
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        ctx.chips_base_dir.mkdir()
        gpd.GeoDataFrame(
            {"id": ["cell_001"], "field_coverage_pct": [20.0]},
            geometry=[box(18.0, 40.0, 18.01, 40.01)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        return ctx

    def test_off_changes_nothing(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "off")
        assert ctx.field_polygons_path == ctx.output_fields_path
        assert "min_field_width" not in ctx.config.config_dict()["stages"]["masks"]

    def test_filter_stage_drops_narrow_fields(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "on", min_field_width=1.5)
        assert ctx.field_polygons_path.name == "ds_fields_filtered.parquet"
        assert "filter" in pipeline.resolve_stages(config=ctx.config)

        pipeline.run_pipeline(ctx, ["reproject", "filter"])

        assert (ctx.narrow_result.rows_in, ctx.narrow_result.dropped) == (4, 1)
        assert gpd.read_parquet(ctx.field_polygons_path)["id"].tolist() == [1, 2, 4]
        assert gpd.read_parquet(ctx.output_fields_path)["id"].tolist() == [1, 2, 3, 4]

    def test_narrow_fields_go_before_hidden_ones(self, tmp_path: Path) -> None:
        """A strip dropped for its width doesn't count as covering the field under it."""
        hidden_only = self._ctx(tmp_path, "hidden", drop_hidden_fields=True)
        pipeline.run_pipeline(hidden_only, ["reproject", "filter"])
        assert gpd.read_parquet(hidden_only.field_polygons_path)["id"].tolist() == [2, 3, 4]

        both = self._ctx(tmp_path, "both", drop_hidden_fields=True, min_field_width=1.5)
        pipeline.run_pipeline(both, ["reproject", "filter"])
        assert gpd.read_parquet(both.field_polygons_path)["id"].tolist() == [1, 2, 4]
        assert (both.narrow_result.dropped, both.hidden_result.dropped) == (1, 0)
        assert both.hidden_result.rows_in == 3

    def test_after_the_class_filter(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "cf", min_field_width=1.5)
        ctx.config.class_filter = ClassFilter("crop", ["wheat"], ["rye"])
        pipeline.run_pipeline(ctx, ["reproject", "filter"])
        assert ctx.narrow_result.rows_in == 3
        assert gpd.read_parquet(ctx.field_polygons_path)["id"].tolist() == [1, 2]

    def test_later_stages_refuse_fields_filtered_with_another_width(self, tmp_path: Path) -> None:
        ctx = self._ctx(tmp_path, "stale", min_field_width=1.5)
        pipeline.run_pipeline(ctx, ["reproject", "filter", "boundaries"])

        ctx.config.stages.masks.min_field_width = 2.0
        with pytest.raises(StageInputError, match=r"with min_field_width 1\.5"):
            pipeline.stage_boundaries(ctx)
        ctx.config.stages.masks.min_field_width = None
        ctx.config.class_filter = ClassFilter("crop", ["wheat", "rye"], [])
        with pytest.raises(StageInputError, match="Rerun from the 'filter' stage"):
            pipeline.stage_masks(ctx)
        pipeline.run_pipeline(ctx, ["filter"])
        ctx.config.stages.masks.min_field_width = 1.5
        with pytest.raises(StageInputError, match="without dropping narrow fields"):
            pipeline.stage_chips(ctx)

    def test_projected_fields_not_in_metres_are_a_stage_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api import field_width

        def refuse(*_args: object, **_kwargs: object) -> None:
            raise field_width.FieldWidthError("Cannot measure field widths")

        monkeypatch.setattr(field_width, "drop_narrow_fields", refuse)
        ctx = self._ctx(tmp_path, "err", min_field_width=1.5)
        with pytest.raises(StageInputError, match="Cannot measure field widths"):
            pipeline.run_pipeline(ctx, ["reproject", "filter"])

    def test_skip_existing_rebuilds_masks_when_the_width_changes(self, tmp_path: Path) -> None:
        import rasterio

        from ftw_dataset_tools.api import masks as masks_module

        off = self._ctx(tmp_path, "run", skip_existing=True)
        pipeline.run_pipeline(off, ["reproject", "boundaries", "masks"])

        config = off.config
        config.stages.masks.min_field_width = 1.5
        on = pipeline.build_context(config)
        pipeline.run_pipeline(on, ["filter", "boundaries", "masks"])
        assert on.masks_results["instance"].masks_existing == 0
        chip = next(on.chips_base_dir.rglob("*_instance.tif"))
        with rasterio.open(chip) as src:
            assert src.tags()[masks_module.NARROW_FIELDS_TAG] == "1.5"
            assert masks_module.HIDDEN_FIELDS_TAG not in src.tags()
        outlines = next(chip.parent.glob("*_fields.parquet"))
        assert sorted(gpd.read_parquet(outlines)["id"]) == [1, 2, 4]

        # Rerun unchanged: every mask is kept.
        pipeline.run_pipeline(on, ["masks"])
        assert on.masks_results["instance"].masks_existing == 1

        # Turned off again: the masks burned without the strip are rebuilt.
        config.stages.masks.min_field_width = None
        off_again = pipeline.build_context(config)
        pipeline.run_pipeline(off_again, ["boundaries", "masks"])
        assert off_again.masks_results["instance"].masks_existing == 0
        with rasterio.open(chip) as src:
            assert masks_module.NARROW_FIELDS_TAG not in src.tags()


class TestMasksStage:
    """stage_masks wiring: one pass over the chips, one result per requested type."""

    @staticmethod
    def _write_stage_inputs(ctx: pipeline.PipelineContext) -> None:
        """Write the chips, field polygons and boundary lines stage_masks reads."""
        from shapely.geometry import LineString

        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        ctx.chips_base_dir.mkdir(parents=True, exist_ok=True)

        cell = box(18.0, 40.0, 18.01, 40.01)
        gpd.GeoDataFrame(
            {"id": ["cell_001"], "field_coverage_pct": [20.0]},
            geometry=[cell],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)

        fields = [box(18.002, 40.002, 18.004, 40.004), box(18.006, 40.002, 18.008, 40.004)]
        gpd.GeoDataFrame({"id": [1, 2]}, geometry=fields, crs="EPSG:4326").to_parquet(
            ctx.field_polygons_path
        )
        gpd.GeoDataFrame(
            {"id": [1, 2]},
            geometry=[LineString(f.exterior.coords) for f in fields],
            crs="EPSG:4326",
        ).to_parquet(ctx.boundary_lines_path)

    def test_produces_a_result_and_file_per_requested_type(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        mask_types = ["semantic_2_class", "decode_boundary", "decode_distance"]
        config = _config(
            sample_geoparquet_4326,
            tmp_path / "out",
            year=2024,
            stages={"masks": {"mask_types": mask_types, "workers": 1}},
        )
        ctx = pipeline.build_context(config)
        self._write_stage_inputs(ctx)

        pipeline.stage_masks(ctx)

        # Keyed by the STAC asset name, which is what stage_stac later looks up.
        assert set(ctx.masks_results) == {"semantic_2class", "decode_boundary", "decode_distance"}
        for subdir_name, result in ctx.masks_results.items():
            assert result.total_created == 1, (subdir_name, result.masks_skipped)
            assert result.masks_created[0].output_path.exists()

    def test_derived_layers_land_beside_the_mask_they_derive_from(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        """All three outputs belong to the same chip directory."""
        config = _config(
            sample_geoparquet_4326,
            tmp_path / "out",
            year=2024,
            stages={
                "masks": {
                    "mask_types": ["semantic_2_class", "decode_distance"],
                    "workers": 1,
                }
            },
        )
        ctx = pipeline.build_context(config)
        self._write_stage_inputs(ctx)

        pipeline.stage_masks(ctx)

        paths = {
            name: result.masks_created[0].output_path for name, result in ctx.masks_results.items()
        }
        assert paths["semantic_2class"].parent == paths["decode_distance"].parent
        assert paths["semantic_2class"].name == "cell_001_2024_semantic_2_class.tif"
        assert paths["decode_distance"].name == "cell_001_2024_decode_distance.tif"
        # Field outlines are on by default and sit beside the masks.
        assert (paths["semantic_2class"].parent / "cell_001_2024_fields.parquet").is_file()

    def test_no_field_outlines_for_a_chip_not_in_the_table(
        self, sample_geoparquet_4326: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A chip folder an earlier run left keeps its files and gets no fresh outlines."""
        config = _config(
            sample_geoparquet_4326,
            tmp_path / "out",
            year=2024,
            stages={"masks": {"mask_types": ["semantic_2_class"], "workers": 1}},
        )
        ctx = pipeline.build_context(config)
        self._write_stage_inputs(ctx)
        pipeline.stage_masks(ctx)
        chip = ctx.chips_base_dir / "other" / "cell_001_2024"
        stale = chip.with_name("cell_999_2024")
        stale.mkdir()
        mask = stale / "cell_999_2024_semantic_2_class.tif"
        mask.write_bytes((chip / "cell_001_2024_semantic_2_class.tif").read_bytes())

        with caplog.at_level("INFO"):
            pipeline.stage_masks(ctx)

        assert (chip / "cell_001_2024_fields.parquet").is_file()
        assert not (stale / "cell_999_2024_fields.parquet").exists()
        assert mask.is_file()
        assert "1 chip folder(s) not in the chips table" in caplog.text

    def test_matches_create_masks_when_year_is_derived(self, tmp_path: Path) -> None:
        """Without a year, the pipeline and create-masks write the same chip layout."""
        import shutil

        from click.testing import CliRunner

        from ftw_dataset_tools.cli import cli

        fields = tmp_path / "lu.parquet"
        gpd.GeoDataFrame(
            {
                "id": [1, 2],
                "determination_datetime": [
                    datetime(2021, 6, 1, tzinfo=UTC),
                    datetime(2021, 7, 1, tzinfo=UTC),
                ],
            },
            geometry=[box(18.002, 40.002, 18.004, 40.004), box(18.006, 40.002, 18.008, 40.004)],
            crs="EPSG:4326",
        ).to_parquet(fields)
        config = _config(
            fields,
            tmp_path / "out",
            stages={"masks": {"mask_types": ["semantic_2_class"], "workers": 1}},
        )
        ctx = pipeline.build_context(config)
        self._write_stage_inputs(ctx)
        shutil.copy(fields, ctx.field_polygons_path)

        pipeline.stage_masks(ctx)

        cli_out = tmp_path / "cli"
        result = CliRunner().invoke(
            cli,
            [
                "create-masks",
                str(ctx.chips_path),
                str(ctx.field_polygons_path),
                str(ctx.boundary_lines_path),
                "--output-dir",
                str(cli_out),
                "--field-dataset",
                ctx.field_dataset,
                "--mask-type",
                "semantic_2_class",
                "--workers",
                "1",
            ],
        )
        assert result.exit_code == 0, result.output

        def tifs(root: Path) -> set[Path]:
            return {p.relative_to(root) for p in root.rglob("*.tif")}

        pipeline_tifs = tifs(ctx.chips_base_dir)
        assert ctx.effective_year == 2021
        assert pipeline_tifs == {Path("other/cell_001_2021/cell_001_2021_semantic_2_class.tif")}
        assert tifs(cli_out / "chips") == pipeline_tifs


class TestStacStageFlags:
    @staticmethod
    def _placeholder_outputs(ctx) -> None:
        """Stand-ins for the stac stage's inputs; generate_stac_catalog is stubbed.

        The chips file has to be real Parquet: the stage reads its schema to drop
        stale columns of any enrichment step configured off.
        """
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0001"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

    def test_stac_stage_passes_checksums_and_background(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import pipeline, stac
        from ftw_dataset_tools.api.config import DatasetConfig

        captured: dict = {}

        def fake_generate(**kwargs):
            captured.update(kwargs)
            return stac.STACGenerationResult(
                collection_path=tmp_path / "collection.json",
                items_parquet_path=tmp_path / "items.parquet",
                subcatalog_paths={},
                total_items=0,
                temporal_extent=(
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 12, 31, tzinfo=UTC),
                ),
            )

        monkeypatch.setattr(stac, "generate_stac_catalog", fake_generate)

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
                "stages": {
                    "stac": {"checksums": True, "crop_calendar": False},
                    "masks": {"presence_only": True},
                },
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()
        self._placeholder_outputs(ctx)

        pipeline.stage_stac(ctx)

        assert captured["checksums"] is True
        assert captured["crop_calendar"] is False
        assert captured["background_class_value"] == 3

    def test_stac_stage_passes_config(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import pipeline, stac
        from ftw_dataset_tools.api.config import DatasetConfig

        captured: dict = {}

        def fake_generate(**kwargs):
            captured.update(kwargs)
            return stac.STACGenerationResult(
                collection_path=tmp_path / "collection.json",
                items_parquet_path=tmp_path / "items.parquet",
                subcatalog_paths={},
                total_items=0,
                temporal_extent=(
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 12, 31, tzinfo=UTC),
                ),
            )

        monkeypatch.setattr(stac, "generate_stac_catalog", fake_generate)
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()
        self._placeholder_outputs(ctx)

        pipeline.stage_stac(ctx)

        assert captured["config"] is config


class TestChipDirLayout:
    def test_chips_base_dir_is_chips_subdir(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
            }
        )
        ctx = pipeline.build_context(config)

        assert ctx.chips_base_dir == (tmp_path / "out").resolve() / "chips"

    def test_build_chip_dirs_nests_by_square(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
            }
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()
        chips = gpd.GeoDataFrame(
            {
                "id": ["ftw-33UXP0410", "ftw-33UXQ0001", "grid_001"],
                "field_coverage_pct": [5.0, 5.0, 5.0],
            },
            geometry=[box(0, 0, 1, 1)] * 3,
            crs="EPSG:4326",
        )
        chips.to_parquet(ctx.chips_path)

        dirs = pipeline._build_chip_dirs(ctx)

        assert dirs["ftw-33UXP0410_2024"] == ctx.chips_base_dir / "33UXP" / "ftw-33UXP0410_2024"
        assert dirs["ftw-33UXQ0001_2024"] == ctx.chips_base_dir / "33UXQ" / "ftw-33UXQ0001_2024"
        assert dirs["grid_001_2024"] == ctx.chips_base_dir / "other" / "grid_001_2024"
        assert all(p.is_dir() for p in dirs.values())


class TestSourceResolution:
    def test_url_input_is_fetched_and_recorded(self, tmp_path: Path, monkeypatch) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.config import DatasetConfig

        local = tmp_path / "cached.parquet"
        gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(local)

        def fake_fetch(url, cache_dir, *, refresh=False, **_kwargs):  # noqa: ARG001
            from ftw_dataset_tools.api.source import SourceRecord

            assert url == "https://x/lu.parquet"
            assert str(cache_dir).endswith("cache")
            return SourceRecord(url, local, "ab" * 32, 3, "2026-09-04T00:00:00Z")

        monkeypatch.setattr(pipeline, "fetch_source", fake_fetch)
        monkeypatch.setattr(pipeline, "installed_git_commit", lambda: "c" * 40)

        config = DatasetConfig.from_dict(
            {
                "fields_file": "https://x/lu.parquet",
                "source_via": "https://x/collection.json",
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
                "stages": {"fetch": {"cache_dir": str(tmp_path / "cache")}},
            }
        )
        provenance = config.provenance_dict()
        ctx = pipeline.build_context(config, provenance=provenance)

        assert ctx.fields_input == local
        assert provenance["source"]["href"] == "https://x/lu.parquet"
        assert provenance["source"]["via"] == "https://x/collection.json"
        assert provenance["source"]["sha256"] == "ab" * 32
        assert provenance["ftwd_git_commit"] == "c" * 40

    def test_local_input_is_described(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.config import DatasetConfig

        config = DatasetConfig.from_dict(
            {
                "fields_file": str(sample_geoparquet_4326),
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
            }
        )
        provenance = config.provenance_dict()
        pipeline.build_context(config, provenance=provenance)

        # The published record identifies the file but not the build machine's layout.
        assert provenance["source"]["href"] == sample_geoparquet_4326.name
        assert str(sample_geoparquet_4326.parent) not in provenance["source"]["href"]
        assert provenance["source"]["fetched_at"] is None
        assert len(provenance["source"]["sha256"]) == 64


class TestSourceOnlyResolvedWhenNeeded:
    """A stage that never reads the source must not fetch or re-hash it."""

    def _no_source_access(self, monkeypatch) -> None:
        from ftw_dataset_tools.api import pipeline

        def boom(*args, **kwargs):  # noqa: ARG001
            raise AssertionError("the source must not be touched for these stages")

        monkeypatch.setattr(pipeline, "fetch_source", boom)
        monkeypatch.setattr(pipeline, "describe_local_source", boom)

    def test_stac_only_run_does_not_touch_the_source(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig

        self._no_source_access(monkeypatch)
        config = DatasetConfig.from_dict(
            {
                "fields_file": "https://x/lu.parquet",
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
            }
        )
        ctx = pipeline.build_context(config, stages=["stac"])

        assert ctx.fields_input is None
        assert ctx.source is None
        assert ctx.effective_year == 2024
        assert ctx.has_temporal is True

    def test_missing_local_input_is_not_checked_for_a_stac_only_run(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        self._no_source_access(monkeypatch)
        config = _config(tmp_path / "nope.parquet", tmp_path / "out", year=2024)
        ctx = pipeline.build_context(config, stages=["stac"])
        assert ctx.fields_input is None

    def test_reproject_in_range_still_resolves_the_source(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2024)
        ctx = pipeline.build_context(config, stages=["reproject", "chips"])
        assert ctx.fields_input == sample_geoparquet_4326.resolve()
        assert ctx.source is not None

    def test_temporal_falls_back_to_reprojected_fields(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig

        self._no_source_access(monkeypatch)
        out = tmp_path / "out"
        out.mkdir()
        gpd.GeoDataFrame(
            {"id": [1], "determination_datetime": [datetime(2021, 6, 1, tzinfo=UTC)]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(out / "lu_fields.parquet")

        config = DatasetConfig.from_dict(
            {"fields_file": "https://x/lu.parquet", "output_dir": str(out)}
        )
        ctx = pipeline.build_context(config, stages=["stac"])

        assert ctx.fields_input is None
        assert ctx.has_temporal is True
        assert ctx.effective_year == 2021

    def test_prior_source_provenance_is_carried_forward(self, tmp_path: Path, monkeypatch) -> None:
        import yaml

        from ftw_dataset_tools.api.config import DatasetConfig

        self._no_source_access(monkeypatch)
        out = tmp_path / "out"
        out.mkdir()
        prior = {
            "source": {
                "href": "https://x/lu.parquet",
                "via": None,
                "sha256": "ab" * 32,
                "size": 10,
                "fetched_at": "2026-09-04T00:00:00Z",
            }
        }
        (out / "ftwd-config.resolved.yaml").write_text(yaml.safe_dump(prior))

        config = DatasetConfig.from_dict(
            {"fields_file": "https://x/lu.parquet", "output_dir": str(out), "year": 2024}
        )
        provenance = config.provenance_dict()
        pipeline.build_context(config, stages=["stac"], provenance=provenance)

        assert provenance["source"] == prior["source"]

    def test_no_prior_provenance_leaves_source_null(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api.config import DatasetConfig

        self._no_source_access(monkeypatch)
        config = DatasetConfig.from_dict(
            {
                "fields_file": "https://x/lu.parquet",
                "output_dir": str(tmp_path / "out"),
                "year": 2024,
            }
        )
        provenance = config.provenance_dict()
        pipeline.build_context(config, stages=["stac"], provenance=provenance)

        assert provenance["source"] is None


def _fake_field_stats_writing_crop_columns(field_stats_module):
    """A chips stage that writes a chips file still carrying a previous composition."""

    def fake(**kwargs):
        gpd.GeoDataFrame(
            {
                "id": ["ftw-33UXP0001"],
                "field_coverage_pct": [50.0],
                "hcat_dominant_code": [1],
                "hcat_dominant_name_en": ["Wheat"],
                "hcat_dominant_pct": [100.0],
            },
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(kwargs["output_file"])
        return field_stats_module.FieldStatsResult(
            output_path=Path(kwargs["output_file"]),
            total_cells=1,
            cells_with_coverage=1,
            average_coverage=50.0,
            max_coverage=50.0,
        )

    return fake


def _chips_stage_kwargs(fields: Path, tmp_path: Path, monkeypatch, chips_cfg: dict) -> dict:
    """Run stage_chips with chips_cfg and return the kwargs it passed to add_field_stats."""
    config = _config(
        fields,
        tmp_path / "out",
        year=2024,
        stages={"chips": {"crop_stats": False, **chips_cfg}},
    )
    ctx = pipeline.build_context(config)
    ctx.output_dir.mkdir(parents=True)
    gpd.read_parquet(fields).to_parquet(ctx.field_polygons_path)
    seen: dict = {}

    def fake_field_stats(**kwargs):
        seen.update(kwargs)
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0001"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(kwargs["output_file"])
        return field_stats.FieldStatsResult(
            output_path=Path(kwargs["output_file"]),
            total_cells=1,
            cells_with_coverage=1,
            average_coverage=50.0,
            max_coverage=50.0,
        )

    monkeypatch.setattr(field_stats, "add_field_stats", fake_field_stats)
    pipeline.stage_chips(ctx)
    return seen


class TestChipsStageBatchSize:
    """stages.chips.coverage_batch_size is the only reachable OOM escape hatch."""

    def test_config_batch_size_reaches_add_field_stats(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        seen = _chips_stage_kwargs(
            sample_geoparquet_4326,
            tmp_path,
            monkeypatch,
            {"coverage_batch_size": 37, "km_size": 0.5},
        )
        assert seen["batch_size"] == 37
        assert seen["km_size"] == 0.5


class TestChipsStageGridSource:
    @pytest.mark.parametrize(
        ("chips_cfg", "grid_source"),
        [
            ({}, field_stats.DYNAMIC_GRID_SOURCE),
            ({"grid_source": "dynamic"}, field_stats.DYNAMIC_GRID_SOURCE),
            (
                {"grid_source": field_stats.PUBLISHED_FTW_GRID_SOURCE},
                field_stats.PUBLISHED_FTW_GRID_SOURCE,
            ),
        ],
    )
    def test_config_reaches_add_field_stats(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch, chips_cfg, grid_source
    ) -> None:
        seen = _chips_stage_kwargs(sample_geoparquet_4326, tmp_path, monkeypatch, chips_cfg)
        assert seen["grid_source"] == grid_source


class TestChipsStageSizeFilter:
    @pytest.mark.parametrize(
        ("chips_cfg", "min_chip_area", "km_size"),
        [
            ({"min_chip_area": 97, "km_size": 5}, 97, 5),
            ({}, field_stats.DEFAULT_MIN_CHIP_AREA, field_stats.DEFAULT_CHIP_KM_SIZE),
            ({"min_chip_area": 0}, None, field_stats.DEFAULT_CHIP_KM_SIZE),
        ],
    )
    def test_config_reaches_add_field_stats(
        self,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch,
        chips_cfg: dict,
        min_chip_area: float | None,
        km_size: float,
    ) -> None:
        seen = _chips_stage_kwargs(sample_geoparquet_4326, tmp_path, monkeypatch, chips_cfg)
        assert seen["min_chip_area"] == min_chip_area
        assert seen["km_size"] == km_size


class TestChipsStageCropStats:
    def _ctx(
        self, tmp_path: Path, monkeypatch, *, crop_stats: bool, empty_chip: bool = False
    ) -> pipeline.PipelineContext:
        """A context whose chips stage produces one chip over two HCAT-coded fields.

        With ``empty_chip`` a second chip with no fields is added, so the crop
        columns contain a NULL.
        """
        fields = tmp_path / "fields.parquet"
        gpd.GeoDataFrame(
            {"id": [1, 2], "hcat:code": [1, 2], "hcat:name_en": ["Wheat", "Pasture"]},
            geometry=[box(0, 0, 0.5, 1), box(0.5, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(fields)
        config = _config(
            fields,
            tmp_path / "out",
            year=2024,
            stages={
                "chips": {"crop_stats": crop_stats},
                "splits": {"split_type": "random-uniform"},
            },
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()
        gpd.read_parquet(fields).to_parquet(ctx.field_polygons_path)

        ids = ["ftw-33UXP0001", "ftw-33UXP0002"] if empty_chip else ["ftw-33UXP0001"]
        cells = [box(0, 0, 1, 1), box(1, 0, 2, 1)][: len(ids)]

        def fake_field_stats(**kwargs):
            gpd.GeoDataFrame(
                {"id": ids, "field_coverage_pct": [50.0] * len(ids)},
                geometry=cells,
                crs="EPSG:4326",
            ).to_parquet(kwargs["output_file"])
            return field_stats.FieldStatsResult(
                output_path=Path(kwargs["output_file"]),
                total_cells=len(ids),
                cells_with_coverage=len(ids),
                average_coverage=50.0,
                max_coverage=50.0,
            )

        monkeypatch.setattr(field_stats, "add_field_stats", fake_field_stats)
        return ctx

    def test_crop_stats_called_after_coverage(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import crop_stats

        ctx = self._ctx(tmp_path, monkeypatch, crop_stats=True)
        calls: list[tuple] = []

        def fake_add_crop_stats(chips, fields, **_kwargs):
            calls.append((Path(chips), Path(fields)))
            return crop_stats.CropStatsResult(1, 0, 0, True, "x")

        monkeypatch.setattr(crop_stats, "add_crop_stats", fake_add_crop_stats)

        pipeline.stage_chips(ctx)

        assert calls == [(ctx.chips_path, ctx.field_polygons_path)]
        assert ctx.crop_stats_result is not None and ctx.crop_stats_result.skipped is True

    def test_crop_stats_disabled(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import crop_stats

        ctx = self._ctx(tmp_path, monkeypatch, crop_stats=False)

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("called")

        monkeypatch.setattr(crop_stats, "add_crop_stats", fail_if_called)

        pipeline.stage_chips(ctx)

        assert ctx.crop_stats_result is None

    def test_disabled_drops_stale_columns(self, tmp_path: Path, monkeypatch) -> None:
        """A rerun with the flag off must not leave a previous run's columns behind."""
        ctx = self._ctx(tmp_path, monkeypatch, crop_stats=False)
        dropped: list[Path] = []
        real_drop = crop_stats.drop_crop_stats

        def spy(chips_file):
            dropped.append(Path(chips_file))
            return real_drop(chips_file)

        monkeypatch.setattr(crop_stats, "drop_crop_stats", spy)
        monkeypatch.setattr(
            field_stats,
            "add_field_stats",
            _fake_field_stats_writing_crop_columns(field_stats),
        )

        pipeline.stage_chips(ctx)

        assert dropped == [ctx.chips_path]
        assert ctx.crop_stats_result is None
        assert "hcat_dominant_code" not in gpd.read_parquet(ctx.chips_path).columns

    def test_splits_keep_the_dominant_code_an_integer(self, tmp_path: Path, monkeypatch) -> None:
        """The chips GeoParquet is published as-is, so the split rewrite must not
        widen the nullable BIGINT to DOUBLE."""
        ctx = self._ctx(tmp_path, monkeypatch, crop_stats=True, empty_chip=True)

        pipeline.stage_chips(ctx)
        pipeline.stage_splits(ctx)

        con = duckdb.connect()
        types = {
            row[0]: row[1]
            for row in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{ctx.chips_path}')"
            ).fetchall()
        }
        codes = con.execute(
            f"SELECT hcat_dominant_code FROM read_parquet('{ctx.chips_path}') ORDER BY id"
        ).fetchall()
        con.close()
        assert codes == [(1,), (None,)]  # the NULL is what makes pandas widen the column
        assert types["hcat_dominant_code"] == "BIGINT"
        assert types["split"] == "VARCHAR"


class TestScaleStage:
    def _ctx(self, tmp_path: Path) -> pipeline.PipelineContext:
        config = _config(
            tmp_path / "fields.parquet",
            tmp_path / "out",
            stages={
                "chips": {"km_size": 2.0},
                "scale": {"percent": 50, "min_blocks_per_square": 0},
                "splits": {"split_type": "block3x3-hash"},
            },
        )
        ctx = pipeline.build_context(config, stages=["scale", "splits"])
        ctx.output_dir.mkdir()
        ids = [f"ftw-33UXP{e:02d}{n:02d}" for e in range(0, 36, 2) for n in range(0, 36, 2)]
        gpd.GeoDataFrame(
            {"id": ids}, geometry=[box(i, 0, i + 1, 1) for i in range(len(ids))], crs="EPSG:4326"
        ).to_parquet(ctx.chips_path)
        return ctx

    def test_stage_scale_subsets_chips(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        ctx = self._ctx(tmp_path)
        caplog.set_level("INFO")

        pipeline.stage_scale(ctx)

        assert ctx.scale_result is not None
        assert ctx.scale_result.total_chips == 324
        assert 0 < ctx.scale_result.kept_chips < 324
        assert len(gpd.read_parquet(ctx.chips_path)) == ctx.scale_result.kept_chips
        assert [m for m in caplog.messages if m.startswith("Scale")] == [
            f"Scale 50%: kept {ctx.scale_result.kept_chips:,} of 324 chips"
        ]

    def test_stage_splits_passes_km_size(self, tmp_path: Path, monkeypatch) -> None:
        ctx = self._ctx(tmp_path)
        seen: dict = {}
        monkeypatch.setattr(pipeline.splits, "assign_splits", lambda **kw: seen.update(kw))

        pipeline.stage_splits(ctx)

        assert seen["km_size"] == 2.0
        assert seen["split_type"] == "block3x3-hash"


class TestStacStageStaleCropStats:
    """``crop_stats: false`` must mean the same thing however the run is resumed.

    The chips stage drops the composition columns, but a run started at or after
    ``splits`` never reaches it, so the stac stage guards the publication point too.
    """

    def _ctx(self, tmp_path: Path, monkeypatch, *, crop_stats_on: bool):
        from ftw_dataset_tools.api import stac

        fields = tmp_path / "fields.parquet"
        gpd.GeoDataFrame(
            {"id": [1, 2], "hcat:code": [1, 2], "hcat:name_en": ["Wheat", "Pasture"]},
            geometry=[box(0, 0, 0.5, 1), box(0.5, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(fields)
        config = _config(
            fields,
            tmp_path / "out",
            year=2024,
            stages={"chips": {"crop_stats": crop_stats_on}},
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir()

        # A chips file left by an earlier run that had the step turned on.
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0001"], "field_coverage_pct": [50.0]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        crop_stats.add_crop_stats(ctx.chips_path, fields)
        assert "hcat_dominant_code" in gpd.read_parquet(ctx.chips_path).columns

        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        def fake_generate(**_kwargs):
            return stac.STACGenerationResult(
                collection_path=tmp_path / "collection.json",
                items_parquet_path=tmp_path / "items.parquet",
                subcatalog_paths={},
                total_items=0,
                temporal_extent=(
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 12, 31, tzinfo=UTC),
                ),
            )

        monkeypatch.setattr(stac, "generate_stac_catalog", fake_generate)
        return ctx

    def test_disabled_drops_stale_columns_before_publishing(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        ctx = self._ctx(tmp_path, monkeypatch, crop_stats_on=False)

        pipeline.stage_stac(ctx)

        chips = gpd.read_parquet(ctx.chips_path)
        assert not [col for col in chips.columns if col.startswith("hcat_")]
        assert len(chips) == 1
        assert any("stale crop composition" in m for m in caplog.messages)

    def test_enabled_leaves_the_columns_alone(self, tmp_path: Path, monkeypatch) -> None:
        ctx = self._ctx(tmp_path, monkeypatch, crop_stats_on=True)

        pipeline.stage_stac(ctx)

        assert "hcat_dominant_code" in gpd.read_parquet(ctx.chips_path).columns


class TestStacStageStaleSplit:
    """With the splits stage off, the stac stage publishes no split an earlier run left."""

    def _ctx(self, tmp_path: Path, monkeypatch, *, split_type: str | None):
        from ftw_dataset_tools.api import stac

        fields = tmp_path / "fields.parquet"
        gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            fields
        )
        stages = {"chips": {"crop_stats": False}, "splits": {"split_type": split_type}}
        ctx = pipeline.build_context(_config(fields, tmp_path / "out", year=2024, stages=stages))
        ctx.output_dir.mkdir()
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0001"], "split": ["train"]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")
        result = stac.STACGenerationResult(
            collection_path=tmp_path / "collection.json",
            items_parquet_path=None,
            subcatalog_paths={},
            total_items=0,
            temporal_extent=(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC)),
        )
        monkeypatch.setattr(stac, "generate_stac_catalog", lambda **_kw: result)
        return ctx

    def test_off_drops_the_split(self, tmp_path: Path, monkeypatch, caplog) -> None:
        ctx = self._ctx(tmp_path, monkeypatch, split_type=None)
        pipeline.stage_stac(ctx)
        assert "split" not in gpd.read_parquet(ctx.chips_path).columns
        assert any("Dropped the split column" in m for m in caplog.messages)

    def test_on_keeps_the_split(self, tmp_path: Path, monkeypatch) -> None:
        ctx = self._ctx(tmp_path, monkeypatch, split_type="predefined")
        pipeline.stage_stac(ctx)
        assert "split" in gpd.read_parquet(ctx.chips_path).columns


def _land_cover_ctx(
    tmp_path: Path, monkeypatch, *, land_cover_on: bool
) -> pipeline.PipelineContext:
    """A context whose chips stage writes one chip that already carries land cover columns.

    The columns stand in for a previous run (or an ``ftwd add-land-cover`` backfill).
    """
    fields = tmp_path / "fields.parquet"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(fields)
    config = _config(
        fields,
        tmp_path / "out",
        year=2024,
        stages={"chips": {"crop_stats": False, "land_cover": land_cover_on}},
    )
    ctx = pipeline.build_context(config)
    ctx.output_dir.mkdir()
    gpd.read_parquet(fields).to_parquet(ctx.field_polygons_path)

    def write_chips(path: Path) -> None:
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0001"], "field_coverage_pct": [50.0], "landcover_year": [2021]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(path)

    def fake_field_stats(**kwargs):
        write_chips(Path(kwargs["output_file"]))
        return field_stats.FieldStatsResult(
            output_path=Path(kwargs["output_file"]),
            total_cells=1,
            cells_with_coverage=1,
            average_coverage=50.0,
            max_coverage=50.0,
        )

    monkeypatch.setattr(field_stats, "add_field_stats", fake_field_stats)
    write_chips(ctx.chips_path)
    return ctx


class TestChipsStageLandCover:
    def test_enabled_runs_with_the_dataset_year(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import land_cover

        ctx = _land_cover_ctx(tmp_path, monkeypatch, land_cover_on=True)
        calls: list[tuple] = []
        expected = land_cover.LandCoverResult(1, 1, 0, (2024,), 2024, skipped=False)

        def fake_add(chips, *, year, **_kwargs):
            calls.append((Path(chips), year))
            return expected

        monkeypatch.setattr(land_cover, "add_land_cover", fake_add)

        pipeline.stage_chips(ctx)

        assert calls == [(ctx.chips_path, 2024)]
        assert ctx.land_cover_result is expected

    def test_disabled_drops_stale_columns(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import land_cover

        ctx = _land_cover_ctx(tmp_path, monkeypatch, land_cover_on=False)

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("called")

        monkeypatch.setattr(land_cover, "add_land_cover", fail_if_called)

        pipeline.stage_chips(ctx)

        assert ctx.land_cover_result is None
        assert "landcover_year" not in gpd.read_parquet(ctx.chips_path).columns


class TestStacStageStaleLandCover:
    def _stub_stac(self, tmp_path: Path, monkeypatch, ctx: pipeline.PipelineContext) -> None:
        from ftw_dataset_tools.api import stac

        ctx.output_fields_path.write_bytes(b"")
        ctx.boundary_lines_path.write_bytes(b"")

        def fake_generate(**_kwargs):
            return stac.STACGenerationResult(
                collection_path=tmp_path / "collection.json",
                items_parquet_path=tmp_path / "items.parquet",
                subcatalog_paths={},
                total_items=0,
                temporal_extent=(
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 12, 31, tzinfo=UTC),
                ),
            )

        monkeypatch.setattr(stac, "generate_stac_catalog", fake_generate)

    def test_disabled_drops_columns_and_says_how_to_keep_them(
        self, tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level("INFO")
        ctx = _land_cover_ctx(tmp_path, monkeypatch, land_cover_on=False)
        self._stub_stac(tmp_path, monkeypatch, ctx)

        pipeline.stage_stac(ctx)

        assert "landcover_year" not in gpd.read_parquet(ctx.chips_path).columns
        assert any("stages.chips.land_cover: true" in m for m in caplog.messages)

    def test_enabled_keeps_backfilled_columns(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _land_cover_ctx(tmp_path, monkeypatch, land_cover_on=True)
        self._stub_stac(tmp_path, monkeypatch, ctx)

        pipeline.stage_stac(ctx)

        assert "landcover_year" in gpd.read_parquet(ctx.chips_path).columns


def _admin_ctx(tmp_path: Path, monkeypatch, *, on: bool) -> pipeline.PipelineContext:
    """A context whose chips stage writes one chip already carrying admin name columns."""
    fields = tmp_path / "fields.parquet"
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(fields)
    config = _config(
        fields,
        tmp_path / "out",
        year=2024,
        stages={"chips": {"crop_stats": False, "admin_names": on}},
    )
    ctx = pipeline.build_context(config)
    ctx.output_dir.mkdir()
    gpd.read_parquet(fields).to_parquet(ctx.field_polygons_path)

    def write_chips(path: Path) -> None:
        gpd.GeoDataFrame(
            {"id": ["ftw-33UXP0001"], "field_coverage_pct": [50.0], "admin0_name": ["Old"]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(path)

    def fake_field_stats(**kwargs):
        write_chips(Path(kwargs["output_file"]))
        return field_stats.FieldStatsResult(
            output_path=Path(kwargs["output_file"]),
            total_cells=1,
            cells_with_coverage=1,
            average_coverage=50.0,
            max_coverage=50.0,
        )

    monkeypatch.setattr(field_stats, "add_field_stats", fake_field_stats)
    write_chips(ctx.chips_path)
    return ctx


class TestChipsStageAdminNames:
    def test_enabled_runs_on_the_chips(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import admin_names

        ctx = _admin_ctx(tmp_path, monkeypatch, on=True)
        calls: list[Path] = []
        monkeypatch.setattr(admin_names, "add_admin_names", lambda p, **_: calls.append(Path(p)))

        pipeline.stage_chips(ctx)

        assert calls == [ctx.chips_path]

    @pytest.mark.parametrize("country", ["ESP", "FRA"])
    def test_countries_filter_the_named_chips(
        self, tmp_path: Path, monkeypatch, country: str
    ) -> None:
        from ftw_dataset_tools.api import admin_names

        ctx = _admin_ctx(tmp_path, monkeypatch, on=True)
        ctx.config.stages.chips.countries = [country]

        def name(path: Path, **_kwargs) -> None:
            chip = gpd.read_parquet(path).assign(admin0_iso3="ESP")
            other = chip.assign(id="ftw-33UXP0002", admin0_iso3="PRT")
            empty = chip.assign(id="ftw-33UXP0003", field_coverage_pct=0.0)
            pd.concat([chip, other, empty]).to_parquet(path)

        monkeypatch.setattr(admin_names, "add_admin_names", name)

        if country == "ESP":
            pipeline.stage_chips(ctx)
            assert list(gpd.read_parquet(ctx.chips_path)["admin0_iso3"]) == ["ESP", "ESP"]
            assert ctx.chips_result.total_cells == 2
            assert ctx.chips_result.cells_with_coverage == 1
        else:
            with pytest.raises(
                pipeline.StageInputError, match=r"stages\.chips\.countries: no chip"
            ):
                pipeline.stage_chips(ctx)
            # Later stages must not build the unfiltered chips.
            assert not ctx.chips_path.exists()

    def test_disabled_drops_stale_columns(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import admin_names

        ctx = _admin_ctx(tmp_path, monkeypatch, on=False)

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("called")

        monkeypatch.setattr(admin_names, "add_admin_names", fail_if_called)

        pipeline.stage_chips(ctx)

        assert "admin0_name" not in gpd.read_parquet(ctx.chips_path).columns

    def test_stac_stage_drops_them_when_disabled(
        self, tmp_path: Path, monkeypatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level("INFO")
        ctx = _admin_ctx(tmp_path, monkeypatch, on=False)
        TestStacStageStaleLandCover()._stub_stac(tmp_path, monkeypatch, ctx)

        pipeline.stage_stac(ctx)

        assert "admin0_name" not in gpd.read_parquet(ctx.chips_path).columns
        assert any("stages.chips.admin_names: true" in m for m in caplog.messages)


def _embeddings_ctx(tmp_path: Path, monkeypatch, *, on: bool) -> pipeline.PipelineContext:
    ctx = _admin_ctx(tmp_path, monkeypatch, on=False)
    ctx.config.stages.chips.field_embeddings = on
    gpd.read_parquet(ctx.field_polygons_path).to_parquet(ctx.output_fields_path)
    return ctx


class TestChipsStageFieldEmbeddings:
    def test_reproject_records_the_previous_fields_first(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        """The snapshot sees the earlier run's fields file, before reproject rewrites it."""
        from ftw_dataset_tools.api import field_embeddings

        config = _config(
            sample_geoparquet_4326,
            tmp_path / "out",
            year=2023,
            stages={"chips": {"field_embeddings": True}},
        )
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        ctx.output_fields_path.write_bytes(b"previous run")
        seen: list[tuple] = []

        def snapshot(out, fields, *, year):
            seen.append((Path(out), Path(fields).read_bytes(), year))
            return True

        monkeypatch.setattr(field_embeddings, "snapshot_fields", snapshot)
        pipeline.stage_reproject(ctx)

        assert seen == [(ctx.field_embeddings_path, b"previous run", 2023)]

    def _record(self, monkeypatch) -> list[tuple]:
        from ftw_dataset_tools.api import field_embeddings

        calls: list[tuple] = []

        def fake(fields, out, *, year):
            calls.append((Path(fields), Path(out), year))
            Path(out).write_bytes(b"x")

        monkeypatch.setattr(field_embeddings, "add_field_embeddings", fake)
        return calls

    def test_enabled_writes_them_for_the_fields_and_year(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)
        calls = self._record(monkeypatch)

        pipeline.stage_chips(ctx)

        assert calls == [(ctx.output_fields_path, ctx.field_embeddings_path, 2024)]
        assert ctx.field_embeddings_path.name == "fields_field_embeddings.parquet"

    def test_a_current_file_is_kept(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import field_embeddings

        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)
        calls = self._record(monkeypatch)
        seen: list[tuple] = []

        def current(path, fields, *, year):
            seen.append((Path(path), Path(fields), year))
            return True

        monkeypatch.setattr(field_embeddings, "is_current", current)
        snapshot = field_embeddings.snapshot_path(ctx.field_embeddings_path)
        snapshot.write_bytes(b"left by the reproject stage")
        pipeline.stage_chips(ctx)

        assert calls == []
        assert seen == [(ctx.field_embeddings_path, ctx.output_fields_path, 2024)]
        assert not snapshot.exists()

    def test_a_stale_file_is_rebuilt(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import field_embeddings

        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)
        calls = self._record(monkeypatch)
        monkeypatch.setattr(field_embeddings, "is_current", lambda *_a, **_k: False)

        pipeline.stage_chips(ctx)

        assert len(calls) == 1

    def test_needs_a_year(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)
        self._record(monkeypatch)
        ctx.effective_year = None

        with pytest.raises(pipeline.StageInputError, match="needs the dataset year"):
            pipeline.stage_chips(ctx)

    def test_disabled_removes_a_previous_file(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=False)
        calls = self._record(monkeypatch)
        ctx.field_embeddings_path.write_bytes(b"x")

        pipeline.stage_chips(ctx)

        assert calls == []
        assert not ctx.field_embeddings_path.exists()

    def _stac_kwargs(self, tmp_path: Path, monkeypatch, ctx) -> dict:
        from ftw_dataset_tools.api import stac

        TestStacStageStaleLandCover()._stub_stac(tmp_path, monkeypatch, ctx)
        seen: dict = {}
        stub = stac.generate_stac_catalog

        def capture(**kwargs):
            seen.update(kwargs)
            return stub(**kwargs)

        monkeypatch.setattr(stac, "generate_stac_catalog", capture)
        pipeline.stage_stac(ctx)
        return seen

    def test_stac_stage_publishes_the_file_when_enabled(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import field_embeddings

        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)
        ctx.field_embeddings_path.write_bytes(b"x")
        monkeypatch.setattr(field_embeddings, "is_current", lambda *_a, **_k: True)

        kwargs = self._stac_kwargs(tmp_path, monkeypatch, ctx)

        assert kwargs["field_embeddings_file"] == ctx.field_embeddings_path

    def test_stac_stage_needs_the_file_when_enabled(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)

        with pytest.raises(pipeline.StageInputError, match=r"field_embeddings\.parquet"):
            self._stac_kwargs(tmp_path, monkeypatch, ctx)

    def test_stac_stage_refuses_a_stale_file(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import field_embeddings

        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=True)
        ctx.field_embeddings_path.write_bytes(b"x")
        monkeypatch.setattr(field_embeddings, "is_current", lambda *_a, **_k: False)

        with pytest.raises(pipeline.StageInputError, match="not for the current fields"):
            self._stac_kwargs(tmp_path, monkeypatch, ctx)

    def test_disabled_also_removes_saved_parts(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=False)
        self._record(monkeypatch)
        partial = ctx.field_embeddings_path.with_name(ctx.field_embeddings_path.name + ".partial")
        partial.mkdir()

        pipeline.stage_chips(ctx)

        assert not partial.exists()

    def test_stac_stage_ignores_a_file_when_disabled(self, tmp_path: Path, monkeypatch) -> None:
        ctx = _embeddings_ctx(tmp_path, monkeypatch, on=False)
        ctx.field_embeddings_path.write_bytes(b"x")

        kwargs = self._stac_kwargs(tmp_path, monkeypatch, ctx)

        assert kwargs["field_embeddings_file"] is None


class TestDocsStage:
    """Tests for the final docs stage: tiles, styles, README/AGENTS, registration."""

    def test_docs_is_last_stage_and_enabled_by_default(self) -> None:
        assert pipeline.STAGE_ORDER[-1] == "docs"
        assert "docs" in pipeline.resolve_stages()

    def test_stage_docs_without_tippecanoe_writes_docs_and_warns(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        import json

        from ftw_dataset_tools.api import tiles
        from tests.test_api.test_stac import build_catalog

        result = build_catalog(tmp_path)
        fields = tmp_path / "ds_fields.parquet"
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(fields),
                "output_dir": str(tmp_path),
                "name": "ds",
                "year": 2024,
            }
        )
        ctx = pipeline.build_context(config)
        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: False)

        pipeline.stage_docs(ctx)

        assert (tmp_path / "README.md").exists() and (tmp_path / "AGENTS.md").exists()
        assert not (tmp_path / "chips.pmtiles").exists()
        assert not (tmp_path / "styles").exists()
        assert any(
            r.levelname == "WARNING" and "tippecanoe not found" in r.message for r in caplog.records
        )
        coll = json.loads(result.collection_path.read_text())
        rels = {link["rel"] for link in coll["links"]}
        assert {"describedby", "agents"} <= rels
        assert "chips_tiles" not in coll["assets"]
        assert ctx.docs_result is not None and ctx.docs_result.tippecanoe_used is False

    def test_stage_docs_pmtiles_true_without_tippecanoe_errors(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import tiles
        from tests.test_api.test_stac import build_catalog

        build_catalog(tmp_path)
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(tmp_path / "ds_fields.parquet"),
                "output_dir": str(tmp_path),
                "name": "ds",
                "year": 2024,
                "stages": {"docs": {"pmtiles": True}},
            }
        )
        ctx = pipeline.build_context(config)
        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: False)

        with pytest.raises(RuntimeError, match="tippecanoe"):
            pipeline.stage_docs(ctx)

    def test_stage_docs_pmtiles_false_skips_tiles_and_styles_silently(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        import json

        from ftw_dataset_tools.api import tiles
        from tests.test_api.test_stac import build_catalog

        result = build_catalog(tmp_path)
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(tmp_path / "ds_fields.parquet"),
                "output_dir": str(tmp_path),
                "name": "ds",
                "year": 2024,
                "stages": {"docs": {"pmtiles": False}},
            }
        )
        ctx = pipeline.build_context(config)
        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: False)

        pipeline.stage_docs(ctx)

        assert not any("tippecanoe not found" in m for m in caplog.messages)
        assert not (tmp_path / "styles").exists()
        assert ctx.docs_result is not None and ctx.docs_result.tippecanoe_used is False
        coll = json.loads(result.collection_path.read_text())
        assert "chips_tiles" not in coll["assets"] and "fields_tiles" not in coll["assets"]
        assert [k for k in coll["assets"] if k.startswith("style-")] == []
        assert {link["rel"] for link in coll["links"]} >= {"describedby", "agents"}

    def test_stage_docs_requires_the_collection(self, tmp_path: Path) -> None:
        fields = tmp_path / "ds_fields.parquet"
        gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            fields
        )
        config = DatasetConfig.from_dict(
            {"fields_file": str(fields), "output_dir": str(tmp_path), "name": "ds", "year": 2024}
        )
        ctx = pipeline.build_context(config)

        with pytest.raises(StageInputError, match=r"collection\.json"):
            pipeline.stage_docs(ctx)

    def test_stage_docs_with_docs_disabled_logs_and_returns(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import tiles
        from tests.test_api.test_stac import build_catalog

        build_catalog(tmp_path)
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(tmp_path / "ds_fields.parquet"),
                "output_dir": str(tmp_path),
                "name": "ds",
                "year": 2024,
                "stages": {"docs": {"pmtiles": False, "readme": False, "agents": False}},
            }
        )
        ctx = pipeline.build_context(config)
        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: False)

        pipeline.stage_docs(ctx)

        assert not (tmp_path / "README.md").exists()
        assert not (tmp_path / "AGENTS.md").exists()
        assert ctx.docs_result is not None
        assert ctx.docs_result.docs == [] and ctx.docs_result.tiles == {}

    def test_stage_docs_prunes_a_previous_run_when_everything_is_disabled(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Turning the docs stage's outputs off must retract them from the collection."""
        import json

        from ftw_dataset_tools.api import tiles
        from tests.test_api.test_stac import build_catalog

        result = build_catalog(tmp_path)
        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: False)

        def run(**docs_stage: object) -> None:
            config = DatasetConfig.from_dict(
                {
                    "fields_file": str(tmp_path / "ds_fields.parquet"),
                    "output_dir": str(tmp_path),
                    "name": "ds",
                    "year": 2024,
                    "stages": {"docs": docs_stage},
                }
            )
            pipeline.stage_docs(pipeline.build_context(config))

        run(pmtiles=False)
        # Stand in for an earlier run that had tippecanoe: assets the rerun must retract.
        seeded = json.loads(result.collection_path.read_text())
        seeded["assets"]["chips_tiles"] = {"href": "./chips.pmtiles"}
        seeded["assets"]["fields_tiles"] = {"href": "./fields.pmtiles"}
        seeded["assets"]["style-outline"] = {"href": "./styles/outline.json"}
        result.collection_path.write_text(json.dumps(seeded, indent=2))

        run(pmtiles=False, readme=False, agents=False)

        coll = json.loads(result.collection_path.read_text())
        assert "chips_tiles" not in coll["assets"] and "fields_tiles" not in coll["assets"]
        assert [k for k in coll["assets"] if k.startswith("style-")] == []
        assert {link["rel"] for link in coll["links"]}.isdisjoint({"describedby", "agents"})
        # Everything the stac stage wrote is left alone.
        for key in ("fields", "boundary_lines", "chips", "items"):
            assert coll["assets"][key] == seeded["assets"][key]
        assert [(link["rel"], link["href"]) for link in coll["links"]] == [
            ("root", "./collection.json"),
            ("child", "./chips/33UXP/catalog.json"),
        ]

    @pytest.mark.skipif(
        not tiles_module.tippecanoe_available(), reason="tippecanoe is not installed"
    )
    def test_stage_docs_with_tippecanoe_registers_tiles_and_styles(self, tmp_path: Path) -> None:
        import json

        from tests.test_api.test_stac import build_catalog

        result = build_catalog(tmp_path)
        config = DatasetConfig.from_dict(
            {
                "fields_file": str(tmp_path / "ds_fields.parquet"),
                "output_dir": str(tmp_path),
                "name": "ds",
                "year": 2024,
                "stages": {"docs": {"pmtiles": True}},
            }
        )
        ctx = pipeline.build_context(config)

        pipeline.stage_docs(ctx)

        assert (tmp_path / "chips.pmtiles").exists() and (tmp_path / "fields.pmtiles").exists()
        assert not list(tmp_path.glob("*.geojsonseq"))  # the intermediate is cleaned up
        coll = json.loads(result.collection_path.read_text())
        assert coll["assets"]["chips_tiles"]["href"] == "./chips.pmtiles"
        assert coll["assets"]["fields_tiles"]["file:size"] > 0
        style_keys = [k for k in coll["assets"] if k.startswith("style-")]
        assert style_keys and all(
            (tmp_path / "styles" / f"{k.removeprefix('style-')}.json").exists() for k in style_keys
        )
        assert ctx.docs_result is not None and ctx.docs_result.tippecanoe_used is True
        # Styles live in styles/, one directory below the PMTiles they reference, so
        # the embedded source URL must climb back up out of styles/ to find them.
        chip_style = json.loads((tmp_path / "styles" / "field-coverage.json").read_text())
        assert chip_style["sources"]["data"]["url"] == "pmtiles://../chips.pmtiles"
        field_style = json.loads((tmp_path / "styles" / "outline.json").read_text())
        assert field_style["sources"]["data"]["url"] == "pmtiles://../fields.pmtiles"


class TestSharedStageOrder:
    """``create-dataset`` and ``ftwd run`` must order their work from STAGE_ORDER alone.

    ``create-dataset`` selects and downloads imagery itself rather than through the
    imagery stages, so it hooks that work in with ``before_stage``. These guard that
    the hook lands where STAGE_ORDER puts imagery, and that docs stay downstream of
    it -- otherwise create-dataset documents a collection with no imagery in it.
    """

    def test_docs_come_after_imagery_in_stage_order(self) -> None:
        docs_at = pipeline.STAGE_ORDER.index("docs")
        assert pipeline.IMAGERY_STAGES
        for stage in pipeline.IMAGERY_STAGES:
            assert pipeline.STAGE_ORDER.index(stage) < docs_at

    def test_hook_runs_at_its_stage_position(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)
        seen: list[str] = []
        for name in pipeline.STAGE_ORDER:
            monkeypatch.setitem(
                pipeline._STAGE_FUNCS, name, lambda _ctx, name=name: seen.append(name)
            )

        pipeline.run_pipeline(
            ctx,
            ["stac", "docs"],
            before_stage={pipeline.IMAGERY_STAGES[0]: lambda _ctx: seen.append("imagery")},
        )

        assert seen == ["stac", "imagery", "docs"]

    def test_hook_on_an_unknown_stage_is_rejected(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config)

        with pytest.raises(ValueError, match="Unknown stage"):
            pipeline.run_pipeline(ctx, [], before_stage={"bogus": lambda _ctx: None})


class TestDownloadStageResumes:
    """The pipeline's download stage must resume, not re-attempt every chip.

    A completed download replaces a child item's band assets with the local
    ``image``, so re-attempting one has no band hrefs left to fetch and fails.
    Without ``resume=True`` a rebuild of an already-imaged dataset reports a
    failure for every chip instead of skipping them - which is exactly what a
    Luxembourg rebuild did: 0 skipped, 1358 failed.
    """

    def _catalog_with_a_downloaded_chip(self, out: Path) -> None:
        """A collection whose one child item already has its local image on disk."""
        out.mkdir(parents=True, exist_ok=True)
        (out / "collection.json").write_text("{}")
        chip_dir = out / "chips" / "33UXP" / "chip_001"
        chip_dir.mkdir(parents=True)
        item = {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "chip_001_planting_s2",
            "bbox": [10.0, 50.0, 10.01, 50.01],
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [[10.0, 50.0], [10.01, 50.0], [10.01, 50.01], [10.0, 50.01], [10.0, 50.0]]
                ],
            },
            "properties": {"datetime": "2024-05-01T00:00:00Z"},
            "links": [],
            "assets": {
                # A completed download leaves the local image in place of the
                # remote band hrefs, so re-attempting this chip could only fail.
                "image": {"href": "./chip_001_planting_image_s2.tif", "type": "image/tiff"}
            },
        }
        (chip_dir / "chip_001_planting_s2.json").write_text(json.dumps(item))
        (chip_dir / "chip_001_planting_image_s2.tif").write_bytes(b"fake image data")

    def test_an_already_downloaded_chip_is_skipped_not_failed(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        """The real stage, against a real catalog: 1 skipped, 0 failed, no network."""
        out = tmp_path / "out"
        ctx = pipeline.build_context(_config(sample_geoparquet_4326, out, year=2024))
        self._catalog_with_a_downloaded_chip(out)

        pipeline.stage_download_images(ctx)

        result = ctx.download_result
        assert (result.skipped, result.failed, result.successful) == (1, 0, 0)
        assert result.skipped_details[0]["reason"] == "Already downloaded"

    @pytest.mark.parametrize("configured", [True, False])
    def test_stage_honours_the_configured_resume(
        self,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        configured: bool,
    ) -> None:
        """resume defaults to True but stays overridable, e.g. to re-fetch new bands."""
        out = tmp_path / "out"
        config = _config(
            sample_geoparquet_4326,
            out,
            year=2024,
            stages={"download_images": {"resume": configured}},
        )
        ctx = pipeline.build_context(config)
        out.mkdir(parents=True, exist_ok=True)
        (out / "collection.json").write_text("{}")

        seen: dict = {}

        def fake_download(**kwargs: object) -> object:
            seen.update(kwargs)
            return SimpleNamespace(
                successful=0, skipped=0, failed=0, failed_details=[], skipped_details=[]
            )

        monkeypatch.setattr(pipeline, "download_imagery_for_catalog", fake_download)

        pipeline.stage_download_images(ctx)

        assert seen.get("resume") is configured, seen


class TestStageSelectImagesWiring:
    """stage_select_images passes the backend and its worker default through."""

    def _run_stage(
        self,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        stages: dict | None = None,
    ) -> dict:
        out = tmp_path / "out"
        config = _config(sample_geoparquet_4326, out, year=2024, stages=stages or {})
        ctx = pipeline.build_context(config)
        ctx.effective_year = 2024
        out.mkdir(parents=True, exist_ok=True)
        (out / "collection.json").write_text("{}")

        seen: dict = {}

        def fake_select(**kwargs: object) -> object:
            seen.update(kwargs)
            return SimpleNamespace(
                successful=0, skipped=0, failed=0, failed_details=[], skipped_details=[]
            )

        from ftw_dataset_tools.api.imagery import mosaic_selection, selection_workflow

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: True)
        monkeypatch.setattr(selection_workflow, "_select_mode", fake_select)
        pipeline.stage_select_images(ctx)
        return seen

    def test_defaults_to_parquet_backend_and_16_workers(
        self,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen = self._run_stage(sample_geoparquet_4326, tmp_path, monkeypatch)
        assert seen["search_backend"] == "parquet"
        assert seen["workers"] == 16

    def test_earth_search_backend_gets_4_workers(
        self,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen = self._run_stage(
            sample_geoparquet_4326,
            tmp_path,
            monkeypatch,
            stages={"select_images": {"search_backend": "earth-search"}},
        )
        assert seen["search_backend"] == "earth-search"
        assert seen["workers"] == 4

    def test_mosaic_mode_uses_the_configured_year(
        self,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen = self._run_stage(
            sample_geoparquet_4326,
            tmp_path,
            monkeypatch,
            stages={"select_images": {"imagery_mode": "mosaics"}},
        )
        assert seen["imagery_mode"] == "mosaics"
        assert seen["year"] == 2024

    def test_scene_mode_still_requires_a_year(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        ctx = pipeline.build_context(_config(sample_geoparquet_4326, out, year=2024))
        ctx.effective_year = None
        out.mkdir(parents=True, exist_ok=True)
        (out / "collection.json").write_text("{}")

        with pytest.raises(ValueError, match="A year is required"):
            pipeline.stage_select_images(ctx)


class TestMosaicYearValidation:
    """An unavailable mosaic year fails before any stage runs."""

    def test_unavailable_year_is_rejected_up_front(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: False)
        config = _config(
            sample_geoparquet_4326,
            tmp_path / "out",
            year=2023,
            stages={"select_images": {"imagery_mode": "mosaics"}},
        )
        ctx = pipeline.build_context(config, stages=["select_images"])
        with pytest.raises(mosaic_selection.MosaicYearError, match="2023"):
            pipeline._validate_stage_selection(ctx, ["select_images"])

    def test_scene_mode_never_checks_mosaic_years(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection

        def fail(_year: int) -> bool:
            raise AssertionError("checked a mosaic year in scene mode")

        monkeypatch.setattr(mosaic_selection, "year_available", fail)
        config = _config(sample_geoparquet_4326, tmp_path / "out", year=2023)
        ctx = pipeline.build_context(config, stages=["select_images"])
        pipeline._validate_stage_selection(ctx, ["select_images"])


class TestUniqueFieldIds:
    """Every stage after reproject sees fields whose ids are unique."""

    def _fields(self, tmp_path: Path) -> Path:
        left, right = box(10.0, 50.0, 10.01, 50.01), box(10.01, 50.0, 10.02, 50.01)
        gdf = gpd.GeoDataFrame(
            {
                "id": ["1", "1", "2", "2", "3", "3", "4"],
                # Parcel 1 was declared twice; only the second crop passes the filter.
                "crop": ["water", "wheat", "maize", "maize", "wheat", "maize", "wheat"],
            },
            geometry=[left, left, left, right, box(10.0, 50.02, 10.01, 50.03), right, right],
            crs="EPSG:4326",
        )
        path = tmp_path / "fields.parquet"
        gdf.to_parquet(path)
        return path

    def _ids(self, path: Path) -> list[str]:
        return [r[0] for r in duckdb.execute(f"SELECT id FROM '{path}'").fetchall()]

    def _old_staging_dir(self, tmp_path: Path, *, full_unique: bool = False):
        """An output dir an older ftwd left: fields and filtered fields with repeated ids."""
        config = _config(self._fields(tmp_path), tmp_path / "out", name="ds", year=2023)
        config.class_filter = ClassFilter("crop", ["wheat", "maize"], ["water"])
        ctx = pipeline.build_context(config)
        ctx.output_dir.mkdir(parents=True)
        shutil.copyfile(self._fields(tmp_path), ctx.output_fields_path)
        shutil.copyfile(self._fields(tmp_path), ctx.field_polygons_path)
        if full_unique:  # e.g. ftwd dedupe-fields in place on the full fields only
            field_ids.dedupe_fields(ctx.output_fields_path, ctx.output_fields_path)
        return ctx

    @pytest.mark.parametrize("stage", ["filter", "chips", "boundaries", "masks"])
    def test_stages_that_join_on_ids_refuse_repeated_ids(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
    ) -> None:
        ctx = self._old_staging_dir(tmp_path)
        monkeypatch.setitem(pipeline._STAGE_FUNCS, stage, pytest.fail)
        with pytest.raises(StageInputError, match="rebuilds every stage after it"):
            pipeline.run_pipeline(ctx, [stage])

    @pytest.mark.parametrize("stages", [["select_images", "download_images"], ["stac", "docs"]])
    def test_stages_that_do_not_join_on_ids_still_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stages: list[str]
    ) -> None:
        ctx = self._old_staging_dir(tmp_path)
        ran: list[str] = []
        for stage in stages:
            monkeypatch.setitem(pipeline._STAGE_FUNCS, stage, lambda _ctx, s=stage: ran.append(s))
        pipeline.run_pipeline(ctx, stages)
        assert ran == stages

    def test_a_rerun_from_reproject_rebuilds_an_old_output_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reproject rewrites both fields files, so the old ones must not block it."""
        ctx = self._old_staging_dir(tmp_path)
        ran: list[str] = []
        for stage in ("chips", "boundaries", "masks"):
            monkeypatch.setitem(pipeline._STAGE_FUNCS, stage, lambda _ctx, s=stage: ran.append(s))
        pipeline.run_pipeline(ctx, ["reproject", "filter", "chips", "boundaries", "masks"])
        assert ran == ["chips", "boundaries", "masks"]
        assert ctx.dedup_result is not None and ctx.dedup_result.changed
        for path in (ctx.output_fields_path, ctx.field_polygons_path):
            assert not field_ids.find_duplicate_ids(path)

    def test_deduping_only_the_full_fields_in_place_is_not_a_rebuild(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctx = self._old_staging_dir(tmp_path, full_unique=True)
        monkeypatch.setitem(pipeline._STAGE_FUNCS, "chips", pytest.fail)
        with pytest.raises(StageInputError, match=r"ds_fields_filtered\.parquet"):
            pipeline.run_pipeline(ctx, ["chips", "masks"])

    def test_a_run_that_refilters_needs_only_the_full_fields_unique(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctx = self._old_staging_dir(tmp_path, full_unique=True)
        ran: list[str] = []
        for stage in ("filter", "chips"):
            monkeypatch.setitem(pipeline._STAGE_FUNCS, stage, lambda _ctx, s=stage: ran.append(s))
        pipeline.run_pipeline(ctx, ["filter", "chips"])
        assert ran == ["filter", "chips"]

    def test_reproject_stores_float_ids_as_whole_numbers(self, tmp_path: Path) -> None:
        """Ids like '1.0' become '1' before the duplicates are resolved."""
        left, right = box(10.0, 50.0, 10.01, 50.01), box(10.01, 50.0, 10.02, 50.01)
        path = tmp_path / "fields.parquet"
        gpd.GeoDataFrame(
            {"id": ["1.0", "2.0", "2.00"], "crop": ["wheat", "wheat", "maize"]},
            geometry=[left, right, box(10.0, 50.02, 10.01, 50.03)],
            crs="EPSG:4326",
        ).to_parquet(path)
        ctx = pipeline.build_context(_config(path, tmp_path / "out", name="ds", year=2023))

        pipeline.run_pipeline(ctx, ["reproject"])

        # '2.0' and '2.00' are one id once stripped, so the dedupe step renumbers them.
        assert sorted(self._ids(ctx.output_fields_path)) == ["1", "2_1", "2_2"]

    def test_a_later_stage_runs_on_unique_ids(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = _config(self._fields(tmp_path), tmp_path / "out", name="ds", year=2023)
        ctx = pipeline.build_context(config)
        pipeline.run_pipeline(ctx, ["reproject"])
        ran = []
        monkeypatch.setitem(pipeline._STAGE_FUNCS, "chips", ran.append)
        pipeline.run_pipeline(ctx, ["chips"])
        assert ran == [ctx]

    def test_filtered_fields_outlines_and_embeddings_get_unique_ids(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api import chip_fields, field_embeddings

        config = _config(
            self._fields(tmp_path),
            tmp_path / "out",
            name="ds",
            year=2023,
            stages={"chips": {"field_embeddings": True}},
        )
        config.class_filter = ClassFilter("crop", ["wheat", "maize"], ["water"])
        ctx = pipeline.build_context(config)
        pipeline.run_pipeline(ctx, ["reproject", "filter"])

        assert ctx.dedup_result is not None
        assert ctx.dedup_result.groups["same_parcel"] == 1
        full = self._ids(ctx.output_fields_path)
        # Field 2's rows have no metrics:area, so they are renumbered, not merged.
        assert full == ["1", "2_1", "2_2", "3_1", "3_2", "4"]
        # The declaration the filter includes was kept, so parcel 1 survives the filter.
        filtered = self._ids(ctx.field_polygons_path)
        assert filtered == full

        seen: dict[str, list[str]] = {}

        def outlines(fields_file, *_args, **_kwargs):
            seen["outlines"] = self._ids(fields_file)
            return SimpleNamespace()

        def embeddings(fields_file, *_args, **_kwargs):
            seen["embeddings"] = self._ids(fields_file)

        monkeypatch.setattr(chip_fields, "write_chip_fields", outlines)
        monkeypatch.setattr(chip_fields, "summary_lines", lambda _result: [])
        monkeypatch.setattr(field_embeddings, "is_current", lambda *_a, **_k: False)
        monkeypatch.setattr(field_embeddings, "add_field_embeddings", embeddings)
        pipeline._write_chip_fields(ctx, ctx.config.stages.masks, [])
        pipeline._add_field_embeddings(ctx)
        assert seen == {"outlines": filtered, "embeddings": full}
        for ids in seen.values():
            assert len(ids) == len(set(ids))


class TestChipIds:
    """``ftwd run --chip-ids``: the per-chip stages build only the listed chips."""

    CHIPS = ("ftw-33TXM0102", "ftw-33TXN0102")

    def _ctx(
        self, sample_geoparquet_4326: Path, tmp_path: Path, chip_ids: frozenset[str] | None
    ) -> pipeline.PipelineContext:
        from shapely.geometry import LineString

        config = _config(
            sample_geoparquet_4326,
            tmp_path / "out",
            year=2024,
            stages={
                "masks": {"mask_types": ["semantic_2_class"], "workers": 1},
                "stac": {"crop_calendar": False},
            },
        )
        ctx = pipeline.build_context(config, chip_ids=chip_ids)
        ctx.output_dir.mkdir(parents=True)
        ctx.chips_base_dir.mkdir()
        cells = [box(18.0, 40.0, 18.01, 40.01), box(18.01, 40.0, 18.02, 40.01)]
        gpd.GeoDataFrame(
            {"id": list(self.CHIPS), "field_coverage_pct": [20.0, 20.0]},
            geometry=cells,
            crs="EPSG:4326",
        ).to_parquet(ctx.chips_path)
        fields = [box(18.002, 40.002, 18.004, 40.004), box(18.012, 40.002, 18.014, 40.004)]
        gpd.GeoDataFrame({"id": [1, 2]}, geometry=fields, crs="EPSG:4326").to_parquet(
            ctx.field_polygons_path
        )
        gpd.GeoDataFrame(
            {"id": [1, 2]},
            geometry=[LineString(f.exterior.coords) for f in fields],
            crs="EPSG:4326",
        ).to_parquet(ctx.boundary_lines_path)
        return ctx

    def test_masks_and_stac_build_only_the_listed_chips(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, frozenset({"ftw-33TXN0102"}))

        pipeline.stage_masks(ctx)
        pipeline.stage_stac(ctx)

        chip_dirs = sorted(
            p.relative_to(ctx.chips_base_dir) for p in ctx.chips_base_dir.glob("*/*") if p.is_dir()
        )
        assert chip_dirs == [Path("33TXN/ftw-33TXN0102_2024")]
        assert ctx.masks_results["semantic_2class"].total_created == 1
        assert ctx.stac_result.total_items == 1
        assert set(ctx.stac_result.subcatalog_paths) == {"33TXN"}
        with duckdb.connect() as con:
            ids = con.execute(
                f"SELECT id FROM read_parquet('{ctx.output_dir / 'items.parquet'}')"
            ).fetchall()
        assert ids == [("ftw-33TXN0102_2024",)]

    def test_without_chip_ids_every_chip_is_built(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, None)
        pipeline.stage_masks(ctx)
        assert ctx.masks_results["semantic_2class"].total_created == 2

    def test_a_list_naming_no_chip_of_the_file_is_refused(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, frozenset({"nope", "nope2"}))
        with pytest.raises(StageInputError, match=r"2 chip\(s\) that .* does not hold.*nope"):
            pipeline.stage_masks(ctx)
        assert not any(ctx.chips_base_dir.iterdir())
        with pytest.raises(StageInputError, match="nope"):
            pipeline.stage_stac(ctx)

    def test_an_id_not_in_the_chips_file_is_skipped(
        self, sample_geoparquet_4326: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Selection drops chips no mosaic covers; a rerun with the same list goes on."""
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, frozenset({"ftw-33TXN0102", "nope"}))
        pipeline.stage_masks(ctx)
        assert ctx.chip_ids == {"ftw-33TXN0102"}
        assert ctx.masks_results["semantic_2class"].total_created == 1
        assert any("1 chip(s) that" in m and "Skipping them" in m for m in caplog.messages)

    def test_the_docs_stage_is_refused(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, frozenset({"ftw-33TXN0102"}))
        with pytest.raises(StageInputError, match="can't run the docs stage"):
            pipeline.run_pipeline(ctx, ["masks", "docs"])

    def test_select_images_gets_only_the_listed_chips(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, None)
        pipeline.stage_masks(ctx)
        pipeline.stage_stac(ctx)
        ctx.chip_ids = frozenset({"ftw-33TXM0102"})
        seen: dict = {}

        def fake_select(*_args: object, **kwargs: object) -> object:
            seen.update(kwargs)
            return SimpleNamespace(dropped=[])

        monkeypatch.setattr(pipeline, "select_imagery_modes_for_catalog", fake_select)
        pipeline.stage_select_images(ctx)

        assert [item.id for item, _path in seen["chip_items"]] == ["ftw-33TXM0102_2024"]

    def test_download_images_gets_the_listed_item_ids(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctx = self._ctx(sample_geoparquet_4326, tmp_path, frozenset({"ftw-33TXM0102"}))
        (ctx.output_dir / "collection.json").write_text("{}")
        seen: dict = {}

        def fake_download(**kwargs: object) -> object:
            seen.update(kwargs)
            return SimpleNamespace()

        monkeypatch.setattr(pipeline, "download_imagery_for_catalog", fake_download)
        pipeline.stage_download_images(ctx)

        assert seen["chip_item_ids"] == frozenset({"ftw-33TXM0102_2024"})


class TestReadChipIds:
    def test_skips_blank_and_comment_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "ids.txt"
        path.write_text(
            "# added chips\nftw-33TXM0102\n\n  ftw-33TXN0102  \n  # indented\nftw-33TXM0102\n"
        )
        assert pipeline.read_chip_ids(path) == {"ftw-33TXM0102", "ftw-33TXN0102"}

    def test_an_empty_list_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "ids.txt"
        path.write_text("# none\n")
        with pytest.raises(StageInputError, match="lists no chip ids"):
            pipeline.read_chip_ids(path)

    def test_a_missing_file_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(StageInputError, match="Can't read the chip ids"):
            pipeline.read_chip_ids(tmp_path / "nope.txt")
