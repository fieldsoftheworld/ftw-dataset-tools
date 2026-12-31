"""CLI tests for the ftwd run command."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import yaml
from click.testing import CliRunner

from ftw_dataset_tools.api.crop_stats import CropStatsResult
from ftw_dataset_tools.api.field_stats import FieldStatsResult
from ftw_dataset_tools.api.pipeline import PipelineContext
from ftw_dataset_tools.commands.run import _print_summary, run

if TYPE_CHECKING:
    from pathlib import Path


def _write_config(path: Path, fields_file: Path, **overrides: object) -> Path:
    data: dict = {
        "fields_file": str(fields_file),
        "year": 2023,
        "stages": {"splits": {"split_type": "random-uniform"}},
    }
    data.update(overrides)  # type: ignore[arg-type]
    path.write_text(yaml.safe_dump(data))
    return path


class TestRunCommand:
    def test_help(self) -> None:
        result = CliRunner().invoke(run, ["--help"])
        assert result.exit_code == 0
        assert "config-driven" in result.output or "config file" in result.output

    def test_list_stages(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        result = CliRunner().invoke(run, [str(config_path), "--list-stages"])
        assert result.exit_code == 0
        assert "reproject" in result.output
        assert "download_images" in result.output

    def test_dry_run_shows_resolved_config_and_stages(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        result = CliRunner().invoke(run, [str(config_path), "--dry-run"])
        assert result.exit_code == 0
        assert "Config (resolved):" in result.output
        assert "Stages that would run:" in result.output
        assert "reproject" in result.output
        # download_images disabled by default -> not in the run list
        assert "select_images" in result.output

    def test_missing_config_file(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(run, [str(tmp_path / "nope.yaml")])
        assert result.exit_code != 0

    def test_invalid_config_reports_error(self, tmp_path: Path) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text(yaml.safe_dump({"fields_file": "f.parquet", "bogus": 1}))
        result = CliRunner().invoke(run, [str(config_path), "--dry-run"])
        assert result.exit_code != 0
        assert "Unknown key" in result.output

    def test_only_conflicts_with_from(self, sample_geoparquet_4326: Path, tmp_path: Path) -> None:
        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        result = CliRunner().invoke(run, [str(config_path), "--only", "masks", "--from", "chips"])
        assert result.exit_code != 0
        assert "cannot be combined" in result.output

    def test_unknown_stage_reports_error(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        result = CliRunner().invoke(run, [str(config_path), "--only", "bogus"])
        assert result.exit_code != 0
        assert "Unknown stage" in result.output

    def test_corrupt_mask_reports_the_file_without_a_traceback(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        """A MaskReadError from the stac stage becomes a plain CLI error, not a traceback."""
        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.assets import MaskReadError

        mask_path = tmp_path / "out" / "ftw-1" / "ftw-1_semantic_3_class.tif"

        def _boom(*_args: object, **_kwargs: object) -> None:
            raise MaskReadError(mask_path, f"Could not read raster {mask_path}: corrupt")

        monkeypatch.setattr(pipeline, "run_pipeline", _boom)
        config_path = _write_config(
            tmp_path / "c.yaml", sample_geoparquet_4326, output_dir=str(tmp_path / "out"), name="ds"
        )

        result = CliRunner().invoke(run, [str(config_path), "--through", "stac"])

        assert result.exit_code == 1
        assert "ftw-1_semantic_3_class.tif" in result.output
        assert "Traceback" not in result.output
        assert result.exception is None or isinstance(result.exception, SystemExit)

    def test_imagery_from_another_run_is_a_plain_error(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        """A selection conflict names the fix instead of raising a traceback."""
        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.imagery.catalog_ops import SelectionConflictError

        def _boom(*_args: object, **_kwargs: object) -> None:
            raise SelectionConflictError("2 chip(s) already hold imagery from a different run.")

        monkeypatch.setattr(pipeline, "run_pipeline", _boom)
        config_path = _write_config(
            tmp_path / "c.yaml", sample_geoparquet_4326, output_dir=str(tmp_path / "out")
        )

        result = CliRunner().invoke(run, [str(config_path)])

        assert result.exit_code == 1
        assert "different run" in result.output
        assert "new output_dir" in result.output
        assert "select-images --force" in result.output

    def test_run_through_reproject_writes_provenance(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "out"
        config_path = _write_config(
            tmp_path / "c.yaml", sample_geoparquet_4326, output_dir=str(out), name="ds"
        )
        result = CliRunner().invoke(run, [str(config_path), "--through", "reproject"])
        assert result.exit_code == 0, result.output
        assert (out / "ds_fields.parquet").exists()
        assert (out / "ftwd-config.resolved.yaml").exists()


class TestRunChipIds:
    def test_dry_run_reports_the_chip_count(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        ids = tmp_path / "ids.txt"
        ids.write_text("# added\nftw-33UXP0410\n\nftw-33UXP0412\n")
        result = CliRunner().invoke(
            run, [str(config_path), "--dry-run", "--from", "masks", "--chip-ids", str(ids)]
        )
        assert result.exit_code == 0, result.output
        assert "Chips: 2 (--chip-ids)" in result.output

    def test_an_empty_list_is_a_usage_error(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        ids = tmp_path / "ids.txt"
        ids.write_text("# nothing\n\n")
        result = CliRunner().invoke(run, [str(config_path), "--chip-ids", str(ids)])
        assert result.exit_code == 2
        assert "lists no chip ids" in result.output

    def test_the_ids_reach_the_pipeline(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import pipeline

        config_path = _write_config(tmp_path / "c.yaml", sample_geoparquet_4326)
        ids = tmp_path / "ids.txt"
        ids.write_text("ftw-33UXP0410\n")
        seen: dict = {}

        def fake_build_context(_config, **kwargs):
            seen.update(kwargs)
            raise pipeline.StageInputError("stop here")

        monkeypatch.setattr(pipeline, "build_context", fake_build_context)
        result = CliRunner().invoke(
            run, [str(config_path), "--from", "masks", "--chip-ids", str(ids)]
        )
        assert result.exit_code == 1
        assert seen["chip_ids"] == frozenset({"ftw-33UXP0410"})


class TestRunDryRunRemote:
    def test_dry_run_url_config_reports_source_without_fetching(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.cli import cli

        def boom(*_args, **_kwargs):
            raise AssertionError("fetch_source must not be called")

        monkeypatch.setattr(pipeline, "fetch_source", boom)
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            "fields_file: https://x/lu.parquet\n"
            f"output_dir: {tmp_path / 'out'}\n"
            "year: 2024\n"
            "stages:\n"
            "  splits:\n"
            "    split_type: random-uniform\n"
        )

        result = CliRunner().invoke(cli, ["run", str(cfg), "--dry-run"])

        assert result.exit_code == 0, result.output
        assert "https://x/lu.parquet" in result.output

    def test_dry_run_reports_the_source_collection_and_its_title(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.cli import cli

        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            "fields_file: https://x/lu.parquet\n"
            "source_via: https://x/collection.json\n"
            "source_title: Luxembourg fields\n"
            f"output_dir: {tmp_path / 'out'}\n"
            "year: 2024\n"
        )

        result = CliRunner().invoke(cli, ["run", str(cfg), "--dry-run"])

        assert result.exit_code == 0, result.output
        assert "  via: https://x/collection.json" in result.output
        assert "  title: Luxembourg fields" in result.output


class TestPrintSummaryCropComposition:
    def _base_ctx(self, tmp_path: Path) -> Mock:
        ctx = Mock(spec=PipelineContext)
        ctx.output_dir = tmp_path
        ctx.chips_result = FieldStatsResult(
            output_path=tmp_path / "chips.parquet",
            total_cells=10,
            cells_with_coverage=7,
            average_coverage=50.0,
            max_coverage=90.0,
        )
        ctx.splits_result = None
        ctx.masks_results = {}
        ctx.stac_result = None
        ctx.selection_result = None
        ctx.download_result = None
        ctx.preview_result = None
        ctx.docs_result = None
        ctx.field_embeddings_result = None
        ctx.chip_fields_result = None
        return ctx

    def test_field_embeddings_line_when_written(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.field_embeddings import FieldEmbeddingsResult

        ctx = self._base_ctx(tmp_path)
        ctx.crop_stats_result = None
        ctx.land_cover_result = None
        ctx.field_embeddings_result = FieldEmbeddingsResult(5, 5, 0, ("aef",), 2022)

        _print_summary(ctx)

        assert "Field embeddings (aef, 2022): 5 of 5 fields" in capsys.readouterr().out

    def test_failed_masks_make_the_run_incomplete(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from ftw_dataset_tools.api.pipeline import run_failures

        ctx = self._base_ctx(tmp_path)
        ctx.masks_results = {
            "instance": SimpleNamespace(total_skipped=2),
            "semantic_2class": SimpleNamespace(total_skipped=0),
        }
        assert run_failures(ctx) == "2 instance mask(s) failed"
        ctx.chip_fields_result = SimpleNamespace(failed=[("c1", "bad geometry")])
        assert run_failures(ctx) == ("2 instance mask(s) failed; 1 chip(s) failed field outlines")

    def test_failed_imagery_chips_make_the_run_incomplete(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from ftw_dataset_tools.api.pipeline import run_failures

        ctx = self._base_ctx(tmp_path)
        ctx.preview_result = None
        assert run_failures(ctx) is None
        ctx.selection_result = SimpleNamespace(failed=0)
        ctx.download_result = SimpleNamespace(failed=3)
        assert run_failures(ctx) == "3 image(s) failed download"

    def test_populated_crop_composition(self, tmp_path: Path, capsys) -> None:
        ctx = self._base_ctx(tmp_path)
        ctx.crop_stats_result = CropStatsResult(
            chips_total=10, chips_with_crops=7, distinct_codes=3, skipped=False
        )

        _print_summary(ctx)

        assert "Crop composition: 7/10 chips, 3 HCAT codes" in capsys.readouterr().out

    def test_skipped_crop_composition(self, tmp_path: Path, capsys) -> None:
        ctx = self._base_ctx(tmp_path)
        ctx.crop_stats_result = CropStatsResult(
            chips_total=10,
            chips_with_crops=0,
            distinct_codes=0,
            skipped=True,
            reason="fields carry no hcat:code column",
        )

        _print_summary(ctx)

        out = capsys.readouterr().out
        assert "Crop composition: skipped (fields carry no hcat:code column)" in out

    def test_disabled_crop_composition(self, tmp_path: Path, capsys) -> None:
        ctx = self._base_ctx(tmp_path)
        ctx.crop_stats_result = None

        _print_summary(ctx)

        assert "Crop composition: disabled" in capsys.readouterr().out

    def test_no_crop_line_when_chips_stage_did_not_run(self, tmp_path: Path, capsys) -> None:
        """Resuming past chips says nothing about a composition it never touched."""
        ctx = self._base_ctx(tmp_path)
        ctx.chips_result = None
        ctx.crop_stats_result = None

        _print_summary(ctx)

        assert "Crop composition" not in capsys.readouterr().out


class TestPrintSummaryMasksSkippedAndReused:
    def _ctx(self, tmp_path: Path, mask_result) -> Mock:
        ctx = Mock(spec=PipelineContext)
        ctx.output_dir = tmp_path
        ctx.chips_result = None
        ctx.splits_result = None
        ctx.masks_results = {"semantic_2class": mask_result}
        ctx.crop_stats_result = None
        ctx.stac_result = None
        ctx.selection_result = None
        ctx.download_result = None
        ctx.preview_result = None
        ctx.docs_result = None
        return ctx

    def test_skipped_line_printed_when_present(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(
            masks_created=[],
            masks_skipped=[("g1", "ValueError: boom")],
            field_dataset="ds",
        )
        _print_summary(self._ctx(tmp_path, mask_result))

        out = capsys.readouterr().out
        assert "Masks skipped: 1 (see log for reasons)" in out

    def test_no_skipped_line_when_none_skipped(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(masks_created=[], masks_skipped=[], field_dataset="ds")
        _print_summary(self._ctx(tmp_path, mask_result))

        assert "Masks skipped" not in capsys.readouterr().out

    def test_reused_line_printed_when_present(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(
            masks_created=[], masks_skipped=[], field_dataset="ds", masks_existing=5
        )
        _print_summary(self._ctx(tmp_path, mask_result))

        assert "Masks reused: 5" in capsys.readouterr().out

    def test_no_reused_line_when_nothing_existing(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(masks_created=[], masks_skipped=[], field_dataset="ds")
        _print_summary(self._ctx(tmp_path, mask_result))

        assert "Masks reused" not in capsys.readouterr().out

    def test_restarts_line_printed_when_present(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(
            masks_created=[], masks_skipped=[], field_dataset="ds", pool_restarts=2
        )
        _print_summary(self._ctx(tmp_path, mask_result))

        assert "Worker pool restarts: 2" in capsys.readouterr().out

    def test_no_restarts_line_when_zero(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(masks_created=[], masks_skipped=[], field_dataset="ds")
        _print_summary(self._ctx(tmp_path, mask_result))

        assert "Worker pool restarts" not in capsys.readouterr().out


class TestRunSourceFetchError:
    def test_fetch_failure_prints_clean_error(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import pipeline
        from ftw_dataset_tools.api.source import SourceFetchError

        def boom(*_args, **_kwargs):
            raise SourceFetchError("could not fetch https://x/y.parquet: HTTP Error 403")

        monkeypatch.setattr(pipeline, "fetch_source", boom)
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            "fields_file: https://x/y.parquet\n"
            f"output_dir: {tmp_path / 'out'}\n"
            "year: 2024\n"
            "stages:\n"
            "  splits:\n"
            "    split_type: random-uniform\n"
        )

        result = CliRunner().invoke(run, [str(cfg)])

        assert result.exit_code != 0
        assert "could not fetch" in result.output
        assert "Traceback" not in result.output


class TestRunPmtilesTrueWithoutTippecanoe:
    def test_missing_tippecanoe_prints_clean_error(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api import tiles
        from tests.test_api.test_stac import build_catalog

        build_catalog(tmp_path)
        monkeypatch.setattr(tiles, "tippecanoe_available", lambda: False)

        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {
                    "fields_file": str(tmp_path / "ds_fields.parquet"),
                    "output_dir": str(tmp_path),
                    "name": "ds",
                    "year": 2024,
                    "stages": {"docs": {"pmtiles": True}},
                }
            )
        )

        result = CliRunner().invoke(run, [str(cfg), "--only", "docs"])

        assert result.exit_code != 0
        # Distinctive phrase from the RuntimeError message, not just "tippecanoe"
        # (which would also match the tmp_path directory pytest names after this test).
        assert "tippecanoe is not installed" in result.output
        assert "Traceback" not in result.output


class TestPrintSummaryDocs:
    """The docs stage gets a summary line like every other stage."""

    def _ctx(self, tmp_path: Path, docs_result, pmtiles: str | bool = "auto") -> Mock:
        from ftw_dataset_tools.api.config import DatasetConfig

        ctx = Mock(spec=PipelineContext)
        ctx.output_dir = tmp_path
        ctx.chips_result = None
        ctx.crop_stats_result = None
        ctx.splits_result = None
        ctx.masks_results = {}
        ctx.stac_result = None
        ctx.selection_result = None
        ctx.download_result = None
        ctx.preview_result = None
        ctx.docs_result = docs_result
        ctx.config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"docs": {"pmtiles": pmtiles}}}
        )
        return ctx

    def _result(self, tmp_path: Path, **kwargs):
        from ftw_dataset_tools.api.pipeline import DocsStageResult
        from ftw_dataset_tools.api.styles import StyleResult

        defaults = {
            "tiles": {
                "chips_tiles": tmp_path / "chips.pmtiles",
                "fields_tiles": tmp_path / "fields.pmtiles",
            },
            "styles": [
                StyleResult(f"s{i}", tmp_path / f"s{i}.json", f"S{i}", [], i == 0) for i in range(5)
            ],
            "docs": [tmp_path / "README.md", tmp_path / "AGENTS.md"],
            "tippecanoe_used": True,
        }
        defaults.update(kwargs)
        return DocsStageResult(**defaults)

    def test_full_docs_line(self, tmp_path: Path, capsys) -> None:
        _print_summary(self._ctx(tmp_path, self._result(tmp_path)))

        assert "Docs: README.md, AGENTS.md; 2 PMTiles, 5 styles" in capsys.readouterr().out

    def test_missing_tippecanoe_under_auto_is_called_out(self, tmp_path: Path, capsys) -> None:
        result = self._result(tmp_path, tiles={}, styles=[], tippecanoe_used=False)

        _print_summary(self._ctx(tmp_path, result))

        out = capsys.readouterr().out
        assert "Docs: README.md, AGENTS.md; 0 PMTiles, 0 styles (tippecanoe not found)" in out

    def test_pmtiles_disabled_is_not_reported_as_missing(self, tmp_path: Path, capsys) -> None:
        result = self._result(tmp_path, tiles={}, styles=[], tippecanoe_used=False)

        _print_summary(self._ctx(tmp_path, result, pmtiles=False))

        out = capsys.readouterr().out
        assert "Docs: README.md, AGENTS.md; 0 PMTiles, 0 styles" in out
        assert "tippecanoe not found" not in out

    def test_docs_disabled_line_lists_only_the_counts(self, tmp_path: Path, capsys) -> None:
        """readme and agents both off: no document names, and no stray separator."""
        result = self._result(tmp_path, docs=[])

        _print_summary(self._ctx(tmp_path, result))

        out = capsys.readouterr().out
        assert "  Docs: 2 PMTiles, 5 styles" in out
        assert "Docs: ; " not in out

    def test_no_docs_line_when_the_stage_did_not_run(self, tmp_path: Path, capsys) -> None:
        _print_summary(self._ctx(tmp_path, None))

        assert "Docs:" not in capsys.readouterr().out


class TestPrintSummaryImagery:
    """The imagery stages report their failures, not just their successes."""

    def _ctx(self, tmp_path: Path, selection=None, download=None, preview=None) -> Mock:
        ctx = Mock(spec=PipelineContext)
        ctx.output_dir = tmp_path
        ctx.chips_result = None
        ctx.crop_stats_result = None
        ctx.splits_result = None
        ctx.masks_results = {}
        ctx.stac_result = None
        ctx.selection_result = selection
        ctx.download_result = download
        ctx.preview_result = preview
        ctx.docs_result = None
        return ctx

    def _selection(self, **kwargs):
        from ftw_dataset_tools.api.imagery.selection_workflow import (
            MultiModeSelectionResult,
            SelectionWorkflowResult,
        )

        return MultiModeSelectionResult(by_mode={"scenes": SelectionWorkflowResult(**kwargs)})

    def _download(self, **kwargs):
        from ftw_dataset_tools.api.imagery.download_workflow import DownloadWorkflowResult

        return DownloadWorkflowResult(**kwargs)

    def test_counts_every_outcome(self, tmp_path: Path, capsys) -> None:
        result = self._selection(successful=770, skipped=4, failed=1)

        _print_summary(self._ctx(tmp_path, selection=result))

        assert "Imagery selection: 770 ok, 4 skipped, 1 failed" in capsys.readouterr().out

    def test_names_the_first_error(self, tmp_path: Path, capsys) -> None:
        result = self._selection(
            failed=775,
            failed_details=[
                {"chip": "ftw-31UFR9620_2025", "error": "does not resolve to a STAC object"},
                {"chip": "other", "error": "something else"},
            ],
        )

        _print_summary(self._ctx(tmp_path, selection=result))

        out = capsys.readouterr().out
        assert "Imagery selection: 0 ok, 0 skipped, 775 failed" in out
        assert "(first error: does not resolve to a STAC object)" in out
        assert "something else" not in out

    def test_download_gets_the_same_line(self, tmp_path: Path, capsys) -> None:
        result = self._download(
            successful=2, failed=1, failed_details=[{"item": "chip_planting_s2", "error": "404"}]
        )

        _print_summary(self._ctx(tmp_path, download=result))

        out = capsys.readouterr().out
        assert "Imagery download: 2 ok, 0 skipped, 1 failed (first error: 404)" in out

    def test_download_line_counts_redrawn_previews(self, tmp_path: Path, capsys) -> None:
        """The first error stays by the download counts; the redraws come after."""
        result = self._download(
            skipped=5,
            failed=1,
            failed_details=[{"item": "chip_planting_s2", "error": "404"}],
            previews_redrawn=1,
            previews_redraw_failed=1,
        )

        _print_summary(self._ctx(tmp_path, download=result))

        out = capsys.readouterr().out
        assert (
            "Imagery download: 0 ok, 5 skipped, 1 failed (first error: 404); "
            "previews redrawn: 1; previews not redrawn: 1 (see log)"
        ) in out

    def test_preview_mode_line_counts_redrawn_previews(self, tmp_path: Path, capsys) -> None:
        from ftw_dataset_tools.api.imagery.preview_workflow import PreviewWorkflowResult

        result = PreviewWorkflowResult(skipped=4, previews_redrawn=2)

        _print_summary(self._ctx(tmp_path, preview=result))

        out = capsys.readouterr().out
        assert "Chip previews: 0 ok, 4 skipped, 0 failed; previews redrawn: 2" in out

    def test_no_lines_when_the_stages_did_not_run(self, tmp_path: Path, capsys) -> None:
        _print_summary(self._ctx(tmp_path))

        assert "Imagery" not in capsys.readouterr().out
