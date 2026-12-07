"""Tests for the create-dataset CLI command."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import click
import geopandas as gpd
import pytest
from click.testing import CliRunner, Result
from shapely.geometry import box

from ftw_dataset_tools.api.dataset import CreateDatasetResult
from ftw_dataset_tools.api.imagery import selection_workflow
from ftw_dataset_tools.api.imagery.download_workflow import DownloadWorkflowResult
from ftw_dataset_tools.api.imagery.parallel import DEFAULT_WORKERS
from ftw_dataset_tools.api.imagery.selection_workflow import SelectionWorkflowResult, SkipCode
from ftw_dataset_tools.api.stac import STACGenerationResult
from ftw_dataset_tools.cli import cli
from ftw_dataset_tools.commands import create_dataset as create_dataset_module

if TYPE_CHECKING:
    from pathlib import Path


class TestCreateDatasetCommand:
    """Tests for create-dataset command."""

    def test_min_coverage_defaults_to_one_percent(self) -> None:
        params = {p.name: p for p in cli.get_command(click.Context(cli), "create-dataset").params}
        assert params["min_coverage"].default == 1.0

    def test_help(self) -> None:
        """Test --help works."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-dataset", "--help"])
        assert result.exit_code == 0
        assert "Create a complete training dataset" in result.output

    def test_missing_input(self) -> None:
        """Test error for missing input argument."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-dataset"])
        assert result.exit_code != 0

    def test_nonexistent_file(self) -> None:
        """Test error for nonexistent input file."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-dataset", "/nonexistent/fields.parquet"])
        assert result.exit_code != 0

    def test_split_type_is_optional(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = CliRunner().invoke(
            cli, ["create-dataset", "--skip-images", str(sample_fields_geoparquet)]
        )

        assert result.exit_code == 0, result.output
        assert captured["split_type"] is None

    def test_scale_options_reach_create_dataset(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        CliRunner().invoke(
            cli,
            [
                "create-dataset",
                "--skip-images",
                str(sample_fields_geoparquet),
                "--split-type",
                "block3x3-hash",
                "--scale-percent",
                "10",
                "--scale-min-blocks",
                "0",
            ],
        )

        assert captured["split_type"] == "block3x3-hash"
        assert captured["scale_percent"] == 10
        assert captured["scale_min_blocks"] == 0

    def test_km_size_reaches_create_dataset_and_is_reported(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = CliRunner().invoke(
            cli,
            [
                "create-dataset",
                "--skip-images",
                str(sample_fields_geoparquet),
                "--split-type",
                "block3x3",
                "--km-size",
                "0.5",
            ],
        )

        assert captured["km_size"] == 0.5
        assert "Chip size: 0.5 km (500 m) (--km-size is in kilometres)" in result.output

    def test_km_size_defaults_to_the_ftw_grid(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        CliRunner().invoke(
            cli,
            [
                "create-dataset",
                "--skip-images",
                str(sample_fields_geoparquet),
                "--split-type",
                "block3x3",
            ],
        )

        assert captured["km_size"] == 2.0

    @pytest.mark.parametrize(
        ("bad", "message"),
        [("500", "kilometres"), ("0.1234", "whole number of metres"), ("big", "not a number")],
    )
    def test_invalid_km_size_rejected(
        self, sample_fields_geoparquet: Path, bad: str, message: str
    ) -> None:
        result = CliRunner().invoke(
            cli,
            [
                "create-dataset",
                str(sample_fields_geoparquet),
                "--split-type",
                "block3x3",
                "--km-size",
                bad,
            ],
        )

        assert result.exit_code != 0
        assert "Invalid value for '--km-size'" in result.output
        assert message in result.output


class TestCreateDatasetMaskTypes:
    """Tests for --mask-types parsing and validation."""

    def test_decode_types_listed_in_help(self) -> None:
        """The DECODE layers are discoverable from --help."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-dataset", "--help"])

        assert result.exit_code == 0
        assert "decode_boundary" in result.output
        assert "decode_distance" in result.output

    def test_decode_types_not_on_by_default(self) -> None:
        """The shown default stays the three standard mask types."""
        from ftw_dataset_tools.api.config import DEFAULT_MASK_TYPES

        assert "decode_boundary" not in DEFAULT_MASK_TYPES
        assert "decode_distance" not in DEFAULT_MASK_TYPES

    def test_invalid_mask_type_rejected(self, sample_fields_geoparquet: Path) -> None:
        """An unknown mask type fails before any work starts."""
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-dataset",
                str(sample_fields_geoparquet),
                "--split-type",
                "random-uniform",
                "--mask-types",
                "decode_bounary",  # typo
            ],
        )

        assert result.exit_code != 0
        assert "Invalid mask type" in result.output
        # The error lists the valid options, including the DECODE ones.
        assert "decode_boundary" in result.output

    def test_decode_mask_types_accepted(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Requesting only the DECODE layers passes validation and reaches the pipeline."""
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        runner = CliRunner()
        runner.invoke(
            cli,
            [
                "create-dataset",
                "--skip-images",
                str(sample_fields_geoparquet),
                "--split-type",
                "random-uniform",
                "--mask-types",
                "decode_boundary,decode_distance",
            ],
        )

        assert captured["mask_types"] == ["decode_boundary", "decode_distance"]

    def test_mask_types_are_whitespace_tolerant(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Spaces around the commas do not break validation."""
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        runner = CliRunner()
        runner.invoke(
            cli,
            [
                "create-dataset",
                "--skip-images",
                str(sample_fields_geoparquet),
                "--split-type",
                "random-uniform",
                "--mask-types",
                "semantic_2_class, decode_distance",
            ],
        )

        assert captured["mask_types"] == ["semantic_2_class", "decode_distance"]

    @pytest.mark.parametrize(("extra", "expected"), [([], False), (["--land-cover"], True)])
    def test_land_cover_flag_reaches_the_api(
        self,
        sample_fields_geoparquet: Path,
        monkeypatch: pytest.MonkeyPatch,
        extra: list[str],
        expected: bool,
    ) -> None:
        """Land cover is off unless --land-cover is passed."""
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        _invoke(sample_fields_geoparquet, *extra)

        assert captured["land_cover"] is expected

    def test_land_cover_flag_in_help(self) -> None:
        result = CliRunner().invoke(cli, ["create-dataset", "--help"])

        assert "--land-cover" in result.output


@dataclass
class SelectionStub:
    """Records calls to _select_mode and controls what it does."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    result: SelectionWorkflowResult = field(
        default_factory=lambda: SelectionWorkflowResult(successful=2, skipped=1, failed=0)
    )
    error: BaseException | None = None


@pytest.fixture
def stub_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SelectionStub:
    """Stub out dataset creation and imagery selection.

    Dataset creation is replaced with a fixed result pointing at an empty chips
    catalog, so tests exercise only the imagery handling in the command.
    """
    output_dir = tmp_path / "out"
    chips_base_dir = output_dir / "chips"
    chips_base_dir.mkdir(parents=True)

    def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
        # The real pipeline calls on_imagery at the imagery stages' position, before
        # the docs stage; the stub stands in for that.
        on_imagery = kwargs.get("on_imagery")
        if on_imagery is not None:
            on_imagery(output_dir)
        return CreateDatasetResult(
            output_dir=output_dir,
            field_dataset="fields",
            fields_file=output_dir / "fields_fields.parquet",
            chips_file=output_dir / "fields_chips.parquet",
            boundary_lines_file=output_dir / "fields_boundary_lines.parquet",
            chips_base_dir=chips_base_dir,
            stac_result=STACGenerationResult(
                collection_path=output_dir / "collection.json",
                items_parquet_path=output_dir / "fields_chips.parquet",
                subcatalog_paths={},
                total_items=3,
                temporal_extent=(
                    datetime(2023, 1, 1, tzinfo=UTC),
                    datetime(2023, 12, 31, tzinfo=UTC),
                ),
            ),
        )

    stub = SelectionStub()

    def fake_select(**kwargs: Any) -> SelectionWorkflowResult:
        stub.calls.append(kwargs)
        if stub.error is not None:
            raise stub.error
        return stub.result

    monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)
    monkeypatch.setattr(selection_workflow, "_select_mode", fake_select)
    return stub


def _invoke(fields_file: Path, *extra: str, year: str | None = "2023") -> Result:
    """Run create-dataset with the required options plus any extras."""
    args = ["create-dataset", str(fields_file), "--split-type", "random-uniform"]
    if year is not None:
        args += ["--year", year]
    return CliRunner().invoke(cli, [*args, *extra])


class TestCreateDatasetImageSelection:
    """Tests for how create-dataset delegates image selection."""

    def test_uses_shared_selection_workflow(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path, tmp_path: Path
    ) -> None:
        """Selection is delegated to _select_mode with CLI options."""
        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 0, result.output
        assert len(stub_pipeline.calls) == 1
        kwargs = stub_pipeline.calls[0]
        assert kwargs["year"] == 2023
        assert kwargs["cloud_cover_chip"] == 2.0
        assert kwargs["buffer_days"] == 14
        assert kwargs["catalog_dir"] == tmp_path / "out"

    def test_search_backend_defaults_to_parquet(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls[0]["search_backend"] == "parquet"

    def test_search_backend_option_reaches_workflow(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        result = _invoke(sample_fields_geoparquet, "--search-backend", "earth-search")

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls[0]["search_backend"] == "earth-search"

    def test_passes_through_selection_options(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """Non-default imagery options reach the workflow."""
        result = _invoke(
            sample_fields_geoparquet,
            "--cloud-cover-chip",
            "10",
            "--nodata-max",
            "5",
            "--buffer-days",
            "21",
            "--num-buffer-expansions",
            "1",
            "--buffer-expansion-size",
            "7",
        )

        assert result.exit_code == 0, result.output
        kwargs = stub_pipeline.calls[0]
        assert kwargs["cloud_cover_chip"] == 10.0
        assert kwargs["nodata_max"] == 5.0
        assert kwargs["buffer_days"] == 21
        assert kwargs["num_buffer_expansions"] == 1
        assert kwargs["buffer_expansion_size"] == 7

    def test_skips_existing_selections_by_default(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """Chips with existing selections are skipped unless forced (issue #32)."""
        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls[0]["force"] is False

    def test_force_image_selection_overwrites(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """--force-image-selection re-selects chips that already have imagery."""
        result = _invoke(sample_fields_geoparquet, "--force-image-selection")

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls[0]["force"] is True

    @pytest.mark.usefixtures("stub_pipeline")
    def test_reports_selection_counts(self, sample_fields_geoparquet: Path) -> None:
        """Summary reports counts from the workflow result."""
        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 0, result.output
        assert "Imagery selection: 2 ok, 1 skipped, 0 failed" in result.output
        assert "Scenes summary" not in result.output
        assert "Failed:" not in result.output

    def test_skip_images_does_not_select(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """--skip-images bypasses selection entirely."""
        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls == []

    def test_download_images_forces_selection(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """--download-images still selects, even alongside --skip-images."""
        result = _invoke(sample_fields_geoparquet, "--skip-images", "--download-images")

        assert result.exit_code == 0, result.output
        assert len(stub_pipeline.calls) == 1
        assert "Downloaded: 0" in result.output


class TestCreateDatasetImageSelectionErrors:
    """Error and edge cases for image selection."""

    def test_reports_failed_chips(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """Failed chips are reported without failing the run."""
        stub_pipeline.result = SelectionWorkflowResult(successful=1, skipped=0, failed=2)

        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 0, result.output
        assert "Imagery selection: 1 ok, 0 skipped, 2 failed" in result.output

    def test_drops_a_chip_no_mosaic_covers(
        self,
        stub_pipeline: SelectionStub,
        sample_fields_geoparquet: Path,
        sample_geoparquet_4326: Path,
        tmp_path: Path,
    ) -> None:
        from tests.test_api.test_chip_removal import (
            build_dataset,
            catalog_item_ids,
            chips_ids,
            item_path,
            items_ids,
        )

        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        gone = "ftw-33TXN0103"
        stub_pipeline.result = SelectionWorkflowResult(
            skipped=1,
            skipped_details=[
                {
                    "chip": f"{gone}_2024",
                    "code": SkipCode.NO_IMAGERY,
                    "reason": "no tile",
                    "uncovered": True,
                }
            ],
        )

        with patch(
            "ftw_dataset_tools.api.imagery.mosaic_selection.year_available", return_value=True
        ):
            result = _invoke(sample_fields_geoparquet, "--imagery-mode", "mosaics")

        assert result.exit_code == 0, result.output
        assert "Dropped chips without imagery: 1" in result.output
        assert not item_path(ctx, gone).parent.exists()
        assert gone not in chips_ids(ctx)
        assert f"{gone}_2024" not in items_ids(ctx)
        assert catalog_item_ids(ctx) == ["ftw-33TXM0102_2024", "ftw-33TXN0102_2024"]

    def test_reports_empty_catalog(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """A catalog with nothing to select reports zeros rather than erroring."""
        stub_pipeline.result = SelectionWorkflowResult()

        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 0, result.output
        assert "Imagery selection: 0 ok, 0 skipped, 0 failed" in result.output

    def test_selection_value_error_exits_nonzero(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """A ValueError from the workflow aborts with exit 1 and a readable message."""
        stub_pipeline.error = ValueError("No cloud-free scenes for chip")

        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 1
        assert "No cloud-free scenes for chip" in result.output

    def test_keyboard_interrupt_exits_130(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        """Interrupting selection exits 130 instead of dumping a traceback."""
        stub_pipeline.error = KeyboardInterrupt()

        result = _invoke(sample_fields_geoparquet)

        assert result.exit_code == 130
        assert "Interrupted by user" in result.output

    @pytest.mark.usefixtures("stub_pipeline")
    def test_year_required_when_not_derivable(self, tmp_path: Path) -> None:
        """Selection without --year fails when fields have no datetime column."""
        gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[box(10, 50, 10.01, 50.01)], crs="EPSG:4326")
        fields_file = tmp_path / "no_datetime.parquet"
        gdf.to_parquet(fields_file)

        result = _invoke(fields_file, year=None)

        assert result.exit_code != 0
        assert "--year is required for image selection" in result.output

    def test_invalid_cloud_cover_rejected(self, sample_fields_geoparquet: Path) -> None:
        """Out-of-range cloud cover is rejected before any work happens."""
        result = _invoke(sample_fields_geoparquet, "--cloud-cover-chip", "150")

        assert result.exit_code != 0


class TestChecksumsFlag:
    def test_checksums_flag_forwarded(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--checksums forwards checksums=True to dataset.create_dataset."""
        captured: dict[str, Any] = {}

        def fake_create_dataset(**kwargs: Any) -> CreateDatasetResult:
            captured.update(kwargs)
            raise SystemExit(0)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        runner = CliRunner()
        runner.invoke(
            cli,
            [
                "create-dataset",
                str(sample_fields_geoparquet),
                "--split-type",
                "random-uniform",
                "--year",
                "2024",
                "--checksums",
                "--skip-images",
            ],
        )

        assert captured["checksums"] is True


class TestCreateDatasetDocsSummary:
    """create-dataset also runs the docs stage, so its summary reports it too."""

    def test_docs_summary_line_included(
        self, sample_fields_geoparquet: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.pipeline import DocsStageResult

        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            return CreateDatasetResult(
                output_dir=tmp_path,
                field_dataset="fields",
                fields_file=tmp_path / "fields_fields.parquet",
                chips_file=tmp_path / "fields_chips.parquet",
                boundary_lines_file=tmp_path / "fields_boundary_lines.parquet",
                docs_result=DocsStageResult(
                    tiles={"chips_tiles": tmp_path / "chips.pmtiles"},
                    styles=[],
                    docs=[tmp_path / "README.md", tmp_path / "AGENTS.md"],
                    tippecanoe_used=True,
                ),
            )

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert "Docs: README.md, AGENTS.md; 1 PMTiles, 0 styles" in result.output

    def test_no_docs_line_when_docs_stage_did_not_run(
        self, sample_fields_geoparquet: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            return CreateDatasetResult(
                output_dir=tmp_path,
                field_dataset="fields",
                fields_file=tmp_path / "fields_fields.parquet",
                chips_file=tmp_path / "fields_chips.parquet",
                boundary_lines_file=tmp_path / "fields_boundary_lines.parquet",
            )

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert "Docs:" not in result.output


class TestCreateDatasetMasksSummary:
    """create-dataset reports masks skipped/reused alongside masks created."""

    @staticmethod
    def _result_with_masks(tmp_path: Path, mask_result) -> CreateDatasetResult:
        return CreateDatasetResult(
            output_dir=tmp_path,
            field_dataset="fields",
            fields_file=tmp_path / "fields_fields.parquet",
            chips_file=tmp_path / "fields_chips.parquet",
            boundary_lines_file=tmp_path / "fields_boundary_lines.parquet",
            masks_results={"semantic_2class": mask_result},
        )

    def test_skipped_and_reused_lines_printed(
        self, sample_fields_geoparquet: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(
            masks_created=[],
            masks_skipped=[("g1", "ValueError: boom")],
            field_dataset="fields",
            masks_existing=5,
        )

        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            return self._result_with_masks(tmp_path, mask_result)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert "Masks skipped: 1 (see log for reasons)" in result.output
        assert "Masks reused: 5" in result.output

    def test_no_skipped_or_reused_lines_when_none(
        self, sample_fields_geoparquet: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(masks_created=[], masks_skipped=[], field_dataset="fields")

        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            return self._result_with_masks(tmp_path, mask_result)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert "Masks skipped" not in result.output
        assert "Masks reused" not in result.output

    def test_restarts_line_printed_when_present(
        self, sample_fields_geoparquet: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(
            masks_created=[], masks_skipped=[], field_dataset="fields", pool_restarts=1
        )

        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            return self._result_with_masks(tmp_path, mask_result)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert "Worker pool restarts: 1" in result.output

    def test_no_restarts_line_when_zero(
        self, sample_fields_geoparquet: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api.masks import CreateMasksResult

        mask_result = CreateMasksResult(masks_created=[], masks_skipped=[], field_dataset="fields")

        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            return self._result_with_masks(tmp_path, mask_result)

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code == 0, result.output
        assert "Worker pool restarts" not in result.output


class TestCreateDatasetRuntimeError:
    def test_runtime_error_prints_clean_message(
        self, sample_fields_geoparquet: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A RuntimeError (e.g. pmtiles: true without tippecanoe) aborts cleanly."""

        def fake_create_dataset(**_kwargs: Any) -> CreateDatasetResult:
            raise RuntimeError(
                "stages.docs.pmtiles is true but tippecanoe is not installed. "
                "Install tippecanoe, or set stages.docs.pmtiles to auto or false."
            )

        monkeypatch.setattr(create_dataset_module.dataset, "create_dataset", fake_create_dataset)

        result = _invoke(sample_fields_geoparquet, "--skip-images")

        assert result.exit_code != 0
        assert "tippecanoe is not installed" in result.output
        assert "Traceback" not in result.output


class TestCreateDatasetImageDownload:
    """--download-images uses the same parallel workflow as the other two paths.

    It used to run its own serial loop, so a pipeline download took roughly four
    times as long as `ftwd download-images` over the same catalog.
    """

    @pytest.fixture
    def download_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []

        def fake_download(**kwargs: Any) -> DownloadWorkflowResult:
            calls.append(kwargs)
            return DownloadWorkflowResult(successful=4, skipped=1, failed=2)

        monkeypatch.setattr(create_dataset_module, "download_imagery_for_catalog", fake_download)
        return calls

    @pytest.mark.usefixtures("stub_pipeline")
    def test_delegates_to_shared_workflow(
        self, download_calls: list[dict[str, Any]], sample_fields_geoparquet: Path, tmp_path: Path
    ) -> None:
        result = _invoke(sample_fields_geoparquet, "--download-images")

        assert result.exit_code == 0, result.output
        assert len(download_calls) == 1
        kwargs = download_calls[0]
        assert kwargs["catalog_dir"] == tmp_path / "out"
        assert kwargs["bands"] == ["red", "green", "blue", "nir"]
        assert kwargs["resume"] is True
        assert kwargs["workers"] == DEFAULT_WORKERS

    @pytest.mark.usefixtures("stub_pipeline")
    def test_prints_the_redrawn_previews(
        self, monkeypatch: pytest.MonkeyPatch, sample_fields_geoparquet: Path
    ) -> None:
        monkeypatch.setattr(
            create_dataset_module,
            "download_imagery_for_catalog",
            lambda **_kwargs: DownloadWorkflowResult(previews_redrawn=3, previews_redraw_failed=1),
        )

        result = _invoke(sample_fields_geoparquet, "--download-images")

        assert result.exit_code == 0, result.output
        assert "Previews redrawn: 3" in result.output
        assert "Previews not redrawn: 1 (see log)" in result.output

    @pytest.mark.usefixtures("stub_pipeline")
    def test_image_workers_passed_through(
        self, download_calls: list[dict[str, Any]], sample_fields_geoparquet: Path
    ) -> None:
        result = _invoke(sample_fields_geoparquet, "--download-images", "--image-workers", "8")

        assert result.exit_code == 0, result.output
        assert download_calls[0]["workers"] == 8

    def test_image_workers_reaches_selection(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        result = _invoke(sample_fields_geoparquet, "--image-workers", "6")

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls[0]["workers"] == 6

    @pytest.mark.usefixtures("stub_pipeline", "download_calls")
    def test_reports_download_counts(self, sample_fields_geoparquet: Path) -> None:
        result = _invoke(sample_fields_geoparquet, "--download-images")

        assert result.exit_code == 0, result.output
        assert "Downloaded: 4" in result.output
        assert "Skipped: 1" in result.output
        assert "Failed: 2" in result.output

    @pytest.mark.usefixtures("stub_pipeline")
    @pytest.mark.parametrize("resolution", ["10", "5", "2.5", "1.25", "20"])
    def test_mask_resolution_does_not_upsample_imagery(
        self, download_calls: list[dict[str, Any]], sample_fields_geoparquet: Path, resolution: str
    ) -> None:
        result = _invoke(sample_fields_geoparquet, "--download-images", "--resolution", resolution)

        assert result.exit_code == 0, result.output
        assert download_calls[0]["resolution"] == 10.0

    def test_invalid_image_workers_rejected(self, sample_fields_geoparquet: Path) -> None:
        result = _invoke(sample_fields_geoparquet, "--image-workers", "0")

        assert result.exit_code == 2


class TestCreateDatasetMosaics:
    """--imagery-mode mosaics reaches the shared selection workflow."""

    def test_mosaic_mode_and_year_reach_the_workflow(
        self,
        stub_pipeline: SelectionStub,
        sample_fields_geoparquet: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: True)
        result = _invoke(sample_fields_geoparquet, "--imagery-mode", "mosaics", year="2022")

        assert result.exit_code == 0, result.output
        assert stub_pipeline.calls[0]["imagery_mode"] == "mosaics"
        assert stub_pipeline.calls[0]["year"] == 2022

    def test_selection_conflict_names_the_force_flag(
        self,
        stub_pipeline: SelectionStub,
        sample_fields_geoparquet: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection
        from ftw_dataset_tools.api.imagery.catalog_ops import SelectionConflictError

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: True)
        stub_pipeline.error = SelectionConflictError("3 chip(s) already hold imagery.")
        result = _invoke(sample_fields_geoparquet, "--imagery-mode", "mosaics")

        assert result.exit_code == 1
        assert "already hold imagery" in result.output
        assert "--force-image-selection" in result.output

    def test_both_modes_select_scenes_then_mosaics(
        self,
        stub_pipeline: SelectionStub,
        sample_fields_geoparquet: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: True)
        result = _invoke(
            sample_fields_geoparquet,
            "--imagery-mode",
            "mosaics",
            "--imagery-mode",
            "scenes",
            "--buffer-days",
            "7",
        )

        assert result.exit_code == 0, result.output
        assert [(c["imagery_mode"], c["year"]) for c in stub_pipeline.calls] == [
            ("scenes", 2023),
            ("mosaics", 2023),
        ]
        assert stub_pipeline.calls[0]["buffer_days"] == 7
        assert "Imagery selection (scenes): 2 ok, 1 skipped, 0 failed" in result.output
        assert "Imagery selection (mosaics): 2 ok, 1 skipped, 0 failed" in result.output

    def test_both_modes_skip_mosaics_for_a_year_without_them(
        self,
        stub_pipeline: SelectionStub,
        sample_fields_geoparquet: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: False)
        result = _invoke(
            sample_fields_geoparquet, "--imagery-mode", "scenes", "--imagery-mode", "mosaics"
        )

        # Not an error: each chip of 2023 skips its mosaics (see selection_workflow).
        assert result.exit_code == 0, result.output
        assert [c["imagery_mode"] for c in stub_pipeline.calls] == ["scenes", "mosaics"]

    def test_scenes_without_a_year_fail_before_any_work(
        self, stub_pipeline: SelectionStub, sample_fields_geoparquet: Path
    ) -> None:
        with patch.object(create_dataset_module.dataset, "create_dataset") as create:
            result = _invoke(sample_fields_geoparquet, year=None)

        assert result.exit_code == 1
        assert "--year is required for image selection" in result.output
        create.assert_not_called()
        assert stub_pipeline.calls == []

    def test_mosaics_alone_for_a_year_without_them_fail_before_any_work(
        self,
        stub_pipeline: SelectionStub,
        sample_fields_geoparquet: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from ftw_dataset_tools.api.imagery import mosaic_selection

        monkeypatch.setattr(mosaic_selection, "year_available", lambda _year: False)
        result = _invoke(sample_fields_geoparquet, "--imagery-mode", "mosaics")

        assert result.exit_code == 2
        assert "Mosaics for 2023 are not available" in result.output
        assert stub_pipeline.calls == []
