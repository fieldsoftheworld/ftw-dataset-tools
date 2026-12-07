"""Chips that selection finds no imagery for are dropped from the dataset."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pystac
import pytest

from ftw_dataset_tools.api import pipeline
from ftw_dataset_tools.api.imagery import selection_workflow
from ftw_dataset_tools.api.imagery.catalog_ops import has_mode_selection
from ftw_dataset_tools.api.imagery.mosaic_selection import MosaicSelectionResult
from ftw_dataset_tools.api.imagery.selection_workflow import (
    MultiModeSelectionResult,
    NoCloudFreeScenesError,
    SelectionWorkflowResult,
    SkipCode,
    drop_chips_without_imagery,
)
from ftw_dataset_tools.api.imagery.summary import selection_summary_lines
from tests.test_api.test_chip_removal import (
    build_dataset,
    catalog_item_ids,
    chips_ids,
    item_path,
    items_ids,
)
from tests.test_api.test_imagery.test_mosaics import _selection

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ftw_dataset_tools.api.imagery.scene_selection import SceneSelectionResult

NO_TILE = "No complete 2024 mosaics: Q1 no mosaic tile, nor any set of tiles, covers the chip"
UNCOVERED = "ftw-33TXN0103"
UNCOVERED_ITEM = f"{UNCOVERED}_2024"


@contextmanager
def mosaics(uncovered: set[str], *, broken: frozenset[str] = frozenset()) -> Iterator[None]:
    """Mosaic selection that covers every chip but ``uncovered`` and raises on ``broken``."""

    def select(chip_id: str, bbox: tuple, year: int, **_kwargs: object) -> MosaicSelectionResult:
        if chip_id in broken:
            raise OSError("read timed out")
        if chip_id in uncovered:
            return MosaicSelectionResult(
                chip_id=chip_id, bbox=bbox, requested_year=year, skipped_reason=NO_TILE
            )
        return replace(_selection(year=year, requested=year), chip_id=chip_id, bbox=bbox)

    with (
        patch("ftw_dataset_tools.api.imagery.mosaic_selection.year_available", return_value=True),
        patch.object(selection_workflow, "select_mosaics_for_chip", side_effect=select),
    ):
        yield


@pytest.fixture
def ctx(sample_geoparquet_4326: Path, tmp_path: Path) -> pipeline.PipelineContext:
    return build_dataset(sample_geoparquet_4326, tmp_path / "out")


class TestPipeline:
    def test_a_chip_no_mosaic_covers_is_dropped_from_every_output(
        self, ctx: pipeline.PipelineContext, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        with mosaics({UNCOVERED_ITEM}):
            pipeline.stage_select_images(ctx)

        kept = ["ftw-33TXM0102", "ftw-33TXN0102"]
        assert chips_ids(ctx) == kept
        assert items_ids(ctx) == [f"{chip}_2024" for chip in kept]
        assert catalog_item_ids(ctx) == [f"{chip}_2024" for chip in kept]
        assert not item_path(ctx, UNCOVERED).parent.exists()
        for chip in kept:
            item = pystac.Item.from_file(str(item_path(ctx, chip)))
            assert has_mode_selection(item, "mosaics")
        assert ctx.selection_result.dropped == [{"chip": UNCOVERED_ITEM, "reason": NO_TILE}]
        assert f"Dropped {UNCOVERED_ITEM}: no imagery ({NO_TILE})" in caplog.messages
        assert "Dropped 1 chip(s) without imagery from the dataset" in caplog.messages
        assert "  Dropped chips without imagery: 1" in selection_summary_lines(ctx.selection_result)

    def test_chips_with_imagery_drop_nothing(self, ctx: pipeline.PipelineContext) -> None:
        with mosaics(set()):
            pipeline.stage_select_images(ctx)

        assert len(chips_ids(ctx)) == 3
        assert ctx.selection_result.dropped == []
        assert not any("Dropped" in line for line in selection_summary_lines(ctx.selection_result))

    def test_a_chip_whose_selection_failed_is_kept_for_a_rerun(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        with mosaics(set(), broken=frozenset({UNCOVERED_ITEM})):
            pipeline.stage_select_images(ctx)

        assert UNCOVERED in chips_ids(ctx)
        assert item_path(ctx, UNCOVERED).is_file()
        assert ctx.selection_result.dropped == []
        assert pipeline.imagery_failures(ctx) == "1 chip(s) failed selection"

    def test_chip_ids_drop_the_added_chip_and_leave_the_rest(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        """``ftwd run --chip-ids`` (add_chips.py): the chips file holds every chip."""
        other = item_path(ctx, "ftw-33TXN0102").read_bytes()
        ctx.chip_ids = frozenset({UNCOVERED})
        with mosaics({UNCOVERED_ITEM}):
            pipeline.stage_select_images(ctx)

        assert chips_ids(ctx) == ["ftw-33TXM0102", "ftw-33TXN0102"]
        assert not item_path(ctx, UNCOVERED).parent.exists()
        assert item_path(ctx, "ftw-33TXN0102").read_bytes() == other

    def test_a_rerun_keeps_what_the_first_run_dropped_out(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        with mosaics({UNCOVERED_ITEM}):
            pipeline.stage_select_images(ctx)
            pipeline.stage_select_images(ctx)

        assert chips_ids(ctx) == ["ftw-33TXM0102", "ftw-33TXN0102"]
        assert ctx.selection_result.dropped == []
        assert ctx.selection_result.by_mode["mosaics"].skipped == 2

    def test_the_caller_can_keep_chips_without_imagery(self, ctx: pipeline.PipelineContext) -> None:
        with mosaics({UNCOVERED_ITEM}):
            result = selection_workflow.select_imagery_modes_for_catalog(
                ctx.output_dir, "mosaics", year=2024, workers=1, drop_without_imagery=False
            )

        assert result.dropped == []
        assert UNCOVERED in chips_ids(ctx)
        assert item_path(ctx, UNCOVERED).is_file()

    def test_failing_on_a_missing_chip_drops_nothing(self, ctx: pipeline.PipelineContext) -> None:
        with mosaics({UNCOVERED_ITEM}), pytest.raises(NoCloudFreeScenesError):
            selection_workflow.select_imagery_modes_for_catalog(
                ctx.output_dir, "mosaics", year=2024, on_missing="fail", workers=1
            )

        assert UNCOVERED in chips_ids(ctx)


class TestBothModes:
    def test_a_chip_with_scenes_but_no_mosaics_is_kept(
        self,
        ctx: pipeline.PipelineContext,
        mock_selection_result: SceneSelectionResult,
        mock_selection_result_planting_only: SceneSelectionResult,
    ) -> None:
        def scenes(chip_id: str, **_kwargs: object) -> SceneSelectionResult:
            if chip_id == "ftw-33TXN0102_2024":
                return mock_selection_result
            return mock_selection_result_planting_only

        uncovered = {UNCOVERED_ITEM, "ftw-33TXN0102_2024"}
        with (
            mosaics(uncovered),
            patch.object(selection_workflow, "select_scenes_for_chip", side_effect=scenes),
            patch.object(selection_workflow, "ensure_crop_calendar_exists"),
            patch.object(selection_workflow, "_build_scene_index", return_value=None),
        ):
            result = selection_workflow.select_imagery_modes_for_catalog(
                ctx.output_dir, ("scenes", "mosaics"), year=2024, workers=1
            )

        # ftw-33TXM0102 has mosaics, ftw-33TXN0102 scenes, ftw-33TXN0103 neither.
        assert chips_ids(ctx) == ["ftw-33TXM0102", "ftw-33TXN0102"]
        assert [d["chip"] for d in result.dropped] == [UNCOVERED_ITEM]


class TestWhichChipsAreDropped:
    def _result(self, *details: tuple[str, str], mode: str = "mosaics") -> MultiModeSelectionResult:
        skipped = [{"chip": chip, "code": code, "reason": "r"} for chip, code in details]
        result = SelectionWorkflowResult(skipped=len(skipped), skipped_details=skipped)
        return MultiModeSelectionResult(by_mode={mode: result})

    def test_scenes_alone_never_drop_a_chip(self, ctx: pipeline.PipelineContext) -> None:
        """No scene can mean unreadable candidates or this run's cloud limits."""
        path = item_path(ctx, UNCOVERED)
        item = pystac.Item.from_file(str(path))
        result = self._result((UNCOVERED_ITEM, SkipCode.NO_IMAGERY), mode="scenes")
        assert drop_chips_without_imagery(ctx.output_dir, result, [(item, path)]) == []
        assert path.is_file()

    def test_a_chip_skipped_for_its_input_is_left_alone(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        path = item_path(ctx, UNCOVERED)
        item = pystac.Item.from_file(str(path))
        for code in (SkipCode.NO_YEAR, SkipCode.NO_BBOX, SkipCode.NO_MOSAICS_FOR_YEAR):
            result = self._result((UNCOVERED_ITEM, code))
            assert drop_chips_without_imagery(ctx.output_dir, result, [(item, path)]) == []
        assert path.is_file()

    def test_a_chip_another_mode_failed_on_is_kept(self, ctx: pipeline.PipelineContext) -> None:
        path = item_path(ctx, UNCOVERED)
        item = pystac.Item.from_file(str(path))
        result = self._result((UNCOVERED_ITEM, SkipCode.NO_IMAGERY))
        result.by_mode["scenes"] = SelectionWorkflowResult(
            failed=1, failed_details=[{"chip": UNCOVERED_ITEM, "error": "boom"}]
        )
        assert drop_chips_without_imagery(ctx.output_dir, result, [(item, path)]) == []
        assert path.is_file()

    def test_no_imagery_drops_the_chip(self, ctx: pipeline.PipelineContext) -> None:
        path = item_path(ctx, UNCOVERED)
        item = pystac.Item.from_file(str(path))
        result = self._result((UNCOVERED_ITEM, SkipCode.NO_IMAGERY))
        dropped = drop_chips_without_imagery(ctx.output_dir, result, [(item, path)])
        assert dropped == [{"chip": UNCOVERED_ITEM, "reason": "r"}]
        assert not path.exists()
