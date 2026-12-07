"""Chips that selection finds no imagery for are dropped from the dataset."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import duckdb
import pystac
import pytest

from ftw_dataset_tools.api import chip_removal, pipeline
from ftw_dataset_tools.api.chips_io import write_chips
from ftw_dataset_tools.api.geo import ensure_spatial_loaded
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
from ftw_dataset_tools.api.splits import CreateSplitsResult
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
TOO_MUCH_NODATA = "No complete 2024 mosaics: Q2 nodata in chip window (52RGP_0_0 0.50%)"
UNCOVERED = "ftw-33TXN0103"
UNCOVERED_ITEM = f"{UNCOVERED}_2024"


@contextmanager
def mosaics(
    uncovered: set[str],
    *,
    broken: frozenset[str] = frozenset(),
    nodata: frozenset[str] = frozenset(),
) -> Iterator[None]:
    """Mosaic selection that covers every chip but ``uncovered``, finds too much nodata
    over ``nodata`` and raises on ``broken``."""

    def select(chip_id: str, bbox: tuple, year: int, **_kwargs: object) -> MosaicSelectionResult:
        if chip_id in broken:
            raise OSError("read timed out")
        if chip_id in uncovered:
            return MosaicSelectionResult(
                chip_id=chip_id,
                bbox=bbox,
                requested_year=year,
                skipped_reason=NO_TILE,
                uncovered=True,
            )
        if chip_id in nodata:
            return MosaicSelectionResult(
                chip_id=chip_id, bbox=bbox, requested_year=year, skipped_reason=TOO_MUCH_NODATA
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
        # The summaries of ftwd run and create-dataset count what is left.
        assert ctx.stac_result.total_items == 2
        assert set(ctx.stac_result.subcatalog_paths) == {"33TXM", "33TXN"}

    def test_the_split_counts_follow_a_drop(self, ctx: pipeline.PipelineContext) -> None:
        with duckdb.connect() as con:
            ensure_spatial_loaded(con)
            write_chips(
                ctx.chips_path,
                con,
                f"SELECT *, CASE WHEN id = '{UNCOVERED}' THEN 'test' ELSE 'train' END AS split "
                f"FROM read_parquet('{ctx.chips_path}')",
            )
        ctx.splits_result = CreateSplitsResult(
            ctx.chips_path, "random-uniform", (80, 10, 10), 3, 2, 0, 1
        )
        with mosaics({UNCOVERED_ITEM}):
            pipeline.stage_select_images(ctx)

        result = ctx.splits_result
        assert (result.total_chips, result.train_count, result.test_count) == (2, 2, 0)

    def test_a_square_left_empty_leaves_the_counts(self, ctx: pipeline.PipelineContext) -> None:
        with mosaics({"ftw-33TXM0102_2024"}):
            pipeline.stage_select_images(ctx)

        assert ctx.stac_result.total_items == 2
        assert set(ctx.stac_result.subcatalog_paths) == {"33TXN"}

    def test_a_chip_whose_quarter_has_too_much_nodata_is_kept(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        """nodata_max is this run's choice; only missing coverage drops a chip."""
        with mosaics(set(), nodata=frozenset({UNCOVERED_ITEM})):
            pipeline.stage_select_images(ctx)

        assert UNCOVERED in chips_ids(ctx)
        assert item_path(ctx, UNCOVERED).is_file()
        assert ctx.selection_result.dropped == []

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

    def test_chip_ids_go_on_to_download_without_the_dropped_chip(
        self, ctx: pipeline.PipelineContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict = {}

        def download(**kwargs: object) -> object:
            seen.update(kwargs)
            return SimpleNamespace(failed=0)

        monkeypatch.setattr(pipeline, "download_imagery_for_catalog", download)
        ctx.chip_ids = frozenset({UNCOVERED, "ftw-33TXN0102"})
        with mosaics({UNCOVERED_ITEM}):
            pipeline.stage_select_images(ctx)
        pipeline.stage_download_images(ctx)

        assert ctx.chip_ids == {"ftw-33TXN0102"}
        assert seen["chip_item_ids"] == {"ftw-33TXN0102_2024"}

    def test_a_chip_ids_rerun_skips_the_dropped_chip(
        self, ctx: pipeline.PipelineContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """add_chips.py reruns ``--from masks --chip-ids added.txt`` with the same list."""
        monkeypatch.setattr(
            pipeline, "download_imagery_for_catalog", lambda **_k: SimpleNamespace(failed=0)
        )
        listed = frozenset({UNCOVERED, "ftw-33TXN0102"})
        ctx.chip_ids = listed
        with mosaics({UNCOVERED_ITEM}):
            pipeline.stage_select_images(ctx)

        ctx.chip_ids = listed
        with mosaics({UNCOVERED_ITEM}):
            pipeline.run_pipeline(ctx, ["masks", "stac", "select_images", "download_images"])

        assert ctx.chip_ids == {"ftw-33TXN0102"}
        assert chips_ids(ctx) == ["ftw-33TXM0102", "ftw-33TXN0102"]
        assert not item_path(ctx, UNCOVERED).parent.exists()
        assert catalog_item_ids(ctx) == ["ftw-33TXN0102_2024"]

    def _stop_after_the_rows(
        self, ctx: pipeline.PipelineContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A drop stopped once the rows are gone, before the links and the folder."""

        def stopped(collection: dict, path: Path, items: list, result: object) -> None:
            chip_removal._drop_rows(collection, path.parent, items, result)
            raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(chip_removal, "_update_collection", stopped)
            with mosaics({UNCOVERED_ITEM}), pytest.raises(KeyboardInterrupt):
                pipeline.stage_select_images(ctx)
        assert UNCOVERED not in chips_ids(ctx)
        assert item_path(ctx, UNCOVERED).is_file()

    @pytest.mark.parametrize(
        "stages",
        [
            ["select_images", "download_images"],
            ["masks", "stac", "select_images", "download_images"],
        ],
    )
    def test_a_chip_ids_rerun_finishes_a_stopped_drop(
        self, ctx: pipeline.PipelineContext, monkeypatch: pytest.MonkeyPatch, stages: list[str]
    ) -> None:
        monkeypatch.setattr(
            pipeline, "download_imagery_for_catalog", lambda **_k: SimpleNamespace(failed=0)
        )
        listed = frozenset({UNCOVERED, "ftw-33TXN0102"})
        ctx.chip_ids = listed
        self._stop_after_the_rows(ctx, monkeypatch)

        ctx.chip_ids = listed
        with mosaics({UNCOVERED_ITEM}):
            pipeline.run_pipeline(ctx, stages)

        assert not item_path(ctx, UNCOVERED).parent.exists()
        assert UNCOVERED_ITEM not in items_ids(ctx)
        assert UNCOVERED_ITEM not in catalog_item_ids(ctx)
        assert ctx.chip_ids == {"ftw-33TXN0102"}

    def test_a_chip_ids_rerun_of_only_the_stopped_chip_finishes_it(
        self, ctx: pipeline.PipelineContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctx.chip_ids = frozenset({UNCOVERED})
        self._stop_after_the_rows(ctx, monkeypatch)

        ctx.chip_ids = frozenset({UNCOVERED})
        pipeline.stage_masks(ctx)

        assert not item_path(ctx, UNCOVERED).parent.exists()
        assert ctx.chip_ids == frozenset()

    def test_a_chip_below_min_coverage_is_skipped_not_removed(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        """Only a chip the chips file doesn't have at all can be a stopped drop."""
        ctx.config.stages.chips.min_coverage = 20.0001  # every chip has 20%
        ctx.chip_ids = frozenset({UNCOVERED, "ftw-33TXN0102"})

        with pytest.raises(pipeline.StageInputError, match="does not hold"):
            pipeline.stage_masks(ctx)

        assert len(chips_ids(ctx)) == 3
        assert item_path(ctx, UNCOVERED).is_file()

    def test_a_missing_chip_with_imagery_is_not_removed(
        self, ctx: pipeline.PipelineContext
    ) -> None:
        with mosaics(set()):
            pipeline.stage_select_images(ctx)
        with duckdb.connect() as con:
            ensure_spatial_loaded(con)
            write_chips(
                ctx.chips_path,
                con,
                f"SELECT * FROM read_parquet('{ctx.chips_path}') WHERE id != '{UNCOVERED}'",
            )
        ctx.chip_ids = frozenset({UNCOVERED, "ftw-33TXN0102"})

        pipeline.stage_masks(ctx)

        assert item_path(ctx, UNCOVERED).is_file()
        assert ctx.chip_ids == {"ftw-33TXN0102"}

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


class TestRealMosaicSelection:
    def test_a_chip_no_tile_covers_is_dropped(self, ctx: pipeline.PipelineContext) -> None:
        """select_mosaics_for_chip itself marks the chip uncovered."""
        selection = "ftw_dataset_tools.api.imagery.mosaic_selection"
        with (
            patch(f"{selection}.year_available", return_value=True),
            patch(f"{selection}.containing_tiles", return_value=[]),
            patch(f"{selection}.covering_tile_sets", return_value=[]),
        ):
            pipeline.stage_select_images(ctx)

        assert chips_ids(ctx) == []
        assert [d["reason"] for d in ctx.selection_result.dropped] == [NO_TILE] * 3


class TestBothModes:
    def _select(
        self,
        ctx: pipeline.PipelineContext,
        uncovered: set[str],
        scene_hits: set[str],
        scenes_ok: SceneSelectionResult,
        scenes_missing: SceneSelectionResult,
    ) -> MultiModeSelectionResult:
        def scenes(chip_id: str, **_kwargs: object) -> SceneSelectionResult:
            return scenes_ok if chip_id in scene_hits else scenes_missing

        with (
            mosaics(uncovered),
            patch.object(selection_workflow, "select_scenes_for_chip", side_effect=scenes),
            patch.object(selection_workflow, "ensure_crop_calendar_exists"),
            patch.object(selection_workflow, "_build_scene_index", return_value=None),
        ):
            return selection_workflow.select_imagery_modes_for_catalog(
                ctx.output_dir, ("scenes", "mosaics"), year=2024, workers=1
            )

    def test_a_chip_with_scenes_but_no_mosaics_is_kept(
        self,
        ctx: pipeline.PipelineContext,
        mock_selection_result: SceneSelectionResult,
        mock_selection_result_planting_only: SceneSelectionResult,
    ) -> None:
        other = "ftw-33TXN0102_2024"
        result = self._select(
            ctx, {other}, {other}, mock_selection_result, mock_selection_result_planting_only
        )
        assert len(chips_ids(ctx)) == 3
        assert result.dropped == []

    def test_a_scene_miss_keeps_a_chip_no_mosaic_covers(
        self,
        ctx: pipeline.PipelineContext,
        mock_selection_result: SceneSelectionResult,
        mock_selection_result_planting_only: SceneSelectionResult,
    ) -> None:
        """No scene can mean unreadable candidates or this run's cloud limits."""
        result = self._select(
            ctx, {UNCOVERED_ITEM}, set(), mock_selection_result, mock_selection_result_planting_only
        )
        assert UNCOVERED in chips_ids(ctx)
        assert result.dropped == []


class TestWhichChipsAreDropped:
    def _result(self, *details: tuple[str, str], mode: str = "mosaics") -> MultiModeSelectionResult:
        skipped = [
            {"chip": chip, "code": code, "reason": "r", "uncovered": True} for chip, code in details
        ]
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

    def test_no_imagery_with_tiles_keeps_the_chip(self, ctx: pipeline.PipelineContext) -> None:
        """Too much nodata for this run's nodata_max: the tiles are there."""
        path = item_path(ctx, UNCOVERED)
        item = pystac.Item.from_file(str(path))
        detail = {"chip": UNCOVERED_ITEM, "code": SkipCode.NO_IMAGERY, "reason": "nodata"}
        mode = SelectionWorkflowResult(skipped=1, skipped_details=[detail])
        result = MultiModeSelectionResult(by_mode={"mosaics": mode})
        assert drop_chips_without_imagery(ctx.output_dir, result, [(item, path)]) == []
        assert path.is_file()
