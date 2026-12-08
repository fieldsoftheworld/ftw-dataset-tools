"""Tests for the select-images CLI command."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pystac
from click.testing import CliRunner

from ftw_dataset_tools.cli import cli

if TYPE_CHECKING:
    from pathlib import Path


def _write_minimal_collection(path: Path) -> None:
    """Write a minimal valid STAC Collection JSON to `path`."""
    collection = {
        "type": "Collection",
        "id": "test-dataset",
        "stac_version": "1.0.0",
        "description": "Test dataset",
        "license": "proprietary",
        "extent": {
            "spatial": {"bbox": [[-180.0, -90.0, 180.0, 90.0]]},
            "temporal": {"interval": [["2024-01-01T00:00:00Z", "2024-12-31T00:00:00Z"]]},
        },
        "links": [],
    }
    path.write_text(json.dumps(collection))


def _write_chip_item(item_dir: Path, item_id: str) -> Path:
    """Save a minimal parent chip STAC item under `item_dir`, return its path."""
    item_dir.mkdir(parents=True)
    item = pystac.Item(
        id=item_id,
        geometry={
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        bbox=(0.0, 0.0, 1.0, 1.0),
        datetime=datetime(2024, 1, 1, tzinfo=UTC),
        properties={},
    )
    item_path = item_dir / f"{item_id}.json"
    item.set_self_href(str(item_path))
    item.save_object(dest_href=str(item_path))
    return item_path


class TestSelectImagesSingleChipMode:
    """Tests for single-chip-mode collection directory discovery.

    The item now lives at <dataset>/chips/<square>/<item_id>/<item_id>.json
    (two levels deeper than the old flat layout), so the command has to walk
    up to the dataset root to find collection.json. `select_scenes_for_chip`
    (the function the command calls to actually select imagery) does not
    receive `catalog_dir` at all -- it only takes chip_id/bbox/year/etc -- so
    monkeypatching it can't observe what `catalog_dir` the command resolved.
    `--show-stats` is the command's own built-in mechanism for surfacing the
    resolved `catalog_dir` in observable output, and returns before any
    selection/network work, so it's used here instead.
    """

    def test_resolves_catalog_dir_to_dataset_root(self, tmp_path: Path) -> None:
        """Single-chip mode locates collection.json at the dataset root."""
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")

        item_dir = dataset_dir / "chips" / "33UXP" / "ftw-item1"
        item_path = _write_chip_item(item_dir, "ftw-item1")

        result = CliRunner().invoke(
            cli,
            ["select-images", str(item_path), "--year", "2024", "--show-stats"],
        )

        assert result.exit_code == 0, result.output
        assert f"Imagery Selection Statistics for {dataset_dir.resolve()}" in result.output

    def test_directory_without_collection_json_fails_clearly(self, tmp_path: Path) -> None:
        """Pointing at a directory with no collection.json is a clear error."""
        empty_dir = tmp_path / "not-a-dataset"
        empty_dir.mkdir()

        result = CliRunner().invoke(cli, ["select-images", str(empty_dir)])

        assert result.exit_code != 0
        assert "collection.json" in result.output


class TestClearSelections:
    def test_nothing_to_clear(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")
        _write_chip_item(dataset_dir / "chips" / "33UXP" / "ftw-item1", "ftw-item1")

        result = CliRunner().invoke(cli, ["select-images", str(dataset_dir), "--clear-selections"])

        assert result.exit_code == 0, result.output
        assert "No chips have imagery selections to clear." in result.output

    def test_clearing_refreshes_the_collection_extent(self, tmp_path: Path) -> None:
        """A cleared chip falls back to Jan 1 of its year, so the extent is the build year."""
        import geopandas as gpd
        from shapely.geometry import box

        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            dataset_dir / "ds_fields.parquet"
        )
        _write_minimal_collection(dataset_dir / "collection.json")
        collection = json.loads((dataset_dir / "collection.json").read_text())
        collection["extent"]["temporal"]["interval"] = [
            ["2024-01-01T00:00:00Z", "2025-03-01T23:59:59Z"]
        ]
        collection["assets"] = {"fields": {"href": "./ds_fields.parquet"}}
        collection["ftw:config"] = {"config": {"year": 2024}}
        (dataset_dir / "collection.json").write_text(json.dumps(collection))

        item_path = _write_chip_item(dataset_dir / "chips" / "33UXP" / "ftw-item1", "ftw-item1")
        item = pystac.Item.from_file(str(item_path))
        item.properties.update(
            {
                "ftw:calendar_year": 2024,
                "start_datetime": "2024-10-27T00:00:00Z",
                "end_datetime": "2025-03-01T23:59:59Z",
            }
        )
        for slot in ("planting", "harvest"):
            item.add_link(pystac.Link(rel=f"ftw:{slot}", target=f"./ftw-item1_{slot}_s2.json"))
        item.save_object(dest_href=str(item_path))

        result = CliRunner().invoke(
            cli, ["select-images", str(dataset_dir), "--clear-selections"], input="y\n"
        )

        assert result.exit_code == 0, result.output
        collection = json.loads((dataset_dir / "collection.json").read_text())
        assert collection["extent"]["temporal"]["interval"] == [
            ["2024-01-01T00:00:00Z", "2024-12-31T23:59:59Z"]
        ]


class TestSelectImagesDirectoryMode:
    """Tests for directory-mode chip discovery under the single-collection layout.

    Items no longer hang off ``collection.get_item_links()`` -- they live under
    per-square sub-catalogs at ``chips/<square>/<item>/<item>.json``. Directory
    mode must find them via `find_chip_items`, not the (now-empty) collection
    item links.
    """

    def test_finds_chips_under_square_subcatalogs(self, tmp_path: Path) -> None:
        """Directory mode discovers chips nested under chips/<square>/<item>/."""
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")

        _write_chip_item(dataset_dir / "chips" / "33UXP" / "ftw-item1", "ftw-item1")
        _write_chip_item(dataset_dir / "chips" / "34UFF" / "ftw-item2", "ftw-item2")

        result = CliRunner().invoke(
            cli,
            ["select-images", str(dataset_dir), "--year", "2024", "--show-stats"],
        )

        assert result.exit_code == 0, result.output
        assert "Total chips: 2" in result.output

    def test_writes_child_items_into_chip_directories(self, tmp_path: Path, monkeypatch) -> None:
        """A successful selection writes child STAC items under the chip's own directory."""
        from datetime import timedelta

        from ftw_dataset_tools.api.imagery import selection_workflow
        from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates
        from ftw_dataset_tools.api.imagery.scene_selection import (
            SceneSelectionResult,
            SelectedScene,
        )

        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")

        chip_dir = dataset_dir / "chips" / "33UXP" / "ftw-item1"
        _write_chip_item(chip_dir, "ftw-item1")

        scene_datetime = datetime(2024, 6, 1, tzinfo=UTC)

        def _fake_select_scenes_for_chip(**kwargs) -> SceneSelectionResult:
            chip_id = kwargs["chip_id"]
            year = kwargs["year"]
            scene_item = pystac.Item(
                id=f"{chip_id}_source_scene",
                geometry={
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
                },
                bbox=(0.0, 0.0, 1.0, 1.0),
                datetime=scene_datetime,
                properties={},
            )
            scene = SelectedScene(
                item=scene_item,
                season="planting",
                cloud_cover=1.0,
                datetime=scene_datetime,
                stac_url="https://example.com/scene",
            )
            harvest_scene = SelectedScene(
                item=scene_item,
                season="harvest",
                cloud_cover=1.5,
                datetime=scene_datetime + timedelta(days=90),
                stac_url="https://example.com/scene",
            )
            return SceneSelectionResult(
                chip_id=chip_id,
                bbox=(0.0, 0.0, 1.0, 1.0),
                year=year,
                crop_calendar=CropCalendarDates(planting_day=1, harvest_day=180),
                planting_scene=scene,
                harvest_scene=harvest_scene,
            )

        # The command shares the api's per-chip selection, so patch it there.
        monkeypatch.setattr(
            selection_workflow, "select_scenes_for_chip", _fake_select_scenes_for_chip
        )

        result = CliRunner().invoke(
            cli,
            ["select-images", str(dataset_dir), "--year", "2024"],
        )

        assert result.exit_code == 0, result.output
        assert (chip_dir / "ftw-item1_planting_s2.json").exists()
        assert (chip_dir / "ftw-item1_harvest_s2.json").exists()


class TestSelectImagesWorkers:
    """--workers is bounded the same way stages.select_images.workers is."""

    def _dataset(self, tmp_path: Path) -> Path:
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")
        _write_chip_item(dataset_dir / "chips" / "33UXP" / "ftw-item1", "ftw-item1")
        return dataset_dir

    def test_zero_workers_rejected(self, tmp_path: Path) -> None:
        """Zero used to be silently coerced to one thread here, and rejected in config."""
        result = CliRunner().invoke(
            cli, ["select-images", str(self._dataset(tmp_path)), "--workers", "0"]
        )

        assert result.exit_code == 2
        assert "--workers" in result.output

    def test_negative_workers_rejected(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli, ["select-images", str(self._dataset(tmp_path)), "--workers", "-4"]
        )

        assert result.exit_code == 2

    def test_workers_above_maximum_rejected(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS

        result = CliRunner().invoke(
            cli,
            ["select-images", str(self._dataset(tmp_path)), "--workers", str(MAX_WORKERS + 1)],
        )

        assert result.exit_code == 2

    def test_maximum_workers_accepted(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS

        result = CliRunner().invoke(
            cli,
            [
                "select-images",
                str(self._dataset(tmp_path)),
                "--workers",
                str(MAX_WORKERS),
                "--show-stats",
            ],
        )

        assert result.exit_code == 0, result.output


class TestSelectImagesCropCalendarWarmup:
    """The cache is filled before the pool starts, not from inside it."""

    def test_warms_cache_before_selecting(self, tmp_path: Path, monkeypatch, crop_calendar_warmup):
        from ftw_dataset_tools.api.imagery import selection_workflow
        from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates
        from ftw_dataset_tools.api.imagery.scene_selection import SceneSelectionResult

        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")
        _write_chip_item(dataset_dir / "chips" / "33UXP" / "ftw-item1", "ftw-item1")

        events: list[str] = []
        crop_calendar_warmup.side_effect = lambda *_a, **_k: events.append("warm")

        def _fake_select(*, chip_id: str, bbox, year: int, **_kwargs) -> SceneSelectionResult:
            events.append("chip")
            return SceneSelectionResult(
                chip_id=chip_id,
                bbox=bbox,
                year=year,
                crop_calendar=CropCalendarDates(planting_day=1, harvest_day=180),
                skipped_reason="No cloud-free scenes",
            )

        monkeypatch.setattr(selection_workflow, "select_scenes_for_chip", _fake_select)

        result = CliRunner().invoke(cli, ["select-images", str(dataset_dir), "--year", "2024"])

        assert result.exit_code == 0, result.output
        assert events == ["warm", "chip"]

    def test_no_warmup_when_nothing_to_process(self, tmp_path: Path, crop_calendar_warmup) -> None:
        """A catalog whose only chip is skipped up front never touches the network."""
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")

        chip_dir = dataset_dir / "chips" / "33UXP" / "ftw-nobbox"
        chip_dir.mkdir(parents=True)
        item = pystac.Item(
            id="ftw-nobbox",
            geometry=None,
            bbox=None,
            datetime=datetime(2024, 1, 1, tzinfo=UTC),
            properties={},
        )
        item.set_self_href(str(chip_dir / "ftw-nobbox.json"))
        item.save_object(dest_href=str(chip_dir / "ftw-nobbox.json"))

        result = CliRunner().invoke(cli, ["select-images", str(dataset_dir), "--year", "2024"])

        assert result.exit_code == 0, result.output
        assert "Other skipped: 1" in result.output
        crop_calendar_warmup.assert_not_called()


def _no_scenes(*, chip_id: str, bbox, year: int, **_kwargs):
    from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates
    from ftw_dataset_tools.api.imagery.scene_selection import SceneSelectionResult

    return SceneSelectionResult(
        chip_id=chip_id,
        bbox=bbox,
        year=year,
        crop_calendar=CropCalendarDates(planting_day=1, harvest_day=180),
        skipped_reason="No cloud-free scenes",
    )


class TestSelectImagesSharedWorkflow:
    """select-images runs through _select_mode."""

    def _dataset(self, tmp_path: Path, item_id: str = "ftw-item1_2023") -> tuple[Path, Path]:
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")
        item_path = _write_chip_item(dataset_dir / "chips" / "33UXP" / item_id, item_id)
        return dataset_dir, item_path

    def _record_years(self, monkeypatch) -> dict[str, int]:
        from ftw_dataset_tools.api.imagery import selection_workflow

        years: dict[str, int] = {}

        def fake_select(*, chip_id: str, year: int, **kwargs):
            years[chip_id] = year
            return _no_scenes(chip_id=chip_id, year=year, **kwargs)

        monkeypatch.setattr(selection_workflow, "select_scenes_for_chip", fake_select)
        return years

    def test_year_is_taken_from_chip_id(self, tmp_path: Path, monkeypatch) -> None:
        dataset_dir, _ = self._dataset(tmp_path)
        years = self._record_years(monkeypatch)

        result = CliRunner().invoke(cli, ["select-images", str(dataset_dir)])

        assert result.exit_code == 0, result.output
        assert years == {"ftw-item1_2023": 2023}
        assert "No cloud-free scenes: 1" in result.output

    def test_single_chip_mode_selects_that_chip(self, tmp_path: Path, monkeypatch) -> None:
        _, item_path = self._dataset(tmp_path)
        years = self._record_years(monkeypatch)

        result = CliRunner().invoke(cli, ["select-images", str(item_path), "--year", "2024"])

        assert result.exit_code == 0, result.output
        assert years == {"ftw-item1_2023": 2024}

    def test_on_missing_fail_exits_with_message(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api.imagery import selection_workflow

        dataset_dir, _ = self._dataset(tmp_path)
        monkeypatch.setattr(selection_workflow, "select_scenes_for_chip", _no_scenes)

        result = CliRunner().invoke(
            cli, ["select-images", str(dataset_dir), "--on-missing", "fail"]
        )

        assert result.exit_code == 1
        assert "No imagery for ftw-item1_2023" in result.output

    def test_writes_report(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api.imagery import selection_workflow

        dataset_dir, _ = self._dataset(tmp_path)
        monkeypatch.setattr(selection_workflow, "select_scenes_for_chip", _no_scenes)
        report_path = tmp_path / "report.json"

        result = CliRunner().invoke(
            cli, ["select-images", str(dataset_dir), "--output-report", str(report_path)]
        )

        assert result.exit_code == 0, result.output
        report = json.loads(report_path.read_text())
        assert report["successful"] == 0
        assert report["skipped"][0]["reason"] == "No cloud-free scenes"


class TestSearchBackendOption:
    """--search-backend reaches the selection loop; workers default follows it."""

    def _run(self, tmp_path: Path, monkeypatch, args: list[str]) -> tuple[dict, dict]:
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        _write_minimal_collection(dataset_dir / "collection.json")
        _write_chip_item(dataset_dir / "chips" / "33UXP" / "ftw-item1", "ftw-item1")

        select_kwargs: dict = {}
        parallel_kwargs: dict = {}

        def fake_run_chip_selection(job, **kwargs):
            select_kwargs.update(kwargs)
            from ftw_dataset_tools.api.imagery.crop_calendar import CropCalendarDates
            from ftw_dataset_tools.api.imagery.scene_selection import SceneSelectionResult

            return SceneSelectionResult(
                chip_id=job.item.id,
                bbox=tuple(job.item.bbox),
                year=job.year,
                crop_calendar=CropCalendarDates(150, 270),
                skipped_reason="test stub",
            )

        def fake_run_in_parallel(jobs, *, work, apply, workers):  # noqa: ARG001
            parallel_kwargs["workers"] = workers
            for job in jobs:
                work(job)

        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.selection_workflow.run_chip_selection",
            fake_run_chip_selection,
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.selection_workflow.run_in_parallel",
            fake_run_in_parallel,
        )

        result = CliRunner().invoke(
            cli, ["select-images", str(dataset_dir), "--year", "2024", *args]
        )
        assert result.exit_code == 0, result.output
        return select_kwargs, parallel_kwargs

    def test_defaults_to_parquet_and_16_workers(self, tmp_path: Path, monkeypatch) -> None:
        select_kwargs, parallel_kwargs = self._run(tmp_path, monkeypatch, [])
        assert select_kwargs["search_backend"] == "parquet"
        assert parallel_kwargs["workers"] == 16

    def test_earth_search_backend_defaults_to_4_workers(self, tmp_path: Path, monkeypatch) -> None:
        select_kwargs, parallel_kwargs = self._run(
            tmp_path, monkeypatch, ["--search-backend", "earth-search"]
        )
        assert select_kwargs["search_backend"] == "earth-search"
        assert parallel_kwargs["workers"] == 4

    def test_explicit_workers_beat_backend_default(self, tmp_path: Path, monkeypatch) -> None:
        _, parallel_kwargs = self._run(tmp_path, monkeypatch, ["--workers", "8"])
        assert parallel_kwargs["workers"] == 8


class TestSelectImagesDropsChipsWithoutImagery:
    def test_a_chip_no_mosaic_covers_is_dropped_and_reported(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        from tests.test_api.test_chip_removal import build_dataset, chips_ids, item_path
        from tests.test_api.test_imagery.test_drop_without_imagery import (
            UNCOVERED,
            UNCOVERED_ITEM,
            mosaics,
        )

        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        report = tmp_path / "report.json"
        with mosaics({UNCOVERED_ITEM}):
            result = CliRunner().invoke(
                cli,
                [
                    "select-images",
                    str(ctx.output_dir),
                    "--imagery-mode",
                    "mosaics",
                    "--year",
                    "2024",
                    "--output-report",
                    str(report),
                ],
            )

        assert result.exit_code == 0, result.output
        assert "Dropped chips without imagery: 1" in result.output
        assert "Total with mosaics: 2/2" in result.output
        assert UNCOVERED not in chips_ids(ctx)
        assert not item_path(ctx, UNCOVERED).parent.exists()
        saved = json.loads(report.read_text())
        assert [d["chip"] for d in saved["dropped"]] == [UNCOVERED_ITEM]
        assert saved["total_processed"] == 3
        assert "rerun the docs stage" in result.output

    def test_a_single_chip_is_never_dropped(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        from tests.test_api.test_chip_removal import build_dataset, chips_ids, item_path
        from tests.test_api.test_imagery.test_drop_without_imagery import (
            UNCOVERED,
            UNCOVERED_ITEM,
            mosaics,
        )

        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        path = item_path(ctx, UNCOVERED)
        with mosaics({UNCOVERED_ITEM}):
            result = CliRunner().invoke(
                cli, ["select-images", str(path), "--imagery-mode", "mosaics", "--year", "2024"]
            )

        assert result.exit_code == 0, result.output
        assert "Dropped" not in result.output
        assert path.is_file()
        assert UNCOVERED in chips_ids(ctx)
