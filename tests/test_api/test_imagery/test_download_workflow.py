"""Tests for download_workflow module."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pystac

from ftw_dataset_tools.api.imagery.download_workflow import (
    DownloadWorkflowResult,
    download_imagery_for_catalog,
    find_s2_child_items,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class TestFindS2ChildItems:
    """Tests for find_s2_child_items function."""

    def test_finds_planting_items(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that planting S2 child items are found."""
        items = find_s2_child_items(mock_catalog_with_s2_children)

        planting_ids = {item.id for item, _ in items if "_planting_s2" in item.id}
        assert len(planting_ids) == 2

    def test_finds_harvest_items(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that harvest S2 child items are found."""
        items = find_s2_child_items(mock_catalog_with_s2_children)

        harvest_ids = {item.id for item, _ in items if "_harvest_s2" in item.id}
        assert len(harvest_ids) == 2

    def test_skips_parent_items(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that parent items are not included."""
        items = find_s2_child_items(mock_catalog_with_s2_children)

        # All items should be child items
        for item, _ in items:
            assert item.id.endswith("_planting_s2") or item.id.endswith("_harvest_s2")

    def test_returns_empty_for_empty_dir(self, mock_catalog_empty: Path) -> None:
        """Test that empty list is returned for empty catalog."""
        items = find_s2_child_items(mock_catalog_empty)

        assert items == []

    def test_skips_hidden_dirs(self, tmp_path: Path) -> None:
        """Test that hidden directories are skipped."""
        from .conftest import create_mock_s2_assets, create_mock_stac_item

        # Create hidden square directory with S2 child item (skipped by iter_chip_dirs)
        hidden_dir = tmp_path / "chips" / ".hidden"
        hidden_dir.mkdir(parents=True)
        hidden_item = create_mock_stac_item(
            item_id="hidden_planting_s2",
            assets=create_mock_s2_assets(),
        )
        hidden_item.set_self_href(str(hidden_dir / "hidden_planting_s2.json"))
        hidden_item.save_object(dest_href=str(hidden_dir / "hidden_planting_s2.json"))

        # Create normal directory with S2 child item
        normal_dir = tmp_path / "chips" / "33UXP" / "chip_001"
        normal_dir.mkdir(parents=True)
        normal_item = create_mock_stac_item(
            item_id="chip_001_planting_s2",
            bbox=(10.0, 50.0, 10.01, 50.01),
            properties={"eo:cloud_cover": 1.5},
            assets=create_mock_s2_assets(),
        )
        normal_item.set_self_href(str(normal_dir / "chip_001_planting_s2.json"))
        normal_item.save_object(dest_href=str(normal_dir / "chip_001_planting_s2.json"))

        items = find_s2_child_items(tmp_path)

        assert len(items) == 1
        assert items[0][0].id == "chip_001_planting_s2"

    def test_skips_invalid_json(self, tmp_path: Path) -> None:
        """Test that invalid JSON files are skipped."""
        from .conftest import create_mock_s2_assets, create_mock_stac_item

        # Create directory with invalid JSON
        invalid_dir = tmp_path / "chips" / "33UXP" / "invalid"
        invalid_dir.mkdir(parents=True)
        invalid_json = invalid_dir / "invalid_planting_s2.json"
        invalid_json.write_text("{ invalid json }")

        # Create directory with valid item
        valid_dir = tmp_path / "chips" / "33UXP" / "chip_001"
        valid_dir.mkdir(parents=True)
        valid_item = create_mock_stac_item(
            item_id="chip_001_planting_s2",
            bbox=(10.0, 50.0, 10.01, 50.01),
            properties={"eo:cloud_cover": 1.5},
            assets=create_mock_s2_assets(),
        )
        valid_item.set_self_href(str(valid_dir / "chip_001_planting_s2.json"))
        valid_item.save_object(dest_href=str(valid_dir / "chip_001_planting_s2.json"))

        items = find_s2_child_items(tmp_path)

        assert len(items) == 1
        assert items[0][0].id == "chip_001_planting_s2"

    def test_returns_item_paths(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that correct paths are returned with items."""
        items = find_s2_child_items(mock_catalog_with_s2_children)

        for item, item_path in items:
            assert item_path.exists()
            assert item_path.name == f"{item.id}.json"


class TestDownloadImageryForCatalog:
    """Tests for download_imagery_for_catalog function."""

    def test_returns_empty_for_no_items(self, mock_catalog_empty: Path) -> None:
        """Test returns empty result when no S2 items found."""
        result = download_imagery_for_catalog(
            catalog_dir=mock_catalog_empty,
        )

        assert result.successful == 0
        assert result.skipped == 0
        assert result.failed == 0

    def test_uses_default_bands(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that default bands are used when not specified."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            # Check that default bands were passed to download function
            call_kwargs = mock_download.call_args_list[0][1]
            assert call_kwargs["bands"] == ["red", "green", "blue", "nir"]

    def test_chip_item_ids_download_only_those_chips(
        self, mock_catalog_with_s2_children: Path
    ) -> None:
        """--chip-ids: the other chips' scenes are neither fetched nor counted."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            result = download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
                chip_item_ids={"chip_002"},
                generate_thumbnails=False,
            )

        fetched = {call.kwargs["output_path"].name for call in mock_download.call_args_list}
        assert fetched == {"chip_002_planting_image_s2.tif", "chip_002_harvest_image_s2.tif"}
        assert result.skipped == 0

    def test_skips_items_without_bbox(self, tmp_path: Path) -> None:
        """Test that items without bbox are skipped."""
        import json

        # Create child item without bbox in JSON
        chip_dir = tmp_path / "chips" / "33UXP" / "chip_001"
        chip_dir.mkdir(parents=True)

        # Write a minimal STAC item JSON without bbox
        item_json = {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "chip_001_planting_s2",
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
            "properties": {"datetime": "2024-01-01T00:00:00Z", "eo:cloud_cover": 1.5},
            "links": [],
            "assets": {
                "red": {"href": "https://example.com/red.tif"},
                "green": {"href": "https://example.com/green.tif"},
                "blue": {"href": "https://example.com/blue.tif"},
                "nir": {"href": "https://example.com/nir.tif"},
            },
        }
        # Explicitly omit bbox from JSON
        item_path = chip_dir / "chip_001_planting_s2.json"
        item_path.write_text(json.dumps(item_json))

        result = download_imagery_for_catalog(
            catalog_dir=tmp_path,
        )

        assert result.skipped == 1
        assert result.skipped_details[0]["reason"] == "No bbox in item"

    def test_resume_skips_existing(self, tmp_path: Path) -> None:
        """Test that resume mode skips already downloaded items."""
        from .conftest import create_mock_s2_assets, create_mock_stac_item

        # Create child item with local image asset
        chip_dir = tmp_path / "chips" / "33UXP" / "chip_001"
        chip_dir.mkdir(parents=True)

        item = create_mock_stac_item(
            item_id="chip_001_planting_s2",
            bbox=(10.0, 50.0, 10.01, 50.01),
            properties={"eo:cloud_cover": 1.5},
            assets=create_mock_s2_assets(),
        )

        # Add local image asset
        item.assets["image"] = pystac.Asset(
            href="./chip_001_planting_image_s2.tif",
            media_type="image/tiff",
        )

        item.set_self_href(str(chip_dir / "chip_001_planting_s2.json"))
        item.save_object(dest_href=str(chip_dir / "chip_001_planting_s2.json"))

        # Create the local file
        local_file = chip_dir / "chip_001_planting_image_s2.tif"
        local_file.write_bytes(b"fake image data")

        result = download_imagery_for_catalog(
            catalog_dir=tmp_path,
            resume=True,
        )

        assert result.skipped == 1
        assert "Already downloaded" in result.skipped_details[0]["reason"]

    def test_resume_downloads_missing(self, tmp_path: Path) -> None:
        """Test that resume mode downloads when local file doesn't exist."""
        from .conftest import create_mock_s2_assets, create_mock_stac_item

        # Create child item with image asset but no local file
        chip_dir = tmp_path / "chips" / "33UXP" / "chip_001"
        chip_dir.mkdir(parents=True)

        item = create_mock_stac_item(
            item_id="chip_001_planting_s2",
            bbox=(10.0, 50.0, 10.01, 50.01),
            properties={"eo:cloud_cover": 1.5},
            assets=create_mock_s2_assets(),
        )

        # Add image asset but don't create the file
        item.assets["image"] = pystac.Asset(
            href="./chip_001_planting_image_s2.tif",
            media_type="image/tiff",
        )

        item.set_self_href(str(chip_dir / "chip_001_planting_s2.json"))
        item.save_object(dest_href=str(chip_dir / "chip_001_planting_s2.json"))

        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            result = download_imagery_for_catalog(
                catalog_dir=tmp_path,
                resume=True,
            )

            assert result.successful == 1
            assert mock_download.called

    def test_determines_season_planting(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that planting season is determined from item ID."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"
            ) as mock_process,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            # Check that some calls have "planting" season
            planting_calls = [
                call for call in mock_process.call_args_list if call[1].get("season") == "planting"
            ]
            assert len(planting_calls) == 2

    def test_determines_season_harvest(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that harvest season is determined from item ID."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"
            ) as mock_process,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            # Check that some calls have "harvest" season
            harvest_calls = [
                call for call in mock_process.call_args_list if call[1].get("season") == "harvest"
            ]
            assert len(harvest_calls) == 2

    def test_successful_download(self, mock_catalog_with_s2_children: Path) -> None:
        """Test successful download processing."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"
            ) as mock_process,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            result = download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            assert result.successful == 4  # 2 chips x 2 seasons
            assert result.failed == 0
            assert mock_process.call_count == 4

    def test_failed_download(self, mock_catalog_with_s2_children: Path) -> None:
        """Test handling of failed downloads."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=False, error="Download failed")
            mock_has_rgb.return_value = True

            result = download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            assert result.successful == 0
            assert result.failed == 4
            assert "Download failed" in result.failed_details[0]["error"]

    def test_handles_exceptions(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that exceptions are caught and recorded."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.side_effect = RuntimeError("Network error")
            mock_has_rgb.return_value = True

            result = download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            assert result.failed == 4
            assert "Network error" in result.failed_details[0]["error"]

    def test_progress_bar_integration(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that the tqdm progress bar is created, updated and closed."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
            patch("ftw_dataset_tools.api.imagery.download_workflow.tqdm") as mock_tqdm,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True
            mock_progress = MagicMock()
            mock_tqdm.return_value = mock_progress

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
            )

            # Progress bar should be created
            assert mock_tqdm.called
            # Progress bar should be updated
            assert mock_progress.update.call_count == 4
            # Progress bar should be closed
            assert mock_progress.close.called

    def test_thumbnail_generation(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that thumbnail generation flag is passed through."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"
            ) as mock_process,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
                generate_thumbnails=True,
            )

            # Check that generate_thumbnails was passed to process function
            call_kwargs = mock_process.call_args_list[0][1]
            assert call_kwargs["generate_thumbnails"] is True

    def test_no_thumbnails_without_rgb(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that thumbnails are not generated without RGB bands."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"
            ) as mock_process,
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = False  # No RGB bands

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
                generate_thumbnails=True,  # Requested but can't do
            )

            # Check that generate_thumbnails is False when no RGB bands
            call_kwargs = mock_process.call_args_list[0][1]
            assert call_kwargs["generate_thumbnails"] is False

    def test_custom_bands(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that custom bands are passed through."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            custom_bands = ["red", "nir", "swir16"]

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
                bands=custom_bands,
            )

            call_kwargs = mock_download.call_args_list[0][1]
            assert call_kwargs["bands"] == custom_bands

    def test_custom_resolution(self, mock_catalog_with_s2_children: Path) -> None:
        """Test that custom resolution is passed through."""
        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
            patch("ftw_dataset_tools.api.imagery.download_workflow.has_rgb_bands") as mock_has_rgb,
        ):
            mock_download.return_value = MagicMock(success=True)
            mock_has_rgb.return_value = True

            download_imagery_for_catalog(
                catalog_dir=mock_catalog_with_s2_children,
                resolution=20.0,
            )

            call_kwargs = mock_download.call_args_list[0][1]
            assert call_kwargs["resolution"] == 20.0


class TestDownloadWorkflowResult:
    """Tests for DownloadWorkflowResult dataclass."""

    def test_default_values(self) -> None:
        """Test that default values are initialized correctly."""
        result = DownloadWorkflowResult()

        assert result.successful == 0
        assert result.skipped == 0
        assert result.failed == 0
        assert result.skipped_details == []
        assert result.failed_details == []

    def test_mutable_defaults_are_independent(self) -> None:
        """Test that list defaults are independent between instances."""
        result1 = DownloadWorkflowResult()
        result2 = DownloadWorkflowResult()

        result1.failed_details.append({"item": "test"})

        assert len(result1.failed_details) == 1
        assert len(result2.failed_details) == 0


class TestUnreadableItemsAreReported:
    """An S2 item whose JSON cannot be read is reported, not silently dropped."""

    @staticmethod
    def _catalog_with_one_broken_item(tmp_path: Path) -> Path:
        from .conftest import create_mock_s2_assets, create_mock_stac_item

        broken_dir = tmp_path / "chips" / "33UXP" / "broken"
        broken_dir.mkdir(parents=True)
        (broken_dir / "broken_planting_s2.json").write_text("{ invalid json }")

        valid_dir = tmp_path / "chips" / "33UXP" / "chip_001"
        valid_dir.mkdir(parents=True)
        valid_item = create_mock_stac_item(
            item_id="chip_001_planting_s2",
            bbox=(10.0, 50.0, 10.01, 50.01),
            properties={"eo:cloud_cover": 1.5},
            assets=create_mock_s2_assets(),
        )
        valid_path = valid_dir / "chip_001_planting_s2.json"
        valid_item.set_self_href(str(valid_path))
        valid_item.save_object(dest_href=str(valid_path))
        return tmp_path

    def test_find_s2_child_items_collects_the_unreadable_file(self, tmp_path: Path) -> None:
        catalog_dir = self._catalog_with_one_broken_item(tmp_path)
        unreadable: list[dict] = []

        items = find_s2_child_items(catalog_dir, unreadable=unreadable)

        assert [item.id for item, _ in items] == ["chip_001_planting_s2"]
        assert [detail["item"] for detail in unreadable] == ["broken_planting_s2"]
        assert "Unreadable item" in unreadable[0]["error"]

    def test_find_s2_child_items_still_skips_silently_without_a_collector(
        self, tmp_path: Path
    ) -> None:
        """The collector is opt-in, so existing callers are unaffected."""
        catalog_dir = self._catalog_with_one_broken_item(tmp_path)

        assert len(find_s2_child_items(catalog_dir)) == 1

    def test_workflow_counts_the_unreadable_item_as_failed(self, tmp_path: Path) -> None:
        catalog_dir = self._catalog_with_one_broken_item(tmp_path)

        with (
            patch(
                "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene"
            ) as mock_download,
            patch("ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene"),
        ):
            mock_download.return_value = MagicMock(success=True)

            result = download_imagery_for_catalog(
                catalog_dir=catalog_dir,
            )

        assert result.successful == 1
        assert result.failed == 1
        assert result.failed_details[0]["item"] == "broken_planting_s2"

    def test_a_catalog_of_only_unreadable_items_still_reports_them(self, tmp_path: Path) -> None:
        """The early return for "no items" must not discard the failures."""
        broken_dir = tmp_path / "chips" / "33UXP" / "broken"
        broken_dir.mkdir(parents=True)
        (broken_dir / "broken_planting_s2.json").write_text("{ invalid json }")

        result = download_imagery_for_catalog(catalog_dir=tmp_path)

        assert result.successful == 0
        assert result.failed == 1
        assert result.failed_details[0]["item"] == "broken_planting_s2"


def _write_s2_catalog(tmp_path: Path, chip_ids: list[str]) -> Path:
    """Write a catalog holding planting and harvest S2 child items per chip."""
    from .conftest import create_mock_s2_assets, create_mock_stac_item

    for chip_id in chip_ids:
        chip_dir = tmp_path / "chips" / "33UXP" / chip_id
        chip_dir.mkdir(parents=True)
        for season in ("planting", "harvest"):
            child_id = f"{chip_id}_{season}_s2"
            item = create_mock_stac_item(
                item_id=child_id,
                bbox=(10.0, 50.0, 10.01, 50.01),
                properties={"eo:cloud_cover": 1.5},
                assets=create_mock_s2_assets(),
            )
            item.set_self_href(str(chip_dir / f"{child_id}.json"))
            item.save_object(dest_href=str(chip_dir / f"{child_id}.json"))

    return tmp_path


class TestParallelDownload:
    """Scenes download concurrently; STAC writes stay on the main thread."""

    def test_all_items_download_concurrently(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        catalog = _write_s2_catalog(tmp_path, [f"chip_{n:03d}" for n in range(4)])
        lock = threading.Lock()
        state = {"active": 0, "max_active": 0}

        def fake_download(**_kwargs: object) -> MagicMock:
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)
            with lock:
                state["active"] -= 1
            return MagicMock(success=True, error=None)

        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            fake_download,
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene",
            lambda **_kwargs: None,
        )

        result = download_imagery_for_catalog(catalog_dir=catalog, workers=4)

        assert result.successful == 8
        assert result.failed == 0
        assert state["max_active"] > 1

    def test_item_updates_run_on_the_main_thread(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Two child items share a parent file, so the STAC write cannot race."""
        catalog = _write_s2_catalog(tmp_path, [f"chip_{n:03d}" for n in range(3)])
        threads: list[str] = []

        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            lambda **_kwargs: MagicMock(success=True, error=None),
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene",
            lambda **_kwargs: threads.append(threading.current_thread().name),
        )

        result = download_imagery_for_catalog(catalog_dir=catalog, workers=4)

        assert result.successful == 6
        assert set(threads) == {threading.main_thread().name}

    def test_failures_are_recorded_per_item(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        catalog = _write_s2_catalog(tmp_path, ["chip_000", "chip_001"])

        def fake_download(*, scene: object, **_kwargs: object) -> MagicMock:
            time.sleep(0.02)
            if scene.item.id == "chip_001_harvest_s2":  # type: ignore[attr-defined]
                raise RuntimeError("boom")
            return MagicMock(success=True, error=None)

        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            fake_download,
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene",
            lambda **_kwargs: None,
        )

        result = download_imagery_for_catalog(catalog_dir=catalog, workers=4)

        assert result.successful == 3
        assert result.failed_details == [{"item": "chip_001_harvest_s2", "error": "boom"}]

    def test_progress_bar_counts_every_item(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        catalog = _write_s2_catalog(tmp_path, ["chip_000", "chip_001"])
        bar = MagicMock()
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.tqdm", lambda **_kwargs: bar
        )

        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            lambda **_kwargs: MagicMock(success=True, error=None),
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene",
            lambda **_kwargs: None,
        )

        download_imagery_for_catalog(catalog_dir=catalog, workers=4)

        assert bar.update.call_count == 4
        bar.close.assert_called_once()


class TestKeepRemoteRefsAndLogs:
    """Options the standalone download-images command relies on."""

    def test_keep_remote_refs_adds_clipped_asset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        catalog = _write_s2_catalog(tmp_path, ["chip_000"])
        process = MagicMock()
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            lambda **_kwargs: MagicMock(success=True, error=None),
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene", process
        )

        result = download_imagery_for_catalog(catalog_dir=catalog, keep_remote_refs=True)

        assert result.successful == 2
        process.assert_not_called()
        item_path = catalog / "chips" / "33UXP" / "chip_000" / "chip_000_planting_s2.json"
        item = pystac.Item.from_file(str(item_path))
        assert item.assets["clipped"].href.endswith("chip_000_planting_image_s2.tif")
        assert "red" in item.assets

    def test_keep_remote_refs_write_failure_is_recorded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        catalog = _write_s2_catalog(tmp_path, ["chip_000"])
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            lambda **_kwargs: MagicMock(success=True, error=None),
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.write_item",
            MagicMock(side_effect=OSError("disk full")),
        )

        result = download_imagery_for_catalog(catalog_dir=catalog, keep_remote_refs=True)

        assert result.successful == 0
        assert result.failed == 2
        assert {d["error"] for d in result.failed_details} == {"disk full"}

    def test_each_scenes_log_lines_are_replayed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from ftw_dataset_tools.api.logging_config import get_logger

        caplog.set_level("DEBUG", logger="ftw_dataset_tools")
        catalog = _write_s2_catalog(tmp_path, ["chip_000"])
        scene_logger = get_logger("ftw_dataset_tools.api.imagery.image_download")

        def fake_download(*, scene: object, **_kwargs: object) -> MagicMock:
            scene_logger.debug(f"Grid: {scene.item.id}")  # type: ignore[attr-defined]
            return MagicMock(success=True, error=None)

        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            fake_download,
        )
        monkeypatch.setattr(
            "ftw_dataset_tools.api.imagery.download_workflow.process_downloaded_scene",
            lambda **_kwargs: None,
        )

        download_imagery_for_catalog(catalog_dir=catalog)

        grid_lines = [msg for msg in caplog.messages if msg.startswith("Grid:")]
        assert sorted(grid_lines) == ["Grid: chip_000_harvest_s2", "Grid: chip_000_planting_s2"]


class TestResumeRecordsQuarterNodata:
    """A resumed download fills chip items' ftw:qN_nodata_pct from the children on disk."""

    @staticmethod
    def _downloaded_mosaic_chip(tmp_path: Path) -> Path:
        from .test_stac_child_items import _mosaic_chip, _strip_quarter_nodata

        path = _mosaic_chip(tmp_path)
        for quarter in ("q1", "q2", "q3", "q4"):
            child_path = path.parent / f"chip_001_{quarter}_s2.json"
            child = pystac.Item.from_file(str(child_path))
            child.assets = {"image": pystac.Asset(href=f"./chip_001_{quarter}_image_s2.tif")}
            child.save_object(dest_href=str(child_path))
            (path.parent / f"chip_001_{quarter}_image_s2.tif").write_bytes(b"fake image data")
        _strip_quarter_nodata(path)
        return path

    def test_fills_chip_items_without_downloading(self, tmp_path: Path) -> None:
        path = self._downloaded_mosaic_chip(tmp_path)

        with patch(
            "ftw_dataset_tools.api.imagery.download_workflow.download_and_clip_scene",
            side_effect=AssertionError("must not download"),
        ) as download:
            result = download_imagery_for_catalog(catalog_dir=tmp_path, resume=True)

        download.assert_not_called()
        assert (result.skipped, result.failed, result.nodata_recorded) == (4, 0, 1)
        props = pystac.Item.from_file(str(path)).properties
        assert props.get("ftw:q1_nodata_pct") == 0.0
        assert props.get("ftw:q2_nodata_pct") == 2.29
        assert props.get("ftw:q4_nodata_pct") == 100.0

    def test_a_second_resume_rewrites_nothing(self, tmp_path: Path) -> None:
        self._downloaded_mosaic_chip(tmp_path)
        download_imagery_for_catalog(catalog_dir=tmp_path, resume=True)

        assert download_imagery_for_catalog(catalog_dir=tmp_path, resume=True).nodata_recorded == 0
