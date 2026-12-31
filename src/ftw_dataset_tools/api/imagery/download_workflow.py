"""Image download orchestration for STAC catalogs.

This module provides workflow functions for downloading imagery for all child
items in a catalog. It is used by both the standalone `download-images` command
and the `create-dataset` pipeline to ensure identical behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pystac
from shapely.geometry import shape
from tqdm import tqdm

from ftw_dataset_tools.api.imagery.background_previews import (
    is_background_collection,
    restretch_background_previews,
)
from ftw_dataset_tools.api.imagery.catalog_ops import iter_chip_dirs
from ftw_dataset_tools.api.imagery.image_download import (
    download_and_clip_scene,
    on_reference_grid,
    process_downloaded_scene,
)
from ftw_dataset_tools.api.imagery.overlay_refresh import redraw_catalog_previews
from ftw_dataset_tools.api.imagery.parallel import (
    DEFAULT_WORKERS,
    ParallelOutcome,
    run_in_parallel,
)
from ftw_dataset_tools.api.imagery.scene_selection import SelectedScene
from ftw_dataset_tools.api.imagery.slots import image_filename, parse_child_id
from ftw_dataset_tools.api.imagery.stac_child_items import record_quarter_nodata
from ftw_dataset_tools.api.imagery.thumbnails import has_rgb_bands
from ftw_dataset_tools.api.logging_config import capture_logs, get_logger, replay
from ftw_dataset_tools.api.stac_items import write_item

if TYPE_CHECKING:
    import logging
    from collections.abc import Collection, Iterable
    from pathlib import Path

    from ftw_dataset_tools.api.imagery.image_download import DownloadResult

__all__ = [
    "DownloadTask",
    "DownloadWorkflowResult",
    "build_download_task",
    "download_imagery_for_catalog",
    "download_task_scene",
    "find_s2_child_items",
    "skip_download_reason",
]

DEFAULT_BANDS = ("red", "green", "blue", "nir")

logger = get_logger(__name__)


@dataclass
class DownloadWorkflowResult:
    """Result of running image download across a catalog."""

    successful: int = 0
    skipped: int = 0
    failed: int = 0
    skipped_details: list[dict] = field(default_factory=list)
    failed_details: list[dict] = field(default_factory=list)
    #: Chip overlays redrawn because their mask is newer (see overlay_refresh).
    previews_redrawn: int = 0
    #: Stale chip overlays that could not be drawn; logged, not counted as failures.
    previews_redraw_failed: int = 0
    #: Chip items given their quarters' ``ftw:qN_nodata_pct`` from the children on disk.
    nodata_recorded: int = 0


def find_s2_child_items(
    catalog_dir: Path,
    unreadable: list[dict] | None = None,
    slots: Iterable[str] | None = None,
) -> list[tuple[pystac.Item, Path]]:
    """Find all S2 child items (one per imagery slot) in a catalog directory.

    Searches subdirectories for STAC item JSON files named ``{chip}_{slot}_s2``.

    Args:
        catalog_dir: Path to the collection directory (holding collection.json),
                     whose ``chips/<square>/<item_id>/`` subdirectories hold STAC
                     item files
        unreadable: Optional list that collects ``{"item": ..., "error": ...}``
                    entries for item files that could not be parsed. An item that
                    cannot be read is otherwise invisible: it is not downloaded and
                    is counted nowhere, so pass this in to report it.
        slots: Only these imagery slots; None finds every slot. Filtered by file
               name, so an excluded slot's file is never read (or reported).

    Returns:
        List of (pystac.Item, item_path) tuples for each S2 child item found.
        Returns empty list if no items found.
    """
    child_items = []
    wanted = None if slots is None else set(slots)

    for subdir in iter_chip_dirs(catalog_dir):
        for json_file in subdir.glob("*_s2.json"):
            parsed = parse_child_id(json_file.stem)
            if wanted is not None and (parsed is None or parsed[1] not in wanted):
                continue
            try:
                item = pystac.Item.from_file(str(json_file))
            except Exception as e:
                if unreadable is not None:
                    unreadable.append({"item": json_file.stem, "error": f"Unreadable item: {e}"})
                continue
            if parse_child_id(item.id) is not None:
                child_items.append((item, json_file))

    return child_items


def download_imagery_for_catalog(
    catalog_dir: Path,
    bands: list[str] | None = None,
    resolution: float = 10.0,
    generate_thumbnails: bool = True,
    resume: bool = True,
    workers: int = DEFAULT_WORKERS,
    keep_remote_refs: bool = False,
    slots: Iterable[str] | None = None,
    chip_item_ids: Collection[str] | None = None,
) -> DownloadWorkflowResult:
    """Download imagery for all S2 child items in a catalog.

    This is the core orchestration function used by the `download-images` and
    `create-dataset` commands and the `ftwd run` pipeline.

    Scenes are fetched on a thread pool; the STAC writes that follow each download
    stay on the calling thread, since the two child items of one chip update the
    same parent item file.

    Args:
        catalog_dir: Path to the chips collection directory
        bands: List of bands to download. Default: ["red", "green", "blue", "nir"]
        resolution: Target resolution in meters
        generate_thumbnails: Whether to generate WebP preview thumbnails. Also
            redraws, from the images already on disk, each chip overlay that is
            older than the chip's mask, which a resumed run would otherwise keep.
        resume: Skip items that already have local imagery. Defaults to True: a
            completed download replaces the child's band assets with the local
            `image`, so re-attempting one leaves no band hrefs to fetch and fails.
            Pass False to force a re-download, which is what a changed `bands` or
            `resolution` needs - and which needs the remote band refs back first.
        workers: Number of scenes to download concurrently
        keep_remote_refs: Keep the remote band assets and add the local file as a
            `clipped` asset, instead of replacing them with a local `image`
        slots: Only download these imagery slots (e.g. ``MOSAIC_SLOTS``); None
            downloads every selected slot
        chip_item_ids: Only the imagery of these chip items (``ftwd run --chip-ids``);
            None downloads every chip's

    Returns:
        DownloadWorkflowResult with success/skipped/failed counts and details
    """
    band_list = list(bands) if bands is not None else list(DEFAULT_BANDS)
    result = DownloadWorkflowResult()
    can_generate_thumbnail = generate_thumbnails and has_rgb_bands(band_list)

    # Find all child S2 items; items whose JSON cannot be read are reported as
    # failures rather than silently dropped from the run.
    unreadable: list[dict] = []
    child_items = find_s2_child_items(catalog_dir, unreadable=unreadable, slots=slots)
    if chip_item_ids is not None:
        child_items = [pair for pair in child_items if _parent_id(pair[0]) in chip_item_ids]
    result.failed += len(unreadable)
    result.failed_details.extend(unreadable)

    if not child_items:
        return result

    progress_bar = tqdm(
        total=len(child_items), desc="Downloading imagery", unit="scene", leave=False
    )

    def advance() -> None:
        progress_bar.update(1)

    try:
        tasks: list[DownloadTask] = []
        for item, item_path in child_items:
            skip_reason = skip_download_reason(item, item_path, resume=resume)
            if skip_reason == OFF_GRID:
                # Its pixels don't line up with the chip's masks: not a finished chip.
                result.failed += 1
                result.failed_details.append({"item": item.id, "error": skip_reason})
                advance()
                continue
            if skip_reason is not None:
                result.skipped += 1
                result.skipped_details.append({"item": item.id, "reason": skip_reason})
                advance()
                continue
            tasks.append(build_download_task(item, item_path))

        def work(task: DownloadTask) -> DownloadResult:
            return download_task_scene(task, bands=band_list, resolution=resolution)

        def apply(outcome: ParallelOutcome[DownloadTask, DownloadResult]) -> None:
            _record_download(
                outcome,
                result=result,
                band_list=band_list,
                generate_thumbnails=can_generate_thumbnail,
                keep_remote_refs=keep_remote_refs,
            )
            advance()

        run_in_parallel(tasks, work=work, apply=apply, workers=workers)

    finally:
        progress_bar.close()

    # Chips selected before the chip item carried each quarter's nodata get it here,
    # from the children already read: a resumed run fills them in without a download.
    result.nodata_recorded = record_quarter_nodata(child_items)
    if result.nodata_recorded:
        logger.info(f"Recorded quarterly nodata on {result.nodata_recorded} chip item(s)")

    if generate_thumbnails:
        # A skipped (already downloaded) chip keeps its overlay, though its mask
        # may have been rebuilt since.
        redraw = redraw_catalog_previews(catalog_dir, workers=workers)
        result.previews_redrawn = redraw.redrawn
        result.previews_redraw_failed = redraw.failed
        if is_background_collection(catalog_dir):
            _restretch(catalog_dir, workers, chip_item_ids)
    return result


def _restretch(catalog_dir: Path, workers: int, chip_item_ids: Collection[str] | None) -> None:
    """A background collection's previews at one fixed stretch, after the overlays above."""
    done = restretch_background_previews(catalog_dir, workers=workers, chip_item_ids=chip_item_ids)
    logger.info(
        f"Redrew {done.previews} preview(s) and {done.overlays} thumbnail(s) of "
        f"{done.chips} background chip(s) at the fixed stretch"
        + (f"; {done.failed} chip(s) failed" if done.failed else "")
    )


def _parent_id(item: pystac.Item) -> str | None:
    """The chip item id an imagery child item belongs to."""
    parsed = parse_child_id(item.id)
    return parsed[0] if parsed is not None else None


@dataclass
class DownloadTask:
    """One scene to fetch, with the paths its outputs go to.

    ``logs`` collects the download's log records so the caller can replay them
    in one block rather than have concurrent downloads interleave their output.
    """

    item: pystac.Item
    item_path: Path
    bbox: tuple[float, ...]
    season: str
    base_id: str
    output_filename: str
    output_path: Path
    logs: list[logging.LogRecord] = field(default_factory=list)


#: Why an image already on disk is neither kept nor downloaded again.
OFF_GRID = "Image not on its mask's grid (run select-images --force)"


def skip_download_reason(item: pystac.Item, item_path: Path, *, resume: bool) -> str | None:
    """Return why this item needs no download, or None if it does."""
    if not item.bbox:
        return "No bbox in item"

    if not resume:
        return None

    local_asset = item.assets.get("image") or item.assets.get("clipped")
    if local_asset is None:
        return None

    local_path = item_path.parent / local_asset.href.lstrip("./")
    if not local_path.exists():
        return None
    if not on_reference_grid(local_path):
        # Its band links were replaced by the local image, so it cannot be fetched again
        # from here; select-images --force restores them.
        logger.warning(
            f"{item.id}: image is not on its mask's grid; "
            "run select-images --force to download it again"
        )
        return OFF_GRID
    return "Already downloaded"


def build_download_task(item: pystac.Item, item_path: Path) -> DownloadTask:
    """Derive the slot and output paths for one child item."""
    parsed = parse_child_id(item.id)
    if parsed is None:
        raise ValueError(f"Not an imagery child item: {item.id}")
    base_id, season = parsed
    output_filename = image_filename(base_id, season)

    return DownloadTask(
        item=item,
        item_path=item_path,
        bbox=tuple(item.bbox),
        season=season,
        base_id=base_id,
        output_filename=output_filename,
        output_path=item_path.parent / output_filename,
    )


def download_task_scene(
    task: DownloadTask, *, bands: list[str], resolution: float
) -> DownloadResult:
    """Fetch and clip one scene.

    Safe to run on a worker thread: it writes only this task's own GeoTIFF and
    collects its log records instead of emitting them.
    """
    scene = SelectedScene(
        item=task.item,
        season=task.season,
        cloud_cover=task.item.properties.get("eo:cloud_cover", 0.0),
        datetime=task.item.datetime,
        stac_url=task.item.get_self_href() or "",
    )

    with capture_logs(task.logs):
        return download_and_clip_scene(
            scene=scene,
            bbox=task.bbox,
            output_path=task.output_path,
            bands=bands,
            resolution=resolution,
            cell=shape(task.item.geometry) if task.item.geometry else None,
        )


def _record_download(
    outcome: ParallelOutcome[DownloadTask, DownloadResult],
    *,
    result: DownloadWorkflowResult,
    band_list: list[str],
    generate_thumbnails: bool,
    keep_remote_refs: bool = False,
) -> None:
    """Update the STAC items for one finished download (calling thread only).

    The parent chip item is shared between a chip's planting and harvest items,
    so this must never run concurrently with itself.
    """
    task = outcome.task
    replay(task.logs)

    if outcome.error is not None:
        result.failed += 1
        result.failed_details.append({"item": task.item.id, "error": str(outcome.error)})
        return

    download_result = outcome.value
    if download_result is None or not download_result.success:
        error = download_result.error if download_result else None
        result.failed += 1
        result.failed_details.append({"item": task.item.id, "error": error or "Unknown error"})
        return

    try:
        if keep_remote_refs:
            _add_clipped_asset(task, band_list)
        else:
            process_downloaded_scene(
                item=task.item,
                item_path=task.item_path,
                output_path=task.output_path,
                output_filename=task.output_filename,
                band_list=band_list,
                season=task.season,
                base_id=task.base_id,
                generate_thumbnails=generate_thumbnails,
            )
    except Exception as err:  # reported per item, like a failed download
        result.failed += 1
        result.failed_details.append({"item": task.item.id, "error": str(err)})
        return

    result.successful += 1


def _add_clipped_asset(task: DownloadTask, band_list: list[str]) -> None:
    """Add the local file as a `clipped` asset, keeping the remote band refs."""
    task.item.assets["clipped"] = pystac.Asset(
        href=f"./{task.output_filename}",
        media_type="image/tiff; application=geotiff; profile=cloud-optimized",
        title=f"Clipped {len(band_list)}-band image ({','.join(band_list)})",
        roles=["data"],
    )
    # Not save_object: it resolves the catalog root, which a staged item's
    # published root href cannot reach.
    write_item(task.item, task.item_path)
