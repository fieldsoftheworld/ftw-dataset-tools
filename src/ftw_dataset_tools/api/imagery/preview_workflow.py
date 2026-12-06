"""Chip previews rendered from the remote scene COG, with no local clip.

The download stage writes a clipped 4-band GeoTIFF per chip and previews that. A
dataset that deliberately keeps the scene COG remote - referencing the full asset
and leaving the clipping to the client - has no such file, so there is nothing to
preview from. This module renders the same overlay preview by reading the chip's
window straight out of the scene's true-colour COG instead.

The output filenames are the ones ``chip_preview`` already looks for, so
a preview written here is picked up by the STAC stage exactly like a downloaded
one, with no separate asset wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pystac
from tqdm import tqdm

from ftw_dataset_tools.api.imagery.chip_preview import preview_slot, refresh_chip_preview
from ftw_dataset_tools.api.imagery.overlay_refresh import redraw_stale_overlays
from ftw_dataset_tools.api.imagery.parallel import DEFAULT_WORKERS, run_in_parallel
from ftw_dataset_tools.api.imagery.selection_workflow import find_chip_items
from ftw_dataset_tools.api.imagery.slots import SCENE_SLOTS
from ftw_dataset_tools.api.imagery.thumbnails import (
    PREVIEW_SUFFIX,
    REFERENCE_MASK_SUFFIX,
    generate_overlay_thumbnail,
    generate_scene_thumbnail,
)
from ftw_dataset_tools.api.stac_items import write_item

if TYPE_CHECKING:
    from collections.abc import Collection

    from ftw_dataset_tools.api.imagery.parallel import ParallelOutcome

#: Seasons to draw the preview from, in preference order.
_PREVIEW_SEASONS = ("planting", "harvest")


@dataclass
class PreviewWorkflowResult:
    """Counts and details for a preview run."""

    successful: int = 0
    skipped: int = 0
    failed: int = 0
    skipped_details: list[dict] = field(default_factory=list)
    failed_details: list[dict] = field(default_factory=list)
    #: Skipped chips whose overlay was redrawn because their mask is newer.
    previews_redrawn: int = 0
    #: Stale chip overlays that could not be drawn; logged, not counted as failures.
    previews_redraw_failed: int = 0


@dataclass(frozen=True)
class PreviewTask:
    """One chip's preview: which scene to read and which mask to overlay."""

    item_id: str
    item_path: Path
    visual_href: str
    mask_path: Path
    output_path: Path
    #: The season the scene is from, which the chip preview is then recorded as.
    season: str
    #: The scene's own preview, kept so the chip preview's source is visible on disk.
    base_path: Path


def _visual_href(chip_dir: Path, item_id: str) -> tuple[str, str] | None:
    """``(season, href)`` of the true-colour scene for this chip, preferring planting."""
    for season in _PREVIEW_SEASONS:
        child_path = chip_dir / f"{item_id}_{season}_s2.json"
        if not child_path.exists():
            continue
        try:
            child = pystac.Item.from_file(str(child_path))
        except Exception:
            # A half-written child is not worth failing the chip over; the next
            # season may still be readable, and a chip with neither is skipped.
            continue
        visual = child.assets.get("visual")
        href = visual.href if visual else None
        # The scene asset is a URL in every real catalog. An absolute filesystem path
        # is accepted too, so a local mirror - or a test - can stand in for it; what
        # is rejected is a relative href, which is a locally written file, not a scene.
        if href and (href.startswith(("http://", "https://")) or Path(href).is_absolute()):
            return season, href
    return None


def build_preview_task(item: pystac.Item, item_path: Path) -> PreviewTask | str:
    """Derive one chip's preview task, or a reason it has none."""
    chip_dir = item_path.parent
    mask_path = chip_dir / f"{item.id}{REFERENCE_MASK_SUFFIX}"
    if not mask_path.exists():
        return "No semantic mask to use as the preview grid"
    visual = _visual_href(chip_dir, item.id)
    if visual is None:
        return "No remote true-colour scene selected"
    season, href = visual
    return PreviewTask(
        item_id=item.id,
        item_path=item_path,
        visual_href=href,
        mask_path=mask_path,
        output_path=chip_dir / f"{item.id}_overlay{PREVIEW_SUFFIX}",
        season=season,
        base_path=chip_dir / f"{item.id}_{season}_image_s2{PREVIEW_SUFFIX}",
    )


def render_preview(task: PreviewTask) -> None:
    """Render one chip's overlay preview from its remote scene."""
    base_path = task.output_path.with_name(f".{task.output_path.name}.base{PREVIEW_SUFFIX}")
    try:
        generate_scene_thumbnail(task.visual_href, task.mask_path, base_path)
        generate_overlay_thumbnail(base_path, task.mask_path, task.output_path)
        # Kept as the season's own preview, which the chip preview can be redrawn from.
        base_path.replace(task.base_path)
    finally:
        base_path.unlink(missing_ok=True)


def preview_imagery_for_catalog(
    catalog_dir: Path,
    *,
    resume: bool = True,
    workers: int = DEFAULT_WORKERS,
    chip_item_ids: Collection[str] | None = None,
) -> PreviewWorkflowResult:
    """Render an overlay preview for every chip whose scene stays remote.

    Reads are parallel because each is latency-bound on the scene COG; the STAC
    write that follows stays on the calling thread, as elsewhere in this package.

    Args:
        catalog_dir: The collection directory holding ``collection.json``.
        resume: Skip chips that already have a preview on disk. Defaults to True,
            so a second run picks up where the first stopped; pass False to
            re-render everything. A skipped chip's overlay is still redrawn from
            its scene preview on disk when it is older than the chip's mask.
        workers: Number of scenes to read concurrently.
        chip_item_ids: Only these chip items (``ftwd run --chip-ids``); None renders
            every chip's preview.

    Returns:
        PreviewWorkflowResult with counts and per-chip details.
    """
    result = PreviewWorkflowResult()

    unreadable: list[dict] = []
    chip_items = find_chip_items(catalog_dir, unreadable=unreadable)
    if chip_item_ids is not None:
        chip_items = [pair for pair in chip_items if pair[0].id in chip_item_ids]
    result.failed += len(unreadable)
    result.failed_details.extend(unreadable)
    if not chip_items:
        return result

    progress_bar = tqdm(total=len(chip_items), desc="Rendering previews", unit="chip", leave=False)

    def advance() -> None:
        progress_bar.update(1)

    try:
        tasks: list[PreviewTask] = []
        done: list[Path] = []
        for item, item_path in chip_items:
            built = build_preview_task(item, item_path)
            if isinstance(built, str):
                result.skipped += 1
                result.skipped_details.append({"chip": item.id, "reason": built})
                advance()
                continue
            # Done once a scene draws the preview; one drawn from Q3 is replaced.
            if resume and preview_slot(item, item_path.parent) in SCENE_SLOTS:
                done.append(item_path)
                result.skipped += 1
                result.skipped_details.append({"chip": item.id, "reason": "Already rendered"})
                advance()
                continue
            tasks.append(built)

        def apply(outcome: ParallelOutcome[PreviewTask, None]) -> None:
            task = outcome.task
            if outcome.error is not None:
                result.failed += 1
                result.failed_details.append({"chip": task.item_id, "error": str(outcome.error)})
                advance()
                return
            try:
                parent = pystac.Item.from_file(str(task.item_path))
                refresh_chip_preview(parent, task.item_path.parent, task.season)
                write_item(parent, task.item_path)
            except (OSError, pystac.STACError) as err:
                # The preview is on disk; only the item update failed. Report it rather
                # than counting a chip whose item never learned about its preview.
                result.failed += 1
                result.failed_details.append({"chip": task.item_id, "error": str(err)})
                advance()
                return
            result.successful += 1
            advance()

        run_in_parallel(tasks, render_preview, apply, workers=workers)
    finally:
        progress_bar.close()

    # The skipped chips' scenes are not read again, but a mask rebuilt since still
    # gets a fresh overlay from the scene preview on disk.
    redraw = redraw_stale_overlays(done, workers=workers)
    result.previews_redrawn = redraw.redrawn
    result.previews_redraw_failed = redraw.failed

    return result
