"""CLI command for redrawing a catalog's stale chip previews from images on disk."""

from __future__ import annotations

from pathlib import Path

import click

from ftw_dataset_tools.api.imagery.parallel import DEFAULT_WORKERS, MAX_WORKERS


@click.command("redraw-previews")
@click.argument("catalog_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--workers",
    type=click.IntRange(1, MAX_WORKERS),
    default=DEFAULT_WORKERS,
    show_default=True,
    help="Number of overlays to draw concurrently.",
)
def redraw_previews(catalog_dir: str, workers: int) -> None:
    """Redraw the chip overlays that are stale, from the slot previews on disk.

    A chip overlay is stale when its mask is newer than it, or when a mosaic chip's
    preview is drawn from another quarter than the one chosen for it: Q3, unless its
    nodata is at least 10 points above the clearest quarter's.
    Nothing is downloaded and other chips are left alone; the chip items of the
    redrawn chips get the new thumbnail (size, checksum and ftw:preview_slot).

    \b
    CATALOG_DIR: Path to the collection directory (holding collection.json)

    \b
    Examples:
        ftwd redraw-previews dataset/
        ftwd redraw-previews dataset/ --workers 16
    """
    from ftw_dataset_tools.api.imagery.catalog_ops import find_collection_dir
    from ftw_dataset_tools.api.imagery.overlay_refresh import redraw_catalog_previews

    try:
        collection_dir = find_collection_dir(Path(catalog_dir))
    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from e

    # The counts are logged when there are any.
    result = redraw_catalog_previews(collection_dir, workers=workers)
    if result.failed:
        raise click.ClickException(f"{result.failed} chip previews could not be redrawn")
    if not (result.redrawn or result.removed):
        click.echo("No chip previews to redraw.")
