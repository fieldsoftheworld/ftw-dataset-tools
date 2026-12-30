"""CLI command for redrawing chip masks from the chips' own field outlines."""

from __future__ import annotations

import click

from ftw_dataset_tools.api.config import VALID_MASK_TYPES


@click.command("redraw-masks")
@click.argument("path", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--min-area",
    type=click.FloatRange(min=0),
    help="Drop fields whose metrics:area is below this many m2.",
)
@click.option(
    "--min-width",
    type=click.FloatRange(min=0),
    help="Drop fields narrower than about this many metres (twice the area over the perimeter).",
)
@click.option(
    "--crop-column",
    default="crop:code",
    show_default=True,
    help="Outline column the crops are matched in, e.g. hcat:code.",
)
@click.option("--include-crop", multiple=True, help="Keep only this crop (repeatable).")
@click.option("--exclude-crop", multiple=True, help="Drop this crop (repeatable).")
@click.option(
    "--mask-type",
    "mask_types",
    type=click.Choice(list(VALID_MASK_TYPES)),
    multiple=True,
    help="Mask to draw (repeatable; default: every type the chip has).",
)
@click.option(
    "--resolution",
    type=click.FloatRange(min=0, min_open=True),
    help="Finer pixel size in metres; must divide the masks' own.",
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False),
    help="Write here, with the original names and layout, instead of beside the originals.",
)
@click.option(
    "--suffix",
    default="redrawn",
    show_default=True,
    help="Ending of the names beside the originals: <chip>_<mask type>_<suffix>.tif.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Replace the original masks. STAC items and overlays are not updated.",
)
@click.option(
    "--label-extent",
    type=click.Path(exists=True, dir_okay=False),
    help="The dataset's label extent file, for exact unknown pixels under dropped fields.",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    help="Number of parallel workers (default: CPU count, capped at 8).",
)
def redraw_masks(
    path: str,
    min_area: float | None,
    min_width: float | None,
    crop_column: str,
    include_crop: tuple[str, ...],
    exclude_crop: tuple[str, ...],
    mask_types: tuple[str, ...],
    resolution: float | None,
    output_dir: str | None,
    suffix: str,
    overwrite: bool,
    label_extent: str | None,
    workers: int | None,
) -> None:
    """Redraw masks from the chips' field outlines, without the fields you don't want.

    Needs only a chip's folder: its masks and <chip>_fields.parquet. The originals stay
    unless --overwrite is given. A chip left without fields gets empty masks.

    \b
    PATH: A chip folder, or a dataset folder holding chips/

    \b
    Examples:
        ftwd redraw-masks nl_2023/chips/31UFU/ftw-31UFU8488_2023 --min-area 100
        ftwd redraw-masks nl_2023/ --min-width 5 -o nl_2023_wide/
        ftwd redraw-masks nl_2023/ --crop-column hcat:code --exclude-crop 3302000000
        ftwd redraw-masks nl_2023/ --mask-type instance --resolution 1.25 -o nl_2023_fine/
    """
    from ftw_dataset_tools.api import mask_redraw
    from ftw_dataset_tools.api.label_extent import LabelExtentError
    from ftw_dataset_tools.api.masks import MaskType

    try:
        with click.progressbar(length=1, label="Redrawing masks") as bar:

            def on_progress(_done: int, total: int) -> None:
                bar.length = total
                bar.update(1)

            result = mask_redraw.redraw_masks(
                path,
                field_filter=mask_redraw.FieldFilter(
                    min_area=min_area,
                    min_width=min_width,
                    crop_column=crop_column,
                    include_crops=include_crop,
                    exclude_crops=exclude_crop,
                ),
                mask_types=[MaskType(name) for name in mask_types],
                resolution=resolution,
                output_dir=output_dir,
                suffix=suffix,
                overwrite=overwrite,
                label_extent_file=label_extent,
                workers=workers,
                on_progress=on_progress,
            )
    except (mask_redraw.RedrawError, LabelExtentError) as err:
        raise click.ClickException(str(err)) from err
    for line in result.summary_lines():
        click.echo(line)
    if result.failed:
        raise click.ClickException(f"{len(result.failed)} chip(s) could not be redrawn")
