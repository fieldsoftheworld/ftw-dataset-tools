"""CLI command for creating raster masks from vector boundaries."""

import sys
from pathlib import Path

import click

from ftw_dataset_tools.api import (
    admin_extent as admin_extent_api,
)
from ftw_dataset_tools.api import (
    chip_fields,
    field_geometry,
    field_stats,
    masks,
    stac,
)
from ftw_dataset_tools.api import (
    label_extent as label_extent_api,
)
from ftw_dataset_tools.api.config import (
    VALID_MASK_TYPES,
    ChipsConfig,
    DatasetConfig,
    MasksConfig,
    SelectImagesConfig,
    StagesConfig,
)
from ftw_dataset_tools.api.masks import MaskType
from ftw_dataset_tools.api.source import SourceFetchError
from ftw_dataset_tools.commands.dedupe_fields import require_unique_ids


@click.command("create-masks")
@click.argument("chips_file", type=click.Path(exists=True))
@click.argument("boundaries_file", type=click.Path(exists=True))
@click.argument("boundary_lines_file", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(),
    default="./masks",
    show_default=True,
    help="Dataset root. Masks are written under {output-dir}/chips/{mgrs}/{item_id}/.",
)
@click.option(
    "--field-dataset",
    required=True,
    help="Name of the field dataset (used as the STAC collection id).",
)
@click.option(
    "--year",
    type=int,
    default=None,
    help="Year folded into item IDs and filenames, matching create-dataset.",
)
@click.option(
    "--grid-id-col",
    default="id",
    show_default=True,
    help="Column name for grid cell ID.",
)
@click.option(
    "--mask-type",
    type=click.Choice(list(VALID_MASK_TYPES)),
    default="semantic_3_class",
    show_default=True,
    help="Type of mask to create.",
)
@click.option(
    "--coverage-col",
    default="field_coverage_pct",
    show_default=True,
    help="Column name for field coverage percentage (from create-chips).",
)
@click.option(
    "--min-coverage",
    type=float,
    default=field_stats.DEFAULT_MIN_COVERAGE,
    show_default=True,
    help="Minimum coverage percentage (0-100) to process.",
)
@click.option(
    "--resolution",
    type=float,
    default=10.0,
    show_default=True,
    help="Pixel size in metres (in degrees' worth of metres with --no-utm).",
)
@click.option(
    "--utm/--no-utm",
    default=True,
    show_default=True,
    help="Rasterize each chip on its own UTM zone's grid; --no-utm uses the chips file's CRS.",
)
@click.option(
    "--workers",
    "num_workers",
    type=int,
    default=None,
    help="Number of parallel workers (default: CPU count, capped at 8).",
)
@click.option(
    "--skip-existing",
    is_flag=True,
    default=False,
    help="Reuse masks that are already on disk instead of recreating them.",
)
@click.option(
    "--boundary-width",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="Burn boundary lines this many metres wide (UTM only; default: one pixel).",
)
@click.option(
    "--field-vectors/--no-field-vectors",
    default=True,
    show_default=True,
    help="Write each chip's field outlines (<chip>_fields.parquet) beside its masks.",
)
@click.option(
    "--crop-column",
    help="Source crop column to save alongside instance masks (requires --mask-type instance).",
)
@click.option(
    "--presence-only",
    is_flag=True,
    default=False,
    help="Mark unlabelled pixels unknown (3 / uint32 max / NaN) instead of background.",
)
@click.option(
    "--label-extent",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Polygon GeoParquet inside which labels are complete; pixels outside become unknown.",
)
@click.option(
    "--admin-extent",
    "admin_extents",
    multiple=True,
    help=(
        "FAO GAUL 2024 unit(s) inside which labels are complete: an ISO3 code (NLD), "
        "gaul1:<code> or gaul2:<code>. Repeat or separate with commas."
    ),
)
@click.option(
    "--exclude-admin-extent",
    "exclude_admin_extents",
    multiple=True,
    help="GAUL unit(s) within --admin-extent to leave out.",
)
def create_masks_cmd(
    chips_file: str,
    boundaries_file: str,
    boundary_lines_file: str,
    output_dir: str,
    field_dataset: str,
    year: int | None,
    grid_id_col: str,
    mask_type: str,
    coverage_col: str | None,
    min_coverage: float,
    resolution: float,
    num_workers: int | None,
    skip_existing: bool,
    crop_column: str | None,
    utm: bool,
    boundary_width: float | None,
    field_vectors: bool,
    presence_only: bool,
    label_extent: str | None,
    admin_extents: tuple[str, ...],
    exclude_admin_extents: tuple[str, ...],
) -> None:
    """Create raster masks from vector boundaries for each grid cell.

    Takes a chips file (from create-chips), boundaries file (polygons),
    and boundary lines file to create raster masks for training data.

    Masks are Cloud Optimized GeoTIFFs written into the same STAC catalog
    layout create-dataset produces, alongside a STAC collection describing them:

    \b
        {output-dir}/collection.json
        {output-dir}/chips/{mgrs_square}/{item_id}/{item_id}.json
        {output-dir}/chips/{mgrs_square}/{item_id}/{item_id}_{mask_type}.tif

    \b
    CHIPS_FILE: GeoParquet file with chip definitions (from create-chips)
    BOUNDARIES_FILE: GeoParquet file with field boundary polygons
    BOUNDARY_LINES_FILE: GeoParquet file with boundary lines

    \b
    Examples:
        ftwd create-masks chips.parquet fields.parquet boundary_lines_fields.parquet --field-dataset austria --year 2024
        ftwd create-masks chips.parquet fields.parquet lines.parquet --field-dataset france --mask-type instance --year 2024
        ftwd create-masks chips.parquet fields.parquet lines.parquet --field-dataset spain --min-coverage 1.0 --year 2024

    \b
    --year may be omitted when the boundaries file has a determination_datetime
    column: the year is then derived from it, the same way create-dataset does,
    and the STAC collection's temporal extent is read from it too.
    """
    # Instance masks, outlines and the lookups join on the field id.
    require_unique_ids(boundaries_file)
    field_geometry.warn_if_invalid(boundaries_file)

    # The STAC collection written at the end needs a temporal extent, and the year
    # is folded into every item id. Resolved before any rasterization so a missing
    # --year fails in a second rather than after a full mask run.
    if year is None:
        try:
            year = stac.resolve_year(boundaries_file)
        except stac.TemporalExtentError as err:
            raise click.BadParameter(str(err), param_hint="--year") from err
        if year is None:
            raise click.BadParameter(
                "Cannot determine the collection's temporal extent: "
                f"{boundaries_file} has no 'determination_datetime' column. "
                "Pass --year.",
                param_hint="--year",
            )
        click.echo(f"Using year {year} from determination_datetime")

    click.echo(f"Creating {mask_type} masks for {field_dataset}")
    click.echo(f"Output: {Path(output_dir) / 'chips'}")

    # Convert mask type string to enum
    mask_type_enum = MaskType(mask_type)

    # Callback to show grid counts before processing
    def on_start(total_grids: int, filtered_grids: int, total_tasks: int) -> None:
        click.echo(f"Total grids in chips file: {total_grids:,}")
        skipped = total_grids - filtered_grids
        # total_tasks is what the progress bar counts to: one rasterization per
        # grid, less any that --skip-existing found already on disk.
        tasks = f" -> {total_tasks:,} rasterization tasks" if total_tasks != filtered_grids else ""
        if skipped > 0:
            click.echo(
                f"Grids to process: {filtered_grids:,} "
                f"(skipping {skipped:,} with {coverage_col} < {min_coverage}){tasks}"
            )
        else:
            click.echo(f"Grids to process: {filtered_grids:,}{tasks}")

    # Simple progress tracking using carriage return (works well with multiprocessing)
    def on_progress(current: int, total: int) -> None:
        percent = int(100 * current / total) if total > 0 else 0
        bar_width = 40
        filled = int(bar_width * current / total) if total > 0 else 0
        bar = "█" * filled + "░" * (bar_width - filled)
        sys.stdout.write(f"\rCreating masks: |{bar}| {current}/{total} ({percent}%)")
        sys.stdout.flush()

    try:
        effective_chips, extent_file, extent_result, admin_spec = _prepare_masks_inputs(
            chips_file=chips_file,
            output_dir=output_dir,
            field_dataset=field_dataset,
            presence_only=presence_only,
            label_extent=label_extent,
            admin_extents=admin_extents,
            exclude_admin_extents=exclude_admin_extents,
        )
        background_class_value = 3 if presence_only else 0
        results = masks.create_masks(
            chips_file=str(effective_chips),
            boundaries_file=boundaries_file,
            boundary_lines_file=boundary_lines_file,
            output_dir=output_dir,
            field_dataset=field_dataset,
            grid_id_col=grid_id_col,
            mask_types=[mask_type_enum],
            coverage_col=coverage_col,
            min_coverage=min_coverage,
            resolution=resolution,
            num_workers=num_workers,
            year=year,
            background_class_value=background_class_value,
            skip_existing=skip_existing,
            crop_column=crop_column,
            utm=utm,
            boundary_width=boundary_width,
            label_extent_file=extent_file,
            on_progress=on_progress,
            on_start=on_start,
        )
        # This command builds one mask type at a time.
        result = results[mask_type_enum]

        # Finish progress line
        sys.stdout.write("\n")
        sys.stdout.flush()

        # Print summary
        click.echo("Summary:")
        click.echo(f"  Field dataset: {result.field_dataset}")
        if extent_result is not None:
            click.echo(f"  {label_extent_api.label_extent_summary(extent_result)}")
        click.echo(f"  Masks created: {result.total_created}")
        click.echo(f"  Masks skipped: {result.total_skipped}")
        # Shared with the pipeline so both report reused outputs and a pool that
        # had to be restarted the same way.
        for line in masks.mask_run_summary_lines([result]):
            click.echo(line)

        if result.masks_skipped:
            click.echo("\nSkipped grids:")
            for grid_id, reason in result.masks_skipped[:10]:  # Show first 10
                click.echo(f"  {grid_id}: {reason}")
            if len(result.masks_skipped) > 10:
                click.echo(f"  ... and {len(result.masks_skipped) - 10} more")

        if field_vectors:
            # The masks' chips, so folders of chips no longer in the table get no outlines.
            chip_dirs = masks.build_chip_dirs(
                effective_chips,
                stac.chips_base_dir_for(output_dir),
                min_coverage=min_coverage,
                year=year,
                grid_id_col=grid_id_col,
                coverage_col=coverage_col,
            )
            outlines = chip_fields.write_chip_fields(
                boundaries_file,
                output_dir,
                chip_dirs.values(),
                skip_existing=skip_existing,
                workers=num_workers or 8,
            )
            for line in chip_fields.summary_lines(outlines):
                click.echo(f"  {line}")

        # Without this the command leaves the catalog's directory shape with no
        # catalog in it, and select-images/download-images both require a
        # collection.json to run against the output.
        click.echo("\nGenerating STAC catalog...")
        stac_cfg = DatasetConfig(
            fields_file=boundaries_file,
            output_dir=output_dir,
            name=field_dataset,
            year=year,
            stages=StagesConfig(
                chips=ChipsConfig(min_coverage=min_coverage, admin_names=False),
                masks=MasksConfig(
                    mask_types=[mask_type],
                    resolution=resolution,
                    presence_only=presence_only,
                    utm=utm,
                    boundary_width_m=boundary_width,
                    field_vectors=field_vectors,
                    label_extent=str(extent_file)
                    if extent_file is not None and admin_spec is None
                    else None,
                    admin_extent=admin_spec,
                ),
                select_images=SelectImagesConfig(enabled=False),
            ),
        )
        stac_result = stac.generate_stac_catalog(
            output_dir=output_dir,
            field_dataset=field_dataset,
            fields_file=boundaries_file,
            chips_file=effective_chips,
            boundary_lines_file=boundary_lines_file,
            grid_id_col=grid_id_col,
            year=year,
            background_class_value=background_class_value,
            label_extent=extent_file is not None,
            # Without these the collection is written as it always was.
            config=stac_cfg if presence_only or extent_file is not None else None,
        )
        click.echo(
            f"  Created STAC collection with {stac_result.total_items} item(s) "
            f"in {len(stac_result.subcatalog_paths)} sub-catalog(s)"
        )

        click.echo(click.style("Done!", fg="green"))

    except KeyboardInterrupt:
        sys.stdout.write("\n")
        click.echo(click.style("Interrupted by user.", fg="yellow"))
        raise SystemExit(130) from None
    except (
        chip_fields.ChipFieldsError,
        admin_extent_api.AdminExtentError,
        label_extent_api.LabelExtentError,
        SourceFetchError,
    ) as e:
        raise click.ClickException(str(e)) from e
    except FileNotFoundError as e:
        sys.stdout.write("\n")
        click.echo(click.style(f"Error: {e}", fg="red"))
        raise SystemExit(1) from e
    except ValueError as e:
        sys.stdout.write("\n")
        click.echo(click.style(f"Error: {e}", fg="red"))
        raise SystemExit(1) from e


def _prepare_masks_inputs(
    *,
    chips_file: str,
    output_dir: str,
    field_dataset: str,
    presence_only: bool,
    label_extent: str | None,
    admin_extents: tuple[str, ...],
    exclude_admin_extents: tuple[str, ...],
) -> tuple[
    Path,
    Path | None,
    label_extent_api.LabelExtentChipsResult | None,
    admin_extent_api.AdminExtentSpec | None,
]:
    parsed_admin = admin_extent_api.parse_unit_args(admin_extents)
    parsed_exclude = admin_extent_api.parse_unit_args(exclude_admin_extents)
    if parsed_exclude and not parsed_admin:
        raise click.BadParameter("--exclude-admin-extent requires --admin-extent.")
    chosen = [
        name
        for name, on in (
            ("--presence-only", presence_only),
            ("--label-extent", label_extent is not None),
            ("--admin-extent", bool(parsed_admin)),
        )
        if on
    ]
    if len(chosen) > 1:
        raise click.BadParameter(f"{', '.join(chosen)} are alternatives; pass at most one.")
    admin_spec: admin_extent_api.AdminExtentSpec | None = None
    extent_path: Path | None = None
    if label_extent is not None:
        extent_path = Path(label_extent)
    elif parsed_admin:
        admin_spec = admin_extent_api.AdminExtentSpec(region=parsed_admin, exclude=parsed_exclude)
        out_path = Path(output_dir) / f"{field_dataset}_admin_extent.parquet"
        extent_path = admin_extent_api.build_admin_extent(admin_spec, out_path).output_path
    if extent_path is None:
        return Path(chips_file), None, None, None
    prepared_chips, extent_res = admin_extent_api.prepare_chips_for_extent(
        chips_file, extent_path, output_dir, field_dataset
    )
    return prepared_chips, extent_path, extent_res, admin_spec


# Alias for registration
create_masks = create_masks_cmd
