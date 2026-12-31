"""CLI command for creating complete training datasets from field boundaries."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from ftw_dataset_tools.api import (
    admin_extent as admin_extent_api,
)
from ftw_dataset_tools.api import (
    chip_borders,
    chip_grid,
    crop_stats,
    dataset,
    field_stats,
    masks,
    scale,
    splits,
)
from ftw_dataset_tools.api import (
    label_extent as label_extent_api,
)
from ftw_dataset_tools.api import land_cover as land_cover_api
from ftw_dataset_tools.api.assets import MaskReadError
from ftw_dataset_tools.api.config import (
    DEFAULT_MASK_TYPES,
    PMTILES_AUTO,
    VALID_MASK_TYPES,
    ConfigError,
)
from ftw_dataset_tools.api.imagery import download_imagery_for_catalog
from ftw_dataset_tools.api.imagery.catalog_ops import SelectionConflictError
from ftw_dataset_tools.api.imagery.parallel import DEFAULT_WORKERS, MAX_WORKERS
from ftw_dataset_tools.api.imagery.selection_workflow import select_imagery_modes_for_catalog
from ftw_dataset_tools.api.imagery.summary import preview_redraw_lines, selection_summary_lines
from ftw_dataset_tools.api.pipeline import docs_summary_line
from ftw_dataset_tools.api.source import SourceFetchError
from ftw_dataset_tools.api.stac import resolve_year
from ftw_dataset_tools.commands.imagery_mode import (
    imagery_mode_option,
    reject_scene_only_options,
    require_mosaic_year,
)
from ftw_dataset_tools.commands.options import KM_SIZE, KM_SIZE_HELP

# Options that only mean something for --imagery-mode scenes.
_SCENE_ONLY_OPTIONS = (
    "cloud_cover_chip",
    "buffer_days",
    "num_buffer_expansions",
    "buffer_expansion_size",
    "search_backend",
)


def _selection_year(fields_file: Path, year: int | None) -> int | None:
    """The selection year of both modes: --year or the fields' determination year."""
    effective_year = resolve_year(fields_file, year)
    if year is None and effective_year is not None:
        click.echo(f"  Year: {effective_year} (from determination_datetime)")
    return effective_year


@click.command("create-dataset")
@click.argument("fields_file", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(),
    default=None,
    help="Output directory for all generated files. Defaults to {input_stem}-dataset/",
)
@click.option(
    "--field-dataset",
    default=None,
    help="Name for the dataset (used in output filenames). Defaults to input filename stem.",
)
@click.option(
    "--split-type",
    type=click.Choice(splits.SPLIT_TYPE_CHOICES),
    default=None,
    help=(
        "Assign a per-chip train/val/test split (default: none; the benchmark's splits "
        "live in its root chips table, see ftwd chips-table). "
        "Use 'block3x3' for spatially coherent 3x3 blocks, "
        "'block3x3-hash' for blocks that keep their split across scales, or "
        "'random-uniform' for random chip assignment across the dataset, or "
        "'predefined' to use a split column from the input fields file. "
        f"Available choices: {splits.SPLIT_TYPE_CHOICES_STR}."
    ),
)
@click.option(
    "--split-percents",
    nargs=3,
    type=click.IntRange(0, 100),
    default=(80, 10, 10),
    show_default=True,
    metavar="TRAIN VAL TEST",
    help="Train/val/test split percentages (must sum to 100).",
)
@click.option(
    "--min-coverage",
    type=float,
    default=field_stats.DEFAULT_MIN_COVERAGE,
    show_default=True,
    help="Minimum coverage percentage (0-100) to include grids.",
)
@click.option(
    "--km-size",
    type=KM_SIZE,
    default=field_stats.DEFAULT_CHIP_KM_SIZE,
    show_default=True,
    help=f"{KM_SIZE_HELP} The 2 km FTW grid is cut to this size.",
)
@click.option(
    "--resolution",
    type=float,
    default=10.0,
    show_default=True,
    help=("Pixel resolution in meters for masks. Imagery defaults to 10 m independently."),
)
@click.option(
    "--workers",
    "num_workers",
    type=int,
    default=None,
    help="Number of parallel workers for mask creation (default: half of CPUs).",
)
@click.option(
    "--image-workers",
    type=click.IntRange(1, MAX_WORKERS),
    default=DEFAULT_WORKERS,
    show_default=True,
    help=(
        "Chips to select imagery for, and scenes to download, concurrently. "
        "Both stages are network-bound; --workers covers mask creation instead."
    ),
)
@click.option(
    "--search-backend",
    type=click.Choice(["parquet", "earth-search"]),
    default="parquet",
    show_default=True,
    help="Scene search backend for imagery selection: the Sentinel-2 STAC-GeoParquet "
    "mirror (no API, no rate limit) or the Earth Search STAC API.",
)
@click.option(
    "--skip-reproject",
    is_flag=True,
    default=False,
    help="Fail if input is not EPSG:4326 instead of auto-reprojecting.",
)
@click.option(
    "--year",
    type=int,
    default=None,
    help="Year for temporal extent (required if fields lack determination_datetime column).",
)
@click.option(
    "--skip-images",
    is_flag=True,
    default=False,
    help="Skip image selection (by default, imagery is selected after mask creation).",
)
@click.option(
    "--download-images",
    is_flag=True,
    default=False,
    help="Download images after selection.",
)
@imagery_mode_option
@click.option(
    "--cloud-cover-chip",
    type=click.FloatRange(0.0, 100.0),
    default=2.0,
    show_default=True,
    help="Maximum chip-level cloud cover percentage (0-100).",
)
@click.option(
    "--nodata-max",
    type=click.FloatRange(0.0, 100.0),
    default=0.0,
    show_default=True,
    help="Maximum nodata percentage (0-100). Default 0 rejects any nodata.",
)
@click.option(
    "--buffer-days",
    type=int,
    default=14,
    show_default=True,
    help="Days to search around crop calendar dates.",
)
@click.option(
    "--num-buffer-expansions",
    type=int,
    default=3,
    show_default=True,
    help="Number of times to expand date buffer if no cloud-free scenes found.",
)
@click.option(
    "--buffer-expansion-size",
    type=int,
    default=14,
    show_default=True,
    help="Days to add to buffer on each expansion.",
)
@click.option(
    "--force-image-selection",
    is_flag=True,
    default=False,
    help=(
        "Re-select imagery for chips that already have selections. By default a "
        "re-run keeps existing selections and only fills in chips that are missing "
        "one, so an interrupted run resumes where it left off."
    ),
)
@click.option(
    "--mask-types",
    type=str,
    default=",".join(DEFAULT_MASK_TYPES),
    show_default=True,
    help=(
        "Comma-separated list of mask types to generate. One or more of: "
        f"{', '.join(VALID_MASK_TYPES)}. The decode_* layers are derived from "
        "the 2-class mask and are off by default; requesting them also requires "
        "semantic_2_class, which is the DECODE field-extent target."
    ),
)
@click.option(
    "--presence-only",
    is_flag=True,
    default=False,
    help="Indicates labels are presence-only; semantic mask background will be 3 instead of 0.",
)
@click.option(
    "--label-extent",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "EPSG:4326 polygon GeoParquet inside which labels are complete; pixels outside "
        "become unknown (3) and chips wholly outside are dropped."
    ),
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
    help="GAUL unit(s) within --admin-extent to leave out (e.g. uncovered islands).",
)
@click.option(
    "--drop-border-chips",
    is_flag=True,
    default=False,
    help="Remove chips on the edge of any labelled cluster. Useful when fields at a cluster boundary may have partial coverage.",
)
@click.option(
    "--border-gap-chips",
    type=click.IntRange(min=0),
    default=chip_borders.DEFAULT_BORDER_GAP_CHIPS,
    show_default=True,
    help=(
        "Widest unlabelled gap, in chips, that still counts as interior; wider gaps are "
        "cluster edges. "
        "Below 2, UTM zone seams count as edges."
    ),
)
@click.option(
    "--land-cover",
    is_flag=True,
    default=False,
    help=(
        "Add per-chip land cover from the Impact Observatory annual maps (2017-2023; the "
        "nearest year is used and flagged when the dataset year has no map). Reads remote "
        "rasters from Planetary Computer."
    ),
)
@click.option(
    "--scale-percent",
    type=click.FloatRange(0, 100),
    default=scale.DEFAULT_SCALE_PERCENT,
    show_default=True,
    help="Percent of 3x3 chip blocks to keep, chosen by a stable hash so smaller scales "
    "are subsets of larger ones.",
)
@click.option(
    "--scale-min-blocks",
    type=click.IntRange(min=0),
    default=scale.DEFAULT_MIN_BLOCKS_PER_SQUARE,
    show_default=True,
    help="Blocks always kept per MGRS 100 km square when --scale-percent is below 100.",
)
@click.option(
    "--class-filter",
    "class_filter",
    type=click.Path(exists=True),
    default=None,
    help=(
        "Path to a class filter YAML (column + include/exclude lists). Include "
        "classes count as field; all other classes are treated as background. "
        "Every distinct class value must be listed in include or exclude."
    ),
)
@click.option(
    "--checksums",
    is_flag=True,
    default=False,
    help="Add file:checksum (multihash sha256) to every STAC asset. Slow on large datasets.",
)
@click.option("--crop-column", help="Source crop column to save alongside instance masks.")
def create_dataset_cmd(
    fields_file: str,
    output_dir: str | None,
    field_dataset: str | None,
    split_type: str | None,
    split_percents: tuple[int, int, int],
    min_coverage: float,
    km_size: float,
    resolution: float,
    num_workers: int | None,
    image_workers: int,
    search_backend: str,
    skip_reproject: bool,
    year: int | None,
    skip_images: bool,
    download_images: bool,
    imagery_modes: tuple[str, ...],
    cloud_cover_chip: float,
    nodata_max: float,
    buffer_days: int,
    num_buffer_expansions: int,
    buffer_expansion_size: int,
    force_image_selection: bool,
    mask_types: str,
    presence_only: bool,
    label_extent: str | None,
    admin_extents: tuple[str, ...],
    exclude_admin_extents: tuple[str, ...],
    crop_column: str | None,
    drop_border_chips: bool,
    border_gap_chips: int,
    scale_percent: float,
    scale_min_blocks: int,
    land_cover: bool,
    class_filter: str | None,
    checksums: bool,
) -> None:
    """Create a complete training dataset from a fields file.

    Takes a single fields file (GeoParquet with polygon geometries) and creates:

    \b
    - Chips file with field coverage statistics
    - Train/val/test split assignments (only with --split-type)
    - Boundary lines file
    - Mask types (instance, semantic_2_class, semantic_3_class) - configurable via --mask-types
      (decode_boundary and decode_distance are also available, off by default)
    - STAC static catalog with items for each chip

    If the input file is not in EPSG:4326, it will be automatically reprojected.

    For temporal extent, uses determination_datetime from fiboa if present,
    otherwise requires --year to specify the year range.

    Output structure::

        {name}-dataset/
        ├── collection.json
        ├── chips/
        │   └── {mgrs_square}/
        │       └── {grid_id}/
        │           ├── {grid_id}.json
        │           ├── {grid_id}_instance.tif
        │           ├── {grid_id}_semantic_2_class.tif
        │           └── {grid_id}_semantic_3_class.tif
        ├── {name}_fields.parquet
        ├── {name}_chips.parquet
        └── {name}_boundary_lines.parquet

    \b
    FIELDS_FILE: GeoParquet file with field boundary polygons

    \b
    Examples:
        ftwd create-dataset austria_fields.parquet --year 2023
        ftwd create-dataset fields.parquet --split-type block3x3 --field-dataset austria -o ./austria_dataset --year 2022
        ftwd create-dataset fields.parquet --min-coverage 1.0 --resolution 5.0 --year 2024
        ftwd create-dataset fields.parquet --mask-types semantic_2_class,semantic_3_class --year 2023
        ftwd create-dataset fields.parquet --presence-only --year 2023
        ftwd create-dataset fields.parquet --km-size 0.5 --year 2023
    """
    # Derive output directory from input filename if not specified
    if output_dir is None:
        input_stem = Path(fields_file).stem
        output_dir = f"{input_stem}-dataset"

    click.echo(click.style("Creating dataset from fields file", fg="cyan", bold=True))
    click.echo(f"Input: {fields_file}")
    click.echo(f"Output: {output_dir}")
    click.echo(f"Chip size: {chip_grid.chip_size_label(km_size)} (--km-size is in kilometres)")

    # Track current mask type for progress display
    current_mask_info = {"type": "", "total": 0}

    # Progress callback for mask creation
    def on_mask_progress(current: int, total: int) -> None:
        percent = int(100 * current / total) if total > 0 else 0
        bar_width = 40
        filled = int(bar_width * current / total) if total > 0 else 0
        bar = "█" * filled + "░" * (bar_width - filled)
        sys.stdout.write(f"\r  Creating masks: |{bar}| {current}/{total} ({percent}%)")
        sys.stdout.flush()

    def on_mask_start(total_grids: int, filtered_grids: int, total_tasks: int) -> None:
        current_mask_info["total"] = total_tasks
        skipped = total_grids - filtered_grids
        # total_tasks is what the progress bar counts to: one task per grid per group
        # of mask types that share a rasterization.
        tasks = f" -> {total_tasks:,} rasterization tasks" if total_tasks != filtered_grids else ""
        if skipped > 0:
            click.echo(
                f"  Processing {filtered_grids:,} grids "
                f"(skipping {skipped:,} below threshold){tasks}"
            )
        else:
            click.echo(f"  Processing {filtered_grids:,} grids{tasks}")

    try:
        # Validate at CLI layer for immediate user feedback with proper Click error formatting
        try:
            validated_split_percents = splits.validate_split_percents(split_percents)
        except ValueError as err:
            raise click.BadParameter(str(err), param_hint="split-percents") from err

        # Parse and validate mask types
        mask_types_list = [mt.strip() for mt in mask_types.split(",")]
        for mask_type in mask_types_list:
            if mask_type not in VALID_MASK_TYPES:
                raise click.BadParameter(
                    f"Invalid mask type '{mask_type}'. "
                    f"Must be one of: {', '.join(VALID_MASK_TYPES)}",
                    param_hint="mask-types",
                )

        # Image selection (by default enabled, unless --skip-images is set)
        should_select_images = not skip_images or download_images

        # Imagery checks run before the masks are built, so a bad setting fails fast.
        run_year = None
        if should_select_images:
            if "scenes" not in imagery_modes:
                reject_scene_only_options(click.get_current_context(), _SCENE_ONLY_OPTIONS)
            run_year = _selection_year(fields_file, year)
            if run_year is None and "scenes" in imagery_modes:
                raise click.ClickException(
                    "--year is required for image selection "
                    "(no determination_datetime column found). "
                    "Use --skip-images to skip image selection."
                )
            require_mosaic_year(run_year, imagery_modes)

        def select_and_download(catalog_dir: Path) -> None:
            """Select (and optionally download) imagery for the written collection.

            Passed to create_dataset as its ``on_imagery`` hook so this runs at the
            imagery stages' position in the pipeline, ahead of the docs stage. The
            README and AGENTS.md the docs stage writes then describe a collection
            that already has its imagery.
            """
            click.echo("")
            click.echo(click.style("Selecting imagery...", fg="cyan", bold=True))

            # Shared workflow, also used by `ftwd run`. It records
            # ftw:planting/ftw:harvest links on each parent chip, and catalog
            # generation carries those links across a rebuild, so re-running
            # create-dataset resumes instead of starting over unless
            # --force-image-selection is passed.
            try:
                selection = select_imagery_modes_for_catalog(
                    catalog_dir,
                    imagery_modes,
                    year=run_year,
                    cloud_cover_chip=cloud_cover_chip,
                    nodata_max=nodata_max,
                    buffer_days=buffer_days,
                    num_buffer_expansions=num_buffer_expansions,
                    buffer_expansion_size=buffer_expansion_size,
                    force=force_image_selection,
                    workers=image_workers,
                    search_backend=search_backend,
                )
            except SelectionConflictError as err:
                raise click.ClickException(
                    f"{err} Pass --force-image-selection to replace it, or use a new output dir."
                ) from err

            for line in selection_summary_lines(selection):
                click.echo(line)

            if not download_images:
                return

            click.echo("")
            click.echo(click.style("Downloading imagery...", fg="cyan", bold=True))

            # Same workflow the standalone download-images command and
            # `ftwd run` use, so all three download in parallel and write STAC
            # identically. resume=True keeps the pipeline's behaviour of leaving
            # already-downloaded scenes alone on a re-run.
            download_stats = download_imagery_for_catalog(
                catalog_dir=catalog_dir,
                bands=["red", "green", "blue", "nir"],
                resolution=10.0,
                resume=True,
                workers=image_workers,
            )

            click.echo(f"  Downloaded: {download_stats.successful}")
            if download_stats.skipped:
                click.echo(f"  Skipped: {download_stats.skipped}")
            if download_stats.failed:
                click.echo(click.style(f"  Failed: {download_stats.failed}", fg="red"))
            for line in preview_redraw_lines(download_stats):
                click.echo(f"  {line}")

        parsed_admin = admin_extent_api.parse_unit_args(admin_extents)
        parsed_exclude = admin_extent_api.parse_unit_args(exclude_admin_extents)
        result = dataset.create_dataset(
            fields_file=fields_file,
            output_dir=output_dir,
            field_dataset=field_dataset,
            split_type=split_type,
            split_percents=validated_split_percents,
            min_coverage=min_coverage,
            km_size=km_size,
            resolution=resolution,
            num_workers=num_workers,
            skip_reproject=skip_reproject,
            year=year,
            mask_types=mask_types_list,
            presence_only=presence_only,
            label_extent=label_extent,
            admin_extent=parsed_admin or None,
            exclude_admin_extent=parsed_exclude,
            crop_column=crop_column,
            drop_border_chips=drop_border_chips,
            border_gap_chips=border_gap_chips,
            land_cover=land_cover,
            class_filter=class_filter,
            checksums=checksums,
            scale_percent=scale_percent,
            scale_min_blocks=scale_min_blocks,
            on_imagery=select_and_download if should_select_images else None,
            on_mask_progress=on_mask_progress,
            on_mask_start=on_mask_start,
        )

        # Finish any progress line
        sys.stdout.write("\n")
        sys.stdout.flush()

        # Print summary
        click.echo("")
        click.echo(click.style("Dataset created successfully!", fg="green", bold=True))
        click.echo("")
        click.echo("Summary:")
        click.echo(f"  Dataset name: {result.field_dataset}")
        if result.was_reprojected:
            click.echo(f"  Reprojected from: {result.source_crs}")

        if result.chips_result:
            click.echo(f"  Grid cells: {result.chips_result.total_cells:,}")
            click.echo(f"  Cells with coverage: {result.chips_result.cells_with_coverage:,}")
            if result.label_extent_result is not None:
                click.echo(f"  {label_extent_api.label_extent_summary(result.label_extent_result)}")
            click.echo(f"  {crop_stats.crop_stats_summary(result.crop_stats_result)}")
            click.echo(f"  {land_cover_api.land_cover_summary(result.land_cover_result)}")

        if result.splits_result:
            click.echo(
                f"  Splits: {result.splits_result.train_count} train, {result.splits_result.val_count} val, {result.splits_result.test_count} test"
            )

        click.echo(f"  Total masks created: {result.total_masks_created:,}")
        skipped_total = sum(r.total_skipped for r in result.masks_results.values())
        if skipped_total > 0:
            click.echo(f"  Masks skipped: {skipped_total:,} (see log for reasons)")
        for line in masks.mask_run_summary_lines(result.masks_results.values()):
            click.echo(line)

        click.echo("")
        click.echo("Output files:")
        click.echo(f"  Fields: {result.fields_file}")
        click.echo(f"  Chips: {result.chips_file}")
        click.echo(f"  Boundary lines: {result.boundary_lines_file}")
        click.echo("  Masks:")
        if result.chips_base_dir:
            click.echo(f"    Location: {result.chips_base_dir}/<mgrs>/{{grid_id}}/")
        for mask_type, mask_result in result.masks_results.items():
            click.echo(f"    {mask_type}: {mask_result.total_created:,} files")

        if result.stac_result:
            click.echo("")
            click.echo("STAC Catalog:")
            click.echo(f"  Collection: {result.stac_result.collection_path}")
            click.echo(f"  Sub-catalogs: {len(result.stac_result.subcatalog_paths):,}")
            click.echo(f"  Items: {result.stac_result.total_items:,}")
            if result.stac_result.items_parquet_path is not None:
                click.echo(f"  Items parquet: {result.stac_result.items_parquet_path}")

        if result.docs_result is not None:
            click.echo("")
            # create-dataset has no flag to change stages.docs.pmtiles, so it always
            # runs in "auto" mode: tiles/styles when tippecanoe is available, skipped
            # (not an error) otherwise.
            click.echo(docs_summary_line(result.docs_result, PMTILES_AUTO))

    except KeyboardInterrupt:
        sys.stdout.write("\n")
        click.echo(click.style("Interrupted by user.", fg="yellow"))
        raise SystemExit(130) from None
    except (
        admin_extent_api.AdminExtentError,
        label_extent_api.LabelExtentError,
        ConfigError,
        SourceFetchError,
    ) as e:
        raise click.ClickException(str(e)) from e
    except (FileNotFoundError, ValueError, RuntimeError, MaskReadError) as e:
        click.echo(click.style(f"\nError: {e}", fg="red"))
        raise SystemExit(1) from e


# Alias for registration
create_dataset = create_dataset_cmd
