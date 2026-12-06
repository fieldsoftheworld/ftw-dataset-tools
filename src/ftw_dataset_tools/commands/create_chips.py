"""CLI command for creating chip definitions with field coverage statistics."""

import click
from tqdm import tqdm

from ftw_dataset_tools.api import field_stats
from ftw_dataset_tools.api.geo import CRSMismatchError
from ftw_dataset_tools.commands.dedupe_fields import require_unique_ids
from ftw_dataset_tools.commands.options import KM_SIZE, KM_SIZE_HELP


@click.command("create-chips")
@click.argument("fields_file", type=click.Path(exists=True))
@click.option(
    "--grid-file",
    type=click.Path(exists=True),
    default=None,
    help="Grid file. If not specified, fetches from FTW grid on Source Coop.",
)
@click.option(
    "--grid-source",
    default=field_stats.DEFAULT_FTW_GRID_SOURCE,
    show_default="FTW grid v0.2 on Source Coop",
    help=(
        "Where to get the FTW grid when --grid-file is not given: a URL or S3 glob of a "
        "published grid, or 'dynamic' to generate the same cells from MGRS math."
    ),
)
@click.option(
    "--grid-geom-col",
    default=None,
    help="Column name for grid geometry (auto-detected from GeoParquet metadata if not specified).",
)
@click.option(
    "--fields-geom-col",
    default=None,
    help="Column name for fields geometry (auto-detected from GeoParquet metadata if not specified).",
)
@click.option(
    "--grid-bbox-col",
    default=None,
    help="Column name for grid bbox (auto-detected if not specified).",
)
@click.option(
    "--fields-bbox-col",
    default=None,
    help="Column name for fields bbox (auto-detected if not specified).",
)
@click.option(
    "-o",
    "--output",
    "output_file",
    type=click.Path(),
    default=None,
    help="Output file path. If not specified, creates chips_<fields_basename>.parquet.",
)
@click.option(
    "--coverage-col",
    default="field_coverage_pct",
    show_default=True,
    help="Name for the new coverage percentage column.",
)
@click.option(
    "--min-coverage",
    type=float,
    default=None,
    help="Exclude grid cells with coverage below this percentage (e.g., 0.01 to remove cells with 0%%).",
)
@click.option(
    "--min-chip-area",
    type=click.FloatRange(0, 100),
    default=field_stats.DEFAULT_MIN_CHIP_AREA,
    show_default=True,
    help=(
        "Exclude chips whose area is below this percentage of a full "
        "--km-size cell. Drops the slivers left where MGRS cells are clipped "
        "at UTM zone boundaries. Pass 0 to keep them."
    ),
)
@click.option(
    "--km-size",
    type=KM_SIZE,
    default=field_stats.DEFAULT_CHIP_KM_SIZE,
    show_default=True,
    help=(
        f"{KM_SIZE_HELP} The FTW grid is cut to this size; with --grid-file it must "
        "match that grid. Also the reference for --min-chip-area."
    ),
)
@click.option(
    "--reproject",
    "reproject_to_4326",
    is_flag=True,
    default=False,
    help="Reproject both inputs to EPSG:4326 if CRS don't match.",
)
@click.option(
    "--drop-border-chips",
    is_flag=True,
    default=False,
    help="Remove chips on the edge of any labelled cluster (where fields may have partial coverage).",
)
@click.option(
    "--border-gap-chips",
    type=click.IntRange(min=0),
    default=field_stats.DEFAULT_BORDER_GAP_CHIPS,
    show_default=True,
    help=(
        "How wide an unlabelled gap must be, in chips, before it counts as a cluster edge. "
        "Below 2, UTM zone seams emptied by --min-chip-area count as edges."
    ),
)
@click.option(
    "--batch-size",
    type=click.IntRange(min=1),
    default=field_stats.DEFAULT_COVERAGE_BATCH_SIZE,
    show_default=True,
    help="Grid cells per coverage batch. Lower it if the coverage step runs out of memory.",
)
def create_chips_cmd(
    fields_file: str,
    grid_file: str | None,
    grid_source: str,
    grid_geom_col: str | None,
    fields_geom_col: str | None,
    grid_bbox_col: str | None,
    fields_bbox_col: str | None,
    output_file: str | None,
    coverage_col: str,
    min_coverage: float | None,
    min_chip_area: float,
    km_size: float,
    reproject_to_4326: bool,
    drop_border_chips: bool,
    border_gap_chips: int,
    batch_size: int,
) -> None:
    """Create chip definitions with field coverage statistics.

    Calculates what percentage of each grid cell is covered by field boundary
    polygons using DuckDB's spatial extension.

    If no grid file is provided, fetches grid cells from the FTW grid on
    Source Cooperative, filtered by the bounds of the fields file, and cuts
    them to --km-size (in kilometres; 2 km by default).

    When using a local grid file, the grid and fields files must have the same
    CRS. If they don't match, use --reproject to automatically reproject both
    to EPSG:4326.

    \b
    FIELDS_FILE: Parquet file containing field boundary polygons

    \b
    Examples:
        ftwd create-chips fields.parquet
        ftwd create-chips fields.parquet --grid-file grid.parquet
        ftwd create-chips fields.parquet --grid-source dynamic
        ftwd create-chips fields.parquet --km-size 0.5
        ftwd create-chips fields.parquet -o output.parquet
        ftwd create-chips fields.parquet --reproject
        ftwd create-chips fields.parquet --batch-size 250
    """
    require_unique_ids(fields_file)
    click.echo(f"Fields file: {fields_file}")
    if grid_file:
        click.echo(f"Grid file: {grid_file}")
    elif field_stats.is_dynamic_source(grid_source):
        click.echo("Grid source: generated from MGRS (dynamic)")
    elif grid_source == field_stats.DEFAULT_FTW_GRID_SOURCE:
        click.echo("Grid source: FTW grid on Source Coop (fetching by bounds)")
    else:
        click.echo(f"Grid source: {grid_source} (fetching by bounds)")

    try:
        # Show progress bar during calculation
        with tqdm(total=100, desc="Processing", unit="%") as pbar:
            pbar.update(10)

            result = field_stats.add_field_stats(
                fields_file=fields_file,
                grid_file=grid_file,
                grid_source=grid_source,
                output_file=output_file,
                grid_geom_col=grid_geom_col,
                fields_geom_col=fields_geom_col,
                grid_bbox_col=grid_bbox_col,
                fields_bbox_col=fields_bbox_col,
                coverage_col=coverage_col,
                min_coverage=min_coverage,
                min_chip_area=min_chip_area if min_chip_area > 0 else None,
                km_size=km_size,
                reproject_to_4326=reproject_to_4326,
                drop_border_chips=drop_border_chips,
                border_gap_chips=border_gap_chips,
                batch_size=batch_size,
            )

            pbar.update(90)

        # Print summary
        click.echo("\nSummary:")
        click.echo(f"  Total grid cells: {result.total_cells:,}")
        click.echo(
            f"  Cells with field coverage: {result.cells_with_coverage:,} "
            f"({result.coverage_percentage:.1f}%)"
        )
        click.echo(f"  Average coverage: {result.average_coverage}%")
        click.echo(f"  Maximum coverage: {result.max_coverage}%")
        if result.cells_dropped_undersized:
            click.echo(f"  Undersized chips dropped: {result.cells_dropped_undersized:,}")
        click.echo(f"\nOutput written to: {result.output_path}")

        click.echo(click.style("Done!", fg="green"))

    except CRSMismatchError as e:
        click.echo(click.style(f"\nError: {e}", fg="red"))
        click.echo(
            click.style(
                "\nHint: Use --reproject to automatically reproject both files to EPSG:4326",
                fg="yellow",
            )
        )
        raise SystemExit(1) from e
    except ValueError as e:
        click.echo(click.style(f"\nError: {e}", fg="red"))
        raise SystemExit(1) from e


# Alias for registration
create_chips = create_chips_cmd
