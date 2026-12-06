"""CLI command for finding the background chip candidates of a dataset."""

import click

from ftw_dataset_tools.api import background, field_stats
from ftw_dataset_tools.api.admin_names import GAUL_SOURCE
from ftw_dataset_tools.api.config import ClassFilter, ConfigError
from ftw_dataset_tools.api.source import SourceFetchError
from ftw_dataset_tools.commands.options import KM_SIZE, KM_SIZE_HELP


@click.command("background-candidates")
@click.argument("fields_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--region",
    "regions",
    multiple=True,
    required=True,
    help=(
        "GAUL unit of the dataset's region: an ISO3 code (AUT), gaul1:<code> or "
        "gaul2:<code>. Repeat or separate with commas for several."
    ),
)
@click.option(
    "--exclude-region",
    "exclude_regions",
    multiple=True,
    help=(
        "GAUL unit within the region to leave out, in the same forms as --region, such "
        "as islands the dataset does not cover (they then count as other land)."
    ),
)
@click.option(
    "-o",
    "--output",
    "output_file",
    type=click.Path(dir_okay=False),
    required=True,
    help="Candidates GeoParquet to write.",
)
@click.option(
    "--class-filter",
    "class_filter_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Class filter YAML; polygons outside its include classes do not count as fields.",
)
@click.option(
    "--band-km",
    type=click.FloatRange(min=0),
    default=background.DEFAULT_SEA_BAND_KM,
    show_default=True,
    help="Width of the sea band around the region, in km. 0 keeps cells on land.",
)
@click.option(
    "--km-size",
    type=KM_SIZE,
    default=field_stats.DEFAULT_CHIP_KM_SIZE,
    show_default=True,
    help=KM_SIZE_HELP,
)
@click.option(
    "--grid-source",
    default=field_stats.DEFAULT_FTW_GRID_SOURCE,
    show_default=True,
    help="FTW grid to take the cells from: 'dynamic' to generate them, or a URL or S3 glob of a published grid.",
)
@click.option(
    "--region-cells",
    "region_cells_file",
    type=click.Path(dir_okay=False),
    default=None,
    help=(
        "Also write the ids of every cell in the region, with or without a field "
        "(Parquet): the dataset's coverage, for select-background --coverage when the "
        "datasets of a source have different regions."
    ),
)
@click.option(
    "--gaul-source",
    default=GAUL_SOURCE,
    show_default=True,
    help="GAUL level-2 layer the region units come from.",
)
def background_candidates_cmd(
    fields_file: str,
    regions: tuple[str, ...],
    exclude_regions: tuple[str, ...],
    output_file: str,
    class_filter_file: str | None,
    band_km: float,
    km_size: float,
    grid_source: str,
    region_cells_file: str | None,
    gaul_source: str,
) -> None:
    """Find the grid cells of a region that hold no field.

    Writes one row per cell of the region (plus a sea band around it) with no
    field left after the class filter, with its class (land, coastal or ocean),
    its distance to land, and how much of it the dropped classes cover. Cells
    overlapping land outside the region, and sea cells nearer other land, are
    left out.

    \b
    FIELDS_FILE: The dataset's field polygons (GeoParquet, any CRS). Pass the
    source file with --class-filter, or a file that is already filtered
    (<name>_fields_filtered.parquet from a run) without.

    \b
    Examples:
        ftwd background-candidates dk-2023.parquet --region DNK \\
            --class-filter denmark_filter.yaml -o dk_2023_background.parquet
        ftwd background-candidates fields.parquet --region gaul1:1234 -o out.parquet
    """
    try:
        result = background.find_background_candidates(
            fields_file,
            _split(regions),
            output_file,
            exclude_units=_split(exclude_regions),
            class_filter=_load_filter(class_filter_file),
            band_km=band_km,
            km_size=km_size,
            grid_source=grid_source,
            gaul_source=gaul_source,
            region_cells_file=region_cells_file,
        )
    except (background.BackgroundError, ConfigError, SourceFetchError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(background.candidates_summary(result))
    click.echo(f"Wrote {result.output_path}")
    if region_cells_file:
        click.echo(f"Wrote {region_cells_file}")


def _split(values: tuple[str, ...]) -> list[str]:
    return [unit for value in values for unit in value.split(",")]


def _load_filter(path: str | None) -> ClassFilter | None:
    return ClassFilter.from_file(path) if path else None


# Alias for registration
background_candidates = background_candidates_cmd
