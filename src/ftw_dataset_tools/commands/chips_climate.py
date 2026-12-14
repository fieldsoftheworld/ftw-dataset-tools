"""CLI command for the Koppen-Geiger climate zone of every chip in a chips table."""

import click

from ftw_dataset_tools.api import chips_climate as api


@click.command("chips-climate")
@click.argument("chips_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option("--id-col", default="id", show_default=True, help="Chip id column.")
@click.option(
    "--raster",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "The Beck et al. 2023 1991-2020 0.00833 degree map (koppen_geiger_0p00833333.tif). "
        "Without it, the map is downloaded (130 MB archive) to --cache-dir."
    ),
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False),
    default=str(api.DEFAULT_CACHE_DIR),
    show_default=True,
    help="Where the downloaded map is kept and reused.",
)
@click.option(
    "--known",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "A chips table that already has climate_zone (the published root table): "
        "the chips it has a zone for are skipped."
    ),
)
@click.option(
    "--coast-pixels",
    type=click.IntRange(min=0),
    default=api.COAST_PIXELS,
    show_default=True,
    help=(
        "How far (in pixels of about 1 km) from its box a chip with no land pixel may be from "
        "the nearest land and still take its class; 0 turns it off."
    ),
)
def chips_climate_cmd(
    chips_file: str,
    output_file: str,
    id_col: str,
    raster: str | None,
    cache_dir: str,
    known: str | None,
    coast_pixels: int,
) -> None:
    """Write the Koppen-Geiger climate zone of every chip in a chips table.

    For each distinct chip id in CHIPS_FILE, such as a benchmark catalog's root chips
    table, takes the majority Koppen-Geiger class (Beck et al. 2023, CC BY 4.0,
    1991-2020, 1 km) of the land pixels the chip touches, and writes climate_zone
    (e.g. Cfb), climate_zone_code and climate_zone_name to OUTPUT_FILE. A chip on the
    coast with no land pixel gets the nearest one within --coast-pixels (default 10,
    about 10 km); a chip farther out at sea gets nulls.

    \b
    CHIPS_FILE: Chips (Geo)Parquet in EPSG:4326 with id and geometry
    OUTPUT_FILE: Parquet to write, keyed by id

    \b
    Examples:
        ftwd chips-climate staging/chips/chips.parquet work/chips_climate.parquet
        ftwd chips-climate chips.parquet climate.parquet --raster koppen_geiger_0p00833333.tif
    """
    try:
        result = api.chips_climate(
            chips_file,
            output_file,
            raster=raster,
            cache_dir=cache_dir,
            id_col=id_col,
            known_file=known,
            coast_pixels=coast_pixels,
        )
    except (api.ClimateError, OSError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"{result.chips_with_zone:,} of {result.chips_total:,} chips have a climate zone")
    click.echo(click.style("Done!", fg="green"))


# Alias for registration
chips_climate = chips_climate_cmd
