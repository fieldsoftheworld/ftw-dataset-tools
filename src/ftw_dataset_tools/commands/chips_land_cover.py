"""CLI command for the land cover of every (id, year) in a chips table."""

import click

from ftw_dataset_tools.api import land_cover_table
from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS


@click.command("chips-land-cover")
@click.argument("chips_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option("--id-col", default="id", show_default=True, help="Chip id column.")
@click.option("--year-col", default="year", show_default=True, help="Year column.")
@click.option(
    "--dataset-col",
    default="dataset",
    show_default=True,
    help="Dataset column; without a year column, the year is its trailing _YYYY.",
)
@click.option(
    "--workers",
    type=click.IntRange(1, MAX_WORKERS),
    default=land_cover_table.DEFAULT_WORKERS,
    show_default=True,
    help="Read tasks run at once.",
)
@click.option(
    "--max-failed-tasks",
    type=click.IntRange(min=1),
    default=land_cover_table.MAX_FAILED_TASKS,
    show_default=True,
    help=(
        "Stop after read tasks on this many different IO maps in a row read no chip "
        "(an outage); rerun to resume."
    ),
)
@click.option(
    "--resume/--no-resume",
    default=True,
    show_default=True,
    help="Skip the keys an earlier run into OUTPUT_FILE finished.",
)
@click.option(
    "--known",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "A chips table that already has landcover_* columns (the published root table): "
        "the chip years it has values for are skipped, so only new chips are read."
    ),
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False),
    default=None,
    help=(
        "Download the IO maps the run needs to this folder first and read the local copies. "
        "Faster than remote reads for a large table; maps already there are reused."
    ),
)
def chips_land_cover_cmd(
    chips_file: str,
    output_file: str,
    id_col: str,
    year_col: str,
    dataset_col: str,
    workers: int,
    max_failed_tasks: int,
    resume: bool,
    known: str | None,
    cache_dir: str | None,
) -> None:
    """Write the Impact Observatory land cover of every chip and year in a chips table.

    For each distinct (id, year) in CHIPS_FILE, such as a benchmark catalog's root chips
    table, counts the 10 m IO land-cover pixels inside the chip in the IO map for that
    year (or the nearest year, with landcover_year_exact = false), and writes one row to
    OUTPUT_FILE with each class's share of the valid pixels (landcover_<class>_pct),
    landcover_nodata_pct and landcover_dominant. Rasters are read remotely from
    Microsoft Planetary Computer.

    Finished rows are kept in OUTPUT_FILE.parts/ until the run completes, so an
    interrupted run picks up where it stopped. Chips that cannot be read are listed in
    <OUTPUT_FILE stem>_failures.parquet; rerun the command to retry them.

    \b
    CHIPS_FILE: Chips (Geo)Parquet in EPSG:4326 with id, geometry and year (or dataset)
    OUTPUT_FILE: Parquet to write, keyed by (id, year)

    \b
    Examples:
        ftwd chips-land-cover staging/chips/chips.parquet work/chips_land_cover.parquet
        ftwd chips-land-cover chips.parquet lc.parquet --workers 32 --no-resume
    """
    with click.progressbar(length=1, label="Chip years") as bar:

        def progress(done: int, total: int) -> None:
            bar.length = max(total, 1)
            bar.update(done - bar.pos)

        try:
            result = land_cover_table.land_cover_table(
                chips_file,
                output_file,
                id_col=id_col,
                year_col=year_col,
                dataset_col=dataset_col,
                workers=workers,
                resume=resume,
                known_file=known,
                cache_dir=cache_dir,
                max_failed_tasks=max_failed_tasks,
                on_progress=progress,
            )
        except (land_cover_table.LandCoverTableError, OSError) as err:
            raise click.ClickException(str(err)) from err

    if result.failures:
        raise click.ClickException(
            f"{result.failures:,} chip years could not be read (see {result.failures_path}); "
            "rerun the same command to retry them"
        )
    click.echo(click.style("Done!", fg="green"))


# Alias for registration
chips_land_cover = chips_land_cover_cmd
