"""CLI command for the field count, coverage and size statistics of every chip."""

import click

from ftw_dataset_tools.api import chips_field_stats as api


@click.command("chips-field-stats")
@click.argument("chips_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--fields-dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help=(
        "Where the datasets' fields files are: <dir>/<group>/<dataset>/, <dir>/<dataset>/ "
        "(a build's staging folder) or <dir>/, as <dataset>_fields_filtered.parquet "
        "(preferred: the file the masks were burned from) or <dataset>_fields.parquet. "
        "Not needed for background datasets."
    ),
)
@click.option(
    "--dataset",
    "datasets",
    multiple=True,
    help="Only this dataset of the table; repeat for several.",
)
@click.option("--id-col", default="id", show_default=True, help="Chip id column.")
@click.option("--dataset-col", default="dataset", show_default=True, help="Dataset column.")
@click.option(
    "--known",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "A chips table that already has field_count (the published root table): "
        "the chips it has a count for are skipped."
    ),
)
@click.option(
    "--threads",
    type=click.IntRange(min=1),
    default=None,
    help="DuckDB threads (default: all cores).",
)
@click.option(
    "--resume/--no-resume",
    default=True,
    show_default=True,
    help="Reuse the datasets an earlier run into OUTPUT_FILE finished.",
)
def chips_field_stats_cmd(
    chips_file: str,
    output_file: str,
    fields_dir: str | None,
    datasets: tuple[str, ...],
    id_col: str,
    dataset_col: str,
    known: str | None,
    threads: int | None,
    resume: bool,
) -> None:
    """Write the field count, coverage and field size statistics of every chip.

    For each (dataset, id) in CHIPS_FILE, such as a benchmark catalog's root chips table,
    reads the dataset's fields file and writes to OUTPUT_FILE: field_count (fields
    overlapping the chip by at least 1 m2), field_coverage_pct (union of the fields within
    the chip, in percent of its area), field_area_mean_m2 / _p25_m2 / _median_m2 / _p75_m2
    (the FULL area of those fields in m2, not clipped to the chip) and field_area_hist_ha (10
    counts of the full areas, edges in the file's metadata). Areas are computed in an
    equal-area projection. Background and field-free chips get 0, 0, nulls and zeros. The
    counts of a presence-only dataset are lower bounds.

    Finished datasets are kept in OUTPUT_FILE.parts/ until the run completes, so an
    interrupted run picks up where it stopped.

    \b
    CHIPS_FILE: Chips (Geo)Parquet in EPSG:4326 with dataset, id and geometry
    OUTPUT_FILE: Parquet to write, keyed by (dataset, id)

    \b
    Examples:
        ftwd chips-field-stats chips.parquet work/field_stats.parquet --fields-dir staging
        ftwd chips-field-stats chips.parquet fs.parquet --fields-dir staging --dataset at_2021
    """
    try:
        result = api.chips_field_stats(
            chips_file,
            output_file,
            fields_dir=fields_dir,
            datasets=list(datasets) or None,
            id_col=id_col,
            dataset_col=dataset_col,
            known_file=known,
            threads=threads,
            resume=resume,
        )
    except (api.ChipFieldStatsError, OSError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(
        f"{result.chips_with_fields:,} of {result.chips_total:,} chips hold fields "
        f"({result.datasets} datasets, {result.datasets_resumed} resumed)"
    )
    click.echo(click.style("Done!", fg="green"))


# Alias for registration
chips_field_stats = chips_field_stats_cmd
