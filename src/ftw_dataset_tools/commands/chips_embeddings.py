"""CLI command for the AlphaEarth embedding of every chip."""

import click

from ftw_dataset_tools.api import chips_embeddings as api
from ftw_dataset_tools.api.source import SourceFetchError


@click.command("chips-embeddings")
@click.argument("chips_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--all-rows",
    is_flag=True,
    help="Embed every row of the chips table, not only the round-1 row of each location.",
)
@click.option(
    "--dataset",
    "datasets",
    multiple=True,
    help="Only this dataset; repeat for several.",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=api.DEFAULT_WORKERS,
    show_default=True,
    help="Threads reading AlphaEarth COGs, shared by all datasets. Each adds up to 1 GB of "
    "block cache, which is limited to half of the machine's memory.",
)
@click.option(
    "--resume/--no-resume",
    default=True,
    show_default=True,
    help="Reuse the datasets an earlier run into OUTPUT_FILE finished.",
)
def chips_embeddings_cmd(
    chips_file: str,
    output_file: str,
    all_rows: bool,
    datasets: tuple[str, ...],
    workers: int,
    resume: bool,
) -> None:
    """Write the AlphaEarth embedding (mean and std over the chip) of every chip.

    For each location of CHIPS_FILE, such as the benchmark's root chips table, reads the
    annual AlphaEarth Foundations embedding of the dataset's year from Source Cooperative and
    writes to OUTPUT_FILE: aef_year, aef_pixels (valid 10 m pixels whose centre is in the
    chip), aef_mean and aef_std (64 float32 each). By default only the round-1 row of each
    location is embedded, the one chip-subsets ranks first for the diversity strategy (open
    licenses; needs split_admin2_v1 and license_category); --all-rows embeds every row.

    AlphaEarth is by Google and Google DeepMind, CC BY 4.0; the output's metadata says so.
    Datasets run concurrently on the same --workers threads. Finished ones are kept in
    OUTPUT_FILE.parts/ until the run completes.

    \b
    CHIPS_FILE: Chips (Geo)Parquet in EPSG:4326 with dataset, id and geometry
    OUTPUT_FILE: Parquet to write, keyed by (dataset, id)

    \b
    Example:
        ftwd chips-embeddings chips.parquet work/chips_aef.parquet --workers 64
    """
    try:
        result = api.chips_embeddings(
            chips_file,
            output_file,
            all_rows=all_rows,
            datasets=list(datasets) or None,
            workers=workers,
            resume=resume,
        )
    except (api.ChipEmbeddingsError, SourceFetchError, OSError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(
        f"Embedded {result.chips:,} chips ({result.chips_with_pixels:,} with pixels; "
        f"{result.datasets} datasets, {result.datasets_resumed} resumed)"
    )
    click.echo(click.style("Done!", fg="green"))


# Alias for registration
chips_embeddings = chips_embeddings_cmd
