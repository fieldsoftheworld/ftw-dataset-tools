"""CLI command for selecting a source's background chips from its candidates."""

from pathlib import Path

import click

from ftw_dataset_tools.api import background_sample
from ftw_dataset_tools.api.background import BackgroundError


@click.command("select-background")
@click.option(
    "--candidates",
    "candidates",
    type=(str, int, click.Path(exists=True, dir_okay=False), click.IntRange(min=0)),
    multiple=True,
    required=True,
    metavar="DATASET YEAR FILE CHIPS",
    help=(
        "A dataset of the source: its name, year, candidates file and chip count. "
        "Repeat for each year of the source."
    ),
)
@click.option(
    "-o",
    "--output",
    "output_file",
    type=click.Path(dir_okay=False),
    required=True,
    help="GeoParquet of the selected chips to write.",
)
@click.option(
    "--target-fraction",
    type=click.FloatRange(min=0, max=1, min_open=True),
    default=background_sample.DEFAULT_TARGET_FRACTION,
    show_default=True,
    help="Background chips per dataset, as a share of its chips.",
)
@click.option(
    "--exclude",
    "exclude_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "Parquet or CSV of chip ids to leave out (chips of other datasets): column id, "
        "and year to leave an id out in that year only."
    ),
)
def select_background_cmd(
    candidates: tuple[tuple[str, int, str, int], ...],
    output_file: str,
    target_fraction: float,
    exclude_file: str | None,
) -> None:
    """Select the background chips of one source from its candidates.

    Each cell gets one of the source's years by a hash of its id. Each year
    then takes land cells, then coastal, then ocean (no more ocean than land
    and coastal together), up to --target-fraction of its chips. Reruns pick
    the same cells.

    \b
    Example:
        ftwd select-background \\
            --candidates at_2022 2022 at_2022_background.parquet 14628 \\
            --candidates at_2023 2023 at_2023_background.parquet 14901 \\
            --exclude other_chips.parquet -o at_background.parquet
    """
    datasets = [
        background_sample.DatasetCandidates(name, year, Path(path), chips)
        for name, year, path, chips in candidates
    ]
    try:
        exclude = background_sample.read_exclude_file(exclude_file) if exclude_file else None
        result = background_sample.select_background(
            datasets, output_file, target_fraction=target_fraction, exclude=exclude
        )
    except BackgroundError as err:
        raise click.ClickException(str(err)) from err
    for selection in result.datasets:
        click.echo(background_sample.selection_summary(selection))
    click.echo(f"Wrote {result.total:,} background chips to {result.output_path}")


# Alias for registration
select_background = select_background_cmd
