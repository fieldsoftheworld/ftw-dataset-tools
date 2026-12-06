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
        "Repeat for each dataset of the source."
    ),
)
@click.option(
    "--coverage",
    "coverage",
    type=(str, click.Path(exists=True, dir_okay=False)),
    multiple=True,
    metavar="DATASET FILE",
    help=(
        "The cells of a dataset's region (background-candidates --region-cells), when "
        "the datasets of the source have different regions: a cell then gets a year "
        "only from the datasets that cover it. Datasets without one cover every cell."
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
    default=None,
    help=(
        "Cap background chips per dataset at this share of its chips. Without it every "
        "candidate is taken: there is no default share, as it is to be decided by an "
        "experiment."
    ),
)
@click.option(
    "--exclude",
    "exclude_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "Parquet or CSV of chip ids to leave out: column id, and year to leave an id out "
        "in that year only. Keep it committed: chips of other datasets, chips rejected "
        "in review and dropped stale chips go here so no later run picks them."
    ),
)
@click.option(
    "--previous",
    "previous_file",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "The previous selection (this command's earlier output). Its chips are kept as "
        "they are; new picks never repeat its ids."
    ),
)
@click.option(
    "--drop-stale",
    is_flag=True,
    default=False,
    help="Leave out previous chips that are no longer candidates or are now excluded.",
)
def select_background_cmd(
    candidates: tuple[tuple[str, int, str, int], ...],
    coverage: tuple[tuple[str, str], ...],
    output_file: str,
    target_fraction: float | None,
    exclude_file: str | None,
    previous_file: str | None,
    drop_stale: bool,
) -> None:
    """Select the background chips of one source from its candidates.

    Each cell gets one of the source's years by a hash of its id (with
    --coverage, one of the years of the datasets covering it). A cell any
    covering dataset has a field in, in any year, is left out. Each dataset
    then takes land cells, then coastal, then ocean (no more ocean than land
    and coastal together): all of them, or up to --target-fraction of its
    chips. There is no default share; it is to be decided by an experiment.
    Reruns pick the same cells.

    With --previous the selection is frozen: every previous chip is kept with
    its year, and new picks (a new year, or a top-up) come only from other
    cells. Previous chips that are no longer candidates or are now excluded
    are listed as needing a decision and kept, unless --drop-stale. Add the
    ids dropped with --drop-stale, and chips rejected in review, to the
    --exclude file so they stay out of later runs.

    \b
    Example:
        ftwd select-background \\
            --candidates at_2022 2022 at_2022_background.parquet 14628 \\
            --candidates at_2023 2023 at_2023_background.parquet 14901 \\
            --exclude other_chips.parquet -o at_background.parquet
    """
    covered = dict(coverage)
    unknown = sorted(set(covered) - {name for name, *_ in candidates})
    if unknown:
        raise click.BadParameter(
            f"no --candidates for {', '.join(unknown)}", param_hint="--coverage"
        )
    datasets = [
        background_sample.DatasetCandidates(
            name, year, Path(path), chips, Path(covered[name]) if name in covered else None
        )
        for name, year, path, chips in candidates
    ]
    try:
        exclude = _read_exclude(exclude_file)
        result = background_sample.select_background(
            datasets,
            output_file,
            target_fraction=target_fraction,
            exclude=exclude,
            previous=previous_file,
            drop_stale=drop_stale,
        )
    except BackgroundError as err:
        raise click.ClickException(str(err)) from err
    for selection in result.datasets:
        click.echo(background_sample.selection_summary(selection))
    _report_decisions(result, drop_stale)
    click.echo(f"Wrote {result.total:,} background chips to {result.output_path}")


def _read_exclude(path: str | None) -> dict | None:
    return background_sample.read_exclude_file(path) if path else None


def _report_decisions(result: background_sample.SelectionResult, drop_stale: bool) -> None:
    action = "left out" if drop_stale else "kept"
    for chip_id, year, reason in result.needs_decision:
        click.echo(f"Needs a decision: {chip_id} ({year}) is {reason}; {action}")
    if drop_stale:
        _list_dropped(result)


def _list_dropped(result: background_sample.SelectionResult) -> None:
    """The dropped ids as exclude-file rows, so they can be added to the committed record."""
    if not result.needs_decision:
        return
    click.echo("Add the ids left out to the --exclude file to keep them out of later runs:")
    for chip_id, year, _ in result.needs_decision:
        click.echo(f"{chip_id},{year}")


# Alias for registration
select_background = select_background_cmd
