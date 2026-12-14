"""CLI command for the continent and nested subset ranks of a chips table."""

import click

from ftw_dataset_tools.api import chip_subsets as api


@click.command("chips-subsets")
@click.argument("chips_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--clusters",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help=(
        "Output of chips-clusters (dataset, id, aef_cluster): adds subset_diversity_open_rank. "
        "A chips table with an aef_cluster column does the same."
    ),
)
def chips_subsets_cmd(chips_file: str, output_file: str, clusters: str | None) -> None:
    """Write the continent and the nested subset ranks of every chip in a chips table.

    For each (dataset, id) in CHIPS_FILE, such as a benchmark catalog's root chips table
    with split_admin2_v1, license_category, admin0_iso3, climate_zone and
    landcover_crops_pct, writes to OUTPUT_FILE the UN M49 continent and six ranks within
    the chip's split: subset_random_rank, subset_country_open_rank, subset_country_all_rank,
    subset_climate_open_rank, subset_climate_all_rank and subset_landcover_open_rank. With
    --clusters (or an aef_cluster column) it adds subset_diversity_open_rank: equal numbers of
    chips per embedding cluster, a location's repeat years taking the cluster of its round-1
    row. The subset of size n of a split is its rows with rank < n; the subsets are nested, hold 11%
    background chips, and one chip per location before any repeat year.

    \b
    CHIPS_FILE: Chips Parquet with the columns above
    OUTPUT_FILE: Parquet to write, keyed by (dataset, id)

    \b
    Example:
        ftwd chips-subsets work/chips.parquet work/chips_subsets.parquet
    """
    try:
        rows = api.write_chip_subsets(chips_file, output_file, clusters)
    except (api.ChipSubsetsError, OSError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"Ranked {rows:,} chips")
    click.echo(click.style("Done!", fg="green"))


# Alias for registration
chips_subsets = chips_subsets_cmd
