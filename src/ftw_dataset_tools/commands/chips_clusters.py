"""CLI command for the k-means clusters of the chip embeddings."""

import click

from ftw_dataset_tools.api import chips_clusters as api


@click.command("chips-clusters")
@click.argument("embeddings_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("chips_file", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_file", type=click.Path(dir_okay=False))
@click.option(
    "--centroids",
    "centroids_file",
    type=click.Path(dir_okay=False),
    default=None,
    help="Where to write the centroids (default: <OUTPUT_FILE stem>_centroids.parquet).",
)
@click.option(
    "--use-centroids",
    "centroids_in",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Assign to the centroids of an earlier run instead of training.",
)
@click.option("--k", type=click.IntRange(min=1), default=api.DEFAULT_K, show_default=True)
@click.option("--seed", type=int, default=api.DEFAULT_SEED, show_default=True)
@click.option("--niter", type=click.IntRange(min=1), default=api.DEFAULT_NITER, show_default=True)
def chips_clusters_cmd(
    embeddings_file: str,
    chips_file: str,
    output_file: str,
    centroids_file: str | None,
    centroids_in: str | None,
    k: int,
    seed: int,
    niter: int,
) -> None:
    """Cluster the chip embeddings: the strata of the diversity subset.

    Unit-normalises aef_mean of EMBEDDINGS_FILE (from chips-embeddings), runs k-means (FAISS,
    fixed seed) on the round-1 rows of the open (public-domain, attribution) train split of
    CHIPS_FILE, and writes to OUTPUT_FILE the nearest centroid, aef_cluster, of every
    embedded row (val, test, other licenses and background too). Rows without an embedding get
    a null cluster. The centroids go to a separate Parquet so the clusters can be
    reproduced with --use-centroids.

    \b
    EMBEDDINGS_FILE: Output of chips-embeddings
    CHIPS_FILE: Chips table with split_admin2_v1 and license_category
    OUTPUT_FILE: Parquet to write, keyed by (dataset, id)

    \b
    Example:
        ftwd chips-clusters work/chips_aef.parquet chips.parquet work/chips_clusters.parquet
    """
    try:
        result = api.chips_clusters(
            embeddings_file,
            chips_file,
            output_file,
            centroids_file=centroids_file,
            centroids_in=centroids_in,
            k=k,
            seed=seed,
            niter=niter,
            on_progress=click.echo,
        )
    except (api.ChipClustersError, OSError) as err:
        raise click.ClickException(str(err)) from err
    click.echo(
        f"Clustered {result.clustered:,} of {result.rows:,} rows into {result.clusters_used:,} "
        f"of {result.k:,} clusters"
    )
    click.echo(click.style("Done!", fg="green"))


# Alias for registration
chips_clusters = chips_clusters_cmd
