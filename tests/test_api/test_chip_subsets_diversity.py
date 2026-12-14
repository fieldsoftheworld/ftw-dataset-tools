"""Tests for the diversity rank of chip_subsets (aef_cluster as the stratum)."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from ftw_dataset_tools.api import chip_subsets as cs
from ftw_dataset_tools.api.chip_subsets import DIVERSITY, DIVERSITY_COLUMN, chip_subsets
from tests.test_api.test_chip_subsets import make_chips, ordered, rank_table

N_CLUSTERS = 6


def with_clusters(chips: pd.DataFrame, *, garbage_elsewhere: bool = False) -> pd.DataFrame:
    """Chips with ``aef_cluster`` on each location's round-1 row (the others null or garbage)."""
    con = duckdb.connect()
    con.register("t", chips)
    con.execute("CREATE VIEW src AS SELECT * FROM t")
    first = {tuple(r[:2]) for r in cs.round_one_rows(con, "src").fetchall()}
    out = chips.copy()
    rng = np.random.default_rng(3)
    clusters = []
    cluster_of = {}
    for ident in out["id"].unique():
        cluster_of[ident] = int(rng.integers(0, N_CLUSTERS))
    for ds, ident in zip(out["dataset"], out["id"], strict=True):
        if (ds, ident) in first:
            clusters.append(cluster_of[ident])
        else:
            clusters.append(int(rng.integers(0, N_CLUSTERS)) if garbage_elsewhere else None)
    out["aef_cluster"] = pd.array(clusters, dtype="Int64")
    return out


def test_no_diversity_column_without_aef_cluster() -> None:
    ranked = rank_table(make_chips(n_locations=200))

    assert DIVERSITY_COLUMN not in ranked.columns
    assert [c for c in ranked.columns if c.startswith("subset_")] == list(cs.RANK_COLUMNS)


def test_diversity_rank_is_added_when_the_table_has_clusters() -> None:
    ranked = rank_table(with_clusters(make_chips(n_locations=300)))

    assert DIVERSITY_COLUMN in ranked.columns
    for column in cs.RANK_COLUMNS:
        assert column in ranked.columns


def test_other_ranks_do_not_depend_on_the_clusters() -> None:
    chips = make_chips(n_locations=400)
    plain = rank_table(chips)
    clustered = rank_table(with_clusters(chips))

    for column in cs.RANK_COLUMNS:
        pd.testing.assert_series_equal(plain[column], clustered[column])


def test_repeat_years_inherit_the_cluster_of_the_round_one_row() -> None:
    chips = make_chips(n_locations=600)
    null_elsewhere = rank_table(with_clusters(chips))
    garbage_elsewhere = rank_table(with_clusters(chips, garbage_elsewhere=True))

    pd.testing.assert_series_equal(
        null_elsewhere[DIVERSITY_COLUMN], garbage_elsewhere[DIVERSITY_COLUMN]
    )
    assert null_elsewhere.groupby("id")["dataset"].count().max() > 1


def test_the_open_pool_is_ranked_and_the_rest_is_null() -> None:
    ranked = rank_table(with_clusters(make_chips(n_locations=400)))
    is_open = ranked["license_category"].isin(cs.OPEN_LICENSES)

    assert ranked[DIVERSITY_COLUMN].notna().tolist() == is_open.tolist()
    assert DIVERSITY.open_only


def test_clusters_are_balanced_in_every_prefix_until_one_runs_out() -> None:
    ranked = rank_table(with_clusters(make_chips(n_locations=3000, bg_share=0.0)))
    rows = ordered(ranked, DIVERSITY_COLUMN)
    first = rows[~rows.duplicated("id")].reset_index(drop=True)
    first = first.assign(cluster=lambda d: d["aef_cluster"].astype(int))
    totals = first["cluster"].value_counts()

    counts = pd.get_dummies(first["cluster"]).cumsum()
    limit = int(totals.min()) * len(totals)
    head = counts.iloc[:limit]
    assert limit > 300
    assert (head.max(axis=1) - head.min(axis=1)).max() <= 1


def test_rows_without_a_cluster_come_after_every_clustered_row_of_their_round() -> None:
    chips = with_clusters(make_chips(n_locations=800, bg_share=0.0))
    chips.loc[chips["id"].isin(chips["id"].unique()[::4]), "aef_cluster"] = pd.NA
    ranked = rank_table(chips)
    rows = ordered(ranked, DIVERSITY_COLUMN)
    first = rows[~rows.duplicated("id")]
    # a location's stratum is its round-1 row's cluster: those without one are last in round 1
    missing = first["aef_cluster"].isna().to_numpy()

    assert missing.sum() > 50
    assert not missing[: (~missing).sum()].any()
    assert missing[(~missing).sum() :].all()


def test_ranks_do_not_depend_on_row_order() -> None:
    chips = with_clusters(make_chips(n_locations=500))
    a = rank_table(chips).sort_values(["dataset", "id"]).reset_index(drop=True)
    b = rank_table(chips.sample(frac=1, random_state=1)).sort_values(["dataset", "id"])

    pd.testing.assert_series_equal(a[DIVERSITY_COLUMN], b[DIVERSITY_COLUMN].reset_index(drop=True))


def test_background_share_holds_for_the_diversity_rank() -> None:
    from tests.test_api.test_chip_subsets import make_exact

    chips = make_exact()
    chips["aef_cluster"] = (chips["id"].str[3:].astype(int) % N_CLUSTERS).astype("Int64")
    rows = ordered(rank_table(chips), DIVERSITY_COLUMN)
    so_far = np.cumsum(rows["background"].to_numpy())
    sizes = np.arange(1, len(rows) + 1)

    assert np.abs(so_far - 0.11 * sizes).max() <= 1


def test_round_one_rows_are_the_rows_ranked_first_for_diversity() -> None:
    chips = with_clusters(make_chips(n_locations=500))
    con = duckdb.connect()
    con.register("t", chips)
    con.execute("CREATE TABLE src AS SELECT * FROM t")
    ranks = chip_subsets(con, "src").df()
    ranked = chips.merge(ranks, on=["dataset", "id"])
    first = {tuple(r[:2]) for r in cs.round_one_rows(con, "src").fetchall()}
    n_by_split = ranked[ranked[DIVERSITY_COLUMN].notna()].groupby("split_admin2_v1")["id"].nunique()
    seen = {
        (d, i)
        for d, i, rank, split in zip(
            ranked["dataset"],
            ranked["id"],
            ranked[DIVERSITY_COLUMN],
            ranked["split_admin2_v1"],
            strict=True,
        )
        if pd.notna(rank) and rank < n_by_split[split]
    }

    assert seen == first
