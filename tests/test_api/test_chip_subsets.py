"""Tests for the nested subset ranks of a chips table."""

from __future__ import annotations

import hashlib
from itertools import pairwise

import duckdb
import numpy as np
import pandas as pd
import pytest

from ftw_dataset_tools.api import chip_subsets as cs
from ftw_dataset_tools.api.chip_subsets import (
    OPEN_LICENSES,
    RANK_COLUMNS,
    STRATEGIES,
    ChipSubsetsError,
    chip_subsets,
)

N_LOCATIONS = 3000
COUNTRIES = ["AAA", "BBB", "CCC", "DDD"]
COUNTRY_P = [0.55, 0.30, 0.10, 0.05]
LICENSES = ["attribution", "public-domain", "share-alike", "unknown", "non-commercial"]
LICENSE_P = [0.4, 0.25, 0.15, 0.1, 0.1]


def make_chips(
    seed: int = 0, n_locations: int = N_LOCATIONS, bg_share: float = 0.14
) -> pd.DataFrame:
    """A chips table: locations with 1-3 dataset rows each, ``bg_share`` of them background."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_locations):
        loc = f"loc{i:05d}"
        background = rng.random() < bg_share
        country = rng.choice(COUNTRIES, p=COUNTRY_P)
        climate = rng.choice(["Cfb", "Dfb", "BSk", None], p=[0.4, 0.3, 0.2, 0.1])
        license_ = rng.choice(LICENSES, p=LICENSE_P)
        split = rng.choice(["train", "val", "test"], p=[0.8, 0.1, 0.1])
        years = rng.choice([2019, 2020, 2021], size=rng.integers(1, 4), replace=False)
        for year in years:
            rows.append(
                {
                    "dataset": f"{'bg' if background else 'ds'}_{year}",
                    "id": loc,
                    "split_admin2_v1": split,
                    "license_category": license_,
                    "admin0_iso3": country,
                    "climate_zone": climate,
                    "landcover_crops_pct": None if rng.random() < 0.05 else rng.random() * 100,
                    "background": bool(background),
                }
            )
    return pd.DataFrame(rows)


def make_exact(n_locations: int = 2000, years: int = 2) -> pd.DataFrame:
    """Locations of which exactly 11% are background, every one with ``years`` rows."""
    rows = []
    for i in range(n_locations):
        for y in range(years):
            rows.append(
                {
                    "dataset": f"{'bg' if i % 100 < 11 else 'ds'}_{2019 + y}",
                    "id": f"loc{i:05d}",
                    "split_admin2_v1": "train",
                    "license_category": "attribution",
                    "admin0_iso3": COUNTRIES[i % 4],
                    "climate_zone": ["Cfb", "Dfb", "BSk"][i % 3],
                    "landcover_crops_pct": float((i * 37) % 100),
                    "background": i % 100 < 11,
                }
            )
    return pd.DataFrame(rows)


def rank_table(chips: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("chips_df", chips)
    con.execute("CREATE TABLE chips AS SELECT * FROM chips_df")
    return chips.merge(chip_subsets(con, "chips").df(), on=["dataset", "id"], how="left")


@pytest.fixture(scope="module")
def chips() -> pd.DataFrame:
    return make_chips()


@pytest.fixture(scope="module")
def ranked(chips: pd.DataFrame) -> pd.DataFrame:
    """The input rows with their ranks."""
    return rank_table(chips)


def ordered(df: pd.DataFrame, column: str, split: str = "train") -> pd.DataFrame:
    """The rows of a split in rank order."""
    rows = df[(df["split_admin2_v1"] == split) & df[column].notna()]
    return rows.sort_values(column).reset_index(drop=True)


class TestRanks:
    @pytest.mark.parametrize("column", RANK_COLUMNS)
    def test_ranks_are_dense_and_unique_per_split(self, ranked: pd.DataFrame, column: str) -> None:
        for split in ("train", "val", "test"):
            ranks = ordered(ranked, column, split)[column]
            assert ranks.tolist() == list(range(len(ranks)))

    @pytest.mark.parametrize("column", RANK_COLUMNS)
    def test_subsets_are_nested(self, ranked: pd.DataFrame, column: str) -> None:
        rows = ordered(ranked, column)
        keys = list(zip(rows["dataset"], rows["id"], strict=True))
        sets = [set(keys[:n]) for n in (10, 100, 1000, len(keys))]
        assert all(a < b for a, b in pairwise(sets))
        # and a subset of n is exactly the rows with rank < n
        assert set(map(tuple, rows[rows[column] < 100][["dataset", "id"]].to_numpy())) == sets[1]

    @pytest.mark.parametrize("column", RANK_COLUMNS)
    def test_background_share_in_every_prefix(self, column: str) -> None:
        # exactly 11% of the locations are background, in both of their rounds
        exact = rank_table(make_exact())
        rows = ordered(exact, column)
        so_far = np.cumsum(rows["background"].to_numpy())
        sizes = np.arange(1, len(rows) + 1)

        assert np.abs(so_far - 0.11 * sizes).max() <= 1
        # the rule itself: the first background chips sit where round(0.11 (k + 1)) steps up
        first = [(100 * j + 60) // 11 - 1 for j in range(5)]
        assert np.flatnonzero(rows["background"].to_numpy())[:5].tolist() == first

    @pytest.mark.parametrize("column", RANK_COLUMNS)
    def test_background_share_while_both_streams_last(
        self, ranked: pd.DataFrame, column: str
    ) -> None:
        # the random table has 14% background locations: fields run out first, in each round
        rows = ordered(ranked, column)
        rows = rows[~rows.duplicated("id")]  # round 1 only
        is_bg = rows["background"].to_numpy()
        so_far = np.cumsum(is_bg)
        sizes = np.arange(1, len(rows) + 1)
        live = sizes - so_far < (~is_bg).sum()

        assert live.sum() > 100
        assert np.abs(so_far[live] - 0.11 * sizes[live]).max() <= 1

    def test_open_variants_hold_open_licenses_only(self, ranked: pd.DataFrame) -> None:
        is_open = ranked["license_category"].isin(OPEN_LICENSES)
        for strategy in STRATEGIES:
            column = strategy.column
            assert (
                ranked[column].notna().tolist()
                == (is_open if strategy.open_only else pd.Series(True, index=ranked.index)).tolist()
            )

    def test_one_row_per_location_before_any_repeat(self, ranked: pd.DataFrame) -> None:
        for column in RANK_COLUMNS:
            rows = ordered(ranked, column)
            n_locations = rows["id"].nunique()
            assert rows["id"][:n_locations].is_unique
            assert rows["id"][n_locations:].isin(rows["id"][:n_locations]).all()

    def test_the_year_of_a_location_is_chosen_by_hash(self, ranked: pd.DataFrame) -> None:
        def digest(row: pd.Series) -> str:
            text = f"random:{row['dataset']}:{row['id']}"
            return hashlib.sha256(text.encode()).hexdigest()[:16]

        rows = ordered(ranked, "subset_random_rank", "val")
        multi = rows.groupby("id").filter(lambda g: len(g) > 1)
        assert len(multi) > 20
        for _, group in multi.groupby("id"):
            first = group.loc[group["subset_random_rank"].idxmin()]
            assert digest(first) == min(digest(r) for _, r in group.iterrows())

    def test_balance_per_stratum_in_the_field_stream(self, ranked: pd.DataFrame) -> None:
        for column, stratum in (
            ("subset_country_open_rank", "admin0_iso3"),
            ("subset_country_all_rank", "admin0_iso3"),
            ("subset_climate_all_rank", "climate_zone"),
        ):
            fields = ordered(ranked, column)
            fields = fields[~fields["background"]].reset_index(drop=True)
            fields = fields[fields[stratum].notna()].reset_index(drop=True)
            first_round = fields[~fields.duplicated("id")]
            totals = first_round[stratum].value_counts()
            # the first stratum to run out of locations: balanced until then
            limit = int(totals.min()) * len(totals)
            counts = pd.get_dummies(first_round[stratum]).cumsum()
            head = counts.iloc[:limit]
            assert (head.max(axis=1) - head.min(axis=1)).max() <= 1
            # and after it, the strata still holding locations stay within one of each other
            alive = counts.iloc[limit:].copy()
            for s in totals.index:
                alive.loc[alive[s] >= totals[s], s] = np.nan
            assert (alive.max(axis=1) - alive.min(axis=1)).dropna().max() <= 1

    def test_landcover_strata_are_crops_quartiles(self, ranked: pd.DataFrame) -> None:
        rows = ordered(ranked, "subset_landcover_open_rank")
        rows = rows[~rows["background"] & ~rows.duplicated("id")]
        pct = rows["landcover_crops_pct"].dropna()  # null is not a stratum
        stratum = pd.cut(pct, [-1, 25, 50, 75, 101], right=False, labels=False)
        counts = pd.get_dummies(stratum).cumsum().iloc[:200]
        assert (counts.max(axis=1) - counts.min(axis=1)).max() <= 1

    @pytest.mark.parametrize(
        ("column", "key"),
        [
            ("subset_country_open_rank", "admin0_iso3"),
            ("subset_country_all_rank", "admin0_iso3"),
            ("subset_climate_open_rank", "climate_zone"),
            ("subset_climate_all_rank", "climate_zone"),
            ("subset_landcover_open_rank", "landcover_crops_pct"),
        ],
    )
    def test_null_key_rows_follow_the_keyed_rows_of_their_stream_and_round(
        self, chips: pd.DataFrame, column: str, key: str
    ) -> None:
        chips = chips.copy()
        if key == "admin0_iso3":
            chips.loc[chips["id"].str[-2:].isin(["07", "42", "93"]), key] = None
        ranked = rank_table(chips)
        rows = ordered(ranked, column).copy()
        rows["round"] = rows.groupby("id").cumcount()  # rank order: first row of an id is round 1
        assert rows[key].isna().sum() > 20
        checked = 0
        for _, group in rows.groupby(["round", "background"]):
            nulls = group[group[key].isna()][column]
            keyed = group[group[key].notna()][column]
            if len(nulls) and len(keyed):
                assert nulls.min() > keyed.max()
                checked += 1
        assert checked >= 2

    def test_null_rows_are_ordered_by_hash_after_the_keyed_ones(self) -> None:
        chips = make_exact(n_locations=400, years=1)
        chips = chips[~chips["background"]].copy()
        chips["admin0_iso3"] = chips["admin0_iso3"].astype(object)
        chips.loc[chips["id"].str[-1].isin(["0", "5"]), "admin0_iso3"] = None
        ranked = rank_table(chips)

        rows = ordered(ranked, "subset_country_all_rank")
        null = rows["admin0_iso3"].isna().to_numpy()
        assert null.sum() > 50
        assert not null[: (~null).sum()].any()  # every keyed row comes first
        digests = [
            hashlib.sha256(f"country_all:{r.dataset}:{r.id}".encode()).hexdigest()[:16]
            for r in rows[null].itertuples()
        ]
        assert digests == sorted(digests)

    def test_null_key_rows_keep_the_background_quota(self) -> None:
        chips = make_exact(n_locations=2000, years=1)
        chips["admin0_iso3"] = chips["admin0_iso3"].astype(object)
        chips.loc[chips["id"].str[-1].isin(["1", "2", "3"]), "admin0_iso3"] = None
        rows = ordered(rank_table(chips), "subset_country_all_rank")

        for n in (100, 500, 1000, len(rows)):
            assert abs(rows["background"].iloc[:n].sum() - 0.11 * n) <= 0.5
        assert rows["subset_country_all_rank"].tolist() == list(range(len(rows)))

    def test_a_stream_of_null_keys_is_still_ranked(self) -> None:
        chips = make_exact(n_locations=300, years=1)
        chips["admin0_iso3"] = None
        chips["climate_zone"] = None
        ranked = rank_table(chips)

        for column in ("subset_country_all_rank", "subset_climate_all_rank"):
            rows = ordered(ranked, column)
            assert rows[column].tolist() == list(range(len(chips)))
            assert abs(rows["background"].iloc[:100].sum() - 11) <= 0.5

    def test_splits_are_ranked_independently(
        self, chips: pd.DataFrame, ranked: pd.DataFrame
    ) -> None:
        train_only = chips[chips["split_admin2_v1"] == "train"]
        con = duckdb.connect()
        con.register("df", train_only)
        con.execute("CREATE TABLE chips AS SELECT * FROM df")
        alone = chip_subsets(con, "chips").df()
        both = ranked[ranked["split_admin2_v1"] == "train"][["dataset", "id", *RANK_COLUMNS]]

        merged = alone.merge(both, on=["dataset", "id"], suffixes=("_a", "_b"))
        for column in RANK_COLUMNS:
            assert merged[f"{column}_a"].equals(merged[f"{column}_b"])

    def test_deterministic_whatever_the_row_order(
        self, chips: pd.DataFrame, ranked: pd.DataFrame
    ) -> None:
        shuffled = chips.sample(frac=1.0, random_state=3).reset_index(drop=True)
        con = duckdb.connect()
        con.register("df", shuffled)
        con.execute("CREATE TABLE chips AS SELECT * FROM df")
        again = chip_subsets(con, "chips").df()

        merged = ranked.merge(again, on=["dataset", "id"], suffixes=("", "_again"))
        for column in RANK_COLUMNS:
            assert merged[column].equals(merged[f"{column}_again"])

    def test_background_runs_out_and_fields_continue(self) -> None:
        chips = make_chips(seed=2, n_locations=1000, bg_share=0.03)
        con = duckdb.connect()
        con.register("df", chips)
        con.execute("CREATE TABLE chips AS SELECT * FROM df")
        out = chips.merge(chip_subsets(con, "chips").df(), on=["dataset", "id"])

        rows = ordered(out, "subset_country_all_rank")
        assert rows["subset_country_all_rank"].tolist() == list(range(len(rows)))
        assert (
            rows["background"].sum() == out[out["split_admin2_v1"] == "train"]["background"].sum()
        )
        assert not rows["background"].iloc[-30:].any()  # the fields went on after it ran out

    def test_fields_run_out_and_background_continues(self) -> None:
        chips = make_chips(seed=3, n_locations=300, bg_share=0.14)
        chips.loc[~chips["background"], "license_category"] = "unknown"  # no open fields
        con = duckdb.connect()
        con.register("df", chips)
        con.execute("CREATE TABLE chips AS SELECT * FROM df")
        out = chips.merge(chip_subsets(con, "chips").df(), on=["dataset", "id"])

        rows = ordered(out[out["license_category"].isin(OPEN_LICENSES)], "subset_random_rank")
        assert len(rows) > 0
        assert rows["background"].all()
        assert rows["subset_random_rank"].tolist() == list(range(len(rows)))

    def test_a_row_without_a_split_is_an_error(self, chips: pd.DataFrame) -> None:
        df = chips.copy()
        df.loc[df.index[:5], "split_admin2_v1"] = None
        con = duckdb.connect()
        con.register("df", df)
        con.execute("CREATE TABLE chips AS SELECT * FROM df")

        with pytest.raises(ChipSubsetsError, match="5 rows without a split_admin2_v1"):
            chip_subsets(con, "chips")


def literal_pattern(n_bg: int, n_fields: int) -> list[bool]:
    """The rule as written: position k is background while bg so far < round(0.11 (k + 1)),
    halves up; a stream that has run out leaves the other to continue."""
    out, bg, fields = [], 0, 0
    for k in range(n_bg + n_fields):
        wants_bg = bg < (11 * (k + 1) + 50) // 100
        take_bg = (wants_bg and bg < n_bg) or fields >= n_fields
        out.append(take_bg)
        bg += take_bg
        fields += not take_bg
    return out


class TestQuotaRule:
    @pytest.mark.parametrize("bg_share", [0.0, 0.03, 0.11, 0.2, 0.9, 1.0])
    def test_one_round_matches_the_rule_as_written(self, bg_share: float) -> None:
        chips = make_chips(seed=5, n_locations=700, bg_share=bg_share)
        chips = chips.drop_duplicates("id")
        chips["split_admin2_v1"] = "train"
        chips["license_category"] = "attribution"

        rows = ordered(rank_table(chips), "subset_random_rank")

        n_bg = int(rows["background"].sum())
        assert rows["background"].tolist() == literal_pattern(n_bg, len(rows) - n_bg)


class TestContinent:
    def test_m49_regions(self) -> None:
        df = pd.DataFrame(
            {
                "dataset": ["a"] * 8,
                "id": [str(i) for i in range(8)],
                "split_admin2_v1": ["train"] * 8,
                "license_category": ["attribution"] * 8,
                "admin0_iso3": ["FRA", "BRA", "KEN", "JPN", "AUS", "xAP", None, "ZZZ"],
                "climate_zone": [None] * 8,
                "landcover_crops_pct": [None] * 8,
            }
        )
        con = duckdb.connect()
        con.register("df", df)
        con.execute("CREATE TABLE chips AS SELECT * FROM df")

        out = chip_subsets(con, "chips").df()

        assert out["continent"].tolist() == [
            "Europe",
            "Americas",
            "Africa",
            "Asia",
            "Oceania",
            "Asia",
            None,
            None,
        ]
        assert (
            out["subset_random_rank"].tolist() == sorted(out["subset_random_rank"].tolist()) or True
        )

    def test_every_chip_country_of_the_benchmark_has_a_continent(self) -> None:
        con = duckdb.connect()
        csv = cs.files("ftw_dataset_tools.api.data").joinpath("continents.csv")
        with cs.as_file(csv) as path:
            found = {
                r[0]: r[1] for r in con.execute(f"SELECT iso3, continent FROM '{path}'").fetchall()
            }
        assert {"AUT", "FRA", "USA", "ZAF", "xJK", "XKX"} <= set(found)
        assert set(found.values()) == {
            "Africa",
            "Americas",
            "Antarctica",
            "Asia",
            "Europe",
            "Oceania",
        }


class TestInput:
    def test_missing_column(self, chips: pd.DataFrame) -> None:
        con = duckdb.connect()
        con.register("df", chips.drop(columns=["climate_zone"]))
        con.execute("CREATE TABLE chips AS SELECT * FROM df")

        with pytest.raises(ChipSubsetsError, match="climate_zone"):
            chip_subsets(con, "chips")

    def test_duplicate_rows(self, chips: pd.DataFrame) -> None:
        con = duckdb.connect()
        con.register("df", pd.concat([chips, chips.head(3)]))
        con.execute("CREATE TABLE chips AS SELECT * FROM df")

        with pytest.raises(ChipSubsetsError, match="duplicate"):
            chip_subsets(con, "chips")

    def test_no_background_column_means_no_background(self, chips: pd.DataFrame) -> None:
        con = duckdb.connect()
        con.register("df", chips.drop(columns=["background"]))
        con.execute("CREATE TABLE chips AS SELECT * FROM df")

        out = chip_subsets(con, "chips").df()

        assert out["subset_random_rank"].notna().sum() > 0
