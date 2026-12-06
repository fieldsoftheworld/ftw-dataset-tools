"""Tests for selecting background chips from yearly candidates."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from ftw_dataset_tools.api.background import BackgroundError
from ftw_dataset_tools.api.background_sample import (
    DatasetCandidates,
    assigned_year,
    hash_key,
    read_exclude_file,
    select_background,
    selection_summary,
    take,
    target_count,
)

if TYPE_CHECKING:
    from pathlib import Path


def write_candidates(path: Path, classes: dict[str, str]) -> Path:
    """A candidates file: one 0.01 degree cell per id, with the candidate columns."""
    ids = list(classes)
    gpd.GeoDataFrame(
        {
            "id": ids,
            "background_class": [classes[i] for i in ids],
            "land_pct": [100.0 if classes[i] == "land" else 0.0 for i in ids],
            "distance_to_land_km": 0.0,
            "source_polygons": 0,
            "unfiltered_coverage_pct": 0.0,
            "distance_to_field_km": 0.0,
        },
        geometry=[box(k * 0.01, 0, k * 0.01 + 0.01, 0.01) for k in range(len(ids))],
        crs="EPSG:4326",
    ).to_parquet(path)
    return path


def ids(prefix: str, n: int) -> list[str]:
    return [f"ftw-33UXP{prefix}{k:04d}" for k in range(n)]


def selected(path: Path) -> pd.DataFrame:
    return gpd.read_parquet(path)[["id", "source_dataset", "year", "background_class"]]


class TestHashing:
    def test_hash_is_sha256_of_the_salted_id(self) -> None:
        import hashlib

        expected = int.from_bytes(hashlib.sha256(b"s:ftw-1").digest()[:8], "big")
        assert hash_key("ftw-1", "s") == expected

    def test_assigned_year_ignores_the_order_of_years(self) -> None:
        for chip_id in ids("00", 50):
            year = assigned_year(chip_id, [2020, 2018, 2019])
            assert year == assigned_year(chip_id, [2018, 2019, 2020])
            assert year in (2018, 2019, 2020)

    def test_years_are_mixed_evenly(self) -> None:
        counts = Counter(assigned_year(i, range(2018, 2026)) for i in ids("01", 8000))
        assert set(counts) == set(range(2018, 2026))
        assert all(850 < n < 1150 for n in counts.values())

    def test_adding_a_year_moves_few_cells(self) -> None:
        cells = ids("02", 9000)
        before = {i: assigned_year(i, range(2018, 2026)) for i in cells}
        after = {i: assigned_year(i, range(2018, 2027)) for i in cells}
        moved = [i for i in cells if before[i] != after[i]]
        # Only cells won by the new year move: about 1 in 9.
        assert all(after[i] == 2026 for i in moved)
        assert 800 < len(moved) < 1200

    def test_no_fraction_no_target(self) -> None:
        assert target_count(14628, None) is None

    @pytest.mark.parametrize(("chips", "expected"), [(14628, 731), (10, 1), (9, 0), (0, 0)])
    def test_target_count(self, chips: int, expected: int) -> None:
        assert target_count(chips, 0.05) == expected


class TestTake:
    def pool(self, land: int, coastal: int, ocean: int) -> pd.DataFrame:
        rows = [(i, "land") for i in ids("10", land)]
        rows += [(i, "coastal") for i in ids("20", coastal)]
        rows += [(i, "ocean") for i in ids("30", ocean)]
        return pd.DataFrame(rows, columns=["id", "background_class"])

    def test_land_first(self) -> None:
        picked = take(self.pool(10, 10, 10), 5)
        assert list(picked["background_class"]) == ["land"] * 5

    def test_coastal_after_land(self) -> None:
        picked = take(self.pool(3, 10, 10), 5)
        assert Counter(picked["background_class"]) == {"land": 3, "coastal": 2}

    def test_ocean_capped_at_land_plus_coastal(self) -> None:
        picked = take(self.pool(3, 2, 100), 50)
        assert Counter(picked["background_class"]) == {"land": 3, "coastal": 2, "ocean": 5}

    def test_no_ocean_without_land(self) -> None:
        assert take(self.pool(0, 0, 100), 50).empty

    def test_order_does_not_depend_on_the_input_order(self) -> None:
        pool = self.pool(40, 0, 0)
        first = take(pool, 10)
        again = take(pool.sample(frac=1, random_state=3), 10)
        assert list(first["id"]) == list(again["id"])

    def test_more_candidates_keep_the_earlier_picks(self) -> None:
        # Cells are taken by their own hash, so adding cells only swaps in better-ranked ones.
        small = set(take(self.pool(40, 0, 0), 10)["id"])
        large = set(take(self.pool(80, 0, 0), 10)["id"])
        ranked = sorted(ids("10", 80), key=lambda i: hash_key(i, "background-order"))
        assert large == set(ranked[:10])
        assert small == set(
            sorted(ids("10", 40), key=lambda i: hash_key(i, "background-order"))[:10]
        )


class TestSelectBackground:
    def datasets(self, tmp_path: Path, classes: dict[str, str], chips: int = 20_000) -> list:
        """The same candidates in four years, 2020-2023."""
        out = []
        for year in range(2020, 2024):
            path = write_candidates(tmp_path / f"c{year}.parquet", classes)
            out.append(DatasetCandidates(f"xx_{year}", year, path, chips))
        return out

    def test_one_year_per_cell_and_years_mixed(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 2000), "land")
        result = select_background(self.datasets(tmp_path, classes), tmp_path / "out.parquet")

        frame = selected(result.output_path)
        assert frame["id"].is_unique
        assert len(frame) == 2000  # each year's target (1,000) is above its ~500 cells
        assert all(400 < n < 600 for n in frame.groupby("year").size())
        for row in frame.itertuples():
            assert row.year == assigned_year(row.id, range(2020, 2024))
            assert row.source_dataset == f"xx_{row.year}"

    def test_no_target_takes_every_candidate_with_ocean_capped(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("10", 30), "land")
        classes |= dict.fromkeys(ids("20", 20), "coastal")
        classes |= dict.fromkeys(ids("30", 500), "ocean")
        path = write_candidates(tmp_path / "c.parquet", classes)

        result = select_background(
            [DatasetCandidates("xx", 2020, path, 10)], tmp_path / "o.parquet"
        )

        assert result.datasets[0].target is None
        assert result.datasets[0].selected == {"land": 30, "coastal": 20, "ocean": 50}
        assert "of no target" in selection_summary(result.datasets[0])

    def test_target_per_dataset(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 2000), "land")
        result = select_background(
            self.datasets(tmp_path, classes, chips=2000),
            tmp_path / "out.parquet",
            target_fraction=0.05,
        )

        assert [d.target for d in result.datasets] == [100] * 4
        assert [d.total for d in result.datasets] == [100] * 4
        assert result.total == 400
        assert "xx_2020: 100 background chips" in selection_summary(result.datasets[0])

    def test_deterministic(self, tmp_path: Path) -> None:
        classes = {i: ("land", "coastal", "ocean")[k % 3] for k, i in enumerate(ids("00", 900))}
        datasets = self.datasets(tmp_path, classes, chips=4000)

        first = selected(select_background(datasets, tmp_path / "a.parquet").output_path)
        second = selected(select_background(datasets[::-1], tmp_path / "b.parquet").output_path)

        pd.testing.assert_frame_equal(first, second)

    def test_a_field_in_another_year_keeps_the_cell_out(self, tmp_path: Path) -> None:
        cells = ids("00", 100)
        rotated = cells[:50]  # a field in 2021 only
        datasets = [
            DatasetCandidates(
                "xx_2020",
                2020,
                write_candidates(tmp_path / "a.parquet", dict.fromkeys(cells, "land")),
                1000,
            ),
            DatasetCandidates(
                "xx_2021",
                2021,
                write_candidates(tmp_path / "b.parquet", dict.fromkeys(cells[50:], "land")),
                1000,
            ),
        ]
        frame = selected(select_background(datasets, tmp_path / "out.parquet").output_path)
        assert set(frame["id"]) == set(cells[50:])
        assert not set(frame["id"]) & set(rotated)

    def test_a_cell_missing_from_its_year_is_not_moved(self, tmp_path: Path) -> None:
        chip_id = next(i for i in ids("00", 100) if assigned_year(i, [2020, 2021]) == 2021)
        only_2020 = write_candidates(tmp_path / "a.parquet", {chip_id: "land"})
        empty_2021 = write_candidates(tmp_path / "b.parquet", {"ftw-other": "land"})
        datasets = [
            DatasetCandidates("xx_2020", 2020, only_2020, 1000),
            DatasetCandidates("xx_2021", 2021, empty_2021, 1000),
        ]

        result = select_background(datasets, tmp_path / "out.parquet")

        assert chip_id not in set(selected(result.output_path)["id"])

    def test_exclude_by_year_and_everywhere(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 400), "land")
        datasets = self.datasets(tmp_path, classes)
        years = range(2020, 2024)
        in_2021 = [i for i in classes if assigned_year(i, years) == 2021][:5]
        in_2022 = [i for i in classes if assigned_year(i, years) == 2022][:5]

        result = select_background(
            datasets,
            tmp_path / "out.parquet",
            exclude={2021: set(in_2021), 2020: set(in_2022), None: {in_2022[0]}},
        )

        picked = set(selected(result.output_path)["id"])
        assert not picked & set(in_2021)
        # Excluding a cell in another year than its own changes nothing.
        assert set(in_2022[1:]) <= picked
        assert in_2022[0] not in picked
        assert (
            result.datasets[1].available["land"]
            == sum(assigned_year(i, years) == 2021 for i in classes) - 5
        )

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"dataset": "xx_2020"}, "more than once"),
            ({"coverage_file": "none.parquet"}, "coverage file not found"),
            ({"chip_count": -1}, "at least 0"),
            ({"candidates_file": "none.parquet"}, "not found"),
        ],
    )
    def test_rejects_bad_datasets(self, tmp_path: Path, change: dict, match: str) -> None:
        good = DatasetCandidates(
            "xx_2020", 2020, write_candidates(tmp_path / "a.parquet", {"a": "land"}), 10
        )
        if "coverage_file" in change:  # all datasets or none have one
            good = DatasetCandidates(**{**good.__dict__, "coverage_file": good.candidates_file})
        fields = {**good.__dict__, "dataset": "xx_2021", "year": 2021, **change}
        for key in ("candidates_file", "coverage_file"):
            if key in change:
                fields[key] = tmp_path / change[key]
        with pytest.raises(BackgroundError, match=match):
            select_background([good, DatasetCandidates(**fields)], tmp_path / "out.parquet")

    @pytest.mark.parametrize("fraction", [0, 1.5])
    def test_rejects_bad_fraction(self, tmp_path: Path, fraction: float) -> None:
        good = DatasetCandidates(
            "xx_2020", 2020, write_candidates(tmp_path / "a.parquet", {"a": "land"}), 10
        )
        with pytest.raises(BackgroundError, match="fraction"):
            select_background([good], tmp_path / "out.parquet", target_fraction=fraction)

    def test_rejects_no_datasets(self, tmp_path: Path) -> None:
        with pytest.raises(BackgroundError, match="No candidates"):
            select_background([], tmp_path / "out.parquet")

    def test_rejects_a_file_that_is_not_parquet(self, tmp_path: Path) -> None:
        path = tmp_path / "chips.parquet"
        path.write_text("not parquet")
        with pytest.raises(BackgroundError, match="Could not read the candidates file"):
            select_background([DatasetCandidates("x", 2020, path, 10)], tmp_path / "o.parquet")

    def test_candidates_files_with_columns_in_another_order(self, tmp_path: Path) -> None:
        a = write_candidates(tmp_path / "a.parquet", {"ftw-a": "land"})
        b = tmp_path / "b.parquet"
        frame = gpd.read_parquet(write_candidates(b, {"ftw-b": "land"}))
        frame[frame.columns[::-1]].to_parquet(b)
        year_a = assigned_year("ftw-a", [2020, 2021])
        year_b = assigned_year("ftw-b", [2020, 2021])
        files = {year_a: a, year_b: b} if year_a != year_b else {2020: a, 2021: b}
        datasets = [DatasetCandidates(f"x_{y}", y, f, 100) for y, f in files.items()]

        result = select_background(datasets, tmp_path / "out.parquet")

        frame = gpd.read_parquet(result.output_path)
        assert frame.geometry.notna().all()
        assert (frame["background_class"] == "land").all()

    def test_rejects_a_file_without_classes(self, tmp_path: Path) -> None:
        path = tmp_path / "chips.parquet"
        gpd.GeoDataFrame({"id": ["a"]}, geometry=[box(0, 0, 1, 1)], crs=4326).to_parquet(path)
        with pytest.raises(BackgroundError, match="not a background candidates file"):
            select_background([DatasetCandidates("x", 2020, path, 10)], tmp_path / "o.parquet")


class TestReadExcludeFile:
    def test_ids_by_year(self, tmp_path: Path) -> None:
        path = tmp_path / "ex.csv"
        path.write_text("id,year\na,2020\nb,\nc,2021\n")
        assert read_exclude_file(path) == {2020: {"a"}, None: {"b"}, 2021: {"c"}}

    def test_without_year_column(self, tmp_path: Path) -> None:
        path = tmp_path / "ex.parquet"
        pd.DataFrame({"id": ["a", "b"]}).to_parquet(path)
        assert read_exclude_file(path) == {None: {"a", "b"}}

    def test_needs_id_column(self, tmp_path: Path) -> None:
        path = tmp_path / "ex.parquet"
        pd.DataFrame({"chip": ["a"]}).to_parquet(path)
        with pytest.raises(BackgroundError, match="no 'id' column"):
            read_exclude_file(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(BackgroundError, match="not found"):
            read_exclude_file(tmp_path / "none.csv")


class TestFrozenSelection:
    def write(self, tmp_path: Path, years: range, classes: dict[str, str]) -> list:
        return [
            DatasetCandidates(
                f"xx_{y}", y, write_candidates(tmp_path / f"c{y}.parquet", classes), 4000
            )
            for y in years
        ]

    def test_adding_a_year_keeps_every_previous_chip(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 1200), "land")
        # Capped, so cells are left over for the new year.
        first = select_background(
            self.write(tmp_path, range(2020, 2023), classes),
            tmp_path / "first.parquet",
            target_fraction=0.05,
        )
        before = selected(first.output_path)

        second = select_background(
            self.write(tmp_path, range(2020, 2024), classes),
            tmp_path / "second.parquet",
            previous=first.output_path,
            target_fraction=0.05,
        )

        after = selected(second.output_path)
        kept = before.merge(after, on=["id", "year", "source_dataset"])
        assert len(kept) == len(before)
        new = after[~after["id"].isin(before["id"])]
        assert set(new["year"]) == {2023}
        assert after["id"].is_unique
        assert second.datasets[0].carried == (before["year"] == 2020).sum()
        assert not second.needs_decision

    def test_previous_chip_keeps_its_year_against_the_hash(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 50), "land")
        datasets = self.write(tmp_path, range(2020, 2022), classes)
        first = gpd.read_parquet(select_background(datasets, tmp_path / "a.parquet").output_path)
        chip = first.loc[first["year"] == 2021, "id"].iloc[0]
        first.loc[first["id"] == chip, ["year", "source_dataset"]] = [2020, "xx_2020"]
        first.to_parquet(tmp_path / "previous.parquet")

        result = select_background(
            datasets, tmp_path / "out.parquet", previous=tmp_path / "previous.parquet"
        )

        frame = selected(result.output_path)
        assert frame.loc[frame["id"] == chip, "year"].tolist() == [2020]

    def test_previous_chip_no_longer_a_candidate_needs_a_decision(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 50), "land")
        first = select_background(
            self.write(tmp_path, range(2020, 2021), classes), tmp_path / "first.parquet"
        )
        gone = selected(first.output_path)["id"].iloc[0]
        remaining = {i: c for i, c in classes.items() if i != gone}
        datasets = self.write(tmp_path, range(2020, 2021), remaining)

        kept = select_background(datasets, tmp_path / "a.parquet", previous=first.output_path)
        dropped = select_background(
            datasets, tmp_path / "b.parquet", previous=first.output_path, drop_stale=True
        )

        assert kept.needs_decision == ((gone, 2020, "no longer a candidate"),)
        frame = gpd.read_parquet(kept.output_path)
        row = frame[frame["id"] == gone].iloc[0]
        assert row["stale"]
        assert row.geometry is not None  # as recorded in the previous selection
        assert "1 previous chips need a decision" in selection_summary(kept.datasets[0])
        assert gone not in set(selected(dropped.output_path)["id"])
        assert dropped.needs_decision == kept.needs_decision

    def test_previous_chip_with_a_field_in_another_year_needs_a_decision(
        self, tmp_path: Path
    ) -> None:
        classes = dict.fromkeys(ids("00", 50), "land")
        first = select_background(
            self.write(tmp_path, range(2020, 2021), classes), tmp_path / "first.parquet"
        )
        chip = selected(first.output_path)["id"].iloc[0]
        datasets = [
            *self.write(tmp_path, range(2020, 2021), classes),
            DatasetCandidates(  # 2021 has a field in the chip
                "xx_2021",
                2021,
                write_candidates(
                    tmp_path / "new.parquet", {i: c for i, c in classes.items() if i != chip}
                ),
                4000,
            ),
        ]
        again = select_background(datasets, tmp_path / "a.parquet", previous=first.output_path)
        assert again.needs_decision == ((chip, 2020, "a field in xx_2021"),)

    def test_previous_chip_now_excluded_needs_a_decision(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 50), "land")
        datasets = self.write(tmp_path, range(2020, 2021), classes)
        first = select_background(datasets, tmp_path / "first.parquet")
        chip = selected(first.output_path)["id"].iloc[0]

        result = select_background(
            datasets, tmp_path / "out.parquet", previous=first.output_path, exclude={2020: {chip}}
        )

        assert result.needs_decision == ((chip, 2020, "excluded"),)

    def test_deterministic_with_a_previous_selection(self, tmp_path: Path) -> None:
        classes = {i: ("land", "coastal", "ocean")[k % 3] for k, i in enumerate(ids("00", 600))}
        first = select_background(
            self.write(tmp_path, range(2020, 2022), classes), tmp_path / "first.parquet"
        )
        datasets = self.write(tmp_path, range(2020, 2023), classes)

        a = select_background(datasets, tmp_path / "a.parquet", previous=first.output_path)
        b = select_background(datasets[::-1], tmp_path / "b.parquet", previous=first.output_path)

        pd.testing.assert_frame_equal(selected(a.output_path), selected(b.output_path))

    @pytest.mark.parametrize(
        ("edit", "match"),
        [
            (lambda f: f.drop(columns="background_class"), "no background_class column"),
            (lambda f: pd.concat([f, f.iloc[:1]]), "more than once"),
            (lambda f: f.assign(year=2019), "datasets without a candidates file"),
            (lambda f: f.assign(source_dataset="yy_2020"), "datasets without a candidates file"),
        ],
    )
    def test_rejects_bad_previous_files(self, tmp_path: Path, edit, match: str) -> None:
        datasets = self.write(tmp_path, range(2020, 2021), {"a": "land", "b": "land"})
        first = select_background(datasets, tmp_path / "first.parquet").output_path
        previous = tmp_path / "previous.parquet"
        gpd.GeoDataFrame(edit(gpd.read_parquet(first))).to_parquet(previous)
        with pytest.raises(BackgroundError, match=match):
            select_background(datasets, tmp_path / "out.parquet", previous=previous)

    def test_rejects_a_csv_record(self, tmp_path: Path) -> None:
        # A previous selection must be this command's output, geometry included.
        previous = tmp_path / "previous.csv"
        previous.write_text("id,year,source_dataset\na,2020,xx_2020\n")
        datasets = self.write(tmp_path, range(2020, 2021), {"a": "land"})
        with pytest.raises(BackgroundError, match="Could not read the previous selection"):
            select_background(datasets, tmp_path / "out.parquet", previous=previous)

    def test_stale_chips_count_toward_the_totals(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 40), "land")
        first = select_background(
            self.write(tmp_path, range(2020, 2021), classes), tmp_path / "first.parquet"
        )
        gone = selected(first.output_path)["id"].iloc[0]
        datasets = self.write(
            tmp_path, range(2020, 2021), {i: c for i, c in classes.items() if i != gone}
        )

        result = select_background(datasets, tmp_path / "out.parquet", previous=first.output_path)

        assert result.datasets[0].selected["land"] == 40
        assert result.total == len(selected(result.output_path)) == 40

    def test_dropped_chip_in_the_exclude_record_is_never_picked_again(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 40), "land")
        full = self.write(tmp_path, range(2020, 2021), classes)
        first = select_background(full, tmp_path / "first.parquet")
        gone = selected(first.output_path)["id"].iloc[0]
        (tmp_path / "less").mkdir()
        less = self.write(
            tmp_path / "less", range(2020, 2021), {i: c for i, c in classes.items() if i != gone}
        )
        second = select_background(
            less, tmp_path / "second.parquet", previous=first.output_path, drop_stale=True
        )
        assert gone not in set(selected(second.output_path)["id"])

        # The cell is a candidate again (the field went), but the record keeps it out.
        third = select_background(
            full, tmp_path / "third.parquet", previous=second.output_path, exclude={None: {gone}}
        )
        assert gone not in set(selected(third.output_path)["id"])
        again = select_background(full, tmp_path / "fourth.parquet", previous=second.output_path)
        assert gone in set(selected(again.output_path)["id"])  # without the record it returns

    def test_missing_previous_file(self, tmp_path: Path) -> None:
        datasets = self.write(tmp_path, range(2020, 2021), {"a": "land"})
        with pytest.raises(BackgroundError, match="Previous selection not found"):
            select_background(datasets, tmp_path / "o.parquet", previous=tmp_path / "x.csv")


def test_take_counts_chips_already_selected() -> None:
    pool = pd.DataFrame(
        [(i, "ocean") for i in ids("30", 50)] + [(i, "land") for i in ids("10", 50)],
        columns=["id", "background_class"],
    )
    picked = take(pool, 20, {"land": 4, "ocean": 1})
    # 15 more fill the target; all land, so no ocean is needed.
    assert Counter(picked["background_class"]) == {"land": 15}
    picked = take(pool[pool["background_class"] == "ocean"], 20, {"land": 4, "ocean": 1})
    # Ocean is capped at land + coastal (4), one of which is taken already.
    assert Counter(picked["background_class"]) == {"ocean": 3}


def test_years_sharing_one_candidates_file(tmp_path: Path) -> None:
    # A source whose years share one candidates file must not repeat a chip.
    path = write_candidates(tmp_path / "c.parquet", dict.fromkeys(ids("00", 300), "land"))
    datasets = [DatasetCandidates(f"xx_{y}", y, path, 10_000) for y in (2020, 2021, 2022)]

    result = select_background(datasets, tmp_path / "out.parquet")

    frame = selected(result.output_path)
    assert len(frame) == result.total == 300
    assert frame["id"].is_unique


def write_ids(path: Path, chip_ids: list[str]) -> Path:
    pd.DataFrame({"id": chip_ids}).to_parquet(path)
    return path


class TestPooledSource:
    """Datasets with different regions: a national register and regional ones of a year."""

    def test_a_cell_gets_a_year_only_from_datasets_covering_it(self, tmp_path: Path) -> None:
        national = ids("00", 400)  # covered only by the national 2025 register
        cat = ids("10", 400)  # covered by the national register and the 2024 regional one
        cm = ids("20", 400)  # covered by the national register and another regional one
        datasets = [
            DatasetCandidates(
                "es_2025",
                2025,
                write_candidates(
                    tmp_path / "es.parquet", dict.fromkeys(national + cat + cm, "land")
                ),
                10_000,
                write_ids(tmp_path / "es_cells.parquet", national + cat + cm),
            ),
            DatasetCandidates(
                "es_cat_2024",
                2024,
                write_candidates(tmp_path / "cat.parquet", dict.fromkeys(cat, "land")),
                10_000,
                write_ids(tmp_path / "cat_cells.parquet", cat),
            ),
            DatasetCandidates(
                "es_cm_2024",
                2024,
                write_candidates(tmp_path / "cm.parquet", dict.fromkeys(cm, "land")),
                10_000,
                write_ids(tmp_path / "cm_cells.parquet", cm),
            ),
        ]
        frame = selected(select_background(datasets, tmp_path / "out.parquet").output_path)

        assert frame["id"].is_unique
        assert len(frame) == 1200
        by_id = frame.set_index("id")
        assert set(by_id.loc[national, "source_dataset"]) == {"es_2025"}
        for region, name in ((cat, "es_cat_2024"), (cm, "es_cm_2024")):
            got = by_id.loc[region]
            assert set(got["source_dataset"]) == {"es_2025", name}
            assert 150 < (got["source_dataset"] == name).sum() < 250  # years mixed
            for chip_id, row in got.iterrows():
                assert row["year"] == assigned_year(chip_id, [2024, 2025])

    def test_a_field_in_any_covering_register_keeps_the_cell_out(self, tmp_path: Path) -> None:
        cells = ids("00", 200)
        datasets = [
            DatasetCandidates(  # the 2025 register has a field in every cell but one elsewhere
                "es_2025",
                2025,
                write_candidates(tmp_path / "es.parquet", {"ftw-x": "land"}),
                10,
                write_ids(tmp_path / "es_cells.parquet", [*cells, "ftw-x"]),
            ),
            DatasetCandidates(
                "es_cat_2024",
                2024,
                write_candidates(tmp_path / "cat.parquet", dict.fromkeys(cells, "land")),
                10,
                write_ids(tmp_path / "cat_cells.parquet", cells),
            ),
        ]
        frame = selected(select_background(datasets, tmp_path / "out.parquet").output_path)
        # Even the cells hashed to 2024: the 2025 register covers them and has a field.
        assert set(frame["id"]) == {"ftw-x"}

    def test_a_national_pick_with_a_regional_field_stays_out(self, tmp_path: Path) -> None:
        # es_2025 picks cells of Castilla-La Mancha where es_cm_2024 has fields.
        national, regional = ids("00", 100), ids("10", 100)
        empty_both, field_in_cm = regional[:50], regional[50:]
        datasets = [
            DatasetCandidates(
                "es_2025",
                2025,
                write_candidates(
                    tmp_path / "es.parquet", dict.fromkeys(national + regional, "land")
                ),
                10,
                write_ids(tmp_path / "es_cells.parquet", national + regional),
            ),
            DatasetCandidates(
                "es_cm_2024",
                2024,
                write_candidates(tmp_path / "cm.parquet", dict.fromkeys(empty_both, "land")),
                10,
                write_ids(tmp_path / "cm_cells.parquet", regional),
            ),
        ]
        frame = selected(select_background(datasets, tmp_path / "out.parquet").output_path)
        assert set(frame["id"]) == set(national) | set(empty_both)
        assert not set(frame["id"]) & set(field_in_cm)

    def test_overlapping_datasets_of_one_year_share_the_cell_once(self, tmp_path: Path) -> None:
        cells = ids("00", 300)
        datasets = [
            DatasetCandidates(
                name,
                2025,
                write_candidates(tmp_path / f"{name}.parquet", dict.fromkeys(cells, "land")),
                10,
            )
            for name in ("ch_ag_2025", "ch_zh_2025")
        ]
        frame = selected(select_background(datasets, tmp_path / "out.parquet").output_path)
        assert frame["id"].is_unique
        assert len(frame) == 300
        assert 100 < (frame["source_dataset"] == "ch_ag_2025").sum() < 200

    def test_a_frozen_pooled_selection_keeps_its_chips(self, tmp_path: Path) -> None:
        cells = ids("00", 100)
        datasets = [
            DatasetCandidates(
                "es_2025",
                2025,
                write_candidates(tmp_path / "es.parquet", dict.fromkeys(cells, "land")),
                10,
            ),
            DatasetCandidates(
                "es_cat_2024",
                2024,
                write_candidates(tmp_path / "cat.parquet", dict.fromkeys(cells, "land")),
                10,
            ),
        ]
        first = select_background(datasets, tmp_path / "first.parquet")
        again = select_background(datasets, tmp_path / "again.parquet", previous=first.output_path)
        pd.testing.assert_frame_equal(selected(first.output_path), selected(again.output_path))
        assert sum(d.carried for d in again.datasets) == 100

    def test_rejects_candidates_outside_their_coverage(self, tmp_path: Path) -> None:
        cells = ids("00", 10)
        datasets = [
            DatasetCandidates(
                "es_cat_2024",
                2024,
                write_candidates(tmp_path / "cat.parquet", dict.fromkeys(cells, "land")),
                10,
                write_ids(tmp_path / "cells.parquet", cells[:5]),
            ),
            DatasetCandidates(
                "es_2025",
                2025,
                write_candidates(tmp_path / "es.parquet", dict.fromkeys(cells, "land")),
                10,
                write_ids(tmp_path / "es_cells.parquet", cells),
            ),
        ]
        with pytest.raises(BackgroundError, match="5 candidates are not in its coverage"):
            select_background(datasets, tmp_path / "out.parquet")

    def test_split_datasets_of_one_year_keep_all_their_candidates(self, tmp_path: Path) -> None:
        # A union source split by canton: disjoint candidates, each its own coverage.
        parts = {"ch_ag_2025": ids("00", 300), "ch_zh_2025": ids("10", 300)}
        datasets = []
        for name, cells in parts.items():
            path = write_candidates(tmp_path / f"{name}.parquet", dict.fromkeys(cells, "land"))
            datasets.append(DatasetCandidates(name, 2025, path, 10, path))
        frame = selected(select_background(datasets, tmp_path / "out.parquet").output_path)
        assert len(frame) == 600
        for name, cells in parts.items():
            assert set(frame[frame["source_dataset"] == name]["id"]) == set(cells)

    def test_a_dataset_without_candidates(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.parquet"
        gpd.GeoDataFrame(
            {"id": pd.Series([], dtype=str), "background_class": pd.Series([], dtype=str)},
            geometry=[],
            crs="EPSG:4326",
        ).to_parquet(empty)
        other = write_candidates(tmp_path / "zh.parquet", {"ftw-a": "land"})
        datasets = [
            DatasetCandidates("ch_ag_2025", 2025, empty, 10, empty),
            DatasetCandidates("ch_zh_2025", 2025, other, 10, other),
        ]
        result = select_background(datasets, tmp_path / "out.parquet")
        assert [d.total for d in result.datasets] == [0, 1]

    def test_rejects_coverage_for_some_datasets_only(self, tmp_path: Path) -> None:
        cells = write_candidates(tmp_path / "a.parquet", {"ftw-a": "land"})
        datasets = [
            DatasetCandidates(
                "es_2025", 2025, cells, 1, write_ids(tmp_path / "c.parquet", ["ftw-a"])
            ),
            DatasetCandidates("es_cat_2024", 2024, cells, 1),
        ]
        with pytest.raises(BackgroundError, match="but not for es_cat_2024"):
            select_background(datasets, tmp_path / "out.parquet")

    def test_rejects_an_unreadable_coverage_file(self, tmp_path: Path) -> None:
        bad = tmp_path / "cells.parquet"
        bad.write_text("not parquet")
        d = DatasetCandidates(
            "x", 2020, write_candidates(tmp_path / "a.parquet", {"a": "land"}), 1, bad
        )
        with pytest.raises(BackgroundError, match="could not read the coverage file"):
            select_background([d], tmp_path / "out.parquet")
