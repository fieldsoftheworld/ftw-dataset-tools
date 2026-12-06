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

    def test_target_per_dataset(self, tmp_path: Path) -> None:
        classes = dict.fromkeys(ids("00", 2000), "land")
        result = select_background(
            self.datasets(tmp_path, classes, chips=2000), tmp_path / "out.parquet"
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
            ({"year": 2020}, "One dataset per year"),
            ({"chip_count": -1}, "at least 0"),
            ({"candidates_file": "none.parquet"}, "not found"),
        ],
    )
    def test_rejects_bad_datasets(self, tmp_path: Path, change: dict, match: str) -> None:
        good = DatasetCandidates(
            "xx_2020", 2020, write_candidates(tmp_path / "a.parquet", {"a": "land"}), 10
        )
        fields = {**good.__dict__, "dataset": "xx_2021", "year": 2021, **change}
        if "candidates_file" in change:
            fields["candidates_file"] = tmp_path / change["candidates_file"]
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
