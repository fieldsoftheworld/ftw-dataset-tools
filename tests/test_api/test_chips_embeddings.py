"""Tests for the AlphaEarth chip embeddings."""

from __future__ import annotations

import gc
import json
import random
import threading
import time
import weakref
from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pytest
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform

from ftw_dataset_tools.api import chip_subsets as cs
from ftw_dataset_tools.api import chips_embeddings as ce
from ftw_dataset_tools.api import field_embeddings as fe
from ftw_dataset_tools.api.chips_embeddings import (
    ChipEmbeddingsError,
    chip_statistics,
    chips_embeddings,
)
from ftw_dataset_tools.api.field_embeddings import BANDS, NODATA, Window, dequantize
from tests.test_api.test_field_embeddings import codes_at, write_aef_tile

if TYPE_CHECKING:
    from pathlib import Path

X0, Y0, SIZE = 500_000, 5_000_000, 600  # the COG: 6 km square, zone 31 north


TO_LONLAT = Transformer.from_crs("EPSG:32631", "EPSG:4326", always_xy=True).transform


def write_chips(path: Path, rows: list[tuple], **extra: list) -> Path:
    """A chips table in EPSG:4326: (dataset, id, footprint in zone 31 metres) per row."""
    data = {"dataset": [r[0] for r in rows], "id": [r[1] for r in rows], **extra}
    geoms = [transform(TO_LONLAT, r[2]) for r in rows]
    gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:4326").to_parquet(path)
    return path


def chip_box(x: float, y: float, size: float = 200) -> box:
    """A footprint off the pixel edges, so the centre rule has no ties."""
    return box(X0 + x + 3, Y0 + y + 3, X0 + x + 3 + size, Y0 + y + 3 + size)


def expected(poly: box) -> tuple[int, np.ndarray, np.ndarray]:
    xmin, ymin, xmax, ymax = poly.bounds
    cols = np.arange(round(X0 / 10), round(X0 / 10) + SIZE)
    rows = np.arange(round(-(Y0 + SIZE * 10) / 10), round(-Y0 / 10))
    c, r = np.meshgrid(cols, rows)
    inside = (
        (c * 10 + 5 > xmin) & (c * 10 + 5 < xmax) & (-(r * 10 + 5) > ymin) & (-(r * 10 + 5) < ymax)
    )
    values = dequantize(codes_at(c, r, seed=5))[:, inside].astype(np.float64)
    return int(inside.sum()), values.mean(axis=1), values.std(axis=1)


@pytest.fixture
def aef(tmp_path: Path) -> str:
    """An index with one 2022 COG (south-up, like AEF's) and no other year."""
    tile = write_aef_tile(tmp_path / "t.tif", X0, Y0, SIZE, south_up=True, epsg=32631)
    index = tmp_path / "index.parquet"
    duckdb.sql(
        "COPY (SELECT * FROM (VALUES "
        f"('{tile.path}', 'EPSG:32631', 2022, {X0}, {Y0}, {X0 + SIZE * 10}, {Y0 + SIZE * 10})"
        ") t(path, crs, year, utm_west, utm_south, utm_east, utm_north)) "
        f"TO '{index}' (FORMAT parquet)"
    )
    return str(index)


def table(path: Path) -> dict:
    cols = "dataset, id, aef_year, aef_pixels, aef_mean, aef_std"
    return {(r[0], r[1]): r[2:] for r in duckdb.sql(f"SELECT {cols} FROM '{path}'").fetchall()}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(fe, "READ_BACKOFF_S", 0.0)


def chips(tmp_path: Path, rows: list[tuple], **extra) -> Path:
    n = len(rows)
    extra.setdefault("split_admin2_v1", ["train"] * n)
    extra.setdefault("license_category", ["attribution"] * n)
    return write_chips(tmp_path / "chips.parquet", rows, **extra)


class TestStatistics:
    def test_mean_std_and_pixel_count_match_a_direct_computation(
        self, tmp_path: Path, aef: str
    ) -> None:
        a, b = chip_box(1000, 1000), chip_box(3000, 2000)
        out = tmp_path / "o.parquet"

        chips_embeddings(
            chips(tmp_path, [("ds_2022", "a", a), ("ds_2022", "b", b)]), out, index=aef
        )

        got = table(out)
        for key, poly in (("a", a), ("b", b)):
            year, pixels, mean, std = got[("ds_2022", key)]
            n, want_mean, want_std = expected(poly)
            assert (year, pixels) == (2022, n)
            assert n == 400
            np.testing.assert_allclose(mean, want_mean, atol=1e-6)
            np.testing.assert_allclose(std, want_std, atol=1e-6)
            assert len(mean) == len(std) == BANDS

    def test_a_chip_over_the_cog_edge_counts_only_pixels_with_data(
        self, tmp_path: Path, aef: str
    ) -> None:
        edge = chip_box(SIZE * 10 - 150, 1000)  # a quarter east of the COG
        out = tmp_path / "o.parquet"

        chips_embeddings(chips(tmp_path, [("ds_2022", "e", edge)]), out, index=aef)

        _, pixels, mean, _ = table(out)[("ds_2022", "e")]
        n, want_mean, _ = expected(edge)
        assert 0 < pixels == n < 400
        np.testing.assert_allclose(mean, want_mean, atol=1e-6)

    def test_chips_without_data_have_no_vectors(self, tmp_path: Path, aef: str) -> None:
        far = chip_box(20_000, 1000)  # outside every COG
        out = tmp_path / "o.parquet"

        result = chips_embeddings(
            chips(tmp_path, [("ds_2022", "far", far), ("ds_2022", "ok", chip_box(1000, 1000))]),
            out,
            index=aef,
        )

        assert table(out)[("ds_2022", "far")] == (2022, 0, None, None)
        assert result.chips == 2
        assert result.chips_with_pixels == 1

    def test_a_year_without_tiles_is_left_empty(self, tmp_path: Path, aef: str) -> None:
        out = tmp_path / "o.parquet"

        chips_embeddings(chips(tmp_path, [("ds_2019", "a", chip_box(1000, 1000))]), out, index=aef)

        assert table(out)[("ds_2019", "a")] == (2019, 0, None, None)

    def test_nodata_pixels_are_left_out(self) -> None:
        codes = np.full((BANDS, 4, 4), 50, np.int8)
        codes[:, 0, :] = NODATA
        window = Window(31, 0.0, 40.0, 4, 4)

        n, mean, std = chip_statistics(codes, box(0.5, 0.5, 39.5, 39.5), window)

        assert n == 12
        np.testing.assert_allclose(mean, dequantize(np.array([50], np.int8))[0])
        np.testing.assert_allclose(std, 0.0)

    def test_all_nodata_gives_no_statistics(self) -> None:
        codes = np.full((BANDS, 2, 2), NODATA, np.int8)

        assert chip_statistics(codes, box(0, 0, 20, 20), Window(31, 0.0, 20.0, 2, 2)) == (
            0,
            None,
            None,
        )


class TestRoundOne:
    def rows(self, tmp_path: Path) -> Path:
        # Location "a" in two years, "b" in one, "c" not open, "d" in two with one open year.
        spec = [
            ("ds_2021", "a", "attribution"),
            ("ds_2022", "a", "attribution"),
            ("ds_2022", "b", "public-domain"),
            ("ds_2022", "c", "share-alike"),
            ("ds_2021", "d", "share-alike"),
            ("ds_2022", "d", "attribution"),
        ]
        geoms = [chip_box(1000 + 300 * i, 1000) for i in range(len(spec))]
        return chips(
            tmp_path,
            [(d, i, g) for (d, i, _), g in zip(spec, geoms, strict=True)],
            license_category=[s[2] for s in spec],
        )

    def test_default_embeds_the_round_one_row_of_each_open_location(
        self, tmp_path: Path, aef: str
    ) -> None:
        path = self.rows(tmp_path)
        out = tmp_path / "o.parquet"

        chips_embeddings(path, out, index=aef)

        con = duckdb.connect()
        con.execute(f"CREATE VIEW src AS SELECT * FROM '{path}'")
        want = {tuple(r[:2]) for r in cs.round_one_rows(con, "src").fetchall()}
        assert set(table(out)) == want
        assert {k[1] for k in want} == {"a", "b", "d"}
        assert ("ds_2022", "d") in want  # the only open year of d

    def test_round_one_rows_are_the_rows_chip_subsets_ranks_first(self) -> None:
        import pandas as pd

        rows = [
            {
                "dataset": f"ds_{y}",
                "id": f"l{i}",
                "split_admin2_v1": "train" if i % 3 else "test",
                "license_category": "attribution",
                "admin0_iso3": "AAA",
                "climate_zone": "Cfb",
                "landcover_crops_pct": 10.0,
            }
            for i in range(60)
            for y in (2019, 2020, 2021)[: 1 + i % 3]
        ]
        con = duckdb.connect()
        con.register("t", pd.DataFrame(rows))
        con.execute("CREATE VIEW src AS SELECT * FROM t")
        cs.chip_subsets(con, "src")  # fills subset_rank_<name> for the six strategies
        per_split = dict(
            con.execute("SELECT split_admin2_v1, count(DISTINCT id) FROM src GROUP BY 1").fetchall()
        )
        for strategy in (cs.STRATEGIES[1], cs.STRATEGIES[0]):
            first = {tuple(r[:2]) for r in cs.round_one_rows(con, "src", strategy).fetchall()}
            in_first = {
                (d, i)
                for d, i, rank, split in con.execute(
                    f"SELECT r.dataset, r.id, r.rank, s.split_admin2_v1 "
                    f"FROM subset_rank_{strategy.name} r JOIN src s USING (dataset, id)"
                ).fetchall()
                if rank < per_split[split]
            }
            assert first == in_first

    def test_all_rows_embeds_every_row(self, tmp_path: Path, aef: str) -> None:
        path = self.rows(tmp_path)
        out = tmp_path / "o.parquet"

        chips_embeddings(path, out, index=aef, all_rows=True)

        assert len(table(out)) == 6

    def test_all_rows_needs_no_split_or_license(self, tmp_path: Path, aef: str) -> None:
        path = write_chips(tmp_path / "c.parquet", [("ds_2022", "a", chip_box(1000, 1000))])

        chips_embeddings(path, tmp_path / "o.parquet", index=aef, all_rows=True)

        assert len(table(tmp_path / "o.parquet")) == 1


class TestRunning:
    def test_output_is_sorted_and_carries_the_attribution(self, tmp_path: Path, aef: str) -> None:
        out = tmp_path / "o.parquet"
        rows = [("ds_2022", i, chip_box(500 + 400 * n, 500)) for n, i in enumerate("cab")]

        chips_embeddings(chips(tmp_path, rows), out, index=aef)

        assert [r[0] for r in duckdb.sql(f"SELECT id FROM '{out}'").fetchall()] == ["a", "b", "c"]
        meta = json.loads(pq.read_schema(out).metadata[ce.METADATA_KEY])
        assert "CC BY 4.0" in meta["attribution"]
        assert "Google DeepMind" in meta["attribution"]
        assert not ce.parts_dir_for(out).exists()

    def test_workers_and_chunks_give_the_same_result(
        self, tmp_path: Path, aef: str, monkeypatch
    ) -> None:
        monkeypatch.setattr(ce, "TASK_CHIPS", 3)
        rows = [
            ("ds_2022", f"c{n}", chip_box(100 + 450 * (n % 12), 100 + 450 * (n // 12)))
            for n in range(40)
        ]
        path = chips(tmp_path, rows)

        chips_embeddings(path, tmp_path / "one.parquet", index=aef, workers=1)
        chips_embeddings(path, tmp_path / "many.parquet", index=aef, workers=6)

        one, many = table(tmp_path / "one.parquet"), table(tmp_path / "many.parquet")
        assert one == many
        assert all(v[1] > 0 for v in one.values())

    def test_each_cog_is_opened_once_per_task(self, tmp_path: Path, aef: str, monkeypatch) -> None:
        import rasterio

        opened = []
        real = rasterio.open
        monkeypatch.setattr(rasterio, "open", lambda *a, **k: opened.append(a[0]) or real(*a, **k))
        rows = [("ds_2022", f"c{n}", chip_box(100 + 450 * n, 500)) for n in range(10)]

        chips_embeddings(chips(tmp_path, rows), tmp_path / "o.parquet", index=aef, workers=1)

        assert len(opened) == 1

    def test_a_transient_read_error_is_retried(self, tmp_path: Path, aef: str, monkeypatch) -> None:
        real = fe.AefSource.read
        calls = {"n": 0}

        def flaky(self, window):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("connection reset")
            return real(self, window)

        monkeypatch.setattr(fe.AefSource, "read", flaky)

        chips_embeddings(
            chips(tmp_path, [("ds_2022", "a", chip_box(1000, 1000))]),
            tmp_path / "o.parquet",
            index=aef,
        )

        assert table(tmp_path / "o.parquet")[("ds_2022", "a")][1] == 400

    def test_a_persistent_read_error_stops_the_run(
        self, tmp_path: Path, aef: str, monkeypatch
    ) -> None:
        def broken(_self, _window):
            raise OSError("down")

        monkeypatch.setattr(fe.AefSource, "read", broken)

        with pytest.raises(fe.SourceFetchError, match="after"):
            chips_embeddings(
                chips(tmp_path, [("ds_2022", "a", chip_box(1000, 1000))]),
                tmp_path / "o.parquet",
                index=aef,
            )


class TestConcurrentDatasets:
    def many(self, tmp_path: Path, n: int = 12) -> Path:
        """``n`` datasets of 1 to 5 chips, some outside every COG, and one of a year without."""
        rows = [
            (f"d{d:02d}_2022", f"c{d}_{c}", chip_box(100 + 450 * d, 100 + 900 * c))
            for d in range(n)
            for c in range(1 + d % 5)
        ]
        rows += [("d03_2022", "far", chip_box(20_000, 1000)), ("d05x_2019", "x", chip_box(0, 0))]
        return chips(tmp_path, rows)

    def parts(self, monkeypatch) -> dict:
        """The table of every part written, by file name."""
        written, real = {}, ce._write_part

        def keep(table, part, signature):
            written[part.name] = (table, signature)
            real(table, part, signature)

        monkeypatch.setattr(ce, "_write_part", keep)
        return written

    def test_concurrent_output_and_parts_equal_the_serial_ones(
        self, tmp_path: Path, aef: str, monkeypatch
    ) -> None:
        """Serial here is the plain loop: a dataset at a time, a task at a time."""
        monkeypatch.setattr(ce, "TASK_CHIPS", 2)
        path = self.many(tmp_path)

        def one_at_a_time(self, jobs):
            for job in jobs:
                for task in job.tasks:
                    ce._run_task(task, job.source, job.results)
                self._finish(job)

        with monkeypatch.context() as serial:
            serial.setattr(ce._Runner, "run", one_at_a_time)
            want = self.parts(serial)
            chips_embeddings(path, tmp_path / "serial.parquet", index=aef)

        real = ce._run_task

        def jittered(task, *args):  # datasets finish in another order than they start
            time.sleep(random.random() * 0.02)
            real(task, *args)

        monkeypatch.setattr(ce, "_run_task", jittered)
        got = self.parts(monkeypatch)
        chips_embeddings(path, tmp_path / "concurrent.parquet", index=aef, workers=6)

        assert len(want) == 13
        assert list(want) != list(got)
        assert want == got  # tables (values, row order) and signatures
        serial_file, concurrent = tmp_path / "serial.parquet", tmp_path / "concurrent.parquet"
        assert serial_file.read_bytes() == concurrent.read_bytes()

    def test_datasets_run_side_by_side(self, tmp_path: Path, aef: str, monkeypatch) -> None:
        """Four one-task datasets on four workers: each waits until all four are running."""
        rows = [(f"d{d}_2022", f"c{d}", chip_box(1000 * d, 1000)) for d in range(4)]
        together, real = threading.Barrier(4, timeout=30), ce._run_task
        monkeypatch.setattr(ce, "_run_task", lambda *a: together.wait() >= 0 and real(*a))

        result = chips_embeddings(
            chips(tmp_path, rows), tmp_path / "o.parquet", index=aef, workers=4
        )

        assert result.chips_with_pixels == 4

    def test_datasets_in_memory_are_bounded_by_the_workers(
        self, tmp_path: Path, aef: str, monkeypatch
    ) -> None:
        rows = [(f"d{d:02d}_2022", f"c{d}", chip_box(100 * d, 1000)) for d in range(30)]
        alive, most = weakref.WeakSet(), []
        real = ce._load

        def load(con, job):
            alive.add(job.results)
            loaded = real(con, job)
            alive.add(loaded.results)
            gc.collect()
            most.append(sum(len(r.pixels) > 0 for r in alive))
            return loaded

        monkeypatch.setattr(ce, "_load", load)

        chips_embeddings(chips(tmp_path, rows), tmp_path / "o.parquet", index=aef, workers=2)

        assert len(most) == 30
        # 2 * workers submitted, the one being submitted and the one just loaded.
        assert max(most) <= 2 * 2 + 2

    def test_a_failing_dataset_leaves_the_others_intact(
        self, tmp_path: Path, aef: str, monkeypatch
    ) -> None:
        path = self.many(tmp_path)
        out, whole = tmp_path / "o.parquet", tmp_path / "whole.parquet"
        want = self.parts(monkeypatch)
        chips_embeddings(path, whole, index=aef, workers=1)
        want = dict(want)
        real = ce._run_task

        def broken(task, source, results):
            if results.pixels.size == 4:  # the datasets of 4 rows, d03 aside (5 with "far")
                raise fe.SourceFetchError("Could not read AEF: down")
            real(task, source, results)

        monkeypatch.setattr(ce, "_run_task", broken)
        with pytest.raises(fe.SourceFetchError, match="Could not read AEF: down"):
            chips_embeddings(path, out, index=aef, workers=3)

        assert not out.exists()
        left = sorted(ce.parts_dir_for(out).iterdir())
        assert "d00_2022.parquet" in [p.name for p in left]
        assert "d08_2022.parquet" not in [p.name for p in left]
        for part in left:
            assert pq.read_table(part).equals(want[part.name][0])

        monkeypatch.setattr(ce, "_run_task", real)
        result = chips_embeddings(path, out, index=aef, workers=3)
        assert result.datasets_resumed == len(left)
        assert out.read_bytes() == whole.read_bytes()

    def test_a_part_that_cannot_be_written_logs_once(
        self, tmp_path: Path, aef: str, monkeypatch, caplog
    ) -> None:
        def full(*_args):
            raise OSError("No space left on device")

        monkeypatch.setattr(ce, "_write_part", full)
        path = chips(tmp_path, [("far_2022", "c0", chip_box(20_000, 1000))])
        with pytest.raises(OSError, match="No space left"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef, workers=1)

        assert caplog.text.count("have no AEF tile") == 1
        assert caplog.text.count("far_2022 failed: No space left on device") == 1

    def test_a_dataset_that_cannot_be_loaded_stops_the_run(
        self, tmp_path: Path, aef: str, monkeypatch, caplog
    ) -> None:
        """The datasets whose tasks are already running are still written."""
        real, real_task, running = ce._load, ce._run_task, threading.Semaphore(0)

        def task(*args):
            running.release()
            real_task(*args)

        def load(con, job):
            if job.dataset == "d02_2022":
                assert all(running.acquire(timeout=30) for _ in range(2))
                raise duckdb.Error("broken")
            return real(con, job)

        monkeypatch.setattr(ce, "_run_task", task)
        monkeypatch.setattr(ce, "_load", load)
        out = tmp_path / "o.parquet"

        with pytest.raises(ChipEmbeddingsError, match="broken"):
            chips_embeddings(self.many(tmp_path), out, index=aef, workers=2)

        left = sorted(p.name for p in ce.parts_dir_for(out).iterdir())
        assert left == ["d00_2022.parquet", "d01_2022.parquet"]
        assert "d02_2022 failed: broken" in caplog.text

    def test_progress_counts_every_chip_once(self, tmp_path: Path, aef: str) -> None:
        seen = []

        result = chips_embeddings(
            self.many(tmp_path),
            tmp_path / "o.parquet",
            index=aef,
            workers=4,
            on_progress=lambda done, total: seen.append((done, total)),
        )

        assert len(seen) == result.datasets
        assert seen == sorted(seen)
        assert seen[-1] == (result.chips, result.chips)


class TestBlockCache:
    @pytest.fixture
    def limits(self, tmp_path: Path, aef: str, monkeypatch):
        """Run with ``workers``; gives GDAL's cache limit as the tasks saw it, and after."""
        from rasterio._env import get_gdal_config

        def run(workers: int) -> tuple[set[int], int]:
            seen, real = set(), ce._run_task

            def task(*args):
                real(*args)
                seen.add(get_gdal_config("GDAL_CACHEMAX"))

            with monkeypatch.context() as patch:
                patch.setattr(ce, "_run_task", task)
                path = chips(
                    tmp_path, [(f"d{i}_2022", f"c{i}", chip_box(1000, 0)) for i in range(4)]
                )
                chips_embeddings(path, tmp_path / "o.parquet", index=aef, workers=workers)
            return seen, get_gdal_config("GDAL_CACHEMAX")

        monkeypatch.delenv("GDAL_CACHEMAX", raising=False)
        return run

    def test_is_limited_per_worker_during_the_run(self, limits, monkeypatch) -> None:
        from rasterio._env import get_gdal_config

        before = get_gdal_config("GDAL_CACHEMAX")
        monkeypatch.setattr(ce, "available_memory", lambda: 100 * 1024**3)

        assert limits(3) == ({3 * 1024**3}, before)

    def test_is_at_most_half_of_the_memory(self, limits, monkeypatch, caplog) -> None:
        monkeypatch.setattr(ce, "available_memory", lambda: 8 * 1024**3)

        assert limits(4)[0] == {4 * 1024**3}
        assert "more than once" not in caplog.text
        assert limits(64)[0] == {4 * 1024**3}
        assert "The block cache for 64 worker(s)" in caplog.text
        assert "4 would have enough" in caplog.text

    def test_no_number_of_workers_is_suggested_when_none_fits(
        self, limits, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(ce, "available_memory", lambda: 1024**3)

        assert limits(1)[0] == {1024**3 // 2}
        assert "more than once" in caplog.text
        assert "would have enough" not in caplog.text

    def test_gdal_cachemax_in_the_environment_wins(self, limits, monkeypatch) -> None:
        monkeypatch.setenv("GDAL_CACHEMAX", "123")

        seen, after = limits(3)

        assert seen == {after}  # left as GDAL had it


class TestResume:
    def two_datasets(self, tmp_path: Path) -> Path:
        return chips(
            tmp_path,
            [
                ("ds_2022", "a", chip_box(1000, 1000)),
                ("other_2022", "b", chip_box(2000, 1000)),
            ],
        )

    def test_a_rerun_reuses_finished_datasets(self, tmp_path: Path, aef: str, monkeypatch) -> None:
        path = self.two_datasets(tmp_path)
        out = tmp_path / "o.parquet"
        real = ce._dataset_table
        calls = []

        def stop_after_first(job):
            calls.append(job.dataset)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(job)

        monkeypatch.setattr(ce, "_dataset_table", stop_after_first)
        with pytest.raises(KeyboardInterrupt):
            chips_embeddings(path, out, index=aef, workers=1)
        assert not out.exists()
        assert (ce.parts_dir_for(out) / "ds_2022.parquet").exists()

        calls.clear()
        monkeypatch.setattr(
            ce, "_dataset_table", lambda job: calls.append(job.dataset) or real(job)
        )
        result = chips_embeddings(path, out, index=aef)

        assert calls == ["other_2022"]
        assert result.datasets_resumed == 1
        assert len(table(out)) == 2

    def test_a_part_of_other_chips_is_not_reused(self, tmp_path: Path, aef: str) -> None:
        out = tmp_path / "o.parquet"
        parts = ce.parts_dir_for(out)
        parts.mkdir()
        part, signature = parts / "ds_2022.parquet", ce._signature(2022, aef, False, (1, "old"), 1)
        stale = ce._Job("ds_2022", 2022, 1, None, part, signature, ids=["zzz"])
        stale.results = ce._Results(1)
        ce._write_part(ce._dataset_table(stale), part, signature)

        chips_embeddings(chips(tmp_path, [("ds_2022", "a", chip_box(1000, 1000))]), out, index=aef)

        assert set(table(out)) == {("ds_2022", "a")}

    def test_no_resume_starts_over(self, tmp_path: Path, aef: str) -> None:
        out = tmp_path / "o.parquet"
        parts = ce.parts_dir_for(out)
        parts.mkdir()
        (parts / "junk.parquet").write_text("x")

        chips_embeddings(
            chips(tmp_path, [("ds_2022", "a", chip_box(1000, 1000))]), out, index=aef, resume=False
        )

        assert not parts.exists()


class TestErrors:
    def test_a_dataset_without_a_year_is_refused(self, tmp_path: Path, aef: str) -> None:
        path = chips(tmp_path, [("noyear", "a", chip_box(1000, 1000))])

        with pytest.raises(ChipEmbeddingsError, match="noyear"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef)

    def test_the_year_column_wins_over_the_name(self, tmp_path: Path, aef: str) -> None:
        path = chips(tmp_path, [("noyear", "a", chip_box(1000, 1000))], year=[2022])

        chips_embeddings(path, tmp_path / "o.parquet", index=aef)

        assert table(tmp_path / "o.parquet")[("noyear", "a")][:2] == (2022, 400)

    def test_missing_split_column_is_refused_for_round_one(self, tmp_path: Path, aef: str) -> None:
        path = write_chips(tmp_path / "c.parquet", [("ds_2022", "a", chip_box(1000, 1000))])

        with pytest.raises(ChipEmbeddingsError, match="split_admin2_v1"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef)

    def test_unknown_dataset_is_refused(self, tmp_path: Path, aef: str) -> None:
        path = chips(tmp_path, [("ds_2022", "a", chip_box(1000, 1000))])

        with pytest.raises(ChipEmbeddingsError, match="nope"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef, datasets=["nope"])

    def test_chips_not_in_lon_lat_are_refused(self, tmp_path: Path, aef: str) -> None:
        path = tmp_path / "c.parquet"
        gpd.GeoDataFrame(
            {
                "dataset": ["ds_2022"],
                "id": ["a"],
                "split_admin2_v1": ["train"],
                "license_category": ["attribution"],
            },
            geometry=[chip_box(1000, 1000)],
            crs="EPSG:32631",
        ).to_parquet(path)

        with pytest.raises(ChipEmbeddingsError, match="EPSG:4326"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef)

    def test_duplicate_rows_are_refused(self, tmp_path: Path, aef: str) -> None:
        g = chip_box(1000, 1000)
        path = chips(tmp_path, [("ds_2022", "a", g), ("ds_2022", "a", g)])

        with pytest.raises(ChipEmbeddingsError, match="duplicate"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef)
        with pytest.raises(ChipEmbeddingsError, match="duplicate"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef, all_rows=True)

    def test_two_years_in_one_dataset_are_refused(self, tmp_path: Path, aef: str) -> None:
        g = chip_box(1000, 1000)
        path = chips(tmp_path, [("ds", "a", g), ("ds", "b", g)], year=[2021, 2022])

        with pytest.raises(ChipEmbeddingsError, match="More than one year"):
            chips_embeddings(path, tmp_path / "o.parquet", index=aef)

    def test_a_footprint_across_the_antimeridian_is_left_empty(
        self, tmp_path: Path, aef: str
    ) -> None:
        import geopandas as gpd

        path = tmp_path / "c.parquet"
        gpd.GeoDataFrame(
            {
                "dataset": ["ds_2022"],
                "id": ["a"],
                "split_admin2_v1": ["train"],
                "license_category": ["attribution"],
            },
            geometry=[box(179.99, 10, -179.99, 10.02)],
            crs="EPSG:4326",
        ).to_parquet(path)

        chips_embeddings(path, tmp_path / "o.parquet", index=aef)

        assert table(tmp_path / "o.parquet")[("ds_2022", "a")] == (2022, 0, None, None)

    def test_a_southern_zone_chip_is_read_on_the_shifted_grid(self, tmp_path: Path) -> None:
        # EPSG:32731 stores y + 10,000 km; the chip is at -4,000,000 + ... in EPSG:32631 terms.
        south_y0 = 10_000_000 - 3_000_000  # tile's south edge, as stored
        tile = write_aef_tile(tmp_path / "s.tif", X0, south_y0, SIZE, south_up=True, epsg=32731)
        index = tmp_path / "index.parquet"
        duckdb.sql(
            "COPY (SELECT * FROM (VALUES "
            f"('{tile.path}', 'EPSG:32731', 2022, {X0}, {south_y0}, {X0 + SIZE * 10}, "
            f"{south_y0 + SIZE * 10})) t(path, crs, year, utm_west, utm_south, utm_east, utm_north)) "
            f"TO '{index}' (FORMAT parquet)"
        )
        # In EPSG:32631 terms the tile spans y -3,000,000 .. -2,994,000.
        poly = box(X0 + 1003, -3_000_000 + 1003, X0 + 1203, -3_000_000 + 1203)
        path = write_chips(
            tmp_path / "c.parquet",
            [("ds_2022", "s", poly)],
            split_admin2_v1=["train"],
            license_category=["attribution"],
        )

        chips_embeddings(path, tmp_path / "o.parquet", index=str(index))

        _, pixels, mean, _ = table(tmp_path / "o.parquet")[("ds_2022", "s")]
        assert pixels == 400
        assert mean is not None
