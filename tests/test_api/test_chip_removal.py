"""Removing chips from a written dataset: rows, folders, catalog links and the items mirror."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import duckdb
import geopandas as gpd
import pystac
import pytest
from shapely.geometry import LineString, box

from ftw_dataset_tools.api import chip_removal, pipeline
from ftw_dataset_tools.api.chip_removal import remove_chips
from ftw_dataset_tools.api.config import DatasetConfig

if TYPE_CHECKING:
    from pathlib import Path

#: Two chips in 33TXN and one in 33TXM, so a removal can empty a square or not.
CHIPS = ("ftw-33TXM0102", "ftw-33TXN0102", "ftw-33TXN0103")


def build_dataset(
    fields_file: Path, output_dir: Path, *, stac: dict | None = None, **config: object
) -> pipeline.PipelineContext:
    """A dataset through the stac stage: chips file, masks, items and items.parquet."""
    data: dict = {
        "fields_file": str(fields_file),
        "output_dir": str(output_dir),
        "year": 2024,
        "stages": {
            "masks": {"mask_types": ["semantic_2_class"], "workers": 1},
            "stac": {"crop_calendar": False, **(stac or {})},
            "select_images": {"imagery_mode": "mosaics"},
        },
        **config,
    }
    ctx = pipeline.build_context(DatasetConfig.from_dict(data))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    ctx.chips_base_dir.mkdir(exist_ok=True)
    cells = [box(18.0 + 0.01 * i, 40.0, 18.01 + 0.01 * i, 40.01) for i in range(len(CHIPS))]
    gpd.GeoDataFrame(
        {"id": list(CHIPS), "field_coverage_pct": [20.0] * len(CHIPS)},
        geometry=cells,
        crs="EPSG:4326",
    ).to_parquet(ctx.chips_path)
    fields = [box(c.bounds[0] + 0.002, 40.002, c.bounds[0] + 0.004, 40.004) for c in cells]
    ids = list(range(1, len(fields) + 1))
    gpd.GeoDataFrame({"id": ids}, geometry=fields, crs="EPSG:4326").to_parquet(
        ctx.field_polygons_path
    )
    gpd.GeoDataFrame(
        {"id": ids},
        geometry=[LineString(f.exterior.coords) for f in fields],
        crs="EPSG:4326",
    ).to_parquet(ctx.boundary_lines_path)
    pipeline.stage_masks(ctx)
    pipeline.stage_stac(ctx)
    return ctx


def item_path(ctx: pipeline.PipelineContext, grid_id: str) -> Path:
    square = grid_id.removeprefix("ftw-")[:5]
    item_id = f"{grid_id}_2024"
    return ctx.chips_base_dir / square / item_id / f"{item_id}.json"


def chips_ids(ctx: pipeline.PipelineContext) -> list[str]:
    with duckdb.connect() as con:
        rows = con.execute(f"SELECT id FROM read_parquet('{ctx.chips_path}') ORDER BY id")
        return [row[0] for row in rows.fetchall()]


def items_ids(ctx: pipeline.PipelineContext) -> list[str]:
    with duckdb.connect() as con:
        rows = con.execute(
            f"SELECT id FROM read_parquet('{ctx.output_dir / 'items.parquet'}') ORDER BY id"
        )
        return [row[0] for row in rows.fetchall()]


def catalog_item_ids(ctx: pipeline.PipelineContext) -> list[str]:
    """The item ids the collection reaches through its sub-catalogs."""
    collection = pystac.Collection.from_file(str(ctx.output_dir / "collection.json"))
    return sorted(item.id for item in collection.get_items(recursive=True))


def _collection(ctx: pipeline.PipelineContext) -> dict:
    return json.loads((ctx.output_dir / "collection.json").read_text())


class TestRemoveChips:
    def test_the_chip_leaves_every_output_and_the_others_stay(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        gone = item_path(ctx, "ftw-33TXN0103")

        result = remove_chips(ctx.output_dir, [gone])

        assert result.item_ids == ["ftw-33TXN0103_2024"]
        assert (result.chips_rows, result.items_rows) == (1, 1)
        assert not gone.parent.exists()
        assert chips_ids(ctx) == ["ftw-33TXM0102", "ftw-33TXN0102"]
        assert items_ids(ctx) == ["ftw-33TXM0102_2024", "ftw-33TXN0102_2024"]
        assert catalog_item_ids(ctx) == ["ftw-33TXM0102_2024", "ftw-33TXN0102_2024"]
        # The square keeps its other chip, so its sub-catalog stays.
        assert result.squares_removed == []
        assert (ctx.chips_base_dir / "33TXN" / "catalog.json").is_file()
        assert item_path(ctx, "ftw-33TXN0102").is_file()

    def test_the_collection_assets_describe_the_rewritten_files(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out", stac={"checksums": True})
        before = _collection(ctx)["assets"]

        remove_chips(ctx.output_dir, [item_path(ctx, "ftw-33TXN0103")])

        assets = _collection(ctx)["assets"]
        for key, path in (("chips", ctx.chips_path), ("items", ctx.output_dir / "items.parquet")):
            assert assets[key]["table:row_count"] == 2
            assert assets[key]["file:size"] == path.stat().st_size
            assert assets[key]["file:checksum"] != before[key]["file:checksum"]
        assert assets["fields"] == before["fields"]

    def test_a_square_left_without_chips_loses_its_sub_catalog(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")

        result = remove_chips(ctx.output_dir, [item_path(ctx, "ftw-33TXM0102")])

        assert result.squares_removed == ["33TXM"]
        assert not (ctx.chips_base_dir / "33TXM").exists()
        hrefs = [link["href"] for link in _collection(ctx)["links"]]
        assert not any("33TXM" in href for href in hrefs)
        assert any("33TXN" in href for href in hrefs)
        assert catalog_item_ids(ctx) == ["ftw-33TXN0102_2024", "ftw-33TXN0103_2024"]

    def test_removing_every_chip_removes_the_items_mirror(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")

        remove_chips(ctx.output_dir, [item_path(ctx, chip) for chip in CHIPS])

        assert chips_ids(ctx) == []
        assert not (ctx.output_dir / "items.parquet").exists()
        assert "items" not in _collection(ctx)["assets"]
        assert catalog_item_ids(ctx) == []

    def test_nothing_to_remove_leaves_the_files_alone(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        collection = (ctx.output_dir / "collection.json").read_bytes()

        result = remove_chips(ctx.output_dir, [])

        assert result.item_ids == []
        assert (ctx.output_dir / "collection.json").read_bytes() == collection

    def test_a_removal_stopped_before_the_folders_is_finished_by_the_next(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rows go first: a chip whose folder is left is found and removed again."""
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        gone = item_path(ctx, "ftw-33TXN0103")

        def killed(*_args: object, **_kwargs: object) -> None:
            raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(chip_removal.shutil, "rmtree", killed)
            with pytest.raises(KeyboardInterrupt):
                remove_chips(ctx.output_dir, [gone])
        assert "ftw-33TXN0103" not in chips_ids(ctx)
        assert gone.is_file()

        result = remove_chips(ctx.output_dir, [gone])

        assert (result.chips_rows, result.items_rows) == (0, 0)
        assert not gone.parent.exists()
        assert catalog_item_ids(ctx) == ["ftw-33TXM0102_2024", "ftw-33TXN0102_2024"]

    def test_a_removal_stopped_on_a_square_that_empties_is_finished_by_the_next(
        self, sample_geoparquet_4326: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The collection drops a square's link before the square's catalog goes."""
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out", stac={"checksums": True})
        gone = item_path(ctx, "ftw-33TXM0102")

        def killed(*_args: object, **_kwargs: object) -> None:
            raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(chip_removal.shutil, "rmtree", killed)
            with pytest.raises(KeyboardInterrupt):
                remove_chips(ctx.output_dir, [gone])
        collection = _collection(ctx)
        assert not (ctx.chips_base_dir / "33TXM" / "catalog.json").exists()
        assert not any("33TXM" in link["href"] for link in collection["links"])
        assert collection["assets"]["chips"]["table:row_count"] == 2
        assert collection["assets"]["chips"]["file:size"] == ctx.chips_path.stat().st_size

        remove_chips(ctx.output_dir, [gone])

        assert not (ctx.chips_base_dir / "33TXM").exists()
        assert catalog_item_ids(ctx) == ["ftw-33TXN0102_2024", "ftw-33TXN0103_2024"]

    def test_a_link_to_a_missing_sub_catalog_is_dropped(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        (ctx.chips_base_dir / "33TXM" / "catalog.json").unlink()

        remove_chips(ctx.output_dir, [item_path(ctx, "ftw-33TXN0103")])

        assert not any("33TXM" in link["href"] for link in _collection(ctx)["links"])
        assert catalog_item_ids(ctx) == ["ftw-33TXN0102_2024"]

    def test_a_mirror_already_deleted_loses_its_asset(
        self, sample_geoparquet_4326: Path, tmp_path: Path
    ) -> None:
        """A run stopped after deleting an emptied items.parquet leaves its asset."""
        ctx = build_dataset(sample_geoparquet_4326, tmp_path / "out")
        (ctx.output_dir / "items.parquet").unlink()

        remove_chips(ctx.output_dir, [item_path(ctx, "ftw-33TXN0103")])

        assert "items" not in _collection(ctx)["assets"]

    def test_without_a_collection_only_the_folder_goes(self, tmp_path: Path) -> None:
        chip_dir = tmp_path / "chips" / "33TXN" / "ftw-33TXN0102_2024"
        chip_dir.mkdir(parents=True)
        path = chip_dir / f"{chip_dir.name}.json"
        path.write_text(json.dumps({"id": chip_dir.name, "properties": {}}))

        result = remove_chips(tmp_path, [path])

        assert result.item_ids == ["ftw-33TXN0102_2024"]
        assert not chip_dir.exists()
