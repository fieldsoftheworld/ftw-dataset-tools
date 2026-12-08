"""Tests for README/AGENTS generation."""

import json
from pathlib import Path

import pytest


def _collection_dir(tmp_path: Path):
    """A minimal collection on disk: collection.json, chips/fields parquet, items.parquet."""
    import geopandas as gpd
    from shapely.geometry import box

    chips = gpd.GeoDataFrame(
        {
            "id": ["ftw-33UXP0001", "ftw-33UXP0002"],
            "split": ["train", "test"],
            "field_coverage_pct": [20.0, 70.0],
            "hcat_dominant_code": [3301010101, 3302000000],
            "hcat_dominant_name_en": ["Winter wheat", "Pasture"],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    chips.to_parquet(tmp_path / "ds_chips.parquet")
    fields = gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "hcat:code": [3301010101, 3302000000],
            "hcat:name_en": ["Winter wheat", "Pasture"],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    fields.to_parquet(tmp_path / "ds_fields.parquet")
    items = gpd.GeoDataFrame(
        {
            "id": ["ftw-33UXP0001_2024", "ftw-33UXP0002_2024"],
            "collection": ["ds", "ds"],
            "ftw:split": ["train", "test"],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    items.to_parquet(tmp_path / "items.parquet")
    collection = {
        "type": "Collection",
        "id": "ds",
        "stac_version": "1.1.0",
        "description": "Test chips",
        "title": "Test",
        "license": "CC0-1.0",
        "extent": {
            "spatial": {"bbox": [[0, 0, 2, 1]]},
            "temporal": {"interval": [["2024-01-01T00:00:00Z", "2024-12-31T00:00:00Z"]]},
        },
        "providers": [{"name": "Producer X", "roles": ["producer"], "url": "https://x.example"}],
        "links": [],
        "assets": {
            "fields": {
                "href": "./ds_fields.parquet",
                "type": "application/vnd.apache.parquet",
                "roles": ["data"],
            },
            "chips": {
                "href": "./ds_chips.parquet",
                "type": "application/vnd.apache.parquet",
                "roles": ["data"],
            },
            "items": {
                "href": "./items.parquet",
                "type": "application/vnd.apache.parquet",
                "roles": ["collection-mirror"],
            },
        },
        "item_assets": {"semantic_2class_mask": {"type": "image/tiff", "roles": ["labels"]}},
        "ftw:split_type": "block3x3",
    }
    (tmp_path / "collection.json").write_text(json.dumps(collection, indent=2))
    return (
        tmp_path / "collection.json",
        tmp_path / "ds_chips.parquet",
        tmp_path / "ds_fields.parquet",
    )


class TestCollectStats:
    def test_counts_and_crops(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats

        _, chips, fields = _collection_dir(tmp_path)
        stats = collect_stats(tmp_path, chips, fields)

        assert stats["chips_total"] == 2
        assert stats["split_counts"] == {"train": 1, "test": 1}
        assert stats["fields_total"] == 2
        assert [c for c, _, _ in stats["top_crops"]] == [3301010101, 3302000000]
        assert stats["imagery"] is None
        assert "id" in stats["field_columns"]
        assert stats["field_ids_unique"] is True

    def test_repeated_field_ids_are_measured(self, tmp_path: Path) -> None:
        """An old output dir can still repeat ids; the docs must not claim otherwise."""
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.docs import collect_stats, render_agents

        _, chips, fields = _collection_dir(tmp_path)
        gpd.GeoDataFrame(
            {"id": [1, 1], "source_id": ["1", "1"]},
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs="EPSG:4326",
        ).to_parquet(fields)
        stats = collect_stats(tmp_path, chips, fields)
        assert stats["field_ids_unique"] is False

        agents = render_agents({"title": "T", "links": []}, stats, [])
        assert "unique in this table" not in agents
        assert "`source_id`" not in agents

    def test_dropped_hidden_fields_are_reported(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import hidden_fields
        from ftw_dataset_tools.api.docs import collect_stats, render_agents, render_readme

        _, chips, fields = _collection_dir(tmp_path)
        assert collect_stats(tmp_path, chips, fields)["hidden_fields"] is None
        text = render_agents(
            {"title": "T", "links": []}, collect_stats(tmp_path, chips, fields), []
        )
        assert "left out of the masks" not in text

        gpd.GeoDataFrame(
            {"id": [1, 2, 3]}, geometry=[box(0, 0, 1, 1)] * 2 + [box(1, 0, 2, 1)], crs="EPSG:4326"
        ).to_parquet(fields)
        hidden_fields.drop_hidden_fields(fields, fields)
        stats = collect_stats(tmp_path, chips, fields)

        assert stats["hidden_fields"]["dropped"] == 1
        line = (
            "1 field was left out of the masks, boundary lines, per-chip outlines and chip "
            "statistics because at least 95% of it lies under fields drawn over it in the "
            "instance mask (duplicate or nested polygons the mask can't show). The full fields "
            "table (`fields`) still has it."
        )
        assert line in render_agents({"title": "T", "links": []}, stats, [])
        assert line in render_readme({"links": []}, stats, [], {})

    def test_several_dropped_hidden_fields_are_plural(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import hidden_fields
        from ftw_dataset_tools.api.docs import collect_stats, render_agents

        _, chips, fields = _collection_dir(tmp_path)
        gpd.GeoDataFrame(
            {"id": [1, 2, 3]}, geometry=[box(0, 0, 1, 1)] * 3, crs="EPSG:4326"
        ).to_parquet(fields)
        hidden_fields.drop_hidden_fields(fields, fields)
        stats = collect_stats(tmp_path, chips, fields)

        text = render_agents({"title": "T", "links": []}, stats, [])
        assert "2 fields were left out" in text
        assert "at least 95% of each lies under" in text
        assert "still has them." in text
        assert "2 left out because they lie under other fields" in text

    def test_nothing_dropped_says_nothing(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api import hidden_fields
        from ftw_dataset_tools.api.docs import collect_stats, render_agents

        _, chips, fields = _collection_dir(tmp_path)
        hidden_fields.drop_hidden_fields(fields, fields)  # the fixture has no hidden fields
        stats = collect_stats(tmp_path, chips, fields)

        assert stats["hidden_fields"]["dropped"] == 0
        text = render_agents({"title": "T", "links": []}, stats, [])
        assert "left out" not in text

    def test_split_type_from_collection_or_config(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats

        _, chips, fields = _collection_dir(tmp_path)

        # Falls back to the collection's ftw:split_type when no config is given.
        assert collect_stats(tmp_path, chips, fields)["split_type"] == "block3x3"

        # An explicit config_dict split_type takes precedence.
        stats = collect_stats(
            tmp_path,
            chips,
            fields,
            {"stages": {"splits": {"split_type": "random-uniform"}}},
        )
        assert stats["split_type"] == "random-uniform"


class TestWriteDocs:
    def test_readme_and_agents_are_computed_and_linked(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        styles = []
        paths = write_docs(
            tmp_path,
            coll_path,
            chips,
            fields,
            styles,
            {"stages": {"splits": {"split_type": "block3x3"}}},
        )

        assert [p.name for p in paths] == ["README.md", "AGENTS.md"]
        readme = (tmp_path / "README.md").read_text()
        assert "# Test" in readme
        assert "| train | 1 |" in readme and "| test | 1 |" in readme
        assert "Winter wheat" in readme
        assert "[Producer X](https://x.example)" in readme
        assert "https://" not in readme.replace("](https://", "")  # every URL is a markdown link

        agents = (tmp_path / "AGENTS.md").read_text()
        assert "## Overview" in agents and "## Example queries" in agents
        assert "read_parquet('items.parquet')" in agents
        assert "-- result:" in agents  # queries were executed and results inlined
        assert "```sql" in agents

    def test_the_spatial_query_runs_in_a_fresh_session(self, tmp_path: Path, monkeypatch) -> None:
        import re

        import duckdb

        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        write_docs(tmp_path, coll_path, chips, fields, [], {})
        agents = (tmp_path / "AGENTS.md").read_text()
        block = agents.split("### Field polygons intersecting one chip", 1)[1]
        sql = re.search(r"```sql\n(.*?)\n-- result: (.*?)\n", block, re.S)
        assert sql.group(1).startswith("INSTALL spatial; LOAD spatial;")

        monkeypatch.chdir(tmp_path)  # the docs say to run them from the collection directory
        con = duckdb.connect()
        try:
            con.execute(sql.group(1).split(";\n", 1)[0] + ";")  # INSTALL / LOAD
            rows = con.execute(sql.group(1).split("\n", 1)[1]).fetchall()
        finally:
            con.close()
        assert str(rows[0][0]) == sql.group(2)

    def test_no_split_means_no_split_counts_or_query(self, tmp_path: Path) -> None:
        """The per-chip split is off by default: no split column, no ftw:split, no
        ftw:split_type, and the documents say nothing about splits."""
        import geopandas as gpd

        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        gpd.read_parquet(chips).drop(columns=["split"]).to_parquet(chips)
        items = tmp_path / "items.parquet"
        gpd.read_parquet(items).drop(columns=["ftw:split"]).to_parquet(items)
        collection = json.loads(coll_path.read_text())
        del collection["ftw:split_type"]
        coll_path.write_text(json.dumps(collection))

        write_docs(tmp_path, coll_path, chips, fields, [], {"stages": {"splits": {}}})

        readme = (tmp_path / "README.md").read_text()
        agents = (tmp_path / "AGENTS.md").read_text()
        assert "benchmark split" not in readme
        assert "Splits assigned" not in readme
        assert "Chips per split" not in agents
        assert "ftw:split" not in agents
        assert "pre-assigned" not in readme + agents

    def test_agents_only(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        paths = write_docs(tmp_path, coll_path, chips, fields, [], {}, readme=False)

        assert [p.name for p in paths] == ["AGENTS.md"]
        assert not (tmp_path / "README.md").exists()


def _minimal_collection_dir(tmp_path: Path):
    """A collection whose chips carry only id and field_coverage_pct."""
    import geopandas as gpd
    from shapely.geometry import box

    gpd.GeoDataFrame(
        {"id": ["a", "b"], "field_coverage_pct": [10.0, 90.0]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    ).to_parquet(tmp_path / "min_chips.parquet")
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
        tmp_path / "min_fields.parquet"
    )
    gpd.GeoDataFrame(
        {"id": ["a", "b"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    ).to_parquet(tmp_path / "items.parquet")
    collection = {
        "type": "Collection",
        "id": "min",
        "description": "Minimal",
        "title": "Minimal",
        "license": "CC-BY-4.0",
        "links": [],
        "assets": {
            "chips": {"href": "./min_chips.parquet"},
            "fields": {"href": "./min_fields.parquet"},
            "items": {"href": "./items.parquet"},
        },
    }
    (tmp_path / "collection.json").write_text(json.dumps(collection))
    return (
        tmp_path / "collection.json",
        tmp_path / "min_chips.parquet",
        tmp_path / "min_fields.parquet",
    )


class TestDegradedCollection:
    def test_absent_columns_degrade_rather_than_placeholder(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats, write_docs

        coll_path, chips, fields = _minimal_collection_dir(tmp_path)
        stats = collect_stats(tmp_path, chips, fields)

        assert stats["split_counts"] == {}
        assert stats["top_crops"] == []
        assert stats["mask_types"] == []
        assert stats["imagery"] is None
        assert stats["coverage_quantiles"][50] == 50.0

        paths = write_docs(tmp_path, coll_path, chips, fields, [], {})
        assert [p.name for p in paths] == ["README.md", "AGENTS.md"]

        readme = (tmp_path / "README.md").read_text()
        assert "| split | chips |" not in readme
        assert "## Crops" not in readme
        assert "## Styles" not in readme
        assert "| percentile | field coverage |" in readme

        agents = (tmp_path / "AGENTS.md").read_text()
        # Queries whose columns are absent are dropped, not printed with an error.
        assert "ftw:split" not in agents
        assert "hcat_dominant_code" not in agents
        assert "ORDER BY field_coverage_pct DESC" in agents
        assert "This collection stands alone" in agents


class TestVia:
    def test_via_link_is_a_markdown_link(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents, render_readme

        collection = {
            "title": "Test",
            "description": "d",
            "links": [{"rel": "via", "href": "https://src.example", "title": "Source X"}],
            "providers": [{"name": "No URL Provider", "roles": ["licensor"]}],
        }
        stats = {
            "chips_total": 1,
            "fields_total": 0,
            "split_counts": {},
            "coverage_quantiles": {},
            "top_crops": [],
            "imagery": None,
            "mask_types": [],
            "chip_columns": [],
            "item_properties": [],
        }
        readme = render_readme(collection, stats, [], {})
        assert "[Source X](https://src.example)" in readme
        assert "- No URL Provider: licensor" in readme
        assert "https://" not in readme.replace("](https://", "")

        agents = render_agents(collection, stats, [])
        assert "[Source X](https://src.example)" in agents
        assert "https://" not in agents.replace("](https://", "")


class TestRegisterDocsAssets:
    """Tests for JSON-editing the saved collection with tiles, styles and docs."""

    def _styles(self, tmp_path: Path):
        from ftw_dataset_tools.api.styles import StyleResult

        styles_dir = tmp_path / "styles"
        styles_dir.mkdir(exist_ok=True)
        for style_id in ("split", "outline"):
            (styles_dir / f"{style_id}.json").write_text("{}")
        return [
            StyleResult("split", styles_dir / "split.json", "Chips by split", [], True),
            StyleResult("outline", styles_dir / "outline.json", "Field outlines", [], False),
        ]

    def _tiles(self, tmp_path: Path) -> dict[str, Path]:
        for name in ("chips.pmtiles", "fields.pmtiles"):
            (tmp_path / name).write_bytes(b"PMTiles" * 10)
        return {
            "chips_tiles": tmp_path / "chips.pmtiles",
            "fields_tiles": tmp_path / "fields.pmtiles",
        }

    def test_registers_tiles_styles_and_docs(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import register_docs_assets

        coll_path, _, _ = _collection_dir(tmp_path)
        docs = [tmp_path / "README.md", tmp_path / "AGENTS.md"]
        for doc in docs:
            doc.write_text("# doc")

        register_docs_assets(
            coll_path,
            tiles=self._tiles(tmp_path),
            styles=self._styles(tmp_path),
            docs=docs,
        )

        coll = json.loads(coll_path.read_text())
        chips_tiles = coll["assets"]["chips_tiles"]
        assert chips_tiles["type"] == "application/vnd.pmtiles"
        assert chips_tiles["roles"] == ["visual"]
        assert chips_tiles["title"] == "Chips (PMTiles)"
        assert chips_tiles["href"] == "./chips.pmtiles"
        assert chips_tiles["file:size"] == (tmp_path / "chips.pmtiles").stat().st_size
        assert coll["assets"]["fields_tiles"]["title"] == "Field boundaries (PMTiles)"
        assert coll["assets"]["fields_tiles"]["href"] == "./fields.pmtiles"

        default_style = coll["assets"]["style-split"]
        assert default_style["type"] == "application/vnd.mapbox.style+json"
        assert default_style["roles"] == ["style", "default"]
        assert default_style["title"] == "Chips by split"
        assert default_style["href"] == "./styles/split.json"
        assert coll["assets"]["style-outline"]["roles"] == ["style"]

        links = {(link["rel"], link["href"]): link for link in coll["links"]}
        assert links[("describedby", "./README.md")]["type"] == "text/markdown"
        assert links[("describedby", "./README.md")]["title"] == "Collection README"
        assert links[("agents", "./AGENTS.md")]["title"] == "Collection agent guide"

    def test_preserves_existing_keys_and_appends(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import register_docs_assets

        coll_path, _, _ = _collection_dir(tmp_path)
        before = json.loads(coll_path.read_text())

        register_docs_assets(coll_path, tiles={}, styles=[], docs=[tmp_path / "README.md"])

        coll = json.loads(coll_path.read_text())
        assert list(coll)[: len(before)] == list(before)  # top-level key order preserved
        assert list(coll["assets"])[:3] == list(before["assets"])[:3]
        assert coll["assets"]["fields"] == before["assets"]["fields"]
        assert coll_path.read_text().startswith('{\n  "type"')  # indent 2

    def test_is_idempotent(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import register_docs_assets

        coll_path, _, _ = _collection_dir(tmp_path)
        docs = [tmp_path / "README.md", tmp_path / "AGENTS.md"]
        for doc in docs:
            doc.write_text("# doc")
        kwargs = {"tiles": self._tiles(tmp_path), "styles": self._styles(tmp_path), "docs": docs}

        register_docs_assets(coll_path, **kwargs)
        first = coll_path.read_text()
        register_docs_assets(coll_path, **kwargs)
        second = coll_path.read_text()

        assert first == second
        coll = json.loads(second)
        rels = [link["rel"] for link in coll["links"]]
        assert rels.count("describedby") == 1 and rels.count("agents") == 1
        assert len([k for k in coll["assets"] if k.startswith("style-")]) == 2

    def test_only_written_docs_are_linked(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import register_docs_assets

        coll_path, _, _ = _collection_dir(tmp_path)
        (tmp_path / "AGENTS.md").write_text("# doc")

        register_docs_assets(coll_path, tiles={}, styles=[], docs=[tmp_path / "AGENTS.md"])

        coll = json.loads(coll_path.read_text())
        rels = {link["rel"] for link in coll["links"]}
        assert rels == {"agents"}


def _stats(**overrides) -> dict:
    """A stats dict with every optional measurement empty, for renderer-level tests."""
    stats = {
        "chips_total": 2,
        "fields_total": 0,
        "split_counts": {},
        "coverage_quantiles": {},
        "top_crops": [],
        "imagery": None,
        "mask_types": [],
        "chip_columns": [],
        "item_properties": [],
    }
    stats.update(overrides)
    return stats


class TestConditionalProse:
    """ "Suggested uses" and "Limitations" only claim what the data supports."""

    def test_imagery_limitation_only_when_imagery_present(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        collection = {"title": "T", "description": "d", "links": []}
        without = render_readme(collection, _stats(), [], {})
        assert "crop calendar" not in without
        assert "imagery" not in without.lower()

        imagery = {
            "chips_with_imagery": 2,
            "chips_with_scenes": 2,
            "chips_with_mosaics": 0,
            "planting": {
                "min": "2024-04-01T10:00:00Z",
                "max": "2024-04-20T10:00:00Z",
                "cloud_cover_avg": 3.5,
                "cloud_cover_max": 7.0,
            },
            "harvest": {"min": "2024-08-01T10:00:00Z", "max": "2024-08-20T10:00:00Z"},
        }
        with_imagery = render_readme(collection, _stats(imagery=imagery), [], {})
        assert "2 chips have Sentinel-2 scenes selected" in with_imagery
        assert "2024-04-01T10:00:00Z and 2024-04-20T10:00:00Z" in with_imagery
        assert "3.5% cloud cover" in with_imagery
        assert "Harvest imagery was acquired between 2024-08-01T10:00:00Z" in with_imagery
        assert "crop calendar" in with_imagery

    def test_mosaics_only_carry_the_mosaic_caveat_not_the_scene_one(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents, render_readme

        collection = {"title": "T", "description": "d", "links": []}
        imagery = {"chips_with_imagery": 4, "chips_with_scenes": 0, "chips_with_mosaics": 4}
        for text in (
            render_readme(collection, _stats(imagery=imagery), [], {}),
            render_agents(collection, _stats(imagery=imagery), []),
        ):
            assert "crop calendar" not in text
            assert "ftw:nodata_pct" in text
            assert "ftw:q1_nodata_pct" not in text

    def test_mosaic_caveat_points_to_the_chip_properties_when_present(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        imagery = {"chips_with_imagery": 4, "chips_with_scenes": 0, "chips_with_mosaics": 4}
        properties = [f"ftw:q{n}_nodata_pct" for n in range(1, 5)]
        stats = _stats(imagery=imagery, item_properties=properties)

        readme = render_readme({"title": "T", "description": "d", "links": []}, stats, [], {})

        assert "`ftw:q1_nodata_pct` to `ftw:q4_nodata_pct` on the chip item" in readme

    def test_crop_suggestion_only_when_crops_measured(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        collection = {"title": "T", "description": "d", "links": []}
        assert "HCAT" not in render_readme(collection, _stats(), [], {})
        with_crops = render_readme(
            collection, _stats(top_crops=[(3301010101, "Winter wheat", 1.0)]), [], {}
        )
        assert "harmonized HCAT codes" in with_crops

    def test_grid_suggestion_only_when_chips_carry_an_id(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        collection = {"title": "T", "description": "d", "links": []}
        assert "grid" not in render_readme(collection, _stats(), [], {})
        with_id = render_readme(collection, _stats(chip_columns=["id", "geometry"]), [], {})
        assert "grid" in with_id

    def test_split_claim_only_when_splits_measured(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        collection = {"title": "T", "description": "d", "links": []}
        assert "split" not in render_readme(collection, _stats(), [], {})
        with_splits = render_readme(collection, _stats(split_counts={"train": 2}), [], {})
        assert "pre-assigned" in with_splits

    def test_minimal_collection_readme_never_mentions_imagery(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _minimal_collection_dir(tmp_path)
        write_docs(tmp_path, coll_path, chips, fields, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert "imagery" not in readme.lower()
        assert "Sentinel" not in readme
        assert "HCAT" not in readme


class TestStylesSection:
    def test_lists_style_titles_and_marks_the_default(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme
        from ftw_dataset_tools.api.styles import StyleResult

        styles = [
            StyleResult("split", Path("styles/split.json"), "Chips by split", [], True),
            StyleResult("outline", Path("styles/outline.json"), "Field outlines", [], False),
        ]
        readme = render_readme({"title": "T", "links": []}, _stats(), styles, {})

        assert "## Styles" in readme
        assert "- **Chips by split** (the default view):" in readme
        assert "- **Field outlines**:" in readme
        assert "train / val / test" in readme
        assert "for reading the boundaries themselves" in readme


class TestImageryStats:
    def test_reads_season_child_items_from_disk(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import imagery_stats

        chip_dir = tmp_path / "chips" / "33UXP" / "ftw-33UXP0001"
        chip_dir.mkdir(parents=True)
        (chip_dir / "ftw-33UXP0001.json").write_text(json.dumps({"id": "ftw-33UXP0001"}))
        for season, when, cloud in (
            ("planting", "2024-04-05T10:00:00Z", 2.0),
            ("harvest", "2024-08-11T10:00:00Z", 8.0),
        ):
            (chip_dir / f"ftw-33UXP0001_{season}_s2.json").write_text(
                json.dumps(
                    {
                        "id": f"ftw-33UXP0001_{season}_s2",
                        "properties": {
                            "ftw:season": season,
                            "datetime": when,
                            "eo:cloud_cover": cloud,
                        },
                    }
                )
            )

        stats = imagery_stats(tmp_path)

        assert stats is not None
        assert stats["chips_with_imagery"] == 1
        assert stats["planting"]["min"] == "2024-04-05T10:00:00Z"
        assert stats["planting"]["cloud_cover_max"] == 2.0
        assert stats["harvest"]["max"] == "2024-08-11T10:00:00Z"

    def test_reads_every_chip_from_a_mirror_without_a_parent_column(self, tmp_path: Path) -> None:
        """The stac-geoparquet mirror has no parent column: the chip comes from the child id.

        A partial update (benchmark catalog add_chips) stages only the added chips, so the
        item JSON on disk holds a few of them; the count must still be every chip's.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        from ftw_dataset_tools.api.docs import imagery_stats

        ids, seasons = [], []
        for chip in ("ftw-33UXP0001_2024", "ftw-33UXP0003_2024"):
            ids.append(chip)
            seasons.append(None)
            for quarter in ("q1", "q2", "q3", "q4"):
                ids.append(f"{chip}_{quarter}_s2")
                seasons.append(quarter)
        # Mosaic children have no datetime; rustac writes the column as a UTC timestamp.
        pq.write_table(
            pa.table(
                {
                    "id": ids,
                    "ftw:season": seasons,
                    "datetime": pa.array([None] * 10, pa.timestamp("us", tz="UTC")),
                }
            ),
            tmp_path / "items.parquet",
        )
        chip_dir = tmp_path / "chips" / "33UXP" / "ftw-33UXP0003_2024"
        chip_dir.mkdir(parents=True)
        (chip_dir / "ftw-33UXP0003_2024_q1_s2.json").write_text(
            json.dumps({"id": "ftw-33UXP0003_2024_q1_s2", "properties": {"ftw:season": "q1"}})
        )

        stats = imagery_stats(tmp_path)

        assert stats is not None
        assert stats["chips_with_mosaics"] == 2

    def test_mirror_scene_dates_read_as_utc_strings(self, tmp_path: Path) -> None:
        """Timestamps from the mirror come out as the item JSON writes them, in any time zone."""
        import os
        import time
        from datetime import UTC, datetime

        import pyarrow as pa
        import pyarrow.parquet as pq

        from ftw_dataset_tools.api.docs import imagery_stats

        when = [
            None,
            datetime(2024, 4, 2, 10, 20, 30, tzinfo=UTC),
            datetime(2024, 8, 11, 23, 30, 0, tzinfo=UTC),
            datetime(2024, 5, 1, tzinfo=UTC),
        ]
        pq.write_table(
            pa.table(
                {
                    "id": ["ftw-a_2024", "ftw-a_2024_planting_s2", "ftw-a_2024_harvest_s2", "junk"],
                    "ftw:season": [None, "planting", "harvest", "planting"],
                    "datetime": pa.array(when, pa.timestamp("us", tz="UTC")),
                }
            ),
            tmp_path / "items.parquet",
        )
        old_tz = os.environ.get("TZ")
        os.environ["TZ"] = "America/Los_Angeles"
        time.tzset()
        try:
            stats = imagery_stats(tmp_path)
        finally:
            if old_tz is None:
                os.environ.pop("TZ")
            else:
                os.environ["TZ"] = old_tz
            time.tzset()

        assert stats is not None
        assert stats["chips_with_scenes"] == 1, "a row whose id names no chip is left out"
        assert stats["planting"]["min"] == "2024-04-02T10:20:30Z"
        assert stats["harvest"]["max"] == "2024-08-11T23:30:00Z"

    def test_returns_none_without_child_items(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import imagery_stats

        assert imagery_stats(tmp_path) is None

    def test_mosaic_quarters_are_described_as_mosaics(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import _imagery_block, imagery_stats

        chip_dir = tmp_path / "chips" / "33UXP" / "ftw-33UXP0001"
        chip_dir.mkdir(parents=True)
        for quarter in ("q1", "q2", "q3", "q4"):
            (chip_dir / f"ftw-33UXP0001_{quarter}_s2.json").write_text(
                json.dumps(
                    {"id": f"ftw-33UXP0001_{quarter}_s2", "properties": {"ftw:season": quarter}}
                )
            )

        stats = imagery_stats(tmp_path)
        text = _imagery_block({"imagery": stats})

        assert stats is not None
        assert set(stats) >= {"q1", "q4"}
        assert text.startswith("1 chips have Sentinel-2 quarterly cloudless mosaics")
        assert "planting" not in text

    def test_each_mode_is_counted_on_its_own(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import _imagery_block, imagery_stats

        chips = {"ftw-a": ("planting", "harvest", "q1", "q2", "q3", "q4"), "ftw-b": ("planting",)}
        for chip, slots in chips.items():
            chip_dir = tmp_path / "chips" / "33UXP" / chip
            chip_dir.mkdir(parents=True)
            for slot in slots:
                properties = {"ftw:season": slot, "datetime": "2024-06-01T00:00:00Z"}
                (chip_dir / f"{chip}_{slot}_s2.json").write_text(
                    json.dumps({"id": f"{chip}_{slot}_s2", "properties": properties})
                )

        text = _imagery_block({"imagery": imagery_stats(tmp_path)})

        assert text.startswith("2 chips have Sentinel-2 scenes selected for them")
        assert "Planting imagery" in text
        assert "1 chips have Sentinel-2 quarterly cloudless mosaics" in text


class TestRegisterDocsAssetsPruning:
    """A rerun that produces less must leave the collection describing only what exists."""

    def _register(self, coll_path: Path, tmp_path: Path, **kwargs):
        from ftw_dataset_tools.api.docs import register_docs_assets

        helper = TestRegisterDocsAssets()
        defaults = {
            "tiles": helper._tiles(tmp_path),
            "styles": helper._styles(tmp_path),
            "docs": [tmp_path / "README.md", tmp_path / "AGENTS.md"],
        }
        for doc in defaults["docs"]:
            doc.write_text("# doc")
        defaults.update(kwargs)
        register_docs_assets(coll_path, **defaults)

    def _with_links(self, tmp_path: Path) -> Path:
        """The shared collection, plus the links the stac stage really writes."""
        coll_path, _, _ = _collection_dir(tmp_path)
        collection = json.loads(coll_path.read_text())
        collection["links"] = [
            {"rel": "root", "href": "./collection.json", "type": "application/json"},
            {"rel": "child", "href": "./chips/33UXP/collection.json"},
            {"rel": "via", "href": "https://x.example/collection.json"},
        ]
        coll_path.write_text(json.dumps(collection, indent=2))
        return coll_path

    def test_dropped_tiles_and_styles_are_removed(self, tmp_path: Path) -> None:
        coll_path = self._with_links(tmp_path)

        self._register(coll_path, tmp_path)
        self._register(coll_path, tmp_path, tiles={}, styles=[])

        coll = json.loads(coll_path.read_text())
        assert "chips_tiles" not in coll["assets"] and "fields_tiles" not in coll["assets"]
        assert [k for k in coll["assets"] if k.startswith("style-")] == []
        # The documents this run still produced stay linked.
        rels = {link["rel"] for link in coll["links"]}
        assert {"describedby", "agents"} <= rels

    def test_dropped_docs_lose_their_links(self, tmp_path: Path) -> None:
        coll_path = self._with_links(tmp_path)

        self._register(coll_path, tmp_path)
        self._register(coll_path, tmp_path, docs=[tmp_path / "AGENTS.md"])

        coll = json.loads(coll_path.read_text())
        rels = [link["rel"] for link in coll["links"]]
        assert "describedby" not in rels
        assert rels.count("agents") == 1
        # Tiles and styles were still produced, so they stay.
        assert "chips_tiles" in coll["assets"]

    def test_unrelated_assets_and_links_survive_pruning(self, tmp_path: Path) -> None:
        coll_path = self._with_links(tmp_path)
        before = json.loads(coll_path.read_text())

        self._register(coll_path, tmp_path)
        self._register(coll_path, tmp_path, tiles={}, styles=[], docs=[])

        coll = json.loads(coll_path.read_text())
        assert list(coll["assets"]) == list(before["assets"])
        for key in ("fields", "chips", "items"):
            assert coll["assets"][key] == before["assets"][key]
        assert coll["links"] == before["links"]

    def test_pruning_leaves_a_steady_state_idempotent(self, tmp_path: Path) -> None:
        coll_path = self._with_links(tmp_path)

        self._register(coll_path, tmp_path)
        self._register(coll_path, tmp_path, tiles={}, styles=[])
        first = coll_path.read_text()
        self._register(coll_path, tmp_path, tiles={}, styles=[])

        assert coll_path.read_text() == first


class TestSplitQualityNote:
    """AGENTS.md's split caveat matches how splits were actually assigned."""

    def test_block_split_says_spatially_blocked(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(split_counts={"train": 2}, split_type="block3x3")

        agents = render_agents(collection, stats, [])

        assert "spatially blocked" in agents

    def test_random_uniform_split_warns_about_possible_leakage(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(split_counts={"train": 2}, split_type="random-uniform")

        agents = render_agents(collection, stats, [])

        assert "uniformly at random" in agents
        assert "spatially blocked" not in agents

    def test_predefined_split_credits_the_source_dataset(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(split_counts={"train": 2}, split_type="predefined")

        agents = render_agents(collection, stats, [])

        assert "source dataset" in agents
        assert "spatially blocked" not in agents
        assert "uniformly at random" not in agents

    def test_unknown_split_type_omits_the_note(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(split_counts={"train": 2}, split_type=None)

        agents = render_agents(collection, stats, [])

        assert "spatially blocked" not in agents
        assert "uniformly at random" not in agents
        assert "source dataset" not in agents

    def test_no_split_column_omits_the_note_even_with_a_split_type(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(split_type="block3x3")

        agents = render_agents(collection, stats, [])

        assert "spatially blocked" not in agents


class TestSchemaNotes:
    """gzd/mgrs_10km/hcat_top and the ftw:hcat_* properties get real descriptions."""

    def test_field_id_columns_are_explained(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(
            field_columns=["id", "crop:name", "source_id", "other_crop_names"],
            field_ids_unique=True,
        )

        agents = render_agents(collection, stats, [])

        assert "- `id`: field identifier, unique in this table" in agents
        assert "- `source_id`: the field's id in the source dataset" in agents
        assert "- `other_crop_names`: for a parcel the source declared more than once" in agents
        assert "`crop:name`" not in agents

    def test_grid_columns_have_specific_notes(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(chip_columns=["gzd", "mgrs_10km", "hcat_top"])

        agents = render_agents(collection, stats, [])

        assert "carried through from the source dataset" not in agents
        assert "MGRS grid zone designator" in agents
        assert "MGRS 100 km square plus 10 km cell identifier" in agents
        assert "ordered by share (top 5)" in agents

    def test_ftw_hcat_properties_reuse_the_chip_column_notes(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(
            item_properties=[
                "ftw:hcat_dominant_code",
                "ftw:hcat_dominant_name_en",
                "ftw:hcat_dominant_pct",
                "ftw:hcat_top",
            ]
        )

        agents = render_agents(collection, stats, [])

        assert "see the item JSON" not in agents
        assert "ordered by share (top 5)" in agents

    def test_land_cover_columns_and_properties_have_notes(self) -> None:
        from ftw_dataset_tools.api import land_cover
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": []}
        stats = _stats(
            chip_columns=list(land_cover.OUTPUT_COLUMNS),
            item_properties=[f"ftw:{col}" for col in land_cover.OUTPUT_COLUMNS],
        )

        agents = render_agents(collection, stats, [])

        assert "carried through from the source dataset" not in agents
        assert "see the item JSON" not in agents
        assert "the nearest year was used" in agents

    def test_admin_columns_and_properties_have_notes(self) -> None:
        from ftw_dataset_tools.api import admin_names
        from ftw_dataset_tools.api.docs import render_agents

        stats = _stats(
            chip_columns=list(admin_names.OUTPUT_COLUMNS),
            item_properties=[f"ftw:{col}" for col in admin_names.OUTPUT_COLUMNS],
        )

        agents = render_agents({"title": "T", "links": []}, stats, [])

        assert "carried through from the source dataset" not in agents
        assert "FAO GAUL 2024" in agents
        assert "Empty when GAUL has no name for the unit" in agents
        assert "the chip touches no unit" in agents

    def test_quarter_nodata_properties_have_notes(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        properties = [f"ftw:q{n}_nodata_pct" for n in range(1, 5)]
        agents = render_agents({"title": "T", "links": []}, _stats(item_properties=properties), [])

        assert "see the item JSON" not in agents
        assert "the Q3 mosaic has no data for" in agents
        assert "absent when the chip has no Q3 mosaic" in agents


class TestLicenseLink:
    """README/AGENTS license mentions link out when there is somewhere to link to."""

    def test_spdx_license_links_to_spdx_org(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        collection = {"license": "CC-BY-4.0", "links": []}

        text = _readme_provenance(collection, {})

        assert "[CC-BY-4.0](https://spdx.org/licenses/CC-BY-4.0.html)" in text

    def test_other_license_with_titled_rel_link_uses_the_title(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        collection = {
            "license": "other",
            "links": [
                {"rel": "license", "href": "https://x.example/terms", "title": "Custom Terms"}
            ],
        }

        text = _readme_provenance(collection, {})

        assert "[Custom Terms](https://x.example/terms)" in text

    def test_non_commercial_license_says_so_even_with_a_generic_link_title(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        nma = (
            "https://www.geoportal.lt/metadata-catalog/catalog/search/resource/details.page"
            "?uuid=%7B7AF3F5B2-DC58-4EC5-916C-813E994B2DCF%7D"
        )
        collection = {
            "license": "other",
            "links": [{"rel": "license", "href": nma, "title": "License"}],
        }

        text = _readme_provenance(collection, {})

        title = "Non-commercial use only (National Paying Agency, Lithuania)"
        assert f"- Field polygon license: [{title}]({nma})" in text

    def test_other_license_with_untitled_rel_link_uses_a_generic_title(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        collection = {
            "license": "proprietary",
            "links": [{"rel": "license", "href": "https://x.example/terms"}],
        }

        text = _readme_provenance(collection, {})

        assert "[License terms](https://x.example/terms)" in text

    def test_other_license_without_a_rel_link_is_bare(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        collection = {"license": "other", "links": []}

        text = _readme_provenance(collection, {})

        assert "Field polygon license: other" in text
        assert "[other]" not in text

    def test_agents_overview_links_the_license_too(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        collection = {"title": "T", "links": [], "license": "CC0-1.0"}

        agents = render_agents(collection, _stats(), [])

        assert "Field polygon license: [CC0-1.0](https://spdx.org/licenses/CC0-1.0.html)." in agents

    def test_the_license_line_leaves_out_the_embeddings_license(self) -> None:
        from ftw_dataset_tools.api.docs import _license_link

        collection = {
            "license": "other",
            "links": [
                {
                    "rel": "license",
                    "href": "https://x.example/olmoearth",
                    "title": "OlmoEarth Artifact License",
                    "ftw:applies_to": "field_embeddings",
                },
                {"rel": "license", "href": "https://rkg.gov.si/vstop/", "title": "License"},
            ],
        }

        assert _license_link(collection) == (
            "[Public data, no use restrictions, cite the source (Javno dostopni podatki, "
            "ni omejitve uporabe, citiranje vira obvezno)](https://rkg.gov.si/vstop/)"
        )


class TestUnscopedOlmoEarthLicense:
    def test_an_unscoped_olmoearth_link_is_not_the_dataset_license(self) -> None:
        from ftw_dataset_tools.api.docs import _license_link

        olmoearth = "https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/LICENSE.txt"
        collection = {
            "license": "other",
            "links": [
                {"rel": "license", "href": olmoearth, "title": "OlmoEarth Artifact License"},
                {"rel": "license", "href": "https://go.planet.com/nicfi-pla-2024"},
            ],
        }

        assert "OlmoEarth" not in _license_link(collection)
        assert "Planet NICFI" in _license_link(collection)


class TestGrammar:
    """ "covering the most of" is grammatically broken; the fix drops "the"."""

    def test_docs_notes_avoid_the_double_article(self) -> None:
        from ftw_dataset_tools.api.docs import CHIP_COLUMN_NOTES, STYLE_BLURBS, _readme_crops

        assert "covering the most of" not in CHIP_COLUMN_NOTES["hcat_dominant_code"]
        assert "covering the most of" not in STYLE_BLURBS["dominant-crop"]
        text = _readme_crops(_stats(top_crops=[(3301010101, "Winter wheat", 1.0)]))
        assert "covering the most of" not in text

    def test_style_descriptions_avoid_the_double_article(self) -> None:
        from ftw_dataset_tools.api.styles import dominant_crop_style

        rows = [(3301010101, "Winter wheat", 1.0)]
        _, style, _ = dominant_crop_style(rows, tiles_href="../chips.pmtiles", layer="chips")

        assert "covering the most of" not in style["metadata"]["description"]


class TestQueriesResolveAgainstTheCollection:
    """The published results have to describe the collection being documented.

    AGENTS.md claims every query was run against this collection, so the queries
    must not pick up a same-named file from whatever directory the process happens
    to have been started in.
    """

    def _decoy(self, decoy_dir: Path) -> None:
        """Another collection's files, under the same names, in another directory."""
        import geopandas as gpd
        from shapely.geometry import box

        decoy_dir.mkdir(parents=True, exist_ok=True)
        frame = gpd.GeoDataFrame(
            {
                "id": [f"decoy-{i}" for i in range(5)],
                "ftw:split": ["val"] * 5,
                "split": ["val"] * 5,
                "field_coverage_pct": [99.0] * 5,
            },
            geometry=[box(i, 0, i + 1, 1) for i in range(5)],
            crs="EPSG:4326",
        )
        for name in ("items.parquet", "ds_chips.parquet", "ds_fields.parquet"):
            frame.to_parquet(decoy_dir / name)

    def test_results_come_from_the_documented_collection(self, tmp_path: Path, monkeypatch) -> None:
        from ftw_dataset_tools.api.docs import run_agents_queries

        collection_dir = tmp_path / "collection"
        collection_dir.mkdir()
        coll_path, _, _ = _collection_dir(collection_dir)
        collection = json.loads(coll_path.read_text())
        self._decoy(tmp_path / "decoy")

        monkeypatch.chdir(tmp_path / "decoy")
        results = {
            title: rows for title, _sql, rows in run_agents_queries(collection_dir, collection)
        }

        assert sorted(results["Chips per split"]) == [("test", 1), ("train", 1)]
        assert [row[0] for row in results["Chips with the highest field coverage"]] == [
            "ftw-33UXP0002",
            "ftw-33UXP0001",
        ]
        assert results["Dominant crops across chips"]  # the decoy carries no crop columns

    def test_published_sql_stays_relative_to_the_collection(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import run_agents_queries

        coll_path, _, _ = _collection_dir(tmp_path)
        collection = json.loads(coll_path.read_text())

        published = [sql for _title, sql, _rows in run_agents_queries(tmp_path, collection)]

        assert "read_parquet('items.parquet')" in published[0]
        assert str(tmp_path) not in "\n".join(published)

    def test_split_counts_leave_out_imagery_child_items(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api.docs import run_agents_queries

        coll_path, _, _ = _collection_dir(tmp_path)
        collection = json.loads(coll_path.read_text())
        gpd.GeoDataFrame(
            {
                "id": ["ftw-a", "ftw-a_q1_s2", "ftw-a_q2_s2", "ftw-b", "ftw-b_q1_s2"],
                "ftw:split": ["train", None, None, "test", None],
                "ftw:season": [None, "q1", "q2", None, "q1"],
            },
            geometry=[box(0, 0, 1, 1)] * 5,
            crs="EPSG:4326",
        ).to_parquet(tmp_path / "items.parquet")

        results = {t: rows for t, _sql, rows in run_agents_queries(tmp_path, collection)}

        assert sorted(results["Chips per split"]) == [("test", 1), ("train", 1)]

    def test_missing_items_parquet_drops_its_query(self, tmp_path: Path) -> None:
        """A missing input degrades the same way an absent column already does."""
        from ftw_dataset_tools.api.docs import run_agents_queries

        coll_path, _, _ = _collection_dir(tmp_path)
        collection = json.loads(coll_path.read_text())
        (tmp_path / "items.parquet").unlink()

        titles = [title for title, _sql, _rows in run_agents_queries(tmp_path, collection)]

        assert "Chips per split" not in titles
        assert "Chips with the highest field coverage" in titles

    def test_write_docs_survives_a_missing_items_parquet(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        (tmp_path / "items.parquet").unlink()

        written = write_docs(tmp_path, coll_path, chips, fields, [], {})

        assert [path.name for path in written] == ["README.md", "AGENTS.md"]
        assert "Chips per split" not in (tmp_path / "AGENTS.md").read_text()


class TestMaskGridLine:
    """The README names the mask grid when the resolved config records it."""

    @pytest.mark.parametrize(
        ("masks", "line"),
        [
            (
                {"resolution": 10.0, "utm": True},
                "at 10 m per pixel on each chip's own UTM zone grid",
            ),
            ({"resolution": 10.0, "utm": False}, "at 10 m per pixel\n"),
            # Resolved by an ftwd from before the UTM default: no utm key, lon/lat masks.
            ({"resolution": 10.0}, "at 10 m per pixel\n"),
        ],
    )
    def test_grid(self, masks: dict, line: str) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        text = _readme_provenance({"links": []}, {"stages": {"masks": masks}}) + "\n"

        assert line in text


class TestChipSizeLine:
    """The README states the chip size, from the config or the collection."""

    def test_from_config(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        text = _readme_provenance({"links": []}, {"stages": {"chips": {"km_size": 0.1}}})

        assert "- Chips are 0.1 km (100 m) on a side" in text

    def test_from_collection(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        text = _readme_provenance({"links": [], "ftw:chip_size_km": 2.0}, {})

        assert "- Chips are 2 km (2,000 m) on a side" in text


class TestFieldEmbeddingsSection:
    def _collection(self, with_asset: bool) -> dict:
        assets = {"fields": {"href": "./ds_fields.parquet"}}
        if with_asset:
            assets["field_embeddings"] = {"href": "./ds_field_embeddings.parquet"}
        return {"title": "T", "links": [], "assets": assets}

    def test_section_only_when_the_asset_is_there(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents, render_readme

        assert "Field embeddings" not in render_readme(self._collection(False), _stats(), [], {})
        readme = render_readme(self._collection(True), _stats(), [], {})
        agents = render_agents(self._collection(True), _stats(), [])
        for text in (readme, agents):
            assert "## Field embeddings" in text
            assert "ds_field_embeddings.parquet" in text
            assert "Section 2" in text
            assert "JOIN read_parquet('ds_field_embeddings.parquet') e USING (id)" in text

    def test_only_the_products_present_are_described(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        collection = self._collection(True)
        asset = collection["assets"]["field_embeddings"]
        asset["ftw:embedding_products"] = ["aef"]
        asset["table:columns"] = [{"name": "field_id", "type": "varchar"}]

        readme = render_readme(collection, _stats(), [], {})

        assert "`aef_*`" in readme
        assert "olmoearth_*" not in readme
        assert "USING (field_id)" in readme


_DECODE_MASKS = ["semantic_3class_mask", "decode_boundary_mask", "decode_distance_mask"]

_V2_COLLECTION = {
    "ftw:mask_resolution_m": 2.5,
    "ftw:mask_boundary_width_m": 10.0,
    "ftw:label_extent": True,
    "item_assets": {
        "semantic_3class_mask": {"type": "image/tiff", "roles": ["labels"]},
        "field_boundaries": {"type": "application/vnd.apache.parquet"},
    },
}


class TestV2MaskFacts:
    """Mask grid, unknown value and per-chip files, described only when present."""

    def _v2_stats(self, unknown: str | None = "label_extent") -> dict:
        return _stats(
            mask_types=["semantic_3class_mask"],
            chip_files=["field_boundaries", "instance_labels"],
            mask_facts={"resolution_m": 2.5, "boundary_width_m": 10.0, "unknown": unknown},
        )

    def test_collect_stats_reads_them_from_the_collection(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats

        coll_path, chips, fields = _collection_dir(tmp_path)
        collection = json.loads(coll_path.read_text())
        collection.update(_V2_COLLECTION)
        coll_path.write_text(json.dumps(collection))

        stats = collect_stats(tmp_path, chips, fields)

        assert stats["chip_files"] == ["field_boundaries"]
        assert stats["mask_facts"] == {
            "resolution_m": 2.5,
            "boundary_width_m": 10.0,
            "unknown": "label_extent",
        }

    def test_collect_stats_falls_back_to_the_config(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats

        _, chips, fields = _collection_dir(tmp_path)
        config = {"stages": {"masks": {"resolution": 5.0, "presence_only": True}}}

        facts = collect_stats(tmp_path, chips, fields, config)["mask_facts"]

        assert facts == {"resolution_m": 5.0, "boundary_width_m": None, "unknown": "presence_only"}

    @pytest.mark.parametrize(
        ("collection", "masks_cfg", "key", "expected"),
        [
            ({"ftw:presence_only": True}, {}, "unknown", "presence_only"),
            ({}, {"label_extent": "extent.parquet"}, "unknown", "label_extent"),
            ({"ftw:label_extent": True}, {}, "unknown", "label_extent"),
            ({}, {"boundary_width_m": 5.0}, "boundary_width_m", 5.0),
            ({"ftw:mask_boundary_width_m": 7.5}, {}, "boundary_width_m", 7.5),
        ],
    )
    def test_each_fact_from_either_source(
        self, collection: dict, masks_cfg: dict, key: str, expected: object
    ) -> None:
        from ftw_dataset_tools.api.docs import mask_facts

        assert mask_facts(collection, {"stages": {"masks": masks_cfg}})[key] == expected

    @pytest.mark.parametrize(
        ("masks", "resolution", "width", "expected"),
        [
            (
                _DECODE_MASKS,
                2.5,
                10.0,
                "The DECODE boundary is the one-pixel inner ring of each field, so it is "
                "2.5 m wide rather than the 10 m of the boundary lines. "
                "`decode_distance_max_px` counts 2.5 m mask pixels.",
            ),
            (
                _DECODE_MASKS,
                2.5,
                None,
                "The DECODE boundary is the one-pixel inner ring of each field, so it is "
                "2.5 m wide. `decode_distance_max_px` counts 2.5 m mask pixels.",
            ),
            (
                _DECODE_MASKS,
                10.0,
                20.0,
                "The DECODE boundary is the one-pixel inner ring of each field, so it is "
                "10 m wide rather than the 20 m of the boundary lines.",
            ),
            (
                _DECODE_MASKS,
                20.0,
                None,
                "The DECODE boundary is the one-pixel inner ring of each field, so it is "
                "20 m wide. `decode_distance_max_px` counts 20 m mask pixels.",
            ),
            (_DECODE_MASKS, 10.0, None, None),
            (["semantic_3class_mask"], 2.5, 10.0, None),
        ],
    )
    def test_decode_note(
        self, masks: list[str], resolution: float, width: float | None, expected: str | None
    ) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        stats = _stats(
            mask_types=masks,
            mask_facts={"resolution_m": resolution, "boundary_width_m": width, "unknown": None},
        )
        text = render_agents({"title": "T", "links": []}, stats, [])

        if expected is None:
            assert "DECODE" not in text
        else:
            assert f"- {expected}\n" in text + "\n"

    def test_a_10_m_grid_with_wide_lines_is_stated(self) -> None:
        from ftw_dataset_tools.api.docs import _grid_sentence

        facts = {"resolution_m": 10.0, "boundary_width_m": 20.0}

        assert _grid_sentence(facts) == (
            "Masks are 10 m per pixel, with field boundary lines 20 m wide."
        )

    def test_instance_labels_found_on_disk_without_items_parquet(self, tmp_path: Path) -> None:
        """Only the second chip has the lookup file; the sample item misses it."""
        from ftw_dataset_tools.api.docs import collect_stats

        _, chips, fields = _collection_dir(tmp_path)
        (tmp_path / "items.parquet").unlink()
        for chip_id in ("ftw-33UXP0001_2024", "ftw-33UXP0002_2024"):
            chip_dir = tmp_path / "chips" / "33UXP" / chip_id
            chip_dir.mkdir(parents=True)
            (chip_dir / f"{chip_id}.json").write_text(json.dumps({"assets": {}}))
        labels = tmp_path / "chips" / "33UXP" / "ftw-33UXP0002_2024"
        (labels / "ftw-33UXP0002_2024_instance_labels.json").write_text("{}")

        assert collect_stats(tmp_path, chips, fields)["chip_files"] == ["instance_labels"]

    def test_a_v1_collection_has_none_of_them(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats, render_agents, render_readme

        coll_path, chips, fields = _collection_dir(tmp_path)
        collection = json.loads(coll_path.read_text())
        # Every v1 collection records its (default) mask resolution.
        collection["ftw:mask_resolution_m"] = 10.0
        coll_path.write_text(json.dumps(collection))
        stats = collect_stats(tmp_path, chips, fields)

        assert stats["chip_files"] == []
        assert stats["mask_facts"]["unknown"] is None
        for text in (
            render_readme(collection, stats, [], {}),
            render_agents(collection, stats, []),
        ):
            assert "About the masks" not in text
            assert "m per pixel" not in text
            assert "unknown" not in text
            assert "field_boundaries" not in text
            assert "instance_labels" not in text
            assert "wide" not in text

    def test_the_v1_config_line_is_kept(self) -> None:
        from ftw_dataset_tools.api.docs import _readme_provenance

        collection = {"links": [], "ftw:mask_resolution_m": 10.0}
        text = _readme_provenance(collection, {"stages": {"masks": {"resolution": 10.0}}})

        assert "- Masks rasterized at 10 m per pixel" in text
        assert "wide" not in text

    def test_collect_stats_finds_instance_labels_past_the_first_chip(self, tmp_path: Path) -> None:
        """Only a later chip has the lookup, so the sample item misses it; the mirror has it."""
        import duckdb

        from ftw_dataset_tools.api.docs import collect_stats

        _, chips, fields = _collection_dir(tmp_path)
        for chip_id, assets in (
            ("ftw-33UXP0001_2024", {"instance_mask": {"href": "./a.tif"}}),
            (
                "ftw-33UXP0002_2024",
                {
                    "instance_mask": {"href": "./b.tif"},
                    "instance_labels": {"href": "./b_labels.json"},
                },
            ),
        ):
            chip_dir = tmp_path / "chips" / "33UXP" / chip_id
            chip_dir.mkdir(parents=True)
            (chip_dir / f"{chip_id}.json").write_text(json.dumps({"assets": assets}))
        items = tmp_path / "items.parquet"
        duckdb.connect().execute(
            "COPY (SELECT * FROM (VALUES "
            "('ftw-33UXP0001_2024', 'train', {'instance_mask': {'href': './a.tif'}, "
            "'instance_labels': NULL}), "
            "('ftw-33UXP0002_2024', 'test', {'instance_mask': {'href': './b.tif'}, "
            "'instance_labels': {'href': './b_labels.json'}})) "
            f"t(id, \"ftw:split\", assets)) TO '{items}' (FORMAT parquet)"
        )

        assert collect_stats(tmp_path, chips, fields)["chip_files"] == ["instance_labels"]

    def test_collect_stats_finds_field_boundaries_on_a_chip_item(self, tmp_path: Path) -> None:
        """Not declared and not mirrored: the written chip item is what shows it."""
        from ftw_dataset_tools.api.docs import collect_stats

        _, chips, fields = _collection_dir(tmp_path)
        chip_dir = tmp_path / "chips" / "33UXP" / "ftw-33UXP0001_2024"
        chip_dir.mkdir(parents=True)
        assets = {"field_boundaries": {"href": "./ftw-33UXP0001_2024_fields.parquet"}}
        (chip_dir / "ftw-33UXP0001_2024.json").write_text(json.dumps({"assets": assets}))

        assert collect_stats(tmp_path, chips, fields)["chip_files"] == ["field_boundaries"]

    def test_instance_labels_found_in_the_items_mirror(self, tmp_path: Path) -> None:
        import duckdb

        from ftw_dataset_tools.api.docs import _mirror_has_asset

        with_labels = tmp_path / "with.parquet"
        without = tmp_path / "without.parquet"
        con = duckdb.connect()
        con.execute(
            "COPY (SELECT * FROM (VALUES ({'semantic_3class_mask': {'href': 'a.tif'}, "
            "'instance_labels': {'href': 'a_instance_labels.json'}}), "
            "({'semantic_3class_mask': {'href': 'b.tif'}, 'instance_labels': NULL})) "
            f"t(assets)) TO '{with_labels}' (FORMAT parquet)"
        )
        con.execute(
            "COPY (SELECT {'semantic_3class_mask': {'href': 'a.tif'}} AS assets) "
            f"TO '{without}' (FORMAT parquet)"
        )

        assert _mirror_has_asset(con, with_labels, "instance_labels")
        assert not _mirror_has_asset(con, without, "instance_labels")
        assert not _mirror_has_asset(con, tmp_path / "missing.parquet", "instance_labels")

    def test_agents_states_grid_unknown_and_chip_files(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        text = render_agents({"title": "T", "links": []}, self._v2_stats(), [])

        assert "Masks are 2.5 m per pixel, with field boundary lines 10 m wide." in text
        assert "value 3 (`unknown`) marks pixels outside the label extent" in text
        assert "`field_boundaries` (`<chip>_fields.parquet`)" in text
        assert "in the mask CRS" in text
        assert "columns except its bbox columns" in text
        assert "Fields narrower than about the boundary line width (10 m)" in text
        assert "`instance_labels` (`<chip>_instance_labels.json`)" in text

    def test_readme_gives_the_grid_under_provenance(self) -> None:
        from ftw_dataset_tools.api.docs import render_readme

        collection = {"links": [], "ftw:mask_resolution_m": 2.5, "ftw:mask_boundary_width_m": 10}
        text = render_readme(collection, self._v2_stats(), [], {})

        assert "- Masks rasterized at 2.5 m per pixel" in text
        assert "- Field boundary lines are 10 m wide" in text
        assert "burned" not in text
        assert "About the masks and the files beside them:" in text
        assert "`field_boundaries` (`<chip>_fields.parquet`)" in text
        # The grid is stated once, under Provenance.
        assert "Masks are 2.5 m per pixel" not in text

    def test_one_pixel_lines_are_stated_on_a_v2_grid(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents, render_readme

        stats = self._v2_stats()
        stats["mask_facts"] = {**stats["mask_facts"], "boundary_width_m": None}
        agents = render_agents({"title": "T", "links": []}, stats, [])
        assert (
            "Masks are 2.5 m per pixel, with field boundary lines burned into every pixel "
            "they touch (one to two pixels wide)." in agents
        )
        assert "rather than the" not in agents
        assert "Fields narrower than about two mask pixels (5 m) can have no pixels" in agents
        assert "not in `<chip>_instance_labels.json`" in agents

        readme = render_readme({"links": [], "ftw:mask_resolution_m": 2.5}, stats, [], {})
        assert "- Masks rasterized at 2.5 m per pixel" in readme
        assert (
            "- Field boundary lines are burned into every pixel they touch (one to two pixels wide)"
            in readme
        )

    def test_no_narrow_field_note_without_chip_outlines(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        stats = self._v2_stats()
        stats["chip_files"] = [f for f in stats["chip_files"] if f != "field_boundaries"]

        text = render_agents({"title": "T", "links": []}, stats, [])

        assert "Fields narrower than" not in text

    def test_narrow_field_note_names_instance_labels_only_when_shipped(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        stats = self._v2_stats()
        stats["chip_files"] = ["field_boundaries"]

        text = render_agents({"title": "T", "links": []}, stats, [])

        assert "still in `<chip>_fields.parquet` with their ids." in text
        assert "instance_labels.json" not in text

    def test_presence_only_note(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        text = render_agents({"title": "T", "links": []}, self._v2_stats("presence_only"), [])

        assert "The labels are presence-only" in text
        assert "not a labelled field or boundary line" in text
        assert "Boundary lines are 2 in the 3-class mask and 0 in the 2-class mask" in text
        assert "outside the label extent" not in text

    def test_instance_labels_note_covers_the_crop_column_case(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        text = render_agents({"title": "T", "links": []}, self._v2_stats(), [])

        assert "(`crop_value`)" in text
        assert "With a crop column every chip has one." in text

    def test_no_unknown_note_without_a_semantic_mask(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents

        stats = self._v2_stats()
        stats["mask_types"] = ["instance_mask"]

        assert "unknown" not in render_agents({"title": "T", "links": []}, stats, [])


class TestCropShares:
    """Shares are of all the field area (or all chips), not of the listed crops alone."""

    def _fields(self, path: Path, codes: list[int | None]) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        names = {3301010101: "Winter wheat", 3302000000: "Pasture", 3301010301: "Barley"}
        gpd.GeoDataFrame(
            {
                "id": list(range(len(codes))),
                "hcat:code": codes,
                "hcat:name_en": [names.get(c) for c in codes],
            },
            geometry=[box(i, 0, i + 1, 1) for i in range(len(codes))],
            crs="EPSG:4326",
        ).to_parquet(path)

    def test_field_shares_leave_out_what_the_list_does_not_cover(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ftw_dataset_tools.api import docs

        _, chips, fields = _collection_dir(tmp_path)
        # Two wheat, one pasture, one barley and one uncoded field of equal area.
        self._fields(fields, [3301010101, 3301010101, 3302000000, 3301010301, None])
        monkeypatch.setattr(docs, "TOP_CROP_LIMIT", 2)

        stats = docs.collect_stats(tmp_path, chips, fields)

        assert stats["top_crops"] == [
            (3301010101, "Winter wheat", pytest.approx(0.4)),
            (3301010301, "Barley", pytest.approx(0.2)),  # ties go to the lower code
        ]
        crops = docs._readme_crops(stats)
        assert "| Winter wheat | 3301010101 | 40.0% |" in crops
        assert (
            "These classes cover most of the area of the fields that make the masks. Each share "
            "is of that whole area; together these classes cover 60.0% of it"
        ) in crops

    def test_chip_shares_are_of_all_chips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import docs

        _, chips, fields = _collection_dir(tmp_path)
        gpd.GeoDataFrame({"id": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            fields
        )
        monkeypatch.setattr(docs, "TOP_CROP_LIMIT", 1)

        stats = docs.collect_stats(tmp_path, chips, fields)

        assert stats["crop_basis"] == "chips"
        assert stats["top_crops"] == [(3301010101, "Winter wheat", pytest.approx(0.5))]
        assert (
            "These classes are dominant in the most chips. Each share is of all chips; "
            "together these classes are dominant in 50.0% of them"
        ) in docs._readme_crops(stats)


class TestFieldCounts:
    """Each count says which file it counts: all source fields, or the ones in the masks."""

    def _with_filtered(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        import geopandas as gpd
        from shapely.geometry import box

        coll_path, chips, _fields = _collection_dir(tmp_path)
        filtered = tmp_path / "ds_fields_filtered.parquet"
        gpd.GeoDataFrame(
            {"id": [1], "hcat:code": [3301010101], "hcat:name_en": ["Winter wheat"]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        ).to_parquet(filtered)
        doc = json.loads(coll_path.read_text())
        doc["assets"]["fields_filtered"] = {"href": "./ds_fields_filtered.parquet"}
        coll_path.write_text(json.dumps(doc))
        return coll_path, chips, filtered

    def test_a_class_filtered_build_counts_both_files(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_filtered(tmp_path)
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        expected = (
            "2 field polygons from the source (`ds_fields.parquet`), 1 of which passes the "
            "class filter (`ds_fields_filtered.parquet`) and makes the masks"
        )
        readme = (tmp_path / "README.md").read_text()
        assert f"This collection holds 2 chips and {expected}." in readme
        assert f"It contains 2 chips and {expected}." in (tmp_path / "AGENTS.md").read_text()

    def _with_hidden(self, tmp_path: Path, *, class_filter: bool) -> tuple[Path, Path, Path]:
        """The full fields: a field, its duplicate and a third; drop the hidden copy."""
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import hidden_fields

        coll_path, chips, fields = _collection_dir(tmp_path)
        gpd.GeoDataFrame(
            {"id": [1, 2, 3], "hcat:code": [3301010101] * 2 + [3302000000]},
            geometry=[box(0, 0, 1, 1), box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs="EPSG:4326",
        ).to_parquet(fields)
        filtered = tmp_path / "ds_fields_filtered.parquet"
        source = fields
        if class_filter:  # the class filter keeps the wheat: the pair
            gpd.read_parquet(fields).iloc[:2].to_parquet(filtered)
            source = filtered
        hidden_fields.drop_hidden_fields(source, filtered)
        doc = json.loads(coll_path.read_text())
        doc["assets"]["fields_filtered"] = {"href": "./ds_fields_filtered.parquet"}
        coll_path.write_text(json.dumps(doc))
        return coll_path, chips, filtered

    def test_dropped_hidden_fields_are_not_credited_to_a_class_filter(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_hidden(tmp_path, class_filter=False)
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert (
            "3 field polygons from the source (`ds_fields.parquet`), 1 left out because it "
            "lies under other fields, leaving 2 (`ds_fields_filtered.parquet`) that make the masks"
        ) in readme
        assert "class filter" not in readme

    def test_a_drop_that_found_nothing_credits_no_class_filter(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import hidden_fields
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        gpd.GeoDataFrame(
            {"id": [1, 2]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326"
        ).to_parquet(fields)
        filtered = tmp_path / "ds_fields_filtered.parquet"
        hidden_fields.drop_hidden_fields(fields, filtered)
        doc = json.loads(coll_path.read_text())
        doc["assets"]["fields_filtered"] = {"href": "./ds_fields_filtered.parquet"}
        coll_path.write_text(json.dumps(doc))
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert (
            "2 field polygons from the source (`ds_fields.parquet`), all of them in "
            "`ds_fields_filtered.parquet` and used for the masks"
        ) in readme
        assert "class filter" not in readme and "left out" not in readme

    def test_class_filter_and_hidden_fields_are_counted_apart(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_hidden(tmp_path, class_filter=True)
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        assert (
            "3 field polygons from the source (`ds_fields.parquet`), 2 of which pass the "
            "class filter, 1 left out because it lies under other fields, leaving 1 "
            "(`ds_fields_filtered.parquet`) that makes the masks"
        ) in (tmp_path / "AGENTS.md").read_text()

    def _with_narrow(
        self,
        tmp_path: Path,
        *,
        class_filter: bool,
        hidden: bool,
        strips: int = 1,
        min_width: float = 1.5,
    ) -> tuple[Path, Path, Path]:
        """The full fields: a wheat field, its duplicate, wheat strips and pasture."""
        import geopandas as gpd
        from shapely.geometry import box

        from ftw_dataset_tools.api import field_width, hidden_fields

        coll_path, chips, fields = _collection_dir(tmp_path)
        strip = [box(1 + k / 10, 0, 1 + k / 10 + 0.00001, 1) for k in range(strips)]  # ~1.1 m
        shapes = [box(0, 0, 1, 1), box(0, 0, 1, 1), *strip, box(2, 0, 3, 1)]
        gpd.GeoDataFrame(
            {
                "id": list(range(1, len(shapes) + 1)),
                "hcat:code": [3301010101] * (len(shapes) - 1) + [3302000000],
            },
            geometry=shapes,
            crs="EPSG:4326",
        ).to_parquet(fields)
        filtered = tmp_path / "ds_fields_filtered.parquet"
        source = fields
        if class_filter:  # the class filter keeps the wheat
            gpd.read_parquet(fields).iloc[:-1].to_parquet(filtered)
            source = filtered
        field_width.drop_narrow_fields(source, filtered, min_width=min_width)
        if hidden:
            hidden_fields.drop_hidden_fields(filtered, filtered)
        doc = json.loads(coll_path.read_text())
        doc["assets"]["fields_filtered"] = {"href": "./ds_fields_filtered.parquet"}
        coll_path.write_text(json.dumps(doc))
        return coll_path, chips, filtered

    def test_class_filter_narrow_and_hidden_fields_are_counted_apart(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_narrow(tmp_path, class_filter=True, hidden=True)
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        assert (
            "4 field polygons from the source (`ds_fields.parquet`), 3 of which pass the "
            "class filter, 1 left out because it is narrower than 1.5 m, 1 left out because "
            "it lies under other fields, leaving 1 (`ds_fields_filtered.parquet`) that makes "
            "the masks"
        ) in (tmp_path / "AGENTS.md").read_text()

    def test_dropped_narrow_fields_are_not_credited_to_a_class_filter(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_narrow(tmp_path, class_filter=False, hidden=True)
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert (
            "4 field polygons from the source (`ds_fields.parquet`), 1 left out because it is "
            "narrower than 1.5 m, 1 left out because it lies under other fields, leaving 2 "
            "(`ds_fields_filtered.parquet`) that make the masks"
        ) in readme
        assert "class filter" not in readme

    def test_dropped_narrow_fields_get_a_note(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_narrow(
            tmp_path, class_filter=False, hidden=False, min_width=3.1
        )
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        line = (
            "1 field narrower than 3.1 m (twice the area over the perimeter) was left out of "
            "the masks, boundary lines, per-chip outlines and chip statistics. The full fields "
            "table (`fields`) still has it."
        )
        assert line in (tmp_path / "README.md").read_text()
        assert line in (tmp_path / "AGENTS.md").read_text()
        assert (
            "leaving 3 (`ds_fields_filtered.parquet`) that make the masks"
            in (tmp_path / "README.md").read_text()
        )

    def test_several_dropped_narrow_fields_are_plural(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_narrow(
            tmp_path, class_filter=False, hidden=False, strips=2
        )
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        agents = (tmp_path / "AGENTS.md").read_text()
        assert (
            "2 fields narrower than 1.5 m (twice the area over the perimeter) were left" in agents
        )
        assert "still has them." in agents
        assert "2 left out because they are narrower than 1.5 m" in agents

    def test_no_narrow_fields_dropped_says_nothing(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import collect_stats, write_docs

        coll_path, chips, filtered = self._with_narrow(
            tmp_path, class_filter=False, hidden=False, strips=0
        )
        assert collect_stats(tmp_path, chips, filtered)["narrow_fields"]["dropped"] == 0
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert "left out" not in readme and "narrower than 1.5 m" not in readme
        assert "class filter" not in readme
        assert (
            "3 field polygons from the source (`ds_fields.parquet`), all of them in "
            "`ds_fields_filtered.parquet` and used for the masks"
        ) in readme

    def test_only_hidden_fields_dropped_after_a_narrow_drop_credits_no_class_filter(
        self, tmp_path: Path
    ) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_narrow(
            tmp_path, class_filter=False, hidden=True, strips=0
        )
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert (
            "3 field polygons from the source (`ds_fields.parquet`), 1 left out because it "
            "lies under other fields, leaving 2"
        ) in readme
        assert "class filter" not in readme and "narrower than" not in readme

    def test_a_filtered_build_without_its_full_fields_file_says_it_was_filtered(
        self, tmp_path: Path
    ) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_filtered(tmp_path)
        (tmp_path / "ds_fields.parquet").unlink()
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        expected = (
            "1 field polygon that passes the class filter (`ds_fields_filtered.parquet`) "
            "and makes the masks"
        )
        assert expected in (tmp_path / "README.md").read_text()
        assert "all of them used" not in (tmp_path / "README.md").read_text()

    def test_without_the_filtered_file_the_source_count_is_given(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, filtered = self._with_filtered(tmp_path)
        filtered.unlink()
        write_docs(tmp_path, coll_path, chips, filtered, [], {})

        readme = (tmp_path / "README.md").read_text()
        assert "2 chips and 2 field polygons from the source (`ds_fields.parquet`)." in readme

    def test_an_unfiltered_build_names_its_one_file(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.docs import write_docs

        coll_path, chips, fields = _collection_dir(tmp_path)
        write_docs(tmp_path, coll_path, chips, fields, [], {})

        expected = "2 field polygons (`ds_fields.parquet`), all of them used for the masks"
        assert expected in (tmp_path / "README.md").read_text()
        assert expected in (tmp_path / "AGENTS.md").read_text()


class TestPresenceOnlyLimitations:
    def test_presence_only_labels_get_their_own_caveats(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents, render_readme

        collection = {"title": "T", "description": "d", "links": []}
        stats = _stats(mask_facts={"unknown": "presence_only"})
        for text in (
            render_readme(collection, stats, [], {}),
            render_agents(collection, stats, []),
        ):
            assert "boundaries declared" not in text
            assert "unmapped, not" not in text
            assert "digitised over imagery" in text
            assert "not only at the edge of the source dataset" in text

    def test_declared_boundaries_keep_theirs(self) -> None:
        from ftw_dataset_tools.api.docs import render_agents, render_readme

        collection = {"title": "T", "description": "d", "links": []}
        stats = _stats(mask_facts={"unknown": "label_extent"})
        readme = render_readme(collection, stats, [], {})
        assert "declared for a given year" in readme
        assert "unmapped, not fieldless" in readme
        assert "digitised" not in readme
        assert "unmapped, not necessarily fieldless" in render_agents(collection, stats, [])
