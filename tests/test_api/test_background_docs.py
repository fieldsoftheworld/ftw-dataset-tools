"""Tests for a background collection's README and AGENTS.md sections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ftw_dataset_tools.api import background_docs

if TYPE_CHECKING:
    from pathlib import Path

COLLECTION = {
    "id": "at_2022_background",
    "title": "Background chips of Austria 2022",
    "description": "Grid cells of Austria with no field in 2022.",
    "license": "CC-BY-4.0",
    "links": [
        {"rel": "via", "href": "https://source.coop/ftw/harmonized-field-data/at", "title": "AT"}
    ],
}


def stats(**overrides: object) -> dict:
    base = {
        "chips_total": 3,
        "classes": {"ocean": 1, "land": 2},
        "source_datasets": {"at_2022": 3},
        "nearest_named": 1,
        "mask_types": ["instance_mask"],
        "imagery": None,
        "item_properties": [],
        "chip_columns": [],
        "field_columns": [],
        "mask_facts": {},
    }
    return {**base, **overrides}


def test_readme_names_the_source_classes_license_and_via() -> None:
    text = background_docs.render_background_readme(COLLECTION, stats(), [], {})
    assert text.startswith("# Background chips of Austria 2022\n")
    assert (
        "3 background chips of the source dataset `at_2022`: grid cells where no register of "
        "the source has a field, after its class filter, so every label mask is all background"
        in text
    )
    # land first, whatever order the counts came in
    assert text.index(
        "| land (at least 99% inside admin units; a lake inside one counts as land) | 2 |"
    ) < text.index("| ocean (outside every admin unit: sea, or a lake no unit covers) | 1 |")
    assert "1 chip doesn't touch any admin unit (it lies at sea) and takes" in text
    assert "- License (the source dataset's): [CC-BY-4.0]" in text
    assert "- Derived from [AT](https://source.coop/ftw/harmonized-field-data/at)" in text


def test_readme_without_counts_leaves_their_blocks_out() -> None:
    text = background_docs.render_background_readme(
        {"id": "x"}, stats(classes={}, source_datasets={}, nearest_named=0, mask_types=[]), [], {}
    )
    assert "of its source dataset" in text
    assert "background_class" not in text
    assert "admin_nearest_km" not in text
    assert "## Provenance" not in text


def test_agents_points_at_the_field_collection() -> None:
    text = background_docs.render_background_agents(COLLECTION, stats(), [])
    assert "## Related collections" in text
    assert "its fields are in the field collection `at_2022`." in text
    assert "there is nothing to recall" in text


def test_stats_without_a_chips_file_are_empty(tmp_path: Path) -> None:
    (tmp_path / "collection.json").write_text('{"id": "x"}')
    result = background_docs.collect_background_stats(tmp_path, tmp_path / "none.parquet")
    assert result["chips_total"] == 0
    assert (result["classes"], result["source_datasets"], result["nearest_named"]) == ({}, {}, 0)
    assert result["fields_file"] is None


def test_provenance_keeps_the_split_line_and_says_utm_only_when_it_is() -> None:
    config = {
        "stages": {
            "chips": {"km_size": 2.0},
            "splits": {"split_type": "admin2"},
            "masks": {"resolution": 2.5, "utm": True},
        }
    }
    text = background_docs.render_background_readme(COLLECTION, stats(), [], config)
    assert "- Splits assigned with the `admin2` strategy" in text
    assert "- Masks are 2.5 m per pixel on each chip's own UTM zone grid" in text
    assert "boundary line" not in text.lower()
    config["stages"]["masks"]["utm"] = False
    text = background_docs.render_background_readme(COLLECTION, stats(), [], config)
    assert "- Masks are 2.5 m per pixel\n" in text


def test_agents_names_several_field_collections() -> None:
    text = background_docs.render_background_agents(
        COLLECTION, stats(source_datasets={"es_2025": 2, "es_cat_2024": 1}), []
    )
    assert "the field collections `es_2025` and `es_cat_2024`." in text


def test_one_chip_is_described_in_the_singular() -> None:
    text = background_docs.render_background_readme(
        COLLECTION,
        stats(chips_total=1, classes={"land": 1}, source_datasets={"at_2022": 1}),
        [],
        {},
    )
    assert (
        "holds 1 background chip of the source dataset `at_2022`: a grid cell where no register"
        in text
    )
    assert "so its label masks are all background (0). It is a hard negative" in text
    assert "models: land without fields." in text


def test_the_hard_negatives_follow_the_classes_present() -> None:
    text = background_docs.render_background_readme(COLLECTION, stats(), [], {})
    assert "hard negatives for field boundary models: land without fields and open water." in text


def test_one_chip_with_mosaics_has_them() -> None:
    from ftw_dataset_tools.api import docs

    imagery = {"chips_with_scenes": 0, "chips_with_mosaics": 1}
    assert docs._imagery_block({"imagery": imagery}).startswith("1 chip has Sentinel-2 quarterly")
    imagery["chips_with_mosaics"] = 2
    assert docs._imagery_block({"imagery": imagery}).startswith("2 chips have Sentinel-2 quarterly")


def test_agents_related_sentence() -> None:
    text = background_docs.render_background_agents(COLLECTION, stats(), [])
    assert (
        "These chips have no field in [AT](https://source.coop/ftw/harmonized-field-data/at); "
        in text
    )


def test_one_chip_agents_and_imagery_are_singular() -> None:
    from ftw_dataset_tools.api import docs

    text = background_docs.render_background_agents(COLLECTION, stats(chips_total=1), [])
    assert "This chip has no field in [AT]" in text
    block = docs._imagery_block({"imagery": {"chips_with_scenes": 0, "chips_with_mosaics": 1}})
    assert "mosaics selected for it, one for each quarter" in block
    scenes = docs._imagery_block({"imagery": {"chips_with_scenes": 1, "chips_with_mosaics": 0}})
    assert scenes.startswith("1 chip has Sentinel-2 scenes selected for it, ")
