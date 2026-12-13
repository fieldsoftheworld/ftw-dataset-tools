"""README.md and AGENTS.md for a background collection (``stages.chips.background_cells``).

A background collection's chips hold no field, so the field collection's documents
(field counts, coverage percentiles, crops, field queries) would describe nothing. These
say what the chips are instead, from the same measured statistics
(:func:`~ftw_dataset_tools.api.docs.collect_stats`, run without a fields file) plus the
chips' ``background_class`` and ``source_dataset`` counts, and reuse the field
documents' sections wherever they hold for any collection (imagery, styles, provenance,
access, schema).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ftw_dataset_tools.api import docs
from ftw_dataset_tools.api.geo import sql_path
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    import duckdb

    from ftw_dataset_tools.api.styles import StyleResult

logger = get_logger(__name__)

#: background_class values in the order the documents list them, with their meaning.
CLASSES = {
    "land": "land (at least 99% inside admin units; a lake inside one counts as land)",
    "coastal": "coastal (partly inside admin units)",
    "ocean": "ocean (outside every admin unit: sea, or a lake no unit covers)",
}

#: The documented queries, run against the collection before they are printed.
QUERIES: list[tuple[str, str]] = [
    (
        "Chips by where they lie",
        "SELECT background_class, count(*) AS chips FROM read_parquet('{chips}') "
        "GROUP BY 1 ORDER BY 2 DESC",
    ),
    (
        "Chips per admin unit",
        "SELECT admin1_name, admin2_name, count(*) AS chips FROM read_parquet('{chips}') "
        "GROUP BY ALL ORDER BY 3 DESC LIMIT 5",
    ),
    (
        "Offshore chips named after the nearest admin unit",
        "SELECT id, admin2_name, admin_nearest_km FROM read_parquet('{chips}') "
        "WHERE admin_nearest_km IS NOT NULL ORDER BY admin_nearest_km DESC LIMIT 5",
    ),
]


def _group_counts(con: duckdb.DuckDBPyConnection, chips: Path, column: str) -> dict[str, int]:
    if column not in docs._columns(con, chips):
        return {}
    rows = con.execute(
        f"SELECT {column}, count(*) FROM read_parquet('{sql_path(chips)}') "
        f"WHERE {column} IS NOT NULL GROUP BY 1 ORDER BY 1"
    ).fetchall()
    return {str(value): int(count) for value, count in rows}


def _nearest_count(con: duckdb.DuckDBPyConnection, chips: Path) -> int:
    if "admin_nearest_km" not in docs._columns(con, chips):
        return 0
    return int(
        con.execute(
            f"SELECT count(admin_nearest_km) FROM read_parquet('{sql_path(chips)}')"
        ).fetchone()[0]
    )


def collect_background_stats(
    output_dir: Path | str, chips_parquet: Path | str, config_dict: dict | None = None
) -> dict:
    """The field documents' statistics without fields, plus the background counts."""
    chips = Path(chips_parquet)
    stats = docs.collect_stats(output_dir, chips, None, config_dict)
    if not chips.exists():
        return {**stats, "classes": {}, "source_datasets": {}, "nearest_named": 0}
    con = docs._connect()
    try:
        return {
            **stats,
            "classes": _group_counts(con, chips, "background_class"),
            "source_datasets": _group_counts(con, chips, "source_dataset"),
            "nearest_named": _nearest_count(con, chips),
        }
    finally:
        con.close()


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _sources(stats: dict) -> str:
    names = list(stats.get("source_datasets") or {})
    if not names:
        return "its source dataset"
    listed = docs._sentence_list([f"`{n}`" for n in names])
    return f"the source dataset{'' if len(names) == 1 else 's'} {listed}"


#: What the chips of each class are, as hard negatives.
_NEGATIVES = {"land": "land without fields", "coastal": "coast", "ocean": "open water"}


def _definition(stats: dict) -> str:
    one = stats["chips_total"] == 1
    cells = "a grid cell" if one else "grid cells"
    masks = "its label masks are" if one else "every label mask is"
    kinds = [_NEGATIVES[c] for c in _NEGATIVES if (stats.get("classes") or {}).get(c)]
    what = f": {docs._sentence_list(kinds)}" if kinds else ""
    return (
        f"This collection holds {_plural(stats['chips_total'], 'background chip')} of "
        f"{_sources(stats)}: {cells} where no register of the source has a field, after "
        f"its class filter, so {masks} all background (0). "
        f"{'It is a hard negative' if one else 'They are hard negatives'} for field boundary "
        f"models{what}."
    )


def _class_block(stats: dict) -> str:
    classes = stats.get("classes") or {}
    if not classes:
        return ""
    order = [c for c in CLASSES if c in classes] + sorted(set(classes) - set(CLASSES))
    rows = [[CLASSES.get(c, c), f"{classes[c]:,}"] for c in order]
    return "Where the chips lie (`background_class`):\n\n" + docs._table(["where", "chips"], rows)


def _mask_sentence(stats: dict) -> str:
    masks = stats["mask_types"]
    if not masks:
        return ""
    names = ", ".join(f"`{m}`" for m in masks)
    return f"Every chip has these label rasters as STAC assets, all of them 0: {names}."


def _nearest_sentence(stats: dict) -> str:
    count = stats.get("nearest_named") or 0
    if not count:
        return ""
    verbs = ("doesn't", "it lies", "takes") if count == 1 else ("don't", "they lie", "take")
    return (
        f"{_plural(count, 'chip')} {verbs[0]} touch any admin unit ({verbs[1]} at sea) and "
        f"{verbs[2]} the admin names of the nearest one; `admin_nearest_km` gives the distance."
    )


def _contents(stats: dict) -> str:
    blocks = [
        "## What is in this collection",
        _definition(stats),
        _class_block(stats),
        _mask_sentence(stats),
        _nearest_sentence(stats),
        docs._imagery_block(stats),
    ]
    return "\n\n".join(b for b in blocks if b)


_USES = (
    "## Suggested uses\n\n"
    "- Hard negatives when training field boundary models, next to the field chips: a "
    "model should find no field anywhere in these chips.\n"
    "- Measuring false positives: the share of a background chip's pixels a model calls "
    "field."
)

_SOURCE_LIMIT = (
    "- No field means none in the source as declared, after its class filter: land the "
    "filter leaves out (such as pasture or forest in some sources) is background here, as "
    "it is in the field chips' masks, and a field the source missed can be in a chip."
)


def _limitations(stats: dict) -> str:
    lines = [_SOURCE_LIMIT, *docs._imagery_caveats(stats.get("imagery"), _properties(stats))]
    return "## Limitations\n\n" + "\n".join(lines)


def _properties(stats: dict) -> list[str]:
    return stats.get("item_properties") or []


def render_background_readme(
    collection: dict, stats: dict, styles: list[StyleResult], config_dict: dict
) -> str:
    """The background collection's README."""
    return docs._join(
        [
            docs._readme_title(collection),
            _contents(stats),
            docs._readme_styles(styles),
            _provenance(collection, config_dict),
            _USES,
            _limitations(stats),
            docs._readme_access(collection),
        ]
    )


#: The license line's label: the source's license, as for its field collection.
LICENSE_SCOPE = "License (the source dataset's)"


def _provenance(collection: dict, config_dict: dict) -> str:
    lines = docs._provider_lines(collection)
    if collection.get("license"):
        lines.append(f"- {LICENSE_SCOPE}: {docs._license_link(collection)}")
    via = docs._via_link(collection)
    if via:
        # Worded as the field collections' line, which the benchmark catalog rewrites.
        lines.append(f"- Derived from {docs._link(*via)}")
    lines += _grid_lines(collection, config_dict)
    return "## Provenance\n\n" + "\n".join(lines) if lines else ""


def _grid_lines(collection: dict, config_dict: dict) -> list[str]:
    """The field docs' chip size and split lines, and the mask pixel size: their lines
    about boundary lines and the DECODE ring don't apply to masks that are all 0."""
    masks = (config_dict.get("stages") or {}).get("masks") or {}
    no_masks = {**config_dict, "stages": {**(config_dict.get("stages") or {}), "masks": {}}}
    # Without the masks stage's settings, the field lines stop at the chips and splits.
    lines = [
        line
        for line in docs._config_lines({**collection, "ftw:mask_resolution_m": None}, no_masks)
        if not line.startswith(("- Masks", "- Field boundary"))
    ]
    resolution = masks.get("resolution") or collection.get("ftw:mask_resolution_m")
    if resolution:
        grid = " on each chip's own UTM zone grid" if masks.get("utm") else ""
        lines.append(f"- Masks are {resolution:g} m per pixel{grid}")
    return lines


#: Chips columns that a background chip has but that are always empty, since it has no
#: field: the crop composition.
EMPTY_COLUMNS = ("hcat_dominant_code", "hcat_dominant_name_en", "hcat_dominant_pct", "hcat_top")


def _schema(stats: dict) -> str:
    """The field docs' schema section, with the empty crop columns said to be empty, and
    the masks as all 0 instead of the notes on boundary lines and DECODE rings."""
    empty = dict.fromkeys(EMPTY_COLUMNS, "empty for background chips, which have no field")
    notes = {**docs.CHIP_COLUMN_NOTES, **empty}
    lines = ["## Schema & field notes", ""]
    columns = stats.get("chip_columns") or []
    if columns:
        lines += ["Columns in the chips table:", ""]
        lines += docs._note_lines(columns, notes, "carried through from the source dataset")
        lines.append("")
    properties = stats.get("item_properties") or []
    if properties:
        item_notes = {**docs.ITEM_PROPERTY_NOTES, **{f"ftw:{c}": n for c, n in empty.items()}}
        lines += ["FTW properties on each STAC item:", ""]
        lines += docs._note_lines(
            properties, item_notes, "set by the FTW pipeline; see the item JSON"
        )
        lines.append("")
    masks = stats.get("mask_types") or []
    if masks:
        names = ", ".join(f"`{m}`" for m in masks)
        lines.append(f"Label rasters available as item assets, all of them 0: {names}.")
    return "\n".join(lines).strip() if len(lines) > 2 else ""


def _overview(collection: dict, stats: dict) -> str:
    title = collection.get("title") or collection.get("id") or "Collection"
    lines = [f"# {title}", "", "## Overview", "", str(collection.get("description") or title)]
    lines += ["", _definition(stats)]
    if collection.get("license"):
        lines.append(f"\n{LICENSE_SCOPE}: {docs._license_link(collection)}.")
    return "\n".join(lines)


def _quality(stats: dict) -> str:
    lines = ["## Data quality & usage notes", "", _SOURCE_LIMIT]
    lines.append(
        "- Every mask is all 0. Score a model on these chips by the pixels it calls field "
        "(false positives); there is nothing to recall."
    )
    lines += docs._imagery_caveats(stats.get("imagery"), _properties(stats))
    return "\n".join(lines)


def _related(collection: dict, stats: dict) -> str:
    via = docs._via_link(collection)
    if not via:
        return ""
    datasets = list(stats.get("source_datasets") or {})
    names = docs._sentence_list([f"`{n}`" for n in datasets])
    noun = "collection" if len(datasets) == 1 else "collections"
    field = f"the field {noun} {names}" if names else "the field collection of the same year"
    return (
        "## Related collections\n\n"
        f"{'This chip has' if stats.get('chips_total') == 1 else 'These chips have'} no field "
        f"in {docs._link(*via)}; its fields are in {field}."
    )


def render_background_agents(
    collection: dict, stats: dict, queries: list[tuple[str, str, list[tuple]]]
) -> str:
    """The background collection's agent guide, using the Portolan headings."""
    return docs._join(
        [
            _overview(collection, stats),
            docs._agents_access(collection),
            _schema(stats),
            _quality(stats),
            docs._agents_queries(queries),
            _related(collection, stats),
        ]
    )


def write_background_docs(
    output_dir: Path | str,
    collection_json_path: Path | str,
    chips_parquet: Path | str,
    styles: list[StyleResult],
    config_dict: dict,
    *,
    readme: bool = True,
    agents: bool = True,
) -> list[Path]:
    """Measure the background collection and write its documents."""
    output_dir = Path(output_dir)
    collection = docs._read_json(Path(collection_json_path))
    stats = collect_background_stats(output_dir, chips_parquet, config_dict)

    written: list[Path] = []
    if readme:
        path = output_dir / "README.md"
        text = render_background_readme(collection, stats, styles, config_dict)
        path.write_text(text, encoding="utf-8")
        written.append(path)
        logger.info("docs: README.md")
    if agents:
        queries = docs.run_agents_queries(output_dir, collection, QUERIES)
        path = output_dir / "AGENTS.md"
        path.write_text(render_background_agents(collection, stats, queries), encoding="utf-8")
        written.append(path)
        logger.info("docs: AGENTS.md")
    return written
