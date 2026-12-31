"""The root chips table: every chip of every dataset in a benchmark catalog, with its splits.

One row per (dataset, chip), sorted by group, dataset and chip id, so a reader that
filters on ``dataset`` skips most row groups. Columns, in order:

- ``dataset``, ``group`` (the folder above the dataset in the catalog), ``id``, ``block``
  (the chip's 3x3 grid block) and the admin names.
- ``license`` and ``license_url`` (the collection's license and its own license link, or
  the SPDX page for a standard id), ``license_category`` (``LICENSE_CATEGORIES``) and
  ``presence_only`` (the collection's ``ftw:presence_only``) and ``background`` (the
  collection's ``ftw:background``: its chips hold no field and their masks are all 0).
- One column per split scheme, all ``train`` / ``val`` / ``test`` or null:

  - ``split_legacy``: the split each dataset published before the table existed. Frozen:
    every build carries it over from the previous table, and chips added later get null.
  - ``split_predefined``: the source's own split, for collections with
    ``ftw:split_type: predefined``; null elsewhere. Read from the chips file of a local
    dataset, except that a chip in the previous table keeps its train or val from there
    (unless ``drop`` names the dataset); carried over for the others.
  - ``split_hash_v1``: ``block3x3-hash`` at 80/10/10 with the salt pinned here
    (``HASH_SALT``). A block's split comes from a stable hash of its id, so a location has
    the same split in every dataset and year, and new chips never move existing ones; a
    build refuses to change a carried chip's block or hash split. A chip renamed after
    publication (``RENAMED_CHIPS``) keeps every split of its published id, and its block is
    scored under the published block's id, not the ``block`` value in the table.
  - ``split_admin2_v1``, with its unit in ``unit_admin2_v1``: whole admin2 units, balanced
    to 80/10/10 of locations within each country (largest units first). A unit with any
    presence-only chip is train. A row with no admin2 name is in its admin1's unit; a row
    without a country or admin1 uses its block as the unit, and so does a country with
    fewer than three admin2 units to balance. Frozen once published (see
    :func:`admin2_splits`), except that a unit that gains a presence-only chip becomes
    train.

- ``label_extent_pct``: the share (0-100, rounded to 0.01) of the chip where unlabelled land
  is background rather than unknown, from the chips file; 100 for a dataset without a label
  extent, null for a presence-only one.
- ``landcover_year``, ``landcover_year_exact``, ``landcover_dominant``,
  ``landcover_<class>_pct`` and ``landcover_nodata_pct``: the Impact Observatory 10 m
  annual land-cover shares of the chip (see :mod:`land_cover_table`), context for error
  analysis and not labels. Each is read from the ``land_cover`` file of
  :func:`build_chips_table` by (id, dataset year), else carried from the previous table by
  (id, dataset year), else null.
- ``q1_nodata_pct`` to ``q4_nodata_pct``: the share (0-100) of the chip with no data in each
  Sentinel-2 quarterly mosaic, read from the ``ftw:q1_nodata_pct`` to ``ftw:q4_nodata_pct``
  of the dataset's ``items.parquet``; null for a chip without that mosaic. Read again on
  every build, never carried, since a rebuild can change the images.
- ``geometry`` and ``bbox``.

The frozen columns exist nowhere else once the per-dataset files stop carrying ``split``,
so a build refuses anything that would lose them: a dataset of the previous table left
out, or chips of one gone (unless ``drop`` names the dataset), and a local predefined
dataset whose chips file has no ``split``.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd

from ftw_dataset_tools.api import land_cover_table
from ftw_dataset_tools.api.blocks import block_scores, chip_block_ids, mgrs_squares
from ftw_dataset_tools.api.geo import configure_source_coop_s3, ensure_spatial_loaded, sql_path
from ftw_dataset_tools.api.label_extent import LABEL_EXTENT_COLUMN
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

logger = get_logger(__name__)

TABLE_NAME = "chips.parquet"
SPLITS = ("train", "val", "test")
HASH_PERCENTS = (80, 10, 10)
HASH_SALT = "ftw-split-v1"  # SPLIT_HASH_VERSION when v1 was defined; never change it
ADMIN_COLUMNS = ("admin0_iso3", "admin0_name", "admin1_name", "admin2_name")
ADMIN2_SALT = "ftw-split-admin2-v1"  # never change it; a new scheme is split_admin2_v2
# A country needs this many admin2 units to give each split one; with fewer, blocks are units.
MIN_ADMIN2_UNITS = 3
DEFAULT_CHIP_SIZE_KM = 2.0
# Chip ids corrected after they were published: new id -> published id. FTW grid v0.2 gave
# 18 cells in Vasterbotten, Sweden, band C instead of W (same digits, same geometry); grid
# v0.3 fixes them. A renamed chip keeps the frozen splits of its published id: the previous
# table is read with each published id under its new id and block, and split_hash_v1 scores
# the published block (every chip in a renamed chip's block does, so the block stays whole).
# Never remove an entry: the hash of those blocks depends on it.
_BAND_C_TO_W = [
    "WM6472",
    "WM6678",
    "WM6866",
    "WM6868",
    "WM6880",
    "WM7060",
    "WM7074",
    "WM7078",
    "WM7084",
    "WM7086",
    "XM0076",
    "XM0276",
    "XN1266",
    "XN2436",
    "XN2438",
    "XN2634",
    "XN2636",
    "XN2834",
]
RENAMED_CHIPS = {f"ftw-33W{cell}": f"ftw-33C{cell}" for cell in _BAND_C_TO_W}
# The columns of the previous table a build reads, and those it can't do without.
_PREVIOUS_COLUMNS = (
    "dataset",
    "id",
    "block",
    "split_legacy",
    "split_predefined",
    "split_hash_v1",
    "unit_admin2_v1",
    "split_admin2_v1",
)
_PREVIOUS_REQUIRED = _PREVIOUS_COLUMNS[:6]
_LAND_COVER = land_cover_table.VALUE_COLUMNS
_LC_TYPES = {
    "landcover_year": "INTEGER",
    "landcover_year_exact": "BOOLEAN",
    "landcover_dominant": "VARCHAR",
    **dict.fromkeys(_LAND_COVER[3:], "DOUBLE"),
}
QUARTERS = ("q1", "q2", "q3", "q4")
NODATA_COLUMNS = tuple(f"{q}_nodata_pct" for q in QUARTERS)
# license_category, most to least permissive. The first three are open: any use, including
# commercial, with at most attribution or share-alike.
LICENSE_CATEGORIES = (
    "public-domain",
    "attribution",
    "share-alike",
    "non-commercial",
    "restricted",
    "unknown",
)
# By SPDX id, or by license link for "other". Anything not listed is "unknown" until judged.
LICENSES = {
    "CC0-1.0": "public-domain",
    "DL-DE-ZERO-2.0": "public-domain",
    "https://inspire.ec.europa.eu/metadata-codelist/ConditionsApplyingToAccessAndUse/"
    "noConditionsApply": "public-domain",
    # The same INSPIRE code as metadata records write it (Croatia's ARKOD archives)
    "http://inspire.ec.europa.eu/metadata-codelist/ConditionsApplyingToAccessAndUse/"
    "noConditionsApply": "public-domain",
    "CC-BY-4.0": "attribution",
    "DL-DE-BY-2.0": "attribution",
    "https://etalab.gouv.fr/licence-ouverte-open-licence": "attribution",
    "https://data.vlaanderen.be/id/licentie/modellicentie-gratis-hergebruik/v1.0": "attribution",
    # Catalonia's open information licence (reuse incl. commercial, cite the source); the old
    # page and the one it now redirects to
    "https://administraciodigital.gencat.cat/ca/dades/dades-obertes/informacio-practica/"
    "llicencies/": "attribution",
    "https://web.gencat.cat/ca/generalitat/dades-indicadors/dades-obertes/llicencies": (
        "attribution"
    ),
    # Slovenia's crop data (KMRS): "Javno dostopni podatki, ni omejitve uporabe, citiranje vira
    # obvezno" (eprostor.gov.si record 21ecba4a-1214-4617-8bf4-020d2f235a25)
    "https://rkg.gov.si/vstop/": "attribution",
    "CC-BY-SA-4.0": "share-alike",
    "CC-BY-SA-3.0": "share-alike",
    "https://go.planet.com/nicfi-pla-2024": "non-commercial",  # NICFI imagery terms
    # Lithuania's National Paying Agency: "Tik nekomerciniam naudojimui / Non-commercial use
    # only", copyright (its geoportal.lt metadata record's use limitation)
    "https://www.geoportal.lt/metadata-catalog/catalog/search/resource/details.page"
    "?uuid=%7B7AF3F5B2-DC58-4EC5-916C-813E994B2DCF%7D": "non-commercial",
    # St. Gallen: free public apps only; passing the data on needs approval
    "https://www.sg.ch/bauen/geoinformation/datenbezug/agb.html": "restricted",
}

_INSPIRE_NO_CONDITIONS = "No conditions to access and use (INSPIRE)"
_CATALONIA = "Llicència oberta d'ús d'informació - Catalunya"
# The name each "other" license link's publisher gives its terms, in English where the
# publisher gives one, with the original name in parentheses. Catalonia's page names its
# licence in Catalan only (its English page is machine-translated).
LICENSE_NAMES = {
    # inspire.ec.europa.eu registry label, code list "Conditions Applying To Access and Use"
    "https://inspire.ec.europa.eu/metadata-codelist/ConditionsApplyingToAccessAndUse/"
    "noConditionsApply": _INSPIRE_NO_CONDITIONS,
    "http://inspire.ec.europa.eu/metadata-codelist/ConditionsApplyingToAccessAndUse/"
    "noConditionsApply": _INSPIRE_NO_CONDITIONS,
    # Redirects to data.gouv.fr's etalab-2.0 page; the text is titled in both languages
    "https://etalab.gouv.fr/licence-ouverte-open-licence": "Open Licence 2.0 (Licence Ouverte 2.0)",
    # Dutch only on the page
    "https://data.vlaanderen.be/id/licentie/modellicentie-gratis-hergebruik/v1.0": (
        "Modellicentie voor gratis hergebruik v1.0"
    ),
    "https://administraciodigital.gencat.cat/ca/dades/dades-obertes/informacio-practica/"
    "llicencies/": _CATALONIA,
    "https://web.gencat.cat/ca/generalitat/dades-indicadors/dades-obertes/llicencies": _CATALONIA,
    # The page names no licence; the terms as the KMRS metadata record words them
    # (eprostor.gov.si record 21ecba4a-1214-4617-8bf4-020d2f235a25)
    "https://rkg.gov.si/vstop/": (
        "Public data, no use restrictions, cite the source "
        "(Javno dostopni podatki, ni omejitve uporabe, citiranje vira obvezno)"
    ),
    "https://go.planet.com/nicfi-pla-2024": "Planet NICFI Participant License Agreement 2024",
    # The record names no licence beyond its use limitation, so the agency
    "https://www.geoportal.lt/metadata-catalog/catalog/search/resource/details.page"
    "?uuid=%7B7AF3F5B2-DC58-4EC5-916C-813E994B2DCF%7D": "National Paying Agency, Lithuania",
    "https://www.sg.ch/bauen/geoinformation/datenbezug/agb.html": (
        "Nutzungsbedingungen für Geodaten des Kantons St.Gallen"
    ),
}

# The limit put ahead of the name, as "<limit> (<name>)", for the categories that limit use.
LICENSE_LABELS = {
    "non-commercial": "Non-commercial use only",
    "restricted": "Restricted use",
}
_NON_SPDX = frozenset({"other", "proprietary"})


def license_label(license: str | None, license_url: str | None) -> str | None:
    """A title for a dataset's license link: the SPDX id, or the name of its terms.

    Terms that limit use lead with the limit, e.g. "Non-commercial use only (<name>)".
    None for terms LICENSE_NAMES doesn't name.
    """
    if license and license not in _NON_SPDX:
        return license
    name = LICENSE_NAMES.get(license_url) if license == "other" else None
    if name is None:
        return None
    limit = LICENSE_LABELS.get(license_category(license, license_url))
    return f"{limit} ({name})" if limit else name


class ChipsTableError(Exception):
    """The inputs can't make a consistent table."""


@dataclass(frozen=True)
class DatasetInput:
    """Where one dataset's chips come from and how its splits were made."""

    dataset: str
    group: str
    chips: str  # path or URL of the chips file this build reads
    split_type: str | None
    km_size: float
    license: str | None = None
    license_url: str | None = None
    presence_only: bool = False
    label_extent: bool = False
    background: bool = False
    local: bool = False  # read from a local build rather than the published files
    items: str | None = None  # path or URL of items.parquet, when the collection links one


def license_category(license: str | None, license_url: str | None) -> str:
    """A dataset's LICENSE_CATEGORIES entry, from LICENSES."""
    if license in LICENSES:
        return LICENSES[license]
    return LICENSES.get(license_url, "unknown") if license == "other" else "unknown"


def license_fields(collection: dict) -> dict:
    """The dataset's license: its id, its own license link (not the embeddings'; the SPDX
    page for a standard id without one), and presence_only."""
    license = collection.get("license")
    links = [
        link["href"]
        for link in collection.get("links", [])
        if link.get("rel") == "license" and "olmoearth" not in link["href"].lower()
    ]
    url = links[0] if links else _spdx_url(license)
    return {
        "license": license,
        "license_url": url,
        "presence_only": bool(collection.get("ftw:presence_only", False)),
        "label_extent": bool(collection.get("ftw:label_extent", False)),
    }


def _spdx_url(license: str | None) -> str | None:
    return f"https://spdx.org/licenses/{license}.html" if license and license != "other" else None


def _sql(value: str) -> str:
    return f"'{sql_path(value)}'"


def _join(base: str, href: str) -> str:
    """``href`` resolved against the folder ``base`` (a path or URL), unless absolute."""
    return href if "://" in href else f"{base.rstrip('/')}/{href.removeprefix('./')}"


def _location(path_or_url: str | Path) -> str:
    """A URL as given, a path made absolute, so its folder is always ``rsplit("/")[0]``."""
    text = str(path_or_url)
    return text if "://" in text else str(Path(text).resolve())


def _read_json(location: str) -> dict:
    try:
        if "://" not in location:
            return json.loads(Path(location).read_text())
        with urllib.request.urlopen(location, timeout=60) as response:
            return json.load(response)
    except json.JSONDecodeError as err:
        raise ChipsTableError(f"{location} is not valid JSON: {err}") from err


def published_datasets(catalog_json: str, rel: str = "") -> list[str]:
    """``<group>/<id>`` for every collection the root catalog links, through its groups.

    Follows ``rel: child`` links: a child ``catalog.json`` (a group) is walked in turn,
    a child ``collection.json`` in a group is a published dataset. Datasets live in
    groups, so a collection the root links directly (the all-chips collection that holds
    this table) is not one.
    """
    catalog_json = _location(catalog_json)
    links = _read_json(catalog_json).get("links", [])
    base = catalog_json.rsplit("/", 1)[0]
    found: list[str] = []
    for link in links:
        if link["rel"] != "child":
            continue
        child = link["href"].removeprefix("./")
        folder = child.rsplit("/", 1)[0]
        if child.endswith("/collection.json"):
            if rel:
                found.append(f"{rel}{folder}")
        elif child.endswith("/catalog.json"):
            found += published_datasets(_join(base, child), f"{rel}{folder}/")
    return sorted(found)


def _collection_input(
    collection: dict, dataset: str, group: str, folder: str, chips: str, *, local: bool
) -> DatasetInput:
    items = _asset_href(collection, "items")
    return DatasetInput(
        dataset,
        group,
        chips,
        collection.get("ftw:split_type"),
        float(collection.get("ftw:chip_size_km", DEFAULT_CHIP_SIZE_KM)),
        **license_fields(collection),
        background=bool(collection.get("ftw:background", False)),
        local=local,
        items=_join(folder, items) if items else None,
    )


def _asset_href(collection: dict, key: str) -> str | None:
    return ((collection.get("assets") or {}).get(key) or {}).get("href")


def _read_local(folder: Path) -> tuple[dict, str]:
    """The collection of a dataset written by ``ftwd run`` into ``folder``, and its id."""
    collection_path = folder / "collection.json"
    if not collection_path.is_file():
        raise ChipsTableError(
            f"{folder}: {collection_path} does not exist (the table needs its license and "
            f"presence_only)"
        )
    collection = json.loads(collection_path.read_text())
    return collection, collection.get("id") or folder.name


def _local_input(folder: Path, collection: dict, dataset: str, group: str) -> DatasetInput:
    chips = Path(_join(str(folder), _asset_href(collection, "chips") or f"{dataset}_chips.parquet"))
    if not chips.is_file():
        raise ChipsTableError(f"{dataset}: --local, but {chips} does not exist")
    item = _collection_input(collection, dataset, group, str(folder), str(chips), local=True)
    if item.items and not Path(item.items).is_file():
        raise ChipsTableError(f"{dataset}: --local, but {item.items} does not exist")
    return item


def _published_inputs(catalog_json: str, data_base_url: str) -> dict[str, DatasetInput]:
    root = catalog_json.rsplit("/", 1)[0]
    inputs: dict[str, DatasetInput] = {}
    for relpath in published_datasets(catalog_json):
        group, _, folder = relpath.rpartition("/")
        collection = _read_json(_join(root, f"{relpath}/collection.json"))
        dataset = collection.get("id") or folder
        if dataset in inputs:
            raise ChipsTableError(
                f"{dataset} is published twice: in {inputs[dataset].group} and {group}"
            )
        href = _asset_href(collection, "chips") or f"./{dataset}_chips.parquet"
        base = f"{data_base_url.rstrip('/')}/{relpath}"
        inputs[dataset] = _collection_input(
            collection, dataset, group, base, _join(base, href), local=False
        )
    return inputs


def _local_group(dataset: str, published: DatasetInput | None, groups: Mapping[str, str]) -> str:
    given = groups.get(dataset)
    if published is None:
        if given is None:
            raise ChipsTableError(
                f"{dataset} is not in the catalog; give its group with --group {dataset}=<group>"
            )
        return given
    if given is not None and given != published.group:
        raise ChipsTableError(
            f"{dataset}: --group says {given}, but the catalog has it in {published.group}"
        )
    return published.group


def _add_local(
    inputs: dict[str, DatasetInput], local_dirs: Iterable[Path | str], groups: dict[str, str]
) -> None:
    """Add (or replace) each local build in ``inputs``."""
    local_ids = []
    for folder in map(Path, local_dirs):
        collection, dataset = _read_local(folder)
        local_ids.append(dataset)
        group = _local_group(dataset, inputs.get(dataset), groups)
        inputs[dataset] = _local_input(folder, collection, dataset, group)
    unknown = sorted(set(groups) - set(local_ids))
    if unknown:
        raise ChipsTableError(f"--group names {', '.join(unknown)}, which no --local dataset has")


def resolve_inputs(
    catalog_json: str | Path,
    data_base_url: str | None = None,
    local_dirs: Iterable[Path | str] = (),
    groups: Mapping[str, str] | None = None,
) -> list[DatasetInput]:
    """One input per dataset the root catalog links, plus each local build.

    Published chips files are read from ``data_base_url`` (default: the catalog's own
    folder) joined with the collection's path relative to the catalog root. A local
    build (a directory written by ``ftwd run``) replaces the published dataset of the
    same id; one the catalog doesn't have needs its group in ``groups``.
    """
    catalog_json = _location(catalog_json)
    base = data_base_url or catalog_json.rsplit("/", 1)[0]
    inputs = _published_inputs(catalog_json, base)
    _add_local(inputs, local_dirs, dict(groups or {}))
    if not inputs:
        raise ChipsTableError(
            f"{catalog_json} doesn't link any datasets, and there was no local build "
            f"(pass the root catalog, whose groups have the datasets)"
        )
    return [inputs[k] for k in sorted(inputs)]


def _columns(con: duckdb.DuckDBPyConnection, source: str) -> set[str]:
    return {
        r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({_sql(source)})").fetchall()
    }


def _read_dataset(item: DatasetInput, out: Path) -> None:
    """One dataset's rows as a parquet file in the table's column order (no hash yet)."""
    try:
        _copy_dataset(item, out)
    except duckdb.Error as err:
        raise ChipsTableError(f"{item.dataset}: {err}") from err


def _license_select(item: DatasetInput) -> str:
    def literal(value: str | None) -> str:
        return _sql(value) if value else "NULL"

    category = license_category(item.license, item.license_url)
    return ", ".join(
        [
            f"{literal(item.license)}::VARCHAR AS license",
            f"{literal(item.license_url)}::VARCHAR AS license_url",
            f"{_sql(category)} AS license_category",
            f"{'true' if item.presence_only else 'false'} AS presence_only",
            f"{'true' if item.background else 'false'} AS background",
        ]
    )


def _check_local_split(item: DatasetInput, cols: set[str]) -> None:
    """Refuse a local predefined dataset whose chips file lost its split."""
    if item.local and item.split_type == "predefined" and "split" not in cols:
        raise ChipsTableError(
            f"{item.dataset}: the collection uses predefined splits, but "
            f"{item.chips} has no split column"
        )


def _connect(source: str) -> duckdb.DuckDBPyConnection:
    """A connection that reads ``source``; httpfs only for an S3 source, so threads reading
    local files never race to install it."""
    con = duckdb.connect(":memory:")
    con.execute("SET enable_progress_bar = false")
    ensure_spatial_loaded(con)
    if source.startswith("s3://"):
        configure_source_coop_s3(con)
    return con


def _install_extensions(sources: Sequence[str]) -> None:
    """Install spatial (and httpfs for remote sources) once, before the pool's threads
    each load them: concurrent INSTALLs race on a machine that has neither yet."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("INSTALL spatial")
        if any("://" in s for s in sources):
            con.execute("INSTALL httpfs")
    finally:
        con.close()


def _nodata_source(con: duckdb.DuckDBPyConnection, item: DatasetInput) -> str:
    """A query with one row per chip that has a quarterly mosaic: ``id`` and NODATA_COLUMNS.

    ``items.parquet`` has a chip's item as ``<chip id>_<year>``. The quarters' own items
    (``<chip id>_<year>_q1_s2``) don't have these properties.
    """
    cols = _columns(con, item.items) if item.items else set()
    values = {q: f"ftw:{q}_nodata_pct" for q in QUARTERS}
    if not any(v in cols for v in values.values()):
        nulls = ", ".join(f"NULL::DOUBLE AS {c}" for c in NODATA_COLUMNS)
        return f"SELECT NULL::VARCHAR AS id, {nulls} WHERE false"
    select = ", ".join(
        f'"{v}"::DOUBLE AS {q}_nodata_pct' if v in cols else f"NULL::DOUBLE AS {q}_nodata_pct"
        for q, v in values.items()
    )
    some = " OR ".join(f'"{v}" IS NOT NULL' for v in values.values() if v in cols)
    query = (
        f"SELECT regexp_replace(id, '_[0-9]{{4}}$', '') AS id, {select} "
        f"FROM read_parquet({_sql(item.items)}) WHERE {some}"
    )
    dup = con.execute(f"SELECT id FROM ({query}) GROUP BY id HAVING count(*) > 1 LIMIT 1")
    if row := dup.fetchone():
        raise ChipsTableError(f"{item.dataset}: {item.items} has several items for chip {row[0]}")
    return query


def _label_extent_select(item: DatasetInput, cols: set[str]) -> str:
    """The share of the chip whose unlabelled land is background, not unknown.

    From the chips file; 100 for a dataset without a label extent, whose labels are taken
    as complete, and null for a presence-only one, whose unlabelled land is all unknown.
    """
    if item.label_extent and LABEL_EXTENT_COLUMN not in cols:
        raise ChipsTableError(
            f"{item.dataset}: the collection has a label extent, but {item.chips} has no "
            f"{LABEL_EXTENT_COLUMN} column"
        )
    if item.presence_only:
        value = "NULL"
    else:
        value = f"c.{LABEL_EXTENT_COLUMN}" if LABEL_EXTENT_COLUMN in cols else "100"
    return f"{value}::DOUBLE AS {LABEL_EXTENT_COLUMN}"


def _copy_dataset(item: DatasetInput, out: Path) -> None:
    con = _connect(item.chips)
    try:
        cols = _columns(con, item.chips)
        _check_local_split(item, cols)
        admin = ", ".join(f"c.{c}" if c in cols else f"NULL::VARCHAR AS {c}" for c in ADMIN_COLUMNS)
        split = "c.split" if "split" in cols else "NULL::VARCHAR"
        predefined = split if item.split_type == "predefined" else "NULL::VARCHAR"
        con.execute(f"""
            COPY (SELECT {_sql(item.dataset)} AS dataset, {_sql(item.group)} AS "group",
                         c.id, {admin}, {_license_select(item)}, c.geometry, c.bbox,
                         NULL::VARCHAR AS split_legacy, {predefined} AS split_predefined,
                         {_label_extent_select(item, cols)},
                         {", ".join(f"n.{c}" for c in NODATA_COLUMNS)}
                  FROM read_parquet({_sql(item.chips)}) c
                  LEFT JOIN ({_nodata_source(con, item)}) n ON n.id = c.id)
            TO {_sql(str(out))} (FORMAT parquet)""")
    finally:
        con.close()


def hash_splits(ids: Sequence[str], km_size: float) -> tuple[np.ndarray, np.ndarray]:
    """``(block, split_hash_v1)`` for each chip id: block3x3-hash at HASH_PERCENTS."""
    blocks = chip_block_ids(pd.Series(ids), km_size)
    scores = block_scores(blocks.replace(renamed_blocks(km_size)), HASH_SALT).to_numpy()
    train, val = HASH_PERCENTS[0] / 100, (HASH_PERCENTS[0] + HASH_PERCENTS[1]) / 100
    return blocks.to_numpy(), np.where(
        scores < train, "train", np.where(scores < val, "val", "test")
    )


def renamed_blocks(km_size: float) -> dict[str, str]:
    """Block of each renamed chip -> the block of its published id (``RENAMED_CHIPS``)."""
    new = chip_block_ids(pd.Series(list(RENAMED_CHIPS)), km_size)
    old = chip_block_ids(pd.Series(list(RENAMED_CHIPS.values())), km_size)
    return dict(zip(new, old, strict=True))


def _load_previous(con: duckdb.DuckDBPyConnection, previous: str) -> None:
    """Table ``published``: the previous table, each renamed chip under its new id and block.

    Every frozen value (split_legacy, split_predefined, split_hash_v1, the admin2 unit and
    split) then carries to the new id as it would to an unchanged one.
    """
    try:
        cols = _columns(con, previous)
    except duckdb.Error as err:
        raise ChipsTableError(f"can't read the previous table {previous}: {err}") from err
    missing = [c for c in _PREVIOUS_REQUIRED if c not in cols]
    if missing:
        raise ChipsTableError(
            f"can't read the previous table {previous}: it has no {', '.join(missing)}"
        )
    carried = _PREVIOUS_COLUMNS + (_LAND_COVER if "landcover_year" in cols else ())
    select = ", ".join(f'"{c}"' for c in carried if c in cols)
    con.execute(f"CREATE TABLE published AS SELECT {select} FROM read_parquet({_sql(previous)})")
    old_ids = pd.Series(list(RENAMED_CHIPS.values()))
    new_ids = pd.Series(list(RENAMED_CHIPS))
    con.register(
        "renames_df",
        pd.DataFrame(
            {
                "old": old_ids,
                "new": new_ids,
                "old_square": mgrs_squares(old_ids),
                "new_square": mgrs_squares(new_ids),
            }
        ),
    )
    con.execute("""
        UPDATE published SET id = r.new,
               block = r.new_square || substr(published.block, length(r.old_square) + 1)
        FROM renames_df r WHERE published.id = r.old""")
    con.unregister("renames_df")


def _score(key: str) -> float:
    """A stable score in [0, 1) for an admin2 unit, the same on every machine and run."""
    digest = hashlib.blake2b(f"{ADMIN2_SALT}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def _admin2_keys(loc: pd.DataFrame) -> pd.Series:
    return (
        loc["country"].fillna("") + "|" + loc["admin1"].fillna("") + "|" + loc["admin2"].fillna("")
    )


def _units(locations: pd.DataFrame, frozen_blocks: dict[str, bool]) -> np.ndarray:
    """Each location's admin2 unit, or its block where the country has too few units.

    ``frozen_blocks`` (country -> uses blocks) keeps a carried country's kind of unit, so
    a country never switches between admin2 units and blocks once published.
    """
    loc = locations
    known = loc["country"].notna() & loc["admin1"].notna()
    admin2 = _admin2_keys(loc)
    eligible = admin2[known & ~loc["unit_po"]].groupby(loc["country"]).nunique()
    few = loc["country"].map(eligible).fillna(0) < MIN_ADMIN2_UNITS
    frozen = loc["country"].map(frozen_blocks)
    few = np.where(frozen.notna(), frozen, few).astype(bool)
    block = loc["country"].fillna("") + "|block:" + loc["block"]
    return np.where(known & ~few, admin2, block)


def _fill(units: dict[str, int], counts: dict[str, int]) -> dict[str, str]:
    """Splits for new ``units`` (unit -> locations) of one country.

    Largest first (then in hash order), each to the split furthest below its share,
    counting ``counts`` (split -> locations) already there. A split left with no
    locations then takes the smallest new unit of a split that has more than one, so a
    country with three units or more gets all three splits.
    """
    shares = dict(zip(SPLITS, (p / 100 for p in HASH_PERCENTS), strict=True))
    total = sum(counts.values()) + sum(units.values())
    have = {s: counts.get(s, 0) for s in SPLITS}
    out = {}
    for unit in sorted(units, key=lambda u: (-units[u], _score(u), u)):
        split = max(SPLITS, key=lambda s: shares[s] * total - have[s])
        out[unit] = split
        have[split] += units[unit]
    _fill_missing(out, units, counts, have)
    return out


def _donors(out: dict[str, str], counts: dict[str, int]) -> list[str]:
    """Splits with more than one unit, counting the country's carried locations as one."""
    per_split = Counter(out.values())
    return [s for s in SPLITS if per_split[s] + (counts.get(s, 0) > 0) > 1]


def _fill_missing(
    out: dict[str, str], units: dict[str, int], counts: dict[str, int], have: dict[str, int]
) -> None:
    """Give each split without locations the smallest new unit of a split with several."""
    for missing in [s for s in SPLITS if have[s] == 0]:
        donors = _donors(out, counts)
        if not donors:
            break
        donor = max(donors, key=lambda s: have[s])
        unit = min((u for u, s in out.items() if s == donor), key=lambda u: (units[u], u))
        out[unit], have[donor], have[missing] = missing, have[donor] - units[unit], units[unit]


def _frozen_blocks(loc: pd.DataFrame, is_carried: pd.Series, carried: pd.DataFrame) -> dict:
    """Country -> whether its carried locations use blocks as units."""
    frozen = loc[is_carried & loc["country"].notna() & loc["admin1"].notna()]
    return (
        frozen["id"]
        .map(carried["unit"])
        .astype(str)
        .str.contains("|block:", regex=False)
        .groupby(frozen["country"])
        .all()
        .to_dict()
    )


def admin2_splits(locations: pd.DataFrame, previous: pd.DataFrame | None = None) -> pd.DataFrame:
    """``unit_admin2_v1`` and ``split_admin2_v1`` per location.

    ``locations``: one row per id with ``country``, ``admin1``, ``admin2``, ``block`` and
    ``presence_only`` (any of its rows). ``previous``: ``id``, ``unit``, ``split`` from the
    published table, or None for a first build. Returns ``id``, ``unit``, ``split``.

    A later build carries every chip's unit and split and each country's kind of unit,
    gives a new chip of a known unit that unit's split, and fills new units into the split
    furthest below its share in their country. A unit with a presence-only chip is
    train as a whole, also when it was frozen as val or test.
    """
    loc = locations.reset_index(drop=True).copy()
    prev = previous if previous is not None else pd.DataFrame(columns=["id", "unit", "split"])
    carried = prev.set_index("id")
    # a unit is presence-only when any location in it is; first by admin2, to decide the units
    loc["unit_po"] = loc.groupby(_admin2_keys(loc))["presence_only"].transform("any")
    is_carried = loc["id"].isin(carried.index)
    loc["unit"] = _units(loc, _frozen_blocks(loc, is_carried, carried))
    loc.loc[is_carried, "unit"] = loc.loc[is_carried, "id"].map(carried["unit"])
    loc["unit_po"] = loc.groupby("unit")["presence_only"].transform("any")
    known = dict(zip(prev["unit"], prev["split"], strict=True))
    loc["split"] = loc["unit"].map(known).astype(object)
    loc.loc[loc["unit_po"], "split"] = "train"
    open_ = loc[loc["split"].isna()]
    country = loc["country"].fillna("")
    for c, new in open_.groupby(country[open_.index]):
        base = loc[(country == c) & loc["split"].notna() & ~loc["unit_po"]]
        filled = _fill(new.groupby("unit").size().to_dict(), base["split"].value_counts().to_dict())
        loc.loc[new.index, "split"] = new["unit"].map(filled)
    return loc[["id", "unit", "split"]]


def _report_moves(con: duckdb.DuckDBPyConnection) -> None:
    """Log the units and published chips that left val or test, by dataset and old split.

    A chip counts as moved only if its dataset had it in the previous table. A moved unit is
    logged also when none of its published chips are in this build.

    Warns about each unit that takes chips of other datasets along, with the presence-only
    datasets that moved it, so a stray chip that moves a large unit is easy to see.
    """
    con.execute("""
        CREATE TEMP VIEW unit_chips AS
        SELECT a.unit_admin2_v1 AS unit, r.dataset, r.presence_only, p.split_admin2_v1 AS old,
               coalesce(old IN ('val', 'test') AND a.split_admin2_v1 = 'train', false) AS moved
        FROM rows r JOIN admin2 a USING (id) LEFT JOIN published p USING (dataset, id)""")
    for split, units, chips in con.execute("""
        WITH was AS (SELECT DISTINCT unit, split FROM prev_admin2 WHERE split IN ('val', 'test')),
             now AS (SELECT DISTINCT unit_admin2_v1 AS unit FROM admin2
                     WHERE split_admin2_v1 = 'train'),
             chips AS (SELECT unit, count(*) AS n FROM unit_chips WHERE moved GROUP BY unit)
        SELECT split, count(*), coalesce(sum(n), 0)::BIGINT
        FROM was JOIN now USING (unit) LEFT JOIN chips USING (unit)
        GROUP BY split ORDER BY split""").fetchall():
        logger.info(f"split_admin2_v1: {units:,} {split} units ({chips:,} chips) moved to train")
    for dataset, presence_only, split, units, chips in con.execute("""
        SELECT dataset, presence_only, old, count(DISTINCT unit), count(*) FROM unit_chips
        WHERE moved GROUP BY ALL ORDER BY ALL""").fetchall():
        note = "" if presence_only else " (not presence-only)"
        logger.info(f"  {dataset}{note}: {chips:,} {split} chips in {units:,} units")
    for unit, split, lost, cause in con.execute("""
        WITH counts AS (SELECT unit, dataset, presence_only, max(old) FILTER (moved) AS old,
                               count(*) AS n, count(*) FILTER (moved) AS n_moved
                        FROM unit_chips GROUP BY ALL)
        SELECT unit, max(old) FILTER (NOT presence_only),
               string_agg(format('{} {:,}', dataset, n_moved), ', ' ORDER BY dataset)
                   FILTER (NOT presence_only AND n_moved > 0) AS lost,
               string_agg(format('{} {:,}', dataset, n), ', ' ORDER BY dataset)
                   FILTER (presence_only)
        FROM counts GROUP BY unit HAVING lost IS NOT NULL ORDER BY unit""").fetchall():
        logger.warning(
            f"{split} unit {unit} is now train because of presence-only chips ({cause}); "
            f"other datasets lose {split} chips there ({lost})"
        )


def _admin2_table(con: duckdb.DuckDBPyConnection, previous: str) -> None:
    """Table ``admin2(id, unit_admin2_v1, split_admin2_v1)`` over the chips in ``rows``."""
    # one row's whole admin tuple (the smallest), so a location's unit is stable across runs
    locations = con.execute("""
        SELECT id, a[1] AS country, a[2] AS admin1, a[3] AS admin2, block, presence_only
        FROM (SELECT r.id, min([r.admin0_iso3, r.admin1_name, r.admin2_name]) AS a,
                     min(h.block) AS block, bool_or(r.presence_only) AS presence_only
              FROM rows r JOIN sizes s USING (dataset)
              JOIN hashed h ON h.id = r.id AND h.km_size = s.km_size GROUP BY r.id)""").df()
    published = {r[0] for r in con.execute("DESCRIBE published").fetchall()}
    missing = [c for c in ("unit_admin2_v1", "split_admin2_v1") if c not in published]
    if missing:
        raise ChipsTableError(
            f"the previous table {previous} has no {', '.join(missing)}, so the split would "
            f"start from scratch"
        )
    con.execute("""
        CREATE TABLE prev_admin2 AS
        SELECT id, any_value(unit_admin2_v1) AS unit, any_value(split_admin2_v1) AS split
        FROM published GROUP BY id""")
    prev = con.execute("SELECT * FROM prev_admin2").df()
    out = admin2_splits(locations, prev)
    con.register(
        "admin2_df", out.rename(columns={"unit": "unit_admin2_v1", "split": "split_admin2_v1"})
    )
    con.execute("CREATE TABLE admin2 AS SELECT * FROM admin2_df")
    _report_moves(con)


def _distinct_ids(con: duckdb.DuckDBPyConnection, datasets: list[str]) -> list[str]:
    rows = con.execute(
        "SELECT DISTINCT id FROM rows WHERE dataset IN (SELECT unnest(?))", [datasets]
    ).fetchall()
    return [r[0] for r in rows]


def _hash_table(con: duckdb.DuckDBPyConnection, inputs: list[DatasetInput]) -> None:
    """Table ``hashed(id, km_size, block, split_hash_v1)`` over the chips in ``rows``."""
    sizes = {item.dataset: item.km_size for item in inputs}
    frames = []
    for km_size in sorted(set(sizes.values())):
        ids = _distinct_ids(con, [d for d, k in sizes.items() if k == km_size])
        blocks, splits = hash_splits(ids, km_size)
        frames.append(
            pd.DataFrame({"id": ids, "km_size": km_size, "block": blocks, "split_hash_v1": splits})
        )
    hashed = (
        pd.concat(frames)
        if frames
        else pd.DataFrame(columns=["id", "km_size", "block", "split_hash_v1"])
    )
    con.register("hashed_df", hashed)
    con.execute("CREATE TABLE hashed AS SELECT * FROM hashed_df")
    con.register(
        "sizes_df", pd.DataFrame({"dataset": list(sizes), "km_size": list(sizes.values())})
    )
    con.execute("CREATE TABLE sizes AS SELECT * FROM sizes_df")


def _check_left_out(con: duckdb.DuckDBPyConnection, names: set[str], drop: set[str]) -> None:
    missing = {r[0] for r in con.execute("SELECT DISTINCT dataset FROM prev").fetchall()} - names
    if missing - drop:
        raise ChipsTableError(
            f"the previous table has {', '.join(sorted(missing - drop))}, which this build "
            f"leaves out; their frozen splits would be lost (--drop them if that is intended)"
        )


def _check_gone(
    con: duckdb.DuckDBPyConnection,
    names: set[str],
    drop: set[str],
    drop_chips: Mapping[str, Collection[str]],
) -> None:
    """Refuse chips of the previous table that are gone with frozen splits; note the others."""
    for dataset, gone, frozen in con.execute(
        """
            SELECT dataset, count(*), count(split_legacy) + count(split_predefined)
            FROM prev ANTI JOIN rows USING (dataset, id)
            WHERE dataset IN (SELECT unnest(?)) GROUP BY ALL ORDER BY ALL""",
        [sorted(names)],
    ).fetchall():
        if frozen and dataset not in drop:
            _check_gone_listed(con, dataset, gone, drop_chips.get(dataset, ()))
        logger.info(f"{dataset}: {gone:,} chips of the previous table are gone")


def _check_gone_listed(
    con: duckdb.DuckDBPyConnection, dataset: str, gone: int, allowed: Collection[str]
) -> None:
    """Refuse ``dataset``'s gone chips with a frozen split unless ``allowed`` lists each one."""
    unlisted = [
        row[0]
        for row in con.execute(
            """SELECT id FROM prev ANTI JOIN rows USING (dataset, id)
               WHERE dataset = ? AND (split_legacy IS NOT NULL OR split_predefined IS NOT NULL)
               ORDER BY id""",
            [dataset],
        ).fetchall()
        if row[0] not in allowed
    ]
    if unlisted:
        raise ChipsTableError(
            f"{dataset}: {gone:,} chips of the previous table are gone, {len(unlisted):,} of "
            f"them unlisted with their frozen splits (e.g. {unlisted[0]}; changed chip ids, or "
            f"an empty or wrong chips file?); --drop {dataset}, or --drop-chips the chips, if "
            f"that is intended"
        )


def read_drop_chips(path: Path | str) -> dict[str, frozenset[str]]:
    """``{dataset: chip ids}`` from a CSV with ``dataset`` and ``id`` columns.

    Raises:
        ChipsTableError: If the file cannot be read or lacks either column.
    """
    import csv

    try:
        with Path(path).open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not {"dataset", "id"} <= set(reader.fieldnames or ()):
                raise ChipsTableError(f"{path} needs dataset and id columns")
            chips: dict[str, set[str]] = {}
            for row in reader:
                chips.setdefault(row["dataset"].strip(), set()).add(row["id"].strip())
    except (OSError, UnicodeDecodeError, csv.Error) as err:
        raise ChipsTableError(f"can't read {path}: {err}") from err
    return {dataset: frozenset(ids) for dataset, ids in chips.items()}


def _carry_frozen(
    con: duckdb.DuckDBPyConnection,
    inputs: list[DatasetInput],
    drop: set[str],
    drop_chips: Mapping[str, Collection[str]],
) -> None:
    """Fill ``split_legacy`` and ``split_predefined`` from the previous table.

    A local rebuild keeps each chip's train or val from the previous table too, since val is
    a sample of the source's train chips; test follows its file, as the source says it. A
    source that gains its own val needs ``drop`` to replace the sample.

    Refuses when a dataset of the previous table is not an input (its frozen splits would be
    lost), unless ``drop`` names it, and when chips with a frozen split are gone, unless
    ``drop`` names the dataset or ``drop_chips`` lists each chip. Reports chips a local
    rebuild no longer has.
    """
    con.execute(
        "CREATE TABLE prev AS SELECT dataset, id, split_legacy, split_predefined FROM published"
    )
    names = {item.dataset for item in inputs}
    _check_left_out(con, names, drop)
    _check_gone(con, names, drop, drop_chips)
    con.execute("""UPDATE rows SET split_legacy = prev.split_legacy FROM prev
                   WHERE rows.dataset = prev.dataset AND rows.id = prev.id""")
    predefined = sorted(i.dataset for i in inputs if i.split_type == "predefined" and not i.local)
    con.execute(
        """UPDATE rows SET split_predefined = prev.split_predefined FROM prev
                   WHERE rows.dataset = prev.dataset AND rows.id = prev.id
                     AND rows.dataset IN (SELECT unnest(?))""",
        [predefined],
    )
    con.execute(
        """UPDATE rows SET split_predefined = prev.split_predefined FROM prev
                   WHERE rows.dataset = prev.dataset AND rows.id = prev.id
                     AND rows.dataset NOT IN (SELECT unnest(?::VARCHAR[]))
                     AND rows.split_predefined IN ('train', 'val')
                     AND prev.split_predefined IN ('train', 'val')""",
        [sorted(drop)],
    )


def check_hash_unchanged(con: duckdb.DuckDBPyConnection) -> None:
    """Refuse when a chip carried from the previous table gets another block or hash split."""
    moved = con.execute("""
        SELECT r.dataset, r.id FROM rows r JOIN sizes s USING (dataset)
        JOIN hashed h ON h.id = r.id AND h.km_size = s.km_size
        JOIN prev_hash p ON p.dataset = r.dataset AND p.id = r.id
        WHERE p.block IS DISTINCT FROM h.block OR p.split_hash_v1 IS DISTINCT FROM h.split_hash_v1
        LIMIT 1""").fetchone()
    if moved:
        raise ChipsTableError(
            f"{moved[0]}: chip {moved[1]} would change its block or split_hash_v1; a hash "
            f"version never moves a chip (did chip_block_ids change? then define split_hash_v2)"
        )


def _check_values(con: duckdb.DuckDBPyConnection) -> None:
    """Refuse split values outside train/val/test in the columns read from files."""
    for column in ("split_legacy", "split_predefined"):  # the hash is ours
        bad = con.execute(
            f"SELECT dataset, {column} FROM rows WHERE {column} IS NOT NULL "
            f"AND {column} NOT IN {SPLITS} LIMIT 1"
        ).fetchone()
        if bad:
            raise ChipsTableError(f"{bad[0]}: {column} has the value {bad[1]!r}")


def _check_renamed(con: duckdb.DuckDBPyConnection) -> None:
    """Refuse a chip still under the id it had before ``RENAMED_CHIPS`` renamed it."""
    stale = con.execute(
        "SELECT dataset, id FROM rows WHERE id IN (SELECT unnest(?)) ORDER BY ALL LIMIT 1",
        [list(RENAMED_CHIPS.values())],
    ).fetchone()
    if stale:
        new = {v: k for k, v in RENAMED_CHIPS.items()}[stale[1]]
        raise ChipsTableError(
            f"{stale[0]}: chip {stale[1]} was renamed to {new}; rebuild its chips file"
        )


def check_rows(con: duckdb.DuckDBPyConnection, inputs: list[DatasetInput]) -> None:
    """Refuse duplicate rows, split values outside train/val/test, and a predefined dataset
    left with no ``split_predefined`` (its file has no ``split`` and nothing was carried)."""
    dup = con.execute(
        "SELECT dataset, id FROM rows GROUP BY ALL HAVING count(*) > 1 LIMIT 1"
    ).fetchone()
    if dup:
        raise ChipsTableError(f"{dup[0]}: chip {dup[1]} appears more than once")
    _check_values(con)
    predefined = sorted(i.dataset for i in inputs if i.split_type == "predefined")
    empty = con.execute(
        """SELECT dataset FROM rows WHERE dataset IN (SELECT unnest(?))
           GROUP BY ALL HAVING count(split_predefined) = 0 ORDER BY ALL LIMIT 1""",
        [predefined],
    ).fetchone()
    if empty:
        raise ChipsTableError(
            f"{empty[0]}: the collection uses predefined splits, but no chip has one "
            f"(add it with --local from a build whose chips file has split)"
        )


_FINAL_SELECT = """
    SELECT r.dataset, r."group", r.id, h.block, {admin},
           r.license, r.license_url, r.license_category, r.presence_only, r.background,
           r.split_legacy, r.split_predefined, h.split_hash_v1,
           a.unit_admin2_v1, a.split_admin2_v1, r.{label_extent},
           {land_cover},
           {nodata},
           r.geometry, r.bbox
    FROM rows r JOIN sizes s USING (dataset)
    JOIN hashed h ON h.id = r.id AND h.km_size = s.km_size
    JOIN admin2 a ON a.id = r.id
    LEFT JOIN lc_new n ON n.id = r.id AND n.year = {year}
    LEFT JOIN lc_old o ON o.id = r.id AND o.year = {year}
    ORDER BY r."group", r.dataset, r.id"""


def _load_land_cover(con: duckdb.DuckDBPyConnection, land_cover: Path | str | None) -> None:
    """Tables ``lc_new`` (the ``land_cover`` file, by id and year) and ``lc_old`` (the
    previous table's columns, by dataset and id), empty when there is no such source."""
    shape = ", ".join(f'NULL::{t} AS "{c}"' for c, t in _LC_TYPES.items())
    if land_cover is None:
        con.execute(
            f"CREATE TABLE lc_new AS SELECT NULL::VARCHAR AS id, NULL::INTEGER AS year, {shape} WHERE false"
        )
    else:
        try:
            cols = _columns(con, str(land_cover))
            missing = [c for c in ("id", "year", *_LAND_COVER) if c not in cols]
            if missing:
                raise ChipsTableError(f"{land_cover} has no {', '.join(missing)}")
            select = ", ".join(
                f'"{c}"::{_LC_TYPES[c]} AS "{c}"' if c in _LC_TYPES else f'"{c}"'
                for c in ("id", "year", *_LAND_COVER)
            )
            con.execute(
                f"CREATE TABLE lc_new AS SELECT {select} FROM read_parquet({_sql(str(land_cover))})"
            )
        except duckdb.Error as err:
            raise ChipsTableError(f"can't read the land cover file {land_cover}: {err}") from err
        dup = con.execute(
            "SELECT id, year FROM lc_new GROUP BY id, year HAVING count(*) > 1 LIMIT 1"
        ).fetchone()
        if dup:
            raise ChipsTableError(f"{land_cover} has more than one row for {dup[0]} in {dup[1]}")
    have = _table_columns(con, "published")
    old = tuple(c for c in _LAND_COVER if c in have) if "landcover_year" in have else ()
    kept = ", ".join(
        f'any_value("{c}") AS "{c}"' if c in old else f'NULL::{_LC_TYPES[c]} AS "{c}"'
        for c in _LAND_COVER
    )
    year = (
        f"TRY_CAST(regexp_extract(dataset, '{land_cover_table.YEAR_FROM_DATASET}', 1) AS INTEGER)"
    )
    where = "WHERE landcover_year IS NOT NULL" if old else "WHERE false"
    con.execute(
        f"CREATE TABLE lc_old AS SELECT id, {year} AS year, {kept} FROM published {where} "
        "GROUP BY id, year"
    )


def _table_columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    return {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}


def _land_cover_select() -> str:
    """Each land-cover column: the new file's value when it has a map for the chip, else the previous table's."""
    return ", ".join(
        f'CASE WHEN n.landcover_year IS NOT NULL THEN n."{c}" ELSE o."{c}" END AS "{c}"'
        for c in _LAND_COVER
    )


def _assemble(
    con: duckdb.DuckDBPyConnection,
    parts: list[Path],
    inputs: list[DatasetInput],
    previous: str,
    drop: set[str],
    drop_chips: Mapping[str, Collection[str]],
    land_cover: Path | str | None = None,
) -> None:
    """Load the per-dataset parts, carry and check the splits, and add the derived tables."""
    files = ", ".join(_sql(str(p)) for p in parts)
    con.execute(f"CREATE TABLE rows AS SELECT * FROM read_parquet([{files}])")
    _check_renamed(con)
    _load_previous(con, previous)
    _carry_frozen(con, inputs, drop, drop_chips)
    _hash_table(con, inputs)
    check_rows(con, inputs)
    con.execute("CREATE TABLE prev_hash AS SELECT dataset, id, block, split_hash_v1 FROM published")
    check_hash_unchanged(con)
    _admin2_table(con, previous)
    _load_land_cover(con, land_cover)


def _write(con: duckdb.DuckDBPyConnection, joined: Path, out: Path) -> int:
    import geoparquet_io as gpio

    admin = ", ".join(f"r.{c}" for c in ADMIN_COLUMNS)
    year = (
        f"TRY_CAST(regexp_extract(r.dataset, '{land_cover_table.YEAR_FROM_DATASET}', 1) AS INTEGER)"
    )
    nodata = ", ".join(f"r.{c}" for c in NODATA_COLUMNS)
    select = _FINAL_SELECT.format(
        admin=admin,
        land_cover=_land_cover_select(),
        nodata=nodata,
        year=year,
        label_extent=LABEL_EXTENT_COLUMN,
    )
    con.execute(f"COPY ({select}) TO {_sql(str(joined))} (FORMAT parquet)")
    gpio.read(str(joined)).write(str(out))
    written = con.execute(f"SELECT count(*) FROM read_parquet({_sql(str(out))})").fetchone()[0]
    expected = con.execute("SELECT count(*) FROM rows").fetchone()[0]
    if written != expected:
        out.unlink()
        raise ChipsTableError(f"wrote {written:,} rows from {expected:,} chips")
    missing = con.execute(
        f"SELECT count(*) FROM read_parquet({_sql(str(out))}) WHERE landcover_year IS NULL"
    ).fetchone()[0]
    if missing:
        logger.warning(
            f"{missing:,} of {written:,} chips have no land cover (new, or in no IO map); "
            "run chips-land-cover with --known on this table and build again with --land-cover"
        )
    _warn_no_nodata(con)
    return written


def _warn_no_nodata(con: duckdb.DuckDBPyConnection) -> None:
    """Name the datasets with chips that lack the nodata share of a quarter."""
    none = " OR ".join(f"{c} IS NULL" for c in NODATA_COLUMNS)
    rows = con.execute(
        f"SELECT dataset, count(*) FROM rows WHERE {none} GROUP BY dataset ORDER BY dataset"
    ).fetchall()
    if rows:
        logger.warning(
            f"{sum(n for _, n in rows):,} chips lack a value in q1_nodata_pct to q4_nodata_pct "
            f"({', '.join(f'{d} {n:,}' for d, n in rows)}): no quarterly mosaics, no items asset "
            "in the collection, or an items.parquet written before the images were selected, "
            "which the stac stage or the catalog's catalogize.py writes again"
        )


def _keep_predefined(
    inputs: list[DatasetInput], previous: str, drop: frozenset[str] = frozenset()
) -> list[DatasetInput]:
    """Treat a dataset with a published ``split_predefined`` as predefined.

    A collection built with the splits stage off has no ``ftw:split_type``, so without
    this its frozen ``split_predefined`` would be dropped without a word. As predefined,
    a published one is carried from ``previous`` and a local one must have ``split``.
    One whose collection now names another split type is refused unless ``drop`` names it.
    """
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(
            f"SELECT DISTINCT dataset FROM read_parquet({_sql(previous)}) "
            f"WHERE split_predefined IS NOT NULL"
        ).fetchall()
    except duckdb.Error as err:
        raise ChipsTableError(f"can't read the previous table {previous}: {err}") from err
    finally:
        con.close()
    had = {r[0] for r in rows}
    changed = sorted(
        i.dataset
        for i in inputs
        if i.dataset in had and i.split_type not in (None, "predefined") and i.dataset not in drop
    )
    if changed:
        raise ChipsTableError(
            f"{', '.join(changed)}: the previous table has split_predefined, but the collection "
            f"now says another split type, so it would be lost (--drop it if that is intended)"
        )
    return [
        replace(i, split_type="predefined") if i.dataset in had and i.split_type is None else i
        for i in inputs
    ]


def build_chips_table(
    inputs: list[DatasetInput],
    out: Path | str,
    previous: str | Path,
    drop: Iterable[str] = (),
    workers: int = 8,
    drop_chips: Mapping[str, Collection[str]] | None = None,
    land_cover: Path | str | None = None,
) -> int:
    """Write the table to ``out``, carrying frozen splits from ``previous``; the number of rows.

    ``previous`` (a path or URL) is the published table, which must have
    ``split_admin2_v1``. ``drop`` names datasets whose frozen splits may be lost: left
    out entirely, or chips a rebuild no longer has. ``drop_chips`` (``{dataset: ids}``,
    see :func:`read_drop_chips`) allows exactly those chips of a dataset to go with their
    frozen splits, so a partial update that drops a few chips cannot lose any other.
    ``land_cover`` is a file from :func:`land_cover_table.land_cover_table`; its rows
    win over the land-cover columns carried from ``previous``.
    """
    inputs = _keep_predefined(inputs, str(previous), frozenset(drop))
    _install_extensions([p for i in inputs for p in (i.chips, i.items) if p] + [str(previous)])
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        parts = [Path(tmp) / f"{item.dataset}.parquet" for item in inputs]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(_read_dataset, inputs, parts))
        con = _connect(str(previous))
        try:
            _assemble(con, parts, inputs, str(previous), set(drop), drop_chips or {}, land_cover)
            return _write(con, Path(tmp) / "joined.parquet", out)
        finally:
            con.close()
