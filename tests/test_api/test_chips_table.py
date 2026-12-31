"""Tests for the root chips table, from local stand-in datasets.

Two published datasets (one seeded block3x3, one predefined) that share a chip id, and a
local rebuild of the first with one extra chip and reshuffled splits.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import duckdb
import pandas as pd
import pytest

from ftw_dataset_tools.api import chips_table
from ftw_dataset_tools.api.chips_table import (
    NODATA_COLUMNS,
    QUARTERS,
    ChipsTableError,
    build_chips_table,
    read_drop_chips,
    resolve_inputs,
)

if TYPE_CHECKING:
    from pathlib import Path

SHARED = "ftw-33TUN0000"
AA = [(SHARED, "train"), ("ftw-33TUN0002", "test"), ("ftw-33TUN0602", "val")]
BB = [(SHARED, "test"), ("ftw-33TUN2020", "val")]
STAGED_ROWS = [
    (SHARED, "val"),
    ("ftw-33TUN0002", "train"),
    ("ftw-33TUN0602", "val"),
    ("ftw-33TUN4040", "train"),
]
PRESENCE_ONLY = {"bb_2022"}


def write_chips(path: Path, chips: list[tuple[str, str]], admin: bool = True) -> None:
    """chips: (id, split); each chip a small square so the file has real geometry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    rows = ", ".join(f"('{i}', '{s}', {n})" for n, (i, s) in enumerate(chips))
    admin_cols = "'AUT' AS admin0_iso3, 'Austria' AS admin0_name, " if admin else ""
    con.execute(f"""
        COPY (SELECT id, split, {admin_cols}
                     ST_MakeEnvelope(n, 0, n + 0.01, 0.01) AS geometry,
                     {{'xmin': n, 'ymin': 0, 'xmax': n + 0.01, 'ymax': 0.01}} AS bbox
              FROM (VALUES {rows}) t(id, split, n))
        TO '{path}' (FORMAT parquet)""")
    con.close()


def strip_split(source: Path, out: Path) -> None:
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    con.execute(
        f"COPY (SELECT * EXCLUDE (split) FROM read_parquet('{source}')) TO '{out}' (FORMAT parquet)"
    )
    con.close()


def rewrite_previous(source: Path, out: Path, select: str) -> None:
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    con.execute(f"COPY (SELECT {select} FROM read_parquet('{source}')) TO '{out}' (FORMAT parquet)")
    con.close()


def table(path: Path) -> dict[tuple[str, str], tuple]:
    con = duckdb.connect()
    rows = con.execute(
        "SELECT dataset, id, split_legacy, split_predefined, split_hash_v1, block "
        f"FROM read_parquet('{path}')"
    ).fetchall()
    con.close()
    return {(r[0], r[1]): r[2:] for r in rows}


def write_previous(path: Path, published: list[tuple[str, str, list, bool]]) -> None:
    """A stand-in for the published table: published is (dataset, split_type, chips, admin)."""
    rows = pd.DataFrame(
        [
            {
                "dataset": d,
                "id": i,
                "split_legacy": s,
                "split_predefined": s if split_type == "predefined" else None,
                "country": "AUT" if admin else None,
                "presence_only": d in PRESENCE_ONLY,
            }
            for d, split_type, chips, admin in published
            for i, s in chips
        ]
    )
    ids = sorted(set(rows["id"]))
    blocks, hashes = chips_table.hash_splits(ids, 2.0)
    rows = rows.merge(pd.DataFrame({"id": ids, "block": blocks, "split_hash_v1": hashes}), on="id")
    locations = (
        rows.groupby("id")
        .agg(
            country=("country", lambda s: s.dropna().min() if s.notna().any() else None),
            block=("block", "first"),
            presence_only=("presence_only", "any"),
        )
        .reset_index()
    )
    locations["admin1"] = locations["admin2"] = None
    admin2 = chips_table.admin2_splits(locations).rename(
        columns={"unit": "unit_admin2_v1", "split": "split_admin2_v1"}
    )
    rows = rows.merge(admin2, on="id").drop(columns=["country", "presence_only"])
    con = duckdb.connect()
    con.register("rows_df", rows)
    con.execute(f"COPY (SELECT * FROM rows_df) TO '{path}' (FORMAT parquet)")
    con.close()


class World:
    """A catalog tree, the bucket it publishes to, and local builds next to it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.catalog = root / "catalog"
        self.base = root / "bucket"
        self.staging = root / "staging"

    def write_catalog(self, datasets: dict[str, tuple[str, str | None]]) -> None:
        """datasets: {id: (group, split_type)}; the linked catalog tree."""
        groups: dict[str, list[str]] = {}
        for dataset_id, (group, split_type) in datasets.items():
            groups.setdefault(group, []).append(dataset_id)
            self.write_collection(self.catalog / group / dataset_id, dataset_id, split_type)
        for group, ids in groups.items():
            links = [{"rel": "child", "href": f"./{d}/collection.json"} for d in ids]
            (self.catalog / group / "catalog.json").write_text(json.dumps({"links": links}))
        links = [{"rel": "child", "href": f"./{g}/catalog.json"} for g in groups]
        (self.catalog / "catalog.json").write_text(json.dumps({"links": links}))

    @staticmethod
    def write_collection(folder: Path, dataset_id: str, split_type: str | None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        collection = {
            "id": dataset_id,
            "ftw:chip_size_km": 2.0,
            "license": "other",
            "links": [
                {
                    "rel": "license",
                    "href": "https://data.source.coop/olmoearth/"
                    "olmoearth-v1-3-embeddings/LICENSE.txt",
                },
                {"rel": "license", "href": "https://go.planet.com/nicfi-pla-2024"},
            ],
            "ftw:presence_only": dataset_id in PRESENCE_ONLY,
            "assets": {"chips": {"href": f"./{dataset_id}_chips.parquet"}},
        }
        if split_type:
            collection["ftw:split_type"] = split_type
        (folder / "collection.json").write_text(json.dumps(collection))

    def publish_chips(self, group: str, dataset: str, chips: list, admin: bool = True) -> None:
        write_chips(self.base / group / dataset / f"{dataset}_chips.parquet", chips, admin)

    def local(
        self,
        dataset: str,
        chips: list | None,
        split_type: str | None = "block3x3",
        background: bool = False,
        **kw,
    ) -> Path:
        """A directory as ``ftwd run`` writes it: collection.json and the chips file."""
        folder = self.staging / dataset
        folder.mkdir(parents=True, exist_ok=True)
        collection = {
            "id": dataset,
            "ftw:chip_size_km": 2.0,
            "license": "CC-BY-4.0",
            "ftw:presence_only": False,
            "assets": {"chips": {"href": f"./{dataset}_chips.parquet"}},
        }
        if background:
            collection["ftw:background"] = True
        if split_type:
            collection["ftw:split_type"] = split_type
        (folder / "collection.json").write_text(json.dumps(collection))
        if chips is not None:
            write_chips(folder / f"{dataset}_chips.parquet", chips, **kw)
        return folder

    def inputs(self, local: tuple[str, ...] = (), groups: dict | None = None) -> list:
        return resolve_inputs(
            self.catalog / "catalog.json",
            str(self.base),
            [self.staging / d for d in local],
            groups,
        )

    def build(
        self, previous: Path, local: tuple[str, ...] = (), drop=(), name="x", drop_chips=None
    ) -> Path:
        out = self.root / f"{name}.parquet"
        build_chips_table(
            self.inputs(local), out, previous, drop=drop, workers=2, drop_chips=drop_chips
        )
        return out


@pytest.fixture
def world(tmp_path: Path) -> World:
    """Published aa_2021 (block3x3) and bb_2022 (predefined, presence-only), and the
    table frozen from them (``boot.parquet``)."""
    w = World(tmp_path)
    w.write_catalog({"aa_2021": ("zz", "block3x3"), "bb_2022": ("bb", "predefined")})
    w.publish_chips("zz", "aa_2021", AA)
    w.publish_chips("bb", "bb_2022", BB, admin=False)
    write_previous(
        tmp_path / "boot.parquet",
        [("aa_2021", "block3x3", AA, True), ("bb_2022", "predefined", BB, False)],
    )
    return w


@pytest.fixture
def later(world: World) -> Path:
    """A build with a local rebuild of aa_2021 (one new chip, reshuffled splits) over
    published files that now say something else."""
    world.local("aa_2021", STAGED_ROWS)
    world.publish_chips("bb", "bb_2022", [(SHARED, "train"), ("ftw-33TUN2020", "train")], False)
    return world.build(world.root / "boot.parquet", local=("aa_2021",), name="later")


# --------------------------------------------------------------------------- #
# A build
# --------------------------------------------------------------------------- #


def test_build_carries_frozen_splits(later: Path) -> None:
    t = table(later)
    assert len(t) == 6, "one row per dataset chip, with the new chip"
    # split_legacy comes from the previous table, not the reshuffled files
    assert t[("aa_2021", SHARED)][0] == "train"
    assert t[("aa_2021", "ftw-33TUN0002")][0] == "test"
    assert t[("bb_2022", SHARED)][0] == "test"
    assert t[("aa_2021", "ftw-33TUN4040")][0] is None, "a chip added later has null legacy"
    assert all(v[1] is None for k, v in t.items() if k[0] == "aa_2021"), (
        "split_predefined is null for a block3x3 dataset"
    )
    assert t[("bb_2022", "ftw-33TUN2020")][1] == "val", (
        "split_predefined of a published dataset is carried over"
    )
    assert t[("aa_2021", SHARED)][2] == t[("bb_2022", SHARED)][2], (
        "a shared location has one split_hash_v1 in every dataset"
    )
    assert all(v[2] in chips_table.SPLITS and v[3] for v in t.values())


def test_build_returns_the_row_count(world: World) -> None:
    world.local("aa_2021", STAGED_ROWS)
    rows = build_chips_table(
        world.inputs(("aa_2021",)), world.root / "n.parquet", world.root / "boot.parquet"
    )
    assert rows == 6


def test_build_columns_order_and_geoparquet(later: Path) -> None:
    con = duckdb.connect()
    columns = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{later}'").fetchall()]
    order = con.execute(f"SELECT \"group\", dataset, id FROM read_parquet('{later}')").fetchall()
    meta = con.execute(f"SELECT decode(key) FROM parquet_kv_metadata('{later}')").fetchall()
    con.close()
    assert columns == [
        "dataset",
        "group",
        "id",
        "block",
        "admin0_iso3",
        "admin0_name",
        "admin1_name",
        "admin2_name",
        "license",
        "license_url",
        "license_category",
        "presence_only",
        "background",
        "split_legacy",
        "split_predefined",
        "split_hash_v1",
        "unit_admin2_v1",
        "split_admin2_v1",
        "label_extent_pct",
        *chips_table._LAND_COVER,
        *NODATA_COLUMNS,
        "geometry",
        "bbox",
    ]
    assert order == sorted(order) and order[0][1] == "bb_2022", (
        "rows are sorted by group (bb before zz), then dataset and id"
    )
    assert ("geo",) in meta, "the table is GeoParquet"


def test_build_marks_background_collections(world: World) -> None:
    # A background collection not published yet, in its own group: one cell in the 3x3
    # block of AA's chips (ftw-33TUN0000) and one far from any field chip.
    background = [("ftw-33TUN0200", "train"), ("ftw-33TUN8080", "train")]
    world.local("aa_2021_background", background, split_type=None, background=True)
    out = world.root / "bg.parquet"
    build_chips_table(
        world.inputs(("aa_2021_background",), {"aa_2021_background": "background"}),
        out,
        world.root / "boot.parquet",
        workers=2,
    )
    con = duckdb.connect()
    rows = {
        (r[0], r[1]): r[2:]
        for r in con.execute(
            f"""SELECT dataset, id, "group", background, block, split_hash_v1, split_admin2_v1
                FROM read_parquet('{out}')"""
        ).fetchall()
    }
    con.close()
    bg = rows[("aa_2021_background", "ftw-33TUN0200")]
    field = rows[("aa_2021", SHARED)]
    assert bg[:2] == ("background", True)
    assert rows[("aa_2021_background", "ftw-33TUN8080")][1] is True
    assert not any(v[1] for k, v in rows.items() if k[0] != "aa_2021_background"), (
        "a field collection's rows are not background"
    )
    # A background chip in a field chip's block and admin unit shares its splits.
    assert bg[2] == field[2]
    assert bg[3:] == field[3:]


def test_build_license_presence_only_and_admin2(later: Path) -> None:
    con = duckdb.connect()
    extra = {
        r[0]: r[1:]
        for r in con.execute(f"""
        SELECT dataset || ' ' || id, license, license_url, license_category, presence_only,
               unit_admin2_v1, split_admin2_v1 FROM read_parquet('{later}')""").fetchall()
    }
    con.close()
    # license, its own link (not the embeddings'), its category and presence_only
    assert extra[f"bb_2022 {SHARED}"][:4] == (
        "other",
        "https://go.planet.com/nicfi-pla-2024",
        "non-commercial",
        True,
    )
    assert extra[f"aa_2021 {SHARED}"][:4] == (
        "CC-BY-4.0",
        "https://spdx.org/licenses/CC-BY-4.0.html",
        "attribution",
        False,
    ), "a local dataset's license comes from its own collection"
    # a location in a presence-only dataset is train in every dataset
    assert extra[f"aa_2021 {SHARED}"][4:] == extra[f"bb_2022 {SHARED}"][4:]
    assert extra[f"aa_2021 {SHARED}"][5] == "train"
    assert all(v[5] in chips_table.SPLITS and v[4] for v in extra.values())


def test_restaged_predefined_takes_new_splits(world: World, later: Path) -> None:
    world.local("bb_2022", [(SHARED, "val"), ("ftw-33TUN2020", "test")], "predefined", admin=False)
    t = table(world.build(later, local=("aa_2021", "bb_2022")))
    assert t[("bb_2022", "ftw-33TUN2020")][1] == "test"
    assert t[("bb_2022", SHARED)][1] == "val"
    assert t[("bb_2022", SHARED)][0] == "test", "its legacy split stays frozen"


def test_a_local_rebuild_keeps_the_published_train_and_val(world: World, later: Path) -> None:
    """Val is a sample of the source's train chips, so a rebuild's new draw must not move one."""
    world.local(
        "bb_2022",
        [(SHARED, "train"), ("ftw-33TUN2020", "train"), ("ftw-33TUN4040", "val")],
        "predefined",
        admin=False,
    )
    t = table(world.build(later, local=("bb_2022",)))
    assert t[("bb_2022", "ftw-33TUN2020")][1] == "val", "published as val"
    assert t[("bb_2022", "ftw-33TUN4040")][1] == "val", "a new chip takes its file's split"
    assert t[("bb_2022", SHARED)][1] == "train", "test follows the source, not the old table"
    t = table(world.build(later, local=("bb_2022",), drop={"bb_2022"}))
    assert t[("bb_2022", "ftw-33TUN2020")][1] == "train", "--drop takes the file's split"


def test_label_extent_share_of_each_chip(world: World, later: Path) -> None:
    folder = world.local("aa_2021", STAGED_ROWS)
    chips = folder / "aa_2021_chips.parquet"
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial")
    con.execute(
        f"CREATE TABLE c AS SELECT *, CASE id WHEN '{SHARED}' THEN 41.5 ELSE 100 END "
        f"AS label_extent_pct FROM read_parquet('{chips}')"
    )
    con.execute(f"COPY c TO '{chips}' (FORMAT parquet)")
    out = world.build(later, local=("aa_2021",))
    got = {
        (d, i): v
        for d, i, v in con.execute(
            f"SELECT dataset, id, label_extent_pct FROM read_parquet('{out}')"
        ).fetchall()
    }
    assert got[("aa_2021", SHARED)] == 41.5
    assert got[("aa_2021", "ftw-33TUN0002")] == 100
    without = con.execute(
        f"SELECT DISTINCT dataset, label_extent_pct FROM read_parquet('{later}') ORDER BY ALL"
    ).fetchall()
    con.close()
    assert ("aa_2021", 100.0) in without, "no label extent: the labels are taken as complete"


@pytest.mark.parametrize(("presence_only", "expected"), [(True, "NULL"), (False, "100")])
def test_label_extent_of_a_dataset_without_one(presence_only: bool, expected: str) -> None:
    item = chips_table.DatasetInput(
        "aa_2021", "zz", "c.parquet", None, 2.0, presence_only=presence_only
    )
    assert chips_table._label_extent_select(item, {"id"}).startswith(expected)


def test_a_label_extent_without_its_column_is_refused() -> None:
    item = chips_table.DatasetInput("aa_2021", "zz", "c.parquet", None, 2.0, label_extent=True)
    with pytest.raises(ChipsTableError, match="has no label_extent_pct"):
        chips_table._label_extent_select(item, {"id"})


def test_published_predefined_without_split_type_keeps_its_split(world: World, later: Path) -> None:
    """A predefined dataset republished with the splits stage off has no ftw:split_type;
    its split_predefined is still carried from the previous table."""
    world.write_catalog({"aa_2021": ("zz", "block3x3"), "bb_2022": ("bb", None)})
    t = table(world.build(later, local=("aa_2021",)))
    assert t[("bb_2022", "ftw-33TUN2020")][1] == "val"


def test_predefined_switched_to_another_split_type_is_refused(world: World, later: Path) -> None:
    """A dataset with split_predefined whose collection now names another split type
    would lose that column; it is refused unless --drop names it."""
    world.write_catalog({"aa_2021": ("zz", "block3x3"), "bb_2022": ("bb", "block3x3-hash")})
    with pytest.raises(ChipsTableError, match="bb_2022: the previous table has split_predefined"):
        world.build(later, local=("aa_2021",))
    t = table(world.build(later, local=("aa_2021",), drop={"bb_2022"}))
    assert t[("bb_2022", "ftw-33TUN2020")][1] is None


def test_local_predefined_without_split_type_needs_a_split(world: World, later: Path) -> None:
    world.local("bb_2022", None, None)
    strip_split(
        world.base / "bb/bb_2022/bb_2022_chips.parquet",
        world.staging / "bb_2022" / "bb_2022_chips.parquet",
    )
    with pytest.raises(ChipsTableError, match="bb_2022: the collection uses predefined"):
        world.build(later, local=("aa_2021", "bb_2022"))


def test_drop_leaves_a_dataset_out(world: World) -> None:
    world.write_catalog({"aa_2021": ("zz", "block3x3")})
    out = world.build(world.root / "boot.parquet", drop={"bb_2022"})
    assert {k[0] for k in table(out)} == {"aa_2021"}


def test_gone_chip_without_frozen_split_is_a_note(
    world: World, later: Path, caplog: pytest.LogCaptureFixture
) -> None:
    world.local("aa_2021", STAGED_ROWS[:3])
    with caplog.at_level(logging.INFO):
        world.build(later, local=("aa_2021",), drop={"bb_2022"})
    assert "aa_2021: 1 chips of the previous table are gone" in caplog.text


def test_drop_allows_losing_frozen_chips(world: World, later: Path) -> None:
    world.local("aa_2021", STAGED_ROWS[1:])
    out = world.build(later, local=("aa_2021",), drop={"bb_2022", "aa_2021"})
    assert (("aa_2021", SHARED)) not in table(out)


def test_drop_chips_allows_losing_exactly_the_listed_chips(world: World, later: Path) -> None:
    """A partial update drops a few chips: those go, every other one keeps its splits."""
    world.local("aa_2021", STAGED_ROWS[1:])
    out = world.build(later, local=("aa_2021",), drop={"bb_2022"}, drop_chips={"aa_2021": {SHARED}})
    t = table(out)
    assert ("aa_2021", SHARED) not in t
    assert t[("aa_2021", "ftw-33TUN0002")][0] == "test", "the other chips keep split_legacy"


def test_drop_chips_refuses_an_unlisted_gone_chip(world: World, later: Path) -> None:
    world.local("aa_2021", STAGED_ROWS[2:])
    with pytest.raises(ChipsTableError, match=r"aa_2021: 2 chips .* 1 of them unlisted"):
        world.build(later, local=("aa_2021",), drop={"bb_2022"}, drop_chips={"aa_2021": {SHARED}})


def test_read_drop_chips(tmp_path: Path) -> None:
    path = tmp_path / "dropped.csv"
    path.write_text(
        "\ufeffdataset,id\nse_2017,ftw-33VUE0102\nse_2017, ftw-33VUE0104\nfi_2020,x\n",
        encoding="utf-8",
    )
    assert read_drop_chips(path) == {
        "se_2017": frozenset({"ftw-33VUE0102", "ftw-33VUE0104"}),
        "fi_2020": frozenset({"x"}),
    }


def test_read_drop_chips_needs_both_columns(tmp_path: Path) -> None:
    path = tmp_path / "dropped.csv"
    path.write_text("id\nftw-33VUE0102\n")
    with pytest.raises(ChipsTableError, match="needs dataset and id columns"):
        read_drop_chips(path)


# --------------------------------------------------------------------------- #
# Renamed chips
# --------------------------------------------------------------------------- #

OLD_ID, NEW_ID = "ftw-33CWM6472", "ftw-33WWM6472"


def full_table(path: Path) -> dict[tuple[str, str], dict]:
    con = duckdb.connect()
    out = con.execute(
        "SELECT dataset, id, block, split_legacy, split_predefined, split_hash_v1, "
        "unit_admin2_v1, split_admin2_v1 "
        f"FROM read_parquet('{path}')"
    ).df()
    con.close()
    return {(r["dataset"], r["id"]): r for r in out.to_dict("records")}


@pytest.fixture
def renamed(world: World) -> World:
    """aa_2021 published with a band C id, so frozen in the table under it."""
    chips = [*AA, (OLD_ID, "test")]
    world.publish_chips("zz", "aa_2021", chips)
    write_previous(
        world.root / "boot.parquet",
        [("aa_2021", "block3x3", chips, True), ("bb_2022", "predefined", BB, False)],
    )
    return world


def test_renamed_chip_keeps_its_published_splits(renamed: World) -> None:
    boot = full_table(renamed.root / "boot.parquet")[("aa_2021", OLD_ID)]
    renamed.local("aa_2021", [*AA, (NEW_ID, "train")])
    out = full_table(renamed.build(renamed.root / "boot.parquet", local=("aa_2021",)))
    assert ("aa_2021", OLD_ID) not in out
    row = out[("aa_2021", NEW_ID)]
    assert row["block"] == "33WWM_10_12", "the block follows the new id"
    assert boot["block"] == "33CWM_10_12"
    columns = ("split_legacy", "split_predefined", "split_hash_v1", "unit_admin2_v1")
    for column in (*columns, "split_admin2_v1"):
        assert row[column] == boot[column], column
    before = full_table(renamed.root / "boot.parquet")
    for key, other in out.items():
        if key[1] != NEW_ID:
            assert other == before[key], key


def test_renamed_chip_is_stable_in_later_builds(renamed: World) -> None:
    renamed.local("aa_2021", [*AA, (NEW_ID, "train")])
    first = renamed.build(renamed.root / "boot.parquet", local=("aa_2021",), name="first")
    second = renamed.build(first, local=("aa_2021",), name="second")
    assert full_table(second) == full_table(first)


def test_renamed_block_hashes_like_its_published_block() -> None:
    # 6474 is no renamed chip, but it shares 6472's block, so the block stays whole
    for new, old in [(NEW_ID, OLD_ID), ("ftw-33WWM6474", "ftw-33CWM6474")]:
        (new_block,), (new_split,) = chips_table.hash_splits([new], 2.0)
        (old_block,), (old_split,) = chips_table.hash_splits([old], 2.0)
        assert (new_block, old_block) == ("33WWM_10_12", "33CWM_10_12")
        assert new_split == old_split, new
    assert chips_table.renamed_blocks(2.0)["33WXN_4_5"] == "33CXN_4_5"


def test_every_renamed_chip_keeps_its_square_and_digits() -> None:
    assert len(chips_table.RENAMED_CHIPS) == 18
    for new, old in chips_table.RENAMED_CHIPS.items():
        assert (new[:6], old[:6], new[7:]) == ("ftw-33", "ftw-33", old[7:])
        assert (new[6], old[6]) == ("W", "C")


def test_a_dataset_still_under_the_old_id_is_refused(renamed: World) -> None:
    # A build that reads the band C id (published files not yet renamed) loses the frozen
    # splits now keyed by the new id.
    renamed.local("aa_2021", [*AA, (OLD_ID, "train")])
    with pytest.raises(ChipsTableError, match=f"{OLD_ID} was renamed to {NEW_ID}"):
        renamed.build(renamed.root / "boot.parquet", local=("aa_2021",))


def test_refuses_previous_without_a_frozen_column(world: World) -> None:
    thin = world.root / "thin.parquet"
    rewrite_previous(world.root / "boot.parquet", thin, "* EXCLUDE (split_hash_v1)")
    with pytest.raises(ChipsTableError, match="has no split_hash_v1"):
        world.build(thin)


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


def test_refuses_unreadable_previous(world: World) -> None:
    with pytest.raises(ChipsTableError, match="can't read the previous table"):
        world.build(world.root / "nope.parquet")


def test_refuses_previous_without_admin2(world: World) -> None:
    old = world.root / "old.parquet"
    rewrite_previous(
        world.root / "boot.parquet", old, "* EXCLUDE (unit_admin2_v1, split_admin2_v1)"
    )
    world.local("aa_2021", STAGED_ROWS)
    with pytest.raises(ChipsTableError, match="has no unit_admin2_v1, split_admin2_v1"):
        world.build(old, local=("aa_2021",))


def test_refuses_local_without_chips_file(world: World) -> None:
    world.local("bb_2022", None, "predefined")
    with pytest.raises(ChipsTableError, match="does not exist"):
        world.inputs(("bb_2022",))


def test_refuses_local_without_collection(world: World) -> None:
    folder = world.local("aa_2021", STAGED_ROWS)
    (folder / "collection.json").unlink()
    with pytest.raises(ChipsTableError, match="needs its license"):
        world.inputs(("aa_2021",))


def test_refuses_leaving_out_a_dataset(world: World) -> None:
    world.write_catalog({"aa_2021": ("zz", "block3x3")})
    with pytest.raises(ChipsTableError, match="leaves out"):
        world.build(world.root / "boot.parquet")


def test_refuses_losing_a_frozen_chip(world: World, later: Path) -> None:
    world.local("aa_2021", STAGED_ROWS[1:])
    with pytest.raises(
        ChipsTableError,
        match="1 chips of the previous table are gone, 1 of them unlisted with their frozen splits",
    ):
        world.build(later, local=("aa_2021",), drop={"bb_2022"})


@pytest.mark.parametrize(
    "select",
    [
        "* REPLACE (CASE WHEN split_hash_v1 = 'train' THEN 'test' ELSE 'train' END "
        "AS split_hash_v1)",
        "* REPLACE (block || '_x' AS block)",
    ],
    ids=["hash", "block"],
)
def test_refuses_a_moved_chip(world: World, later: Path, select: str) -> None:
    moved = world.root / "moved.parquet"
    rewrite_previous(later, moved, select)
    with pytest.raises(ChipsTableError, match="would change its block or split_hash_v1"):
        world.build(moved, local=("aa_2021",), drop={"bb_2022"})


def test_refuses_local_predefined_without_split(world: World, later: Path) -> None:
    world.write_catalog({"aa_2021": ("zz", "predefined"), "bb_2022": ("bb", "predefined")})
    folder = world.local("aa_2021", None, "predefined")
    strip_split(world.base / "zz/aa_2021/aa_2021_chips.parquet", folder / "aa_2021_chips.parquet")
    with pytest.raises(ChipsTableError, match="has no split column"):
        world.build(later, local=("aa_2021",))


def test_refuses_new_published_predefined_without_split(world: World, later: Path) -> None:
    world.write_catalog(
        {
            "aa_2021": ("zz", "block3x3"),
            "bb_2022": ("bb", "predefined"),
            "cc_2023": ("cc", "predefined"),
        }
    )
    (world.base / "cc/cc_2023").mkdir(parents=True)
    strip_split(
        world.base / "zz/aa_2021/aa_2021_chips.parquet",
        world.base / "cc/cc_2023/cc_2023_chips.parquet",
    )
    with pytest.raises(ChipsTableError, match="cc_2023: the collection uses predefined splits"):
        world.build(later, local=("aa_2021",))


def test_refuses_a_dataset_published_twice(world: World) -> None:
    World.write_collection(world.catalog / "bb" / "aa_2021", "aa_2021", "block3x3")
    links = [
        {"rel": "child", "href": "./bb_2022/collection.json"},
        {"rel": "child", "href": "./aa_2021/collection.json"},
    ]
    (world.catalog / "bb" / "catalog.json").write_text(json.dumps({"links": links}))
    with pytest.raises(ChipsTableError, match="published twice"):
        world.inputs()


def test_refuses_a_duplicate_chip(world: World, later: Path) -> None:
    world.local("aa_2021", [(SHARED, "train"), (SHARED, "val")])
    with pytest.raises(ChipsTableError, match="more than once"):
        world.build(later, local=("aa_2021",), drop={"aa_2021"})


def test_refuses_a_bad_split_value(world: World, later: Path) -> None:
    world.local("aa_2021", [(SHARED, "training")], "predefined")
    with pytest.raises(ChipsTableError, match="has the value"):
        world.build(later, local=("aa_2021",), drop={"aa_2021"})


def test_refuses_an_unreadable_chips_file(world: World, later: Path) -> None:
    (world.base / "bb/bb_2022/bb_2022_chips.parquet").write_text("not parquet")
    with pytest.raises(ChipsTableError, match="bb_2022"):
        world.build(later, local=("aa_2021",))


# --------------------------------------------------------------------------- #
# Input resolution
# --------------------------------------------------------------------------- #


def test_inputs_from_the_catalog(world: World) -> None:
    inputs = {i.dataset: i for i in world.inputs()}
    assert set(inputs) == {"aa_2021", "bb_2022"}
    aa = inputs["aa_2021"]
    assert aa.group == "zz" and aa.split_type == "block3x3" and not aa.local
    assert aa.chips == f"{world.base}/zz/aa_2021/aa_2021_chips.parquet"
    assert inputs["bb_2022"].presence_only and inputs["bb_2022"].split_type == "predefined"


def test_relative_chips_resolve_against_the_data_base_url(world: World) -> None:
    inputs = resolve_inputs(
        world.catalog / "catalog.json", "https://data.example.org/bench/", (), None
    )
    assert inputs[0].chips == "https://data.example.org/bench/zz/aa_2021/aa_2021_chips.parquet"


def test_relative_catalog_path(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(world.catalog)
    inputs = resolve_inputs("catalog.json")
    assert inputs[0].chips == f"{world.catalog.resolve()}/zz/aa_2021/aa_2021_chips.parquet"


def test_invalid_catalog_json(world: World) -> None:
    (world.catalog / "zz" / "catalog.json").write_text("{not json")
    with pytest.raises(ChipsTableError, match="is not valid JSON"):
        world.inputs()


def test_data_base_url_defaults_to_the_catalog_folder(world: World) -> None:
    inputs = resolve_inputs(world.catalog / "catalog.json")
    assert inputs[0].chips == f"{world.catalog.resolve()}/zz/aa_2021/aa_2021_chips.parquet"


def test_absolute_chips_href_is_kept(world: World) -> None:
    path = world.catalog / "zz/aa_2021/collection.json"
    collection = json.loads(path.read_text())
    collection["assets"]["chips"]["href"] = "s3://bucket/aa.parquet"
    path.write_text(json.dumps(collection))
    assert world.inputs()[0].chips == "s3://bucket/aa.parquet"


def test_local_overrides_the_published_dataset(world: World) -> None:
    folder = world.local("aa_2021", STAGED_ROWS)
    aa = next(i for i in world.inputs(("aa_2021",)) if i.dataset == "aa_2021")
    assert aa.local and aa.group == "zz"
    assert aa.chips == str(folder / "aa_2021_chips.parquet")


def test_new_local_dataset_needs_a_group(world: World) -> None:
    world.local("dd_2024", [("ftw-33TUN8080", "train")])
    with pytest.raises(ChipsTableError, match="--group dd_2024=<group>"):
        world.inputs(("dd_2024",))


def test_new_local_dataset_with_a_group(world: World, later: Path) -> None:
    world.local("dd_2024", [("ftw-33TUN8080", "train")])
    inputs = world.inputs(("aa_2021", "dd_2024"), {"dd_2024": "dd"})
    assert next(i for i in inputs if i.dataset == "dd_2024").group == "dd"
    out = world.root / "dd.parquet"
    build_chips_table(inputs, out, later, workers=2)
    t = table(out)
    assert t[("dd_2024", "ftw-33TUN8080")][0] is None, "a new dataset has no legacy split"


def test_group_must_match_the_catalog(world: World) -> None:
    world.local("aa_2021", STAGED_ROWS)
    with pytest.raises(ChipsTableError, match="the catalog has it in zz"):
        world.inputs(("aa_2021",), {"aa_2021": "other"})


def test_group_for_a_dataset_that_is_not_local(world: World) -> None:
    with pytest.raises(ChipsTableError, match="no --local dataset has"):
        world.inputs((), {"ee_2020": "ee"})


def test_published_datasets_walks_groups(world: World) -> None:
    assert chips_table.published_datasets(str(world.catalog / "catalog.json")) == [
        "bb/bb_2022",
        "zz/aa_2021",
    ]


def test_published_datasets_skips_a_collection_the_root_links(world: World) -> None:
    # the all-chips collection, linked from the root, whose chips asset is this table
    folder = world.catalog / "chips"
    folder.mkdir()
    chips = {"id": "chips", "assets": {"chips": {"href": "./chips.parquet"}}}
    (folder / "collection.json").write_text(json.dumps(chips))
    root = world.catalog / "catalog.json"
    doc = json.loads(root.read_text())
    doc["links"].insert(0, {"rel": "child", "href": "./chips/collection.json"})
    root.write_text(json.dumps(doc))

    assert chips_table.published_datasets(str(root)) == ["bb/bb_2022", "zz/aa_2021"]
    assert [i.dataset for i in world.inputs()] == ["aa_2021", "bb_2022"]


def test_a_catalog_without_datasets_is_an_error(world: World) -> None:
    with pytest.raises(ChipsTableError, match="doesn't link any datasets"):
        resolve_inputs(world.catalog / "zz" / "catalog.json")


# --------------------------------------------------------------------------- #
# License categories
# --------------------------------------------------------------------------- #


def test_license_categories() -> None:
    cat = chips_table.license_category
    assert cat("CC-BY-4.0", None) == "attribution"
    assert cat("CC0-1.0", None) == "public-domain"
    assert cat("CC-BY-SA-4.0", None) == "share-alike"
    assert cat("other", "https://go.planet.com/nicfi-pla-2024") == "non-commercial"
    nma = (
        "https://www.geoportal.lt/metadata-catalog/catalog/search/resource/details.page"
        "?uuid=%7B7AF3F5B2-DC58-4EC5-916C-813E994B2DCF%7D"
    )
    assert cat("other", nma) == "non-commercial"
    assert cat("other", "https://rkg.gov.si/vstop/") == "attribution"
    catalonia = (
        "https://administraciodigital.gencat.cat/ca/dades/dades-obertes/informacio-practica/"
        "llicencies/"
    )
    assert cat("other", catalonia) == "attribution"
    no_conditions = (
        "http://inspire.ec.europa.eu/metadata-codelist/ConditionsApplyingToAccessAndUse/"
        "noConditionsApply"
    )
    assert cat("other", no_conditions) == "public-domain"
    assert cat("other", "https://example.com/terms") == "unknown"
    assert cat(None, None) == "unknown"
    assert cat("MIT-ish", None) == "unknown"
    assert set(chips_table.LICENSES.values()) <= set(chips_table.LICENSE_CATEGORIES)
    assert set(chips_table.LICENSE_LABELS) <= set(chips_table.LICENSE_CATEGORIES)


def test_every_other_license_has_a_name() -> None:
    urls = {key for key in chips_table.LICENSES if key.startswith("http")}
    assert urls == set(chips_table.LICENSE_NAMES)


def test_license_labels_name_the_terms() -> None:
    label = chips_table.license_label
    assert label("other", "https://go.planet.com/nicfi-pla-2024") == (
        "Non-commercial use only (Planet NICFI Participant License Agreement 2024)"
    )
    assert label("other", "https://www.sg.ch/bauen/geoinformation/datenbezug/agb.html") == (
        "Restricted use (Nutzungsbedingungen für Geodaten des Kantons St.Gallen)"
    )
    assert label("other", "https://etalab.gouv.fr/licence-ouverte-open-licence") == (
        "Open Licence 2.0 (Licence Ouverte 2.0)"
    )
    assert label("CC-BY-4.0", None) == "CC-BY-4.0"
    assert label("CC-BY-4.0", "https://etalab.gouv.fr/licence-ouverte-open-licence") == (
        "CC-BY-4.0"
    )
    assert label("other", "https://example.com/terms") is None
    assert label("proprietary", "https://go.planet.com/nicfi-pla-2024") is None
    assert label(None, None) is None


def test_every_license_title_names_its_terms() -> None:
    for url, name in chips_table.LICENSE_NAMES.items():
        title = chips_table.license_label("other", url)
        assert name in title
        category = chips_table.license_category("other", url)
        if category == "non-commercial":
            assert title.startswith("Non-commercial use only (")
        elif category == "restricted":
            assert title.startswith("Restricted use (")
        else:
            assert title == name


def test_license_links() -> None:
    fields = chips_table.license_fields(
        {
            "license": "CC-BY-4.0",
            "links": [
                {
                    "rel": "license",
                    "href": "https://data.source.coop/olmoearth/olmoearth-v1-3-embeddings/"
                    "LICENSE.txt",
                }
            ],
        }
    )
    assert fields["license_url"] == "https://spdx.org/licenses/CC-BY-4.0.html"
    assert chips_table.license_fields({"license": "other", "links": []})["license_url"] is None


# --------------------------------------------------------------------------- #
# admin2 splits, on stand-in locations
# --------------------------------------------------------------------------- #


def locs(rows: list[tuple]) -> pd.DataFrame:
    """rows: (id, country, admin1, admin2, presence_only); block = id's first 4 chars."""
    return pd.DataFrame(
        [
            {"id": i, "country": c, "admin1": a1, "admin2": a2, "block": i[:4], "presence_only": po}
            for i, c, a1, a2, po in rows
        ]
    )


def splits_of(out: pd.DataFrame) -> dict:
    return dict(zip(out["id"], out["split"], strict=True))


BIG = [(f"a{u:02d}{k:03d}", "AAA", "r", f"u{u}", False) for u in range(20) for k in range(5 + u)]
FEW = [
    ("b1x01", "BBB", "r", "u1", False),
    ("b2x01", "BBB", "r", "u2", False),
    ("b3x01", "BBB", "r", "u2", False),
    ("zzzz1", None, None, None, False),
    ("yyyy1", "CCC", None, None, False),
]


def test_admin2_balanced_by_country() -> None:
    out = chips_table.admin2_splits(locs(BIG))
    assert (out.groupby("unit")["split"].nunique() == 1).all(), "a unit has one split"
    share = out["split"].value_counts(normalize=True)
    assert set(share.index) == set(chips_table.SPLITS)
    assert abs(share["train"] - 0.8) < 0.08
    assert splits_of(chips_table.admin2_splits(locs(BIG[::-1]))) == splits_of(out), (
        "the result does not depend on row order"
    )


def test_admin2_presence_only_unit_is_train() -> None:
    po = [
        *BIG,
        ("p0001", "AAA", "r", "u0", True),
        ("q0001", "AAA", "r", "pq", True),
        ("q0002", "AAA", "r", "pq", False),
    ]
    out = splits_of(chips_table.admin2_splits(locs(po)))
    assert all(out[i] == "train" for i in ("p0001", "q0001", "q0002"))
    assert all(out[r[0]] == "train" for r in BIG if r[3] == "u0")


def test_admin2_block_units() -> None:
    out = chips_table.admin2_splits(locs(FEW)).set_index("id")["unit"]
    assert out["b1x01"] == "BBB|block:b1x0"
    assert out["zzzz1"] == "|block:zzzz"
    assert out["yyyy1"] == "CCC|block:yyyy"
    mixed = [*FEW, ("zzzz2", None, None, None, True)]
    s = splits_of(chips_table.admin2_splits(locs(mixed)))
    assert s["zzzz1"] == s["zzzz2"] == "train", "a block unit with a presence-only chip is train"


def test_admin2_three_units_give_all_splits() -> None:
    lopsided = [
        (f"k{u}{k:04d}", "KKK", "r", f"u{u}", False)
        for u, n in ((0, 300), (1, 5), (2, 3))
        for k in range(n)
    ]
    out = chips_table.admin2_splits(locs(lopsided))
    per = out.groupby("unit")["split"].first().to_dict()
    assert per["KKK|r|u0"] == "train"
    assert {per["KKK|r|u1"], per["KKK|r|u2"]} == {"val", "test"}


def test_admin2_country_keeps_admin2_units() -> None:
    xx = [(f"x{u}{k:03d}", "XXX", "r", f"u{u}", False) for u in range(3) for k in range(10)]
    first = chips_table.admin2_splits(locs(xx))
    per = dict(zip(first["unit"], first["split"], strict=True))
    train_unit = next(u for u, s in per.items() if s == "train").split("|")[2]
    val_unit = next(u for u, s in per.items() if s == "val").split("|")[2]
    grown = [*xx, ("pzzz1", "XXX", "r", train_unit, True), ("nnnn1", "XXX", "r", val_unit, False)]
    out = chips_table.admin2_splits(locs(grown), first).set_index("id")
    assert out.loc["nnnn1", "split"] == "val"
    assert "|block:" not in out.loc["nnnn1", "unit"]


def test_admin2_country_keeps_block_units() -> None:
    yy = [
        ("y1aa1", "YYY", "r", "a", False),
        ("y2bb1", "YYY", "r", "b", False),
        ("y3cc1", "YYY", "r", "b", False),
    ]
    first = chips_table.admin2_splits(locs(yy))
    grown = [*yy, ("y3cc2", "YYY", "r", "c", False), ("y4dd1", "YYY", "r", "d", False)]
    out = chips_table.admin2_splits(locs(grown), first).set_index("id")
    assert out.loc["y3cc2", "unit"] == "YYY|block:y3cc"
    assert out.loc["y3cc2", "split"] == splits_of(first)["y3cc1"]


def test_admin2_new_units_fill_missing_splits() -> None:
    only_train = pd.DataFrame(
        {"id": [r[0] for r in BIG], "unit": [f"AAA|r|{r[3]}" for r in BIG], "split": "train"}
    )
    grown = [
        *BIG,
        *[(f"m{u}{k:03d}", "AAA", "r", f"more{u}", False) for u in range(4) for k in range(3)],
    ]
    out = chips_table.admin2_splits(locs(grown), only_train)
    assert {"val", "test"} <= set(out[out["id"].str.startswith("m")]["split"])


def test_admin2_carried_chips_never_move() -> None:
    first = chips_table.admin2_splits(locs(BIG))
    grown = [
        *BIG,
        ("a00999", "AAA", "r", "u0", False),
        *[(f"n{u}{k:03d}", "AAA", "r", f"new{u}", False) for u in range(6) for k in range(8)],
    ]
    s1, s2 = splits_of(first), splits_of(chips_table.admin2_splits(locs(grown), first))
    assert all(s2[i] == s1[i] for i in s1), "a later build moves no carried chip"
    assert s2["a00999"] == s1["a00000"], "a new chip of a known unit takes that unit's split"
    assert all(s2[i] in chips_table.SPLITS for i in s2)


def test_admin2_carried_unit_survives_a_rename() -> None:
    first = chips_table.admin2_splits(locs(BIG))
    renamed = first.copy()
    renamed.loc[renamed["id"] == "a00000", "unit"] = "AAA|r|old-name"
    out = chips_table.admin2_splits(locs(BIG), renamed).set_index("id")
    assert out.loc["a00000", "unit"] == "AAA|r|old-name"


@pytest.mark.parametrize("split", ["val", "test"])
def test_admin2_presence_only_chip_moves_a_frozen_unit_to_train(split: str) -> None:
    first = chips_table.admin2_splits(locs(BIG))
    unit = first[first["split"] == split]["unit"].iloc[0]
    grown = [*BIG, ("x0001", "AAA", "r", unit.split("|")[2], True)]
    out = chips_table.admin2_splits(locs(grown), first).set_index("id")
    assert set(out[out["unit"] == unit]["split"]) == {"train"}
    before = first.set_index("id")
    others = before[before["unit"] != unit]
    assert (out.loc[others.index, "split"] == others["split"]).all(), "no other unit moves"
    assert (out.loc[before.index, "unit"] == before["unit"]).all()


def test_build_moves_frozen_units_with_presence_only_chips_and_reports_them(
    world: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """aa_2021 is frozen in a test and a val unit; presence-only dd_2022 joins the test one."""
    boot = world.root / "boot.parquet"
    frozen = world.root / "frozen.parquet"
    val = f"id = '{AA[2][0]}'"
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT * REPLACE (if({val}, 'u|v', 'u|t') AS unit_admin2_v1, "
        f"if({val}, 'val', 'test') AS split_admin2_v1) FROM read_parquet('{boot}') "
        f"WHERE dataset = 'aa_2021') TO '{frozen}' (FORMAT parquet)"
    )
    con.close()
    monkeypatch.setitem(globals(), "PRESENCE_ONLY", {"dd_2022"})
    world.write_catalog({"aa_2021": ("zz", "block3x3"), "dd_2022": ("zz", "block3x3")})
    world.publish_chips("zz", "dd_2022", [(SHARED, "train"), ("ftw-33TUN2020", "train")])

    def admin2_of(path: Path) -> dict[tuple[str, str], str]:
        rows = duckdb.sql(f"SELECT dataset, id, split_admin2_v1 FROM read_parquet('{path}')")
        return {(d, i): s for d, i, s in rows.fetchall()}

    with caplog.at_level(logging.INFO):
        out = world.build(frozen, name="moved")
    got = admin2_of(out)
    assert got[("aa_2021", SHARED)] == got[("dd_2022", SHARED)] == "train"
    assert got[("aa_2021", AA[1][0])] == "train", "the unit moves as a whole"
    assert got[("aa_2021", AA[2][0])] == "val", "a unit without a presence-only chip stays"
    before, after = table(frozen), table(out)
    assert all(after[key] == before[key] for key in before), "the other split columns never move"
    messages = [r.getMessage() for r in caplog.records]
    moves = [m for m in messages if "land cover" not in m and "nodata_pct" not in m]
    assert moves == [
        "split_admin2_v1: 1 test units (2 chips) moved to train",
        "  aa_2021 (not presence-only): 2 test chips in 1 units",
        "test unit u|t is now train because of presence-only chips (dd_2022 1); "
        "other datasets lose test chips there (aa_2021 2)",
    ]

    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert admin2_of(world.build(out, name="next")) == got
    assert "train" not in caplog.text, "nothing is left to move in the next build"


def test_build_reports_a_moved_unit_without_carried_chips(
    world: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The val unit's only published chip is gone; a new presence-only chip makes it train."""
    gone, new = AA[2][0], "ftw-33TUN0600"  # in one block, which is the unit without an admin1
    frozen = world.root / "frozen.parquet"
    rewrite_previous(
        world.root / "boot.parquet",
        frozen,
        f"* REPLACE (if(id = '{gone}', 'val', 'train') AS split_admin2_v1)",
    )
    monkeypatch.setitem(globals(), "PRESENCE_ONLY", {"dd_2022"})
    world.write_catalog({"aa_2021": ("zz", "block3x3"), "dd_2022": ("zz", "block3x3")})
    world.publish_chips("zz", "aa_2021", AA[:2])
    world.publish_chips("zz", "dd_2022", [(new, "train")])
    with caplog.at_level(logging.INFO):
        out = world.build(frozen, drop=("bb_2022",), name="moved", drop_chips={"aa_2021": [gone]})
    rows = duckdb.sql(f"SELECT id, unit_admin2_v1, split_admin2_v1 FROM read_parquet('{out}')")
    got = {i: (unit, split) for i, unit, split in rows.fetchall()}
    was = duckdb.sql(f"SELECT unit_admin2_v1 FROM read_parquet('{frozen}') WHERE id = '{gone}'")
    assert gone not in got
    assert got[new] == (was.fetchone()[0], "train")
    moves = [r.getMessage() for r in caplog.records if "split_admin2_v1" in r.getMessage()]
    assert moves == ["split_admin2_v1: 1 val units (0 chips) moved to train"]


def test_build_leaves_no_temp_files(world: World, later: Path) -> None:
    assert later.exists()
    leftovers = [p for p in world.root.iterdir() if p.name.startswith("tmp")]
    assert not leftovers


def test_local_reads_never_load_httpfs(monkeypatch: pytest.MonkeyPatch) -> None:
    # threads reading local files used to race to INSTALL httpfs on a fresh machine
    calls: list[str] = []
    monkeypatch.setattr(chips_table, "configure_source_coop_s3", lambda _con: calls.append("s3"))
    chips_table._connect("/data/aa_2021_chips.parquet").close()
    chips_table._connect("https://data.example.org/aa_2021_chips.parquet").close()
    assert calls == []
    chips_table._connect("s3://bucket/aa_2021_chips.parquet").close()
    assert calls == ["s3"]


def test_extensions_are_installed_once_before_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    run: list[str] = []

    class Con:
        def execute(self, sql: str) -> None:
            run.append(sql)

        def close(self) -> None:
            pass

    monkeypatch.setattr(chips_table.duckdb, "connect", lambda *_a: Con())
    chips_table._install_extensions(["/data/a.parquet"])
    assert run == ["INSTALL spatial"]
    run.clear()
    chips_table._install_extensions(["/data/a.parquet", "https://x.org/b.parquet"])
    assert run == ["INSTALL spatial", "INSTALL httpfs"]


def test_admin2_ocean_chip_named_after_the_nearest_unit_takes_its_split() -> None:
    """A background chip at sea, named by admin_names' nearest fallback, joins that unit."""
    first = chips_table.admin2_splits(locs(BIG))
    unit_split = dict(zip(first["unit"], first["split"], strict=True))
    val_unit = next(u for u, s in unit_split.items() if s == "val")
    country, admin1, admin2 = val_unit.split("|")
    out = chips_table.admin2_splits(
        locs([*BIG, ("s0001", country, admin1, admin2, False), ("s0002", None, None, None, False)]),
        first,
    ).set_index("id")
    assert out.loc["s0001", "unit"] == val_unit
    assert out.loc["s0001", "split"] == "val"
    # Unnamed, it would be a block of no country instead.
    assert out.loc["s0002", "unit"] == "|block:s000"


# --------------------------------------------------------------------------- #
# Land cover columns
# --------------------------------------------------------------------------- #

LC = chips_table._LAND_COVER


def write_land_cover(path: Path, rows: list[tuple[str, int, int | None, float | None]]) -> Path:
    """(id, year, landcover_year, trees share): a sidecar as ftwd chips-land-cover writes it."""
    con = duckdb.connect()
    values = ", ".join(
        f"('{i}', {y}, {ly if ly is not None else 'NULL'}, {t if t is not None else 'NULL'})"
        for i, y, ly, t in rows
    )
    exprs = ", ".join(
        {
            "landcover_year": "ly",
            "landcover_year_exact": "ly = y",
            "landcover_dominant": "CASE WHEN ly IS NULL THEN NULL ELSE 'Trees' END",
            "landcover_trees_pct": "t",
        }.get(c, "CASE WHEN ly IS NULL THEN NULL ELSE 0.0 END")
        + f' AS "{c}"'
        for c in LC
    )
    con.execute(
        f"COPY (SELECT id, y AS year, {exprs} FROM (VALUES {values}) v(id, y, ly, t)) "
        f"TO '{path}' (FORMAT parquet)"
    )
    con.close()
    return path


def land_cover_of(table_path: Path) -> dict[tuple[str, str], tuple]:
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT dataset, id, landcover_year, landcover_year_exact, landcover_trees_pct "
        f"FROM read_parquet('{table_path}')"
    ).fetchall()
    con.close()
    return {(r[0], r[1]): r[2:] for r in rows}


def build_with(world: World, land_cover: Path | None, previous: Path, local=(), groups=None):
    out = world.root / "lc.parquet"
    build_chips_table(world.inputs(local, groups), out, previous, workers=2, land_cover=land_cover)
    return out


def test_land_cover_columns_join_by_id_and_dataset_year(world: World) -> None:
    sidecar = write_land_cover(
        world.root / "lc_in.parquet",
        [
            (SHARED, 2021, 2021, 40.0),
            (SHARED, 2022, 2022, 55.5),
            ("ftw-33TUN0002", 2021, 2021, 1.0),
        ],
    )
    out = build_with(world, sidecar, world.root / "boot.parquet")
    lc = land_cover_of(out)
    assert lc[("aa_2021", SHARED)] == (2021, True, 40.0)
    assert lc[("bb_2022", SHARED)] == (2022, True, 55.5), "the dataset's own year picks the row"
    assert lc[("aa_2021", "ftw-33TUN0602")] == (None, None, None), "no row: null"
    cols = [r[0] for r in duckdb.connect().execute(f"DESCRIBE SELECT * FROM '{out}'").fetchall()]
    assert cols[cols.index("label_extent_pct") + 1 : cols.index("geometry")] == [
        *LC,
        *NODATA_COLUMNS,
    ]


def test_land_cover_is_carried_from_the_previous_table(world: World, tmp_path: Path) -> None:
    sidecar = write_land_cover(tmp_path / "in.parquet", [(SHARED, 2021, 2020, 9.0)])
    first = build_with(world, sidecar, world.root / "boot.parquet")
    again = world.build(first, name="again")
    lc = land_cover_of(again)
    assert lc[("aa_2021", SHARED)] == (2020, False, 9.0), "kept without a sidecar"
    newer = write_land_cover(tmp_path / "new.parquet", [(SHARED, 2021, 2021, 3.0)])
    third = build_with(world, newer, first)
    assert land_cover_of(third)[("aa_2021", SHARED)] == (2021, True, 3.0), "the sidecar wins"


def test_background_dataset_takes_the_year_from_its_name(world: World) -> None:
    world.local(
        "aa_2021_background", [("ftw-33TUN0200", "train")], split_type=None, background=True
    )
    sidecar = write_land_cover(world.root / "in.parquet", [("ftw-33TUN0200", 2021, 2021, 7.0)])
    out = build_with(
        world,
        sidecar,
        world.root / "boot.parquet",
        ("aa_2021_background",),
        {"aa_2021_background": "background"},
    )
    assert land_cover_of(out)[("aa_2021_background", "ftw-33TUN0200")] == (2021, True, 7.0)


def test_land_cover_file_without_columns_is_refused(world: World, tmp_path: Path) -> None:
    thin = tmp_path / "thin.parquet"
    rewrite_previous(
        write_land_cover(tmp_path / "in.parquet", [(SHARED, 2021, 2021, 1.0)]),
        thin,
        "id, year",
    )
    with pytest.raises(ChipsTableError, match="has no landcover_year"):
        build_with(world, thin, world.root / "boot.parquet")


def test_land_cover_file_with_a_duplicate_key_is_refused(world: World, tmp_path: Path) -> None:
    dup = write_land_cover(tmp_path / "d.parquet", [(SHARED, 2021, 2021, 1.0)] * 2)
    with pytest.raises(ChipsTableError, match="more than one row"):
        build_with(world, dup, world.root / "boot.parquet")


def test_unreadable_land_cover_file_is_refused(world: World, tmp_path: Path) -> None:
    bad = tmp_path / "bad.parquet"
    bad.write_text("not parquet")
    with pytest.raises(ChipsTableError, match="can't read the land cover file"):
        build_with(world, bad, world.root / "boot.parquet")


def test_warns_about_chips_without_land_cover(world: World, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        world.build(world.root / "boot.parquet")
    assert "5 of 5 chips have no land cover" in caplog.text


def test_carry_covers_a_chip_new_to_a_dataset_in_a_known_year(world: World, tmp_path: Path) -> None:
    # SHARED has values in aa_2021; a dataset new in 2021 with the same id gets them too,
    # as chips-land-cover --known would skip that (id, year).
    sidecar = write_land_cover(tmp_path / "in.parquet", [(SHARED, 2021, 2021, 5.0)])
    first = build_with(world, sidecar, world.root / "boot.parquet")
    world.write_catalog(
        {"aa_2021": ("zz", "block3x3"), "bb_2022": ("bb", "predefined"), "cc_2021": ("cc", None)}
    )
    world.local("cc_2021", [(SHARED, "train")], split_type=None)
    out = build_with(world, None, first, ("cc_2021",), {"cc_2021": "cc"})
    assert land_cover_of(out)[("cc_2021", SHARED)] == (2021, True, 5.0)


def test_empty_land_cover_row_does_not_wipe_carried_values(world: World, tmp_path: Path) -> None:
    sidecar = write_land_cover(tmp_path / "in.parquet", [(SHARED, 2021, 2021, 5.0)])
    first = build_with(world, sidecar, world.root / "boot.parquet")
    empty = write_land_cover(tmp_path / "empty.parquet", [(SHARED, 2021, None, None)])
    out = build_with(world, empty, first)
    assert land_cover_of(out)[("aa_2021", SHARED)] == (2021, True, 5.0)


def test_previous_null_land_cover_is_filled_by_the_file(world: World, tmp_path: Path) -> None:
    empty = write_land_cover(tmp_path / "empty.parquet", [(SHARED, 2021, None, None)])
    first = build_with(world, empty, world.root / "boot.parquet")
    assert land_cover_of(first)[("aa_2021", SHARED)] == (None, None, None)
    filled = write_land_cover(tmp_path / "filled.parquet", [(SHARED, 2021, 2021, 8.0)])
    out = build_with(world, filled, first)
    assert land_cover_of(out)[("aa_2021", SHARED)] == (2021, True, 8.0)


# --------------------------------------------------------------------------- #
# Missing pixels per quarter
# --------------------------------------------------------------------------- #


def link_items(folder: Path) -> None:
    """Give the collection in ``folder`` an items asset."""
    collection = json.loads((folder / "collection.json").read_text())
    collection["assets"]["items"] = {"href": "./items.parquet"}
    (folder / "collection.json").write_text(json.dumps(collection))


def write_items(path: Path, rows: list[tuple], quarters: tuple[str, ...] = QUARTERS) -> None:
    """rows: (item id, one share per quarter), with the columns ``items.parquet`` has."""
    columns = ["id", *(f"ftw:{q}_nodata_pct" for q in quarters)]
    frame = pd.DataFrame(rows, columns=columns).astype(dict.fromkeys(columns[1:], "float64"))
    con = duckdb.connect()
    con.register("items_df", frame)
    con.execute(f"COPY (SELECT * FROM items_df) TO '{path}' (FORMAT parquet)")
    con.close()


def nodata_of(path: Path) -> dict[tuple[str, str], tuple]:
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT dataset, id, {', '.join(NODATA_COLUMNS)} FROM read_parquet('{path}')"
    ).fetchall()
    con.close()
    return {(r[0], r[1]): r[2:] for r in rows}


def test_nodata_comes_from_the_chips_items(world: World, caplog) -> None:
    link_items(world.catalog / "zz" / "aa_2021")
    write_items(
        world.base / "zz" / "aa_2021" / "items.parquet",
        [
            (f"{SHARED}_2021", 0.0, 12.5, 0.1, 100.0),
            (f"{SHARED}_2021_q1_s2", None, None, None, None),
            ("ftw-33TUN0002_2021", 1.0, 2.0, 3.0, 4.0),
            ("ftw-33TUN9998_2021", 9.0, 9.0, 9.0, 9.0),  # not in the chips file
        ],
    )
    with caplog.at_level(logging.WARNING):
        got = nodata_of(world.build(world.root / "boot.parquet"))
    assert len(got) == 5, "the join adds no rows"
    assert got[("aa_2021", SHARED)] == (0.0, 12.5, 0.1, 100.0)
    assert got[("aa_2021", "ftw-33TUN0002")] == (1.0, 2.0, 3.0, 4.0)
    assert got[("aa_2021", "ftw-33TUN0602")] == (None,) * 4, "a chip without an item"
    assert got[("bb_2022", SHARED)] == (None,) * 4, "the same id in another dataset"
    assert (
        "3 chips lack a value in q1_nodata_pct to q4_nodata_pct (aa_2021 1, bb_2022 2)"
        in caplog.text
    )


def test_nodata_of_a_local_build_is_never_carried(world: World, caplog) -> None:
    link_items(world.catalog / "zz" / "aa_2021")
    published = world.base / "zz" / "aa_2021" / "items.parquet"
    write_items(published, [(f"{SHARED}_2021", 1.0, 1.0, 1.0, 1.0)])
    first = world.build(world.root / "boot.parquet", name="first")
    folder = world.local("aa_2021", STAGED_ROWS)
    link_items(folder)
    write_items(folder / "items.parquet", [(f"{SHARED}_2021", 7.0, 8.0)], ("q1", "q3"))
    with caplog.at_level(logging.WARNING):
        got = nodata_of(world.build(first, local=("aa_2021",), name="second"))
    assert got[("aa_2021", SHARED)] == (7.0, None, 8.0, None)
    assert f"aa_2021 {len(STAGED_ROWS)}" in caplog.text, "a chip with only some quarters counts"


def test_items_without_mosaics_give_nulls(world: World) -> None:
    link_items(world.catalog / "zz" / "aa_2021")
    write_items(world.base / "zz" / "aa_2021" / "items.parquet", [(f"{SHARED}_2021",)], ())
    got = nodata_of(world.build(world.root / "boot.parquet"))
    assert set(got.values()) == {(None,) * 4}


def test_missing_items_file_is_refused(world: World) -> None:
    link_items(world.catalog / "zz" / "aa_2021")
    with pytest.raises(ChipsTableError, match=r"aa_2021: .*items\.parquet"):
        world.build(world.root / "boot.parquet")


def test_missing_local_items_file_is_refused(world: World) -> None:
    link_items(world.local("aa_2021", STAGED_ROWS))
    with pytest.raises(ChipsTableError, match=r"aa_2021: --local, but .*items\.parquet does not"):
        world.build(world.root / "boot.parquet", local=("aa_2021",))


def test_items_of_two_years_are_refused(world: World) -> None:
    link_items(world.catalog / "zz" / "aa_2021")
    rows = [(f"{SHARED}_{year}", 1.0, 1.0, 1.0, 1.0) for year in (2020, 2021)]
    write_items(world.base / "zz" / "aa_2021" / "items.parquet", rows)
    with pytest.raises(ChipsTableError, match=rf"items\.parquet has several items for .*{SHARED}"):
        world.build(world.root / "boot.parquet")
