"""Tests for redrawing a chip's masks from its own outlines (issue 145).

The reference is always ``create_masks``: on the same fields when nothing is dropped, and
on a fields file without the dropped ones otherwise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.affinity import rotate
from shapely.geometry import MultiPolygon, Polygon, box

from ftw_dataset_tools.api import masks
from ftw_dataset_tools.api.boundaries import create_boundaries
from ftw_dataset_tools.api.chip_fields import chip_fields_path, write_chip_fields
from ftw_dataset_tools.api.field_width import find_narrow_fields
from ftw_dataset_tools.api.geo import write_geoparquet
from ftw_dataset_tools.api.mask_redraw import FieldFilter, RedrawError, redraw_masks
from ftw_dataset_tools.api.masks import MaskType
from tests.conftest import utm_cell

if TYPE_CHECKING:
    from pathlib import Path

X0, Y0 = 500_000, 5_540_000
UTM = "EPSG:32632"
CHIP = "chip_2024"
ALL = list(MaskType)


def _rect(x: float, y: float, w: float, h: float) -> Polygon:
    # Off the pixel lattice: a line exactly between two pixels falls to either by rounding.
    x, y = x + 1.3, y + 1.7
    return box(X0 + x, Y0 + y, X0 + x + w, Y0 + y + h)


def _parcels() -> list[Polygon]:
    """A tilted patchwork reaching past the 1 km chip on every side but its south-west."""
    rng = np.random.default_rng(0)
    parcels = []
    for i in range(9):
        for j in range(5):
            parcel = _rect(320 + 90 * i, 330 + 170 * j, 90, 170 - rng.integers(0, 25))
            parcels.append(rotate(parcel, 13, origin=(X0 + 500, Y0 + 500)))
    return parcels


SPLIT = MultiPolygon([_rect(20, 20, 60, 60), _rect(120, 20, 40, 60)])
# (id, crop, geometry), besides the patchwork.
SPECIAL = [
    # The larger field shows less of itself than the one on top of it.
    ("900", "wheat", _rect(-900, 400, 1000, 400)),
    ("901", "maize", _rect(20, 420, 230, 300)),
    # One polygon joined outside the chip, two parts inside.
    ("902", "rye", _rect(300, -200, 200, 260) - _rect(350, -100, 100, 200)),
    # A field with another in its hole, and a strip 3 m wide leaving the chip.
    ("903", "wheat", _rect(20, 120, 200, 200) - _rect(80, 180, 60, 60)),
    ("904", "maize", _rect(80, 180, 60, 60)),
    ("905", "ditch", _rect(230, -50, 3, 350)),
]


def _fields(split: bool = False) -> gpd.GeoDataFrame:
    rows = [(str(k + 1), "wheat", shape) for k, shape in enumerate(_parcels())] + SPECIAL
    if split:
        rows.append(("906", "rye", SPLIT))
    ids, crops, shapes = zip(*rows, strict=True)
    gdf = gpd.GeoDataFrame({"id": ids, "crop:code": crops}, geometry=list(shapes), crs=UTM)
    gdf["metrics:area"] = gdf.area
    return gdf


@dataclass
class _Built:
    root: Path
    chip: Path
    extent: Path | None


def _build(
    root: Path,
    fields: gpd.GeoDataFrame,
    *,
    extent: Polygon | None = None,
    resolution: float = 5.0,
    **options,
) -> _Built:
    """The chip's masks as create_masks writes them, and its outlines."""
    root.mkdir()
    path = write_geoparquet(root / "fields.parquet", gdf=fields.to_crs(4326))
    if len(fields):
        lines = create_boundaries(path, output_dir=root / "lines").files_processed[0].output_path
    else:
        lines = path
    chips = gpd.GeoDataFrame({"id": ["chip"]}, geometry=[utm_cell(X0, Y0)], crs=4326)
    extent_path = None
    if extent is not None:
        shape = gpd.GeoDataFrame(geometry=[extent], crs=UTM).to_crs(4326)
        extent_path = write_geoparquet(root / "extent.parquet", gdf=shape)
    results = masks.create_masks(
        write_geoparquet(root / "chips.parquet", gdf=chips),
        path,
        lines,
        output_dir=root,
        mask_types=ALL,
        coverage_col=None,
        resolution=resolution,
        num_workers=1,
        year=2024,
        label_extent_file=extent_path,
        **options,
    )
    assert not any(r.masks_skipped for r in results.values())
    chip = root / "chips" / "other" / CHIP
    write_chip_fields(path, root, [chip])
    return _Built(root, chip, extent_path)


def _read(path: Path) -> tuple[np.ndarray, dict, dict]:
    with rasterio.open(path) as src:
        profile = {k: str(src.profile[k]) for k in ("crs", "transform", "dtype", "nodata")}
        return src.read(1), src.tags(), profile


def _differing(
    chip: Path, reference: Path, suffix: str = "_redrawn", *, margin: int = 0
) -> dict[str, int]:
    """Pixels that differ from ``reference``'s masks, by type; tags and lookups must match.

    ``margin`` leaves out that many pixels along the chip's edge.
    """
    inner = slice(margin, -margin or None)
    counts = {}
    for mask_type in ALL:
        drawn, tags, profile = _read(chip / f"{CHIP}_{mask_type.value}{suffix}.tif")
        expected, expected_tags, expected_profile = _read(
            reference / f"{CHIP}_{mask_type.value}.tif"
        )
        assert tags.pop(masks.REDRAWN_TAG)
        # Drawn from the chip's outlines, not from a fields file.
        assert masks.FIELDS_TAG not in tags
        assert expected_tags.pop(masks.FIELDS_TAG)
        assert profile == expected_profile
        same = np.isclose(drawn, expected, equal_nan=True)[inner, inner]
        counts[mask_type.value] = int((~same).sum())
        if not counts[mask_type.value]:
            assert tags == expected_tags
    labels = masks.instance_labels_path(chip / f"{CHIP}_instance{suffix}.tif")
    expected_labels = reference / f"{CHIP}_instance_labels.json"
    assert labels.is_file() == expected_labels.is_file()
    if labels.is_file():
        assert json.loads(labels.read_text()) == json.loads(expected_labels.read_text())
    return counts


NONE = dict.fromkeys((t.value for t in ALL), 0)
EAST = _rect(400, -100, 900, 1300)
BUILDS = {
    "plain": {},
    "renumbered": {"split": True},
    "crop lookup": {"split": True, "crop_column": "crop:code"},
    "presence-only": {"background_class_value": 3},
    "label extent": {"extent": EAST},
}


@pytest.mark.parametrize("name", BUILDS)
def test_without_a_filter_the_masks_come_out_the_same(tmp_path: Path, name: str) -> None:
    options = dict(BUILDS[name])
    built = _build(tmp_path / "a", _fields(options.pop("split", False)), **options)

    result = redraw_masks(built.chip)

    assert not result.failed, result.summary_lines()
    assert len(result.chips[0].written) == len(ALL)
    assert result.chips[0].dropped == result.chips[0].unknown_guessed == 0
    assert _differing(built.chip, built.chip) == NONE


def test_wide_lines_differ_only_at_the_chip_edge(tmp_path: Path) -> None:
    # A line beyond the edge reaches in by half its width, and no outline holds it.
    built = _build(tmp_path / "a", _fields(), boundary_width=15.0)
    redraw_masks(built.chip)
    everywhere = _differing(built.chip, built.chip)
    assert 0 < everywhere["semantic_3_class"] < 40
    # The 7.5 m reach two pixels in; a DECODE distance depends on pixels further away.
    inside = _differing(built.chip, built.chip, margin=2)
    assert inside["semantic_2_class"] == inside["semantic_3_class"] == inside["instance"] == 0


def _dropped(fields: gpd.GeoDataFrame, ids: set[str]) -> gpd.GeoDataFrame:
    return fields[~fields["id"].isin(ids)].reset_index(drop=True)


FILTERS = {
    "area": (FieldFilter(min_area=14_000), {"904", "905"}),
    "width": (FieldFilter(min_width=5), {"905"}),
    "exclude": (FieldFilter(exclude_crops=("maize",)), {"901", "904"}),
    "include": (FieldFilter(include_crops=("wheat", "maize")), {"902", "905", "906"}),
}


@pytest.mark.parametrize("build", ["plain", "renumbered", "presence-only", "label extent"])
@pytest.mark.parametrize("name", FILTERS)
def test_a_filter_gives_the_masks_of_the_other_fields(
    tmp_path: Path, name: str, build: str
) -> None:
    wanted, ids = FILTERS[name]
    options = dict(BUILDS[build])
    fields = _fields(options.pop("split", False))
    if name == "area":
        ids = set(fields["id"][fields["metrics:area"] < wanted.min_area])
        assert len(ids) > 2
    built = _build(tmp_path / "a", fields, **options)
    expected = _build(tmp_path / "b", _dropped(fields, ids), **options)

    result = redraw_masks(built.chip, field_filter=wanted, label_extent_file=built.extent)

    assert result.chips[0].error is None
    assert result.chips[0].dropped > 0
    if built.extent is not None:  # another file, with the same polygon
        assert built.extent.read_bytes() == expected.extent.read_bytes()
    assert _differing(built.chip, expected.chip) == NONE


def test_a_finer_resolution_gives_the_masks_of_a_finer_build(tmp_path: Path) -> None:
    built = _build(tmp_path / "a", _fields(split=True))
    finer = _build(tmp_path / "b", _fields(split=True), resolution=2.5)

    redraw_masks(built.chip, resolution=2.5, output_dir=tmp_path / "out")

    assert _differing(tmp_path / "out" / CHIP, finer.chip, suffix="") == NONE


def test_unknown_pixels_under_dropped_fields_are_guessed_without_the_extent(
    tmp_path: Path,
) -> None:
    built = _build(tmp_path / "a", _fields(), extent=EAST)
    wanted = FieldFilter(exclude_crops=("wheat", "ditch"))
    exact = redraw_masks(
        built.chip, field_filter=wanted, suffix="x", label_extent_file=built.extent
    )
    guess = redraw_masks(built.chip, field_filter=wanted, suffix="g")

    assert exact.chips[0].unknown_guessed == 0
    guessed = guess.chips[0].unknown_guessed
    assert guessed > 0
    assert any(f"{guessed:,} pixel(s)" in line for line in guess.summary_lines())
    a = _read(built.chip / f"{CHIP}_semantic_2_class_x.tif")[0]
    b = _read(built.chip / f"{CHIP}_semantic_2_class_g.tif")[0]
    assert set(np.unique(b)) == {0, 1, 3}
    assert 0 < (a != b).sum() < guessed

    # The item's percentage is rounded: unknown pixels that show overrule its 100.
    _set_extent_pct(built, 100.0)
    still = redraw_masks(built.chip, field_filter=wanted, suffix="r")
    assert still.chips[0].unknown_guessed == guessed


def _set_extent_pct(built: _Built, value: float | None) -> None:
    item = {"properties": {"ftw:label_extent_pct": value}}
    (built.chip / f"{CHIP}.json").write_text(json.dumps(item))


def test_a_chip_wholly_inside_the_extent_needs_no_guess(tmp_path: Path) -> None:
    around = box(X0 - 500, Y0 - 500, X0 + 1500, Y0 + 1500)
    built = _build(tmp_path / "a", _fields(), extent=around)
    wanted = FieldFilter(exclude_crops=("wheat", "ditch"))

    _set_extent_pct(built, None)
    assert redraw_masks(built.chip, field_filter=wanted).chips[0].unknown_guessed > 0
    _set_extent_pct(built, 100.0)
    assert redraw_masks(built.chip, field_filter=wanted).chips[0].unknown_guessed == 0


def test_another_label_extent_file_is_refused(tmp_path: Path) -> None:
    built = _build(tmp_path / "a", _fields(), extent=EAST)
    other = _build(tmp_path / "b", _fields(), extent=_rect(0, 0, 500, 500))
    result = redraw_masks(built.chip, label_extent_file=other.extent)
    assert "another label extent" in result.chips[0].error


def test_the_collection_says_a_full_chip_is_presence_only(tmp_path: Path) -> None:
    # One field covers the chip, so its semantic masks hold no unknown pixel.
    field = gpd.GeoDataFrame(
        {"id": ["1"], "crop:code": ["wheat"], "metrics:area": [4e6]},
        geometry=[_rect(-500, -500, 2000, 2000)],
        crs=UTM,
    )
    built = _build(tmp_path / "a", field, background_class_value=3)
    for mask_type in (MaskType.INSTANCE, MaskType.DECODE_BOUNDARY, MaskType.DECODE_DISTANCE):
        (built.chip / f"{CHIP}_{mask_type.value}.tif").unlink()
    wanted = FieldFilter(exclude_crops=("wheat",))
    path = built.chip / f"{CHIP}_semantic_2_class_redrawn.tif"

    alone = redraw_masks(built.chip, field_filter=wanted)
    assert alone.chips[0].labels_assumed == 1
    assert (_read(path)[0] == 0).all()

    (built.root / "collection.json").write_text(json.dumps({"ftw:presence_only": True}))
    known = redraw_masks(built.chip, field_filter=wanted)
    assert known.chips[0].labels_assumed == 0
    assert (_read(path)[0] == 3).all()


def test_the_paint_order_needs_the_whole_fields_area(tmp_path: Path) -> None:
    fields = _fields()
    built = _build(tmp_path / "a", fields.drop(columns="metrics:area"))

    result = redraw_masks(built.chip, mask_types=[MaskType.INSTANCE])

    # Field 900 shows less than 901, which lies over it, so 900 now covers 901.
    drawn = _read(built.chip / f"{CHIP}_instance_redrawn.tif")[0]
    original = _read(built.chip / f"{CHIP}_instance.tif")[0]
    assert (original == 901).sum() > (drawn == 901).sum()
    assert result.chips[0].order_unsure > 0
    assert any("which one is on top" in line for line in result.summary_lines())


def test_width_is_the_strips_own_and_a_long_cut_is_kept(tmp_path: Path) -> None:
    shapes = [
        _rect(200, 200, 4, 300),  # a strip inside
        _rect(300, -50, 4, 300),  # a strip crossing the edge
        _rect(995, 400, 300, 300),  # a wide field of which 3.7 m shows
        _rect(500, 500, 100, 100),
    ]
    fields = gpd.GeoDataFrame({"id": ["1", "2", "3", "4"]}, geometry=shapes, crs=UTM)
    fields["metrics:area"] = fields.area
    built = _build(tmp_path / "a", fields)
    narrow, _ = find_narrow_fields(built.root / "fields.parquet", min_width=8)
    assert narrow.tolist() == [0, 1]

    result = redraw_masks(built.chip, field_filter=FieldFilter(min_width=8))

    assert (result.chips[0].dropped, result.chips[0].unmeasured) == (2, 1)
    drawn = _read(built.chip / f"{CHIP}_instance_redrawn.tif")[0]
    assert 4 in drawn
    assert not np.isin(drawn, [1, 2]).any()


def test_fields_without_an_area_are_kept_and_counted(tmp_path: Path) -> None:
    fields = _fields()
    fields["metrics:area"] = float("nan")
    built = _build(tmp_path / "a", fields)

    result = redraw_masks(built.chip, field_filter=FieldFilter(min_area=100))

    chip = result.chips[0]
    assert (chip.dropped, chip.unmeasured, chip.no_area) == (0, 0, chip.fields)
    assert any("have no metrics:area" in line for line in result.summary_lines())


def test_the_whole_fields_numbers_settle_a_cut_fields_width(tmp_path: Path) -> None:
    shapes = [
        _rect(980, 100, 300, 300),  # wide; 18.7 m shows
        _rect(980, 500, 300, 6),  # narrow
        Polygon(  # wide; a corner shows whose open outline is longer than its cut
            [(X0 + 996, Y0 + 700), (X0 + 1200, Y0 + 690), (X0 + 1200, Y0 + 710)]
        ),
    ]
    fields = gpd.GeoDataFrame({"id": ["1", "2", "3"]}, geometry=shapes, crs=UTM)
    fields["metrics:area"] = fields.area
    fields["metrics:perimeter"] = fields.length
    built = _build(tmp_path / "a", fields)
    width = 2 * fields.area / fields.length
    assert (width < 9).tolist() == [False, True, False]

    chip = redraw_masks(built.chip, field_filter=FieldFilter(min_width=9)).chips[0]

    assert (chip.fields, chip.dropped, chip.unmeasured) == (3, 1, 0)


def test_a_perimeter_in_another_unit_is_ignored(tmp_path: Path) -> None:
    fields = gpd.GeoDataFrame({"id": ["1"]}, geometry=[_rect(300, -50, 4, 300)], crs=UTM)
    fields["metrics:area"] = fields.area
    fields["metrics:perimeter"] = fields.length / 1000
    built = _build(tmp_path / "a", fields)

    assert redraw_masks(built.chip, field_filter=FieldFilter(min_width=9)).chips[0].dropped == 1


def test_a_field_cut_twice_is_judged_by_both_cuts(tmp_path: Path) -> None:
    # Two slivers of one field: each cut is under half the outline that shows, both aren't.
    notched = _rect(990, 100, 300, 100) - _rect(980, 130, 100, 40)
    fields = gpd.GeoDataFrame({"id": ["1"]}, geometry=[notched], crs=UTM)
    fields["metrics:area"] = fields.area
    built = _build(tmp_path / "a", fields)

    chip = redraw_masks(built.chip, field_filter=FieldFilter(min_width=15)).chips[0]

    assert (chip.dropped, chip.unmeasured) == (0, 1)


def test_fields_sharing_an_id_keep_their_paint_order(tmp_path: Path) -> None:
    shapes = [_rect(100, 100, 400, 400), _rect(200, 200, 300, 300), _rect(300, 300, 100, 100)]
    fields = gpd.GeoDataFrame({"id": ["7", "8", "7"]}, geometry=shapes, crs=UTM)
    fields["metrics:area"] = fields.area
    built = _build(tmp_path / "a", fields)

    redraw_masks(built.chip, mask_types=[MaskType.INSTANCE])

    original = _read(built.chip / f"{CHIP}_instance.tif")[0]
    assert len(np.unique(original)) == 4
    assert np.array_equal(original, _read(built.chip / f"{CHIP}_instance_redrawn.tif")[0])


def test_overwriting_with_a_crop_no_field_has_is_refused(tmp_path: Path) -> None:
    built = _build(tmp_path / "a", _fields())
    before = {p.name: p.read_bytes() for p in built.chip.iterdir()}

    with pytest.raises(RedrawError, match="no outline has crop weat"):
        redraw_masks(built.root, field_filter=FieldFilter(include_crops=("weat",)), overwrite=True)

    # Without the column, or outlines that can be read, each chip says so itself.
    column = FieldFilter(crop_column="nope", include_crops=("1",))
    result = redraw_masks(built.root, field_filter=column, overwrite=True)
    assert "no column nope" in result.chips[0].error
    assert {p.name: p.read_bytes() for p in built.chip.iterdir()} == before
    chip_fields_path(built.chip).write_bytes(b"broken")
    wheat = FieldFilter(include_crops=("wheat",))
    assert redraw_masks(built.root, field_filter=wheat, overwrite=True).failed


def test_a_chip_left_without_fields_is_empty(tmp_path: Path) -> None:
    built = _build(tmp_path / "a", _fields(split=True))
    result = redraw_masks(built.chip, field_filter=FieldFilter(min_area=1e9))
    assert not result.failed
    for mask_type in ALL:
        assert not _read(built.chip / f"{CHIP}_{mask_type.value}_redrawn.tif")[0].any()
    assert not (built.chip / f"{CHIP}_instance_redrawn_labels.json").exists()


def test_originals_are_replaced_only_when_asked(tmp_path: Path) -> None:
    built = _build(tmp_path / "a", _fields())
    before = {p.name: p.read_bytes() for p in built.chip.iterdir()}
    wanted = FieldFilter(exclude_crops=("wheat",))

    into_itself = redraw_masks(built.root, field_filter=wanted, output_dir=built.root)
    assert "original mask" in into_itself.chips[0].error
    redraw_masks(built.root, field_filter=wanted)
    redraw_masks(built.root, field_filter=wanted)  # replaces its own output
    redraw_masks(built.root, field_filter=wanted, output_dir=tmp_path / "out")
    assert {name: (built.chip / name).read_bytes() for name in before} == before
    copy = tmp_path / "out" / built.chip.relative_to(built.root)
    assert sorted(p.name for p in copy.iterdir()) == sorted(f"{CHIP}_{t.value}.tif" for t in ALL)

    redraw_masks(built.root, field_filter=wanted, overwrite=True)
    semantic = built.chip / f"{CHIP}_semantic_2_class.tif"
    assert semantic.read_bytes() == (copy / semantic.name).read_bytes()
    # A rerun of create_masks with skip_existing must not take it for its own.
    assert not masks._reusable(semantic, None, None)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"overwrite": True, "resolution": 2.5}, "overwrite"),
        ({"suffix": "../x"}, "suffix"),
        ({"field_filter": FieldFilter(include_crops=("a",), exclude_crops=("b",))}, "not both"),
    ],
)
def test_conflicting_options(tmp_path: Path, options: dict, message: str) -> None:
    with pytest.raises(RedrawError, match=message):
        redraw_masks(tmp_path, **options)


def test_what_a_chip_cannot_give_is_reported(tmp_path: Path) -> None:
    with pytest.raises(RedrawError, match="neither a chip folder"):
        redraw_masks(tmp_path)
    built = _build(tmp_path / "a", _fields())
    column = FieldFilter(crop_column="hcat:code", include_crops=("1",))
    missing = redraw_masks(built.chip, field_filter=column)
    assert "hcat:code" in missing.chips[0].error
    assert missing.unmatched_crops == []  # nothing was looked at
    assert "must divide" in redraw_masks(built.chip, resolution=3).chips[0].error
    typo = redraw_masks(built.chip, field_filter=FieldFilter(exclude_crops=("weat",)))
    assert typo.unmatched_crops == ["weat"]
    chip_fields_path(built.chip).unlink()
    assert "no field outlines" in redraw_masks(built.chip).chips[0].error
