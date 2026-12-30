"""Redraw a chip's masks from its own field outlines, without the fields a user drops.

A chip's ``<chip>_fields.parquet`` holds every field that overlaps it, cut to the chip and in
the masks' CRS, so its masks can be drawn again without the dataset's files. The rules are
``create_masks``' own (:func:`~ftw_dataset_tools.api.masks._burn_labels`); what the cut
outlines no longer say is recovered here:

Boundary lines
    The outlines' rings, without the parts along the chip's edge, which the cut made.
Paint order
    Larger fields first by *whole* area: a field the edge doesn't cut is measured, a cut
    one has its ``metrics:area``. Where that is missing or smaller than what is left of
    the field, its visible area stands in, and the field is counted in ``order_unsure``
    if it overlaps another.
Instances
    A field can be one polygon outside the chip and two inside it. The parts that share a
    value in the chip's instance mask stay one instance.
Unknown pixels
    In a presence-only dataset every pixel without a field or line is unknown. With a label
    extent, the masks show which pixels are unknown except under fields and lines. Those
    take the nearest pixel that shows, which is a guess (counted in ``unknown_guessed``)
    unless the extent file is given or the chip lies wholly inside the extent.
"""

from __future__ import annotations

import functools
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import shapely
from affine import Affine
from rasterio import features
from rasterio.transform import array_bounds
from rasterio.warp import transform_bounds

from ftw_dataset_tools.api import masks
from ftw_dataset_tools.api.chip_fields import _footprint_mask, chip_fields_path
from ftw_dataset_tools.api.chip_grid import reprojector, utm_crs_for_cell
from ftw_dataset_tools.api.geo import detect_geometry_column
from ftw_dataset_tools.api.label_extent import (
    INSTANCE_UNKNOWN_VALUE,
    OUTSIDE_EXTENT_VALUE,
    LabelExtent,
    load_label_extent,
)
from ftw_dataset_tools.api.masks import MaskType

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator

    from rasterio.crs import CRS

AREA_COLUMN = "metrics:area"
PERIMETER_COLUMN = "metrics:perimeter"
DEFAULT_SUFFIX = "redrawn"
# Marks pixels nothing was burned on; no mask class takes it.
_BARE = 255
_LONLAT = "EPSG:4326"
# The strip along the chip's edge, in pixels, where an outline is taken for the cut's own.
_EDGE_PX = 1e-6
# A cut field's metrics:area may fall this far below its visible area (rounding, CRS).
_AREA_SLACK = 0.99
# A line crossing the edge leaves a dot of itself in the strip; a cut is longer.
_MIN_CUT_M = 1e-3


#: What a run reports about each count of ChipRedraw that isn't zero.
_NOTES = {
    "unmeasured": "outline(s) kept because the chip edge cuts them and hides their width",
    "no_area": f"outline(s) kept because they have no {AREA_COLUMN}",
    "order_unsure": "overlapping outline(s) cut by the chip edge have no usable "
    f"{AREA_COLUMN}, so which one is on top may differ from the original",
    "unknown_guessed": "pixel(s) under fields or lines took background or unknown from "
    "the nearest visible pixel; pass the label extent file for exact values",
    "labels_assumed": "chip(s) have no collection.json above them and masks that don't say "
    "whether the labels are complete; dropped fields became background, not unknown",
}


class RedrawError(ValueError):
    """The masks cannot be redrawn as asked."""


@dataclass(frozen=True)
class FieldFilter:
    """The fields to keep: all of them by default. Crop codes compare as strings."""

    min_area: float | None = None  # m2, by metrics:area
    min_width: float | None = None  # m, twice the area over the perimeter
    crop_column: str = "crop:code"
    include_crops: tuple[str, ...] = ()
    exclude_crops: tuple[str, ...] = ()

    def record(self) -> str:
        """The filter as the ``REDRAWN_TAG`` value."""
        record = {
            "min_area": self.min_area,
            "min_width": self.min_width,
            "include_crops": list(self.include_crops),
            "exclude_crops": list(self.exclude_crops),
        }
        record = {key: value for key, value in record.items() if value not in (None, [])}
        if self.include_crops or self.exclude_crops:
            record["crop_column"] = self.crop_column
        return json.dumps(record, sort_keys=True)


@dataclass(frozen=True)
class _Options:
    """One run's settings, as the worker processes get them."""

    field_filter: FieldFilter
    mask_types: tuple[MaskType, ...] | None
    resolution: float | None
    source_dir: Path
    output_dir: Path | None
    suffix: str
    overwrite: bool
    label_extent: LabelExtent | None


@dataclass
class ChipRedraw:
    """What was redrawn for one chip."""

    chip: str
    written: list[Path] = field(default_factory=list)
    fields: int = 0
    dropped: int = 0
    unmeasured: int = 0  # kept: the cut outline doesn't tell whether they are too narrow
    no_area: int = 0  # kept: no area to filter by
    order_unsure: int = 0  # overlapping cut fields without a usable whole area
    unknown_guessed: int = 0  # pixels whose background/unknown value is a guess
    labels_assumed: int = 0  # 1: nothing says whether the labels are complete; taken as such
    crops: frozenset[str] = frozenset()
    error: str | None = None


@dataclass
class RedrawResult:
    chips: list[ChipRedraw] = field(default_factory=list)
    unmatched_crops: list[str] = field(default_factory=list)

    @property
    def failed(self) -> list[ChipRedraw]:
        return [chip for chip in self.chips if chip.error is not None]

    def summary_lines(self) -> list[str]:
        """What the run reports, with whatever could not be derived exactly."""
        done = [chip for chip in self.chips if chip.error is None]
        total = {
            name: sum(getattr(chip, name) for chip in done)
            for name in ("fields", "dropped", *_NOTES)
        }
        lines = [
            f"Redrew {sum(len(c.written) for c in done):,} mask(s) of {len(done):,} chip(s), "
            f"without {total['dropped']:,} of {total['fields']:,} outlines"
        ]
        lines += [f"{total[name]:,} {note}" for name, note in _NOTES.items() if total[name]]
        if self.unmatched_crops:
            lines.append(f"No outline has crop {', '.join(self.unmatched_crops)}")
        if self.failed:
            first = self.failed[0]
            lines.append(
                f"{len(self.failed):,} chip(s) failed (first: {first.chip}: {first.error})"
            )
        return lines


# --------------------------------------------------------------------------- #
# The outlines
# --------------------------------------------------------------------------- #


@dataclass
class _Outlines:
    """A chip's fields in paint order, and what their cut shapes tell about the whole ones."""

    shapes: np.ndarray
    lines: np.ndarray  # their boundaries, without the chip's edge
    columns: dict[str, list]
    id_col: str | None
    area: np.ndarray  # m2, visible
    width: np.ndarray  # m, of the whole field if known, else without the chip's edge
    hidden: np.ndarray  # the edge cuts off too much to tell the field's width
    whole: np.ndarray  # of the whole field, in the fields file's units; visible where unsure
    unsure: np.ndarray

    def take(self, rows: np.ndarray) -> _Outlines:
        arrays = {
            name: getattr(self, name)[rows]
            for name in ("shapes", "lines", "area", "width", "hidden", "whole", "unsure")
        }
        columns = {k: [v[i] for i in rows] for k, v in self.columns.items()}
        return _Outlines(columns=columns, id_col=self.id_col, **arrays)


def _metric(shapes: np.ndarray, to_metres: Callable | None) -> np.ndarray:
    return shapes if to_metres is None else shapely.transform(shapes, to_metres)


def _to_metres(chip: str, crs: CRS, bounds: tuple) -> Callable | None:
    """A reprojection to the chip's UTM zone, or None when ``crs`` is in metres already."""
    if crs.is_projected and crs.linear_units_factor[1] == 1:
        return None
    return reprojector(crs, utm_crs_for_cell(chip, transform_bounds(crs, "EPSG:4326", *bounds)))


def _read_outlines(chip_dir: Path, originals: _Originals) -> _Outlines:
    grid = originals.grid
    path = chip_fields_path(chip_dir)
    if not path.is_file():
        raise RedrawError(f"no field outlines ({path.name})")
    table = pq.read_table(path)
    geom_col = detect_geometry_column(path) or "geometry"
    shapes = shapely.from_wkb(table.column(geom_col).to_numpy(zero_copy_only=False))
    shapes = np.asarray(shapes, dtype=object)
    columns = {c: table.column(c).to_pylist() for c in table.column_names if c != geom_col}

    pad = _EDGE_PX * abs(grid.transform.a)
    left, bottom, right, top = grid.bounds
    inner = shapely.box(left + pad, bottom + pad, right - pad, top - pad)
    rings = shapely.boundary(shapes)
    lines = shapely.intersection(rings, inner)
    to_metres = _to_metres(chip_dir.name, grid.crs, grid.bounds)
    area = shapely.area(_metric(shapes, to_metres))
    length = shapely.length(_metric(lines, to_metres))
    edge = shapely.length(_metric(shapely.difference(rings, inner), to_metres))
    edge[edge < _MIN_CUT_M] = 0.0
    width = np.divide(2 * area, length, out=np.full(len(area), np.inf), where=length > 0)
    metric = np.array([_number(v) for v in columns.get(AREA_COLUMN, [None] * len(area))])
    cut = edge > 0
    usable = metric >= _AREA_SLACK * area
    whole = np.where(cut & usable, np.maximum(metric, area), area)
    whole *= np.divide(_source_area(shapes, grid.crs), area, out=np.ones_like(area), where=area > 0)
    # A strip crosses the edge over its width, less than the length it shows (half its open
    # outline). A longer cut is a sliver of a field that goes on beyond the chip.
    hidden = edge > length / 2
    # The whole field's own numbers, where the file has them, settle a cut field's width.
    around = np.array([_number(v) for v in columns.get(PERIMETER_COLUMN, [None] * len(area))])
    # A perimeter shorter than the part that shows is in another unit, or wrong.
    known = cut & usable & (around >= _AREA_SLACK * length) & (around > 0)
    width = np.where(known, 2 * metric / np.where(known, around, 1), width)
    hidden &= ~known
    id_col = next((c for c in masks.ID_COLUMNS if c in columns), None)
    found = _Outlines(shapes, lines, columns, id_col, area, width, hidden, whole, cut & ~usable)
    order = _paint_order(found)
    return found.take(_as_numbered(order, found, originals))


def _source_area(shapes: np.ndarray, crs: CRS) -> np.ndarray:
    """The areas as create_masks ranks them: in the CRS of the fields file.

    That is lon/lat for masks on a UTM grid (the pipeline's), where of two fields of one
    size the one nearer the pole is larger, and the masks' own CRS otherwise.
    """
    if crs.is_projected and "UTM zone" in crs.to_wkt():
        shapes = shapely.transform(shapes, reprojector(crs, _LONLAT))
    return shapely.area(shapes)


def _number(value: object) -> float:
    return float(value) if value is not None else math.nan


def _paint_order(outlines: _Outlines) -> np.ndarray:
    """The rows as ``masks.instance_paint_order`` sorts them, by the whole fields' areas."""
    ids = outlines.columns.get(outlines.id_col) if outlines.id_col else None

    def key(row: int) -> tuple:
        # 9 significant digits, as there: float noise ties and the ids decide.
        area = float(f"{outlines.whole[row]:.8e}")
        value = None if ids is None else ids[row]
        return (-area, value is None, 0 if value is None else value, outlines.shapes[row].wkt)

    return np.array(sorted(range(len(outlines.area)), key=key), dtype=int)


def _as_numbered(order: np.ndarray, outlines: _Outlines, originals: _Originals) -> np.ndarray:
    """``order`` with the fields a renumbered instance mask shows in the order it has them.

    Such a mask counts its pieces in paint order, which settles cut fields of nearly one size.
    """
    lookup = originals.lookup()
    if (
        lookup is None
        or outlines.id_col is None
        or originals.tags.get(masks.PAINT_ORDER_TAG) != str(masks.PAINT_ORDER)
    ):
        return order
    pieces = lookup["instances"]
    if all(masks._instance_value(p["field_id"]) == p["instance_value"] for p in pieces):
        return order  # the values are ids
    first: dict[str, int] = {}
    for piece in pieces:
        first.setdefault(str(piece["field_id"]), piece["instance_value"])
    ids = outlines.columns[outlines.id_col]
    count = Counter(map(str, ids))  # the lookup can't tell fields sharing an id apart
    slots = [
        k for k, row in enumerate(order) if str(ids[row]) in first and count[str(ids[row])] == 1
    ]
    order = order.copy()
    order[slots] = sorted(order[slots], key=lambda row: first[str(ids[row])])
    return order


def _overlapping_unsure(outlines: _Outlines, pixel_area: float) -> int:
    """How many fields of unsure whole area overlap another field by a pixel or more."""
    rows = np.flatnonzero(outlines.unsure)
    if not len(rows):
        return 0
    a, b = shapely.STRtree(outlines.shapes).query(outlines.shapes[rows], predicate="intersects")
    a, b = rows[a], b
    a, b = a[a != b], b[a != b]
    overlap = shapely.area(shapely.intersection(outlines.shapes[a], outlines.shapes[b]))
    return len(np.unique(a[overlap >= pixel_area]))


# --------------------------------------------------------------------------- #
# The filter
# --------------------------------------------------------------------------- #


def _crop(value: object) -> str | None:
    """A crop code as a string; a whole number stored as a float loses its ``.0``."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return None if value is None else str(value)


def _keep_crops(outlines: _Outlines, wanted: FieldFilter) -> np.ndarray:
    if not (wanted.include_crops or wanted.exclude_crops):
        return np.ones(len(outlines.area), dtype=bool)
    crops = [_crop(v) for v in outlines.columns[wanted.crop_column]]
    if wanted.include_crops:
        return np.array([crop in wanted.include_crops for crop in crops], dtype=bool)
    return np.array([crop not in wanted.exclude_crops for crop in crops], dtype=bool)


def _select(outlines: _Outlines, wanted: FieldFilter) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which outlines the filter keeps, and which of those have no known width or no area."""
    keep = _keep_crops(outlines, wanted)
    unmeasured, no_area = np.zeros((2, len(keep)), dtype=bool)
    if wanted.min_area is not None:
        metric = np.array([_number(v) for v in outlines.columns[AREA_COLUMN]])
        no_area = np.isnan(metric)
        keep &= ~(metric < wanted.min_area)
    if wanted.min_width is not None:
        narrow = outlines.width < wanted.min_width
        unmeasured = narrow & outlines.hidden
        keep &= ~(narrow & ~outlines.hidden)
    return keep, keep & unmeasured, keep & no_area


def _check_columns(outlines: _Outlines, wanted: FieldFilter) -> None:
    needed = [AREA_COLUMN] if wanted.min_area is not None else []
    if wanted.include_crops or wanted.exclude_crops:
        needed.append(wanted.crop_column)
    missing = [column for column in needed if column not in outlines.columns]
    if missing:
        raise RedrawError(f"the outlines have no column {', '.join(missing)} to filter by")


# --------------------------------------------------------------------------- #
# The chip's masks on disk
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Grid:
    crs: CRS
    transform: Affine
    height: int
    width: int

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return array_bounds(self.height, self.width, self.transform)

    def finer(self, resolution: float | None) -> tuple[_Grid, int]:
        """The grid with its pixels split to ``resolution`` metres, and into how many a side."""
        if resolution is None:
            return self, 1
        if not self.crs.is_projected or self.crs.linear_units_factor[1] != 1:
            raise RedrawError("resolution needs masks on a grid in metres")
        ratio = self.transform.a / resolution
        n = round(ratio)
        if n < 1 or abs(ratio - n) > 1e-6:
            raise RedrawError(
                f"resolution must divide the masks' {self.transform.a:g} m pixels, "
                f"got {resolution:g} m"
            )
        transform = self.transform * Affine.scale(1 / n)
        return _Grid(self.crs, transform, self.height * n, self.width * n), n


@dataclass
class _Originals:
    """A chip's masks as they are on disk."""

    paths: dict[MaskType, Path]
    tags: dict[str, str]  # of every mask, merged
    grid: _Grid

    def read(self, mask_type: MaskType) -> np.ndarray:
        with rasterio.open(self.paths[mask_type]) as src:
            return src.read(1)

    def unknown(self) -> np.ndarray:
        """Where the masks are unknown; nowhere when none of them can tell."""
        marks = {
            MaskType.SEMANTIC_2_CLASS: OUTSIDE_EXTENT_VALUE,
            MaskType.SEMANTIC_3_CLASS: OUTSIDE_EXTENT_VALUE,
            MaskType.DECODE_BOUNDARY: OUTSIDE_EXTENT_VALUE,
            MaskType.INSTANCE: INSTANCE_UNKNOWN_VALUE,
        }
        for mask_type, value in marks.items():
            if mask_type in self.paths:
                return self.read(mask_type) == value
        return np.isnan(self.read(MaskType.DECODE_DISTANCE))

    def lookup(self) -> dict | None:
        """The instance mask's lookup, or None when it has none."""
        path = self.paths.get(MaskType.INSTANCE)
        labels = masks.instance_labels_path(path) if path is not None else None
        if labels is None or not labels.is_file():
            return None
        return json.loads(labels.read_text(encoding="utf-8"))

    @property
    def boundary_width(self) -> float | None:
        width = self.tags.get(masks.BOUNDARY_WIDTH_TAG)
        return None if width is None else float(width)


def _mask_name(chip: str, mask_type: MaskType) -> str:
    return f"{chip}_{mask_type.value}.tif"


def _read_originals(chip_dir: Path) -> _Originals:
    paths = {t: chip_dir / _mask_name(chip_dir.name, t) for t in MaskType}
    paths = {t: path for t, path in paths.items() if path.is_file()}
    if not paths:
        raise RedrawError("no mask to take the grid from")
    tags: dict[str, str] = {}
    for path in paths.values():
        with rasterio.open(path) as src:
            tags.update(src.tags())
            grid = _Grid(src.crs, src.transform, src.height, src.width)
    return _Originals(paths, tags, grid)


def _collection(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _dataset_properties(chip_dir: Path) -> dict:
    """The collection the chip belongs to (``<dataset>/chips/<square>/<chip>``), or {}."""
    folders = chip_dir.resolve().parents[:3]
    return next((c for c in (_collection(f / "collection.json") for f in folders) if c), {})


def _presence_only(originals: _Originals, chip_dir: Path) -> bool:
    """Whether every unlabelled pixel is unknown: by the collection, else by the masks."""
    declared = _dataset_properties(chip_dir).get("ftw:presence_only")
    if declared is not None:
        return bool(declared)
    return masks.UNKNOWN_VALUE_TAG in originals.tags or bool(originals.unknown().any())


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #


@dataclass
class _Blank:
    """The 2-class mask before anything is burned, and where its values are certain."""

    values: np.ndarray
    certain: np.ndarray


def _burn(
    values: np.ndarray, mask_type: MaskType, outlines: _Outlines, grid: _Grid, width: float | None
) -> np.ndarray:
    """``values`` with the outlines burned in as a semantic mask."""
    mask = values.astype(np.uint8)  # a copy
    lines = [line for line in outlines.lines if not line.is_empty]
    return masks._burn_labels(
        mask, mask_type, list(outlines.shapes), lines, grid.transform, boundary_width=width
    )


def _bare(outlines: _Outlines, grid: _Grid, width: float | None) -> np.ndarray:
    """The pixels no field or line covers."""
    blank = np.full((grid.height, grid.width), _BARE)
    return _burn(blank, MaskType.SEMANTIC_2_CLASS, outlines, grid, width) == _BARE


def _blank_from_extent(extent: LabelExtent, fingerprint: str, grid: _Grid) -> _Blank:
    if extent.fingerprint != fingerprint:
        raise RedrawError("the masks were made with another label extent file")
    values = np.zeros((grid.height, grid.width), dtype=np.uint8)
    bounds = transform_bounds(grid.crs, _LONLAT, *grid.bounds, densify_pts=21)
    masks._burn_label_extent(values, extent, bounds, grid.transform, reprojector(_LONLAT, grid.crs))
    return _Blank(values, np.ones(values.shape, dtype=bool))


def _inside_extent(chip_dir: Path) -> bool:
    """Whether the chip's item says it lies wholly inside the label extent."""
    path = chip_dir / f"{chip_dir.name}.json"
    if not path.is_file():
        return False
    item = json.loads(path.read_text(encoding="utf-8"))
    return (item.get("properties", {}).get("ftw:label_extent_pct") or 0) >= 100


def _blank_from_masks(originals: _Originals, outlines: _Outlines, chip_dir: Path, n: int) -> _Blank:
    """The label extent as the masks show it; under fields and lines, as the nearest bare pixel."""
    from scipy import ndimage

    bare = _bare(outlines, originals.grid, originals.boundary_width)
    unknown = originals.unknown()
    certain = bare
    # The percentage is rounded, so an unknown pixel that shows overrules it.
    if _inside_extent(chip_dir) and not (unknown & bare).any():
        unknown, certain = np.zeros_like(bare), np.ones_like(bare)
    elif bare.any():
        nearest = ndimage.distance_transform_edt(~bare, return_distances=False, return_indices=True)
        unknown = unknown[tuple(nearest)]
    else:
        unknown = np.ones_like(bare)
    values = np.where(unknown, OUTSIDE_EXTENT_VALUE, 0).astype(np.uint8)
    return _Blank(*(a.repeat(n, axis=0).repeat(n, axis=1) for a in (values, certain)))


def _joined_pieces(outlines: _Outlines, originals: _Originals, lookup: dict | None) -> list:
    """The shapes, with parts the instance mask gives one value held together as one part.

    A mask whose values are field ids has one instance per field. Otherwise each part's
    value is read from the pixels it shows; a part that shows none stays on its own.
    """
    shapes = list(outlines.shapes)
    several = [i for i, s in enumerate(shapes) if s.geom_type == "MultiPolygon"]
    kind = originals.tags.get(masks.INSTANCE_VALUES_TAG)
    if not several or MaskType.INSTANCE not in originals.paths or kind is None:
        return shapes
    if kind == masks.INSTANCE_IDS:
        for i in several:
            shapes[i] = shapely.GeometryCollection([shapes[i]])
        return shapes
    if lookup is None or outlines.id_col is None:
        return shapes
    values: dict[str, list[int]] = {}
    for row in lookup["instances"]:
        values.setdefault(str(row["field_id"]), []).append(row["instance_value"])
    drawn = originals.read(MaskType.INSTANCE)
    ids = outlines.columns[outlines.id_col]
    for i in several:
        own = np.where(np.isin(drawn, values.get(str(ids[i]), [])), drawn, 0)
        shapes[i] = _joined(shapes[i], own, originals.grid.transform)
    return shapes


def _joined(
    shape: shapely.Geometry, drawn: np.ndarray, transform: Affine
) -> shapely.GeometryCollection:
    """``shape``'s parts grouped by the value ``drawn`` shows most under each, in its order."""
    parts = list(shapely.get_parts(shape))
    under = features.rasterize(
        [(part, k) for k, part in enumerate(parts, start=1)],
        out_shape=drawn.shape,
        transform=transform,
        dtype="int32",
    )
    groups: dict[int, list] = {}
    for k, part in enumerate(parts, start=1):
        values, counts = np.unique(drawn[(under == k) & (drawn > 0)], return_counts=True)
        # Past every uint32 value, so parts that show nothing come last, each on its own.
        value = int(values[counts.argmax()]) if len(values) else 2**32 + k
        groups.setdefault(value, []).append(part)
    return shapely.GeometryCollection([shapely.MultiPolygon(groups[g]) for g in sorted(groups)])


def _instances(
    outlines: _Outlines, originals: _Originals, grid: _Grid, semantic: np.ndarray
) -> tuple[np.ndarray, list[dict], str | None]:
    """The instance mask, its lookup rows and the lookup's crop column."""
    lookup = originals.lookup()
    crop_column = (lookup or {}).get("crop_column")
    if crop_column not in outlines.columns:
        crop_column = None
    empty = [None] * len(outlines.area)
    ids = outlines.columns.get(outlines.id_col, empty)
    crops = [None if v is None else str(v) for v in outlines.columns.get(crop_column, empty)]
    rows = list(zip(ids, empty, crops, strict=True))
    labels: list[dict] = []
    mask = masks._burn_labels(
        np.zeros((grid.height, grid.width), dtype=np.uint32),
        MaskType.INSTANCE,
        _joined_pieces(outlines, originals, lookup),
        [line for line in outlines.lines if not line.is_empty],
        grid.transform,
        rows=rows if outlines.id_col or crop_column else None,
        crop_column=crop_column,
        instance_labels=labels,
        boundary_width=originals.boundary_width,
    )
    mask[(semantic == OUTSIDE_EXTENT_VALUE) & (mask == 0)] = INSTANCE_UNKNOWN_VALUE
    return mask, labels, crop_column


def _targets(options: _Options, chip_dir: Path, types: tuple[MaskType, ...]) -> dict:
    """Each mask type's output path.

    Raises:
        RedrawError: If one holds a mask this module didn't draw and ``overwrite`` is off.
    """
    folder, end = chip_dir, ""
    if options.output_dir is not None:
        folder = options.output_dir / chip_dir.relative_to(options.source_dir)
    elif not options.overwrite:
        end = f"_{options.suffix}"
    targets = {t: folder / f"{chip_dir.name}_{t.value}{end}.tif" for t in types}
    for path in targets.values():
        if options.overwrite or not path.is_file():
            continue
        with rasterio.open(path) as src:
            if masks.REDRAWN_TAG not in src.tags():
                raise RedrawError(f"{path} is an original mask; not replacing it")
    return targets


def _redraw_chip(chip_dir: Path, options: _Options) -> ChipRedraw:
    originals = _read_originals(chip_dir)
    types = options.mask_types or tuple(originals.paths)
    targets = _targets(options, chip_dir, types)
    outlines = _read_outlines(chip_dir, originals)
    wanted = options.field_filter
    _check_columns(outlines, wanted)
    keep, unmeasured, no_area = _select(outlines, wanted)
    kept = outlines.take(np.flatnonzero(keep))
    grid, n = originals.grid.finer(options.resolution)
    width = originals.boundary_width

    fingerprint = originals.tags.get(masks.LABEL_EXTENT_TAG)
    extent, background = None, 0
    if fingerprint is not None:
        extent = options.label_extent or LabelExtent("", "", fingerprint)
        blank = (
            _blank_from_extent(extent, fingerprint, grid)
            if options.label_extent
            else _blank_from_masks(originals, outlines, chip_dir, n)
        )
    else:
        background = OUTSIDE_EXTENT_VALUE if _presence_only(originals, chip_dir) else 0
        shape = (grid.height, grid.width)
        blank = _Blank(np.full(shape, background), np.ones(shape, dtype=bool))

    semantic = _burn(blank.values, MaskType.SEMANTIC_2_CLASS, kept, grid, width)
    keep_tags = (masks.HIDDEN_FIELDS_TAG, masks.NARROW_FIELDS_TAG)
    tags = {name: originals.tags[name] for name in keep_tags if name in originals.tags}
    tags[masks.REDRAWN_TAG] = wanted.record()
    result = ChipRedraw(
        chip_dir.name,
        fields=len(keep),
        dropped=int((~keep).sum()),
        unmeasured=int(unmeasured.sum()),
        no_area=int(no_area.sum()),
        crops=_crops_seen(outlines, wanted),
    )
    complete = fingerprint is None and background == 0
    if complete and result.dropped and masks.PAINT_ORDER_TAG not in originals.tags:
        result.labels_assumed = int(not _dataset_properties(chip_dir))
    if not blank.certain.all():
        result.unknown_guessed = int((~blank.certain & _bare(kept, grid, width)).sum())
    for mask_type, path in targets.items():
        source, labels, crop_column = semantic, [], None
        if mask_type == MaskType.INSTANCE:
            source, labels, crop_column = _instances(kept, originals, grid, semantic)
            result.order_unsure = _overlapping_unsure(kept, abs(grid.transform.determinant))
        elif mask_type == MaskType.SEMANTIC_3_CLASS:
            source = _burn(blank.values, mask_type, kept, grid, width)
        path.parent.mkdir(parents=True, exist_ok=True)
        masks._write_layer(
            mask_type,
            path,
            source,
            grid.crs,
            grid.transform,
            label_extent=extent,
            background_class_value=background,
            boundary_width=width,
            extra_tags=tags,
            crop_column=crop_column,
            instance_labels=labels,
        )
        result.written.append(path)
    return result


def _crops_seen(outlines: _Outlines, wanted: FieldFilter) -> frozenset[str]:
    asked = {*wanted.include_crops, *wanted.exclude_crops}
    return frozenset(asked & {_crop(v) for v in outlines.columns.get(wanted.crop_column, [])})


# --------------------------------------------------------------------------- #
# A chip or a dataset
# --------------------------------------------------------------------------- #


def _chip_dirs(path: Path) -> list[Path]:
    """The chip folder ``path``, or every chip folder of the dataset ``path``."""
    from ftw_dataset_tools.api.imagery.catalog_ops import iter_chip_dirs

    if _footprint_mask(path) is not None:
        return [path]
    found = iter_chip_dirs(path)
    if not found:
        raise RedrawError(f"{path} is neither a chip folder with masks nor a dataset with chips/")
    return found


def _any_crop(chips: list[Path], wanted: FieldFilter) -> bool:
    """Whether any outline of the chips has a crop to include.

    Also true when no chip has crops to read: each then fails on its own, unchanged.
    """
    read = False
    for chip_dir in chips:
        try:
            table = pq.read_table(chip_fields_path(chip_dir), columns=[wanted.crop_column])
            crops = table.column(wanted.crop_column).unique().to_pylist()
        except (OSError, KeyError, pa.ArrowException):
            continue
        read = True
        if any(_crop(value) in wanted.include_crops for value in crops):
            return True
    return not read


def _attempt(chip_dir: Path, options: _Options) -> ChipRedraw:
    try:
        return _redraw_chip(chip_dir, options)
    except Exception as err:  # one bad chip must not cost the others theirs
        reason = str(err) if isinstance(err, RedrawError) else f"{type(err).__name__}: {err}"
        return ChipRedraw(chip_dir.name, error=reason)


def redraw_masks(
    path: Path | str,
    *,
    field_filter: FieldFilter | None = None,
    mask_types: Collection[MaskType] | None = None,
    resolution: float | None = None,
    output_dir: Path | str | None = None,
    suffix: str = DEFAULT_SUFFIX,
    overwrite: bool = False,
    label_extent_file: Path | str | None = None,
    workers: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> RedrawResult:
    """Redraw the masks of a chip folder, or of every chip of a dataset, from its outlines.

    Args:
        path: A chip folder, or a dataset folder holding ``chips/``.
        field_filter: The fields to keep (default: all).
        mask_types: The masks to draw (default: the types each chip has).
        resolution: Pixel size in metres; must divide the masks' own (default: the same).
        output_dir: Write under this folder, with the original names and layout, instead of
            beside the originals as ``<chip>_<type>_<suffix>.tif``.
        overwrite: Replace the originals. STAC items and overlays are not updated, and
            a later redraw starts from the filtered masks, which say less about the fields
            left out (their pieces, and unknown pixels with a label extent).
        label_extent_file: The dataset's label extent, for exact unknown pixels.
        workers: Worker processes (default: CPU count, capped at 8).

    Raises:
        RedrawError: If the options conflict, ``path`` holds no chips, or ``overwrite`` would
            empty every mask because no field has a crop to include. A chip that fails is
            reported in the result instead.
        LabelExtentError: If the label extent file can't be used.
    """
    wanted = field_filter or FieldFilter()
    if overwrite and (output_dir is not None or resolution is not None):
        raise RedrawError("overwrite can't be combined with an output folder or a resolution")
    if wanted.include_crops and wanted.exclude_crops:
        raise RedrawError("give crops to include or crops to exclude, not both")
    if not suffix or "/" in suffix or "\\" in suffix:
        raise RedrawError(f"invalid suffix {suffix!r}")
    path = Path(path).resolve()
    chips = _chip_dirs(path)
    options = _Options(
        field_filter=wanted,
        mask_types=tuple(dict.fromkeys(mask_types)) if mask_types else None,
        resolution=resolution,
        source_dir=path.parent if chips == [path] else path,
        output_dir=Path(output_dir).resolve() if output_dir is not None else None,
        suffix=suffix,
        overwrite=overwrite,
        label_extent=load_label_extent(label_extent_file) if label_extent_file else None,
    )
    if overwrite and wanted.include_crops and not _any_crop(chips, wanted):
        raise RedrawError(
            f"no outline has crop {', '.join(wanted.include_crops)}; overwriting would empty "
            "every mask"
        )
    result = RedrawResult()
    for chip in _run(chips, options, workers or masks._default_num_workers()):
        result.chips.append(chip)
        if on_progress is not None:
            on_progress(len(result.chips), len(chips))
    seen = frozenset().union(*(chip.crops for chip in result.chips))
    asked = {*wanted.include_crops, *wanted.exclude_crops}
    if len(result.failed) < len(chips):
        result.unmatched_crops = sorted(asked - seen)
    return result


def _run(chips: list[Path], options: _Options, workers: int) -> Iterator[ChipRedraw]:
    task = functools.partial(_attempt, options=options)
    if workers == 1 or len(chips) == 1:
        yield from map(task, chips)
        return
    with ProcessPoolExecutor(min(workers, len(chips))) as pool:
        yield from pool.map(task, chips, chunksize=4)
