"""Decorate STAC assets with file, raster, projection and classification extension fields.

Call these after the asset has been added to its Item or Collection so pystac
registers the extension schema URIs on the owner.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING

import rasterio
from pystac.extensions.classification import (
    Classification,
    ClassificationExtension,
)
from pystac.extensions.file import FileExtension
from pystac.extensions.projection import ProjectionExtension
from pystac.extensions.raster import DataType, RasterBand, RasterExtension, Statistics
from rasterio.errors import RasterioError, RasterioIOError

from ftw_dataset_tools.api.raster_stats import band_stats_from_tags

if TYPE_CHECKING:
    import pystac

# Multihash prefix for sha2-256: code 0x12, length 0x20 (32 bytes).
_MULTIHASH_SHA256_PREFIX = "1220"

# Matches the metres-per-degree factor used in masks._grid_raster_geometry to
# convert a metre resolution into degrees for geographic-CRS grids.
#
# APPROXIMATION: this is the length of a degree of longitude at the equator, and
# it is applied to the pixel's x size only, so a mask on a geographic CRS reports
# its longitudinal pixel size. Away from the equator the reported value
# understates the pixel's north-south extent (a "10 m" pixel at 50 degrees north
# is about 15.5 m tall). The number is kept as-is deliberately: masks are written
# on a grid whose degree resolution comes from the same constant in
# masks._grid_raster_geometry, so reporting anything else here would disagree with
# the geometry the raster was actually built on.
METRES_PER_DEGREE = 111000.0

# The one place label colours are defined. Keys are ``MASK_CLASSES`` class names;
# values are 6-digit hex without a leading "#", the form the classification
# extension's ``color_hint`` requires. api/renders.py reads the same table so a
# render and a class hint can never disagree. The hues are Okabe-Ito
# colour-blind-safe: bluish green for field interiors, vermillion for boundaries.
# Background is deliberately absent: the renders' colormap draws it transparent.
LABEL_COLORS: dict[str, str] = {
    "field": "009E73",
    "boundary": "D55E00",
}

# Human-readable class labels; Portolan wants a title on every class (PTL-CLS-002).
CLASS_TITLES = {
    "background": "Background",
    "field": "Field",
    "boundary": "Field boundary",
    "unknown": "Unknown",
}

# (value, name, description) per classified mask kind. The background value is
# substituted at call time ONLY for the semantic kinds: presence-only masks use
# background=3 there, while the DECODE boundary keeps background 0 and adds an unknown 3.
MASK_CLASSES: dict[str, list[tuple[int, str, str]]] = {
    "semantic_2class": [
        (0, "background", "Not a field"),
        (1, "field", "Field polygon interior"),
    ],
    "semantic_3class": [
        (0, "background", "Not a field"),
        (1, "field", "Field polygon interior"),
        (2, "boundary", "Field boundary line"),
    ],
    "decode_boundary": [
        (0, "background", "Not a field boundary"),
        (1, "boundary", "DECODE field boundary ring (inner one-pixel ring of each field)"),
    ],
}

# Presence-only masks mark every unlabelled pixel with this value: it may be a field or not.
PRESENCE_ONLY_VALUE = 3
PRESENCE_ONLY_DESCRIPTION = (
    "Unknown: not labelled, may or may not be a field (presence-only labels)"
)
PRESENCE_ONLY_LINE_DESCRIPTION = "Field boundary line of a labelled field (not a field)"

# Masks built with a label extent keep background 0 inside it and add the presence-only
# value for unlabelled pixels outside it.
LABEL_EXTENT_UNKNOWN_DESCRIPTION = (
    "Unknown: outside the label extent and not labelled, may or may not be a field"
)
# Colour hint for that unknown class, given only in label-extent datasets: there the
# render draws background 0 transparent, so the unknown area outside the extent is drawn
# and needs a defined colour. Presence-only renders draw 3 (most of the chip)
# transparent and keep no hint. Okabe-Ito grey.
LABEL_EXTENT_UNKNOWN_COLOR = "999999"
LABEL_EXTENT_BACKGROUND_DESCRIPTION = {
    "semantic_2class": "Not a field (inside the label extent), or a field boundary line",
    "semantic_3class": "Not a field (inside the label extent)",
}

# Mask kinds that are continuous or id-valued: described, never classified.
MASK_DESCRIPTIONS: dict[str, str] = {
    "instance": (
        "Instance mask: 0 marks non-field pixels; other values are per-field instance ids"
    ),
    "decode_distance": (
        "DECODE normalized Euclidean distance to the nearest field boundary in [0, 1]; "
        "multiply by the decode_distance_max_px dataset tag to recover pixels"
    ),
}

# Instance and DECODE masks of a dataset with unknown pixels (label extent or presence-only).
# The instance value is the uint32 maximum, which no field id takes
# (masks.INSTANCE_UNKNOWN_VALUE); the boundary layer uses the semantic masks' 3; the
# distance layer is NaN, its declared nodata.
DECODE_BOUNDARY_UNKNOWN_DESCRIPTION = (
    "Unknown: unknown in the 2-class mask (outside the label extent, or unlabelled "
    "in presence-only labels)"
)
MASK_DESCRIPTIONS_WITH_UNKNOWN: dict[str, str] = {
    "instance": (
        "Instance mask: 0 marks non-field pixels (the band's nodata); 4294967295 marks "
        "unknown pixels (outside the label extent, or unlabelled in presence-only labels), "
        "left out of the statistics; other values are per-field instance ids"
    ),
    "decode_distance": (
        "DECODE normalized Euclidean distance to the nearest non-field pixel in "
        "[0, 1]; NaN (the band's nodata) marks unknown pixels (outside the label extent, "
        "or unlabelled in presence-only labels); multiply by the decode_distance_max_px dataset tag to recover pixels"
    ),
}

_BACKGROUND_SUBSTITUTED_KINDS = frozenset({"semantic_2class", "semantic_3class"})


def _label_extent_spec(
    mask_kind: str, spec: list[tuple[int, str, str]]
) -> list[tuple[int, str, str]]:
    """Classes of a semantic mask built with a label extent: background 0 plus unknown."""
    out = [
        (v, n, LABEL_EXTENT_BACKGROUND_DESCRIPTION[mask_kind] if n == "background" else d)
        for v, n, d in spec
    ]
    out.append((PRESENCE_ONLY_VALUE, "unknown", LABEL_EXTENT_UNKNOWN_DESCRIPTION))
    return out


def _class_spec(
    mask_kind: str,
    spec: list[tuple[int, str, str]],
    background_value: int,
    label_extent: bool = False,
) -> list[tuple[int, str, str]]:
    """The (value, name, description) classes one mask actually contains.

    Semantic masks move background to ``background_value``. With the presence-only
    value that class is ``unknown`` instead, and the 2-class mask keeps a 0 class for
    the field boundary lines it still burns as 0. With a label extent the semantic
    masks hold both: background 0 inside the extent and ``unknown`` outside it.
    """
    if mask_kind == "decode_boundary":
        if label_extent or background_value == PRESENCE_ONLY_VALUE:
            unknown = (PRESENCE_ONLY_VALUE, "unknown", DECODE_BOUNDARY_UNKNOWN_DESCRIPTION)
            return [*spec, unknown]
        return spec
    if mask_kind not in _BACKGROUND_SUBSTITUTED_KINDS:
        return spec
    if label_extent:
        return _label_extent_spec(mask_kind, spec)
    if background_value != PRESENCE_ONLY_VALUE:
        return [(background_value if n == "background" else v, n, d) for v, n, d in spec]
    out = [
        (PRESENCE_ONLY_VALUE, "unknown", PRESENCE_ONLY_DESCRIPTION)
        if n == "background"
        else (v, n, d)
        for v, n, d in spec
    ]
    if mask_kind == "semantic_2class":
        out.insert(0, (0, "background", PRESENCE_ONLY_LINE_DESCRIPTION))
    return out


def multihash_sha256(path: Path) -> str:
    """Return the multihash-encoded sha2-256 of a file as a hex string."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return _MULTIHASH_SHA256_PREFIX + digest.hexdigest()


def add_file_info(asset: pystac.Asset, path: Path, *, checksum: bool = False) -> None:
    """Set ``file:size`` and, when requested, ``file:checksum`` on an asset."""
    path = Path(path)
    ext = FileExtension.ext(asset, add_if_missing=True)
    ext.size = path.stat().st_size
    if checksum:
        ext.checksum = multihash_sha256(path)


def _top_level_type(dtype: str) -> str:
    """Return the top-level DuckDB type name, dropping any nested declaration.

    DuckDB reports nested types in full (``STRUCT(a INTEGER, b VARCHAR, ...)``),
    which would embed kilobytes of type declaration in the collection JSON.
    """
    return str(dtype).split("(", 1)[0].strip().lower()


#: Descriptions of the crop name columns, the same in every dataset.
CROP_NAME_NOTES = {
    "crop:name": "the source's own name for crop:code, in its language",
    "crop:name_en": "English name for crop:code",
}


def add_table_columns(asset: pystac.Asset, path: Path, geometry_column: str | None = None) -> None:
    """Set ``table:columns`` (name, type) and ``table:row_count`` from a parquet file.

    Types are DuckDB's, lowercased. The geometry column is typed ``geometry``
    (DuckDB reports the WKB blob). Only the columns in ``CROP_NAME_NOTES`` get a
    description.
    """
    # Imported here: api.geo pulls geopandas and geoparquet-io into every assets import otherwise.
    import duckdb
    from pystac.extensions.table import Column, TableExtension

    from ftw_dataset_tools.api.geo import detect_geometry_column, sql_path

    path = Path(path)
    geometry_column = geometry_column or detect_geometry_column(path)
    # DESCRIBE does not accept a query parameter for read_parquet's argument, so
    # the path is escaped rather than bound.
    source = f"read_parquet('{sql_path(path)}')"
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        row_count = con.execute(f"SELECT count(*) FROM {source}").fetchone()[0]
    finally:
        con.close()

    columns = []
    for name, dtype, *_ in rows:
        column_type = "geometry" if name == geometry_column else _top_level_type(dtype)
        column = {"name": name, "type": column_type}
        if name in CROP_NAME_NOTES:
            column["description"] = CROP_NAME_NOTES[name]
        columns.append(Column(column))

    table = TableExtension.ext(asset, add_if_missing=True)
    table.columns = columns
    table.row_count = int(row_count)


def _spatial_resolution(transform: rasterio.Affine, crs: rasterio.crs.CRS | None) -> float:
    """Return the pixel size in metres, per the raster extension's ``spatial_resolution``.

    The transform's pixel size is in CRS units, which is degrees for a geographic
    CRS. Convert those to metres using the same factor as
    ``masks._grid_raster_geometry`` uses to go the other way. See the
    ``METRES_PER_DEGREE`` note above: the result is the longitudinal pixel size,
    which is what that grid geometry was built from.
    """
    pixel_size = abs(transform.a)
    if crs is not None and crs.is_geographic:
        pixel_size *= METRES_PER_DEGREE
    return round(pixel_size, 6)


def _band_nodata(value: float | int | None) -> float | int | str | None:
    """Return a JSON-safe nodata value, using the raster extension's ``"nan"`` string form."""
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return value


class MaskReadError(Exception):
    """A raster ftwd wrote cannot be read back, so the output on disk is corrupt.

    Carries ``path`` so the command layer can name the offending file.
    """

    def __init__(self, path: Path, message: str) -> None:
        super().__init__(message)
        self.path = path


def _projection_fields(src: rasterio.DatasetReader) -> dict:
    """The projection extension fields of an open raster's own grid.

    A CRS without an exact authority code gets a null ``proj:code`` and its WKT2, as
    the extension asks; a raster without a CRS gets only the null.
    """
    authority = src.crs.to_authority(confidence_threshold=100) if src.crs else None
    fields: dict = {"proj:code": ":".join(authority) if authority else None}
    if src.crs and not authority:
        fields["proj:wkt2"] = src.crs.to_wkt(version="WKT2_2019")
    fields["proj:bbox"] = list(src.bounds)
    fields["proj:shape"] = [src.height, src.width]
    fields["proj:transform"] = list(src.transform)[:6]
    return fields


def _add_projection(asset: pystac.Asset, fields: dict) -> None:
    """Set the projection fields, leaving out a ``proj:code`` the asset's item already gives."""
    ProjectionExtension.ext(asset, add_if_missing=True)
    shared = getattr(asset.owner, "properties", {})
    if "proj:code" in shared and shared["proj:code"] == fields["proj:code"]:
        fields = {key: value for key, value in fields.items() if key != "proj:code"}
        asset.extra_fields.pop("proj:code", None)
    asset.extra_fields.update(fields)


def share_projection_code(item: pystac.Item) -> None:
    """Move the assets' ``proj:code`` to the item's properties when they all agree on it.

    Assets added later leave it out too, unless theirs differs. The other fields stay on
    the assets: rasters of one chip can have different resolutions, and an item-level
    value would also be read as the remote scenes' and previews' own.
    """
    coded = [a.extra_fields for a in item.assets.values() if "proj:code" in a.extra_fields]
    if len({fields["proj:code"] for fields in coded}) != 1:
        return
    item.properties["proj:code"] = coded[0]["proj:code"]
    for fields in coded:
        del fields["proj:code"]


def _read_raster(path: Path) -> tuple[list[RasterBand], dict]:
    """Read a raster's per-band metadata and embedded statistics, and its projection fields."""
    with rasterio.open(path) as src:
        projection = _projection_fields(src)
        dtypes = list(src.dtypes)
        nodatas = list(src.nodatavals)
        resolution = _spatial_resolution(src.transform, src.crs)
        descriptions = list(src.descriptions)
        tags = [src.tags(i) for i in range(1, src.count + 1)]
        scales = list(src.scales)
        offsets = list(src.offsets)

    bands: list[RasterBand] = []
    for index, dtype in enumerate(dtypes, start=1):
        stats = band_stats_from_tags(tags[index - 1])
        statistics = None
        if stats is not None:
            statistics = Statistics.create(
                minimum=stats.minimum,
                maximum=stats.maximum,
                mean=stats.mean,
                stddev=stats.stddev,
                valid_percent=stats.valid_percent,
            )
        # Scale/offset only when the file declares a non-identity one (mosaic imagery).
        scale, offset = scales[index - 1], offsets[index - 1]
        has_scaling = (scale, offset) != (1.0, 0.0)
        band = RasterBand.create(
            nodata=_band_nodata(nodatas[index - 1]),
            data_type=DataType(dtype),
            spatial_resolution=resolution,
            statistics=statistics,
            scale=scale if has_scaling else None,
            offset=offset if has_scaling else None,
        )
        description = descriptions[index - 1]
        if description:
            band.properties["description"] = description
        bands.append(band)
    return bands, projection


def add_raster_bands(asset: pystac.Asset, path: Path) -> None:
    """Set ``raster:bands`` from the file's data types, nodata and embedded stats.

    The file's grid goes on the asset too, as projection extension fields: it is known
    from the same read, so describing it opens no raster again.

    An unreadable raster means the file ftwd wrote is corrupt - truncated by a
    killed run or a full disk - so this stays fatal rather than skipping the
    asset. The command layer turns ``MaskReadError`` into a plain message naming
    the file instead of a rasterio traceback.

    Raises:
        MaskReadError: The file cannot be opened or read as a raster.
    """
    path = Path(path)
    try:
        bands, projection = _read_raster(path)
    # RasterioIOError only subclasses RasterioError from rasterio 1.4; on the 1.3.x
    # that pyproject still permits it is a bare OSError, so name both.
    except (RasterioError, RasterioIOError) as err:
        raise MaskReadError(
            path,
            f"Could not read raster {path}: {err}. The file is missing or corrupt "
            "- delete it and re-run the stage that writes it.",
        ) from err

    RasterExtension.ext(asset, add_if_missing=True).bands = bands
    _add_projection(asset, projection)


def _class_title(name: str, description: str) -> str:
    """A class's title; presence-only 2-class masks keep 0 for boundary lines."""
    if description == PRESENCE_ONLY_LINE_DESCRIPTION:
        return "Field boundary line"
    return CLASS_TITLES[name]


def mask_class_list(
    mask_kind: str, background_value: int = 0, *, label_extent: bool = False
) -> list[dict] | None:
    """The ``classification:classes`` of a mask kind, or None for one without classes.

    ``mask_kind`` is a key of ``MASK_CLASSES`` or ``MASK_DESCRIPTIONS``; see
    ``add_mask_classification`` for ``background_value`` and ``label_extent``.
    """
    if mask_kind in MASK_DESCRIPTIONS:
        return None
    try:
        spec = MASK_CLASSES[mask_kind]
    except KeyError as err:
        raise ValueError(f"Unknown mask kind: {mask_kind}") from err
    colors = (
        {**LABEL_COLORS, "unknown": LABEL_EXTENT_UNKNOWN_COLOR} if label_extent else LABEL_COLORS
    )
    return [
        Classification.create(
            value=value,
            name=name,
            title=_class_title(name, description),
            description=description,
            color_hint=colors.get(name),
        ).to_dict()
        for value, name, description in _class_spec(mask_kind, spec, background_value, label_extent)
    ]


def add_mask_classification(
    asset: pystac.Asset, mask_kind: str, background_value: int = 0, *, label_extent: bool = False
) -> None:
    """Describe the classes of a mask asset, on the asset and on its first raster band.

    Portolan reads a single-band asset's class list from the asset itself, next to
    its nodata (PTL-CLS-005); the copy on ``raster:bands`` stays for older readers.

    ``mask_kind`` is a key of ``MASK_CLASSES`` or ``MASK_DESCRIPTIONS``.
    ``label_extent`` marks a dataset built with a label extent, whose semantic masks
    hold an ``unknown`` class (3) outside it alongside background 0; so does a
    presence-only ``background_value`` (3). The instance, DECODE boundary and DECODE
    distance masks of such a dataset carry an unknown value too (see
    ``MASK_DESCRIPTIONS_WITH_UNKNOWN``).
    Requires ``add_raster_bands`` to have run first.
    """
    raster = RasterExtension.ext(asset)
    bands = raster.bands or []
    if not bands:
        raise ValueError("add_raster_bands must be called before add_mask_classification")
    band = bands[0]

    classes = mask_class_list(mask_kind, background_value, label_extent=label_extent)
    if classes is None:
        unknown = label_extent or background_value == PRESENCE_ONLY_VALUE
        descriptions = MASK_DESCRIPTIONS_WITH_UNKNOWN if unknown else MASK_DESCRIPTIONS
        band.properties["description"] = descriptions[mask_kind]
        raster.bands = bands
        return

    ClassificationExtension.ext(band, add_if_missing=True).classes = [
        Classification(dict(c)) for c in classes
    ]
    asset.extra_fields["classification:classes"] = classes
    owner = asset.owner
    if owner is not None:
        ClassificationExtension.add_to(owner)
    raster.bands = bands
