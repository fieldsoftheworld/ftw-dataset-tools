"""Administrative label extents from FAO GAUL 2024.

Wall-to-wall field registers stop at the border of the country, state or canton that
publishes them, while FTW's 2 km grid cells straddle those borders. Without an extent,
the unlabelled foreign or out-of-state half of a border chip rasterizes to background
(0), recording real fields across the border as "not a field".

``stages.masks.admin_extent`` names the dataset's administrative unit(s) in the same
GAUL 2024 notation ``background`` uses (``NLD``, ``gaul1:3946``, ``gaul2:1234``, plus
optional ``exclude`` units for uncovered islands or enclaves). In the ``chips`` stage
this module writes those units' unioned polygon parts, with the water next to them that
belongs to no unit, to ``<name>_admin_extent.parquet``
in ``EPSG:4326`` (default CRS84) with a ``bbox`` covering column, ready for
:mod:`ftw_dataset_tools.api.label_extent` and :mod:`ftw_dataset_tools.api.masks` to mark
pixels on other units' land as unknown across every mask type. The sea has no fields, so it
stays background: GAUL's outlines stop at the coast, and without the added water a coastal
chip's sea would be unknown.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import shapely

from ftw_dataset_tools.api.admin_names import GAUL_SOURCE
from ftw_dataset_tools.api.geo import (
    configure_source_coop_s3,
    ensure_spatial_loaded,
    sql_path,
)
from ftw_dataset_tools.api.label_extent import (
    LabelExtentChipsResult,
    LabelExtentError,
    apply_label_extent,
    load_label_extent,
)
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.source import SourceFetchError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import pandas as pd

    from ftw_dataset_tools.api.background import RegionUnits

logger = get_logger(__name__)

#: Parquet schema metadata key recording the units an admin-extent file was built from.
ADMIN_EXTENT_METADATA_KEY = "ftw:admin_extent"

#: Coordinate snapping grid in degrees (~1 cm), keeping outputs deterministic across PROJ/GEOS builds.
GRID_PRECISION = 1e-7

#: How far from the region, in degrees of latitude, water counts as part of the extent. More
#: than a chip's diagonal in longitude too, up to 80 degrees north.
WATER_MARGIN = 0.15
#: Water beside another unit's land and narrower than twice this is left out (about 220 m
#: north to south, and less east to west in the north): neighbouring countries' outlines may
#: not match, and the gaps between them are land.
WATER_MIN_HALF_WIDTH = 1e-3

_POLYGON_TYPE_ID = 3
_BY_COUNTRY_SUFFIX = "/by_country/*.parquet"

__all__ = [
    "ADMIN_EXTENT_METADATA_KEY",
    "EXTENT_AND_NAMES_ATTRIBUTION",
    "EXTENT_ATTRIBUTION",
    "GRID_PRECISION",
    "AdminExtentError",
    "AdminExtentResult",
    "AdminExtentSpec",
    "admin_extent_matches",
    "build_admin_extent",
    "parse_unit_args",
    "prepare_chips_for_extent",
]

EXTENT_ATTRIBUTION = (
    "FAO Global Administrative Unit Layers (GAUL) 2024, CC-BY-4.0 "
    "(source of the administrative label extent)"
)
EXTENT_AND_NAMES_ATTRIBUTION = (
    "FAO Global Administrative Unit Layers (GAUL) 2024, CC-BY-4.0 "
    "(source of the ftw:admin* properties and administrative label extent)"
)


class AdminExtentError(ValueError):
    """Raised when an administrative extent specification or GAUL lookup is invalid."""


@dataclass(frozen=True)
class AdminExtentSpec:
    """Validated GAUL 2024 unit specification for ``stages.masks.admin_extent``."""

    region: tuple[str, ...]
    exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        norm_region = _normalize_units(
            self.region, empty_msg="admin_extent needs at least one GAUL unit"
        )
        norm_exclude = _normalize_units(self.exclude) if self.exclude else ()
        overlap = [u for u in norm_exclude if u in set(norm_region)]
        if overlap and set(norm_exclude) >= set(norm_region):
            raise AdminExtentError("The excluded units cover the whole admin_extent region")
        object.__setattr__(self, "region", norm_region)
        object.__setattr__(self, "exclude", norm_exclude)

    @classmethod
    def from_config_value(
        cls, raw: Any, *, context: str = "stages.masks.admin_extent"
    ) -> AdminExtentSpec:
        """Parse a YAML list (``[NLD]``) or mapping (``{region: [PRT], exclude: [...]}``)."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, list | tuple):
            return cls(region=_string_items(raw, f"{context}"))
        if isinstance(raw, dict):
            unknown = sorted(set(raw) - {"region", "exclude"})
            if unknown:
                raise AdminExtentError(
                    f"Unknown key(s) in {context}: {', '.join(unknown)}. Allowed: region, exclude."
                )
            if "region" not in raw or raw["region"] is None:
                raise AdminExtentError(f"{context} mapping must specify 'region'")
            region = _string_items(raw["region"], f"{context}.region")
            exclude_raw = raw.get("exclude")
            exclude = (
                () if exclude_raw is None else _string_items(exclude_raw, f"{context}.exclude")
            )
            return cls(region=region, exclude=exclude)
        raise AdminExtentError(
            f"{context} must be a list of GAUL units (e.g. [NLD]) or a mapping with 'region' "
            f"(and optional 'exclude'), got {raw!r}"
        )

    def to_config_value(self) -> list[str] | dict[str, list[str]]:
        """Compact YAML-serializable representation."""
        if not self.exclude:
            return list(self.region)
        return {"region": list(self.region), "exclude": list(self.exclude)}

    def metadata_record(self, gaul_source: str | None = None) -> dict[str, Any]:
        """Canonical JSON metadata stored in the written Parquet schema."""
        return {
            "region": list(self.region),
            "exclude": list(self.exclude),
            "gaul_source": gaul_source or GAUL_SOURCE,
            "water": [WATER_MARGIN, WATER_MIN_HALF_WIDTH, "inlets"],
        }


@dataclass(frozen=True)
class AdminExtentResult:
    """Result of building or reusing an administrative label extent."""

    output_path: Path
    unit_count: int
    part_count: int
    reused: bool = False


def _string_items(raw: Any, context: str) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple):
        raise AdminExtentError(f"{context} must be a list of GAUL unit strings")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise AdminExtentError(f"{context} entries must be non-empty strings, got {item!r}")
        out.append(item.strip())
    return tuple(out)


def _parse_region_units(specs: Sequence[str]) -> RegionUnits:
    from ftw_dataset_tools.api.background import BackgroundError, RegionUnits

    try:
        return RegionUnits.parse(specs)
    except BackgroundError as err:
        raise AdminExtentError(str(err)) from err


def _normalize_units(specs: Sequence[str], *, empty_msg: str | None = None) -> tuple[str, ...]:
    if not specs:
        if empty_msg:
            raise AdminExtentError(empty_msg)
        return ()
    parsed = _parse_region_units(specs)
    labels = [
        *parsed.iso3,
        *(f"gaul1:{code}" for code in parsed.gaul1),
        *(f"gaul2:{code}" for code in parsed.gaul2),
    ]
    return tuple(labels)


def parse_unit_args(values: Sequence[str]) -> tuple[str, ...]:
    """Split repeatable comma-separated CLI unit flags into individual unit strings."""
    return tuple(unit.strip() for value in values for unit in value.split(",") if unit.strip())


def recorded_admin_extent(path: str | Path) -> dict[str, Any] | None:
    """Return the ``ftw:admin_extent`` metadata recorded on ``path``, or None."""
    import pyarrow.parquet as pq

    extent_path = Path(path)
    if not extent_path.is_file():
        return None
    try:
        raw = (pq.read_schema(extent_path).metadata or {}).get(ADMIN_EXTENT_METADATA_KEY.encode())
    except (OSError, ValueError):
        return None
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def admin_extent_matches(
    path: str | Path,
    spec: AdminExtentSpec,
    *,
    gaul_source: str | None = None,
) -> bool:
    """Whether ``path`` is a valid extent built for ``spec`` and ``gaul_source``."""
    extent_path = Path(path)
    if recorded_admin_extent(extent_path) != spec.metadata_record(gaul_source):
        return False
    try:
        load_label_extent(extent_path)
    except LabelExtentError:
        return False
    return True


def _source_sql(units: RegionUnits, gaul_source: str) -> str | None:
    """Fast per-country parquet list when filtering by ISO3 codes only, else None."""
    if not (units.iso3 and not units.gaul1 and not units.gaul2):
        return None
    if not gaul_source.endswith(_BY_COUNTRY_SUFFIX):
        return None
    base = gaul_source[: -len("*.parquet")]
    files = ", ".join(f"'{sql_path(f'{base}{iso}.parquet')}'" for iso in units.iso3)
    return f"[{files}]"


def _query_gaul_rows(
    con: duckdb.DuckDBPyConnection,
    units: RegionUnits,
    gaul_source: str,
) -> pd.DataFrame:
    fast_src = _source_sql(units, gaul_source)
    query = (
        "SELECT iso3_code, gaul1_code, gaul2_code, ST_AsWKB(geometry) AS wkb "
        "FROM read_parquet({src}) WHERE {where} "
        "ORDER BY iso3_code, gaul1_code, gaul2_code"
    )
    if fast_src is not None:
        try:
            return con.execute(query.format(src=fast_src, where=units.condition())).fetchdf()
        except (duckdb.IOException, duckdb.HTTPException):
            pass
    try:
        return con.execute(
            query.format(src=f"'{sql_path(gaul_source)}'", where=units.condition())
        ).fetchdf()
    except (duckdb.IOException, duckdb.HTTPException) as err:
        raise SourceFetchError(
            f"Could not read the GAUL admin boundaries ({gaul_source}): {err}"
        ) from err


def _kept_gaul_rows(
    con: duckdb.DuckDBPyConnection,
    spec: AdminExtentSpec,
    gaul_source: str,
) -> pd.DataFrame:
    units = _parse_region_units(spec.region)
    rows = _query_gaul_rows(con, units, gaul_source)
    missing = units.missing(rows)
    if missing:
        raise AdminExtentError(f"No GAUL unit matches {', '.join(missing)}")
    if not spec.exclude:
        return rows
    exclude = _parse_region_units(spec.exclude)
    missing_exc = exclude.missing(rows)
    if missing_exc:
        raise AdminExtentError(
            f"Excluded units are not part of the region: {', '.join(missing_exc)}"
        )
    left_out = exclude.matches(rows)
    if left_out.all():
        raise AdminExtentError("The excluded units cover the whole admin_extent region")
    return rows[~left_out]


def _union(wkb_values: Sequence[bytes]) -> shapely.Geometry:
    """GAUL unit geometries as one geometry on a 1e-7 degree grid."""
    geoms = shapely.from_wkb([bytes(w) for w in wkb_values])
    valid = shapely.make_valid(shapely.force_2d(geoms))
    return shapely.union_all(valid, grid_size=GRID_PRECISION)


def _nearby_water(
    con: duckdb.DuckDBPyConnection, region: shapely.Geometry, kept: pd.DataFrame, source: str
) -> shapely.Geometry:
    """The area within ``WATER_MARGIN`` of ``region`` that is on no GAUL unit's land.

    Units the spec excludes are land like any other country's, so they stay unknown.
    """
    # The margin's outer edge needs no detail, and buffering every vertex of a coast is slow.
    near = region.simplify(WATER_MARGIN / 30).buffer(WATER_MARGIN, quad_segs=2)
    boxes = " OR ".join(
        f"(b.xmax >= {x0} AND b.xmin <= {x1} AND b.ymax >= {y0} AND b.ymin <= {y1})"
        for x0, y0, x1, y1 in (part.bounds for part in shapely.get_parts(near))
    )
    columns = {r[0] for r in con.execute(f"DESCRIBE {_all_units(source)}").fetchall()}
    box = (
        "geometry_bbox"
        if "geometry_bbox" in columns
        else (
            "struct_pack(xmin := ST_XMin(geometry), ymin := ST_YMin(geometry), "
            "xmax := ST_XMax(geometry), ymax := ST_YMax(geometry))"
        )
    )
    try:
        rows = con.execute(
            f"SELECT gaul2_code, ST_AsWKB(geometry) AS wkb "
            f"FROM (SELECT *, {box} AS b FROM ({_all_units(source)})) WHERE {boxes}"
        ).fetchdf()
    except (duckdb.IOException, duckdb.HTTPException) as err:
        raise SourceFetchError(
            f"Could not read the GAUL admin boundaries ({source}): {err}"
        ) from err
    others = rows[~rows["gaul2_code"].isin(kept["gaul2_code"])]
    other_land = _union(others["wkb"].tolist())
    land = shapely.union_all([region, other_land], grid_size=GRID_PRECISION)
    water = shapely.difference(near, land, grid_size=GRID_PRECISION)
    wide = water.buffer(-WATER_MIN_HALF_WIDTH, quad_segs=2).buffer(
        2 * WATER_MIN_HALF_WIDTH, quad_segs=2
    )
    # Only a gap beside other land is left out: the region's own inlets are water however
    # narrow they are.
    narrow = _polygons(shapely.difference(water, wide, grid_size=GRID_PRECISION))
    shapely.prepare(other_land)
    gaps = narrow[shapely.dwithin(narrow, other_land, 2 * GRID_PRECISION)]
    return shapely.difference(water, shapely.union_all(gaps), grid_size=GRID_PRECISION)


def _all_units(source: str) -> str:
    return f"SELECT * FROM read_parquet('{sql_path(source)}')"


def _polygons(geometry: shapely.Geometry) -> np.ndarray:
    """The polygons of ``geometry``, without the points and lines an overlay can leave."""
    parts = shapely.get_parts(geometry)
    return parts[(shapely.get_type_id(parts) == _POLYGON_TYPE_ID) & (shapely.area(parts) > 0)]


def _polygon_wkbs(geometry: shapely.Geometry) -> list[bytes]:
    """The geometry's polygons as WKB, in an order that depends only on the shapes."""
    polygonal = _polygons(geometry)
    valid_parts = polygonal[shapely.is_valid(polygonal) & ~shapely.is_empty(polygonal)]
    wkbs = [
        (tuple(float(v) for v in part.bounds), float(part.area), shapely.to_wkb(part))
        for part in valid_parts
    ]
    wkbs.sort(key=lambda item: item[:3])
    return [wkb for _, _, wkb in wkbs]


def _write_extent_parquet(
    con: duckdb.DuckDBPyConnection,
    part_wkbs: list[bytes],
    out_path: Path,
    metadata: dict[str, Any],
) -> None:
    import geoparquet_io as gpio
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_path.with_suffix(".raw.parquet")
    tmp_bbox = out_path.with_suffix(".bbox.parquet")
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE _admin_parts (extent_id VARCHAR, wkb BLOB)")
        rows = [(f"part_{idx:04d}", wkb) for idx, wkb in enumerate(part_wkbs)]
        con.executemany("INSERT INTO _admin_parts VALUES (?, ?)", rows)
        con.execute(
            f"COPY (SELECT extent_id, ST_GeomFromWKB(wkb) AS geometry "
            f"FROM _admin_parts ORDER BY extent_id) "
            f"TO '{sql_path(tmp_raw)}' (FORMAT PARQUET, COMPRESSION zstd)"
        )
        gpio.read(str(tmp_raw)).add_bbox().write(str(tmp_bbox))
        table = pq.read_table(tmp_bbox)
        schema_meta = dict(table.schema.metadata or {})
        geo = json.loads(schema_meta[b"geo"])
        for column in geo.get("columns", {}).values():
            column.pop("crs", None)
        schema_meta[b"geo"] = json.dumps(geo).encode()
        schema_meta[ADMIN_EXTENT_METADATA_KEY.encode()] = json.dumps(
            metadata, sort_keys=True
        ).encode()
        pq.write_table(table.replace_schema_metadata(schema_meta), tmp_bbox, compression="zstd")
        tmp_bbox.replace(out_path)
    finally:
        tmp_raw.unlink(missing_ok=True)
        tmp_bbox.unlink(missing_ok=True)


def build_admin_extent(
    spec: AdminExtentSpec | Sequence[str] | dict[str, Any],
    output_path: str | Path,
    *,
    exclude: Sequence[str] = (),
    gaul_source: str | None = None,
    reuse: bool = True,
) -> AdminExtentResult:
    """Build (or reuse) an administrative label-extent GeoParquet from FAO GAUL 2024."""
    source = gaul_source or GAUL_SOURCE
    parsed = (
        spec
        if isinstance(spec, AdminExtentSpec)
        else (
            AdminExtentSpec.from_config_value(spec)
            if isinstance(spec, dict)
            else AdminExtentSpec(region=tuple(spec), exclude=tuple(exclude))
        )
    )
    out = Path(output_path).resolve()
    if reuse and admin_extent_matches(out, parsed, gaul_source=source):
        import pyarrow.parquet as pq

        part_count = pq.read_metadata(out).num_rows
        logger.info(f"Keeping {out.name}: matches admin_extent {', '.join(parsed.region)}")
        return AdminExtentResult(output_path=out, unit_count=0, part_count=part_count, reused=True)

    con = duckdb.connect(":memory:")
    ensure_spatial_loaded(con)
    if source.startswith("s3://"):
        configure_source_coop_s3(con)
    try:
        rows = _kept_gaul_rows(con, parsed, source)
        region = _union(rows["wkb"].tolist())
        water = _nearby_water(con, region, rows, source)
        part_wkbs = _polygon_wkbs(shapely.union_all([region, water], grid_size=GRID_PRECISION))
        if region.is_empty or not part_wkbs:
            raise AdminExtentError(
                f"admin_extent {', '.join(parsed.region)} produced no valid polygons"
            )
        _write_extent_parquet(con, part_wkbs, out, parsed.metadata_record(source))
    finally:
        con.close()

    load_label_extent(out)
    logger.info(
        f"Admin extent: unioned {len(rows):,} GAUL unit(s) into {len(part_wkbs):,} polygon part(s) "
        f"-> {out.name}"
    )
    return AdminExtentResult(
        output_path=out,
        unit_count=len(rows),
        part_count=len(part_wkbs),
        reused=False,
    )


def prepare_chips_for_extent(
    chips_file: str | Path,
    extent_file: str | Path,
    output_dir: str | Path,
    field_dataset: str,
) -> tuple[Path, LabelExtentChipsResult]:
    """Copy ``chips_file`` into ``output_dir`` (if distinct) and apply ``extent_file``."""
    src = Path(chips_file).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{field_dataset}_chips.parquet"
    if src != dst:
        shutil.copy2(src, dst)
    return dst, apply_label_extent(dst, extent_file)
