"""Drop the field polygons narrower than a given width.

Some sources split strips off their parcels as records of their own: since 2023 the
Netherlands cuts buffer strips 0.5-3 m wide off parcels along ditches, with the
parcel's crop and nothing else to mark them. Strips that narrow get few or no instance
pixels in 2.5 m masks, but their outlines double the boundary line beside them.

:func:`drop_narrow_fields` drops each field whose width, taken as twice its area
over its perimeter (exact for a long strip, half the side of a square), is below
``min_width`` metres. The perimeter includes the rings of holes, which narrow a field
as much as its outline does. Lon/lat fields are measured on the WGS84 ellipsoid, projected
ones in their CRS's metres. A field without a perimeter (no geometry) stays.

DuckDB streams the measure over the file and returns only the dropped rows, and the
rest are copied one row group at a time, so a source with millions of fields stays
within a few GB.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ftw_dataset_tools.api.geo import detect_geometry_column, geoparquet_crs, sql_path
from ftw_dataset_tools.api.hidden_fields import connect, write_without_rows
from ftw_dataset_tools.api.logging_config import get_logger
from ftw_dataset_tools.api.masks import NARROW_FIELDS_METADATA_KEY

logger = get_logger(__name__)

#: Key of the Parquet key-value metadata recording what was dropped, read by the docs.
METADATA_KEY = NARROW_FIELDS_METADATA_KEY
_ID_COLUMN = "id"
_EXAMPLES = 5
_METRE_UNITS = frozenset({"metre", "meter", "m"})


class FieldWidthError(ValueError):
    """Raised when the fields' widths cannot be measured in metres."""


@dataclass
class NarrowFieldsResult:
    """What :func:`drop_narrow_fields` dropped."""

    rows_in: int = 0
    dropped: int = 0
    min_width: float = 0.0
    dropped_area_m2: float = 0.0
    dropped_ids: list[str] = field(default_factory=list)  # up to _EXAMPLES

    def summary(self) -> str:
        """One line for the log."""
        line = (
            f"Dropped {self.dropped:,} of {self.rows_in:,} fields narrower than "
            f"{self.min_width:g} m ({self.dropped_area_m2 / 1e4:,.1f} ha)"
        )
        if self.dropped_ids:
            line += f" (e.g. id {', '.join(self.dropped_ids)})"
        return line

    def record(self) -> dict:
        """What the fields file records under :data:`METADATA_KEY`."""
        return {
            "dropped": self.dropped,
            "min_width": self.min_width,
            "rows_in": self.rows_in,
            "dropped_area_m2": round(self.dropped_area_m2, 1),
        }


def recorded(path: Path | str) -> dict | None:
    """What :func:`drop_narrow_fields` recorded in ``path``, or None if it didn't write it."""
    metadata = pq.read_schema(path).metadata or {}
    raw = metadata.get(METADATA_KEY.encode())
    return json.loads(raw) if raw else None


def _measures(path: Path, geom_col: str) -> tuple[str, str]:
    """SQL for each field's area (m²) and perimeter (m) in ``path``'s CRS.

    Raises:
        FieldWidthError: If the CRS is projected in units other than metres.
    """
    crs = geoparquet_crs(path, geom_col)
    g = f'"{geom_col}"'
    if crs.is_geographic:
        # GeoParquet is lon/lat; DuckDB's spheroid functions read (lat, lon).
        flipped = f"ST_FlipCoordinates({g})"
        return f"ST_Area_Spheroid({flipped})", f"ST_Perimeter_Spheroid({flipped})"
    units = {axis.unit_name.lower() for axis in crs.axis_info}
    if not units or not units <= _METRE_UNITS:
        raise FieldWidthError(
            f"Cannot measure field widths in {path.name}: its CRS ({crs.name}) is in "
            f"{', '.join(sorted(units)) or 'unknown units'}, not metres"
        )
    return f"ST_Area({g})", f"ST_Perimeter({g})"


def find_narrow_fields(path: Path | str, *, min_width: float) -> tuple[np.ndarray, float]:
    """The sorted row numbers of the fields in ``path`` narrower than ``min_width`` metres.

    Also returns their summed area in m².

    Raises:
        FieldWidthError: If the CRS is projected in units other than metres.
    """
    path = Path(path)
    geom_col = detect_geometry_column(path) or "geometry"
    area, perimeter = _measures(path, geom_col)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".ftwd-width-") as spill:
        con = connect(Path(spill))
        try:
            found = con.execute(
                f"""SELECT row, area FROM (
                        SELECT file_row_number AS row, {area} AS area, {perimeter} AS perimeter
                        FROM read_parquet('{sql_path(path)}', file_row_number = true))
                    WHERE perimeter > 0 AND 2 * area / perimeter < ?
                    ORDER BY row""",
                [float(min_width)],
            ).fetchnumpy()
        finally:
            con.close()
    rows = np.asarray(found["row"], dtype=np.int64)
    return rows, float(np.nansum(np.asarray(found["area"], dtype=float)))


def drop_narrow_fields(src: Path | str, dst: Path | str, *, min_width: float) -> NarrowFieldsResult:
    """Write ``src`` to ``dst`` without the fields narrower than ``min_width`` metres.

    Every other row, its columns and the file metadata are kept in order; ``dst`` may
    be ``src``. ``dst`` records the count under :data:`METADATA_KEY` for the docs.

    Raises:
        FieldWidthError: If the CRS is projected in units other than metres.
    """
    src, dst = Path(src), Path(dst)
    rows, area = find_narrow_fields(src, min_width=min_width)
    result = NarrowFieldsResult(
        rows_in=pq.ParquetFile(src).metadata.num_rows,
        dropped=len(rows),
        min_width=float(min_width),
        dropped_area_m2=area,
        dropped_ids=_ids(src, rows[:_EXAMPLES].tolist()),
    )
    tmp = dst.with_name(f".{dst.name}.narrow.tmp")
    try:
        write_without_rows(src, tmp, rows, key=METADATA_KEY, record=result.record())
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    logger.info(result.summary())
    return result


def _ids(path: Path, rows: list[int]) -> list[str]:
    """The ids of the sorted ``rows``, reading only the row groups up to the last one."""
    if not rows or _ID_COLUMN not in pq.read_schema(path).names:
        return []
    ids, start = [], 0
    with pq.ParquetFile(path) as source:
        for i in range(source.num_row_groups):
            size = source.metadata.row_group(i).num_rows
            wanted = [r - start for r in rows if start <= r < start + size]
            if wanted:
                column = source.read_row_group(i, columns=[_ID_COLUMN]).column(0)
                ids += [str(column[r].as_py()) for r in wanted]
            start += size
            if start > rows[-1]:
                break
    return ids
