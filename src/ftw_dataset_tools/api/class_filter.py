"""Data-plane helpers for applying a class filter to a fields file.

The :class:`~ftw_dataset_tools.api.config.ClassFilter` schema/validation lives in
``config.py``. This module holds the DuckDB/GeoParquet operations that need the
actual data: reading the distinct class values and writing the filtered fields
file (only the rows that count as field) that downstream stages consume.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from ftw_dataset_tools.api.config import ClassFilter, ClassFilterError
from ftw_dataset_tools.api.geo import (
    detect_geometry_column,
    ensure_spatial_loaded,
    sql_path,
    write_geoparquet,
)


def _safe_column(column: str) -> str:
    """Return a double-quoted identifier, rejecting embedded quotes."""
    if '"' in column:
        raise ClassFilterError(f"Invalid class filter column name: {column!r}")
    return f'"{column}"'


def resolve_column(fields_file: str | Path, class_filter: ClassFilter) -> str:
    """Return the filter's class column that actually exists in ``fields_file``.

    Tries the filter's primary column then its aliases, so one filter can be used
    across datasets that name the column differently (e.g. crop_code / crop:code).

    Raises:
        ClassFilterError: If none of the candidate columns are present.
    """
    fields_sql = sql_path(fields_file)
    conn = duckdb.connect(":memory:")
    try:
        columns = [
            row[0] for row in conn.execute(f"DESCRIBE SELECT * FROM '{fields_sql}'").fetchall()
        ]
    finally:
        conn.close()
    return class_filter.resolve_column(columns)


def class_sql(column: str, blank_column: str | None = None) -> str:
    """SQL for a row's class as text: ``column``, or ``blank_column`` where that is blank."""
    value = f"CAST({_safe_column(column)} AS VARCHAR)"
    if blank_column is None:
        return value
    other = f"CAST({_safe_column(blank_column)} AS VARCHAR)"
    return (
        f"CASE WHEN trim(coalesce({value}, '')) = '' "
        f"THEN coalesce(nullif(trim({other}), ''), {value}) ELSE {value} END"
    )


def get_distinct_classes(
    fields_file: str | Path, column: str, blank_column: str | None = None
) -> set[str | None]:
    """Return the distinct values of ``column`` in ``fields_file`` (as strings).

    Values are cast to VARCHAR so numeric crop codes and string labels are
    compared uniformly. A NULL in the column is returned as ``None``.

    Args:
        blank_column: Column to read instead where ``column`` is blank.

    Raises:
        ClassFilterError: If a column is not in the fields file.
    """
    value = class_sql(column, blank_column)
    fields_sql = sql_path(fields_file)
    conn = duckdb.connect(":memory:")
    try:
        columns = [
            row[0] for row in conn.execute(f"DESCRIBE SELECT * FROM '{fields_sql}'").fetchall()
        ]
        for name in (column, blank_column):
            if name is not None and name not in columns:
                raise ClassFilterError(
                    f"Class filter column '{name}' not found in fields file. "
                    f"Available columns: {sorted(columns)}"
                )
        rows = conn.execute(f"SELECT DISTINCT {value} FROM '{fields_sql}'").fetchall()
    finally:
        conn.close()
    return {row[0] for row in rows}


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def include_condition(class_filter: ClassFilter, column: str | None = None) -> str:
    """SQL condition that is true for the rows of the filter's ``include`` classes.

    Matching is on the class value cast to VARCHAR. With an empty ``include`` no row
    matches. ``max_area_ha`` is not applied; :func:`kept_condition` does that.

    Args:
        column: Class column; defaults to the filter's primary column.
    """
    if not class_filter.include:
        return "FALSE"
    literals = ", ".join(_literal(value) for value in class_filter.include)
    value = class_sql(column or class_filter.column, class_filter.blank_column)
    return f"({value}) IN ({literals})"


def kept_condition(
    fields_file: str | Path, class_filter: ClassFilter, column: str | None = None
) -> str:
    """SQL condition that is true for the rows of ``fields_file`` that count as field.

    The rows of the ``include`` classes, without those larger than their class's
    ``max_area_ha``.

    Raises:
        ClassFilterError: If areas are needed and the file's CRS has no metric unit.
    """
    condition = include_condition(class_filter, column)
    if not class_filter.max_area_ha:
        return condition
    from ftw_dataset_tools.api.field_width import FieldWidthError, measures

    path = Path(fields_file)
    try:
        area, _ = measures(path, detect_geometry_column(path) or "geometry")
    except FieldWidthError as err:
        raise ClassFilterError(str(err)) from err
    # CASE, so that only the limited classes' areas are computed.
    limits = " ".join(
        f"WHEN {_literal(name)} THEN {area} <= {hectares * 10_000!r}"
        for name, hectares in class_filter.max_area_ha.items()
    )
    value = class_sql(column or class_filter.column, class_filter.blank_column)
    return f"{condition} AND (CASE ({value}) {limits} ELSE TRUE END)"


def write_filtered_fields(
    fields_file: str | Path,
    output_path: str | Path,
    class_filter: ClassFilter,
    column: str | None = None,
) -> Path:
    """Write a fields file containing only the rows the filter counts as field.

    The geometry column and GeoParquet metadata are preserved via
    :func:`~ftw_dataset_tools.api.geo.write_geoparquet`. If ``include`` is empty,
    the result is an empty field set (everything is background).

    Args:
        column: Class column to filter on. Defaults to the filter's primary
            column; pass a resolved name (see :func:`resolve_column`) when the
            dataset uses a fallback name.
    """
    where = kept_condition(fields_file, class_filter, column)
    query = f"SELECT * FROM '{sql_path(fields_file)}' WHERE {where}"
    conn = duckdb.connect(":memory:")
    try:
        ensure_spatial_loaded(conn)
        return write_geoparquet(output_path, conn=conn, query=query)
    finally:
        conn.close()
