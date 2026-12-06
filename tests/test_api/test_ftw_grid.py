"""Tests for the ftw_grid API module."""

import logging
from pathlib import Path

import duckdb
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from tests.conftest import pe_cell, utm_cell


class TestInvalidKmSizeError:
    """Tests for InvalidKmSizeError exception."""

    def test_error_message_contains_valid_sizes(self) -> None:
        """Test error message lists valid km sizes."""
        from ftw_dataset_tools.api.ftw_grid import InvalidKmSizeError

        error = InvalidKmSizeError(3)
        message = str(error)
        assert "3" in message
        assert "1" in message
        assert "2" in message
        assert "5" in message


class TestMultipleGZDError:
    """Tests for MultipleGZDError exception."""

    def test_error_message_lists_gzds(self) -> None:
        """Test error message lists found GZDs."""
        from ftw_dataset_tools.api.ftw_grid import MultipleGZDError

        error = MultipleGZDError(3, ["32U", "33U", "34U"])
        message = str(error)
        assert "32U" in message
        assert "33U" in message
        assert "exactly one GZD" in message


class TestCreateFTWGridResult:
    """Tests for CreateFTWGridResult dataclass."""

    def test_dataclass_fields(self) -> None:
        """Test CreateFTWGridResult has expected fields."""
        from ftw_dataset_tools.api.ftw_grid import CreateFTWGridResult

        result = CreateFTWGridResult(
            output_path=Path("/tmp/output"),
            gzd="32U",
            km_size=2,
            total_cells=100,
            gzd_count=1,
        )
        assert result.output_path == Path("/tmp/output")
        assert result.gzd == "32U"
        assert result.km_size == 2


class TestCreateFTWGrid:
    """Tests for create_ftw_grid function."""

    def test_file_not_found(self) -> None:
        """Test FileNotFoundError for missing input."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        with pytest.raises(FileNotFoundError, match="Input path not found"):
            create_ftw_grid("/nonexistent/input.parquet")

    def test_invalid_km_size(self, tmp_path: Path) -> None:
        """Test InvalidKmSizeError for invalid km_size."""
        from ftw_dataset_tools.api.ftw_grid import InvalidKmSizeError, create_ftw_grid

        # Create dummy file
        input_file = tmp_path / "input.parquet"
        input_file.touch()

        with pytest.raises(InvalidKmSizeError):
            create_ftw_grid(input_file, km_size=3)

    def test_folder_input_requires_output_path(self, tmp_path: Path) -> None:
        """Test ValueError when folder input without output_path."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        input_dir = tmp_path / "input"
        input_dir.mkdir()

        with pytest.raises(ValueError, match="Output path is required"):
            create_ftw_grid(input_dir, output_path=None)

    def test_valid_km_sizes(self) -> None:
        """Test VALID_KM_SIZES contains expected values."""
        from ftw_dataset_tools.api.ftw_grid import VALID_KM_SIZES

        assert 1 in VALID_KM_SIZES
        assert 2 in VALID_KM_SIZES
        assert 5 in VALID_KM_SIZES
        assert 10 in VALID_KM_SIZES
        assert 3 not in VALID_KM_SIZES

    def test_multiple_gzd_error(self, sample_mgrs_multiple_gzd_geoparquet: Path) -> None:
        """Test MultipleGZDError when input has multiple GZDs."""
        from ftw_dataset_tools.api.ftw_grid import MultipleGZDError, create_ftw_grid

        with pytest.raises(MultipleGZDError) as exc_info:
            create_ftw_grid(sample_mgrs_multiple_gzd_geoparquet)
        assert exc_info.value.gzd_count == 2
        assert "32U" in exc_info.value.gzds
        assert "33U" in exc_info.value.gzds

    def test_create_ftw_grid_single_file(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path
    ) -> None:
        """Test create_ftw_grid with valid single GZD input."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        output_file = tmp_path / "ftw_output.parquet"
        result = create_ftw_grid(sample_mgrs_1km_geoparquet, output_file, km_size=2)

        assert result.output_path == output_file.resolve()
        assert result.gzd == "32U"
        assert result.km_size == 2
        assert result.total_cells >= 1
        assert result.gzd_count == 1
        assert output_file.exists()

    def test_create_ftw_grid_default_output_name(self, sample_mgrs_1km_geoparquet: Path) -> None:
        """Test default output filename is ftw_<gzd>.parquet."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        result = create_ftw_grid(sample_mgrs_1km_geoparquet, km_size=2)

        expected_name = "ftw_32U.parquet"
        assert result.output_path.name == expected_name
        # Cleanup
        if result.output_path.exists():
            result.output_path.unlink()

    def test_create_ftw_grid_logs_progress(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test progress is logged."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        output_file = tmp_path / "ftw_output.parquet"
        create_ftw_grid(sample_mgrs_1km_geoparquet, output_file, km_size=2)

        assert any("32U" in msg for msg in caplog.messages)
        assert any("Aggregation complete" in msg for msg in caplog.messages)

    def test_partitioned_per_file_progress_is_debug(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Per-file aggregation lines stay out of the default output for folder input."""
        import shutil

        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        input_dir = tmp_path / "input"
        input_dir.mkdir()
        shutil.copy(sample_mgrs_1km_geoparquet, input_dir / "part.parquet")

        caplog.set_level(logging.DEBUG, logger="ftw_dataset_tools")
        create_ftw_grid(input_dir, tmp_path / "out", km_size=2)

        aggregation = [r for r in caplog.records if "Aggregation complete" in r.message]
        assert aggregation
        assert all(r.levelname == "DEBUG" for r in aggregation)

    def test_create_ftw_grid_minimal_columns(
        self, sample_mgrs_1km_minimal_geoparquet: Path, tmp_path: Path
    ) -> None:
        """Test create_ftw_grid with only required columns (MGRS, GZD, geometry)."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        output_file = tmp_path / "ftw_output.parquet"
        result = create_ftw_grid(sample_mgrs_1km_minimal_geoparquet, output_file, km_size=2)

        assert result.output_path.exists()
        assert result.gzd == "32U"
        assert result.total_cells >= 1


class TestHelperFunctions:
    """Tests for ftw_grid helper functions."""

    def test_normalize_columns(self, sample_mgrs_1km_geoparquet: Path) -> None:
        """Test _normalize_columns returns lowercase to actual name mapping."""
        from ftw_dataset_tools.api.ftw_grid import _normalize_columns

        conn = duckdb.connect(":memory:")
        conn.execute("INSTALL spatial; LOAD spatial;")
        conn.execute(f"CREATE TABLE mgrs_1km AS SELECT * FROM '{sample_mgrs_1km_geoparquet}'")

        col_map = _normalize_columns(conn)
        conn.close()

        assert "mgrs" in col_map
        assert "gzd" in col_map
        assert col_map["mgrs"] == "MGRS"
        assert col_map["gzd"] == "GZD"

    def test_check_required_columns_all_present(self, sample_mgrs_1km_geoparquet: Path) -> None:
        """Test _check_required_columns returns empty list when all present."""
        from ftw_dataset_tools.api.ftw_grid import _check_required_columns, _normalize_columns

        conn = duckdb.connect(":memory:")
        conn.execute("INSTALL spatial; LOAD spatial;")
        conn.execute(f"CREATE TABLE mgrs_1km AS SELECT * FROM '{sample_mgrs_1km_geoparquet}'")

        col_map = _normalize_columns(conn)
        missing = _check_required_columns(col_map)
        conn.close()

        assert missing == []

    def test_check_required_columns_missing(self) -> None:
        """Test _check_required_columns returns missing column names."""
        from ftw_dataset_tools.api.ftw_grid import _check_required_columns

        col_map = {"mgrs": "MGRS", "other": "OTHER"}  # Missing "gzd"
        missing = _check_required_columns(col_map)

        assert "GZD" in missing

    def test_get_column_case_insensitive(self) -> None:
        """Test _get_column returns actual column name from lowercase key."""
        from ftw_dataset_tools.api.ftw_grid import _get_column

        col_map = {"mgrs": "MGRS", "gzd": "GZD", "kmsq_id": "kmSQ_ID"}

        assert _get_column(col_map, "MGRS") == "MGRS"
        assert _get_column(col_map, "gzd") == "GZD"
        assert _get_column(col_map, "KmSq_Id") == "kmSQ_ID"

    def test_get_column_fallback(self) -> None:
        """Test _get_column returns original name if not in map."""
        from ftw_dataset_tools.api.ftw_grid import _get_column

        col_map = {"mgrs": "MGRS"}

        assert _get_column(col_map, "unknown") == "unknown"


class TestMultipleGZDErrorMessages:
    """Additional tests for MultipleGZDError exception messages."""

    def test_error_message_lists_gzds(self) -> None:
        """Test error message lists found GZDs."""
        from ftw_dataset_tools.api.ftw_grid import MultipleGZDError

        error = MultipleGZDError(3, ["32U", "33U", "34U"])
        message = str(error)
        assert "32U" in message
        assert "33U" in message
        assert "exactly one GZD" in message

    def test_truncation_for_many_gzds(self) -> None:
        """Test error message truncates when more than 10 GZDs."""
        from ftw_dataset_tools.api.ftw_grid import MultipleGZDError

        gzds = [f"{i}U" for i in range(20)]
        error = MultipleGZDError(20, gzds)
        message = str(error)
        assert "20 total" in message


class TestCreateFTWGridPartitioned:
    """Tests for create_ftw_grid with partitioned input."""

    def test_empty_folder_raises_error(self, tmp_path: Path) -> None:
        """Test ValueError when input folder has no parquet files."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        input_dir = tmp_path / "empty_input"
        input_dir.mkdir()
        output_dir = tmp_path / "output"

        with pytest.raises(ValueError, match="No parquet files found"):
            create_ftw_grid(input_dir, output_dir)

    def test_partitioned_folder_with_single_file(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path
    ) -> None:
        """Test partitioned input with a single GZD file."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        # Create input folder with the sample file
        input_dir = tmp_path / "partitioned_input"
        input_dir.mkdir()
        import shutil

        shutil.copy(sample_mgrs_1km_geoparquet, input_dir / "32U.parquet")

        output_dir = tmp_path / "output"
        result = create_ftw_grid(input_dir, output_dir, km_size=2)

        assert result.output_path == output_dir
        assert result.gzd is None  # Multiple GZD mode
        assert result.gzd_count == 1
        assert result.total_cells >= 1
        # Check output structure
        assert (output_dir / "gzd=32U").exists()


class TestMissingRequiredColumns:
    """Tests for handling files with missing required columns."""

    def test_missing_mgrs_column(self, tmp_path: Path) -> None:
        """Test ValueError when MGRS column is missing."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        # Create file without MGRS column
        gdf = gpd.GeoDataFrame(
            {"GZD": ["32U"], "other": ["value"]},
            geometry=[box(9.0, 48.0, 9.01, 48.01)],
            crs="EPSG:4326",
        )
        input_file = tmp_path / "no_mgrs.parquet"
        gdf.to_parquet(input_file)

        with pytest.raises(ValueError, match=r"Missing required columns.*MGRS"):
            create_ftw_grid(input_file)

    def test_missing_gzd_column(self, tmp_path: Path) -> None:
        """Test ValueError when GZD column is missing."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        # Create file without GZD column
        gdf = gpd.GeoDataFrame(
            {"MGRS": ["32UPE0000"], "other": ["value"]},
            geometry=[box(9.0, 48.0, 9.01, 48.01)],
            crs="EPSG:4326",
        )
        input_file = tmp_path / "no_gzd.parquet"
        gdf.to_parquet(input_file)

        with pytest.raises(ValueError, match=r"Missing required columns.*GZD"):
            create_ftw_grid(input_file)


def _mgrs_cells(tmp_path: Path, mgrs: list[str], easting: list, northing: list) -> Path:
    """Write 1km cells in 32U PE laid out by their MGRS digits, with the given columns."""
    boxes = [pe_cell(m) if m[5:9].isdigit() else pe_cell("32UPE0000") for m in mgrs]
    gdf = gpd.GeoDataFrame(
        {
            "MGRS": mgrs,
            "GZD": ["32U"] * len(mgrs),
            "kmSQ_ID": ["PE"] * len(mgrs),
            "EASTING": pd.Series(easting, dtype="object"),
            "NORTHING": pd.Series(northing, dtype="object"),
        },
        geometry=boxes,
        crs="EPSG:4326",
    )
    path = tmp_path / "mgrs_1km.parquet"
    gdf.to_parquet(path)
    return path


def _read_grid(path: Path) -> list[tuple]:
    """(id, km2 in UTM 32N) per cell, reading the geometry back as WKB GeoParquet."""
    conn = duckdb.connect()
    conn.execute("INSTALL spatial; LOAD spatial;")
    return conn.execute(
        "SELECT id, round(ST_Area(ST_Transform(geometry, 'EPSG:4326', 'EPSG:32632', "
        f"always_xy := true)) / 1e6, 3) FROM '{path}' ORDER BY id"
    ).fetchall()


class TestCoordinateFallback:
    """Easting/northing come from the MGRS code where EASTING/NORTHING are empty."""

    MGRS = ("32UPE0000", "32UPE0100", "32UPE0001", "32UPE0101", "32UPE0200")

    def test_empty_columns_parse_mgrs(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _mgrs_cells(tmp_path, list(self.MGRS), [None] * 5, [None] * 5)
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        assert _read_grid(out) == [("ftw-32UPE0000", 4.0), ("ftw-32UPE0200", 1.0)]

    def test_partly_empty_columns_fill_from_mgrs(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _mgrs_cells(
            tmp_path, list(self.MGRS), ["0", None, "0", "1", None], ["0", None, "1", "1", None]
        )
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        assert _read_grid(out) == [("ftw-32UPE0000", 4.0), ("ftw-32UPE0200", 1.0)]

    def test_full_coordinate_format_with_gaps(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _mgrs_cells(
            tmp_path,
            list(self.MGRS),
            [None, "601000mE", "600000mE", None, "602000mE"],
            [None, "5900000mN", "5901000mN", None, "5900000mN"],
        )
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        assert _read_grid(out) == [("ftw-32UPE0000", 4.0), ("ftw-32UPE0200", 1.0)]

    def test_no_coordinates_anywhere_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSCoordinateError, create_ftw_grid

        src = _mgrs_cells(tmp_path, ["32UPE0000", "32UPE"], [None, None], [None, None])

        with pytest.raises(MGRSCoordinateError, match="32UPE") as exc_info:
            create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)
        assert exc_info.value.count == 1

    def test_partitioned_skips_file_without_coordinates(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        bad = tmp_path / "bad"
        bad.mkdir()
        _mgrs_cells(bad, ["32UPE"], [None], [None])
        with pytest.raises(ValueError, match="No files were successfully processed"):
            create_ftw_grid(bad, tmp_path / "out", km_size=2)

    def test_simple_format_falls_back_on_null_and_empty(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _mgrs_cells(
            tmp_path, list(self.MGRS), ["0", "", "0", None, "2"], ["0", "", "1", None, "0"]
        )
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        assert _read_grid(out) == [("ftw-32UPE0000", 4.0), ("ftw-32UPE0200", 1.0)]

    @pytest.mark.parametrize("bad", ["32UPE12345678", "32UPE-1-1", "32UPE 1 1", "32UPE+1+1"])
    def test_malformed_mgrs_codes_are_not_misread(self, tmp_path: Path, bad: str) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSCoordinateError, create_ftw_grid

        src = _mgrs_cells(tmp_path, ["32UPE0000", bad], [None, None], [None, None])

        with pytest.raises(MGRSCoordinateError) as exc_info:
            create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)
        assert exc_info.value.example == bad

    def test_out_of_range_columns_raise(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSCoordinateError, create_ftw_grid

        src = _mgrs_cells(tmp_path, ["32UPE0000"], ["120"], ["0"])

        with pytest.raises(MGRSCoordinateError):
            create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)

    def test_partitioned_writes_good_file_and_lists_bad_one(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        good, bad = tmp_path / "in" / "good", tmp_path / "in" / "bad"
        good.mkdir(parents=True)
        bad.mkdir()
        _mgrs_cells(good, list(self.MGRS), [None] * 5, [None] * 5)
        _mgrs_cells(bad, ["32UPE"], [None], [None])

        result = create_ftw_grid(tmp_path / "in", tmp_path / "out", km_size=2)

        assert result.gzd_count == 1
        assert result.skipped_files == [str(bad / "mgrs_1km.parquet")]
        assert _read_grid(tmp_path / "out" / "gzd=32U" / "ftw_32U.parquet") == [
            ("ftw-32UPE0000", 4.0),
            ("ftw-32UPE0200", 1.0),
        ]


class TestSquareFallback:
    """The 100km square and 10km code come from the MGRS code where their columns are empty."""

    @staticmethod
    def _cells(tmp_path: Path, kmsq: list, tenkm: list | None) -> Path:
        mgrs = ["32UPE5284", "32UPE5384"]
        cols = {"MGRS": mgrs, "GZD": ["32U", "32U"], "kmSQ_ID": pd.Series(kmsq, dtype="object")}
        if tenkm is not None:
            cols["MGRS_10km"] = pd.Series(tenkm, dtype="object")
        path = tmp_path / "mgrs_1km.parquet"
        gpd.GeoDataFrame(
            cols,
            geometry=[pe_cell(m) for m in mgrs],
            crs="EPSG:4326",
        ).to_parquet(path)
        return path

    @staticmethod
    def _ids_and_10km(path: Path) -> list[tuple]:
        conn = duckdb.connect()
        conn.execute("INSTALL spatial; LOAD spatial;")
        return conn.execute(f"SELECT id, mgrs_10km FROM '{path}' ORDER BY id").fetchall()

    def test_empty_square_and_10km_columns(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        out = tmp_path / "grid.parquet"
        create_ftw_grid(self._cells(tmp_path, [None, None], [None, None]), out, km_size=2)

        assert self._ids_and_10km(out) == [("ftw-32UPE5284", "32UPE58")]

    def test_10km_derived_without_column(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        out = tmp_path / "grid.parquet"
        create_ftw_grid(self._cells(tmp_path, ["PE", None], None), out, km_size=2)

        assert self._ids_and_10km(out) == [("ftw-32UPE5284", "32UPE58")]

    def test_10km_column_is_ignored(self, tmp_path: Path) -> None:
        """The source column drops leading zeros in some GZDs, so the code decides."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        out = tmp_path / "grid.parquet"
        create_ftw_grid(self._cells(tmp_path, ["PE", "PE"], ["32UPE54", "32UPE5"]), out, km_size=2)

        assert self._ids_and_10km(out) == [("ftw-32UPE5284", "32UPE58")]

    def test_bad_square_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSCoordinateError, create_ftw_grid

        with pytest.raises(MGRSCoordinateError):
            create_ftw_grid(self._cells(tmp_path, ["P1", "PE"], None), tmp_path / "g.parquet")


class TestOutputGeometry:
    """Grid output stores WKB that readers can parse."""

    def test_single_file_output_reads_back(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path
    ) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        out = tmp_path / "grid.parquet"
        create_ftw_grid(sample_mgrs_1km_geoparquet, out, km_size=2)

        assert _read_grid(out) == [("ftw-32UPE0000", 4.0)]

    def test_partitioned_output_reads_back(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path
    ) -> None:
        import shutil

        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        input_dir = tmp_path / "input"
        input_dir.mkdir()
        shutil.copy(sample_mgrs_1km_geoparquet, input_dir / "32U.parquet")
        create_ftw_grid(input_dir, tmp_path / "out", km_size=2)

        assert _read_grid(tmp_path / "out" / "gzd=32U" / "ftw_32U.parquet") == [
            ("ftw-32UPE0000", 4.0)
        ]


# Rows of the Source Coop 1km MGRS grid (tge-labs/mgrs/gzd_partition), as published.
# 33C: one of the 33W cells filed under 33C (64.69N), and a real 33C cell.
SRC_33C = [
    (
        "33C",
        "33CWM6474",
        "WM",
        "564000mE",
        "7174000mN",
        "POLYGON ((16.36242213287511 64.68457067279826, 16.341468806939872 64.6847620530263, 16.341912524343513 64.69373276345624, 16.36287277595784 64.69354130678585, 16.36242213287511 64.68457067279826))",
    ),
    (
        "33C",
        "33CWM6574",
        "WM",
        "565000mE",
        "7174000mN",
        "POLYGON ((16.383375127859836 64.68437632840482, 16.36242213287511 64.68457067279826, 16.36287277595784 64.69354130678585, 16.383832696621653 64.69334688325205, 16.383375127859836 64.68437632840482))",
    ),
    (
        "33C",
        "33CWM0019",
        "WM",
        "500000mE",
        "1119000mN",
        "POLYGON ((15.051557547243021 -79.99474750069658, 14.999999999800139 -79.9947514703041, 14.999999999800139 -79.98579211831162, 15.051511900353887 -79.98578815230138, 15.051557547243021 -79.99474750069658))",
    ),
]
# 18K: the same code twice, once in 18K and once in 06K (filed under 18K), and a 06K cell
# clipped at the 150W zone edge.
SRC_18K_TA5050 = [
    (
        "18K",
        "18KTA5050",
        "TA",
        "250000mE",
        "7550000mN",
        "POLYGON ((-77.4141193497282 -22.13728368309546, -77.42380798804817 -22.137139995714165, -77.42365348811796 -22.128113696389903, -77.41396546673286 -22.128257319919328, -77.4141193497282 -22.13728368309546))",
    ),
    (
        "18K",
        "18KTA5050",
        "TA",
        "250000mE",
        "7550000mN",
        "POLYGON ((-149.41411934972817 -22.13728368309546, -149.42380798804817 -22.137139995714165, -149.42365348811796 -22.128113696389903, -149.41396546673286 -22.128257319919328, -149.41411934972817 -22.13728368309546))",
    ),
]
SRC_18K_SA8977 = (
    "18K",
    "18KSA8977",
    "SA",
    "189000mE",
    "7577000mN",
    "POLYGON ((-149.99983542816244 -21.883871864394962, -150.0000001192101 -21.883868861558653, -150.00000012010943 -21.88281302959757, -150.00000012010943 -21.88086002946676, -150.00000012010943 -21.87890703023521, -150.00000012010943 -21.876954029205024, -150.00000012010943 -21.87500004071927, -150.00000012010943 -21.874843163880882, -149.9996466568677 -21.874849605724705, -149.99983542816244 -21.883871864394962))",
)
# 03X: a sliver coded 03XVA9900 that lies on the edge of 03XUA9900, 100km from the real
# 03XVA9900.
SRC_03X = [
    (
        "03X",
        "03XUA9900",
        "UA",
        "399000mE",
        "8000000mN",
        "POLYGON ((-167.9124923213635 72.07753652698909, -167.94156875029753 72.07710094395338, -167.94299102991206 72.08605431275629, -167.91390187287308 72.08649010983066, -167.9124923213635 72.07753652698909))",
    ),
    (
        "03X",
        "03XVA9900",
        "VA",
        "399000mE",
        "8000000mN",
        "POLYGON ((-167.9124923213635 72.07753652698909, -167.91390187287308 72.08649010983066, -167.91390059133917 72.08649012871643, -167.9124923213635 72.07753652698909))",
    ),
    (
        "03X",
        "03XVA9900",
        "VA",
        "499000mE",
        "8000000mN",
        "POLYGON ((-165.0000000001998 72.09922252519937, -165.029148845243 72.09922035513523, -165.02916296369978 72.10818552214408, -165.0000000001998 72.10818769310754, -165.0000000001998 72.09922252519937))",
    ),
]
# 21L: two of the 195 cells coded 21LYL5093 (with matching EASTING/NORTHING) that are
# really 21LYL0091 and 21LYL0191, their neighbours, and the real 21LYL5093.
SRC_21L = [
    (
        "21L",
        "21LYL0090",
        "YL",
        "700000mE",
        "9090000mN",
        "POLYGON ((-55.17529809942772 -8.228344361603035, -55.18437308984619 -8.22838548040562, -55.18441423832644 -8.219344595876407, -55.17533945295338 -8.219303522939242, -55.17529809942772 -8.228344361603035))",
    ),
    (
        "21L",
        "21LYL0190",
        "YL",
        "701000mE",
        "9090000mN",
        "POLYGON ((-55.16622315577399 -8.228303037754984, -55.17529809942772 -8.228344361603035, -55.17533945295338 -8.219303522939242, -55.16626471524438 -8.219262244956667, -55.16622315577399 -8.228303037754984))",
    ),
    (
        "21L",
        "21LYL5093",
        "YL",
        "750000mE",
        "9093000mN",
        "POLYGON ((-55.17533945295338 -8.219303522939242, -55.18441423832644 -8.219344595876407, -55.18445534004189 -8.210303707749915, -55.1753807597143 -8.21026267977885, -55.17533945295338 -8.219303522939242))",
    ),
    (
        "21L",
        "21LYL5093",
        "YL",
        "750000mE",
        "9093000mN",
        "POLYGON ((-55.16626471524438 -8.219262244956667, -55.17533945295338 -8.219303522939242, -55.1753807597143 -8.21026267977885, -55.16630622705071 -8.210221447661695, -55.16626471524438 -8.219262244956667))",
    ),
    (
        "21L",
        "21LYL5093",
        "YL",
        "750000mE",
        "9093000mN",
        "POLYGON ((-54.7217680643447 -8.198912687870234, -54.730839802814614 -8.198963865589917, -54.73089103899025 -8.18992553603465, -54.72181950466643 -8.1898744158716, -54.7217680643447 -8.198912687870234))",
    ),
]


def _write_source(path: Path, rows: list[tuple]) -> Path:
    """Write Source Coop style 1km rows (GZD, MGRS, kmSQ_ID, EASTING, NORTHING, WKT)."""
    import shapely

    path.parent.mkdir(parents=True, exist_ok=True)
    gzd, mgrs, kmsq, easting, northing, wkt = (list(c) for c in zip(*rows, strict=True))
    gpd.GeoDataFrame(
        {"EASTING": easting, "NORTHING": northing, "kmSQ_ID": kmsq, "GZD": gzd, "MGRS": mgrs},
        geometry=shapely.from_wkt(wkt),
        crs="EPSG:4326",
    ).to_parquet(path)
    return path


def _grid_cells(pattern: Path | str) -> dict[str, tuple]:
    """id -> (partition or None, gzd, mgrs_10km, geometry) of grid output file(s)."""
    import shapely

    conn = duckdb.connect()
    conn.execute("INSTALL spatial; LOAD spatial;")
    rows = conn.execute(
        "SELECT id, regexp_extract(filename, 'gzd=([^/]+)/', 1), gzd, mgrs_10km, "
        f"ST_AsWKB(geometry) FROM read_parquet('{pattern}', filename = true)"
    ).fetchall()
    return {r[0]: (r[1] or None, r[2], r[3], shapely.from_wkb(bytes(r[4]))) for r in rows}


def _union(*rows: tuple):
    import shapely

    return shapely.union_all(shapely.from_wkt([r[-1] for r in rows]))


class TestTrueGZD:
    """Each 1km cell goes to the GZD its geometry lies in, not the one it is labelled with."""

    def test_mislabelled_cells_move_to_their_gzd(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        _write_source(tmp_path / "in" / "GZD=33C" / "mgrs_33C.parquet", SRC_33C)

        result = create_ftw_grid(tmp_path / "in", tmp_path / "out", km_size=2)

        cells = _grid_cells(tmp_path / "out" / "*" / "*.parquet")
        assert sorted(cells) == ["ftw-33CWM0018", "ftw-33WWM6474"]
        part, gzd, tenkm, geom = cells["ftw-33WWM6474"]
        assert (part, gzd, tenkm) == ("33W", "33W", "33WWM67")
        assert geom.geom_type == "Polygon"
        assert geom.equals(_union(*SRC_33C[:2]))
        assert cells["ftw-33CWM0018"][:3] == ("33C", "33C", "33CWM01")
        assert result.gzd_count == 2

    def test_moves_are_logged(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _write_source(tmp_path / "mgrs_33C.parquet", SRC_33C)
        create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)

        assert "Moved 2 1km cells labelled 33C to 33W, where they lie" in caplog.messages

    def test_same_code_in_two_places_gives_two_cells(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _write_source(tmp_path / "mgrs_18K.parquet", SRC_18K_TA5050)
        out = tmp_path / "grid.parquet"
        result = create_ftw_grid(src, out, km_size=2)

        cells = _grid_cells(out)
        assert sorted(cells) == ["ftw-06KTA5050", "ftw-18KTA5050"]
        for cell_id, row in zip(["ftw-18KTA5050", "ftw-06KTA5050"], SRC_18K_TA5050, strict=True):
            _, gzd, _, geom = cells[cell_id]
            assert gzd == cell_id[4:7]
            assert geom.geom_type == "Polygon"
            assert geom.equals(_union(row))
        assert result.gzd == "18K"

    def test_zone_shift(self, tmp_path: Path) -> None:
        """18KSA8977 at 150W lies in zone 6, so it is 06KSA8977."""
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _write_source(tmp_path / "mgrs_18K.parquet", [SRC_18K_SA8977])
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        cells = _grid_cells(out)
        assert list(cells) == ["ftw-06KSA8876"]
        assert cells["ftw-06KSA8876"][1:3] == ("06K", "06KSA87")

    def test_partitions_collect_cells_across_files(self, tmp_path: Path) -> None:
        """The 18K file feeds gzd=06K and gzd=18K; gzd=06K also takes the 06K file."""
        from shapely import union_all

        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        _write_source(
            tmp_path / "in" / "GZD=18K" / "mgrs_18K.parquet", [*SRC_18K_TA5050, SRC_18K_SA8977]
        )
        ta5150 = utm_cell(251_000, 7_550_000, epsg=32706)
        gpd.GeoDataFrame(
            {"GZD": ["06K"], "MGRS": ["06KTA5150"], "kmSQ_ID": ["TA"]},
            geometry=[ta5150],
            crs="EPSG:4326",
        ).to_parquet(tmp_path / "in" / "GZD=06K.parquet")

        result = create_ftw_grid(tmp_path / "in", tmp_path / "out", km_size=2)

        cells = _grid_cells(tmp_path / "out" / "*" / "*.parquet")
        assert {i: c[0] for i, c in cells.items()} == {
            "ftw-06KSA8876": "06K",
            "ftw-06KTA5050": "06K",
            "ftw-18KTA5050": "18K",
        }
        merged = cells["ftw-06KTA5050"][3]
        assert merged.geom_type == "Polygon"
        assert merged.equals(union_all([_union(SRC_18K_TA5050[1]), ta5150]))
        assert result.gzd_count == 2
        assert result.skipped_files is None

    def test_unaffected_cells_are_byte_identical(self, tmp_path: Path) -> None:
        """Misplaced, sliver and miscoded rows leave the bytes of every other cell alone."""
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        _write_source(tmp_path / "a" / "21L.parquet", [*SRC_21L[:2], SRC_21L[4]])
        _write_source(tmp_path / "a" / "03X.parquet", [SRC_03X[0], SRC_03X[2]])
        _write_source(tmp_path / "b" / "21L.parquet", [*SRC_21L, SRC_18K_SA8977])
        _write_source(tmp_path / "b" / "03X.parquet", SRC_03X)
        for name in ("a", "b"):
            create_ftw_grid(tmp_path / name, tmp_path / f"out_{name}", km_size=2)

        def read(name: str, gzd: str):
            path = tmp_path / f"out_{name}" / f"gzd={gzd}" / f"ftw_{gzd}.parquet"
            table = pq.ParquetFile(path).read()
            # ftw-21LYL0090 gains the two recoded cells, so it is not unaffected.
            return table.filter(pc.field("id") != "ftw-21LYL0090")

        for gzd, n in (("21L", 1), ("03X", 2)):
            assert read("b", gzd).num_rows == n
            assert read("b", gzd).equals(read("a", gzd))
        assert (tmp_path / "out_b" / "gzd=06K").exists()


class TestSourceCodeFixes:
    """1km cells whose code is not that of their geometry are dropped or recoded."""

    def test_sliver_is_dropped(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _write_source(tmp_path / "mgrs_03X.parquet", SRC_03X)
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        cells = _grid_cells(out)
        assert sorted(cells) == ["ftw-03XUA9800", "ftw-03XVA9800"]
        assert cells["ftw-03XUA9800"][3].equals(_union(SRC_03X[0]))
        assert cells["ftw-03XVA9800"][3].equals(_union(SRC_03X[2]))
        assert any(
            m.startswith("Dropped 1 1km slivers in 03X") and "left out of the grid" in m
            for m in caplog.messages
        )

    def test_miscoded_cells_are_recoded(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        src = _write_source(tmp_path / "mgrs_21L.parquet", SRC_21L)
        out = tmp_path / "grid.parquet"
        create_ftw_grid(src, out, km_size=2)

        cells = _grid_cells(out)
        assert sorted(cells) == ["ftw-21LYL0090", "ftw-21LYL5092"]
        assert cells["ftw-21LYL0090"][3].geom_type == "Polygon"
        assert cells["ftw-21LYL0090"][3].equals(_union(*SRC_21L[:4]))
        assert cells["ftw-21LYL5092"][3].equals(_union(SRC_21L[4]))
        assert any(
            m.startswith("Recoded 2 1km cells in 21L") and "21LYL5093 -> 21LYL0" in m
            for m in caplog.messages
        )

    def test_rows_renumbered_between_statements_get_their_own_fix(self, tmp_path: Path) -> None:
        """Slivers dropped and cells recoded in one pass stay matched to the right rows.

        A checkpoint after a delete can renumber rowids between two statements.
        """
        from ftw_dataset_tools.api.ftw_grid import (
            _fix_source_cells,
            _normalize_columns,
            _source_columns,
        )

        class Renumbering:
            def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
                self._conn = conn

            def __getattr__(self, name: str) -> object:
                return getattr(self._conn, name)

            def execute(self, query: str, *args: object) -> duckdb.DuckDBPyConnection:
                result = self._conn.execute(query, *args)
                if query.lstrip().upper().startswith(("UPDATE MGRS_1KM", "DELETE FROM MGRS_1KM")):
                    self._conn.execute(
                        "CREATE OR REPLACE TABLE mgrs_1km AS "
                        "SELECT * FROM mgrs_1km ORDER BY rowid DESC"
                    )
                return result

        src = _write_source(tmp_path / "src.parquet", [*SRC_03X, *SRC_21L])

        def fixed(wrap: bool) -> list[tuple]:
            conn = duckdb.connect()
            conn.execute("INSTALL spatial; LOAD spatial;")
            conn.execute(f"CREATE TABLE mgrs_1km AS SELECT * FROM '{src}'")
            cols = _source_columns(_normalize_columns(conn))
            _fix_source_cells(Renumbering(conn) if wrap else conn, *cols)
            rows = conn.execute(
                "SELECT * EXCLUDE (geometry), ST_AsText(geometry) FROM mgrs_1km"
            ).fetchall()
            conn.close()
            return sorted(rows, key=str)

        plain = fixed(wrap=False)
        assert len(plain) == len(SRC_03X) + len(SRC_21L) - 1  # one sliver dropped
        assert fixed(wrap=True) == plain

    def test_matching_codes_log_nothing(
        self, sample_mgrs_1km_geoparquet: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        create_ftw_grid(sample_mgrs_1km_geoparquet, tmp_path / "grid.parquet", km_size=2)

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestCellCheck:
    """A grid cell that isn't one polygon of about km_size stops the build."""

    @staticmethod
    def _oversized(path: Path) -> Path:
        """A 5km cell around 32UPE0000 (its centroid is in that cell, so its code matches)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame(
            {"GZD": ["32U", "32U"], "MGRS": ["32UPE0000", "32UPE0300"]},
            geometry=[utm_cell(598_000, 5_898_000, size=5000), pe_cell("32UPE0300")],
            crs="EPSG:4326",
        ).to_parquet(path)
        return path

    def test_oversized_cell_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import GridCellError, create_ftw_grid

        with pytest.raises(GridCellError, match="ftw-32UPE0000") as exc_info:
            create_ftw_grid(self._oversized(tmp_path / "m.parquet"), tmp_path / "g.parquet")
        assert exc_info.value.count == 1

    def test_two_part_cell_raises(self, tmp_path: Path) -> None:
        from shapely.geometry import MultiPolygon

        from ftw_dataset_tools.api.ftw_grid import GridCellError, create_ftw_grid

        src = tmp_path / "m.parquet"
        gpd.GeoDataFrame(
            {"GZD": ["32U"], "MGRS": ["32UPE0000"]},
            geometry=[MultiPolygon([pe_cell("32UPE0000"), box(10.0, 53.0, 10.001, 53.001)])],
            crs="EPSG:4326",
        ).to_parquet(src)

        with pytest.raises(GridCellError, match="ftw-32UPE0000"):
            create_ftw_grid(src, tmp_path / "g.parquet")

    def test_partitioned_build_stops(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import GridCellError, create_ftw_grid

        self._oversized(tmp_path / "in" / "32U.parquet")

        with pytest.raises(GridCellError):
            create_ftw_grid(tmp_path / "in", tmp_path / "out")


class TestSliverGuard:
    """Only small rows are dropped as slivers; a full-size duplicate stops the build."""

    def test_full_size_miscoded_cell_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import GridCellError, create_ftw_grid

        src = tmp_path / "m.parquet"
        gpd.GeoDataFrame(
            {"GZD": ["32U", "32U"], "MGRS": ["32UPE0000", "32UPE0500"]},
            geometry=[pe_cell("32UPE0000"), pe_cell("32UPE0000")],
            crs="EPSG:4326",
        ).to_parquet(src)

        with pytest.raises(GridCellError, match="larger than a sliver") as exc_info:
            create_ftw_grid(src, tmp_path / "g.parquet")
        assert exc_info.value.examples == ["32UPE0500 -> 32UPE0000"]


class TestColumnsMatchCode:
    """Ids come from the columns where filled, so they must agree with the code."""

    def test_easting_column_disagreeing_with_code_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSColumnMismatchError, create_ftw_grid

        src = _mgrs_cells(tmp_path, ["32UPE0000", "32UPE0100"], ["0", "3"], ["0", "0"])

        with pytest.raises(MGRSColumnMismatchError) as exc_info:
            create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)
        assert (exc_info.value.count, exc_info.value.example) == (1, "32UPE0100")

    def test_full_format_northing_disagreeing_with_code_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSColumnMismatchError, create_ftw_grid

        src = _mgrs_cells(tmp_path, ["32UPE0001"], ["600000mE"], ["5902000mN"])

        with pytest.raises(MGRSColumnMismatchError):
            create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)

    def test_square_column_disagreeing_with_code_raises(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import MGRSColumnMismatchError, create_ftw_grid

        src = TestSquareFallback._cells(tmp_path, ["PF", "PE"], None)

        with pytest.raises(MGRSColumnMismatchError, match="32UPE5284"):
            create_ftw_grid(src, tmp_path / "grid.parquet", km_size=2)


class TestMixedBboxInputs:
    """A partition fed by files with and without a bbox column gets a bbox for every cell."""

    def test_bbox_filled_when_only_some_files_have_it(self, tmp_path: Path) -> None:
        from ftw_dataset_tools.api.ftw_grid import create_ftw_grid

        (tmp_path / "in").mkdir()
        for name, code, covering in (("a", "32UPE0000", True), ("b", "32UPE0200", False)):
            gpd.GeoDataFrame(
                {"GZD": ["32U"], "MGRS": [code]}, geometry=[pe_cell(code)], crs="EPSG:4326"
            ).to_parquet(tmp_path / "in" / f"{name}.parquet", write_covering_bbox=covering)

        create_ftw_grid(tmp_path / "in", tmp_path / "out", km_size=2)

        conn = duckdb.connect()
        rows = conn.execute(
            "SELECT id, bbox.xmin IS NOT NULL FROM read_parquet("
            f"'{tmp_path / 'out' / 'gzd=32U' / 'ftw_32U.parquet'}') ORDER BY id"
        ).fetchall()
        assert rows == [("ftw-32UPE0000", True), ("ftw-32UPE0200", True)]


def _point_code(lon: float, lat: float) -> str:
    """The GZD, 100km square and 1km digits ftwd computes for a point."""
    from ftw_dataset_tools.api.ftw_grid import _square_code_sql, _true_gzd_sql, _zone_sql

    zone = _zone_sql("lon", "lat")
    epsg = f"'EPSG:' || CAST((CASE WHEN lat < 0 THEN 32700 ELSE 32600 END) + {zone} AS VARCHAR)"
    conn = duckdb.connect()
    conn.execute("INSTALL spatial; LOAD spatial;")
    return conn.execute(
        f"""SELECT {_true_gzd_sql("NULL::VARCHAR", "lon", "lat")} || {
            _square_code_sql(zone, "ST_X(p)", "ST_Y(p)")
        } FROM (
            SELECT lon, lat,
                ST_Transform(ST_Point(lon, lat), 'EPSG:4326', {epsg}, always_xy := true) AS p
            FROM (SELECT ?::DOUBLE AS lon, ?::DOUBLE AS lat)
        )""",
        [lon, lat],
    ).fetchone()[0]


class TestZonesAndBands:
    """GZDs, squares and digits of points, including the 32V and 31X-37X exceptions."""

    @pytest.mark.parametrize(
        ("lon", "lat", "gzd"),
        [
            (2.0, 60.0, "31V"),  # west of the 32V widening
            (3.0, 60.0, "32V"),  # 32V starts at 3E
            (11.99, 63.99, "32V"),
            (12.0, 60.0, "33V"),
            (5.0, 64.0, "31W"),  # the 32V widening stops at 64N
            (5.0, 72.0, "31X"),  # 31X: 0-9E
            (8.99, 80.0, "31X"),
            (9.0, 80.0, "33X"),  # 33X: 9-21E (no 32X)
            (20.99, 80.0, "33X"),
            (21.0, 80.0, "35X"),  # 35X: 21-33E
            (33.0, 80.0, "37X"),  # 37X: 33-42E
            (41.99, 80.0, "37X"),
            (42.0, 80.0, "38X"),
            (15.0, 71.99, "33W"),  # band W ends at 72N
            (15.0, 84.0, "33X"),  # X runs to 84N
            (15.0, 0.0, "33N"),
            (15.0, -0.0001, "33M"),
            (15.0, -80.0, "33C"),
            (-180.0, 10.0, "01P"),
            (179.99, 10.0, "60P"),
        ],
    )
    def test_gzd(self, lon: float, lat: float, gzd: str) -> None:
        assert _point_code(lon, lat)[:3] == gzd

    @pytest.mark.parametrize(
        ("lon", "lat", "code"),
        [
            # Centroids of Source Coop rows whose code matches their geometry.
            (16.3522, 64.6892, "33WWM6474"),
            (-149.4189, -22.1327, "06KTA5050"),
            (-77.4189, -22.1327, "18KTA5050"),
            (-167.9277, 72.0818, "03XUA9900"),
            (-165.0146, 72.1037, "03XVA9900"),
            (-54.7263, -8.1944, "21LYL5093"),
            (-55.1799, -8.2238, "21LYL0090"),
        ],
    )
    def test_code(self, lon: float, lat: float, code: str) -> None:
        assert _point_code(lon, lat) == code
