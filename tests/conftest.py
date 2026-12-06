"""Shared test fixtures for ftw-dataset-tools tests."""

import logging
import shutil
from collections.abc import Iterator
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

REPO_ROOT = Path(__file__).resolve().parent.parent

# Entries the tooling itself drops in the repo root during a run.
IGNORED_ROOT_ENTRIES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".coverage"}


def _repo_root_entries() -> set[str]:
    """Names directly under the repo root, excluding tooling artifacts."""
    return {entry.name for entry in REPO_ROOT.iterdir()} - IGNORED_ROOT_ENTRIES


@pytest.fixture(autouse=True)
def repo_root_stays_clean() -> Iterator[None]:
    """Fail any test that writes into the repository root.

    Several API entry points default ``output_dir`` to a path relative to the
    working directory (``api.dataset.create_dataset`` uses ``"./dataset"``), so a
    test that omits ``output_dir`` silently litters the checkout - and
    ``.gitignore`` hides the result from ``git status``. Pass an ``output_dir``
    under ``tmp_path`` instead.

    Anything the test created is removed before failing, so a stale directory
    cannot mask the next run.
    """
    before = _repo_root_entries()
    yield
    created = sorted(_repo_root_entries() - before)
    if not created:
        return
    for name in created:
        path = REPO_ROOT / name
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
    pytest.fail(
        "Test wrote into the repository root: "
        + ", ".join(created)
        + ". Pass an output path under tmp_path instead."
    )


@pytest.fixture(autouse=True)
def package_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Capture ftw_dataset_tools INFO+ records and drop any CLI handler a test installed."""
    from ftw_dataset_tools.commands.cli_logging import PACKAGE_LOGGER, ClickHandler

    caplog.set_level(logging.INFO, logger=PACKAGE_LOGGER)
    yield
    logger = logging.getLogger(PACKAGE_LOGGER)
    for handler in [h for h in logger.handlers if isinstance(h, ClickHandler)]:
        logger.removeHandler(handler)


@pytest.fixture
def sample_polygon() -> Polygon:
    """Create a simple polygon for testing."""
    return box(0, 0, 1, 1)


@pytest.fixture
def sample_geoparquet_4326(tmp_path: Path) -> Path:
    """Create a sample GeoParquet file in EPSG:4326."""
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3], "name": ["a", "b", "c"]},
        geometry=[box(0, 0, 1, 1), box(1, 1, 2, 2), box(2, 2, 3, 3)],
        crs="EPSG:4326",
    )
    path = tmp_path / "sample_4326.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_geoparquet_3035(tmp_path: Path) -> Path:
    """Create a sample GeoParquet file in EPSG:3035 (Europe)."""
    # Coordinates in EPSG:3035 (LAEA Europe) - approximate Lithuania area
    gdf = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(5150000, 3540000, 5160000, 3550000)],
        crs="EPSG:3035",
    )
    path = tmp_path / "sample_3035.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_fields_geoparquet(tmp_path: Path) -> Path:
    """Create a sample fields GeoParquet with polygons in EPSG:4326."""
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3, 4]},
        geometry=[
            box(10.0, 50.0, 10.01, 50.01),
            box(10.02, 50.0, 10.03, 50.01),
            box(10.0, 50.02, 10.01, 50.03),
            box(10.02, 50.02, 10.03, 50.03),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "fields.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_grid_geoparquet(tmp_path: Path) -> Path:
    """Create a sample grid GeoParquet with square cells in EPSG:4326."""
    gdf = gpd.GeoDataFrame(
        {"id": ["grid_001", "grid_002"]},
        geometry=[
            box(10.0, 50.0, 10.02, 50.02),
            box(10.02, 50.0, 10.04, 50.02),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "grid.parquet"
    gdf.to_parquet(path)
    return path


# UTM 32N easting/northing of the south-west corner of MGRS square 32UPE (near Hamburg).
PE_ORIGIN = (600_000, 5_900_000)


def utm_cell(easting: float, northing: float, epsg: int = 32632, size: float = 1000) -> Polygon:
    """The lon/lat polygon of the ``size`` m UTM square whose south-west corner is given.

    Its centroid's MGRS code is that of the square, so the grid keeps the code it is given.
    """
    from pyproj import Transformer

    to_lonlat = Transformer.from_crs(epsg, 4326, always_xy=True)
    corners = [(0, 0), (size, 0), (size, size), (0, size)]
    return Polygon([to_lonlat.transform(easting + dx, northing + dy) for dx, dy in corners])


def pe_cell(mgrs: str) -> Polygon:
    """The 1km cell of a ``32UPE<ee><nn>`` code."""
    e, n = int(mgrs[5:7]), int(mgrs[7:9])
    return utm_cell(PE_ORIGIN[0] + e * 1000, PE_ORIGIN[1] + n * 1000)


@pytest.fixture
def sample_mgrs_1km_geoparquet(tmp_path: Path) -> Path:
    """Create a sample MGRS 1km GeoParquet with a single GZD.

    Creates 4 1km cells in GZD 32U, kmSQ ID PE, forming a 2x2 block.
    """
    mgrs = ["32UPE0000", "32UPE0100", "32UPE0001", "32UPE0101"]
    gdf = gpd.GeoDataFrame(
        {
            "MGRS": mgrs,
            "GZD": ["32U", "32U", "32U", "32U"],
            "kmSQ_ID": ["PE", "PE", "PE", "PE"],
            "EASTING": [0, 1, 0, 1],
            "NORTHING": [0, 0, 1, 1],
        },
        geometry=[pe_cell(m) for m in mgrs],
        crs="EPSG:4326",
    )
    path = tmp_path / "mgrs_1km.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_mgrs_1km_minimal_geoparquet(tmp_path: Path) -> Path:
    """Create MGRS 1km GeoParquet with only required columns (MGRS, GZD, geometry)."""
    mgrs = ["32UPE0000", "32UPE0100", "32UPE0001", "32UPE0101"]
    gdf = gpd.GeoDataFrame(
        {"MGRS": mgrs, "GZD": ["32U", "32U", "32U", "32U"]},
        geometry=[pe_cell(m) for m in mgrs],
        crs="EPSG:4326",
    )
    path = tmp_path / "mgrs_1km_minimal.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_mgrs_multiple_gzd_geoparquet(tmp_path: Path) -> Path:
    """Create MGRS 1km GeoParquet with multiple GZDs (should cause error)."""
    gdf = gpd.GeoDataFrame(
        {
            "MGRS": ["32UPE0000", "33UPE0000"],
            "GZD": ["32U", "33U"],
        },
        geometry=[
            box(9.0, 48.0, 9.01, 48.01),
            box(15.0, 48.0, 15.01, 48.01),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "mgrs_multi_gzd.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_chips_with_coverage(tmp_path: Path) -> Path:
    """Create chips GeoParquet with grid_id, field_coverage_pct, geometry."""
    gdf = gpd.GeoDataFrame(
        {
            "id": ["grid_001", "grid_002", "grid_003"],
            "field_coverage_pct": [50.0, 25.0, 0.5],
        },
        geometry=[
            box(10.0, 50.0, 10.01, 50.01),
            box(10.01, 50.0, 10.02, 50.01),
            box(10.02, 50.0, 10.03, 50.01),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "chips_with_coverage.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_boundaries_geoparquet(tmp_path: Path) -> Path:
    """Create boundary polygons GeoParquet matching chip locations."""
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[
            box(10.0, 50.0, 10.005, 50.005),
            box(10.01, 50.0, 10.015, 50.005),
            box(10.02, 50.0, 10.025, 50.005),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "boundaries.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def sample_boundary_lines_geoparquet(tmp_path: Path) -> Path:
    """Create boundary lines GeoParquet from boundary polygons."""
    from shapely.geometry import LineString

    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[
            LineString([(10.0, 50.0), (10.005, 50.0), (10.005, 50.005)]),
            LineString([(10.01, 50.0), (10.015, 50.0), (10.015, 50.005)]),
            LineString([(10.02, 50.0), (10.025, 50.0), (10.025, 50.005)]),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "boundary_lines.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture(autouse=True)
def crop_calendar_warmup(monkeypatch: pytest.MonkeyPatch):
    """Stub the crop calendar warm-up that runs before imagery selection fans out.

    Selection warms the shared cache once on the calling thread so the workers
    never race the first-time download. That download is a few hundred megabytes,
    so every test gets a recording stub instead; tests that care assert on the
    returned mock, and the cache's own tests patch the download directly and are
    untouched by this.
    """
    from unittest.mock import MagicMock

    from ftw_dataset_tools.api.imagery import selection_workflow

    warmup = MagicMock(name="ensure_crop_calendar_exists")
    monkeypatch.setattr(selection_workflow, "ensure_crop_calendar_exists", warmup)
    return warmup


@pytest.fixture(autouse=True)
def stac_crop_calendar(monkeypatch: pytest.MonkeyPatch):
    """Keep STAC generation off the crop calendar download.

    Answers as the calendar does for an uncovered location (no season), so items
    keep the dataset extent; tests that want seasons set ``return_value``.
    """
    from unittest.mock import MagicMock

    from ftw_dataset_tools.api.imagery import crop_calendar

    lookup = MagicMock(name="get_crop_calendar_seasons", return_value={})
    monkeypatch.setattr(crop_calendar, "get_crop_calendar_seasons", lookup)
    return lookup
