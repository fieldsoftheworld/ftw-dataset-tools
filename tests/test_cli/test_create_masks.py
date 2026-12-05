"""Tests for the create-masks CLI command."""

import json
from pathlib import Path

import click
import geopandas as gpd
import pytest
from click.testing import CliRunner
from shapely.geometry import box

from ftw_dataset_tools.api.config import VALID_MASK_TYPES
from ftw_dataset_tools.cli import cli


@pytest.fixture
def chips_with_custom_columns(tmp_path: Path) -> Path:
    """Chips file whose id and geometry columns are not the defaults."""
    gdf = gpd.GeoDataFrame(
        {
            "cell_id": ["grid_001", "grid_002"],
            "field_coverage_pct": [50.0, 25.0],
        },
        geometry=[
            box(10.0, 50.0, 10.01, 50.01),
            box(10.01, 50.0, 10.02, 50.01),
        ],
        crs="EPSG:4326",
    ).rename_geometry("geom")
    path = tmp_path / "chips_custom_cols.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def boundaries_with_datetime(tmp_path: Path) -> Path:
    """Boundary polygons carrying a determination_datetime column."""
    import pandas as pd

    gdf = gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "determination_datetime": pd.to_datetime(["2021-06-01", "2021-07-01"]),
        },
        geometry=[
            box(10.0, 50.0, 10.005, 50.005),
            box(10.01, 50.0, 10.015, 50.005),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "boundaries_with_datetime.parquet"
    gdf.to_parquet(path)
    return path


@pytest.fixture
def boundaries_with_null_datetime(boundaries_with_datetime: Path, tmp_path: Path) -> Path:
    """Boundary polygons whose determination_datetime column is entirely NULL."""
    gdf = gpd.read_parquet(boundaries_with_datetime)
    gdf["determination_datetime"] = gdf["determination_datetime"].astype("datetime64[ns]")
    gdf.loc[:, "determination_datetime"] = None
    path = tmp_path / "boundaries_null_datetime.parquet"
    gdf.to_parquet(path)
    return path


def _create_masks_args(
    chips: Path, boundaries: Path, lines: Path, output_dir: Path, *extra: str
) -> list[str]:
    return [
        "create-masks",
        str(chips),
        str(boundaries),
        str(lines),
        "--output-dir",
        str(output_dir),
        "--field-dataset",
        "test",
        "--mask-type",
        "semantic_2_class",
        "--min-coverage",
        "0.0",
        *extra,
    ]


class TestCreateMasksCommand:
    """Tests for create-masks command."""

    def test_min_coverage_defaults_to_one_percent(self) -> None:
        params = {p.name: p for p in cli.get_command(click.Context(cli), "create-masks").params}
        assert params["min_coverage"].default == 1.0

    def test_help(self) -> None:
        """Test --help works."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-masks", "--help"])
        assert result.exit_code == 0
        assert "CHIPS_FILE" in result.output

    def test_missing_arguments(self) -> None:
        """Test error for missing required arguments."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-masks"])
        assert result.exit_code != 0

    def test_valid_inputs(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """Test create-masks with valid input files."""
        output_dir = tmp_path / "masks"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(sample_chips_with_coverage),
                str(sample_boundaries_geoparquet),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(output_dir),
                "--field-dataset",
                "test",
                "--mask-type",
                "semantic_2_class",
                "--min-coverage",
                "0.0",
                "--year",
                "2024",
            ],
        )
        assert result.exit_code == 0
        assert output_dir.exists()
        # The command writes the pipeline's catalog, not just its directory shape.
        assert (output_dir / "collection.json").exists()

    def test_mask_type_option(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """Test --mask-type option with different values."""
        for mask_type in VALID_MASK_TYPES:
            output_dir = tmp_path / f"masks_{mask_type}"
            runner = CliRunner()
            result = runner.invoke(
                cli,
                [
                    "create-masks",
                    str(sample_chips_with_coverage),
                    str(sample_boundaries_geoparquet),
                    str(sample_boundary_lines_geoparquet),
                    "--output-dir",
                    str(output_dir),
                    "--field-dataset",
                    "test",
                    "--mask-type",
                    mask_type,
                    "--min-coverage",
                    "0.0",
                    "--year",
                    "2024",
                ],
            )
            assert result.exit_code == 0
            # grid_001 is not an FTW grid id, so it lands under the 'other' square.
            assert (
                output_dir / "chips" / "other" / "grid_001_2024" / f"grid_001_2024_{mask_type}.tif"
            ).exists()

    @pytest.mark.parametrize("flag", [(), ("--no-field-vectors",)])
    def test_field_outlines_beside_the_masks(
        self,
        flag: tuple[str, ...],
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "masks"
        args = _create_masks_args(
            sample_chips_with_coverage,
            sample_boundaries_geoparquet,
            sample_boundary_lines_geoparquet,
            out,
            "--year",
            "2024",
            *flag,
        )

        result = CliRunner().invoke(cli, args)

        assert result.exit_code == 0, result.output
        outlines = out / "chips" / "other" / "grid_001_2024" / "grid_001_2024_fields.parquet"
        assert outlines.is_file() is (not flag)
        item = json.loads(outlines.with_name("grid_001_2024.json").read_text())
        assert ("field_boundaries" in item["assets"]) is (not flag)

    def test_no_field_outlines_for_a_chip_not_in_the_table(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "masks"
        args = _create_masks_args(
            sample_chips_with_coverage,
            sample_boundaries_geoparquet,
            sample_boundary_lines_geoparquet,
            out,
            "--year",
            "2024",
        )
        assert CliRunner().invoke(cli, args).exit_code == 0
        chip = out / "chips" / "other" / "grid_001_2024"
        # An earlier run's chip the table no longer has, with its mask still on disk.
        stale = chip.with_name("grid_999_2024")
        stale.mkdir()
        mask = next(chip.glob("grid_001_2024_*.tif"))
        mask_copy = stale / mask.name.replace("grid_001", "grid_999")
        mask_copy.write_bytes(mask.read_bytes())

        result = CliRunner().invoke(cli, args)

        assert result.exit_code == 0, result.output
        assert (chip / "grid_001_2024_fields.parquet").is_file()
        assert not (stale / "grid_999_2024_fields.parquet").exists()
        assert "1 chip folder(s) not in the chips table" in result.output

    def test_boundary_width_reaches_the_masks(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        import rasterio

        out = tmp_path / "masks"
        args = _create_masks_args(
            sample_chips_with_coverage,
            sample_boundaries_geoparquet,
            sample_boundary_lines_geoparquet,
            out,
            "--year",
            "2024",
            "--resolution",
            "2.5",
            "--boundary-width",
            "10",
        )

        result = CliRunner().invoke(cli, args)

        assert result.exit_code == 0, result.output
        mask = out / "chips" / "other" / "grid_001_2024" / "grid_001_2024_semantic_2_class.tif"
        with rasterio.open(mask) as src:
            assert src.tags()["FTW_BOUNDARY_WIDTH_M"] == "10"

    def test_workers_help_documents_the_cap(self) -> None:
        """The default is the CPU count capped at 8, not half of the CPUs."""
        runner = CliRunner()
        result = runner.invoke(cli, ["create-masks", "--help"])
        assert result.exit_code == 0
        assert "capped at 8" in result.output
        assert "half of CPUs" not in result.output

    def test_skip_existing_reuses_masks_on_a_rerun(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """The standalone command supports the gap-filling rerun the pipeline has."""
        output_dir = tmp_path / "masks"
        args = [
            "create-masks",
            str(sample_chips_with_coverage),
            str(sample_boundaries_geoparquet),
            str(sample_boundary_lines_geoparquet),
            "--output-dir",
            str(output_dir),
            "--field-dataset",
            "test",
            "--mask-type",
            "semantic_2_class",
            "--min-coverage",
            "0.0",
            "--year",
            "2024",
        ]
        runner = CliRunner()
        first = runner.invoke(cli, args)
        assert first.exit_code == 0
        assert "Masks reused" not in first.output

        second = runner.invoke(cli, [*args, "--skip-existing"])
        assert second.exit_code == 0
        assert "Masks reused: 3" in second.output
        assert "Masks created: 0" in second.output

    def test_reports_worker_pool_restarts(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """A run degraded by repeated worker deaths must not look clean."""
        from ftw_dataset_tools.api import masks

        def fake_create_masks(**kwargs):
            kwargs["on_start"](1, 1, 1)
            return {
                masks.MaskType.SEMANTIC_2_CLASS: masks.CreateMasksResult(
                    masks_created=[],
                    masks_skipped=[],
                    field_dataset="test",
                    pool_restarts=3,
                )
            }

        monkeypatch.setattr(masks, "create_masks", fake_create_masks)

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(sample_chips_with_coverage),
                str(sample_boundaries_geoparquet),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(tmp_path / "masks"),
                "--field-dataset",
                "test",
                "--mask-type",
                "semantic_2_class",
                "--year",
                "2024",
            ],
        )
        assert result.exit_code == 0
        assert "Worker pool restarts: 3" in result.output

    def test_year_reaches_item_ids_and_filenames(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """--year has to fold into the item id, as create-dataset does."""
        output_dir = tmp_path / "masks"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(sample_chips_with_coverage),
                str(sample_boundaries_geoparquet),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(output_dir),
                "--field-dataset",
                "test",
                "--mask-type",
                "semantic_2_class",
                "--min-coverage",
                "0.0",
                "--year",
                "2024",
            ],
        )
        assert result.exit_code == 0
        chip_dir = output_dir / "chips" / "other" / "grid_001_2024"
        assert (chip_dir / "grid_001_2024_semantic_2_class.tif").exists()

    def test_writes_a_readable_stac_catalog(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """The output must be a catalog, not just the shape of one."""
        import json

        output_dir = tmp_path / "masks"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(sample_chips_with_coverage),
                str(sample_boundaries_geoparquet),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(output_dir),
                "--field-dataset",
                "test",
                "--mask-type",
                "semantic_2_class",
                "--min-coverage",
                "0.0",
                "--year",
                "2024",
            ],
        )
        assert result.exit_code == 0
        assert (output_dir / "collection.json").exists()
        assert (output_dir / "chips" / "other" / "catalog.json").exists()

        item_path = output_dir / "chips" / "other" / "grid_001_2024" / "grid_001_2024.json"
        assert item_path.exists()
        # The mask has to be registered as an asset, or nothing downstream finds it.
        item = json.loads(item_path.read_text())
        hrefs = [a["href"] for a in item["assets"].values()]
        assert any(h.endswith("grid_001_2024_semantic_2_class.tif") for h in hrefs)

    def test_missing_year_without_datetime_column_fails_fast(
        self,
        sample_chips_with_coverage: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """The temporal-extent error must arrive before a full mask run, not after."""
        output_dir = tmp_path / "masks"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(sample_chips_with_coverage),
                str(sample_boundaries_geoparquet),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(output_dir),
                "--field-dataset",
                "test",
                "--min-coverage",
                "0.0",
            ],
        )
        assert result.exit_code != 0
        assert "--year" in result.output
        # Nothing was rasterized before the check fired.
        assert not list(output_dir.rglob("*.tif"))

    def test_custom_grid_id_and_geometry_columns_reach_the_catalog(
        self,
        chips_with_custom_columns: Path,
        sample_boundaries_geoparquet: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """A non-default --grid-id-col must not break the catalog written at the end."""
        output_dir = tmp_path / "masks"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(chips_with_custom_columns),
                str(sample_boundaries_geoparquet),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(output_dir),
                "--field-dataset",
                "test",
                "--grid-id-col",
                "cell_id",
                "--mask-type",
                "semantic_2_class",
                "--min-coverage",
                "0.0",
                "--year",
                "2024",
            ],
        )
        assert result.exit_code == 0, result.output
        assert (output_dir / "collection.json").exists()
        item_path = output_dir / "chips" / "other" / "grid_001_2024" / "grid_001_2024.json"
        assert item_path.exists()

    def test_year_is_derived_from_the_datetime_column(
        self,
        sample_chips_with_coverage: Path,
        boundaries_with_datetime: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        """Without --year the year comes from determination_datetime, as the pipeline does."""
        output_dir = tmp_path / "masks"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "create-masks",
                str(sample_chips_with_coverage),
                str(boundaries_with_datetime),
                str(sample_boundary_lines_geoparquet),
                "--output-dir",
                str(output_dir),
                "--field-dataset",
                "test",
                "--mask-type",
                "semantic_2_class",
                "--min-coverage",
                "0.0",
            ],
        )
        assert result.exit_code == 0, result.output
        chip_dir = output_dir / "chips" / "other" / "grid_001_2021"
        assert (chip_dir / "grid_001_2021_semantic_2_class.tif").exists()
        assert (chip_dir / "grid_001_2021.json").exists()
        # The year-less layout the pipeline never writes must not appear.
        assert not (output_dir / "chips" / "other" / "grid_001").exists()

    def test_all_null_datetime_column_fails_fast(
        self,
        sample_chips_with_coverage: Path,
        boundaries_with_null_datetime: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        output_dir = tmp_path / "masks"
        args = _create_masks_args(
            sample_chips_with_coverage,
            boundaries_with_null_datetime,
            sample_boundary_lines_geoparquet,
            output_dir,
        )
        result = CliRunner().invoke(cli, args)
        assert result.exit_code != 0
        assert "no usable values" in result.output
        assert not list(output_dir.rglob("*.tif"))

    def test_all_null_datetime_column_with_year_succeeds(
        self,
        sample_chips_with_coverage: Path,
        boundaries_with_null_datetime: Path,
        sample_boundary_lines_geoparquet: Path,
        tmp_path: Path,
    ) -> None:
        output_dir = tmp_path / "masks"
        args = _create_masks_args(
            sample_chips_with_coverage,
            boundaries_with_null_datetime,
            sample_boundary_lines_geoparquet,
            output_dir,
            "--year",
            "2024",
        )
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert (output_dir / "collection.json").exists()
        assert (output_dir / "chips" / "other" / "grid_001_2024").exists()
