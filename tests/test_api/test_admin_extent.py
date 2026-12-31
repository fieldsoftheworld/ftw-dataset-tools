"""Tests for FAO GAUL 2024 administrative label extents (stages.masks.admin_extent)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from shapely.geometry import Point, box

from ftw_dataset_tools.api import admin_extent, admin_names, pipeline
from ftw_dataset_tools.api import config as config_module
from ftw_dataset_tools.api.admin_extent import (
    AdminExtentError,
    AdminExtentSpec,
    admin_extent_matches,
    build_admin_extent,
)
from ftw_dataset_tools.api.config import ConfigError, DatasetConfig
from ftw_dataset_tools.api.label_extent import (
    INSTANCE_UNKNOWN_VALUE,
    LABEL_EXTENT_COLUMN,
    OUTSIDE_EXTENT_VALUE,
    load_label_extent,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_gaul_fixture(base_dir: Path) -> str:
    """Write local by_country/*.parquet GAUL stand-ins for NLD (two provinces + island) and DEU."""
    by_country = base_dir / "by_country"
    by_country.mkdir(parents=True, exist_ok=True)

    # NLD: two touching mainland gaul2 units sharing x=6.005 (tests internal seam union)
    # plus an island in gaul1=9002 that tests `exclude`.
    nld = gpd.GeoDataFrame(
        {
            "iso3_code": ["NLD", "NLD", "NLD"],
            "gaul0_name": ["Netherlands", "Netherlands", "Netherlands"],
            "gaul1_code": [9001, 9001, 9002],
            "gaul1_name": ["Limburg", "Limburg", "Island"],
            "gaul2_code": [9101, 9102, 9201],
            "gaul2_name": ["West", "East", "Island"],
        },
        geometry=[
            box(5.95, 50.95, 6.005, 51.05),
            box(6.005, 50.95, 6.01, 51.05),
            box(4.50, 53.00, 4.55, 53.05),
        ],
        crs="EPSG:4326",
    )
    nld.to_parquet(by_country / "NLD.parquet")

    # DEU: adjacent NRW across x=6.01..6.10.
    deu = gpd.GeoDataFrame(
        {
            "iso3_code": ["DEU"],
            "gaul0_name": ["Germany"],
            "gaul1_code": [3465],
            "gaul1_name": ["Nordrhein-Westfalen"],
            "gaul2_code": [34651],
            "gaul2_name": ["Heinsberg"],
        },
        geometry=[box(6.01, 50.95, 6.10, 51.05)],
        crs="EPSG:4326",
    )
    deu.to_parquet(by_country / "DEU.parquet")
    return str(by_country / "*.parquet")


class TestAdminExtentSpec:
    """Parsing and validation of GAUL unit specifications."""

    def test_parses_list_and_normalizes_case(self) -> None:
        spec = AdminExtentSpec.from_config_value(["nld", "gaul1:3946", "NLD"])
        assert spec.region == ("NLD", "gaul1:3946")
        assert spec.exclude == ()
        assert spec.to_config_value() == ["NLD", "gaul1:3946"]

    def test_parses_mapping_with_exclude(self) -> None:
        spec = AdminExtentSpec.from_config_value(
            {"region": ["PRT"], "exclude": ["gaul1:3720", "gaul2:99"]}
        )
        assert spec.region == ("PRT",)
        assert spec.exclude == ("gaul1:3720", "gaul2:99")
        assert spec.to_config_value() == {
            "region": ["PRT"],
            "exclude": ["gaul1:3720", "gaul2:99"],
        }

    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            ([], "at least one GAUL unit"),
            (["Netherlands"], "not an ISO3 code"),
            (["gaul3:12"], "not an ISO3 code"),
            ([123], "non-empty strings"),
            ({"exclude": ["gaul1:1"]}, "must specify 'region'"),
            ({"region": ["NLD"], "extra": 1}, "Unknown key"),
            ({"region": ["NLD"], "exclude": ["NLD"]}, "cover the whole"),
            ("NLD", "must be a list"),
        ],
    )
    def test_rejects_invalid_values(self, bad: object, match: str) -> None:
        with pytest.raises(AdminExtentError, match=match):
            AdminExtentSpec.from_config_value(bad)


class TestAdminExtentConfig:
    """stages.masks.admin_extent in DatasetConfig."""

    def test_default_is_none_and_omitted_from_config_dict(self) -> None:
        cfg = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert cfg.stages.masks.admin_extent is None
        assert not cfg.stages.masks.has_extent
        assert "admin_extent" not in cfg.config_dict()["stages"]["masks"]

    def test_round_trips_list_and_mapping_in_config_dict(self) -> None:
        cfg_list = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": {"admin_extent": ["NLD"]}}}
        )
        assert cfg_list.stages.masks.has_extent
        assert cfg_list.config_dict()["stages"]["masks"]["admin_extent"] == ["NLD"]

        cfg_map = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {
                    "masks": {"admin_extent": {"region": ["PRT"], "exclude": ["gaul1:3720"]}}
                },
            }
        )
        assert cfg_map.config_dict()["stages"]["masks"]["admin_extent"] == {
            "region": ["PRT"],
            "exclude": ["gaul1:3720"],
        }

    def test_conflicts_with_label_extent_presence_only_and_background(self) -> None:
        with pytest.raises(ConfigError, match="alternatives"):
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "stages": {"masks": {"admin_extent": ["NLD"], "label_extent": "e.parquet"}},
                }
            )
        with pytest.raises(ConfigError, match="alternatives"):
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "stages": {"masks": {"admin_extent": ["NLD"], "presence_only": True}},
                }
            )
        with pytest.raises(ConfigError, match="background_cells"):
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "year": 2024,
                    "stages": {
                        "chips": {
                            "background_cells": "sel.parquet",
                            "min_coverage": 0,
                            "drop_border_chips": False,
                        },
                        "masks": {"admin_extent": ["NLD"], "field_vectors": False},
                    },
                }
            )


class TestBuildAdminExtent:
    """Building, unioning, caching and validating GAUL extents."""

    def test_unions_adjacent_units_and_excludes_subunits(self, tmp_path: Path) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        out = tmp_path / "nld_extent.parquet"

        res = build_admin_extent(["NLD"], out, exclude=["gaul1:9002"], gaul_source=gaul)
        assert res.unit_count == 2
        # Two adjacent mainland gaul2 units dissolve into a single seamless polygon.
        assert res.part_count == 1
        assert not res.reused
        assert load_label_extent(out).geom_col == "geometry"

        gdf = gpd.read_parquet(out)
        assert len(gdf) == 1
        # The units, and the water WATER_MARGIN around them up to Germany's side.
        margin = admin_extent.WATER_MARGIN
        assert gdf.geometry.iloc[0].bounds[0] == pytest.approx(5.95 - margin, abs=1e-6)
        assert gdf.geometry.iloc[0].covers(box(5.95, 50.95, 6.01, 51.05))

        # Re-running with the same spec reuses the file without re-querying.
        res2 = build_admin_extent(["NLD"], out, exclude=["gaul1:9002"], gaul_source=gaul)
        assert res2.reused
        assert res2.part_count == 1

        # Changing the spec invalidates the cached file and rebuilds.
        spec_all = AdminExtentSpec(region=("NLD",))
        assert not admin_extent_matches(out, spec_all, gaul_source=gaul)
        res3 = build_admin_extent(spec_all, out, gaul_source=gaul)
        assert not res3.reused
        assert res3.part_count == 2

    def test_deterministic_bytes_and_error_cases(self, tmp_path: Path) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        a = tmp_path / "a.parquet"
        b = tmp_path / "b.parquet"
        build_admin_extent(["NLD"], a, gaul_source=gaul)
        build_admin_extent(["NLD"], b, gaul_source=gaul)
        assert a.read_bytes() == b.read_bytes()

        with pytest.raises(AdminExtentError, match="No GAUL unit matches ZZZ"):
            build_admin_extent(["ZZZ"], tmp_path / "bad.parquet", gaul_source=gaul)

        with pytest.raises(AdminExtentError, match="not part of the region"):
            build_admin_extent(
                ["NLD"], tmp_path / "bad2.parquet", exclude=["gaul1:3465"], gaul_source=gaul
            )


def _area_at(extent: Path, x: float, y: float) -> bool:
    return bool(gpd.read_parquet(extent).contains(Point(x, y)).any())


class TestNearbyWater:
    """The sea stays background; other units' land doesn't."""

    def test_sea_is_inside_and_other_land_outside(self, tmp_path: Path) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        out = tmp_path / "nld.parquet"
        build_admin_extent(["NLD"], out, exclude=["gaul1:9002"], gaul_source=gaul)
        assert _area_at(out, 6.0, 51.0), "the region"
        assert _area_at(out, 5.9, 51.0), "water beside it"
        assert not _area_at(out, 6.05, 51.0), "Germany"
        assert not _area_at(out, 5.0, 51.0), "water far away"

    def test_an_excluded_unit_is_other_land(self, tmp_path: Path) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        out = tmp_path / "nld.parquet"
        build_admin_extent(["gaul1:9001"], out, exclude=["gaul2:9102"], gaul_source=gaul)
        assert not _area_at(out, 6.0075, 51.0)

    def test_a_gap_between_two_outlines_is_not_water(self, tmp_path: Path) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        deu = tmp_path / "gaul" / "by_country" / "DEU.parquet"
        shifted = gpd.read_parquet(deu)
        shifted["geometry"] = [box(6.011, 50.95, 6.10, 51.05)]  # 70 m from NLD's edge
        shifted.to_parquet(deu)
        out = tmp_path / "nld.parquet"
        build_admin_extent(["NLD"], out, gaul_source=gaul)
        assert not _area_at(out, 6.0105, 51.0)

    def test_a_narrow_inlet_of_the_region_is_water(self, tmp_path: Path) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        nld = tmp_path / "gaul" / "by_country" / "NLD.parquet"
        units = gpd.read_parquet(nld)
        inlet = box(5.90, 51.0, 5.98, 51.0005)  # 55 m wide, open to the sea in the west
        units.loc[0, "geometry"] = units.geometry[0].difference(inlet)
        units.to_parquet(nld)
        out = tmp_path / "nld.parquet"
        build_admin_extent(["NLD"], out, gaul_source=gaul)
        assert _area_at(out, 5.97, 51.00025)

    def test_drop_border_chips_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="drop_border_chips"):
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "stages": {
                        "chips": {"drop_border_chips": True},
                        "masks": {"admin_extent": ["NLD"]},
                    },
                }
            )


class TestBorderPoisoningPipelineFix:
    """End-to-end border chip regression test (e.g. Dutch/German border near Dusseldorf)."""

    def test_cross_border_chip_marks_foreign_side_unknown_instead_of_background(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gaul = _write_gaul_fixture(tmp_path / "gaul")
        monkeypatch.setattr(admin_extent, "GAUL_SOURCE", gaul)

        # Grid with two chips:
        # - border_chip [6.00, 50.99, 6.02, 51.01]: west half in NLD (6.00..6.01),
        #   east half in unlabelled DEU (6.01..6.02).
        # - foreign_chip [6.03, 50.99, 6.05, 51.01]: wholly in DEU (holds a spillover sliver).
        grid_path = tmp_path / "grid.parquet"
        gpd.GeoDataFrame(
            {"id": ["ftw-31UGS0652", "ftw-31UGS0852"]},
            geometry=[
                box(6.00, 50.99, 6.02, 51.01),
                box(6.03, 50.99, 6.05, 51.01),
            ],
            crs="EPSG:4326",
        ).to_parquet(grid_path)

        fields_path = tmp_path / "fields.parquet"
        gpd.GeoDataFrame(
            {"id": [10, 20]},
            geometry=[
                box(6.002, 50.995, 6.006, 51.005),  # Dutch field inside NLD
                box(6.031, 50.995, 6.035, 51.005),  # stray parcel in DEU chip
            ],
            crs="EPSG:4326",
        ).to_parquet(fields_path)

        mask_types = [
            "instance",
            "semantic_2_class",
            "semantic_3_class",
            "decode_boundary",
            "decode_distance",
        ]

        # 1) Baseline without admin_extent: foreign DEU half is stamped 0 (background)!
        base_cfg_path = tmp_path / "base.yaml"
        base_cfg_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": str(fields_path),
                    "output_dir": str(tmp_path / "out_base"),
                    "name": "nl_2024",
                    "year": 2024,
                    "stages": {
                        "chips": {
                            "grid_file": str(grid_path),
                            "min_chip_area": 0,
                            "min_coverage": 0.01,
                            "drop_border_chips": False,
                            "crop_stats": False,
                        },
                        "masks": {"mask_types": mask_types, "resolution": 10.0, "workers": 1},
                        "select_images": {"enabled": False},
                    },
                }
            )
        )
        base_cfg = config_module.load_config(base_cfg_path)
        base_stages = pipeline.resolve_stages(through_stage="stac", config=base_cfg)
        base_ctx = pipeline.build_context(
            base_cfg, stages=base_stages, provenance=base_cfg.provenance_dict()
        )
        pipeline.run_pipeline(base_ctx, base_stages)

        base_3c = (
            tmp_path
            / "out_base/chips/31UGS/ftw-31UGS0652_2024/ftw-31UGS0652_2024_semantic_3_class.tif"
        )
        with rasterio.open(base_3c) as src:
            base_arr = src.read(1)
        # Without admin_extent, zero pixels are marked unknown (3); east half is all 0!
        assert (base_arr == OUTSIDE_EXTENT_VALUE).sum() == 0
        assert (base_arr[:, -10:] == 0).all()

        # 2) Fixed build with admin_extent: [NLD]
        fix_cfg_path = tmp_path / "fix.yaml"
        fix_cfg_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": str(fields_path),
                    "output_dir": str(tmp_path / "out_fix"),
                    "name": "nl_2024",
                    "year": 2024,
                    "metadata": {"title": "NL 2024", "license": "CC0-1.0"},
                    "stages": {
                        "chips": {
                            "grid_file": str(grid_path),
                            "min_chip_area": 0,
                            "min_coverage": 0.01,
                            "drop_border_chips": False,
                            "crop_stats": False,
                            "admin_names": False,
                        },
                        "masks": {
                            "mask_types": mask_types,
                            "resolution": 10.0,
                            "workers": 1,
                            "admin_extent": {"region": ["NLD"], "exclude": ["gaul1:9002"]},
                        },
                        "select_images": {"enabled": False},
                        "docs": {"pmtiles": False},
                    },
                }
            )
        )
        fix_cfg = config_module.load_config(fix_cfg_path)
        fix_stages = pipeline.resolve_stages(config=fix_cfg)
        fix_ctx = pipeline.build_context(
            fix_cfg, stages=fix_stages, provenance=fix_cfg.provenance_dict()
        )
        pipeline.run_pipeline(fix_ctx, fix_stages)

        # Chip wholly in DEU was dropped; border chip kept with ~50% label_extent_pct.
        chips_df = gpd.read_parquet(fix_ctx.chips_path)
        assert list(chips_df["id"]) == ["ftw-31UGS0652"]
        assert chips_df[LABEL_EXTENT_COLUMN].iloc[0] == pytest.approx(50.0, abs=1.0)

        chip_dir = tmp_path / "out_fix/chips/31UGS/ftw-31UGS0652_2024"
        with rasterio.open(chip_dir / "ftw-31UGS0652_2024_semantic_3_class.tif") as src:
            sem3 = src.read(1)
        with rasterio.open(chip_dir / "ftw-31UGS0652_2024_semantic_2_class.tif") as src:
            sem2 = src.read(1)
        with rasterio.open(chip_dir / "ftw-31UGS0652_2024_instance.tif") as src:
            inst = src.read(1)
        with rasterio.open(chip_dir / "ftw-31UGS0652_2024_decode_boundary.tif") as src:
            dec_b = src.read(1)
        with rasterio.open(chip_dir / "ftw-31UGS0652_2024_decode_distance.tif") as src:
            dec_d = src.read(1)

        # Dutch field interior (1) and boundary (2) are preserved; Dutch non-field is 0;
        # German NRW east side is unknown across every mask type!
        assert (sem3 == 1).sum() > 0 and (sem3 == 2).sum() > 0 and (sem3 == 0).sum() > 0
        assert (sem3[:, -10:] == OUTSIDE_EXTENT_VALUE).all()
        assert (sem2[:, -10:] == OUTSIDE_EXTENT_VALUE).all()
        assert (inst[:, -10:] == INSTANCE_UNKNOWN_VALUE).all()
        assert (dec_b[:, -10:] == OUTSIDE_EXTENT_VALUE).all()
        assert np.isnan(dec_d[:, -10:]).all()

        # STAC collection marks ftw:label_extent and credits FAO GAUL once with extent wording.
        coll = json.loads((tmp_path / "out_fix/collection.json").read_text())
        assert coll["ftw:label_extent"] is True
        derived = [lk for lk in coll["links"] if lk["rel"] == "derived_from"]
        assert [lk["href"] for lk in derived] == [admin_names.GAUL_URL]
        assert derived[0]["title"] == admin_extent.EXTENT_ATTRIBUTION
        readme = (tmp_path / "out_fix/README.md").read_text()
        assert "outside the label extent" in readme

        # gaul_link covers admin_names alone, admin_extent alone, and both together.
        from ftw_dataset_tools.api.stac import gaul_link

        assert gaul_link(admin_names_enabled=True, admin_extent_enabled=False).title == (
            admin_names.ATTRIBUTION
        )
        assert gaul_link(admin_names_enabled=True, admin_extent_enabled=True).title == (
            admin_extent.EXTENT_AND_NAMES_ATTRIBUTION
        )

        # dataset.create_dataset rejects passing exclusions in both places.
        from ftw_dataset_tools.api.dataset import create_dataset

        with pytest.raises(ValueError, match="not both"):
            create_dataset(
                fields_path,
                output_dir=tmp_path / "ambig",
                year=2024,
                admin_extent={"region": ["NLD"]},
                exclude_admin_extent=["gaul1:9002"],
            )

        # Changing admin_extent and running --only masks refuses stale chips.
        changed_cfg = DatasetConfig.from_dict(
            {
                **yaml.safe_load(fix_cfg_path.read_text()),
                "stages": {
                    **yaml.safe_load(fix_cfg_path.read_text())["stages"],
                    "masks": {"mask_types": mask_types, "admin_extent": ["NLD", "DEU"]},
                },
            }
        )
        changed_ctx = pipeline.build_context(changed_cfg, stages=["masks"])
        with pytest.raises(pipeline.StageInputError, match=r"stages\.masks\.admin_extent"):
            pipeline.run_pipeline(changed_ctx, ["masks"])
