"""Tests for the config-driven workflow schema and loading."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from ftw_dataset_tools.api import config as config_module
from ftw_dataset_tools.api.config import ConfigError, DatasetConfig

if TYPE_CHECKING:
    from pathlib import Path


class TestFromDict:
    """Tests for DatasetConfig.from_dict parsing and defaults."""

    def test_minimal_config_fills_defaults(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "fields.parquet"})
        assert config.fields_file == "fields.parquet"
        assert config.output_dir is None
        assert config.name is None
        assert config.skip_reproject is False
        # Stage defaults
        assert config.stages.chips.min_coverage == 1.0
        assert config.stages.chips.coverage_batch_size == 2000
        assert config.stages.chips.min_chip_area == 99.5
        assert config.stages.chips.km_size == 2.0
        assert config.stages.splits.split_percents == (80, 10, 10)
        assert config.stages.masks.mask_types == [
            "instance",
            "semantic_2_class",
            "semantic_3_class",
        ]
        assert config.stages.select_images.enabled is True
        assert config.stages.download_images.enabled is False

    def test_full_config_overrides(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "version": 1,
                "fields_file": "f.parquet",
                "output_dir": "./out",
                "name": "austria",
                "year": 2023,
                "skip_reproject": True,
                "stages": {
                    "chips": {
                        "min_coverage": 0.5,
                        "drop_border_chips": True,
                        "coverage_batch_size": 500,
                        "min_chip_area": 0,
                        "km_size": 5,
                    },
                    "splits": {"split_type": "block3x3", "split_percents": [70, 20, 10]},
                    "masks": {"mask_types": ["semantic_2_class"], "resolution": 5.0},
                    "select_images": {"enabled": False, "buffer_days": 30},
                    "download_images": {"enabled": True, "bands": ["red", "green"]},
                },
            }
        )
        assert config.name == "austria"
        assert config.year == 2023
        assert config.skip_reproject is True
        assert config.stages.chips.min_coverage == 0.5
        assert config.stages.chips.coverage_batch_size == 500
        assert config.stages.splits.split_type == "block3x3"
        assert config.stages.splits.split_percents == (70, 20, 10)
        assert config.stages.masks.mask_types == ["semantic_2_class"]
        assert config.stages.masks.resolution == 5.0
        assert config.stages.select_images.enabled is False
        assert config.stages.select_images.buffer_days == 30
        assert config.stages.download_images.bands == ["red", "green"]

    @pytest.mark.parametrize("bad", [0, -1, "many", 2.5, True])
    def test_invalid_coverage_batch_size_raises(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="coverage_batch_size"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"coverage_batch_size": bad}}}
            )

    @pytest.mark.parametrize("bad", [-1, 101, "most", True])
    def test_invalid_min_chip_area_raises(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="min_chip_area"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"min_chip_area": bad}}}
            )

    @pytest.mark.parametrize("bad", [0, -2, "big", True, 0.0005, 0.1234, 150])
    def test_invalid_km_size_raises(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="km_size"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"km_size": bad}}}
            )

    def test_km_size_in_metres_is_caught(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.chips\.km_size is in kilometres.*0\.5"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"km_size": 500}}}
            )

    @pytest.mark.parametrize("km", [0.1, 0.5, 0.256, 3])
    def test_custom_km_size_accepted(self, km: float) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"chips": {"km_size": km}}}
        )
        assert config.stages.chips.km_size == km

    def test_missing_fields_file_raises(self) -> None:
        with pytest.raises(ConfigError, match="must specify 'fields_file'"):
            DatasetConfig.from_dict({"year": 2023})

    def test_unknown_top_level_key_raises(self) -> None:
        with pytest.raises(ConfigError, match="Unknown key"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "bogus": 1})

    def test_unknown_stage_key_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"Unknown key.*stages"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"bogus": {}}})

    def test_unknown_stage_option_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.chips"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"bad_option": 1}}}
            )

    def test_invalid_split_type_raises(self) -> None:
        with pytest.raises(ConfigError, match="Invalid split_type"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"splits": {"split_type": "nope"}}}
            )

    def test_invalid_split_percents_raises(self) -> None:
        with pytest.raises(ConfigError, match="split_percents"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"splits": {"split_percents": [50, 10, 10]}}}
            )

    def test_invalid_mask_type_raises(self) -> None:
        with pytest.raises(ConfigError, match="Invalid mask type"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"masks": {"mask_types": ["nope"]}}}
            )

    def test_decode_mask_types_accepted_with_source(self) -> None:
        mask_types = ["semantic_2_class", "decode_boundary", "decode_distance"]
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": {"mask_types": mask_types}}}
        )
        assert config.stages.masks.mask_types == mask_types

    @pytest.mark.parametrize(
        "mask_types",
        [
            ["decode_boundary"],
            ["decode_distance"],
            ["decode_boundary", "decode_distance"],
            # semantic_3_class is a different burn; it does not satisfy the dependency.
            ["semantic_3_class", "decode_boundary"],
        ],
    )
    def test_decode_without_source_raises(self, mask_types: list[str]) -> None:
        with pytest.raises(ConfigError, match="derived from 'semantic_2_class'"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"masks": {"mask_types": mask_types}}}
            )

    def test_decode_without_source_names_the_list_to_use(self) -> None:
        """The error must spell out exactly what to put in the config."""
        with pytest.raises(ConfigError) as excinfo:
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "stages": {"masks": {"mask_types": ["decode_boundary"]}},
                }
            )

        assert "mask_types: [semantic_2_class, decode_boundary]" in str(excinfo.value)

    def test_non_decode_mask_types_do_not_require_source(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"masks": {"mask_types": ["instance", "semantic_3_class"]}},
            }
        )
        assert config.stages.masks.mask_types == ["instance", "semantic_3_class"]

    def test_default_mask_types_satisfy_the_dependency(self) -> None:
        """The default set must stay self-consistent, or every default run errors."""
        DatasetConfig.from_dict({"fields_file": "f.parquet"}).validate()

    def test_stac_checksums_defaults_false(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.stac.checksums is False
        assert config.stages.stac.crop_calendar is True

    def test_stac_checksums_enabled(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"stac": {"checksums": True}}}
        )

        assert config.stages.stac.checksums is True

    def test_stac_unknown_option_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.stac"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"stac": {"bogus": 1}}})

    def test_root_must_be_mapping(self) -> None:
        with pytest.raises(ConfigError, match="mapping"):
            DatasetConfig.from_dict([1, 2, 3])  # type: ignore[arg-type]

    def test_crop_stats_defaults_true(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.chips.crop_stats is True

    def test_crop_stats_can_be_disabled(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"chips": {"crop_stats": False}}}
        )

        assert config.stages.chips.crop_stats is False

    def test_crop_stats_non_bool_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.chips\.crop_stats must be true or false"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"crop_stats": "yes"}}}
            )

    def test_land_cover_defaults_false(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.chips.land_cover is False

    def test_land_cover_can_be_enabled(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"chips": {"land_cover": True}}}
        )

        assert config.stages.chips.land_cover is True

    def test_land_cover_non_bool_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.chips\.land_cover must be true or false"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"land_cover": "yes"}}}
            )

    @pytest.mark.parametrize("value", ["ESP", [], ["Spain"], [724]])
    def test_countries_must_be_iso3_codes(self, value: object) -> None:
        chips = {"admin_names": True, "countries": value}
        with pytest.raises(ConfigError, match=r"stages\.chips\.countries must be a list"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"chips": chips}})

    def test_countries_need_admin_names(self) -> None:
        chips: dict = {"countries": ["ESP"]}
        with pytest.raises(ConfigError, match=r"needs stages\.chips\.admin_names"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"chips": chips}})
        chips["admin_names"] = True
        config = DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"chips": chips}})
        assert config.stages.chips.countries == ["ESP"]

    def test_admin_names_defaults_false(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.chips.admin_names is False

    def test_admin_names_non_bool_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.chips\.admin_names must be true or false"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"admin_names": 1}}}
            )

    def test_field_embeddings_defaults_false(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.chips.field_embeddings is False

    def test_field_embeddings_non_bool_raises(self) -> None:
        with pytest.raises(
            ConfigError, match=r"stages\.chips\.field_embeddings must be true or false"
        ):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"chips": {"field_embeddings": "yes"}}}
            )

    def test_skip_existing_defaults_false(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.masks.skip_existing is False

    def test_skip_existing_can_be_enabled(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": {"skip_existing": True}}}
        )

        assert config.stages.masks.skip_existing is True

    def test_skip_existing_non_bool_raises(self) -> None:
        with pytest.raises(
            ConfigError, match=r"stages\.masks\.skip_existing must be true or false"
        ):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"masks": {"skip_existing": "yes"}}}
            )

    def test_masks_utm_defaults_true(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.masks.utm is True

    def test_masks_utm_can_be_disabled(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": {"utm": False}}}
        )

        assert config.stages.masks.utm is False

    def test_masks_utm_non_bool_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.masks\.utm must be true or false"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"masks": {"utm": "yes"}}}
            )

    def test_boundary_width_defaults_to_one_pixel(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.masks.boundary_width_m is None

    @pytest.mark.parametrize(
        ("masks_cfg", "message"),
        [
            ({"boundary_width_m": 0}, "positive number"),
            ({"boundary_width_m": "10"}, "positive number"),
            ({"boundary_width_m": True}, "positive number"),
            ({"boundary_width_m": 10, "utm": False}, "needs stages.masks.utm"),
            ({"boundary_width_m": 10}, "at least two mask pixels"),
        ],
    )
    def test_bad_boundary_width(self, masks_cfg: dict, message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"masks": masks_cfg}})

    def test_drop_hidden_fields_is_off_by_default(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.masks.drop_hidden_fields is False
        assert config.stages.masks.hidden_field_share == 0.95

    def test_drop_hidden_fields_with_a_share(self) -> None:
        masks_cfg = {"drop_hidden_fields": True, "hidden_field_share": 0.9}
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": masks_cfg}}
        )

        assert config.stages.masks.hidden_field_share == 0.9
        written = config.config_dict()["stages"]["masks"]
        assert (written["drop_hidden_fields"], written["hidden_field_share"]) == (True, 0.9)

    @pytest.mark.parametrize(
        ("masks_cfg", "message"),
        [
            ({"drop_hidden_fields": "yes"}, "drop_hidden_fields must be true or false"),
            ({"drop_hidden_fields": True, "hidden_field_share": 0}, "above 0 and at most 1"),
            ({"drop_hidden_fields": True, "hidden_field_share": 1.5}, "above 0 and at most 1"),
            ({"drop_hidden_fields": True, "hidden_field_share": True}, "above 0 and at most 1"),
            ({"hidden_field_share": 0.9}, "needs stages.masks.drop_hidden_fields"),
        ],
    )
    def test_bad_hidden_fields_settings(self, masks_cfg: dict, message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"masks": masks_cfg}})

    def test_min_field_width_is_off_by_default(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.masks.min_field_width is None
        assert "min_field_width" not in config.config_dict()["stages"]["masks"]

    def test_min_field_width_is_written(self) -> None:
        masks_cfg = {"min_field_width": 1.5}
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"masks": masks_cfg}}
        )

        assert config.stages.masks.min_field_width == 1.5
        assert config.config_dict()["stages"]["masks"]["min_field_width"] == 1.5

    @pytest.mark.parametrize("width", [0, -1, "1.5", True, float("nan"), float("inf")])
    def test_bad_min_field_width(self, width: object) -> None:
        masks_cfg = {"min_field_width": width}
        with pytest.raises(ConfigError, match="min_field_width must be a width in metres"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"masks": masks_cfg}})

    def test_masks_field_vectors_default_true(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.masks.field_vectors is True

    def test_masks_field_vectors_non_bool_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.masks\.field_vectors must be true"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"masks": {"field_vectors": 1}}}
            )

    def test_download_resume_defaults_true(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.download_images.resume is True

    def test_download_resume_can_be_disabled(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"download_images": {"resume": False}}}
        )

        assert config.stages.download_images.resume is False

    def test_download_resume_non_bool_raises(self) -> None:
        with pytest.raises(
            ConfigError, match=r"stages\.download_images\.resume must be true or false"
        ):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"download_images": {"resume": "yes"}}}
            )

    def test_docs_defaults(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        assert config.stages.docs.pmtiles == "auto"
        assert config.stages.docs.readme is True and config.stages.docs.agents is True

    def test_docs_pmtiles_validation(self) -> None:
        DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"docs": {"pmtiles": False}}}
        )
        with pytest.raises(ConfigError, match="pmtiles"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"docs": {"pmtiles": "yes"}}}
            )

    def test_docs_pmtiles_string_true_is_invalid(self) -> None:
        with pytest.raises(ConfigError, match="pmtiles"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"docs": {"pmtiles": "true"}}}
            )

    def test_scale_defaults_and_override(self) -> None:
        default = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert default.stages.scale.percent == 100
        assert default.stages.scale.min_blocks_per_square == 1

        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"scale": {"percent": 10, "min_blocks_per_square": 0}},
            }
        )
        assert config.stages.scale.percent == 10
        assert config.stages.scale.min_blocks_per_square == 0

    @pytest.mark.parametrize("section", [{"percent": 150}, {"min_blocks_per_square": -1}])
    def test_invalid_scale_raises(self, section: dict) -> None:
        with pytest.raises(ConfigError, match=r"Invalid stages\.scale"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "stages": {"scale": section}})


class TestFromKwargs:
    """Tests for building a config from create_dataset kwargs."""

    def test_maps_kwargs_and_disables_imagery(self) -> None:
        config = DatasetConfig.from_kwargs(
            fields_file="f.parquet",
            output_dir="./out",
            field_dataset="ds",
            split_type="random-uniform",
            split_percents=(80, 10, 10),
            min_coverage=0.02,
            resolution=20.0,
            num_workers=4,
            skip_reproject=False,
            year=2022,
            mask_types=["instance"],
            presence_only=True,
            drop_border_chips=True,
            scale_percent=25.0,
            scale_min_blocks=2,
            km_size=0.5,
            land_cover=True,
        )
        assert config.name == "ds"
        assert config.stages.chips.km_size == 0.5
        assert config.stages.scale.percent == 25.0
        assert config.stages.scale.min_blocks_per_square == 2
        assert config.stages.chips.min_coverage == 0.02
        assert config.stages.chips.drop_border_chips is True
        assert config.stages.chips.land_cover is True
        assert config.stages.masks.workers == 4
        assert config.stages.masks.presence_only is True
        assert config.stages.masks.mask_types == ["instance"]
        # create_dataset never runs imagery itself
        assert config.stages.select_images.enabled is False
        assert config.stages.download_images.enabled is False

    def test_none_mask_types_defaults_to_standard_set(self) -> None:
        config = DatasetConfig.from_kwargs(
            fields_file="f.parquet",
            output_dir=None,
            field_dataset=None,
            split_type="random-uniform",
            split_percents=(80, 10, 10),
            min_coverage=0.01,
            resolution=10.0,
            num_workers=None,
            skip_reproject=False,
            year=None,
            mask_types=None,
            presence_only=False,
            drop_border_chips=False,
        )
        assert config.stages.chips.land_cover is False
        assert config.stages.masks.mask_types == list(config_module.DEFAULT_MASK_TYPES)
        # The DECODE layers are valid but opt-in, so they are not in the default set.
        assert "decode_boundary" not in config.stages.masks.mask_types
        assert "decode_distance" not in config.stages.masks.mask_types

    def test_decode_without_source_raises(self) -> None:
        """``create-dataset --mask-types decode_boundary`` must fail up front."""
        with pytest.raises(ConfigError, match="derived from 'semantic_2_class'"):
            DatasetConfig.from_kwargs(
                fields_file="f.parquet",
                output_dir=None,
                field_dataset=None,
                split_type="random-uniform",
                split_percents=(80, 10, 10),
                min_coverage=0.01,
                resolution=10.0,
                num_workers=None,
                skip_reproject=False,
                year=None,
                mask_types=["decode_boundary"],
                presence_only=False,
                drop_border_chips=False,
            )


class TestProvenance:
    """Tests for provenance / resolved-config output."""

    def test_provenance_dict_shape(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "year": 2023,
                "stages": {"splits": {"split_type": "random-uniform"}},
            }
        )
        prov = config.provenance_dict()
        assert prov["ftwd_version"]
        assert prov["config_schema_version"] == config_module.CONFIG_SCHEMA_VERSION
        assert "generated_at" in prov
        assert prov["config"]["fields_file"] == "f.parquet"
        # split_percents serialized as a list (YAML-friendly), not a tuple.
        assert prov["config"]["stages"]["splits"]["split_percents"] == [80, 10, 10]

    def test_config_dict_omits_unset_boundary_width_and_splits(self) -> None:
        data = DatasetConfig.from_dict({"fields_file": "f.parquet", "year": 2023}).config_dict()
        assert "boundary_width_m" not in data["stages"]["masks"]
        assert "splits" not in data["stages"]

    def test_config_dict_keeps_set_boundary_width(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "year": 2023,
                "stages": {"masks": {"resolution": 2.5, "boundary_width_m": 10}},
            }
        )
        assert config.config_dict()["stages"]["masks"]["boundary_width_m"] == 10

    def test_config_dict_predefined_split_has_no_percents(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "year": 2023,
                "stages": {"splits": {"split_type": "predefined"}},
            }
        )
        splits = config.config_dict()["stages"]["splits"]
        assert splits["split_type"] == "predefined"
        assert "split_percents" not in splits

    def test_predefined_config_dict_loads_back_the_same(self) -> None:
        raw = {
            "fields_file": "f.parquet",
            "year": 2023,
            "stages": {"splits": {"split_type": "predefined", "random_seed": 7}},
        }
        config = DatasetConfig.from_dict(raw)
        stages = config.config_dict()["stages"]
        again = DatasetConfig.from_dict({**raw, "stages": stages})
        assert again.stages.splits.split_type == "predefined"
        assert again.stages.splits.random_seed == 7
        assert again.config_dict() == config.config_dict()

    def test_config_dict_without_unset_keys_loads_back_the_same(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet", "year": 2023})
        stages = config.config_dict()["stages"]
        again = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "year": 2023, "stages": stages}
        )
        assert again.stages.masks.boundary_width_m is None
        assert again.stages.splits.split_type is None
        assert again.config_dict() == config.config_dict()

    def test_write_provenance_file_roundtrips(self, tmp_path: Path) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet", "year": 2023})
        prov = config.provenance_dict()
        out = config_module.write_provenance_file(prov, tmp_path)
        assert out.exists()
        assert out.name == "ftwd-config.resolved.yaml"
        loaded = yaml.safe_load(out.read_text())
        assert loaded["config"]["fields_file"] == "f.parquet"


class TestLoadConfig:
    """Tests for loading a config from a YAML file."""

    def test_load_valid_file(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": "f.parquet",
                    "year": 2023,
                    "stages": {"splits": {"split_type": "random-uniform"}},
                }
            )
        )
        config = config_module.load_config(config_path)
        assert config.year == 2023
        assert config.stages.splits.split_type == "random-uniform"

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            config_module.load_config(tmp_path / "nope.yaml")

    def test_empty_file_raises(self, tmp_path: Path) -> None:
        config_path = tmp_path / "empty.yaml"
        config_path.write_text("")
        with pytest.raises(ConfigError, match="empty"):
            config_module.load_config(config_path)

    def test_malformed_yaml_raises(self, tmp_path: Path) -> None:
        config_path = tmp_path / "bad.yaml"
        config_path.write_text("fields_file: [unclosed")
        with pytest.raises(ConfigError, match="parse"):
            config_module.load_config(config_path)

    def test_class_filter_resolved_relative_to_config(self, tmp_path: Path) -> None:
        (tmp_path / "filter.yaml").write_text(
            yaml.safe_dump({"column": "crop", "include": ["wheat"], "exclude": ["water"]})
        )
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": "f.parquet",
                    "year": 2023,
                    "stages": {"masks": {"class_filter": "filter.yaml"}},
                }
            )
        )
        config = config_module.load_config(config_path)
        assert config.class_filter is not None
        assert config.class_filter.column == "crop"
        assert config.class_filter.include == ["wheat"]

    def test_no_class_filter_leaves_none(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump({"fields_file": "f.parquet", "year": 2023}))
        assert config_module.load_config(config_path).class_filter is None

    def test_top_level_class_filter_key_rejected(self) -> None:
        # class_filter is resolved from stages.masks, not a valid top-level key.
        with pytest.raises(ConfigError, match="Unknown key"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "class_filter": "x.yaml"})

    def test_grid_file_resolved_relative_to_config(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": "f.parquet",
                    "year": 2023,
                    "stages": {"chips": {"grid_file": "grid.parquet"}},
                }
            )
        )
        config = config_module.load_config(config_path)
        assert config.stages.chips.grid_file == str((tmp_path / "grid.parquet").resolve())

    def test_provenance_records_paths_as_written(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        (tmp_path / "filters").mkdir()
        (tmp_path / "filters" / "crops.yaml").write_text(
            yaml.safe_dump({"column": "crop", "include": ["wheat"], "exclude": []})
        )
        (tmp_path / "work").mkdir()
        gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            tmp_path / "work" / "extent.parquet"
        )
        recipes = tmp_path / "datasets"
        recipes.mkdir()
        config_path = recipes / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": "f.parquet",
                    "year": 2023,
                    "stages": {
                        "chips": {"grid_file": "../grid.parquet"},
                        "masks": {
                            "class_filter": "../filters/crops.yaml",
                            "label_extent": "../work/extent.parquet",
                        },
                    },
                }
            )
        )
        config = config_module.load_config(config_path)
        # The stages read the resolved paths ...
        assert config.stages.chips.grid_file == str((tmp_path / "grid.parquet").resolve())
        assert config.stages.masks.label_extent == str(
            (tmp_path / "work" / "extent.parquet").resolve()
        )
        assert config.class_filter is not None
        assert config.class_filter.source == str((tmp_path / "filters" / "crops.yaml").resolve())
        # ... the provenance records the config's own references, and no machine path.
        recorded = config.provenance_dict()["config"]
        assert recorded["stages"]["chips"]["grid_file"] == "../grid.parquet"
        assert recorded["stages"]["masks"]["label_extent"] == "../work/extent.parquet"
        assert recorded["stages"]["masks"]["class_filter"] == "../filters/crops.yaml"
        assert recorded["class_filter"]["source"] == "../filters/crops.yaml"
        assert "written_paths" not in recorded
        assert str(tmp_path) not in yaml.safe_dump(recorded)

    def test_provenance_records_paths_set_after_load(self, tmp_path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(
            tmp_path / "extent.parquet"
        )
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "fields_file": "f.parquet",
                    "stages": {
                        "chips": {"grid_file": "grid.parquet"},
                        "masks": {"label_extent": "extent.parquet"},
                    },
                }
            )
        )
        config = config_module.load_config(config_path)
        config.stages.chips.grid_file = "/data/other_grid.parquet"
        config.stages.masks.label_extent = None
        recorded = config.config_dict()["stages"]
        assert recorded["chips"]["grid_file"] == "/data/other_grid.parquet"
        assert "label_extent" not in recorded["masks"]

    def test_provenance_keeps_absolute_reference(self, tmp_path: Path) -> None:
        # The doubled slash is collapsed when loading, so only the record keeps it.
        grid = f"{tmp_path}//grid.parquet"
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump({"fields_file": "f.parquet", "stages": {"chips": {"grid_file": grid}}})
        )
        config = config_module.load_config(config_path)
        assert config.stages.chips.grid_file == str(tmp_path / "grid.parquet")
        assert config.config_dict()["stages"]["chips"]["grid_file"] == grid

    def test_grid_source_passthrough(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"chips": {"grid_source": "s3://x/*.parquet"}}}
        )
        assert config.stages.chips.grid_source == "s3://x/*.parquet"
        assert config.stages.chips.grid_file is None


class TestMetadataBlock:
    def _base(self, metadata: dict | None) -> dict:
        data: dict = {"fields_file": "f.parquet"}
        if metadata is not None:
            data["metadata"] = metadata
        return data

    def test_absent_metadata_is_none(self) -> None:
        config = DatasetConfig.from_dict(self._base(None))

        assert config.metadata is None
        assert config.config_dict()["metadata"] is None

    def test_full_block_parses(self) -> None:
        config = DatasetConfig.from_dict(
            self._base(
                {
                    "title": "Austria",
                    "description": "Chips for Austria",
                    "license": "CC-BY-4.0",
                    "version": "2.0.0-alpha.1",
                    "attribution": "Agrarmarkt Austria",
                    "keywords": ["field-boundaries", "austria"],
                    "providers": [
                        {
                            "name": "Agrarmarkt Austria",
                            "roles": ["producer", "licensor"],
                            "url": "https://x",
                        },
                        {"name": "Fields of the World", "roles": ["processor"]},
                    ],
                }
            )
        )

        meta = config.metadata
        assert meta is not None
        assert meta.title == "Austria"
        assert meta.license == "CC-BY-4.0"
        assert meta.version == "2.0.0-alpha.1"
        assert meta.keywords == ["field-boundaries", "austria"]
        assert [p.name for p in meta.providers] == ["Agrarmarkt Austria", "Fields of the World"]
        assert meta.providers[0].roles == ["producer", "licensor"]
        assert meta.providers[1].url is None
        assert config.config_dict()["metadata"]["providers"][0]["url"] == "https://x"

    def test_other_license_requires_url(self) -> None:
        with pytest.raises(ConfigError, match="license_url"):
            DatasetConfig.from_dict(self._base({"license": "other"}))

        config = DatasetConfig.from_dict(
            self._base({"license": "other", "license_url": "https://rkg.gov.si/vstop/"})
        )
        assert config.metadata is not None
        assert config.metadata.license_url == "https://rkg.gov.si/vstop/"

    def test_proprietary_license_rejected(self) -> None:
        with pytest.raises(ConfigError, match="proprietary"):
            DatasetConfig.from_dict(self._base({"license": "proprietary"}))

    def test_host_role_rejected(self) -> None:
        with pytest.raises(ConfigError, match="host"):
            DatasetConfig.from_dict(
                self._base({"providers": [{"name": "Source Cooperative", "roles": ["host"]}]})
            )

    def test_unknown_role_rejected(self) -> None:
        with pytest.raises(ConfigError, match="roles"):
            DatasetConfig.from_dict(self._base({"providers": [{"name": "X", "roles": ["owner"]}]}))

    def test_provider_requires_name(self) -> None:
        with pytest.raises(ConfigError, match="name"):
            DatasetConfig.from_dict(self._base({"providers": [{"roles": ["producer"]}]}))

    def test_unknown_metadata_key_rejected(self) -> None:
        with pytest.raises(ConfigError, match="metadata"):
            DatasetConfig.from_dict(self._base({"licence": "CC0-1.0"}))

    def test_metadata_must_be_mapping(self) -> None:
        with pytest.raises(ConfigError, match="metadata"):
            DatasetConfig.from_dict(self._base(["not", "a", "mapping"]))

    def test_metadata_in_provenance(self) -> None:
        config = DatasetConfig.from_dict(self._base({"title": "T", "license": "CC0-1.0"}))

        assert config.provenance_dict()["config"]["metadata"]["license"] == "CC0-1.0"

    def test_dataset_validate_checks_metadata(self) -> None:
        config = DatasetConfig(
            fields_file="f",
            metadata=config_module.MetadataConfig(license="proprietary"),
        )
        with pytest.raises(ConfigError, match="proprietary"):
            config.validate()

    def test_keywords_wrong_type_rejected(self) -> None:
        with pytest.raises(ConfigError, match="keywords must be a list"):
            DatasetConfig.from_dict(self._base({"keywords": 0}))


class TestSourceKeys:
    def test_source_via_and_fetch_defaults(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "https://x/y.parquet", "source_via": "https://x/collection.json"}
        )

        assert config.source_via == "https://x/collection.json"
        assert config.stages.fetch.cache_dir == "~/.cache/ftwd/sources"
        assert config.stages.fetch.refresh is False

    def test_fetch_options(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"fetch": {"cache_dir": "/tmp/c", "refresh": True}},
            }
        )

        assert config.stages.fetch.cache_dir == "/tmp/c"
        assert config.stages.fetch.refresh is True

    def test_source_title_names_the_via_collection(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "source_via": "https://x/collection.json",
                "source_title": "Source X",
            }
        )

        assert config.source_title == "Source X"
        assert config.config_dict()["source_title"] == "Source X"
        unset = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert "source_title" not in unset.config_dict()

    def test_source_title_needs_source_via(self) -> None:
        with pytest.raises(ConfigError, match="source_via"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "source_title": "Source X"})

    def test_source_via_must_be_url(self) -> None:
        with pytest.raises(ConfigError, match="source_via"):
            DatasetConfig.from_dict({"fields_file": "f.parquet", "source_via": "not a url"})

    def test_source_via_must_be_https(self) -> None:
        with pytest.raises(ConfigError, match="https"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "source_via": "http://x/collection.json"}
            )

    def test_plain_http_fields_file_rejected(self) -> None:
        with pytest.raises(ConfigError, match="https"):
            DatasetConfig.from_dict({"fields_file": "http://x/y.parquet"})

    def test_provenance_defaults_null(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        prov = config.provenance_dict()

        assert prov["source"] is None
        assert prov["ftwd_git_commit"] is None


class TestImageryWorkers:
    """stages.select_images.workers / stages.download_images.workers."""

    def test_defaults_to_four(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})

        # select_images defaults to the backend's worker count (see
        # TestSearchBackendConfig); download_images keeps a fixed default.
        assert config.stages.select_images.workers is None
        assert config.stages.download_images.workers == 4

    def test_can_be_overridden(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {
                    "select_images": {"workers": 8},
                    "download_images": {"workers": 2},
                },
            }
        )

        assert config.stages.select_images.workers == 8
        assert config.stages.download_images.workers == 2

    def test_zero_select_workers_raises(self) -> None:
        with pytest.raises(
            ConfigError, match=r"stages\.select_images\.workers must be an integer between 1 and"
        ):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"select_images": {"workers": 0}}}
            )

    def test_negative_download_workers_raises(self) -> None:
        with pytest.raises(
            ConfigError, match=r"stages\.download_images\.workers must be an integer between 1 and"
        ):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"download_images": {"workers": -1}}}
            )

    def test_workers_above_maximum_raises(self) -> None:
        """The ceiling matches the --workers options on the two CLI commands."""
        from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS

        with pytest.raises(ConfigError, match=r"stages\.select_images\.workers"):
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "stages": {"select_images": {"workers": MAX_WORKERS + 1}},
                }
            )

    def test_maximum_workers_accepted(self) -> None:
        from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS

        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"select_images": {"workers": MAX_WORKERS}}}
        )

        assert config.stages.select_images.workers == MAX_WORKERS

    def test_non_int_workers_raises(self) -> None:
        with pytest.raises(ConfigError, match=r"stages\.select_images\.workers"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"select_images": {"workers": "four"}}}
            )

    def test_bool_workers_raises(self) -> None:
        """A YAML `true` is an int in Python; it is not a worker count."""
        with pytest.raises(ConfigError, match=r"stages\.download_images\.workers"):
            DatasetConfig.from_dict(
                {"fields_file": "f.parquet", "stages": {"download_images": {"workers": True}}}
            )

    def test_workers_reach_provenance(self) -> None:
        config = DatasetConfig.from_dict(
            {"fields_file": "f.parquet", "stages": {"select_images": {"workers": 6}}}
        )

        stages = config.provenance_dict()["config"]["stages"]

        assert stages["select_images"]["workers"] == 6
        assert stages["download_images"]["workers"] == 4


class TestSearchBackendConfig:
    """Tests for stages.select_images.search_backend and worker defaults."""

    def test_default_backend_is_parquet(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert config.stages.select_images.search_backend == "parquet"

    def test_earth_search_backend_accepted(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"select_images": {"search_backend": "earth-search"}},
            }
        )
        assert config.stages.select_images.search_backend == "earth-search"

    def test_invalid_backend_raises(self) -> None:
        with pytest.raises(ConfigError, match="search_backend"):
            DatasetConfig.from_dict(
                {
                    "fields_file": "f.parquet",
                    "stages": {"select_images": {"search_backend": "bogus"}},
                }
            )

    def test_parquet_backend_defaults_to_16_workers(self) -> None:
        config = DatasetConfig.from_dict({"fields_file": "f.parquet"})
        assert config.stages.select_images.workers is None
        assert config.stages.select_images.effective_workers == 16

    def test_earth_search_backend_defaults_to_4_workers(self) -> None:
        """Earth Search rate-bans aggressive clients; 4 workers is the safe cap."""
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"select_images": {"search_backend": "earth-search"}},
            }
        )
        assert config.stages.select_images.effective_workers == 4

    def test_explicit_workers_beat_backend_default(self) -> None:
        config = DatasetConfig.from_dict(
            {
                "fields_file": "f.parquet",
                "stages": {"select_images": {"workers": 8}},
            }
        )
        assert config.stages.select_images.effective_workers == 8
