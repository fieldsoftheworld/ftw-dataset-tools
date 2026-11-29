"""Tests for the redraw-previews CLI command."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import patch

from click.testing import CliRunner

from ftw_dataset_tools.api.imagery import overlay_refresh
from ftw_dataset_tools.api.imagery.thumbnails import ThumbnailError
from ftw_dataset_tools.cli import cli
from tests.test_api.test_imagery.test_chip_preview import CHIP, mosaic_chip

if TYPE_CHECKING:
    from pathlib import Path


def _dataset(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "collection.json").write_text("{}")
    return dataset_dir


def _preview_slot(chip_dir: Path) -> str:
    item = json.loads((chip_dir / f"{CHIP}.json").read_text())
    return item["assets"]["thumbnail"]["ftw:preview_slot"]


def test_redraws_the_chips_whose_quarter_changes(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path)
    chip_dir = mosaic_chip(dataset_dir, {"q1": 10.0, "q2": 0.0, "q3": 100.0, "q4": 10.0})
    mosaic_chip(dataset_dir, {"q1": 9.0, "q3": 9.0}, chip_id="chip_ok")

    result = CliRunner().invoke(cli, ["redraw-previews", str(dataset_dir), "--workers", "2"])

    assert result.exit_code == 0, result.output
    assert "redrew 1 stale chip overlay(s)" in result.output
    assert _preview_slot(chip_dir) == "q2"


def test_nothing_to_redraw(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path)
    mosaic_chip(dataset_dir, {"q1": 9.0, "q3": 9.0})

    result = CliRunner().invoke(cli, ["redraw-previews", str(dataset_dir)])

    assert result.exit_code == 0, result.output
    assert "No chip previews to redraw." in result.output


def test_a_directory_without_a_collection_fails(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli, ["redraw-previews", str(tmp_path)])
    assert result.exit_code != 0
    assert "No collection.json" in result.output


def test_failed_draws_fail_the_command(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path)
    mosaic_chip(dataset_dir, {"q1": 0.0, "q3": 100.0})

    def fail(*_args, **_kwargs):
        raise ThumbnailError("cannot draw")

    with patch.object(overlay_refresh, "generate_overlay_thumbnail", fail):
        result = CliRunner().invoke(cli, ["redraw-previews", str(dataset_dir)])

    assert result.exit_code != 0
    assert "1 chip previews could not be redrawn" in result.output
