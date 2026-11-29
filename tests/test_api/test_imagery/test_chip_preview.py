"""Tests for choosing the slot a chip preview is drawn from."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import pystac
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_bounds

from ftw_dataset_tools.api.imagery.chip_preview import (
    PREVIEW_QUARTER_TOLERANCE_PCT,
    PREVIEW_SLOT_FIELD,
    best_slot_preview,
    quarter_nodata,
    refresh_chip_preview,
    takes_preview,
)
from ftw_dataset_tools.api.imagery.nodata_analysis import image_nodata_pct
from ftw_dataset_tools.api.stac_items import write_item

if TYPE_CHECKING:
    from pathlib import Path

CHIP = "chip_m"
_SIZE = 32
#: A distinct preview colour per slot, to tell which one an overlay was drawn from.
SLOT_COLOURS = {
    "q1": (200, 40, 40),
    "q2": (40, 200, 40),
    "q3": (0, 0, 0),
    "q4": (40, 40, 200),
    "planting": (200, 200, 40),
}


def _write_tif(path: Path, arr: np.ndarray, *, nodata: float | None = None) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=arr.shape[-1],
        height=arr.shape[-2],
        count=1,
        dtype=arr.dtype,
        crs="EPSG:32633",
        transform=from_bounds(501000, 5001000, 501320, 5001320, arr.shape[-1], arr.shape[-2]),
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)


def mosaic_chip(
    root: Path,
    nodata: dict[str, float | None],
    *,
    chip_id: str = CHIP,
    slots: tuple[str, ...] = ("q1", "q2", "q3", "q4"),
    preview_slot: str | None = "q3",
) -> Path:
    """A mosaic chip under ``root/chips/<square>/``: slot previews, mask and chip item.

    ``nodata`` gives each quarter's ``ftw:qN_nodata_pct`` (None leaves it out). The
    chip preview is recorded as drawn from ``preview_slot``, as older ftwd did from Q3.
    """
    chip_dir = root / "chips" / "33TXM" / chip_id
    chip_dir.mkdir(parents=True)
    for slot in slots:
        Image.new("RGB", (_SIZE, _SIZE), SLOT_COLOURS[slot]).save(
            chip_dir / f"{chip_id}_{slot}_image_s2.webp", "WEBP", lossless=True
        )
    mask = np.zeros((_SIZE, _SIZE), dtype="uint8")
    mask[20:24, 5:20] = 2
    _write_tif(chip_dir / f"{chip_id}_semantic_3_class.tif", mask)
    item = pystac.Item(
        id=chip_id,
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[10.0, 50.0], [10.01, 50.0], [10.01, 50.01], [10.0, 50.01], [10.0, 50.0]]
            ],
        },
        bbox=[10.0, 50.0, 10.01, 50.01],
        datetime=datetime(2024, 5, 1, tzinfo=UTC),
        properties={
            f"ftw:{q}_nodata_pct": value for q, value in nodata.items() if value is not None
        },
    )
    for slot in slots:
        item.add_link(pystac.Link(rel=f"ftw:{slot}", target=f"./{chip_id}_{slot}_s2.json"))
    if preview_slot is not None:
        refresh_chip_preview(item, chip_dir, preview_slot, redraw=True)
    write_item(item, chip_dir / f"{chip_id}.json")
    return chip_dir


def _props(chip_dir: Path, chip_id: str = CHIP) -> dict:
    return json.loads((chip_dir / f"{chip_id}.json").read_text())["properties"]


class TestBestSlotPreview:
    def test_empty_q3_gives_way_to_the_least_nodata_quarter(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 40.0, "q2": 10.0, "q3": 100.0, "q4": 60.0})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q2"

    def test_a_tie_keeps_q3(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 5.0, "q2": 5.0, "q3": 5.0, "q4": 5.0})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q3"

    def test_a_tie_without_q3_goes_to_the_fixed_order(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 0.0, "q2": 20.0, "q3": 50.0, "q4": 0.0})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q4"

    def test_all_quarters_empty_keeps_q3(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 100.0, "q2": 100.0, "q3": 100.0, "q4": 100.0})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q3"

    def test_a_quarter_without_a_preview_is_not_chosen(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(
            tmp_path, {"q1": 30.0, "q2": 0.0, "q3": 100.0, "q4": 50.0}, slots=("q1", "q3", "q4")
        )
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q1"

    @pytest.mark.parametrize(
        ("q3", "expected"), [(5.0, "q3"), (9.99, "q3"), (10.0, "q2"), (15.0, "q2")]
    )
    def test_q3_gives_way_only_when_tolerance_points_worse(
        self, tmp_path: Path, q3: float, expected: str
    ) -> None:
        assert PREVIEW_QUARTER_TOLERANCE_PCT == 10
        chip_dir = mosaic_chip(tmp_path, {"q1": 1.0, "q2": 0.0, "q3": q3, "q4": 0.5})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == expected

    @pytest.mark.parametrize(("q3", "best"), [(10.01, 0.01), (10.1, 0.1), (10.3, 0.3)])
    def test_a_decimal_gap_of_exactly_the_tolerance_moves(
        self, tmp_path: Path, q3: float, best: float
    ) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 50.0, "q2": best, "q3": q3, "q4": 50.0})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q2"

    def test_without_q3_the_clearest_quarter_wins(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(
            tmp_path, {"q1": 3.0, "q2": 2.5, "q3": 0.0, "q4": 3.0}, slots=("q1", "q2", "q4")
        )
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q2"

    def test_a_scene_beats_a_clear_q3(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 0.0, "q3": 0.0})
        Image.new("RGB", (_SIZE, _SIZE)).save(chip_dir / f"{CHIP}_harvest_image_s2.webp", "WEBP")
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "harvest"

    def test_unrecorded_nodata_is_measured_from_the_image(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": None, "q2": 60.0, "q3": 100.0, "q4": 80.0})
        _write_tif(chip_dir / f"{CHIP}_q1_image_s2.tif", np.ones((_SIZE, _SIZE), dtype="uint16"))
        assert quarter_nodata(_props(chip_dir), chip_dir, CHIP, "q1") == 0.0
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q1"

    def test_unknown_nodata_ranks_last(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": None, "q2": None, "q3": None, "q4": 99.0})
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "q4"

    def test_without_properties_the_tie_order_decides(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 0.0, "q3": 100.0})
        assert best_slot_preview(chip_dir, CHIP) == "q3"

    def test_a_scene_still_wins(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 0.0, "q3": 100.0})
        Image.new("RGB", (_SIZE, _SIZE)).save(chip_dir / f"{CHIP}_planting_image_s2.webp", "WEBP")
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) == "planting"

    def test_no_previews(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q3": 0.0}, slots=(), preview_slot=None)
        assert best_slot_preview(chip_dir, CHIP, _props(chip_dir)) is None


class TestTakesPreview:
    @pytest.mark.parametrize(("slot", "expected"), [("q1", True), ("q2", False), ("q4", False)])
    def test_a_quarter_replaces_q3_only_with_less_nodata(
        self, tmp_path: Path, slot: str, expected: bool
    ) -> None:
        # q2 ties Q3 and q4 has more: neither replaces it.
        chip_dir = mosaic_chip(tmp_path, {"q1": 10.0, "q2": 90.0, "q3": 90.0, "q4": 95.0})
        item = pystac.Item.from_file(str(chip_dir / f"{CHIP}.json"))
        assert takes_preview(item, chip_dir, slot) is expected

    @pytest.mark.parametrize(("q3", "expected"), [(5.0, False), (15.0, True)])
    def test_a_clearer_quarter_replaces_q3_only_beyond_the_tolerance(
        self, tmp_path: Path, q3: float, expected: bool
    ) -> None:
        chip_dir = mosaic_chip(tmp_path, {"q1": 0.0, "q2": 50.0, "q3": q3, "q4": 50.0})
        item = pystac.Item.from_file(str(chip_dir / f"{CHIP}.json"))
        assert takes_preview(item, chip_dir, "q1") is expected

    def test_q3_does_not_retake_from_a_better_quarter(self, tmp_path: Path) -> None:
        chip_dir = mosaic_chip(
            tmp_path, {"q1": 10.0, "q2": 50.0, "q3": 100.0, "q4": 50.0}, preview_slot="q1"
        )
        item = pystac.Item.from_file(str(chip_dir / f"{CHIP}.json"))
        assert item.assets["thumbnail"].extra_fields[PREVIEW_SLOT_FIELD] == "q1"
        assert takes_preview(item, chip_dir, "q3") is False


class TestImageNodataPct:
    def test_counts_the_nodata_share(self, tmp_path: Path) -> None:
        arr = np.ones((4, 4), dtype="uint16")
        arr[:2] = 0
        _write_tif(tmp_path / "a.tif", arr)
        assert image_nodata_pct(tmp_path / "a.tif") == 50.0

    def test_uses_the_declared_nodata(self, tmp_path: Path) -> None:
        arr = np.zeros((4, 4), dtype="uint16")
        arr[0] = 9
        _write_tif(tmp_path / "a.tif", arr, nodata=9)
        assert image_nodata_pct(tmp_path / "a.tif") == 25.0

    def test_missing_image(self, tmp_path: Path) -> None:
        assert image_nodata_pct(tmp_path / "missing.tif") is None
