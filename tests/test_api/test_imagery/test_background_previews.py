"""Tests for redrawing background chips' previews at the fixed stretch."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from ftw_dataset_tools.api.imagery import background_previews
from ftw_dataset_tools.api.imagery.background_previews import (
    STRETCH_FIELD,
    restretch_background_previews,
)
from ftw_dataset_tools.api.imagery.thumbnails import generate_thumbnail

if TYPE_CHECKING:
    from pathlib import Path

CHIP = "ftw-33TVM0838_2020"
WATER = 200  # reflectance 0.02


def _tif(path: Path, value: int, count: int = 4, dtype: str = "int16", noise: int = 5) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=16,
        height=16,
        count=count,
        dtype=dtype,
        crs="EPSG:32633",
        transform=from_origin(0, 16, 1, 1),
    ) as dst:
        for band in range(1, count + 1):
            jitter = np.arange(256).reshape(16, 16) % noise
            dst.write((np.full((16, 16), value) + jitter).astype(dtype), band)


def make_chip(root: Path, *, checksum: bool = False) -> Path:
    """A background chip as the imagery stages leave it: four quarters with
    percentile-stretched previews, all-zero masks, and an overlay as its thumbnail."""
    chip = root / "chips" / "33TVM" / CHIP
    chip.mkdir(parents=True)
    for q in range(1, 5):
        tif = chip / f"{CHIP}_q{q}_image_s2.tif"
        _tif(tif, WATER)
        preview = generate_thumbnail(tif, chip / f"{CHIP}_q{q}_image_s2.webp")
        thumb = {
            "href": f"./{preview.name}",
            "type": "image/webp",
            "roles": ["thumbnail"],
            "file:size": preview.stat().st_size,
        }
        if checksum:
            thumb["file:checksum"] = "stale"
        child = {
            "type": "Feature",
            "id": f"{CHIP}_q{q}_s2",
            "assets": {"image": {"href": f"./{tif.name}"}, "thumbnail": thumb},
        }
        (chip / f"{CHIP}_q{q}_s2.json").write_text(json.dumps(child))
    _tif(chip / f"{CHIP}_semantic_3_class.tif", 0, count=1, dtype="uint8", noise=1)
    overlay = chip / f"{CHIP}_overlay.webp"
    overlay.write_bytes((chip / f"{CHIP}_q3_image_s2.webp").read_bytes())
    item = {
        "type": "Feature",
        "id": CHIP,
        "assets": {
            "thumbnail": {"href": f"./{overlay.name}", "ftw:preview_slot": "q3", "file:size": 1}
        },
    }
    (chip / f"{CHIP}.json").write_text(json.dumps(item))
    return chip


def _pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=float)


def test_redraws_every_preview_and_the_overlay_at_the_fixed_stretch(tmp_path: Path) -> None:
    chip = make_chip(tmp_path, checksum=True)
    assert _pixels(chip / f"{CHIP}_q1_image_s2.webp").std() > 30  # percentile noise

    result = restretch_background_previews(tmp_path, workers=2)

    assert (result.chips, result.previews, result.overlays, result.failed) == (1, 4, 1, 0)
    for q in range(1, 5):
        preview = chip / f"{CHIP}_q{q}_image_s2.webp"
        assert _pixels(preview).std() < 3
        thumb = json.loads((chip / f"{CHIP}_q{q}_s2.json").read_text())["assets"]["thumbnail"]
        assert thumb[STRETCH_FIELD] == "fixed"
        assert thumb["file:size"] == preview.stat().st_size
        assert thumb["file:checksum"] != "stale"
    overlay = chip / f"{CHIP}_overlay.webp"
    assert _pixels(overlay).std() < 3
    item = json.loads((chip / f"{CHIP}.json").read_text())["assets"]["thumbnail"]
    assert item[STRETCH_FIELD] == "fixed"
    assert item["file:size"] == overlay.stat().st_size


def test_a_rerun_redraws_nothing(tmp_path: Path) -> None:
    make_chip(tmp_path)
    restretch_background_previews(tmp_path)
    again = restretch_background_previews(tmp_path)
    assert (again.chips, again.previews, again.overlays) == (1, 0, 0)


def test_a_quarter_without_its_image_keeps_its_preview(tmp_path: Path) -> None:
    chip = make_chip(tmp_path)
    (chip / f"{CHIP}_q2_image_s2.tif").unlink()
    result = restretch_background_previews(tmp_path)
    assert result.previews == 3
    thumb = json.loads((chip / f"{CHIP}_q2_s2.json").read_text())["assets"]["thumbnail"]
    assert STRETCH_FIELD not in thumb


def test_a_chip_that_fails_is_counted_and_logged(tmp_path: Path, monkeypatch, caplog) -> None:
    make_chip(tmp_path)

    def broken(*_args, **_kwargs):
        raise background_previews.ThumbnailError("unreadable")

    monkeypatch.setattr(background_previews, "generate_thumbnail", broken)
    result = restretch_background_previews(tmp_path)
    assert (result.chips, result.failed) == (1, 1)
    assert any("not redrawn at the fixed stretch" in m for m in caplog.messages)


def test_a_build_without_chips_has_nothing_to_redraw(tmp_path: Path) -> None:
    assert restretch_background_previews(tmp_path).chips == 0
