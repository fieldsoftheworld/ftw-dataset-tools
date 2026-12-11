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
    assert any("previews not redrawn (unreadable)" in m for m in caplog.messages)


def test_a_build_without_chips_has_nothing_to_redraw(tmp_path: Path) -> None:
    assert restretch_background_previews(tmp_path).chips == 0


def test_a_plain_preview_thumbnail_is_marked_without_an_overlay(tmp_path: Path) -> None:
    chip = make_chip(tmp_path)
    item_path = chip / f"{CHIP}.json"
    item = json.loads(item_path.read_text())
    item["assets"]["thumbnail"]["href"] = f"./{CHIP}_q3_image_s2.webp"
    item_path.write_text(json.dumps(item))
    (chip / f"{CHIP}_overlay.webp").unlink()

    result = restretch_background_previews(tmp_path)

    assert (result.previews, result.overlays) == (4, 1)
    assert not (chip / f"{CHIP}_overlay.webp").exists()
    thumb = json.loads(item_path.read_text())["assets"]["thumbnail"]
    assert thumb[STRETCH_FIELD] == "fixed"
    assert thumb["file:size"] == (chip / f"{CHIP}_q3_image_s2.webp").stat().st_size


def test_a_thumbnail_from_a_slot_without_a_local_image_stays_as_drawn(tmp_path: Path) -> None:
    """The preview slot's image is gone (or never local, as a remote scene preview): its
    preview isn't redrawn, so neither is the thumbnail, and it isn't marked fixed."""
    chip = make_chip(tmp_path)
    (chip / f"{CHIP}_q3_image_s2.tif").unlink()
    before = (chip / f"{CHIP}_overlay.webp").read_bytes()

    result = restretch_background_previews(tmp_path)

    assert (result.previews, result.overlays) == (3, 0)
    assert (chip / f"{CHIP}_overlay.webp").read_bytes() == before
    thumb = json.loads((chip / f"{CHIP}.json").read_text())["assets"]["thumbnail"]
    assert STRETCH_FIELD not in thumb


def test_a_thumbnail_rewritten_without_the_mark_is_redrawn_alone(tmp_path: Path) -> None:
    """The stac stage rewrites the chip item's thumbnail asset without the mark: the next
    pass redraws the overlay from the fixed-stretch preview and leaves the quarters."""
    chip = make_chip(tmp_path)
    restretch_background_previews(tmp_path)
    item_path = chip / f"{CHIP}.json"
    item = json.loads(item_path.read_text())
    del item["assets"]["thumbnail"][STRETCH_FIELD]
    item_path.write_text(json.dumps(item))

    result = restretch_background_previews(tmp_path)

    assert (result.previews, result.overlays) == (0, 1)
    assert json.loads(item_path.read_text())["assets"]["thumbnail"][STRETCH_FIELD] == "fixed"


def test_a_chip_without_its_mask_is_reported(tmp_path: Path, caplog) -> None:
    chip = make_chip(tmp_path)
    (chip / f"{CHIP}_semantic_3_class.tif").unlink()
    result = restretch_background_previews(tmp_path)
    assert (result.previews, result.overlays, result.no_mask) == (4, 0, 1)
    assert any("no mask to draw its overlay from" in m for m in caplog.messages)


def test_only_the_listed_chips_are_redrawn(tmp_path: Path) -> None:
    make_chip(tmp_path)
    assert restretch_background_previews(tmp_path, chip_item_ids={"other"}).chips == 0
    assert restretch_background_previews(tmp_path, chip_item_ids={CHIP}).chips == 1


def test_is_background_collection(tmp_path: Path) -> None:
    from ftw_dataset_tools.api.imagery.background_previews import is_background_collection

    assert not is_background_collection(tmp_path)
    (tmp_path / "collection.json").write_text(json.dumps({"id": "x"}))
    assert not is_background_collection(tmp_path)
    (tmp_path / "collection.json").write_text(json.dumps({"id": "x", "ftw:background": True}))
    assert is_background_collection(tmp_path)


class TestDownloadRedraws:
    """``download_imagery_for_catalog`` (the pipeline, ``download-images`` and
    ``create-dataset``) redraws a background collection's previews, and only theirs."""

    def _download(self, tmp_path: Path, monkeypatch, background: bool) -> list:
        from types import SimpleNamespace

        from ftw_dataset_tools.api.imagery import download_workflow

        doc = {"id": "x", **({"ftw:background": True} if background else {})}
        (tmp_path / "collection.json").write_text(json.dumps(doc))
        calls: list = []
        child = SimpleNamespace(id=f"{CHIP}_q1_s2")
        monkeypatch.setattr(
            download_workflow,
            "find_s2_child_items",
            lambda *_a, **_k: [(child, tmp_path / "c.json")],
        )
        monkeypatch.setattr(download_workflow, "skip_download_reason", lambda *_a, **_k: "done")
        monkeypatch.setattr(download_workflow, "record_quarter_nodata", lambda *_a: 0)
        monkeypatch.setattr(
            download_workflow,
            "redraw_catalog_previews",
            lambda *_a, **_k: SimpleNamespace(redrawn=0, failed=0),
        )
        monkeypatch.setattr(
            download_workflow,
            "restretch_background_previews",
            lambda d, **kw: calls.append((d, kw)) or background_previews.RestretchResult(),
        )
        download_workflow.download_imagery_for_catalog(tmp_path, chip_item_ids={CHIP})
        return calls

    def test_a_background_collection_is_redrawn(self, tmp_path: Path, monkeypatch) -> None:
        calls = self._download(tmp_path, monkeypatch, background=True)
        assert [(d, kw["chip_item_ids"]) for d, kw in calls] == [(tmp_path, {CHIP})]

    def test_a_field_collection_keeps_its_previews(self, tmp_path: Path, monkeypatch) -> None:
        assert self._download(tmp_path, monkeypatch, background=False) == []
