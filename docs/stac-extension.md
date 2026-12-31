# FTW STAC Extension

This document describes the FTW (Fields of The World) STAC extension properties used by ftw-dataset-tools for satellite imagery metadata.

## Overview

The FTW extension adds properties to STAC items that describe:
- Crop calendar timing (planting/harvest dates)
- Image selection parameters
- Source imagery provenance

## Instance crop labels

An `instance_mask` pixel holds its field's id, so masks join back to the fields file.
When a chip's ids cannot give one instance per field piece (a repeated id, a
MultiPolygon whose parts don't touch, or an id that isn't a whole number in uint32
range), each connected piece is numbered 1..n instead, and the chip gets the lookup
below with `crop_column` null and no `crop_value`. Masks with a crop column always get
it. Parts touching at an edge or a corner are one piece; parts outside the chip don't
count. The GeoTIFF tag `ftw_instance_values` says which: `piece-id` (values are field
ids, no lookup) or `piece-lookup`.

The optional `instance_labels` asset references `{item_id}_instance_labels.json`
(`application/json`, roles `labels`, `metadata`):

```json
{
  "crop_column": "crop:name",
  "background_value": 0,
  "instances": [
    {"instance_value": 1, "field_id": "field-a", "crop_value": "Wheat"},
    {"instance_value": 2, "field_id": "field-b", "crop_value": null}
  ]
}
```

Join `instance_value` to this chip's `instance_mask` pixels. Source field IDs and
crop values are strings or null, without taxonomy conversion. Background and fields
with no remaining pixels are excluded; null crops mean unknown.

`skip_existing` regenerates missing or mismatched-column lookups. Rerun without
it after changing source values. Disabling labels removes them on the next mask run.

## Extension Prefix

All FTW properties use the `ftw:` prefix.

## Properties

### Crop Calendar Properties

Every chip item carries the WorldCereal crop calendar at its centre (0.5° grid), whatever
imagery it has, written by the `stac` stage when `stages.stac.crop_calendar` is on (the
default). A season the calendar has no data for at that location is left out.

| Property | Type | Description |
|----------|------|-------------|
| `ftw:summer_planting_day` | integer | Summer crops' start of season, day of year (1-366) |
| `ftw:summer_harvest_day` | integer | Summer crops' end of season, day of year (1-366) |
| `ftw:winter_planting_day` | integer | Winter crops' start of season, day of year (1-366); usually the autumn before harvest |
| `ftw:winter_harvest_day` | integer | Winter crops' end of season, day of year (1-366) |

### Parent Chip Item Properties

These properties are added to parent chip items after image selection:

| Property | Type | Description |
|----------|------|-------------|
| `ftw:calendar_year` | integer | Calendar year for the crop cycle (e.g., 2024) |
| `ftw:planting_day` | integer | Day of year (1-366) the planting scene window was centred on: the summer season's `ftw:summer_planting_day` |
| `ftw:harvest_day` | integer | Day of year (1-366) the harvest scene window was centred on: the summer season's `ftw:summer_harvest_day` |
| `ftw:stac_host` | string | Scene search backend used: "parquet-mirror" (the Sentinel-2 STAC-GeoParquet mirror, default) or "earthsearch" (the Earth Search API) |
| `ftw:cloud_cover_chip_threshold` | number | Chip-level cloud cover threshold percentage (0-100). Note: 2 means 2%, not 0.02 |
| `ftw:buffer_days` | integer | Search buffer in days around crop calendar dates |
| `ftw:num_buffer_expansions` | integer | Number of times to expand buffer if no cloud-free scenes found |
| `ftw:buffer_expansion_size` | integer | Days added to buffer on each expansion |
| `ftw:planting_buffer_used` | integer | Buffer in days that actually produced the planting scene |
| `ftw:harvest_buffer_used` | integer | Buffer in days that actually produced the harvest scene |
| `ftw:expansions_performed` | integer | Number of buffer expansions performed before a scene was found |
| `ftw:planting_cloud_cover` | number | Cloud cover percentage of the selected planting scene |
| `ftw:harvest_cloud_cover` | number | Cloud cover percentage of the selected harvest scene |

### Quarterly Mosaic Mode

With `--imagery-mode mosaics` (config `stages.select_images.imagery_mode: mosaics`) a chip
gets four images, Q1-Q4 of one year, from the Sentinel-2 quarterly cloudless mosaics. The
slots are `q1`..`q4`, so links are `ftw:q1`..`ftw:q4`, assets `q1_image`..`q4_image` and
files `{item_id}_q1_s2.json` / `{item_id}_q1_image_s2.tif`. The crop-calendar and cloud
properties above belong to scenes and are not written for mosaics.

| Property | Item | Type | Description |
|----------|------|------|-------------|
| `ftw:mosaic_requested_year` | parent | integer | Mosaic year the selection asked for |
| `ftw:mosaic_year` | parent | integer | Mosaic year used; always the requested year (older catalogs may differ) |
| `ftw:imagery_year` | child | integer | Mosaic year of this quarter's image |
| `ftw:season` | child | string | `q1`..`q4` |
| `ftw:source` | child | string | `sentinel-2-mosaic` |
| `ftw:mosaic_tile` | child | string | Mosaic tile id, e.g. `31UGR_0_0`; for a quarter built from several tiles, the primary one |
| `ftw:mosaic_tiles` | child | array of strings | Only on a quarter built from several tiles: every tile, primary first. Absent means the one `ftw:mosaic_tile` |
| `ftw:nodata_pct` | child | number | Share of the chip (0-100) the quarter's mosaic has no data for (cloudy all quarter, or past the tile's edge); the pixels are nodata (-32768) |

Child items carry `start_datetime`/`end_datetime` for the quarter instead of `datetime`.

Mosaic tiles are clipped to their 100 km MGRS square and overlap their neighbours by
only ~60 m, and some squares on a UTM zone's western edge have no tile. A chip that no
single tile contains gets its quarter from the smallest set of tiles that covers it
together, usually two. Tiles in the chip's own UTM zone rank first, then those covering
more of the chip. Each pixel comes from the first tile, in that order, with data
there, warped onto the chip's grid like a single tile. Each remote band asset of such
a child (until the download replaces them, or kept with `--keep-remote-refs`) has the
primary tile's `href` and lists every tile's href, primary first, in `ftw:mosaic_hrefs`;
the `href` alone is not the whole image. `start_datetime`/`end_datetime` span every
tile's, and `ftw:nodata_pct` is measured on the combined image (on the chip's 10 m
grid).

### Both Imagery Modes

A chip can hold scenes and mosaics side by side (`--imagery-mode scenes --imagery-mode
mosaics`, config `imagery_mode: [scenes, mosaics]`). Their slots, links, assets, files and
properties do not overlap, so each mode's selection is recorded, replaced and cleared on
its own; re-selecting one mode never touches the other.

| Property | Item | Type | Description |
|----------|------|------|-------------|
| `ftw:imagery_modes` | parent | array of string | Modes whose selection is complete on the chip, in run order: `["scenes"]`, `["mosaics"]` or `["scenes", "mosaics"]`. Derived from the `ftw:<slot>` links |
| `ftw:preview_slot` | parent `thumbnail` asset | string | Slot the chip preview was drawn from, e.g. `planting` or `q2` |
| `ftw:preview_stretch` | `thumbnail` assets of background chips | string | `fixed`: drawn at one stretch for every chip (reflectance 0 to 0.3, gamma 0.7), not the chip's own percentiles |

The parent's `start_datetime`/`end_datetime` span every selected image of both modes. The
chip preview (`thumbnail`) comes from a scene (planting, else harvest) when one has a
preview, else from Q3, unless Q3's nodata is at least 10 percentage points above the
clearest quarter's (`ftw:q1_nodata_pct` to `ftw:q4_nodata_pct`, measured from the quarter's
image when the chip has none). Then it comes from the clearest quarter, ties going to Q2,
Q4, then Q1, and from the clearest quarter as well when the chip has no Q3 preview. The
slot that drew it is recorded as `ftw:preview_slot`.
Catalogs built when mosaic chips were always previewed from Q3 are brought up to date in
place by `ftwd redraw-previews <catalog_dir>`, which redraws only the chips whose quarter
changes (and overlays older than their mask) from the slot previews on disk.
A thumbnail without that field predates it and counts as a scene's. Clearing the mode that
drew the preview redraws it from the other mode.

Without an explicit year each mode keeps the year its selection on the chip recorded
(`ftw:calendar_year`, `ftw:mosaic_requested_year`), else uses the chip id's year. A chip
with neither is skipped. Mosaics are only ever selected for that one year, never a nearby
one. A selection recorded for another year conflicts.

Clipped mosaic images keep the source encoding: `int16`, nodata `-32768`, reflectance =
value x 0.0001 with no offset, recorded as GDAL scale/offset and in `raster:bands`.

### Build-time Chip Item Properties

These properties are set when the chip items are generated from the chips GeoParquet,
independently of imagery:

| Property | Type | Description |
|----------|------|-------------|
| `ftw:split` | string | Train/val/test split assignment: "train", "val", or "test". Only on datasets built with `stages.splits.split_type`, which is off by default: the benchmark's splits live in its root chips table (`ftwd chips-table`) |
| `ftw:field_coverage_pct` | number | Percentage of the chip covered by field polygons |
| `ftw:label_extent_pct` | number | Percentage of the chip inside the label extent (present only for datasets built with `label_extent` or `admin_extent`) |
| `ftw:hcat_dominant_code` | integer | HCAT code with the largest area share in the chip |
| `ftw:hcat_dominant_name_en` | string | English name of the dominant HCAT code |
| `ftw:hcat_dominant_pct` | number | Area share (0-100) of the dominant HCAT code |
| `ftw:hcat_top` | array | Top HCAT codes by area, each `{code, name_en, pct}` |
| `ftw:scale_score` | number | Stable hash score in [0, 1) of the chip's 3x3 block (present only for scaled datasets) |
| `ftw:landcover_year` | integer | Year of the Impact Observatory land-cover map the chip was read from |
| `ftw:landcover_year_exact` | boolean | `true` when `ftw:landcover_year` is the dataset year; `false` when the nearest available year was used |
| `ftw:landcover_dominant_code` | integer | Impact Observatory class value covering most of the chip |
| `ftw:landcover_dominant_name` | string | Name of the dominant class |
| `ftw:landcover_dominant_pct` | number | Share (0-100) of the chip's valid pixels in the dominant class |
| `ftw:landcover_classes` | array | Every class in the chip, largest first, each `{code, name, pct}` |
| `ftw:admin_nearest_km` | number | Distance in km from the chip's centre to the GAUL unit its `ftw:admin*` names come from, for a background chip that touches no unit (at sea) and is named after the nearest one within 25 km. Absent on every other chip |
| `ftw:background` | boolean | `true` on a background chip (built with `stages.chips.background_cells`): a grid cell with no field after the class filter, so its masks are all background |
| `ftw:source_dataset` | string | For a background chip, the dataset whose region and year it was selected for |
| `ftw:background_class` | string | For a background chip: `land` (at least 99% inside admin units, lakes inside them included), `coastal` (partly inside) or `ocean` (outside every unit) |

The `ftw:hcat_*` properties are only present when the field polygons carry the fiboa
HCAT extension (an `hcat:code` column); otherwise crop composition is skipped and these
properties are omitted from the item. The name falls back to the `hcat:name` column when
`hcat:name_en` is absent. The percentages are shares of the chip's total field-covered
area, so they sum below 100 when some of the fields in the chip carry no HCAT code. This
is a different denominator from `ftw:field_coverage_pct`, which is a share of the chip's
own area: a chip that is 20% fields, all of them wheat, has
`ftw:field_coverage_pct: 20` and `ftw:hcat_dominant_pct: 100`.

The `ftw:landcover_*` properties are only present when land cover is enabled
(`stages.chips.land_cover: true`, `ftwd create-dataset --land-cover`, or
`ftwd add-land-cover`). They come from the Impact Observatory
[10m Annual Land Use Land Cover (9-class) V2](https://planetarycomputer.microsoft.com/dataset/io-lulc-annual-v02)
maps (Impact Observatory and Esri, CC-BY-4.0), read from Microsoft Planetary Computer.
Every chip in every dataset uses this one product, so the class codes mean the same thing
across datasets:

| Code | Class |
|------|-------|
| 1 | Water |
| 2 | Trees |
| 4 | Flooded vegetation |
| 5 | Crops |
| 7 | Built area |
| 8 | Bare ground |
| 9 | Snow/ice |
| 10 | Clouds |
| 11 | Rangeland |

IO publishes one map per year, 2017-2023. A chip uses the map for the dataset year when
there is one. Otherwise it uses the nearest year (the later one on a tie), and
`ftw:landcover_year_exact` is `false` because the land may have changed in between: a 2025
dataset reads the 2023 map, a 2014 dataset the 2017 map. Filter on
`ftw:landcover_year_exact = true` for exact matches only, or compare `ftw:landcover_year`
with `ftw:calendar_year` to allow a tolerance. The properties are omitted only where IO has
no data for the chip.

The percentages are shares of the chip's valid land-cover pixels (IO's nodata value 0 is
left out), so they sum to ~100. A pixel counts when its centre is inside the chip. As
with the other properties, a share is rounded to 2 decimals, so a class present on a
handful of pixels can show `pct: 0.0`.

### Child S2 Item Properties

These properties are added to child Sentinel-2 items (planting and harvest):

| Property | Type | Description |
|----------|------|-------------|
| `ftw:season` | string | Season identifier: "planting" or "harvest" |
| `ftw:source` | string | Image source identifier: "sentinel-2" |
| `ftw:calendar_year` | integer | Calendar year for the crop cycle |
| `ftw:cloud_cover_source` | string | Source of cloud cover value: "scene" or "pixel" |

Standard EO extension property:

| Property | Type | Description |
|----------|------|-------------|
| `eo:cloud_cover` | number | Cloud cover percentage of the source scene, rounded to 2 decimal places |

### Collection Properties

These are added to the chips collection (and, for `ftw:config`, to the root catalog too),
describing how the whole dataset was built:

| Property | Type | Description |
|----------|------|-------------|
| `ftw:split_type` | string | Split strategy used: `random-uniform`, `block3x3`, `block3x3-hash` or `predefined`. This and the next two are present only when a per-chip split was assigned (off by default) |
| `ftw:split_seed` | integer | Random seed used for split assignment |
| `ftw:split_percents` | integer[3] | Train/val/test split percentages |
| `ftw:chip_size_km` | number | Chip edge length in kilometres (2 for the FTW grid; smaller chips have longer ids, see below) |
| `ftw:mask_types` | string[] | Mask types generated for the dataset |
| `ftw:mask_resolution_m` | number | Mask pixel resolution in meters |
| `ftw:mask_boundary_width_m` | number | Width in meters boundary lines are burned at; absent when they are one pixel wide |
| `ftw:presence_only` | boolean | Whether labels are presence-only (semantic mask background is 3 instead of 0) |
| `ftw:label_extent` | boolean | `true` when the labels are complete only inside a label or administrative extent: semantic masks use 0 inside it and 3 (unknown) outside it. Absent otherwise |
| `ftw:min_coverage_pct` | number | Minimum field-coverage percentage required to keep a grid cell |
| `ftw:background` | boolean | `true` for a collection of background chips (`stages.chips.background_cells`); absent otherwise |
| `ftw:scale_percent` | number | Percent of 3x3 chip blocks kept (present only for scaled datasets) |
| `ftw:scale_min_blocks_per_square` | integer | Blocks always kept per MGRS 100 km square (present only for scaled datasets) |
| `ftw:scale_version` | string | Hash version used to score blocks (present only for scaled datasets) |
| `ftw:landcover_product` | string | Land-cover product behind the `ftw:landcover_*` item properties: `io-lulc-annual-v02` (present only when land cover is enabled, alongside a `derived_from` link to that collection) |
| `ftw:cloud_cover_chip_threshold` | number | Chip-level cloud cover threshold percentage (present only when scene selection is configured) |
| `ftw:nodata_max` | number | Maximum allowed nodata percentage (0-100) for a selected scene (present only when image selection is enabled) |
| `ftw:buffer_days` | integer | Search buffer in days around crop calendar dates (present only when scene selection is configured) |
| `ftw:num_buffer_expansions` | integer | Number of times to expand the buffer if no cloud-free scenes are found (present only when scene selection is configured) |
| `ftw:buffer_expansion_size` | integer | Days added to the buffer on each expansion (present only when scene selection is configured) |
| `ftw:config` | object | Config provenance for the run that produced the dataset (defaults resolved; file references as the config wrote them) |

With `stages.masks.drop_hidden_fields`, the `fields_filtered` asset carries
`ftw:hidden_fields_dropped` (integer): how many fields were left out of the masks,
boundary lines, per-chip outlines and chip statistics because at least `hidden_field_share` of their area
lay under fields the instance mask burns over them.
With `stages.masks.min_field_width`, it also carries `ftw:narrow_fields_dropped`
(integer): how many fields were left out of the masks, boundary lines, per-chip outlines and chip
statistics because they are narrower than that many metres (twice the area over the perimeter).

`license`, `providers`, `keywords`, `version` (from the
[version extension](https://github.com/stac-extensions/version)) and `updated` are not
`ftw:` properties; they come from the config's `metadata` block (see
`configs/examples/config.yaml`).

When the config sets `source_via`, the collection also gets a `via` link pointing at the
upstream collection:

```json
{"rel": "via", "href": "https://.../collection.json", "type": "application/json", "title": "Mapping Africa: crop field boundary labels for Africa, 2017-2023"}
```

The title is the config's `source_title`, or "Field boundary collection the chips were cut
from" when it has none.

`ftw:config` (the config with every default resolved; file references such as
`stages.masks.class_filter`, `stages.masks.label_extent` and `stages.chips.grid_file`
are recorded as the config wrote them, relative to the config file) additionally carries two
provenance keys describing where the input fields file came from:

| Key | Type | Description |
|-----|------|-------------|
| `source` | object | `href` (the source URL, or just the filename for a local input), `via` (the `source_via` value, or null), `sha256` and `size` of the fetched/local file, `fetched_at` (ISO 8601 UTC timestamp, or null if served from cache or a local file) |
| `ftwd_git_commit` | string \| null | Git commit `ftwd` was installed from, or null if it wasn't installed from a git checkout |

## Item Structure

### Parent Chip Item

After image selection, a parent chip item contains:

```json
{
  "id": "ftw-34UFF1628_2024",
  "type": "Feature",
  "properties": {
    "start_datetime": "2024-03-15T10:30:00Z",
    "end_datetime": "2024-09-28T10:28:00Z",
    "ftw:calendar_year": 2024,
    "ftw:planting_day": 75,
    "ftw:harvest_day": 274,
    "ftw:stac_host": "earthsearch",
    "ftw:cloud_cover_chip_threshold": 2.0,
    "ftw:buffer_days": 14,
    "ftw:num_buffer_expansions": 3,
    "ftw:buffer_expansion_size": 14,
    "ftw:planting_cloud_cover": 0.42,
    "ftw:harvest_cloud_cover": 1.13
  },
  "links": [
    {"rel": "ftw:planting", "href": "./ftw-34UFF1628_2024_planting_s2.json"},
    {"rel": "ftw:harvest", "href": "./ftw-34UFF1628_2024_harvest_s2.json"}
  ]
}
```

`start_datetime` / `end_datetime` span the acquisition dates of the two selected
scenes. Before selection they span the chip's crop calendar season (planting to harvest),
or the dataset extent where the calendar has no data or `stages.stac.crop_calendar` is false. The `ftw:planting` and `ftw:harvest` links are what mark a chip as having
imagery: `ftwd select-images` skips chips that already have both (use `--force` to
re-select).

### Child S2 Item

Child items reference the source Sentinel-2 scene and contain remote asset links:

```json
{
  "id": "ftw-34UFF1628_2024_planting_s2",
  "type": "Feature",
  "datetime": "2024-03-15T10:30:00Z",
  "properties": {
    "ftw:season": "planting",
    "ftw:source": "sentinel-2",
    "ftw:calendar_year": 2024
  },
  "assets": {
    "red": {"href": "https://earth-search.aws.element84.com/.../B04.tif"},
    "green": {"href": "https://earth-search.aws.element84.com/.../B03.tif"},
    "blue": {"href": "https://earth-search.aws.element84.com/.../B02.tif"},
    "nir": {"href": "https://earth-search.aws.element84.com/.../B08.tif"},
    "clipped": {
      "href": "./ftw-34UFF1628_2024_planting_image_s2.tif",
      "type": "image/tiff; application=geotiff; profile=cloud-optimized",
      "title": "Clipped 4-band image (red,green,blue,nir)",
      "roles": ["data"]
    }
  },
  "links": [
    {"rel": "ftw:parent_chip", "href": "./ftw-34UFF1628_2024.json"},
    {"rel": "via", "href": "https://earth-search.aws.element84.com/.../S2A_....json"}
  ]
}
```

## Asset Metadata

Every asset that points at a file ftwd itself writes (masks, clipped imagery, thumbnails,
parquet outputs) carries `type`, at least one role, and `file:size`
([file extension](https://github.com/stac-extensions/file)). Assets that reference remote
source scenes (the Sentinel-2 band assets on child items) are carried through as provided
by the upstream catalog. `file:checksum` (multihash sha2-256) is added when
`stages.stac.checksums: true`, and only to the assets the `stac` stage writes: the label
masks on chip items and the parquet collection assets (`fields`, `boundary_lines`,
`chips`, `items`). Clipped imagery and thumbnails never carry one, because the
`select_images` and `download_images` stages add those assets after `stac` has run.
Checksums are off by default because they are slow on large datasets.

Raster assets (masks and clipped imagery) carry `raster:bands`
([raster extension](https://github.com/stac-extensions/raster)) with `data_type`,
`nodata` when set, `spatial_resolution`, and `statistics` (minimum, maximum, mean,
stddev, and valid_percent whenever a value was excluded from them). The same statistics are embedded in the
COG as GDAL `STATISTICS_*` band tags, never in an `.aux.xml` sidecar.

They also carry their pixel grid, read from the file, so a reader can place a chip without
opening its rasters ([projection extension](https://github.com/stac-extensions/projection)
v2.0.0):

| Field | Where | Description |
|-------|-------|-------------|
| `proj:code` | chip item properties | CRS of the chip's masks, e.g. `EPSG:32634`, or `EPSG:4326` for a build with `stages.masks.utm: false`. Applies to every asset without its own. An asset carries its own when it differs, and all of a chip's masks do when they disagree (a rerun that rebuilt only some on another grid) |
| `proj:bbox` | asset | Bounds in that CRS: `[xmin, ymin, xmax, ymax]` |
| `proj:shape` | asset | `[height, width]` in pixels |
| `proj:transform` | asset | The six affine coefficients `[a, b, c, d, e, f]` in rasterio order |
| `proj:wkt2` | asset | The CRS, only when it has no authority code (`proj:code` is then `null`) |

The grid is on each asset because masks finer than 10 m (`stages.masks.resolution`) have
another shape and transform than the imagery. The `image` asset of a child item carries all
four fields itself. A `<season>_visual` asset is the whole remote scene, so it carries the
`proj:code` of the scene's own tile, which can be in the UTM zone next to the chip's, and no
grid. Previews are plain images without a CRS: the item's `proj:code` does not describe them.
In catalogs built before these fields existed, rerunning the STAC stage adds them to the chip
items. A child item gets them when its image is downloaded again (`--no-resume`).

Semantic mask assets add `classification:classes`
([classification extension](https://github.com/stac-extensions/classification)) on the
asset, as Portolan v0.3 reads it for a single-band asset, with a copy on
`raster:bands[0]` for older readers. Every class has a `name` and a `title`
(Background, Field, Field boundary, Unknown):

| Mask | Classes |
|------|---------|
| `semantic_2class_mask` | 0 background, 1 field. With `presence_only`, 3 `unknown` marks unlabelled pixels; the field boundary lines stay 0 |
| `semantic_3class_mask` | 0 background, 1 field, 2 boundary. With `presence_only`, 3 `unknown` replaces 0 (unlabelled pixels) |
| | With `label_extent`, both semantic masks keep 0 background inside the extent and add 3 `unknown` for unlabelled pixels outside it (`color_hint` `999999`); fields, boundaries (and the 2-class mask's 0 lines) are burned as usual everywhere. The instance mask, `decode_boundary` and `decode_distance` mark the same pixels unknown too (see below) |
| `instance_mask` | no class list; 0 marks non-field pixels and is the band's `nodata`; other values are instance ids. With `presence_only` or `label_extent`, 4294967295 (uint32 max, which no id takes) marks the pixels that are 3 in the 2-class mask; they are left out of the band statistics and the raster carries `FTW_UNKNOWN_VALUE=4294967295` |
| | Field ids that are float-like (e.g. `'111205887.0'`) or otherwise non-numeric are coerced to integers, or replaced with sequential ids (1..n) for that chip when any id in it can't be coerced. |
| `decode_boundary_mask` | 0 background, 1 boundary. With `presence_only` or `label_extent`, 3 `unknown` where the 2-class mask is unknown |
| `decode_distance_mask` | no class list; float32 in [0, 1] with a `decode_distance_max_px` dataset tag. With `presence_only` or `label_extent`, NaN (the band's `nodata`) where the 2-class mask is unknown; distances count to the nearest non-field pixel, 0 or unknown, as for any field |

The `items` asset on the chips collection is the stac-geoparquet mirror of the items,
with media type `application/vnd.apache.parquet` and role `collection-mirror`.

Parquet assets (fields, boundary lines, chips, items) also carry `table:columns` (name,
type) and `table:row_count` from the
[table extension](https://github.com/stac-extensions/table).

The docs stage adds two more asset shapes to the collection when it runs (see
[Output Layout](#output-layout) above):

| Asset key | Media type | Roles | Description |
|-----------|------------|-------|--------------|
| `chips_tiles` | `application/vnd.pmtiles` | `visual` | Vector tiles of the chips (`chips.pmtiles`) |
| `fields_tiles` | `application/vnd.pmtiles` | `visual` | Vector tiles of the fields (`fields.pmtiles`) |
| `style-<id>` | `application/vnd.mapbox.style+json` | `style`, plus `default` on the first style written | A MapLibre GL style JSON under `styles/`, e.g. `style-field-coverage` for `styles/field-coverage.json` |

`chips_tiles` and `fields_tiles` also carry `file:size`. Re-running the docs stage
replaces these assets and the `describedby`/`agents` links in place (matched by key, or
by `rel` + `href`) rather than duplicating them, and drops any tile, style or document
entry a previous run wrote that this run did not produce.

## Rendering

A chip item's own COGs are label masks and a 16-bit four-band scene stack, so a browser
that picks one to draw unaided shows a near-black square. Three pieces of metadata make a
chip item render meaningfully.

**Visual season assets.** Once imagery has been selected, the parent chip item carries
`planting_visual` and `harvest_visual`: the selected Sentinel-2 scene's true-colour COG
(Earth Search's `visual` asset), by absolute `https` href, with role `visual`, plus
`ftw:scene` (the source scene id) and the scene's `datetime`. They are the natural default
for a client that scores candidate assets by role. The downloaded, chip-clipped
`planting_image` / `harvest_image` assets keep role `data` and are unchanged.

**Colour hints.** Colours for the categorical masks come from
`classification:classes[].color_hint` (6-digit hex, no `#`) — this is the primary
rendering mechanism for those rasters. Field interiors are `009E73` and boundaries
`D55E00` (Okabe-Ito, colour-blind safe); background carries no hint, because it is meant
to be transparent rather than coloured (the renders' `colormap` makes it so).

**Renders.** Items carry `renders` under `properties` and the collection carries it at the
top level, as the [render extension](https://github.com/stac-extensions/render) v2.0.0
schema requires for each type. The categorical masks get a `colormap` (value → RGBA, the v2.0.0
form) built from their `classification:classes`: a class with a `color_hint` is drawn in
it with alpha 255, every other class is `[0, 0, 0, 0]` (transparent). There is no `nodata`
on them: 0 is a real class, and viewers show a render's `nodata` as the asset's nodata value.
Only the continuous rasters get a ramp, and a chip that has season imagery also
gets a true-colour render per season:

| Render | Assets | Definition |
|--------|--------|------------|
| `semantic_2class` | `semantic_2class_mask` | `colormap` from the classes |
| `semantic_3class` | `semantic_3class_mask` | `colormap` from the classes |
| `decode_boundary` | `decode_boundary_mask` | `colormap`: `0` transparent, `1` boundary colour; with `presence_only` or `label_extent`, `3` (unknown) transparent too |
| `decode_distance` | `decode_distance_mask` | `rescale: [[0, 1]]`, `colormap_name: viridis`; 0 is a boundary pixel, so no `nodata`, except `nodata: "nan"` when the dataset has unknown pixels (the file stores them as NaN) |
| `instance` | `instance_mask` | `rescale: [[band minimum, band maximum]]`, `nodata: 0` (the file declares it too), `colormap_name: viridis` |
| `planting_rgb` | `planting_image`, else `planting_visual` | `bidx` + `rescale` — see below |
| `harvest_rgb` | `harvest_image`, else `harvest_visual` | `bidx` + `rescale` — see below |

The semantic colormap follows the dataset's class list. Normally it is `0` transparent,
`1` field green, and for the 3-class mask `2` boundary orange. With `presence_only` set
background is 3 and is the `unknown` class: it covers most of a chip, so it stays
transparent like background, and the 2-class mask's `0` (boundary lines) is transparent too.
With `label_extent`, `0` is transparent and the `unknown` area outside the extent (3) is
drawn in the grey `color_hint` its class carries.

Instance ids are global rather than per-chip, so the instance mask's background is excluded
from its embedded statistics: the render then stretches from the chip's smallest field id
to its largest instead of from zero, and a chip whose ids all sit in the hundreds of
thousands still shows its fields apart. Where those statistics are missing or degenerate
the render falls back to `[[0, 1]]`.

The unknown value of the instance mask (4294967295) is left out of those statistics too, but a
viewer still draws it: above the stretch, so in the ramp's top colour. Read the band's
`FTW_UNKNOWN_VALUE` tag, or use the semantic mask, to tell unknown pixels from the highest id.

Masks written before this behaviour existed carry statistics that include the background
and so still yield a `[[0, maximum]]` stretch, and presence-only instance masks from then
use 3 as background. Re-run the `masks` stage (then `stac`) to pick up both.

Item mask renders are keyed by mask kind and only cover the masks that chip actually has;
the collection mirrors the same definitions keyed by asset name, as a default for clients
that read the collection first. The collection's instance render carries no `rescale` at
all — there is no meaningful collection-wide id range — so use the item's. The season
renders below are item-level only: they depend on per-chip imagery and statistics, so the
collection has no equivalent.

### Season imagery renders

`planting_rgb` and `harvest_rgb` are true colour, titled `"<Season> season (true colour)"`.
One is emitted per season the chip has imagery for, drawn from whichever asset that season
has:

- **`<season>_image`** — the chip-clipped GeoTIFF, when it is on disk. `bidx` selects the
  red, green and blue bands **by name**, read from the band descriptions the download
  stage writes into `raster:bands[].description`; a file written without any descriptions
  falls back to its first three bands. A stack whose named bands do not include all of
  red, green and blue (`--bands nir,red,green`, say) is *never* guessed at — the season
  falls back to its `visual` asset instead of publishing false colour under a true-colour
  title. `rescale` is per band, taken from that band's own embedded statistics and clipped
  to `mean ± 2σ` within the band's extremes, so one bright cloud edge does not crush the
  image; a band with no mean/stddev, or whose clipped range collapses, uses its raw
  minimum/maximum. `nodata` is published only when all three colour bands declare the same
  fill (0 for an all-reflectance stack; a stack sharing `scl`/`cloud`/`aot` declares none,
  because 0 is a real measurement there).
- **`<season>_visual`** — the full scene's true-colour COG, used when the chip has a
  selection but no local download. It is 8-bit, so its stretch is fixed:
  `bidx: [1, 2, 3]`, `rescale: [[0, 255], [0, 255], [0, 255]]`, `nodata: 0`. A COG reader
  only fetches the tiles the chip covers.

**`portolan:render_order`.** An item that has season imagery also carries this property: an
array of keys **into that item's own `renders` object, bottom first**, naming the layer
stack a viewer should open the chip on. It is always the season's true-colour imagery with
the field labels drawn over it:

```json
"portolan:render_order": ["planting_rgb", "instance"]
```

The base layer is `planting_rgb` when the chip has planting imagery, else `harvest_rgb`.
The overlay is `instance` when the chip has an instance mask — each field a distinct
colour, the background transparent, so the imagery shows between fields — falling back to
`decode_boundary` (an outline) and then `semantic_2class`; a chip with none of the three
carries the base layer alone. Every key names a render of the same item, and the
overlay's `nodata` makes its background transparent so the imagery shows through.

The property is **absent** on a chip with no season imagery of any kind: a mask-only stack
would show nothing a viewer's single-asset default does not already show.

This is a browser-side Portolan convention, pending standardisation in portolan-spec issue
#41, and it costs nothing to a reader that does not know it: a client that ignores the property keeps
its own default asset choice, a key naming no render is skipped, and a render whose assets
cannot be drawn contributes nothing.

## Output Layout

The output directory is a self-contained STAC collection. `collection.json` sits at the root, and chip items are organized into sub-catalogs by MGRS 100 km square to keep directory sizes manageable:

```
{name}/
├── collection.json                   # STAC collection root
├── {name}_fields.parquet             # Field boundaries in EPSG:4326
├── {name}_fields_filtered.parquet    # Filtered fields (class filter, min_field_width, drop_hidden_fields)
├── {name}_chips.parquet              # Chip definitions with field coverage stats
├── {name}_boundary_lines.parquet     # Boundary lines from vector data
├── items.parquet                     # Collection mirror (STAC items as Parquet; only if any chip has masks)
├── README.md                         # What the collection contains (docs stage)
├── AGENTS.md                         # Schema, quality notes, executed example queries (docs stage)
├── chips.pmtiles                     # Chip vector tiles (docs stage; only when tippecanoe ran)
├── fields.pmtiles                    # Field vector tiles (docs stage; only when tippecanoe ran)
├── styles/                           # MapLibre GL styles for the PMTiles (docs stage)
│   └── {style_id}.json               # e.g. split.json, field-coverage.json, dominant-crop.json, crops.json, outline.json
└── chips/
    ├── {mgrs100k}/
    │   ├── catalog.json              # Sub-catalog for MGRS 100 km square
    │   └── {item_id}/                # Item JSON and its assets, flat, side by side
    │       ├── {item_id}.json                   # Chip item
    │       ├── {item_id}_{mask_type}.tif        # Masks (if masks generated)
    │       ├── {item_id}_{season}_s2.json       # Scene items (if imagery selected)
    │       ├── {item_id}_{season}_image_s2.tif   # Clipped imagery (if downloaded)
    │       ├── {item_id}_{season}_image_s2.webp  # Previews (if downloaded)
    │       └── {item_id}_overlay.webp            # Preview with the mask drawn over it
    └── other/                        # For non-FTW grid ids
        ├── catalog.json
        └── {item_id}/...
```

**Docs stage outputs** (the final `docs` stage, run by both `ftwd run` and
`ftwd create-dataset`): `README.md` and `AGENTS.md`
are generated from the collection's measured contents and linked from `collection.json`
via `describedby` and `agents` links, respectively. `chips.pmtiles` / `fields.pmtiles` and
the styles under `styles/` are only written when the `tippecanoe` binary is available (or
`stages.docs.pmtiles` is not set to `false`); each style is registered as a `style-<id>`
asset on the collection. Every STAC object this tool writes — the collection, every
sub-catalog and every item — declares the
[Portolan schema](https://schemas.portolan-sdi.org/portolan/v0.1.2/schema.json) URI in
`stac_extensions`.

**MGRS square rule:** The sub-catalog id is the MGRS 100 km square extracted from FTW grid ids (e.g., `33UXP` from `ftw-33UXP0410`). Grid ids that don't match the FTW naming convention are placed under `other`.

**Items parquet:** The `items.parquet` asset with role `collection-mirror` exists only if at least one chip item has masks. It is a geoparquet mirror of all chip items in the collection.

**Item assets:** The collection's `item_assets` declares the possible assets on chip items: mask types (`instance_mask`, `semantic_2class_mask`, `semantic_3class_mask`, `decode_boundary_mask`, `decode_distance_mask`), imagery (`planting_image`, `harvest_image`), and `thumbnail`. The classified mask entries carry the same `classification:classes` as the items, so a client can draw a legend from the collection alone.

**Chip previews:** Every chip item carries a `thumbnail` asset of media type `image/webp` —
the mask overlay (`{item_id}_overlay.webp`) when it could be drawn, otherwise the plain
planting preview (`{item_id}_planting_image_s2.webp`). A browser rendering a collection
loads one per card, so this is the most-fetched image in a catalog; WebP runs 25-35%
smaller than JPEG at equivalent quality. Catalogs built before that switch carry `.jpg`
previews, which the rest of ftwd no longer reads; convert one in place with
`ftwd convert-previews <catalog_dir>`, which re-renders each preview from the imagery it
was made from and removes the superseded `.jpg`.

Start with `ftwd -v convert-previews <catalog_dir> --dry-run` to inspect planned work and
skips; remote reads can still fail during conversion. Existing thumbnail checksums are
recomputed for WebP. Missing local JPEG references are repaired when source imagery is
available. Upload the converted catalog before separately removing old objects from the
bucket, then rebuild STAC to refresh the collection's asset definitions.

**Collection reference:** Every chip item carries a `collection` field and link pointing to the dataset collection (the one holding `collection.json`). The collection's `root` link points to itself (downstream Portolan catalogs rewrite `root` when ingesting the output).

## Link Relations

| Relation | Description |
|----------|-------------|
| `ftw:planting` | Links a parent chip item to its planting-season S2 child item |
| `ftw:harvest` | Links a parent chip item to its harvest-season S2 child item |
| `ftw:parent_chip` | Links a child S2 item back to its parent chip item |
| `via` | Links to the original source STAC item in the remote catalog |

## Asset Roles

| Asset Key | Description |
|-----------|-------------|
| `red` | Red band (B04) |
| `green` | Green band (B03) |
| `blue` | Blue band (B02) |
| `nir` | Near-infrared band (B08) |
| `scl` | Scene Classification Layer |
| `cloud_probability` | Cloud probability mask |
| `clipped` | Local clipped multi-band image (after download) |
| `planting_visual` / `harvest_visual` | The season's source scene as a true-colour COG (role `visual`, remote href) |

## File Naming Convention

All files include the calendar year for consistency. Chip item files and their assets live in `chips/{mgrs100k}/{item_id}/`:

- Parent item: `chips/{mgrs100k}/{item_id}/{item_id}.json`
- Child S2 items: `chips/{mgrs100k}/{item_id}/{item_id}_{season}_s2.json`
- Clipped imagery: `chips/{mgrs100k}/{item_id}/{item_id}_{season}_image_s2.tif`
- Mask files: `chips/{mgrs100k}/{item_id}/{item_id}_{mask_type}.tif`

where `{mgrs100k}` is the MGRS 100 km square (or `other` for custom grids) and `{item_id}` is the chip identifier.

### Chip ids

A chip id is `ftw-{mgrs100k}{easting}{northing}`: the south-west corner of the chip as an
offset inside its MGRS 100 km square. The offsets use the coarsest MGRS precision that places
every corner of the dataset's chip size (`ftw:chip_size_km`) exactly, so the digit count grows
as chips shrink below 1 km:

| Chip size | Digits per axis | Example |
|-----------|-----------------|---------|
| Whole kilometres (the 2 km FTW grid) | 2 (1 km) | `ftw-33UXP0410` |
| Multiples of 100 m (e.g. 0.5, 0.1 km) | 3 (100 m) | `ftw-33UXP041100` |
| Multiples of 10 m (e.g. 0.25 km) | 4 (10 m) | `ftw-33UXP04101000` |
| Any other whole metre (e.g. 0.256 km) | 5 (1 m) | `ftw-33UXP0410010000` |

An id names a corner, not a size: the same corner has the same id at every chip size that shares
its precision, so read `ftw:chip_size_km` to know a chip's extent.

## Future Work

A formal STAC extension schema will be published at:
- Repository: `fieldsoftheworld/ftw-stac-extension`
- Based on: `stac-extensions/template`

The extension will include:
- JSON Schema definitions
- Validation examples
- Best practices documentation
