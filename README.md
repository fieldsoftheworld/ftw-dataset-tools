# FTW Dataset Tools

CLI tools for creating the [Fields of the World](https://fieldsofthe.world/) benchmark dataset.

## Installation

```bash
uv pip install ftw-dataset-tools
```

Or for development:

```bash
git clone https://github.com/cholmes/ftw-dataset-tools
cd ftw-dataset-tools
uv sync --dev
```

`uv sync` creates a project virtual environment in `.venv`. Activate it so the
`ftwd` command and dependencies are on your `PATH`:

```bash
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows (PowerShell/cmd)

ftwd --help                      # verify it works
```

Alternatively, run commands without activating by prefixing them with `uv run`,
e.g. `uv run ftwd --help`.

## Usage

```bash
# Show available commands
ftwd --help
```

### run (config-driven workflow)

Run the whole pipeline from a single YAML config file instead of a long chain of
CLI flags. This keeps every setting in one place and records exactly what went
into a dataset: a fully-resolved copy of the config (all defaults filled in, plus
the `ftwd` version and a timestamp) is written to the output directory as
`ftwd-config.resolved.yaml` and embedded in the STAC root catalog under the
`ftw:config` field.

```bash
# Run the full pipeline from a config
ftwd run config.yaml

# Preview the resolved config and the stages that would run (no execution)
ftwd run config.yaml --dry-run

# List the pipeline stages in order
ftwd run config.yaml --list-stages

# Run or re-run a single stage (forced, even if disabled in the config)
ftwd run config.yaml --only masks

# Run from a stage to the end, or from the start through a stage
ftwd run config.yaml --from select_images
ftwd run config.yaml --through stac
```

Stages run in this order: `reproject`, `filter` (the class filter, a no-op without one),
`chips`, `scale` (keeps `stages.scale.percent` of the chip blocks), `splits` (only with
`stages.splits.split_type`), `boundaries`, `masks`, `stac`, `select_images`, `download_images`,
`docs`. Intermediate outputs follow a fixed
naming convention in the output directory, so individual stages can be re-run on
their own as long as their inputs already exist.

**Splits are off by default.** The benchmark's train/val/test splits live in its root chips
table ([chips-table](#chips-table)), one column per split scheme, so a dataset build assigns
none: the chips file has no `split` column, the items no `ftw:split`, the collection no
`ftw:split_type` / `ftw:split_seed` / `ftw:split_percents`, and the generated README, AGENTS,
styles and tiles say nothing about splits. Set `stages.splits.split_type` (or pass
`--split-type` to `create-dataset`) to assign a per-chip split as before; `predefined` keeps
the source's own split, which the root table reads as `split_predefined`. With the stage off,
the stac stage drops a `split` column an earlier run left in the chips file.

`select_images` searches for cloud-free Sentinel-2 scenes in the
[Sentinel-2 STAC-GeoParquet mirror](https://source.coop/portolan-mirrors/sentinel-2-catalog)
by default: partitioned parquet queried in place with DuckDB, no API and no rate
limit, so selection runs at 16 workers instead of the 4 the Earth Search API
tolerates. It reads the mirror's `sentinel-2-c1-l2a` collection (ESA's
Collection 1 reprocessing, one consistent baseline across the archive), the
same collection the Earth Search backend queries. Set
`stages.select_images.search_backend: earth-search` (or
`--search-backend earth-search` on `ftwd select-images`) to query the Earth
Search STAC API instead.

A chip that no mosaic tile, nor any set of tiles, of its year covers in some quarter is
dropped from the dataset: its row in the chips file, its folder (masks and item), its
sub-catalog link and its `items.parquet` row are removed. Each dropped chip is logged with the
reason and the summary counts them. This holds for `ftwd run` (also with `--chip-ids`, which
then skips the dropped chip in the later stages and on a rerun with the same list),
`create-dataset` and `ftwd select-images` on a dataset (not on a single chip). Selection takes
a mode's slots all or none (both seasons, or all four quarters), so such a chip has no imagery
at all. A chip is kept when its tiles exist but have more nodata than `nodata_max`, when its
selection failed (a rerun retries it), and in a run with both modes when it has scenes or scene
selection found none: that depends on the run's cloud limits and on reads that can fail.
After `ftwd select-images` drops chips, rerun the docs stage to update the README, AGENTS.md
and tiles. A rerun from `chips` brings a dropped chip back and drops it again, so the other
chips keep their splits; a rerun from `scale` or `splits` assigns splits without it.

Set `stages.stac.checksums: true` to add a `file:checksum` to the assets the `stac` stage
itself writes: the label masks on every chip item, and the parquet collection assets
(`fields`, `boundary_lines`, `chips`, `items`). Imagery and thumbnail assets do not get a
checksum, because `select_images` and `download_images` run after `stac` and add those
assets later. Checksums are off by default because hashing tens of thousands of COGs is
slow.

Chip items are written to render straight out of the box: each season's true-colour
source scene is mirrored onto the item as a `visual` asset, mask classes carry
`color_hint` colours, and `renders` supplies the class colormaps and the continuous colour ramps
(see [docs/stac-extension.md](docs/stac-extension.md#rendering)).

**docs stage.** The final stage turns what was measured about the collection into
ready-to-browse outputs. With [tippecanoe](https://github.com/felt/tippecanoe) on
`PATH` it tiles the chips and fields into `chips.pmtiles` / `fields.pmtiles`, then
writes up to five MapLibre GL styles under `styles/` — split (with a per-chip split), field coverage,
dominant crop, crops, and outline — each written only when the data and matching
tiles it needs are actually present, and each checked against the data so a style
never shows a legend entry that does not occur in the collection. Without
tippecanoe, tiling and styles are skipped with a warning and the rest of the stage
still runs. It also writes `README.md` and `AGENTS.md` at the collection root from
the same measured numbers; every example query in `AGENTS.md` is executed against
the collection before its first rows are inlined. Both documents and the tiles/styles
are registered on `collection.json` (`describedby` and `agents` links; `chips_tiles`,
`fields_tiles` and `style-<id>` assets). Control this with `stages.docs.pmtiles`
(`auto`, the default, builds tiles when tippecanoe is installed and warns otherwise;
`true` fails the run if tippecanoe is missing; `false` skips tiles and their styles
entirely) and `stages.docs.readme` / `stages.docs.agents` (each `true` by default).
The output directory gains:

```
├── README.md              # what the collection contains, from measured numbers
├── AGENTS.md              # schema, quality notes, and executed example queries
├── chips.pmtiles          # chip vector tiles (only if tippecanoe ran)
├── fields.pmtiles         # field vector tiles (only if tippecanoe ran)
└── styles/
    ├── split.json           # chips by train/val/test split (with a per-chip split)
    ├── field-coverage.json
    ├── dominant-crop.json
    ├── crops.json
    └── outline.json
```

Add a `metadata:` block (title, description, license, providers, keywords, version) to
make the output publishable; see `configs/examples/config.yaml`. The stac stage warns
when `license` is missing.

**Remote input.** `fields_file` may be an `https://` URL instead of a local
path, e.g. a harmonized fiboa collection file. Plain `http://` is rejected: the recorded
checksum should attest to bytes that could not have been swapped in transit. It is downloaded once into
`stages.fetch.cache_dir` (default `~/.cache/ftwd/sources`) as a file named by a hash of
the URL, and the cached copy is reused on later runs; set `stages.fetch.refresh: true`
to force a re-download. `ftwd run config.yaml --dry-run` prints the source and never
downloads it. Set `source_via` to the URL of the upstream collection to record it as a
`via` link on the output STAC collection, and `source_title` to that collection's title
to use it as the link's title. The resolved provenance
(`ftwd-config.resolved.yaml` and `ftw:config`) records a `source` block (`href`, `via`,
`sha256`, `size`, `fetched_at`) for both remote and local inputs — for a local input
`href` is just the filename, so the build machine's directory layout is not published — plus
`ftwd_git_commit` when `ftwd` itself was installed from a git checkout.

**Crop composition.** When the fields file carries the fiboa HCAT extension
(an `hcat:code` column, plus optionally `hcat:name_en`), the chips stage computes each
chip's area-weighted crop composition from the same class-filtered field polygons the
masks are burned from: the dominant HCAT code, its English name and share, and the top
five codes by area, written to the chips GeoParquet as `hcat_dominant_code`,
`hcat_dominant_name_en`, `hcat_dominant_pct` and `hcat_top`. These carry through to the
STAC chip items as `ftw:hcat_dominant_code`, `ftw:hcat_dominant_name_en`,
`ftw:hcat_dominant_pct` and `ftw:hcat_top` (see [docs/stac-extension.md](docs/stac-extension.md)).
The name falls back to the `hcat:name` column when `hcat:name_en` is absent. The
percentages are shares of the chip's total field-covered area, so they sum below 100 when
some of the fields in the chip carry no HCAT code. Note that this is a different
denominator from `field_coverage_pct`, which is a share of the chip's own area.
Datasets whose fields lack `hcat:code` skip this step with a note in the run output; set
`stages.chips.crop_stats: false` to disable it even when the column is present.

**Land cover (optional).** Set `stages.chips.land_cover: true` (or pass `--land-cover` to
`create-dataset`) to add each chip's land cover from the Impact Observatory 10 m annual
maps, read remotely from Microsoft Planetary Computer. The chips GeoParquet gets
`landcover_dominant_code`, `landcover_dominant_name`, `landcover_dominant_pct`, and
`landcover_classes` (every class as `{code, name, pct}`, shares of the chip's valid pixels),
and these carry through to the STAC items as `ftw:landcover_*`. IO has maps for 2017-2023:
a dataset year outside that range, or missing for a tile, uses the nearest year, recorded
in `landcover_year` with `landcover_year_exact: false` and a warning in the run output. See
[docs/stac-extension.md](docs/stac-extension.md) for the class codes. Off by default, since
it reads remote rasters for every chip.

To add land cover to a dataset that is already built, without redoing the chips stage:

```bash
ftwd add-land-cover output/austria_chips.parquet --year 2020
# then, with stages.chips.land_cover: true in the config, republish the items:
ftwd run config.yaml --only stac
```

The config decides what is published: with `land_cover: false`, the stac stage drops the
columns again.

**Resuming past the chips stage.** The chips GeoParquet is written by the chips stage and
reused as-is by every later stage, so a run started with `--from` or `--stage` after
`chips` publishes whatever that file already holds. Turning `stages.chips.crop_stats` or
`stages.chips.land_cover` off is handled: the stac stage drops any stale columns before
publishing. Other
chips settings are not — change `min_coverage`, `drop_border_chips`, `border_gap_chips`,
`countries`, `grid_file` or the class filter and you must re-run the `chips` stage for the change to
reach the output.

**Building some chips.** `--chip-ids FILE` (one grid id per line, as in the chips file's
`id` column) makes the per-chip stages, `masks`, `stac`, `select_images` and
`download_images`, build only those chips; the other stages are unchanged. It is for adding
chips to a published collection without rebuilding the rest:

```bash
ftwd run config.yaml --only chips                     # the new chips file, in full
ftwd run config.yaml --from masks --through download_images --chip-ids new.txt
```

`collection.json`, its sub-catalogs and `items.parquet` then list the listed chips alone
(the extent and imagery item assets also count other chips on disk), so run it in a copy
of the published files and merge them into the published collection before publishing, and run `docs` on the
merged collection: `--chip-ids` refuses the docs stage. An id the chips file does not hold
at `min_coverage` is skipped with a warning (image selection drops chips that no mosaic
covers), and a list naming none of its chips is refused.

**Border chips.** `drop_border_chips` removes chips on the edge of a labelled cluster,
where part of the chip falls outside the labelled area and its unlabelled side would be
rasterised as background. Label collections are often sampled as separate blocks, so this
is applied per cluster rather than once over the whole dataset. `border_gap_chips`
(default 2) sets the widest unlabelled gap, in chips, that still counts as interior;
wider gaps are cluster edges. Gaps up to that width, and holes fully enclosed by labelled
chips such as lakes or towns, are treated as interior. Each chip is measured in its own
size, so the rule is the same at every latitude. Keep it at 2 or more when `min_chip_area` is on:
the chips it drops along a UTM zone seam leave a gap of up to two chips.

**Countries.** `countries: [ESP]` keeps only the chips whose centre is in the listed countries
(ISO 3166-1 alpha-3 codes as in `admin0_iso3`, so it needs `admin_names: true`). A chip whose
centre is in no country counts as in the one it overlaps most. A chip that touches no country is
kept, and a country that no chip is in is an error. Use it for presence-only datasets:
`ftwd chips-table` puts every district with a presence-only chip in train, so a few chips
across the border would move a neighbouring country's district out of val or test. Set it before
the first table build that has the dataset, since a district moved to train stays there.

#### Class filter (optional)

If your fields file has a crop-type / class column, you can restrict which
classes count as *field* vs *background*. Store the lists in their own YAML and
reference it under `stages.masks.class_filter` (path is relative to the config
file):

```yaml
# config.yaml
stages:
  masks:
    class_filter: class_filter.yaml

# class_filter.yaml
column: crop_type
include: [wheat, barley, maize]      # count as field
exclude: [urban, water, forest]     # count as background
```

The filter is applied up front, so coverage stats, boundary lines, and masks all
reflect only the included classes (the full, unfiltered fields file is still kept
and published as the STAC source asset). Every distinct non-null value in the
column must appear in `include` or `exclude` — any unlisted value aborts the run
so no class is silently mishandled. NULL class values are treated as background.
Values are compared as strings (numeric crop codes work). The same filter is
available on `create-dataset` via `--class-filter <path>`.
See [`configs/examples/class_filter.yaml`](configs/examples/class_filter.yaml).

`column` may also be a list of candidate names, tried in order — handy when the
same filter is reused across datasets that name the column differently:

```yaml
column: [crop_code, "crop:code"]   # use whichever one the fields file has
```

Two more optional keys cover sources where the class alone isn't enough:

```yaml
blank_column: "crop:name"          # where `column` is blank, the class is this column's value
max_area_ha: {rough pasture: 100}  # larger polygons of this `include` class are background
```

The values of `blank_column` go in the same `include` and `exclude` lists.

#### Label extent (optional)

Some label sets are complete only inside their own sample tiles: every field inside a
tile is drawn, nothing outside it is. Give the area where the labels are complete as
polygons (GeoParquet, EPSG:4326) under `stages.masks.label_extent` (path relative to the
config file):

```yaml
stages:
  masks:
    label_extent: sample_tiles.parquet
```

For national or sub-national registers whose labels stop at an administrative border,
`stages.masks.admin_extent` builds that extent automatically from FAO GAUL 2024 into
`<name>_admin_extent.parquet` (using ISO3 codes, `gaul1:<code>` or `gaul2:<code>`, plus
optional `exclude` units for uncovered islands or enclaves):

```yaml
stages:
  chips:
    drop_border_chips: false
  masks:
    admin_extent: [NLD] # or {region: [PRT], exclude: [gaul1:3720]}
```

`admin_extent` replaces `drop_border_chips`, so the two can't be combined. The extent includes
water next to the units that belongs to no other unit, so the sea stays background and only
other units' land becomes unknown.

Inside the extent an unlabelled pixel is background (0); outside it, unknown (3, the value
`presence_only` uses). A pixel is inside when its centre is. Field pixels and boundary
lines are burned as usual wherever they fall. Chips wholly outside the extent are dropped
in the chips stage; the rest get a `label_extent_pct` column (share of the chip inside,
0-100), published as `ftw:label_extent_pct`, and the collection gets
`ftw:label_extent: true`. It cannot be combined with `presence_only: true`. `min_coverage`
still applies, so set it to 0 to keep chips inside the extent that hold no fields.

All five mask types mark the unknown pixels, the same pixels the 2-class mask marks 3:
the semantic masks with 3, the instance mask with 4294967295 (the largest uint32; no field
id takes it, an id of exactly that is renumbered; 0 stays "not a field" and the band's
nodata, and the unknown pixels are left out of the band statistics), the DECODE boundary
with 3 and the DECODE distance with NaN (its declared nodata). The same holds for
`presence_only: true`, where every unlabelled pixel is unknown. Each such layer carries an
`FTW_UNKNOWN_VALUE` tag with its value. Fields are burned over the unknown area, so the DECODE
layers read unknown as non-field: a field next to unknown pixels has its ring there and its
distance counts to them, exactly as next to background. Only the unknown pixels themselves
differ (boundary 3, distance NaN).

Changing `label_extent` or `admin_extent` (or rewriting the extent file) changes the chips,
so rerun from the `chips` stage: the chips file records the extent file's sha256
(`label_extent_sha256`), and the `masks` and `stac` stages refuse a chips file built from
another extent or none. Semantic masks built with an extent carry the same sha256 in an
`FTW_LABEL_EXTENT` GeoTIFF tag, so `skip_existing` rebuilds any whose extent differs from
the current one.

Every mask records what it was burned from in an `FTW_FIELDS` tag (digests of the fields and
their boundary lines, and the value of unlabelled pixels), so `skip_existing` rebuilds masks
whose source, class filter or `presence_only` has changed, and once those from versions
without the tag. `ftwd run` exits
non-zero when any mask or image failed, after finishing its other stages.

Instance masks record the order overlapping fields are burned in as an `FTW_PAINT_ORDER` tag,
and a `{name}_fields_filtered.parquet` written with `drop_hidden_fields` records it too. When a
version of ftwd changes that order, `skip_existing` rebuilds the older masks, and the `chips`,
`boundaries` and `masks` stages refuse the older filtered fields: rerun from the `filter` stage.

See [`configs/examples/config.yaml`](configs/examples/config.yaml) for a fully documented config.
A minimal config:

```yaml
fields_file: austria_fields.parquet
output_dir: ./austria-dataset
name: austria
year: 2023

stages:
  select_images:
    enabled: true
  download_images:
    enabled: false
```

### inspect-fields

Quickly summarize a fields (Geo)Parquet file before building a dataset: columns,
per-column value counts and stats, and a geometry/CRS summary. Columns that look
like good class-filter candidates are highlighted, so this pairs well with the
class filter above.

```bash
# Summarize a fields file
ftwd inspect-fields austria_fields.parquet

# Show ALL values for a class column (handy when writing a class filter)
ftwd inspect-fields austria_fields.parquet -c crop:name --top 0

# Skip the geometry scan (faster), or emit machine-readable JSON
ftwd inspect-fields austria_fields.parquet --no-geometry
ftwd inspect-fields austria_fields.parquet --json
```

It reports row/column counts and file size; a geometry summary (geometry types,
total bounds, and CRS name/kind/EPSG); and, per column, the dtype, distinct and
null counts, plus value counts (categorical), min/max/mean/median/quantiles
(numeric), or the min→max range (temporal). High-cardinality unique columns are
detected as identifiers and their values are not dumped.

Options: `--top N` (max values per categorical column; `0` = all, safety-capped),
`-c/--column` (show all values for a column, repeatable), `--no-geometry`, `--json`.

### dedupe-fields

Chips, masks, field outlines and field embeddings join on the fields' `id`, so it must
be unique. `ftwd run` and `create-dataset` make it so right after writing
`{name}_fields.parquet`, before the class filter; `create-chips`, `create-boundaries`,
`create-masks` and `add-field-embeddings` refuse fields that repeat an id and point to
this command, which does the same to any fields file. A `ftwd run` that starts after
the reproject stage and runs the filter, chips, boundaries or masks stage refuses fields
(full or filtered) an older run left with repeated ids; the imagery, stac and docs
stages still run on them. Rerun such an output from the reproject stage, which rebuilds
every stage after it. `dedupe-fields` refuses to write over its input, since rewriting
`{name}_fields.parquet` in place would leave the chips, masks and outlines on the old ids.

```bash
ftwd dedupe-fields cz_2019.parquet cz_2019_unique.parquet
# Of several declarations for one parcel, keep one the class filter includes
ftwd dedupe-fields at_2024.parquet at_2024_unique.parquet --class-filter crops.yaml
```

Rows sharing an id are resolved by the first rule that fits them, comparing areas in an
equal-area CRS (EPSG:6933):

| Rule | When | Result |
|------|------|--------|
| exact | Same geometry and attributes; `metrics:*` within 0.01% | One row is kept |
| parts | Same attributes apart from `metrics:*`; interiors don't overlap (summed area minus the union's under 1% of the smallest part of at least 1 m², and never less than 1 m²); every row has the same `metrics:area` and the union is 0.5–2× it (rows without `metrics:area` are never parts) | One row: the valid union of the parts without slivers under 1 m², the source `metrics:area` and a recomputed bbox |
| same_parcel | The same polygon (union within 1% of the smallest row) with different attributes, like two declarations of one parcel | One row: one whose class passes the class filter if there is one, then the first by geometry WKB and attributes. The other rows' crop names (`crop:name`, else the filter column, else `hcat:name`), apart from the kept one's, go in the new list column `other_crop_names` (NULL when there are none) |
| renumbered | Anything else | Every row is kept as `<id>_1` … `<id>_k`, numbered by geometry WKB and attributes. `id` becomes text and every row gets `source_id`, the source's id |

`other_crop_names` and `source_id` are only added to files where their rule applied;
`source_id` is then on every row (equal to `id` unless the row was renumbered), so it is
the column to join back to the source with. Both are declared in the fiboa `collection`
metadata's `schemas:custom`, and the `pandas` metadata is updated to match. Each resolved row takes the place of its
group's first row and other rows keep their order, so the output does not depend on
how the source orders a group's rows. A file without duplicate ids is copied unchanged.
Missing ids are left alone. A file with duplicates is refused if it already has a
`source_id`, `other_crop_names` or `file_row_number` column, or if a `<id>_<n>` it
would write is already another row's id. DuckDB's own memory is capped at 4 GB on 4
threads, spilling to a folder beside the output; the process as a whole uses more (about
8 GB at peak for Austria's 2.9M fields and 10 GB for 10M, including a last pass that
restores the source's column types and nullability and writes zstd at level 6: Austria
2023 takes about 35 s and comes out at 841 MB from an 848 MB source). The geometry column
keeps the source's Parquet type: a GeoParquet 2.0 file's native `GEOMETRY` column stays
one, and a plain WKB column stays plain even when the source's Arrow schema calls it
`geoarrow.wkb`. A pandas categorical column comes back with only the categories in use,
in the order they first appear in the output, which may differ from the source's.

### create-dataset

Create a complete training dataset from a single fields file. This is the main command that orchestrates the entire pipeline.

```bash
# Basic usage (no per-chip split)
ftwd create-dataset austria_fields.parquet

# Specify output directory and dataset name
ftwd create-dataset fields.parquet --field-dataset austria --split-type block3x3 -o ./austria_dataset

# Custom split percentages
ftwd create-dataset fields.parquet --split-type random-uniform --split-percents 70 20 10

# Generate only specific mask types
ftwd create-dataset fields.parquet --split-type block3x3 --mask-types semantic_2_class,semantic_3_class

# For presence-only labels (background class = 3 instead of 0)
ftwd create-dataset fields.parquet --split-type block3x3 --presence-only

# If fields lack determination_datetime column, specify year
ftwd create-dataset fields.parquet --split-type block3x3 --year 2023

# Custom options
ftwd create-dataset fields.parquet --split-type block3x3 --min-coverage 1.0 --resolution 5.0 --workers 8

# Smaller chips for high-resolution imagery: 500 m chips (--km-size is in kilometres)
ftwd create-dataset fields.parquet --split-type block3x3 --km-size 0.5 --resolution 0.5
```

**Options:**
- `--split-type` - Assign a per-chip split (default: none; see "Splits are off by default" under [run](#run-config-driven-workflow)). Strategy: `random-uniform` (random assignment of chips), `block3x3` (3x3 blocks of chips assigned together for spatial coherence), `block3x3-hash` (3x3 blocks assigned by a stable hash, so a block keeps its split across scales) or `predefined`
- `--split-percents` - Train/val/test split percentages as three integers that sum to 100 (default: 80 10 10)
- `--mask-types` - Comma-separated list of mask types to generate: `instance`, `semantic_2_class`, `semantic_3_class` (default: all three)
- `--presence-only` - Flag indicating labels are presence-only; semantic mask background will be 3 instead of 0 (instance masks keep 0 for not a field, and mark unlabelled pixels 4294967295; DECODE layers mark them 3 / NaN)
- `--label-extent` - Polygon GeoParquet (EPSG:4326) inside which labels are complete; pixels outside become unknown and chips wholly outside are dropped
- `--admin-extent` - FAO GAUL 2024 unit(s) (`NLD`, `gaul1:<code>`, `gaul2:<code>`; repeatable or comma-separated) inside which labels are complete; `--exclude-admin-extent` leaves sub-units out
- `-o, --output-dir` - Output directory (defaults to `{input_stem}-dataset/`)
- `--field-dataset` - Dataset name for output filenames (defaults to input filename stem)
- `--year` - Year for temporal extent (only required if fields lack `determination_datetime` column)
- `--min-coverage` - Minimum coverage percentage (0-100) to include grids (default: 1.0)
- `--km-size` - Chip edge length in **kilometres** (default: 2.0). The 2 km FTW grid is cut to this size, so `0.1` gives 100 m chips; any whole number of metres up to 100 km works. Chips under 1 km get longer ids (see [Chip ids](#chip-ids))
- `--scale-percent` - Percent of 3x3 chip blocks to keep, chosen by a stable hash so smaller scales are subsets of larger ones (default: 100). `ftwd create-subset` applies the same to an existing chips file
- `--scale-min-blocks` - Blocks always kept per MGRS 100 km square when scaling (default: 1)
- `--resolution` - Pixel resolution in meters for masks (default: 10.0)
- `--workers` - Number of parallel workers (default: half of CPUs)
- `--skip-reproject` - Fail if input is not EPSG:4326 instead of auto-reprojecting
- `--checksums` - Add `file:checksum` (multihash sha256) to the assets written by the stac
  stage (source parquet, chips parquet, items parquet, masks); slow on large datasets.
  Imagery and thumbnails are written after the stac stage and do not get checksums.

**Output structure:**

The output directory is a self-contained STAC collection with chip items grouped into sub-catalogs by MGRS 100 km square:

```
{name}/
├── collection.json                   # STAC collection root
├── {name}_fields.parquet             # Field boundaries in EPSG:4326
├── {name}_fields_filtered.parquet    # Filtered fields (if class filter applied)
├── {name}_chips.parquet              # Chip definitions with field coverage stats
├── {name}_boundary_lines.parquet     # Boundary lines from vector data
├── items.parquet                     # Collection mirror (STAC items as Parquet; only if any chip has masks)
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

The MGRS square (e.g., `33UXP`) is extracted from FTW grid ids like `ftw-33UXP0410`; custom grid ids are placed under `other`.

#### Chip ids

A chip id is `ftw-{mgrs_square}{easting}{northing}`, the chip's south-west corner inside its MGRS 100 km square. The offsets use the coarsest precision that fits the chip size, so 2 km chips keep the published grid's ids and smaller chips get more digits:

| `--km-size` | Digits per axis | Example |
|-------------|-----------------|---------|
| Whole km (`2`, `1`, `5`) | 2 (1 km) | `ftw-33UXP0410` |
| Multiples of 100 m (`0.5`, `0.1`) | 3 (100 m) | `ftw-33UXP041100` |
| Multiples of 10 m (`0.25`) | 4 (10 m) | `ftw-33UXP04101000` |
| Any other whole metre (`0.256`) | 5 (1 m) | `ftw-33UXP0410010000` |

Chips never cross an MGRS 100 km square or UTM zone, so those on a boundary are clipped and dropped by `--min-chip-area`. A chip that a latitude-band line cuts in two (e.g. 48°N, between bands T and U) is joined back into one full chip under the southern band's id. A size that does not divide 100 km evenly (e.g. `0.3`) also clips the last row and column of each square. The collection records the size as `ftw:chip_size_km`.

### create-chips

Create chip definitions with field coverage statistics. Calculates what percentage of each grid cell is covered by field boundary polygons.

```bash
# Generate the FTW grid over the fields
ftwd create-chips fields.parquet

# Use local grid file
ftwd create-chips fields.parquet --grid-file grid.parquet

# Filter by minimum coverage
ftwd create-chips fields.parquet --min-coverage 0.01

# Reproject if CRS don't match
ftwd create-chips fields.parquet --reproject
```

**Options:**
- `--grid-file` - Local grid file (if not specified, the cells come from `--grid-source`)
- `--grid-source` - Where to get the FTW grid without `--grid-file`: `dynamic` (the default) to generate the cells from MGRS math (see [Dynamic FTW grid](#dynamic-ftw-grid)), or a URL or S3 glob of a published grid such as v0.2 on Source Coop (`s3://us-west-2.opendata.source.coop/ftw/ftw-grid/v0.2/partitioned/by_gzd/gzd=*/*.parquet`)
- `-o, --output` - Output file path (defaults to `chips_<fields_basename>.parquet`)
- `--coverage-col` - Name for coverage column (default: `field_coverage_pct`)
- `--min-coverage` - Exclude grid cells below this coverage percentage
- `--min-chip-area` - Exclude chips smaller than this percentage of a full `--km-size` cell (default: 99.5, so chips truncated at UTM zone boundaries are removed - about 1.4% of cells - while every full cell is kept; pass 0 to keep them)
- `--km-size` - Chip edge length in **kilometres** (default: 2.0). The FTW grid is cut to this size (e.g. `0.1` for 100 m chips); with `--grid-file` the grid is used as-is, so match it. Also the reference for `--min-chip-area`
- `--reproject` - Reproject both inputs to EPSG:4326 if CRS don't match
- `--grid-geom-col`, `--fields-geom-col` - Geometry column names (auto-detected)
- `--grid-bbox-col`, `--fields-bbox-col` - Bbox column names (auto-detected)

### Dynamic FTW grid

By default, ftwd generates the FTW grid cells over the fields instead of fetching them from Source Coop (`--grid-source dynamic`, or `stages.chips.grid_source: dynamic` in a `run` config). Each cell is a 2 km square of its UTM zone, aligned with the MGRS 100 km squares and clipped to its grid zone, with the Norway and Svalbard zone exceptions. The ids, cutting to `--km-size`, band-line joining and `--min-chip-area` work as with the published grid.

Whole cells match the published grid to within 1 cm, and every chip kept by `--min-chip-area` gets the same 10 m raster grid. They differ where the published grid has defects:

* Some GZD files have another GZD's cells under their own code (e.g. Swedish 33W cells as `ftw-33C...`). The dynamic grid gives them their own GZD.
* The published grid covers only 754 GZDs; the dynamic grid covers all of them.
* Some GZDs in the source lack the 1 km cells smaller than about 10<sup>-6</sup> square degrees on zone and band lines, and some 100 km square edges are a few metres off. Chips on those lines can have a different shape or pass `--min-chip-area` in only one of the two grids.
* The published zone lines are up to 5×10<sup>-6</sup> degrees off (22 cm at 64°N), and the top of band X is about 21 m north of 84°N. This only changes cells cut by those lines.

The generator is based on #18 by calebrob6.

### create-masks

Create raster masks from vector boundaries for each grid cell. Outputs Cloud Optimized GeoTIFFs (COGs).

Masks are written into the same catalog layout `create-dataset` produces, alongside a STAC
collection describing them, so standalone output can feed `select-images` and `download-images`:

```
{output-dir}/
├── collection.json
└── chips/
    └── {mgrs100k}/                 # 'other' for non-FTW grid ids
        ├── catalog.json
        └── {item_id}/
            ├── {item_id}.json
            └── {item_id}_{mask_type}.tif
```

`{item_id}` is `{grid_id}_{year}`. The year comes from `--year`, or, when that is omitted, from
the boundaries file's `determination_datetime` column, exactly as `create-dataset` derives it.

```bash
# Create semantic 2-class masks
ftwd create-masks chips.parquet fields.parquet boundary_lines.parquet --field-dataset austria --year 2024

# Create instance masks
ftwd create-masks chips.parquet fields.parquet lines.parquet --field-dataset france --mask-type instance --year 2024

# Custom settings
ftwd create-masks chips.parquet fields.parquet lines.parquet --field-dataset spain --min-coverage 1.0 --resolution 5.0 --year 2024
```

**Options:**
- `-o, --output-dir` - Dataset root; masks go under `{output-dir}/chips/` (default: `./masks`)
- `--field-dataset` - Dataset name, used as the STAC collection id (required)
- `--year` - Year folded into item ids and filenames. Required unless the boundaries file has a `determination_datetime` column, which the year is otherwise derived from (the collection also needs it for its temporal extent)
- `--mask-type` - Type of mask: `instance`, `semantic_2_class`, `semantic_3_class`, `decode_boundary`, or `decode_distance` (default: `semantic_3_class`)
- `--grid-id-col` - Column name for grid cell ID (default: `id`)
- `--coverage-col` - Column name for coverage percentage (default: `field_coverage_pct`)
- `--min-coverage` - Minimum coverage percentage (0-100) to process (default: 1.0)
- `--resolution` - Pixel size in metres (default: 10.0)
- `--utm/--no-utm` - Rasterize each chip on its own UTM zone's grid, so pixels are square and every chip of one size has the same shape (default). `--no-utm` uses the chips file's CRS, where the resolution in metres becomes degrees on both axes
- `--workers` - Number of parallel workers (default: CPU count, capped at 8)
- `--skip-existing` - Reuse masks already on disk instead of recreating them
- `--presence-only` - Mark unlabelled pixels unknown instead of background
- `--label-extent` - Polygon GeoParquet inside which labels are complete; drops wholly-outside chips and marks pixels outside unknown
- `--admin-extent` / `--exclude-admin-extent` - Build the label extent from FAO GAUL 2024 unit(s)
- `--field-vectors/--no-field-vectors` - Write each chip's field outlines beside its masks (default: on; `stages.masks.field_vectors` in `ftwd run`)

#### Field outlines per chip

`{item_id}_fields.parquet` (the STAC item's `field_boundaries` asset) holds the fields that overlap the chip, cut to the masks' footprint, in the masks' CRS, with every column of the fields file. A field that only touches the edge is left out. Its `id` is the instance mask's pixel value, or the `field_id` in the instance lookup when the chip was renumbered.

### Finer masks with 10 m imagery

Set `stages.masks.resolution` to `10 / n` for any positive integer `n` (for example, 5, 2.5 or 1.25 m for factors 2, 4 or 8), and leave `stages.download_images.resolution` at its default of 10 m. No new flag is needed: standalone `create-masks --resolution 2.5` or `create-dataset --resolution 2.5` followed by `download-images` works too.

With the default UTM masks, both rasters have the same CRS, origin and footprint, including clipped chips. A 2 km chip has 200×200 imagery pixels and 800×800 mask pixels at 2.5 m. Masks are rasterized directly from the vectors; imagery is not upsampled to the mask resolution.

Classes are unchanged, but anything measured in mask pixels scales with the resolution. Boundary lines are burned one to two mask pixels wide (about 2.5–5 m at 2.5 m instead of 10–20 m at 10 m) unless `stages.masks.boundary_width_m` (`create-masks --boundary-width`) gives their width in metres (at least two mask pixels; recorded as `ftw:mask_boundary_width_m` on the collection): `boundary_width_m: 10` keeps 10 m lines at 2.5 m. The DECODE boundary layer is a one-pixel ring and `decode_distance_max_px` counts mask pixels, and `export-coco` gives image sizes, boxes, areas and `--min-area` in mask pixels.

Defaults remain 10 m for both. Masks at 10 m or coarser, arbitrary resolutions that are not subdivisions of 10 m (such as 3 m), and `--no-utm` retain the legacy exact-reference-grid imagery behavior even when another imagery resolution is requested. Only finer square metre masks at 10/n m are coarsened when the requested imagery resolution is an integer multiple of their pixel size. This requires divisible raster dimensions; incompatible existing finer masks produce an actionable error rather than a shifted footprint.

Use a fresh output directory when changing mask resolution, or disable `stages.masks.skip_existing` to regenerate masks. Already downloaded imagery can be retained if it shares the finer masks' footprint; to replace imagery that was previously upsampled, run `select-images --force` and disable download resume (`stages.download_images.resume: false` or `download-images --no-resume`). Existing published datasets do not need rebuilding unless opting into finer masks.

#### Crop labels for instance masks

Use `--crop-column crop:name` with `create-dataset` or `create-masks --mask-type instance`.
For `ftwd run`, set `stages.masks.crop_column: crop:name` and select the `instance` mask.
Read `{item_id}_instance_labels.json` (also linked as the STAC item's `instance_labels` asset):

```python
import json
from pathlib import Path

labels = json.loads(Path("{item_id}_instance_labels.json").read_text(encoding="utf-8"))
crop_by_instance = {row["instance_value"]: row["crop_value"] for row in labels["instances"]}
```

Keys match pixels in `instance_mask`; missing crops are null. See the [lookup format](docs/stac-extension.md#instance-crop-labels).

Without a crop column, an instance pixel is its field's id. A chip where that can't give one instance per field piece (repeated ids, a MultiPolygon in parts that don't touch, or non-numeric ids) is numbered 1..n and gets the same lookup, mapping each value to its `field_id`.

### create-boundaries

Convert polygon geometries to boundary lines using ST_Boundary.

```bash
# Single file
ftwd create-boundaries fields.parquet

# Process entire directory
ftwd create-boundaries ./data/

# Custom output
ftwd create-boundaries fields.parquet -o ./output/ --prefix lines_
```

**Options:**
- `-o, --output-dir` - Output directory (defaults to same directory as input)
- `--prefix` - Prefix for output filenames (default: `boundary_lines_`)

### create-ftw-grid

Create a hierarchical FTW grid from 1km MGRS cells.

```bash
# Single file
ftwd create-ftw-grid mgrs_1km.parquet

# Custom grid size
ftwd create-ftw-grid mgrs_1km.parquet --km-size 4

# Process partitioned folder
ftwd create-ftw-grid ./mgrs_partitioned/ -o ./ftw_output/
```

**Options:**
- `-o, --output` - Output path (required for folder input)
- `--km-size` - Grid cell size in km (default: 2). Must divide 100 evenly (1, 2, 4, 5, 10, 20, 25, 50, 100)

The geometry decides where each 1km cell goes. A cell goes to the GZD its centroid lies in, even if its `GZD` column and code name another (the Source Coop MGRS grid files 06K cells under 18K, 33W under 33C, and so on). A cell whose code names another 100km square or 1km cell gets its centroid's code. If the cell its centroid lies in is already there, it's one of the source's slivers along 100km square edges (up to 0.006 km²): it's dropped, and the strip it covered, which no other cell covers, is left out of the grid (3.5 km² over the whole Source Coop grid). Such a row larger than 0.01 km² stops the command, as do `kmSQ_ID`/`EASTING`/`NORTHING` columns that disagree with the code. Folder output is partitioned by those GZDs, so one input file can feed two partitions. The command also stops if a grid cell isn't a single polygon at most 1.1 × `--km-size` across.

**Output columns:**
- `gzd` - Grid Zone Designator
- `mgrs_10km` - 10km MGRS code from source
- `id` - Unique FTW grid cell ID (e.g., `ftw-33UXPA0410`)
- `geometry` - Unioned polygon of child cells

### get-grid

Fetch FTW grid cells from cloud source that cover the input file's extent.

```bash
# Basic usage
ftwd get-grid fields.parquet

# Precise geometry matching (slower)
ftwd get-grid fields.parquet --precise

# Custom output
ftwd get-grid fields.parquet -o custom_grid.parquet
```

**Options:**
- `-o, --output` - Output file path (defaults to `<input>_grid.parquet`)
- `--precise` - Use geometry union for precise matching (excludes grids in bbox gaps)
- `--grid-source` - URL/path to the grid source

### export-coco

Write a dataset's instance masks as COCO instance segmentation JSON (`instances_<split>.json`, RLE masks, one `field` category).

```bash
ftwd export-coco ./austria-dataset -o ./coco --min-area 10

# Splits from the benchmark's root chips table, matched on the collection id
ftwd export-coco ./at_2024 --splits https://data.source.coop/ftw/benchmark-data/chips/chips.parquet
ftwd export-coco ./at_2024 --splits chips.parquet --split-column split_hash_v1
```

`--splits` reads each chip's split from `--split-column` (default `split_admin2_v1`) of the
rows whose `dataset` is the collection id, matching a chip item to its row by the chip id
(the item id without its `_<year>` suffix). A chip the table has no split for goes to
`instances_all.json`; it never falls back to its item's `ftw:split`, so one export never
mixes two split schemes. Without `--splits`, each chip's `ftw:split` is used.

### chips-table

Build the root chips table of a benchmark catalog: every chip of every dataset, one row
per (dataset, chip), with one column per split scheme. Model code picks the column.

```bash
ftwd chips-table catalog/catalog.json \
    --data-base-url https://data.source.coop/ftw/benchmark-data \
    --previous https://data.source.coop/ftw/benchmark-data/chips/chips.parquet \
    --local staging/pt_2021 \
    --out work/chips.parquet
```

The datasets are the collections the root `catalog.json` links through its groups
(`catalog.json` -> `<group>/catalog.json` -> `<group>/<id>/collection.json`). From each
collection it reads the id, the group (the folder above the dataset), the chips and items assets,
`ftw:chip_size_km` (default 2), the license and its own license link, `ftw:presence_only`
and `ftw:split_type`. Their relative hrefs resolve against `--data-base-url` (default: the
catalog's own folder) plus the collection's folder. `--local <dir>` (repeatable) reads a
dataset written by `ftwd run` instead: its `collection.json`, chips file and
`items.parquet` replace the published ones for that id. A local dataset the catalog doesn't have yet needs
`--group <id>=<group>`.

| Column | Split |
|---|---|
| `split_legacy` | What each dataset published before this table (seeded `block3x3` or `predefined`). Frozen, so chips added later get null |
| `split_predefined` | The source's own split, for collections with `ftw:split_type: predefined`. Read from a `--local` dataset's chips file, except that a chip already in the previous table keeps its train or val there (unless `--drop` names the dataset), so use this column rather than the files' own `split`, and never mix the two; carried from the previous table for the others |
| `split_hash_v1` | `block3x3-hash` at 80/10/10 with the salt `ftw-split-v1`. A location has the same split in every dataset and year, and new chips never move existing ones |
| `split_admin2_v1` | Whole admin2 units (`unit_admin2_v1`), balanced to 80/10/10 of locations within each country, so a country with three units or more gets all three splits when first assigned. A unit with a presence-only chip is train. Frozen once published, except that a unit that gains a presence-only chip becomes train; new units fill the split furthest below its share |

A collection without `ftw:split_type` (built with the splits stage off) whose dataset has
`split_predefined` values in the previous table counts as predefined, so that column is never
dropped silently: a published one carries it, and a `--local` one must have `split`. One
whose collection now names another split type is refused unless `--drop` names it.

Under `split_admin2_v1`, a row with no admin2 name joins its admin1's unit. Rows without a
country or admin1, and countries with fewer than three admin2 units to balance, use their
block as the unit; a country keeps its kind of unit once published.

`license` and `license_url` (the dataset's own license link, not the embeddings'; the SPDX
page for a standard id) come from each collection, and `license_category` sorts them for
filtering: `public-domain`, `attribution` and `share-alike` are open (any use, including
commercial); then `non-commercial`, `restricted`, and `unknown` for a license nobody has
judged yet. A judgment goes in `LICENSES` in `api/chips_table.py`. `presence_only` is the
collection's `ftw:presence_only`, and `background` its `ftw:background` (a background
collection, whose chips have no field).

`label_extent_pct` is the share (0-100) of the chip where unlabelled land is background. In
the rest it is unknown (3 in the semantic masks), so evaluate on chips with 100.
It is rounded to 0.01, so a few edge pixels of such a chip can still be 3: ignore 3 in
metrics. It is 100 for a dataset without a label extent and null for a presence-only one.

`q1_nodata_pct` to `q4_nodata_pct` are the share (0-100) of the chip with no data in each
Sentinel-2 quarterly mosaic, so training can leave out a quarter that is mostly missing. They
come from the `ftw:q1_nodata_pct` to `ftw:q4_nodata_pct` in each dataset's `items.parquet`
and are read again on every build. Chips without quarterly mosaics have nulls, and the build
logs how many by dataset. `ftwd run` writes `items.parquet` in the `stac` stage, before it
selects images, so write it again (rerun `stac`, or the catalog's `catalogize.py`) before
passing a new build as `--local`. The columns don't show cloud or haze left in the mosaic.

The other columns are `dataset`, `group`, `id`, `block` (the chip's 3x3 grid block), the
admin names, `geometry` and `bbox`. Rows are sorted by group, dataset and id, so
`read_parquet(...) WHERE dataset = 'at_2024'` reads few row groups. The file is GeoParquet.

`--previous` (required, path or URL) is the published table the frozen splits are carried
from, and must have `split_admin2_v1`. The build refuses to lose a frozen split (a dataset
of the previous table left out, or chips that vanish from one) unless `--drop <id>` allows
it for that dataset, or `--drop-chips <csv>` (columns `dataset` and `id`) lists each chip
that vanished, which keeps every other chip of the dataset guarded; to change a carried
chip's block or `split_hash_v1`; a duplicate chip; a split value other than train, val or test; a `--local` predefined dataset whose chips file
has no `split`; and a predefined dataset no chip of which has a split.

When a val or test admin2 unit gains a presence-only chip (a dataset became presence-only, or
a new one reaches into the unit), the whole unit becomes train, including the chips other
datasets have there. The build logs the units and chips that moved by dataset and old split,
and warns about each unit where other datasets lose val or test chips, with the presence-only
datasets that moved it and their number of chips in it. Check those warnings before
publishing: one stray chip moves a whole unit.

Only `split_admin2_v1` keeps presence-only chips out of val and test. `split_legacy`,
`split_predefined` and `split_hash_v1` ignore `presence_only` and never move, so filter on
`NOT presence_only` when evaluating with them.

### chips-field-stats

Write how many fields each chip holds and how large they are, for the catalog to join on
and for error analysis or a field size target:

```bash
ftwd chips-field-stats staging/chips/chips.parquet work/field_stats.parquet --fields-dir staging
```

One row per (dataset, id), sorted by both, from each dataset's fields file and the chips
table's footprints:

| column | meaning |
|---|---|
| `field_count` | fields overlapping the chip by at least 1 m2 (a multipolygon is one field; a field only touching the chip's edge does not count) |
| `field_coverage_pct` | area of the union of the fields within the chip, in percent of the chip's area, a whole number (`uint8`, 0-100): rounded to the nearest percent but at least 1 for a chip with fields, so it never shows 0 (overlapping fields count once) |
| `field_area_mean_m2`, `field_area_p25_m2`, `field_area_median_m2`, `field_area_p75_m2` | statistics of the **full** area of those fields in m2: the whole field polygon, not the piece inside the chip, one value per field. Percentiles interpolate linearly; the values are rounded to whole m² (int32; a field of more than 2,147 km² is an error). Null for a chip without fields |
| `field_area_hist_ha` | `list<int32>` of 10 counts of the same full areas, in bins of [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100] ha: below 0.1 ha, 0.1-0.5, 0.5-1, 1-2, 2-5, 5-10, 10-20, 20-50, 50-100, 100 and above |

The bin edges follow a 1-2-5 progression (steps of about 0.3 in log10) from 0.1 ha, a few
smallholder plots of 16 pixels of the 2.5 m masks, to 100 ha, a quarter of a 2 km chip,
and the file's metadata holds them as `ftw:field_area_hist_edges_ha`. Areas are computed
after projecting to EPSG:6933 (cylindrical equal-area: exact on the ellipsoid), never in
degrees; an invalid field polygon is repaired first. A background chip, or one that no field
overlaps, has count 0, coverage 0, null areas and an all-zero histogram.

The fields are the file the masks were burned from: `<dataset>_fields_filtered.parquet` when
the dataset has a class filter or drops hidden or narrow fields (so the counts match the
masks), else `<dataset>_fields.parquet`. `--fields-dir` is searched as
`<dir>/<group>/<dataset>/`, `<dir>/<dataset>/` (a build's `staging`) and `<dir>/`. Background
datasets need no fields file. For a presence-only dataset only the labelled fields are in the
file, so its counts and coverage are lower bounds. `--dataset` limits the run, `--known`
skips chips a published table already has a `field_count` for, and finished datasets wait in
`<output>.parts/` so an interrupted run resumes (`--no-resume` starts over). Measured on a
synthetic dataset of 2M fields and 100k chips: 19 s on 8 cores; DuckDB spills to disk when
the fields that meet the chips don't fit in memory.

### chips-embeddings

Write one AlphaEarth embedding per chip, for the diversity subset and as a sidecar to publish:

```bash
ftwd chips-embeddings staging/chips/chips.parquet work/chips_aef.parquet --workers 64
```

By default one row per location: the round-1 row `chips-subsets` ranks first for the diversity
strategy (open licenses; needs `split_admin2_v1` and `license_category`). `--all-rows` embeds
every row. Per (dataset, id), sorted by both:

| column | meaning |
|---|---|
| `aef_year` | year of the AEF embedding (the `year` column, else `_YYYY` of the dataset name) |
| `aef_pixels` | valid 10 m pixels whose centre is inside the chip's 2 km footprint (0, with null vectors, when none) |
| `aef_mean`, `aef_std` | `list<float32>` of 64: per-dimension mean and population std over those pixels, dequantised (`sign(q) * (|q| / 127.5)^2`). The mean is not unit length |

The footprint is the chips table's polygon, read in the UTM zone of its centre. COGs are read
once per group of chips, finished datasets wait in `<output>.parts/` so an interrupted run
resumes, and reads are retried. `--workers` is the number of reading threads for the whole run:
datasets run concurrently and share them, so one process is enough for many small datasets. Most
of the memory is GDAL's cache of decoded blocks, limited to 1 GB per worker and half of the
machine's memory (with less than 1 GB per worker, blocks may be downloaded more than once); set
`GDAL_CACHEMAX` to choose another limit. AlphaEarth Foundations is by Google and Google
DeepMind, CC BY 4.0; the attribution is in the file's metadata (`ftw:chips_embeddings`).

### chips-clusters

Cluster the chip embeddings into the strata of the diversity subset:

```bash
ftwd chips-clusters work/chips_aef.parquet chips.parquet work/chips_clusters.parquet
ftwd chips-subsets chips.parquet work/chips_subsets.parquet --clusters work/chips_clusters.parquet
```

`aef_mean` is scaled to unit length (AEF pixels are unit vectors, a chip's mean of them is
not), then k-means (FAISS, `--k` 10,000, `--seed` 1234, 20 iterations) runs on the round-1 rows
of the open (public-domain, attribution) `train` split. Every embedded row, val, test, other
licenses and background included, gets the nearest centroid as `aef_cluster`; a row without an
embedding gets null. The centroids go to `<output>_centroids.parquet` (`aef_cluster`,
`centroid`); `--use-centroids` assigns to them without training, which reproduces the clusters
exactly. With the clusters, `chips-subsets` adds `subset_diversity_open_rank`: equal numbers of
chips per cluster in every prefix, nested, with the same 11% background, open pool and one
chip per location first. A location's other years take the cluster of its round-1 row. Without
`--clusters` (or an `aef_cluster` column) the output is unchanged.

### chips-land-cover

Write the Impact Observatory land cover of every (id, year) in a chips table, such as the
root chips table above, for the catalog to join on:

```bash
ftwd chips-land-cover staging/chips/chips.parquet work/chips_land_cover.parquet --workers 32
```

Each distinct (id, year) is one row, sorted by both, with the same IO maps as
`add-land-cover`: `landcover_year` is the map read (the chip's year, or the nearest year
IO has, with `landcover_year_exact: false`; IO covers 2017-2023, so 2024 and 2025 read
2023), `landcover_<class>_pct` is each IO class's share of the chip's valid pixels
(`water`, `trees`, `flooded_vegetation`, `crops`, `built_area`, `bare_ground`, `snow_ice`,
`clouds`, `rangeland`; they sum to 100), `landcover_nodata_pct` is the share of the chip's
pixels without a class, and `landcover_dominant` is the IO name of the largest class. A
chip whose tile has no IO map gets nulls. The year is the `--year-col` column, or the
trailing `_YYYY` of `--dataset-col` where that column is absent or null. Years that resolve
to the same map share one read.

The values can differ slightly from a dataset's own `ftw:landcover_*` (from
`add-land-cover`): a chip across a grid-zone or latitude-band edge reads every tile it
touches (`add-land-cover` reads one, so the part in the other tile counts as nodata
there), the tile is the id's zone with the band of the chip's centre (some ids carry a
wrong band letter), chips across the antimeridian are read whole, and values outside IO's
legend count as nodata. Where a second tile has no map for the year, its part of the chip
counts as nodata (the run logs how many chips this affects).

The run is resumable: finished rows wait in `<output>.parts/` until the end, and a rerun
skips them (`--no-resume` starts over). The parts folder records the code and settings
that wrote it, and a run with different ones refuses to resume it. Once a run finishes
without failures the parts are deleted, so running it again recomputes everything. A chip
that still fails to read after a few attempts is listed in `<output stem>_failures.parquet`
and the command exits with an error; rerun it to retry those chips. When an IO map can't
be opened, the rest of its read task fails at once, and when tasks on `--max-failed-tasks`
(default 20) different maps in a row read nothing the run stops, keeping what it
finished. One bad map alone never stops the run; its chips go to the failures file.

On the full root chips table (3.09M rows, 2.49M chip reads) the run takes about 70
minutes with `--workers 32` on a large instance, and loading and planning use about 5 GB
of memory.

### chips-climate

Write the Koppen-Geiger climate zone of every chip location in a chips table, for the
catalog to join on:

```bash
ftwd chips-climate staging/chips/chips.parquet work/chips_climate.parquet
```

One row per distinct `id` (a location is the same in every dataset and year), sorted by id,
with `climate_zone` (the symbol, e.g. `Cfb`), `climate_zone_code` (int8, the legend number, 1 =
Af to 30 = EF) and `climate_zone_name` (the legend text). The source is the present-day
1991-2020 map at 0.00833 degrees (about 1 km) of Beck et al. (2023), Scientific Data 10,
724, [CC BY 4.0](https://figshare.com/articles/dataset/21789074); the file's metadata
cites it. Without `--raster` the 130 MB archive is downloaded to `--cache-dir` (default
`~/.cache/ftwd/koppen_geiger`), checked against its MD5, and only the one 12 MB map is kept.

The zone of a chip is the majority class of the land pixels its bounding box touches
(all-touched, so a chip of 1-2.5 km, a few pixels across, always gets at least one); a tie
goes to the pixel nearest the chip's centre. The map's class 0 (ocean) is never a
candidate, so a chip that is mostly sea and partly coast gets the coast's class. A chip with
no land pixel gets the nearest land pixel within 10 pixels of its box (about 10 km, a disc
around the box; `--coast-pixels` changes it, 0 turns it off); farther out it is null, so
background chips at open sea can have no climate zone. A footprint wider than
1 degree (one that crosses the antimeridian) is null. `--known` skips the chips a published
table already has a zone for. On the 620,671 locations of a 3.09M-row root table the run
takes about 10 seconds.

### chips-tiles

Tile the root chips table into PMTiles, every chip location at every zoom (needs
tippecanoe and tile-join on `PATH`):

```bash
ftwd chips-tiles --table work/chips.parquet --out work/chips.pmtiles
ftwd chips-tiles --thumbnail catalog/chips/thumbnail.webp --style catalog/chips/styles/split-admin2.json \
    --tiles-url https://data.source.coop/ftw/benchmark-data/chips/chips.pmtiles
```

A location is in every collection that covers it, so the table repeats it; the tiles have
one feature per location: `chips` (zoom 7-12, one polygon per location with `id`, `block`,
`split_hash_v1`, `split_admin2_v1`, `datasets`, `presence_only`, `background` (false for a
table without the column), `legacy_conflict` and `admin0_name`) and `overview_train`,
`overview_val` and `overview_test` (zoom 0-6, the chip centres of each `split_admin2_v1`
clustered on their own where they crowd, each summing
`chips`, `conflicts` and `datasets`). The build refuses a table without the columns it
needs, a chip id with more than one hash or admin2 split, a chip without an admin2 split,
a footprint below 0.5 km2, and an archive where tippecanoe dropped features at any zoom. A
chip id whose rows have footprints that differ by float rounding or ring order (an older
and a newer grid of the same cell, in different datasets) gets one: the published table's
when `--previous` names it and has the id, else the one most rows share. Footprints whose
centroids are more than 5 m apart, or that differ by more than 1% of the chip, are refused,
and so is a row without a footprint. `--thumbnail` renders `--style` over the tiles at `--tiles-url` with a running
[chiitiler](https://github.com/Kanahiro/chiitiler) (`--server`, default
`http://localhost:13579`) into a WebP, and refuses a blank image.

### chips-subsets

Rank every chip of the root chips table into nested training subsets, and add its continent:

```bash
ftwd chips-subsets work/chips.parquet work/chips_subsets.parquet
```

Needs `dataset`, `id`, `split_admin2_v1`, `license_category`, `admin0_iso3`, `climate_zone`
and `landcover_crops_pct` (and uses `background` where present). One row per (dataset, id)
with `continent` (the UN M49 region of `admin0_iso3`, from `api/data/continents.csv`, built from
https://unstats.un.org/unsd/methodology/m49/overview/ on 2026-12-13) and six 0-based ranks within the chip's
`split_admin2_v1` split: `subset_random_rank`, `subset_country_open_rank`,
`subset_country_all_rank`, `subset_climate_open_rank`, `subset_climate_all_rank` and
`subset_landcover_open_rank`. The subset of `n` chips of a split is its rows with `rank < n`,
so subsets are nested. Every row must have a `split_admin2_v1`; a null is an error. `*_open_*` ranks (and the random one) cover `public-domain` and
`attribution` chips only and are null elsewhere; `*_all_*` cover every chip.

- A location is an `id`. Each location's rows (years) are ordered by the first 16 hex
  digits of `sha256("<strategy>:<dataset>:<id>")` (strategy: `random`, `country_open`,
  `country_all`, `climate_open`, `climate_all`, `landcover_open`); the first is the
  location's year, and the other years rank after every location has one.
- Background chips (`background`) are 11% of every prefix, within half a chip: position `k`
  is a background chip where `round(0.11 * (k + 1))` steps up from `round(0.11 * k)`. If
  either kind runs out in a round, the other continues, and the share lost is not made up in
  later rounds (a round is every location's first year, then every second year, and so on).
- The country, climate and land-cover variants take equal numbers per stratum
  (`admin0_iso3`, `climate_zone`, `landcover_crops_pct` in 0-25 / 25-50 / 50-75 / 75-100) in
  round-robin, separately among field and background chips, until a stratum runs out. A null
  key is not a stratum: in its round and stream, those rows come after every row with a
  key, ordered by hash.

Ranking a 3.4M-row table takes about 6 s.

### background-candidates and select-background

Background chips are grid cells with no field, so their masks are all background.
`background-candidates` finds them for one dataset: the cells of its region, given as GAUL
2024 units (an ISO3 code, `gaul1:<code>` or `gaul2:<code>`), plus a sea band of `--band-km`
(default 2) around it, that no field kept by the class filter overlaps:

```bash
ftwd background-candidates dk-2023.parquet --region DNK \
    --class-filter filters/denmark_filter.yaml -o dk_2023_background.parquet
```

Cells overlapping land outside the region are left out, and so are sea cells nearer other
land than the region's (the halfway line in shared seas). `--exclude-region` leaves units
out of the region, such as islands the dataset doesn't cover; regions crossing the
antimeridian are refused. Polygons with no class count as background. Each cell gets
`background_class` (`land` when at least 99% of it is on land, `coastal`, or `ocean`),
`land_pct`, `distance_to_land_km`, `source_polygons` (polygons of any class overlapping
it), `unfiltered_coverage_pct` (the share they cover) and `distance_to_field_km` (from the
cell's centre to the bounding-box centre of the nearest polygon of any class), reported only: far
land can be true background, so leave units the source doesn't cover out of the region instead. Lakes outside every GAUL unit come out as `ocean`.

`select-background` takes one source's candidates across its datasets. Each cell gets one
year by a hash of its id, so the years are mixed and a cell appears once; each dataset takes
land cells, then coastal, then ocean up to the land and coastal taken. When the datasets
have different regions (a national register and regional ones of another year),
`background-candidates --region-cells` writes the cells of each dataset's region and
`--coverage DATASET FILE` passes them: a cell then gets a year only from the datasets that
cover it, and where two datasets of that year cover it, a second hash picks one. A cell is taken only if no dataset covering it has a field there, in any year, so a background
chip has no field in any register of its source. By default it takes
all of them: there is no default share of background chips, as it is to be decided by an
experiment. `--target-fraction` caps each dataset at that share of its chips. `--exclude` lists chip ids to
leave out (`id`, and `year` to leave one out in that year only), such as chips of other
datasets. The output has `id`, `source_dataset`, `year`, the candidate columns and
`stale`.

`--previous` freezes an earlier selection (its committed output): every chip in it is
kept with its year, and new picks, for a year added to the source or to top up a target,
come only from cells not in it. A previous chip that is no longer a candidate or is now
excluded is kept with `stale` set and listed as needing a decision; `--drop-stale` leaves
those out and prints their ids. Keep the `--exclude` file committed too: chips rejected in
the visual review and dropped stale chips go into it, so no later run picks them again.

```bash
ftwd select-background \
    --candidates at_2022 2022 at_2022_background.parquet 14628 \
    --candidates at_2023 2023 at_2023_background.parquet 14901 \
    -o at_background.parquet
```

To build the selected cells, run the source dataset's config with
`stages.chips.background_cells` set to the selection, a separate `output_dir` and name,
`min_coverage: 0`, `drop_border_chips: false`, `field_embeddings: false` and
`stages.masks.field_vectors: false` (the config refuses anything else, and presence-only or
label-extent configs). The chips stage takes the selection's cells of the
config's year as its grid (of the dataset the config's name equals or starts with, when the
year holds several), offshore ones included, and refuses a selection with stale
chips. A cell that holds a field after all is dropped with a warning. Each chip gets
`background`, `source_dataset` and `background_class`; masks, STAC and imagery run as for
any chip, so the masks are all background. With `admin_names`, a chip that touches no GAUL
unit takes the nearest one within 25 km, with the distance in `admin_nearest_km`, so the
admin2 split can place it. The collection doesn't list the fields files as assets (the field
collection of the same dataset has them), its extent is the chips', and the docs stage writes
a background README and AGENTS.md (chips by `background_class`, all-zero masks, no field
statistics), a `background` style by `background_class` and no field tiles. After the
download (in `ftwd run`, `download-images` and `create-dataset` alike), the previews and
overlays are redrawn at one fixed stretch (reflectance 0 to 0.3,
gamma 0.7, nodata black) instead of each chip's own percentiles, so open water looks like
water rather than coloured noise; each redrawn `thumbnail` asset gets
`ftw:preview_stretch: fixed`, and a rerun skips those.

### redraw-masks

Redraw a chip's masks without the fields you don't want, from the chip's own files: its masks
and its field outlines (`{item_id}_fields.parquet`). `PATH` is a chip folder or a dataset
folder; the dataset's fields and boundary files aren't needed.

```bash
# Drop fields under 100 m2 and strips narrower than about 5 m, beside the originals
ftwd redraw-masks nl_2023/chips/31UFU/ftw-31UFU8488_2023 --min-area 100 --min-width 5

# Leave out one crop in a whole dataset, into a new folder with the original names
ftwd redraw-masks nl_2023/ --crop-column hcat:code --exclude-crop 3302000000 -o nl_2023_arable/

# Finer instance masks
ftwd redraw-masks nl_2023/ --mask-type instance --resolution 1.25 -o nl_2023_fine/
```

**Options:**
- `--min-area` - Drop fields whose `metrics:area` (the whole field's, in m²) is lower. Fields without it stay
- `--min-width` - Drop fields narrower than this many metres, as twice the area over the perimeter (like `stages.masks.min_field_width`). A field the chip edge cuts is judged by its `metrics:area` and `metrics:perimeter`; without them by the part in the chip, and it stays when too little of that shows
- `--include-crop` / `--exclude-crop` - Keep only, or drop, these values of `--crop-column` (default: `crop:code`); repeatable
- `--mask-type` - Masks to draw; repeatable (default: the ones the chip has)
- `--resolution` - Finer pixel size in metres; must divide the masks' own
- `-o, --output-dir` - Write here instead of beside the originals as `{item_id}_{mask_type}_redrawn.tif` (`--suffix`)
- `--overwrite` - Replace the originals. STAC items (sizes, checksums) and overlays aren't updated. Refused when no field has an `--include-crop`
- `--label-extent` - The dataset's label extent file (see below)
- `--workers` - Number of parallel workers (default: CPU count, capped at 8)

The masks follow `create-masks`' rules on the same grid, so without a filter they match the
originals, and a chip left without fields gets empty masks. An instance mask whose values
aren't field ids gets its `_labels.json`. Each mask records the filter in its `FTW_REDRAWN`
tag. Some things the cut outlines can't tell, and the command reports when they matter:

- **Unknown pixels.** A dropped field's pixels become background, or unknown in a
  presence-only dataset (as `collection.json` says, else the masks). With a label extent they
  become unknown outside it, but the masks don't show the extent under fields and lines: those
  pixels take the nearest visible pixel's value unless `--label-extent` is given or the item's
  `ftw:label_extent_pct` is 100.
- **Which field is on top.** Larger fields are drawn first, by their whole area. A field cut by
  the chip edge needs `metrics:area` for that. Masks made before the paint order was recorded
  (`FTW_PAINT_ORDER`) can show another of two overlapping fields.
- **The chip edge.** Masks with a boundary width can differ within half that width of the edge,
  where lines of fields outside the chip reach in. A field boundary exactly on the edge isn't drawn.

### redraw-previews

Redraw a built dataset's stale chip overlays from the slot previews already on disk:
mosaic chips whose preview isn't drawn from the quarter chosen for it (Q3, unless its
nodata is at least 10 percentage points above the clearest quarter's), and
overlays older than their mask. Nothing is downloaded, and only those chips and their
items are rewritten.

```bash
ftwd redraw-previews my-dataset/
```

### Reprojection

For reprojecting GeoParquet files to a different CRS, use [geoparquet-io](https://geoparquet.io/):

```bash
gpio reproject input.parquet -o output.parquet --target-crs EPSG:4326
```

## Development

```bash
# Install dev dependencies
uv sync --dev

# Run tests
uv run pytest

# Run linting
uv run ruff check .

# Format code
uv run ruff format .
```

### Changing dependencies

After editing `pyproject.toml`, run `uv lock` and stage `uv.lock` in the **same**
commit:

```bash
uv lock
git add pyproject.toml uv.lock
```

The pre-commit `pytest` hook and CI both run with `--locked`, so a `pyproject.toml`
change without a matching `uv.lock` fails with `error: The lockfile at uv.lock needs
to be updated`. Staging only `pyproject.toml` fails the same way even after running
`uv lock`, because pre-commit stashes the unstaged lockfile before running the hook.

## License

Apache-2.0
