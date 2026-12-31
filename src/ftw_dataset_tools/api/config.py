"""Config-driven workflow schema and loading for FTW dataset creation.

This module defines the YAML config schema for ``ftwd run`` as a set of
dataclasses, plus helpers to load/validate a config file, fill in defaults, and
produce a fully-resolved provenance record.

The config is the single source of truth for a dataset build: every setting that
the ``create-dataset`` pipeline accepts has a home here. Loading a config resolves
all defaults so the resolved form can be written alongside the output for
reproducibility.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ftw_dataset_tools import __version__
from ftw_dataset_tools.api import chip_grid, field_stats, scale, splits
from ftw_dataset_tools.api.admin_extent import AdminExtentError, AdminExtentSpec
from ftw_dataset_tools.api.chip_borders import DEFAULT_BORDER_GAP_CHIPS
from ftw_dataset_tools.api.imagery.parallel import MAX_WORKERS
from ftw_dataset_tools.api.imagery.slots import (
    DEFAULT_IMAGERY_MODE,
    InvalidImageryModeError,
    normalize_imagery_modes,
)
from ftw_dataset_tools.api.label_extent import LabelExtentError, load_label_extent
from ftw_dataset_tools.api.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = get_logger(__name__)

# Mask types that ``create-masks`` understands. Kept here so config validation
# gives the same error the CLI does.
VALID_MASK_TYPES = (
    "instance",
    "semantic_2_class",
    "semantic_3_class",
    "decode_boundary",
    "decode_distance",
)

# Mask types produced when no explicit set is requested. The DECODE layers are
# opt-in: they are derived products, and the float32 distance map noticeably
# increases dataset size.
DEFAULT_MASK_TYPES = ("instance", "semantic_2_class", "semantic_3_class")
# stages.masks.hidden_field_share: the share of a field's area under fields burned
# over it at which drop_hidden_fields drops it (see api/hidden_fields.py).
DEFAULT_HIDDEN_FIELD_SHARE = 0.95

# Mask types derived from another mask rather than burned in from vectors, and
# the type they derive from. Kept as strings here so config validation stays
# independent of api.masks; the enum-level copy lives there as
# ``masks._DERIVED_MASK_TYPES`` and a drift test asserts the two agree.
DERIVED_MASK_TYPES = ("decode_boundary", "decode_distance")
DERIVED_MASK_SOURCE = "semantic_2_class"

#: How the imagery stage materialises each chip's picture.
#: "clip" writes a local 4-band GeoTIFF per chip and previews that.
#: "preview" leaves the scene COG remote - the chip item still references the full
#: asset as <season>_visual - and renders only the overlay preview, reading the
#: chip's window out of that scene. Cheap enough to run over a whole country.
DOWNLOAD_MODE_CLIP = "clip"
DOWNLOAD_MODE_PREVIEW = "preview"
DOWNLOAD_MODES = (DOWNLOAD_MODE_CLIP, DOWNLOAD_MODE_PREVIEW)

# The only non-boolean value stages.docs.pmtiles accepts. Booleans are checked
# with isinstance so the YAML string "true" is rejected rather than coerced.
PMTILES_AUTO = "auto"

# Current config schema version. Bump when the schema changes incompatibly.
CONFIG_SCHEMA_VERSION = 1

# Concurrent chips for the imagery stages. Both are network-bound, so a handful
# of threads turns a multi-day run over thousands of chips into hours.
DEFAULT_IMAGERY_WORKERS = 4

# Scene search backends for the selection stage. "parquet" queries the
# Sentinel-2 STAC-GeoParquet mirror on source.coop (no API, no rate limit);
# "earth-search" queries the Earth Search STAC API, which rate-bans
# aggressive clients, so its worker default stays low.
SEARCH_BACKENDS = ("parquet", "earth-search")

# select_images keys that only mean something for imagery_mode "scenes".
SCENE_ONLY_SELECT_KEYS = (
    "cloud_cover_chip",
    "buffer_days",
    "num_buffer_expansions",
    "buffer_expansion_size",
    "search_backend",
)

MOSAIC_PREVIEW_UNSUPPORTED = (
    "stages.download_images.mode 'preview' is not available with imagery_mode 'mosaics'. "
    "This is expected: preview mode draws from each scene's ready-made true-colour image, "
    "which mosaics do not have. Use mode 'clip', or imagery_mode [scenes, mosaics], "
    "where 'preview' previews the scenes and clips the mosaics."
)
DEFAULT_PARQUET_WORKERS = 16


def default_selection_workers(search_backend: str) -> int:
    """Default selection worker count for a scene search backend."""
    return DEFAULT_PARQUET_WORKERS if search_backend == "parquet" else DEFAULT_IMAGERY_WORKERS


# YAML keys allowed at the top level of a config file. `class_filter` on
# DatasetConfig is resolved from stages.masks.class_filter, not set via YAML.
_ALLOWED_TOP_KEYS = (
    "fields_file",
    "output_dir",
    "name",
    "year",
    "skip_reproject",
    "source_via",
    "source_title",
    "stages",
    "metadata",
)


class ConfigError(ValueError):
    """Raised when a config file is malformed or contains invalid values."""


class ClassFilterError(ConfigError):
    """Raised when a class filter file is malformed or inconsistent with the data."""


def _blank_column(raw: Any, path: Path) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ClassFilterError(f"Class filter {path}: 'blank_column' must be a column name.")
    return raw.strip()


def _max_area_ha(raw: Any, include: list[str], path: Path) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ClassFilterError(f"Class filter {path}: 'max_area_ha' must map classes to hectares.")
    limits = {str(name): value for name, value in raw.items()}
    for name, value in limits.items():
        if name not in include:
            raise ClassFilterError(
                f"Class filter {path}: 'max_area_ha' class {name!r} is not in 'include'."
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not 0 < value < math.inf
        ):
            raise ClassFilterError(
                f"Class filter {path}: 'max_area_ha' of {name!r} must be a positive number."
            )
    return {name: float(value) for name, value in limits.items()}


@dataclass
class ClassFilter:
    """A field/background class filter loaded from a self-contained YAML file.

    Attributes:
        column: Column in the fields file holding the class/crop-type value.
        include: Class values that count as field (rasterized as foreground).
        exclude: Class values that count as background.
        source: Path the filter was loaded from (for provenance).
        column_aliases: Fallback column names, tried (in order) when ``column`` is
            not present in the fields file. Lets one filter work across datasets
            that name the column differently (e.g. ``crop_code`` vs ``crop:code``).
        blank_column: Column whose value is the class where ``column`` is blank or null
            (e.g. ``crop:name`` for parcels that have a crop name but no code).
        max_area_ha: For some ``include`` classes, the largest area in hectares that still
            counts as field. Larger polygons of the class are background.

    Class values are compared as strings, so numeric crop codes work too.
    """

    column: str
    include: list[str]
    exclude: list[str]
    source: str | None = None
    column_aliases: list[str] = field(default_factory=list)
    blank_column: str | None = None
    max_area_ha: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> ClassFilter:
        """Load and structurally validate a class filter YAML file."""
        filter_path = Path(path)
        if not filter_path.exists():
            raise ClassFilterError(f"Class filter file not found: {filter_path}")

        try:
            raw = yaml.safe_load(filter_path.read_text())
        except yaml.YAMLError as err:
            raise ClassFilterError(
                f"Could not parse class filter YAML {filter_path}: {err}"
            ) from err

        if not isinstance(raw, dict):
            raise ClassFilterError(
                f"Class filter {filter_path} must be a mapping with 'column', "
                "'include', and 'exclude'."
            )
        unknown = set(raw) - {"column", "include", "exclude", "blank_column", "max_area_ha"}
        if unknown:
            raise ClassFilterError(
                f"Unknown key(s) in class filter {filter_path.name}: "
                f"{', '.join(sorted(unknown))}. Allowed: column, include, exclude, "
                "blank_column, max_area_ha."
            )

        # 'column' may be a single name or a list of candidate names (first is
        # primary; the rest are fallbacks tried when the primary is absent).
        raw_col = raw.get("column")
        if isinstance(raw_col, str) and raw_col:
            column, aliases = raw_col, []
        elif isinstance(raw_col, list) and raw_col:
            names = [str(x).strip() for x in raw_col if str(x).strip()]
            if not names:
                raise ClassFilterError(f"Class filter {filter_path}: 'column' list is empty.")
            column, aliases = names[0], names[1:]
        else:
            raise ClassFilterError(
                f"Class filter {filter_path} must specify 'column' as a string or "
                "a non-empty list of strings."
            )

        include = _as_str_list(raw.get("include"), "include", filter_path)
        exclude = _as_str_list(raw.get("exclude"), "exclude", filter_path)
        if not include and not exclude:
            raise ClassFilterError(
                f"Class filter {filter_path} must list at least one class in "
                "'include' or 'exclude'."
            )

        overlap = sorted(set(include) & set(exclude))
        if overlap:
            raise ClassFilterError(
                f"Class filter {filter_path}: classes appear in both include and exclude: {overlap}"
            )

        return cls(
            column=column,
            include=include,
            exclude=exclude,
            source=str(filter_path),
            column_aliases=aliases,
            blank_column=_blank_column(raw.get("blank_column"), filter_path),
            max_area_ha=_max_area_ha(raw.get("max_area_ha"), include, filter_path),
        )

    def handled(self) -> set[str]:
        """Return the set of all classes the filter accounts for."""
        return set(self.include) | set(self.exclude)

    def column_candidates(self) -> list[str]:
        """Column names to try, primary first."""
        return [self.column, *self.column_aliases]

    def resolve_column(self, available: Iterable[str]) -> str:
        """Return the first candidate column present in ``available``.

        Raises:
            ClassFilterError: If none of the candidate columns, or no ``blank_column``, is present.
        """
        available = set(available)
        if self.blank_column is not None and self.blank_column not in available:
            raise ClassFilterError(
                f"The class filter's 'blank_column' {self.blank_column!r} is not in the "
                f"fields file. Available columns: {sorted(available)}"
            )
        for candidate in self.column_candidates():
            if candidate in available:
                return candidate
        raise ClassFilterError(
            f"None of the class filter columns {self.column_candidates()} are in the "
            f"fields file. Available columns: {sorted(available)}"
        )

    def validate_against(self, distinct: set[str | None]) -> None:
        """Enforce that every non-null class in the data is handled.

        NULL class values are treated as background (they fall outside ``include``,
        so they are not rasterized as field) and never block the run.

        Args:
            distinct: Distinct class values found in the data (may contain None).

        Raises:
            ClassFilterError: If any non-null value in the data is in neither
                include nor exclude.
        """
        handled = self.handled()
        offenders = sorted(v for v in distinct if v is not None and v not in handled)
        if offenders:
            raise ClassFilterError(
                f"Column '{self.column}' has values not covered by the class filter. "
                f"Add each to include or exclude: {offenders}"
            )

        if None in distinct:
            logger.info("Note: null class values are present and treated as background.")

        present = {value for value in distinct if value is not None}
        absent = sorted(handled - present)
        if absent:
            logger.warning(
                f"class filter lists {len(absent)} class(es) not present in the data: {absent}"
            )


@dataclass
class ChipsConfig:
    """Settings for the chips stage (field coverage statistics)."""

    min_coverage: float = field_stats.DEFAULT_MIN_COVERAGE
    drop_border_chips: bool = False
    # Widest unlabelled gap, in chips, that still counts as interior; wider gaps are edges.
    border_gap_chips: int = DEFAULT_BORDER_GAP_CHIPS
    # Minimum chip area as a percentage of a full km_size x km_size cell. Drops the
    # slivers left where MGRS cells are clipped at UTM zone boundaries. Set to 0 to
    # keep them.
    min_chip_area: float = field_stats.DEFAULT_MIN_CHIP_AREA
    # Chip edge length in kilometres (0.1 = 100 m chips). The FTW grid is cut to this
    # size; a grid_file is used as-is, so match this to it. Also the reference for
    # min_chip_area and the border step.
    km_size: float = field_stats.DEFAULT_CHIP_KM_SIZE
    # Local FTW grid parquet to use instead of the generated grid. Path is
    # resolved relative to the config file. Optional.
    grid_file: str | None = None
    # Remote grid source (URL / S3 glob) to fetch the cells from instead of
    # generating them; "dynamic" (the default) generates them from MGRS math.
    # Ignored when grid_file is set. Optional.
    grid_source: str | None = None
    # Per-chip HCAT crop composition (skipped automatically when the fields lack hcat:code).
    crop_stats: bool = True
    # Per-chip land cover from the Impact Observatory annual maps on Planetary
    # Computer. Off by default: it reads remote rasters for every chip.
    land_cover: bool = False
    # Per-chip country, first- and second-level unit names from FAO GAUL 2024 on
    # Source Cooperative. Off by default: it reads remote boundaries.
    admin_names: bool = False
    # Keep only the chips whose centre is in one of these countries (GAUL ISO3 codes, as in
    # admin0_iso3). Needs admin_names. Optional.
    countries: list[str] | None = None
    # Per-field mean and std of the AlphaEarth Foundations and OlmoEarth v1.3 embeddings
    # for the dataset's year, written to <name>_field_embeddings.parquet (one row per
    # field, not per chip). Off by default: it reads remote embeddings under every field.
    field_embeddings: bool = False
    # Grid cells per coverage batch. Lower it when the coverage step runs the
    # machine out of memory on a dense, country-sized input.
    coverage_batch_size: int = field_stats.DEFAULT_COVERAGE_BATCH_SIZE
    # Background selection (select-background output; path resolved relative to the
    # config file) whose cells of the config's year become the chips instead of the
    # grid cells under the fields. Needs min_coverage 0, drop_border_chips and
    # field_embeddings false and no scale; see api/background_chips.py. Optional.
    background_cells: str | None = None


@dataclass
class ScaleConfig:
    """Settings for the scale stage (nested, hash-based chip subsets)."""

    percent: float = scale.DEFAULT_SCALE_PERCENT
    min_blocks_per_square: int = scale.DEFAULT_MIN_BLOCKS_PER_SQUARE


@dataclass
class SplitsConfig:
    """Settings for the train/val/test split stage."""

    split_type: str | None = None
    split_percents: tuple[int, int, int] = (80, 10, 10)
    random_seed: int = 42


@dataclass
class MasksConfig:
    """Settings for the raster mask stage."""

    mask_types: list[str] = field(default_factory=lambda: list(DEFAULT_MASK_TYPES))
    resolution: float = 10.0
    workers: int | None = None
    presence_only: bool = False
    # Path to a class filter YAML (resolved relative to the config file). Optional.
    class_filter: str | None = None
    # When true, cells whose mask file already exists (non-empty) are not recreated.
    skip_existing: bool = False
    # Source crop column for instance labels.
    crop_column: str | None = None
    # Rasterize each chip on its own UTM zone's grid (square pixels, one shape per
    # chip size). False rasterizes in the chips file's CRS (lon/lat), as before.
    utm: bool = True
    # Width in metres to burn boundary lines at (UTM only). Unset, they are one pixel
    # wide, so their width scales with `resolution`.
    boundary_width_m: float | None = None
    # Write each chip's field outlines (<chip>_fields.parquet) beside its masks.
    field_vectors: bool = True
    # Path to EPSG:4326 polygons (GeoParquet, resolved relative to the config file)
    # inside which the labels are complete. Inside, unlabelled pixels are background
    # (0); outside, unknown (3). Chips wholly outside are dropped. Optional; an
    # alternative to presence_only and admin_extent.
    label_extent: str | None = None
    # FAO GAUL 2024 administrative unit(s) (ISO3 codes, gaul1:<code>, gaul2:<code>,
    # with optional exclude units) inside which the labels are complete; built into
    # <name>_admin_extent.parquet in the chips stage. Alternative to label_extent and
    # presence_only.
    admin_extent: AdminExtentSpec | None = None
    # Drop the fields the instance mask cannot show: those with at least
    # hidden_field_share of their area under fields burned over them (duplicates, or
    # a field covered by smaller ones; a smaller field inside a larger one is burned
    # on top and kept). Which shows never depends on the file's row order. They then
    # get no boundary lines, outlines, chip field counts or crop shares either: every
    # stage from chips on reads a filtered fields file. Off by default.
    drop_hidden_fields: bool = False
    hidden_field_share: float = DEFAULT_HIDDEN_FIELD_SHARE
    # Drop the fields narrower than this many metres (twice the area over the
    # perimeter), after the class filter and before the hidden fields: strips cut off
    # parcels as records of their own get no instance pixels but double the boundary
    # line beside them. Like hidden fields, they leave every stage from chips on. Unset
    # (the default), no field is dropped for its width.
    min_field_width: float | None = None

    @property
    def has_extent(self) -> bool:
        """Whether the masks use a label extent (from a file or FAO GAUL 2024)."""
        return self.label_extent is not None or self.admin_extent is not None


@dataclass
class StacConfig:
    """Settings for the STAC generation stage."""

    # Compute file:checksum (multihash sha256) for every asset. Optional in
    # Portolan and slow on tens of thousands of COGs, so off by default.
    checksums: bool = False
    # Record the WorldCereal crop calendar (summer and winter planting/harvest days)
    # on every chip, and date chip items by their summer season, not the whole year.
    crop_calendar: bool = True


@dataclass
class FetchConfig:
    """Settings for the fetch stage."""

    cache_dir: str = "~/.cache/ftwd/sources"
    refresh: bool = False


# Provider roles ftwd may write. "host" is reserved for whoever publishes the
# catalog (the catalog repository adds it), so a config must not claim it.
PROVIDER_ROLES = ("licensor", "producer", "processor")

_METADATA_KEYS = (
    "title",
    "description",
    "license",
    "license_url",
    "version",
    "attribution",
    "keywords",
    "providers",
)


@dataclass
class ProviderConfig:
    """One STAC provider (producer, licensor or processor) named in the config."""

    name: str
    roles: list[str] = field(default_factory=list)
    url: str | None = None


@dataclass
class MetadataConfig:
    """Publishable collection metadata (spec section 3.2).

    Every field is optional so existing configs keep working; the STAC stage
    warns when ``license`` is missing because the output is then not
    Portolan-publishable.
    """

    title: str | None = None
    description: str | None = None
    license: str | None = None
    license_url: str | None = None
    version: str | None = None
    attribution: str | None = None
    keywords: list[str] = field(default_factory=list)
    providers: list[ProviderConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> MetadataConfig:
        if not isinstance(data, dict):
            raise ConfigError("'metadata' must be a mapping.")
        _reject_unknown(data, set(_METADATA_KEYS), context="metadata")

        raw_keywords = data.get("keywords")
        if raw_keywords is None:
            raw_keywords = []
        if not isinstance(raw_keywords, list):
            raise ConfigError("metadata.keywords must be a list of strings.")

        raw_providers = data.get("providers")
        if raw_providers is None:
            raw_providers = []
        if not isinstance(raw_providers, list):
            raise ConfigError("metadata.providers must be a list of mappings.")
        providers = []
        for index, raw in enumerate(raw_providers):
            if not isinstance(raw, dict) or not raw.get("name"):
                raise ConfigError(f"metadata.providers[{index}] must be a mapping with a 'name'.")
            _reject_unknown(raw, {"name", "roles", "url"}, context=f"metadata.providers[{index}]")
            roles = raw.get("roles")
            if roles is None:
                roles = []
            if not isinstance(roles, list):
                raise ConfigError(f"metadata.providers[{index}].roles must be a list.")
            providers.append(
                ProviderConfig(
                    name=str(raw["name"]),
                    roles=[str(r) for r in roles],
                    url=_opt_str(raw.get("url")),
                )
            )

        meta = cls(
            title=_opt_str(data.get("title")),
            description=_opt_str(data.get("description")),
            license=_opt_str(data.get("license")),
            license_url=_opt_str(data.get("license_url")),
            version=_opt_str(data.get("version")),
            attribution=_opt_str(data.get("attribution")),
            keywords=[str(k) for k in raw_keywords],
            providers=providers,
        )
        meta.validate()
        return meta

    def validate(self) -> None:
        if self.license == "proprietary":
            raise ConfigError(
                "metadata.license 'proprietary' is not allowed; use an SPDX identifier, "
                "or 'other' with metadata.license_url."
            )
        if self.license == "other" and not self.license_url:
            raise ConfigError("metadata.license 'other' requires metadata.license_url.")
        for provider in self.providers:
            bad = sorted(set(provider.roles) - set(PROVIDER_ROLES))
            if bad:
                allowed = ", ".join(PROVIDER_ROLES)
                raise ConfigError(
                    f"metadata.providers '{provider.name}' has invalid roles {bad}; "
                    f"allowed: {allowed} ('host' is added by the publishing catalog)."
                )


@dataclass
class SelectImagesConfig:
    """Settings for the imagery selection stage."""

    enabled: bool = True
    # "scenes" (planting/harvest, crop calendar), "mosaics" (Q1-Q4 of the same year
    # the scenes use), or a list of both: `imagery_mode: [scenes, mosaics]` gives every chip both
    # sets of imagery. Validation normalises it to a tuple in run order (scenes
    # first); the resolved config writes a single mode back as a plain string.
    imagery_mode: str | tuple[str, ...] = (DEFAULT_IMAGERY_MODE,)
    cloud_cover_chip: float = 2.0
    nodata_max: float = 0.0
    buffer_days: int = 14
    num_buffer_expansions: int = 3
    buffer_expansion_size: int = 14
    search_backend: str = "parquet"
    # Chips are selected in parallel: each one costs several scene searches that
    # spend nearly all their time waiting on the network. None picks the
    # backend's default: 16 for the parquet mirror, 4 for Earth Search (which
    # rate-bans aggressive clients).
    workers: int | None = None

    @property
    def effective_workers(self) -> int:
        """The worker count to run with: explicit value, else the backend default."""
        if self.workers is not None:
            return self.workers
        return default_selection_workers(self.search_backend)

    @property
    def imagery_modes(self) -> tuple[str, ...]:
        """The configured modes as a tuple in run order, whatever form they were given in."""
        return normalize_imagery_modes(self.imagery_mode)


@dataclass
class DownloadImagesConfig:
    """Settings for the imagery download stage."""

    enabled: bool = False
    bands: list[str] = field(default_factory=lambda: ["red", "green", "blue", "nir"])
    resolution: float = 10.0
    # Scenes are downloaded in parallel; the STAC item writes stay serialized.
    workers: int = DEFAULT_IMAGERY_WORKERS
    # Leave chips that already have local imagery alone, so a rerun picks up where
    # it stopped. Set false to fetch every chip again - which is the only way to
    # pick up a changed `bands` or `resolution`, since resume skips on the local
    # file existing and never checks what is inside it.
    resume: bool = True
    #: "clip" (default) or "preview"; see DOWNLOAD_MODES. "preview" applies to scenes
    #: only: with `imagery_mode: [scenes, mosaics]` the scenes are previewed and the
    #: mosaics still clipped, since a mosaic has no remote true-colour image to
    #: preview from.
    mode: str = DOWNLOAD_MODE_CLIP


@dataclass
class DocsConfig:
    """Settings for the docs stage (PMTiles, styles, README.md and AGENTS.md)."""

    # "auto" builds PMTiles only when tippecanoe is installed (warning otherwise),
    # true requires it, false skips tiles and the styles that depend on them.
    pmtiles: str | bool = "auto"
    readme: bool = True
    agents: bool = True


@dataclass
class StagesConfig:
    """Per-stage settings. Stages with no options (boundaries) still run."""

    chips: ChipsConfig = field(default_factory=ChipsConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    splits: SplitsConfig = field(default_factory=SplitsConfig)
    masks: MasksConfig = field(default_factory=MasksConfig)
    select_images: SelectImagesConfig = field(default_factory=SelectImagesConfig)
    download_images: DownloadImagesConfig = field(default_factory=DownloadImagesConfig)
    stac: StacConfig = field(default_factory=StacConfig)
    fetch: FetchConfig = field(default_factory=FetchConfig)
    docs: DocsConfig = field(default_factory=DocsConfig)


@dataclass
class DatasetConfig:
    """Top-level config for a dataset build.

    Attributes:
        fields_file: Path to the input GeoParquet field boundaries.
        output_dir: Output directory. If None, derived from the input stem.
        name: Dataset name used in filenames. If None, derived from the input stem.
        year: Calendar year for temporal extent (optional if the fields file has
            a determination_datetime column).
        skip_reproject: If True, fail instead of reprojecting non-4326 input.
        stages: Per-stage settings.
        metadata: Publishable collection metadata (title, license, providers, ...).
            Optional.
        class_filter: Resolved class filter (loaded from stages.masks.class_filter).
            Not set directly from YAML; populated by load_config / create_dataset.
        written_paths: The file references load_config resolved against the config
            file's directory, keyed by their place under ``stages`` (e.g.
            ``("masks", "label_extent")``), as ``(written, resolved)``. The resolved
            paths are this machine's own; the provenance records the written reference
            instead, as long as the stage still holds the path it resolved to.
    """

    fields_file: str
    output_dir: str | None = None
    name: str | None = None
    year: int | None = None
    skip_reproject: bool = False
    source_via: str | None = None
    source_title: str | None = None
    stages: StagesConfig = field(default_factory=StagesConfig)
    metadata: MetadataConfig | None = None
    class_filter: ClassFilter | None = None
    written_paths: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict, repr=False)

    # ---- construction ---------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetConfig:
        """Build and validate a config from a plain dict (e.g. parsed YAML)."""
        if not isinstance(data, dict):
            raise ConfigError("Config root must be a mapping of keys to values.")

        # Ignore a documented schema-version key if present.
        data = {k: v for k, v in data.items() if k != "version"}

        # class_filter is resolved from stages.masks.class_filter, never set at the
        # top level via YAML, so it is excluded from the allowed top-level keys.
        _reject_unknown(data, set(_ALLOWED_TOP_KEYS), context="config")

        if "fields_file" not in data or data["fields_file"] is None:
            raise ConfigError("Config must specify 'fields_file'.")

        stages_data = data.get("stages") or {}
        if not isinstance(stages_data, dict):
            raise ConfigError("'stages' must be a mapping.")
        stages = _build_stages(stages_data)

        metadata = None
        if data.get("metadata") is not None:
            metadata = MetadataConfig.from_dict(data["metadata"])

        config = cls(
            fields_file=str(data["fields_file"]),
            output_dir=_opt_str(data.get("output_dir")),
            name=_opt_str(data.get("name")),
            year=data.get("year"),
            skip_reproject=bool(data.get("skip_reproject", False)),
            source_via=_opt_str(data.get("source_via")),
            source_title=_opt_str(data.get("source_title")),
            stages=stages,
            metadata=metadata,
        )
        config.validate()
        return config

    @classmethod
    def from_kwargs(
        cls,
        *,
        fields_file: str,
        output_dir: str | None,
        field_dataset: str | None,
        split_type: str | None,
        split_percents: tuple[int, int, int],
        min_coverage: float,
        resolution: float,
        num_workers: int | None,
        skip_reproject: bool,
        year: int | None,
        mask_types: list[str] | None,
        presence_only: bool,
        drop_border_chips: bool,
        border_gap_chips: int = DEFAULT_BORDER_GAP_CHIPS,
        scale_percent: float = scale.DEFAULT_SCALE_PERCENT,
        scale_min_blocks: int = scale.DEFAULT_MIN_BLOCKS_PER_SQUARE,
        km_size: float = field_stats.DEFAULT_CHIP_KM_SIZE,
        land_cover: bool = False,
        crop_column: str | None = None,
        label_extent: str | Path | None = None,
        admin_extent: AdminExtentSpec | Any = None,
    ) -> DatasetConfig:
        """Build a config from ``create_dataset`` keyword arguments.

        Lets the flag-driven ``create-dataset`` pipeline share the config-driven
        orchestration. Imagery stages are disabled here because the
        ``create-dataset`` API does not run imagery itself.
        """
        parsed_admin = (
            AdminExtentSpec.from_config_value(admin_extent) if admin_extent is not None else None
        )
        resolved_extent: str | None = None
        if label_extent is not None:
            resolved_extent = str(Path(label_extent).resolve())
        config = cls(
            fields_file=str(fields_file),
            output_dir=str(output_dir) if output_dir is not None else None,
            name=field_dataset,
            year=year,
            skip_reproject=skip_reproject,
            stages=StagesConfig(
                chips=ChipsConfig(
                    min_coverage=min_coverage,
                    drop_border_chips=drop_border_chips,
                    border_gap_chips=border_gap_chips,
                    km_size=km_size,
                    land_cover=land_cover,
                ),
                scale=ScaleConfig(percent=scale_percent, min_blocks_per_square=scale_min_blocks),
                splits=SplitsConfig(split_type=split_type, split_percents=split_percents),
                masks=MasksConfig(
                    mask_types=list(mask_types)
                    if mask_types is not None
                    else list(DEFAULT_MASK_TYPES),
                    resolution=resolution,
                    workers=num_workers,
                    presence_only=presence_only,
                    crop_column=crop_column,
                    label_extent=resolved_extent,
                    admin_extent=parsed_admin,
                ),
                select_images=SelectImagesConfig(enabled=False),
                download_images=DownloadImagesConfig(enabled=False),
            ),
        )
        config.validate()
        if resolved_extent is not None:
            try:
                load_label_extent(resolved_extent)
            except LabelExtentError as err:
                raise ConfigError(f"stages.masks.{err}") from err
        return config

    # ---- validation -----------------------------------------------------

    def validate(self) -> None:
        """Validate values, raising ConfigError on the first problem found."""
        # HTTPS only: the recorded checksum should attest to bytes that could not
        # have been swapped in transit, and the intended sources are all HTTPS.
        if self.fields_file.startswith("http://"):
            raise ConfigError(
                "fields_file must use https:// for remote inputs; plain http:// is not allowed."
            )
        if self.source_via is not None and not self.source_via.startswith("https://"):
            raise ConfigError("source_via must be an https URL.")
        if self.source_title is not None and self.source_via is None:
            raise ConfigError("source_title names the source_via collection; set source_via too.")

        split_type = self.stages.splits.split_type
        if split_type is not None and split_type not in splits.SPLIT_TYPE_CHOICES:
            raise ConfigError(
                f"Invalid split_type '{split_type}'. "
                f"Must be one of: {splits.SPLIT_TYPE_CHOICES_STR}."
            )

        try:
            resolved = splits.validate_split_percents(self.stages.splits.split_percents)
        except ValueError as err:
            raise ConfigError(f"Invalid split_percents: {err}") from err
        self.stages.splits.split_percents = resolved

        self._validate_masks()

        if not isinstance(self.stages.chips.crop_stats, bool):
            raise ConfigError("stages.chips.crop_stats must be true or false")
        if not isinstance(self.stages.chips.land_cover, bool):
            raise ConfigError("stages.chips.land_cover must be true or false")
        if not isinstance(self.stages.chips.admin_names, bool):
            raise ConfigError("stages.chips.admin_names must be true or false")
        self._validate_countries()
        if not isinstance(self.stages.chips.field_embeddings, bool):
            raise ConfigError("stages.chips.field_embeddings must be true or false")

        self._validate_background_cells()

        batch_size = self.stages.chips.coverage_batch_size
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ConfigError(
                f"stages.chips.coverage_batch_size must be a positive integer (got {batch_size!r})"
            )

        min_chip_area = self.stages.chips.min_chip_area
        if (
            not isinstance(min_chip_area, int | float)
            or isinstance(min_chip_area, bool)
            or not 0 <= min_chip_area <= 100
        ):
            raise ConfigError(
                "stages.chips.min_chip_area must be a percentage between 0 and 100 "
                f"(got {min_chip_area!r})"
            )

        try:
            chip_grid.chip_size_m(self.stages.chips.km_size)
        except chip_grid.InvalidChipSizeError as err:
            raise ConfigError(f"stages.chips.{err}") from err

        try:
            scale.validate_scale(self.stages.scale.percent, self.stages.scale.min_blocks_per_square)
        except ValueError as err:
            raise ConfigError(f"Invalid stages.scale: {err}") from err

        if not isinstance(self.stages.download_images.resume, bool):
            raise ConfigError("stages.download_images.resume must be true or false")

        if self.stages.select_images.search_backend not in SEARCH_BACKENDS:
            raise ConfigError(
                f"stages.select_images.search_backend must be one of {list(SEARCH_BACKENDS)} "
                f"(got {self.stages.select_images.search_backend!r})"
            )
        if self.stages.select_images.workers is not None:
            _validate_workers(self.stages.select_images.workers, "stages.select_images.workers")
        _validate_workers(self.stages.download_images.workers, "stages.download_images.workers")

        mode = self.stages.download_images.mode
        if mode not in DOWNLOAD_MODES:
            raise ConfigError(
                f"stages.download_images.mode must be one of {list(DOWNLOAD_MODES)} (got {mode!r})"
            )

        self._validate_imagery_mode()

        pmtiles = self.stages.docs.pmtiles
        if not isinstance(pmtiles, bool) and pmtiles != PMTILES_AUTO:
            raise ConfigError(
                'stages.docs.pmtiles must be "auto", true or false '
                f'(got {pmtiles!r}). Note that a quoted "true" is a string, not a boolean.'
            )

        if self.metadata is not None:
            self.metadata.validate()

    def _validate_masks(self) -> None:
        for mask_type in self.stages.masks.mask_types:
            if mask_type not in VALID_MASK_TYPES:
                raise ConfigError(
                    f"Invalid mask type '{mask_type}'. "
                    f"Must be one of: {', '.join(VALID_MASK_TYPES)}."
                )
        if not self.stages.masks.mask_types:
            raise ConfigError("masks.mask_types must list at least one mask type.")

        # The DECODE layers are derived from the 2-class mask, which is also the
        # field-extent target of the DECODE multi-task set (see api/decode.py).
        # Requesting them without it yields an incomplete label set, so require it
        # rather than silently writing a mask the caller did not ask for.
        requested = set(self.stages.masks.mask_types)
        derived = requested.intersection(DERIVED_MASK_TYPES)
        if derived and DERIVED_MASK_SOURCE not in requested:
            fixed = [DERIVED_MASK_SOURCE, *self.stages.masks.mask_types]
            raise ConfigError(
                f"Mask type(s) {', '.join(sorted(derived))} are derived from "
                f"'{DERIVED_MASK_SOURCE}', which is also the DECODE field-extent "
                f"target. Add '{DERIVED_MASK_SOURCE}' to masks.mask_types, i.e. "
                f"mask_types: [{', '.join(fixed)}]"
            )

        if not isinstance(self.stages.masks.skip_existing, bool):
            raise ConfigError("stages.masks.skip_existing must be true or false")
        if not isinstance(self.stages.masks.utm, bool):
            raise ConfigError("stages.masks.utm must be true or false")
        width = self.stages.masks.boundary_width_m
        if width is not None and (
            isinstance(width, bool) or not isinstance(width, int | float) or width <= 0
        ):
            raise ConfigError("stages.masks.boundary_width_m must be a positive number of metres")
        if width is not None and not self.stages.masks.utm:
            raise ConfigError("stages.masks.boundary_width_m needs stages.masks.utm: true")
        if width is not None and width < 2 * self.stages.masks.resolution:
            raise ConfigError(
                "stages.masks.boundary_width_m must be at least two mask pixels "
                "(2 x stages.masks.resolution); leave it unset for one-pixel lines"
            )
        if not isinstance(self.stages.masks.field_vectors, bool):
            raise ConfigError("stages.masks.field_vectors must be true or false")
        self._validate_hidden_fields()
        self._validate_min_field_width()

        self._validate_label_extent()
        self._validate_admin_extent()

        crop_column = self.stages.masks.crop_column
        if crop_column is not None and (
            not isinstance(crop_column, str)
            or not crop_column.strip()
            or "instance" not in self.stages.masks.mask_types
        ):
            raise ConfigError(
                "stages.masks.crop_column requires a column name and mask_types: [instance]"
            )

    def _validate_countries(self) -> None:
        countries = self.stages.chips.countries
        if countries is None:
            return
        if (
            not isinstance(countries, list)
            or not countries
            or not all(isinstance(c, str) and len(c) == 3 for c in countries)
        ):
            raise ConfigError(
                "stages.chips.countries must be a list of ISO 3166-1 alpha-3 codes, "
                f"such as [ESP] (got {countries!r})"
            )
        if not self.stages.chips.admin_names:
            raise ConfigError("stages.chips.countries needs stages.chips.admin_names: true")

    def _validate_background_cells(self) -> None:
        """Background cells are kept whatever their coverage, in wall-to-wall labels only."""
        chips = self.stages.chips
        cells = chips.background_cells
        if cells is None:
            return
        if not isinstance(cells, str) or not cells.strip():
            raise ConfigError("stages.chips.background_cells must be a path to a selection file")
        problems = [
            ("grid_file", chips.grid_file is not None, "the selection is the grid"),
            ("min_coverage", chips.min_coverage != 0, "set it to 0: the cells hold no field"),
            ("drop_border_chips", chips.drop_border_chips, "set it to false"),
            ("presence_only", self.stages.masks.presence_only, "background needs full labels"),
            ("label_extent", self.stages.masks.label_extent is not None, "as for presence_only"),
            ("admin_extent", self.stages.masks.admin_extent is not None, "as for label_extent"),
            ("field_embeddings", chips.field_embeddings, "no background chip holds a field"),
            ("field_vectors", self.stages.masks.field_vectors, "set it to false: no outlines"),
            ("stages.scale", self.stages.scale.percent < 100, "it would drop selected cells"),
        ]
        for key, bad, why in problems:
            if bad:
                raise ConfigError(f"stages.chips.background_cells does not go with {key} ({why})")
        if self.year is None:
            raise ConfigError("stages.chips.background_cells needs year: the selection is by year")

    def _validate_hidden_fields(self) -> None:
        masks = self.stages.masks
        if not isinstance(masks.drop_hidden_fields, bool):
            raise ConfigError("stages.masks.drop_hidden_fields must be true or false")
        share = masks.hidden_field_share
        if isinstance(share, bool) or not isinstance(share, int | float) or not 0 < share <= 1:
            raise ConfigError(
                "stages.masks.hidden_field_share must be a share of a field's area, "
                f"above 0 and at most 1 (got {share!r})"
            )
        if share != DEFAULT_HIDDEN_FIELD_SHARE and not masks.drop_hidden_fields:
            raise ConfigError(
                "stages.masks.hidden_field_share needs stages.masks.drop_hidden_fields: true"
            )

    def _validate_min_field_width(self) -> None:
        width = self.stages.masks.min_field_width
        if width is None:
            return
        valid = isinstance(width, int | float) and not isinstance(width, bool)
        if not valid or not 0 < width < float("inf"):
            raise ConfigError(
                f"stages.masks.min_field_width must be a width in metres above 0 (got {width!r})"
            )

    def _validate_label_extent(self) -> None:
        extent = self.stages.masks.label_extent
        if extent is None:
            return
        if not isinstance(extent, str) or not extent.strip():
            raise ConfigError("stages.masks.label_extent must be a path to a GeoParquet file")
        if self.stages.masks.presence_only:
            raise ConfigError(
                "stages.masks.label_extent and presence_only are alternatives: presence_only "
                "makes every unlabelled pixel unknown, label_extent only those outside the "
                "extent. Set one of them."
            )

    def _validate_admin_extent(self) -> None:
        raw = self.stages.masks.admin_extent
        if raw is None:
            return
        try:
            self.stages.masks.admin_extent = AdminExtentSpec.from_config_value(raw)
        except AdminExtentError as err:
            raise ConfigError(f"stages.masks.admin_extent: {err}") from err
        if self.stages.masks.label_extent is not None:
            raise ConfigError(
                "stages.masks.admin_extent and label_extent are alternatives: admin_extent "
                "builds the extent from FAO GAUL 2024, label_extent reads a polygon file. "
                "Set one of them."
            )
        if self.stages.masks.presence_only:
            raise ConfigError(
                "stages.masks.admin_extent and presence_only are alternatives: presence_only "
                "makes every unlabelled pixel unknown, admin_extent only those outside the "
                "administrative region. Set one of them."
            )
        if self.stages.chips.drop_border_chips:
            raise ConfigError(
                "stages.masks.admin_extent and stages.chips.drop_border_chips do the same job: "
                "drop_border_chips removes the chips along a border, admin_extent keeps them "
                "with the other side unknown. Set drop_border_chips: false."
            )

    def _validate_imagery_mode(self) -> None:
        select = self.stages.select_images
        try:
            select.imagery_mode = normalize_imagery_modes(select.imagery_mode)
        except InvalidImageryModeError as err:
            raise ConfigError(f"stages.select_images.{err}") from err
        if "scenes" in select.imagery_mode:
            return
        defaults = SelectImagesConfig()
        for key in SCENE_ONLY_SELECT_KEYS:
            if getattr(select, key) != getattr(defaults, key):
                raise ConfigError(
                    f"stages.select_images.{key} only applies to imagery_mode 'scenes'; "
                    "remove it for mosaics."
                )
        if self.stages.download_images.mode == DOWNLOAD_MODE_PREVIEW:
            raise ConfigError(MOSAIC_PREVIEW_UNSUPPORTED)

    # ---- provenance -----------------------------------------------------

    def config_dict(self) -> dict[str, Any]:
        """Return the config as a plain dict with defaults resolved; unset optional settings are left out."""
        data = asdict(self)
        # asdict turns the split_percents tuple into a list; keep it a list for YAML.
        data["stages"]["splits"]["split_percents"] = list(self.stages.splits.split_percents)
        # One mode stays the plain string configs have always resolved to; several
        # become a YAML list (safe_dump cannot write a tuple).
        modes = self.stages.select_images.imagery_modes
        data["stages"]["select_images"]["imagery_mode"] = (
            modes[0] if len(modes) == 1 else list(modes)
        )
        # Written only when set, so a config without one resolves exactly as before.
        if self.stages.masks.label_extent is None:
            del data["stages"]["masks"]["label_extent"]
        if self.stages.masks.admin_extent is None:
            del data["stages"]["masks"]["admin_extent"]
        else:
            data["stages"]["masks"]["admin_extent"] = (
                self.stages.masks.admin_extent.to_config_value()
            )
        # Unset, these are no-ops; written, they read as settings the build used.
        if self.stages.masks.boundary_width_m is None:
            del data["stages"]["masks"]["boundary_width_m"]
        if self.source_title is None:
            del data["source_title"]
        if self.class_filter is not None:
            for key in ("blank_column", "max_area_ha"):
                if not data["class_filter"][key]:
                    del data["class_filter"][key]
        if not self.stages.masks.drop_hidden_fields:
            del data["stages"]["masks"]["drop_hidden_fields"]
            del data["stages"]["masks"]["hidden_field_share"]
        if self.stages.masks.min_field_width is None:
            del data["stages"]["masks"]["min_field_width"]
        if self.stages.chips.background_cells is None:
            del data["stages"]["chips"]["background_cells"]
        if self.stages.splits.split_type is None:
            del data["stages"]["splits"]
        elif self.stages.splits.split_type == "predefined":  # the source sets the split
            del data["stages"]["splits"]["split_percents"]
        _record_written_paths(data, self.written_paths, self.stages.masks.class_filter)
        return data

    def provenance_dict(self, generated_at: datetime | None = None) -> dict[str, Any]:
        """Return a resolved provenance record for output and STAC embedding.

        ``source`` and ``ftwd_git_commit`` start out ``None`` here; the pipeline's
        ``build_context`` fills them in once the input is resolved.
        """
        stamp = generated_at or datetime.now(UTC)
        return {
            "ftwd_version": __version__,
            "ftwd_git_commit": None,
            "config_schema_version": CONFIG_SCHEMA_VERSION,
            "generated_at": stamp.isoformat(),
            "source": None,
            "config": self.config_dict(),
        }


def load_config(path: str | Path) -> DatasetConfig:
    """Load and validate a YAML config file into a DatasetConfig."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text())
    except yaml.YAMLError as err:
        raise ConfigError(f"Could not parse YAML config {config_path}: {err}") from err

    if raw is None:
        raise ConfigError(f"Config file is empty: {config_path}")

    config = DatasetConfig.from_dict(raw)

    # Resolve the optional class filter relative to the config file's directory.
    filter_ref = config.stages.masks.class_filter
    if filter_ref is not None:
        filter_path = Path(filter_ref)
        if not filter_path.is_absolute():
            filter_path = (config_path.parent / filter_path).resolve()
        config.class_filter = ClassFilter.from_file(filter_path)

    # Resolve an optional local grid file relative to the config file's directory.
    grid_ref = config.stages.chips.grid_file
    if grid_ref is not None:
        grid_path = Path(grid_ref)
        if not grid_path.is_absolute():
            grid_path = (config_path.parent / grid_path).resolve()
        config.stages.chips.grid_file = str(grid_path)
        config.written_paths["chips", "grid_file"] = (grid_ref, str(grid_path))

    cells_ref = config.stages.chips.background_cells
    if cells_ref is not None:
        cells_path = Path(cells_ref)
        if not cells_path.is_absolute():
            cells_path = (config_path.parent / cells_path).resolve()
        config.stages.chips.background_cells = str(cells_path)
        config.written_paths["chips", "background_cells"] = (cells_ref, str(cells_path))

    _resolve_label_extent(config, config_path)

    return config


def _resolve_label_extent(config: DatasetConfig, config_path: Path) -> None:
    """Resolve stages.masks.label_extent against the config file's directory and validate it."""
    extent_ref = config.stages.masks.label_extent
    if extent_ref is None:
        return
    extent_path = Path(extent_ref)
    if not extent_path.is_absolute():
        extent_path = (config_path.parent / extent_path).resolve()
    try:
        load_label_extent(extent_path)
    except LabelExtentError as err:
        raise ConfigError(f"stages.masks.{err}") from err
    config.stages.masks.label_extent = str(extent_path)
    config.written_paths["masks", "label_extent"] = (extent_ref, str(extent_path))


def _record_written_paths(
    data: dict[str, Any],
    written_paths: dict[tuple[str, str], tuple[str, str]],
    class_filter_ref: str | None,
) -> None:
    """Put the config's own file references into ``data`` in place of the resolved paths.

    A provenance record that names the paths a builder resolved (``/home/ubuntu/...``)
    can't be followed anywhere else; the references as the config wrote them can,
    next to the config file. A path set on the config after loading is recorded as set.
    """
    del data["written_paths"]
    for (stage, name), (written, resolved) in written_paths.items():
        stage_data = data["stages"][stage]
        if stage_data.get(name) == resolved:
            stage_data[name] = written
    if data["class_filter"] is not None and class_filter_ref is not None:
        data["class_filter"]["source"] = class_filter_ref


def write_provenance_file(
    provenance: dict[str, Any],
    output_dir: str | Path,
    filename: str = "ftwd-config.resolved.yaml",
) -> Path:
    """Write a resolved provenance record (from :meth:`provenance_dict`) to disk."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    out_path.write_text(yaml.safe_dump(provenance, sort_keys=False, default_flow_style=False))
    return out_path


def read_provenance_file(
    output_dir: str | Path,
    filename: str = "ftwd-config.resolved.yaml",
) -> dict[str, Any] | None:
    """Read a provenance record written by an earlier run, or None if unavailable."""
    path = Path(output_dir) / filename
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text())
    except (yaml.YAMLError, OSError):
        return None
    return data if isinstance(data, dict) else None


# ---- internal helpers ---------------------------------------------------


def _reject_unknown(data: dict[str, Any], known: set[str], context: str) -> None:
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in {context}: {', '.join(sorted(unknown))}. "
            f"Allowed keys: {', '.join(sorted(known))}."
        )


def _validate_workers(value: Any, key: str) -> None:
    """Reject anything that is not a worker count (booleans included).

    The bounds match the ``--workers`` options on ``select-images`` and
    ``download-images``, so a count is accepted or rejected the same way whether
    it comes from a config file or the command line.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_WORKERS:
        raise ConfigError(f"{key} must be an integer between 1 and {MAX_WORKERS} (got {value!r}).")


def _opt_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _as_str_list(value: Any, key: str, source: Path) -> list[str]:
    """Coerce a YAML list into a list of unique strings (order preserved)."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ClassFilterError(f"Class filter {source.name}: '{key}' must be a list.")
    seen: dict[str, None] = {}
    for item in value:
        if isinstance(item, bool) or not isinstance(item, str | int | float):
            raise ClassFilterError(
                f"Class filter {source.name}: '{key}' entries must be strings or "
                f"numbers, got {item!r}."
            )
        seen.setdefault(str(item), None)
    return list(seen)


_STAGE_TYPES: dict[str, type] = {
    "chips": ChipsConfig,
    "scale": ScaleConfig,
    "splits": SplitsConfig,
    "masks": MasksConfig,
    "select_images": SelectImagesConfig,
    "download_images": DownloadImagesConfig,
    "stac": StacConfig,
    "fetch": FetchConfig,
    "docs": DocsConfig,
}


def _build_stages(stages_data: dict[str, Any]) -> StagesConfig:
    _reject_unknown(stages_data, set(_STAGE_TYPES), context="stages")
    kwargs: dict[str, Any] = {}
    for name, stage_type in _STAGE_TYPES.items():
        section = stages_data.get(name)
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ConfigError(f"stages.{name} must be a mapping.")
        kwargs[name] = _build_stage(stage_type, section, name)
    return StagesConfig(**kwargs)


def _build_stage(stage_type: type, section: dict[str, Any], name: str) -> Any:
    known = {f.name for f in fields(stage_type)}
    _reject_unknown(section, known, context=f"stages.{name}")
    parsed = dict(section)
    if stage_type is MasksConfig and parsed.get("admin_extent") is not None:
        try:
            parsed["admin_extent"] = AdminExtentSpec.from_config_value(parsed["admin_extent"])
        except AdminExtentError as err:
            raise ConfigError(f"stages.masks.admin_extent: {err}") from err
    value = stage_type(**parsed)
    # Normalize split_percents (YAML lists) into a tuple.
    if isinstance(value, SplitsConfig) and value.split_percents is not None:
        value.split_percents = tuple(value.split_percents)  # type: ignore[assignment]
    return value
