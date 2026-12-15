"""Central configuration for the MELIS data acquisition and preprocessing pipeline."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
PLOTS_DIR = PROJECT_ROOT / "plots"

# NASA CMR collection identifiers (LP DAAC)
CMR_COLLECTIONS = {
    "L1B_RAD": {"short_name": "EMITL1BRAD", "version": "001"},
    "L2A_RFL": {"short_name": "EMITL2ARFL", "version": "001"},  # includes L2A_MASK
    "L2B_CH4ENH": {"short_name": "EMITL2BCH4ENH", "version": "002"},
    "L2B_CH4PLM": {"short_name": "EMITL2BCH4PLM", "version": "002"},
}

# Geographic Region of Interest: US Southwest
# (West, South, East, North) covering CA Central Valley, AZ, UT, NM, West TX (Permian Basin), Four Corners
US_SOUTHWEST_BBOX = (-122.0, 29.0, -101.0, 41.0)

# Spectral band selection (nanometers)
# Primary CH4 absorption window in SWIR (~2100 - 2480 nm, ~50 contiguous bands)
SWIR_CH4_MIN_NM = 2100.0
SWIR_CH4_MAX_NM = 2480.0

# Optional VIS/NIR context bands (nearest EMIT bands to R, G, B, NIR) for spatial morphology & diagnostics
CONTEXT_TARGET_NM = [470.0, 560.0, 660.0, 865.0]

# Patch extraction parameters (60 m EMIT GSD -> 64x64 px ~= 3.84 km x 3.84 km)
PATCH_SIZE = 64
MIN_VALID_PIXEL_FRACTION = 0.85
MIN_PLUME_PIXELS = 4  # Minimum positive plume pixels for a valid positive patch
PLUME_EXCLUSION_BUFFER_PX = 8  # ~480 m safety buffer around plumes when sampling negatives

# OSM Linear Infrastructure query tags (Overpass API)
OSM_INFRA_HIGHWAY_TYPES = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "track",
    "service",
)
OSM_INFRA_OTHER_TAGS = (
    ('aeroway', 'runway'),
    ('aeroway', 'taxiway'),
    ('railway', 'rail'),
)

# Train / Val / Test split ratios (applied strictly at spatial-cluster / scene level)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPATIAL_BLOCK_DEG = 0.5  # ~50 km geographic clustering blocks to prevent spatial leakage
RANDOM_SEED = 42
