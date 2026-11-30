"""Tobacco Vision v4 settings. Physical spacing MUST be measured."""

CELL_PITCH_X_IN = 1.0
CELL_PITCH_Y_IN = 1.0
MM_PER_INCH = 25.4

MIN_CELL_PITCH_PX = None
MAX_CELL_PITCH_PX = None
AUTO_MIN_PITCH_FRACTION = 0.02
AUTO_MAX_PITCH_FRACTION = 0.20
PHASE_IGNORE_EDGE_FRACTION = 0.03
GRID_LINE_SEARCH_FRACTION = 0.08
GRID_EDGE_SCORE_FRACTION = 0.55
MIN_GRID_LINES = 3

CENTER_GRID_LINES_ON_MARGINS = True
MARGIN_SEARCH_FRACTION = 0.22
MARGIN_RIDGE_THRESHOLD = 0.53
MARGIN_MIN_CONTRAST = 7.0
MARGIN_MAX_WIDTH_FRACTION = 0.35

# Native resolution is always used for mask/measurement. Only grid is resized.
GRID_PREVIEW_MAX_DIMENSION = 2200

# Adaptive chromatic-green segmentation uses cell-by-cell Otsu threshold on
# normalized Excess Green, clamped to limits to avoid extreme empty-cell gates.
ADAPTIVE_SEGMENTATION = True
ADAPTIVE_EXG_MIN = 0.055
ADAPTIVE_EXG_MAX = 0.11
GREEN_H_MIN = 25
GREEN_H_MAX = 100
GREEN_S_MIN = 40
GREEN_V_MIN = 43
EXCESS_GREEN_MIN = 5.0
NORMALIZED_EXCESS_GREEN_MIN = 0.075  # fixed-threshold fallback
MIN_GREEN_TO_RED_RATIO = 1.075
LAB_GREEN_A_MAX = 125  # OpenCV LAB a; <128 greener than neutral

# Mask actual gray/black/white divider pixels NEAR a detected grid line.
# A green pixel is never erased solely because it is at a cell boundary.
WALL_EXCLUSION_ENABLED = True
WALL_SEARCH_FRACTION = 0.16
WALL_LOW_SAT_MAX = 54
WALL_EXG_MAX = 0.035

# No rectangular inset. Areas are expressed as a fraction of a whole cell.
MIN_LEAF_AREA_FRACTION = 0.00035
MIN_PLANT_AREA_FRACTION = 0.0020
MAX_LEAF_AREA_FRACTION = 0.70
LEAF_OPEN_KERNEL = 0    # preserve leaf tips; connected-component cleanup below
LEAF_CLOSE_KERNEL = 3

SPLIT_TOUCHING_LEAVES = True
WATERSHED_PEAK_FRACTION = 0.43
MIN_SPLIT_REGION_AREA_FRACTION = 0.0010
BOUNDARY_REVIEW_MARGIN_PX = 2

# Approximate individual leaf shape metrics, not species-specific landmarks.
MEASURE_CENTERLINE = True
SHAPE_MAX_SAMPLES = 28
MIN_SHAPE_SKELETON_PX = 4

SHOW_WINDOWS = False
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 850
DRAW_CELL_LABELS = False

# v4.1: recover partial outer cells only where neighboring divider structure
# and tray-cell appearance support another cell. Set expected dimensions when
# known; None keeps trays of variable dimensions.
RECOVER_PARTIAL_EDGE_CELLS = True
EDGE_MIN_VISIBLE_FRACTION = 0.16
EDGE_DIVIDER_SUPPORT_RATIO = 0.27
EDGE_MIN_VALID_COLUMNS_FRACTION = 0.55
MAX_EDGE_CELL_EXTENSION = 2
EXPECTED_GRID_ROWS = None
EXPECTED_GRID_COLUMNS = None

# v4.1: conservative green seeds + locally connected lower-threshold pixels;
# preserve small leaf tips while rejecting isolated soil sparkle.
LEAF_GROWTH_RADIUS_FRACTION = 0.07
LEAF_CANDIDATE_MIN_SEED_FRACTION = 0.035
SEED_NEXG_EXTRA = 0.020
SEED_SAT_MIN = 62
LABEL_BRIGHT_MIN = 132
LABEL_SAT_MAX = 75
LABEL_MIN_AREA_FRACTION = 0.055
# Actual plastic-wall candidate area is narrow; green pixels are protected.
WALL_MAX_BAND_FRACTION = 0.09

# v4.2: fit individual plastic-wall centerlines across the tray, not just
# one global x/y coordinate for each line (important near the corners).
LOCAL_WALL_GRID_REFINEMENT = True

# v4.3 improvements: wall masking and conservative instance splitting.
WALL_STRICT_BAND_FRACTION = 0.035
CONSERVATIVE_SPLIT_PEAK_FRACTION = 0.58
MIN_SPLIT_FRACTION_OF_COMPONENT = 0.13
REVIEW_MAX_ESTIMATED_LEAVES = 7

# Neutral white stake thresholds (old saturation<75 erased pale leaves).
LABEL_NEUTRAL_BRIGHT_MIN = 155
LABEL_NEUTRAL_SAT_MAX = 38

# v4.4: background-sparkle suppression, conservative fragment grouping,
# and configurable warnings. These heuristics do not replace labeled masks.
DETACHED_MIN_EXTENT = 0.30
DETACHED_MIN_GREEN_FRACTION = 0.22
DETACHED_MAX_LAB_A_DELTA = 14
COMPONENT_MIN_STRONG_CORE_FRACTION = 0.030
COMPONENT_MIN_EXTENT = 0.22
SPLIT_PEAK_SEPARATION_FRACTION = 0.15
MERGE_MINOR_MAX_RELATIVE_SIZE = 0.16
MERGE_MINOR_MAX_DISTANCE = 0.29
REVIEW_LEAF_REGIONS_THRESHOLD = 5
REVIEW_FRAGMENTS_THRESHOLD = 4
REVIEW_LOW_FOLIAGE_AREA_MM2 = 8.0
REVIEW_SMALL_MULTI_AREA_MM2 = 15.0
REVIEW_LARGE_FOLIAGE_FRACTION = 0.20
REVIEW_MIN_SOLIDITY = 0.38
REVIEW_REJECTED_PIXELS_FRACTION = 0.0015
REVIEW_CONTACT_SHEET_MAX_CELLS = 48

# Review-cell presentation: translucent red interior on grid overlay.
REVIEW_RED_CELL_ALPHA = 0.28

# v4.5: reject dark green-looking soil and explicitly handle lot stakes.
FOLIAGE_CORE_VALUE_FLOOR = 48
FOLIAGE_GROW_VALUE_FLOOR = 44
FOLIAGE_STRONG_VALUE_FLOOR = 55
COMPONENT_LEAF_MEAN_V_MIN = 63.0
COMPONENT_LEAF_BRIGHT_QUARTILE = 88.0
COMPONENT_EXCEPTIONAL_EXG = 0.18
COMPONENT_LEAF_LAB_A_MAX = 122.0
COMPONENT_LEAF_NEXG_MIN = 0.078
STAKE_WHITE_VALUE_MIN = 155
STAKE_WHITE_SAT_MAX = 43
STAKE_MIN_WHITE_FRACTION = 0.14
STAKE_MIN_CONNECTED_FRACTION = 0.12
STAKE_MIN_EXTENT = 0.40
CELL_DISPLAY_ALPHA = 0.22


# v4.6 -- conservative soil-safe leaf region growing and occupancy rules.
# Requirements: foliage-like chroma, sufficient brightness, a nearby smooth
# strong-green core, and spatially coherent leaf shapes; uncertain pixels are
# not counted as foliage. These are adjustable for new tray/lighting conditions.
SOIL_SAFE_SEGMENTATION = True
SOIL_SAFE_CORE_MIN_AREA_FRACTION = 0.00035
SOIL_SAFE_CORE_MAX_LOCAL_STD = 12.0
SOIL_SAFE_MIN_GREEN_CORE_FRACTION = 0.00065
SOIL_SAFE_GROW_DISTANCE_FRACTION = 0.14
SOIL_SAFE_MIN_VALUE = 64
SOIL_SAFE_MIN_NEXG = 0.080
SOIL_SAFE_MAX_LAB_A = 126
SOIL_SAFE_MIN_GREEN_RATIO = 1.045
SOIL_SAFE_MAX_COLOR_DELTA_A = 15
SOIL_SAFE_NEARBY_GREEN_FRACTION = 0.23
SOIL_SAFE_MIN_PLANT_FRACTION = 0.0035
SOIL_SAFE_MIN_SOLIDITY = 0.38
SOIL_SAFE_MAX_REGION_AREA_FRACTION = 0.22
SOIL_SAFE_REJECTED_REVIEW_AREA_FRACTION = 0.018
