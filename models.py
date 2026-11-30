from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class GridInfo:
    x_lines: List[int]
    y_lines: List[int]
    pitch_x_px: float
    pitch_y_px: float
    mm_per_px_x: float
    mm_per_px_y: float
    rotation_deg: float = 0.0
    correction_mode: str = 'none'
    image_scale: float = 1.0  # scale from native-resolution rectified -> grid preview
    mesh: Optional[np.ndarray] = None  # (rows+1, columns+1, 2) locally fitted wall intersections

    @property
    def columns(self) -> int:
        return max(0, len(self.x_lines) - 1)

    @property
    def rows(self) -> int:
        return max(0, len(self.y_lines) - 1)


@dataclass
class LeafMeasurement:
    leaf_number: int
    length_mm: float          # skeleton/main-path estimate; see method
    width_mm: float           # approximate maximum cross section
    area_mm2: float
    area_px: float
    center_x_px: float
    center_y_px: float
    mean_bgr: tuple
    mean_hex: str
    quality_flag: str = 'OK'
    box_length_mm: float = 0.0
    box_width_mm: float = 0.0
    shape_method: str = 'BOX_FALLBACK'


@dataclass
class CellResult:
    row: int
    column: int
    excel_cell: str
    bounds: tuple
    status: str
    leaves: List[LeafMeasurement] = field(default_factory=list)
    total_leaf_area_mm2: float = 0.0
    quality_flag: str = 'OK'
    mean_hex: str = ''
    foliage_pixels: int = 0
    unassigned_pixels: int = 0
    mask_fragment_count: int = 0
    quality_reasons: str = ""
    review_priority: int = 0
