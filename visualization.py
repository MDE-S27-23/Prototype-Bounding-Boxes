"""Create overlays for checking the automatically detected grid and leaves."""

import cv2
import numpy as np

import config
from models import GridInfo


def _review_cell_polygon(grid: GridInfo, row: int, column: int):
    """Return the cell boundary, using the local curved-wall mesh when present."""
    if not (1 <= row <= grid.rows and 1 <= column <= grid.columns):
        return None
    r, c = row - 1, column - 1
    if grid.mesh is not None:
        corners = [grid.mesh[r, c], grid.mesh[r, c + 1],
                   grid.mesh[r + 1, c + 1], grid.mesh[r + 1, c]]
    else:
        x0, x1 = grid.x_lines[c], grid.x_lines[c + 1]
        y0, y1 = grid.y_lines[r], grid.y_lines[r + 1]
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return np.rint(corners).astype(np.int32).reshape((-1, 1, 2))


def draw_grid_overlay(image, grid: GridInfo, cell_results=None):
    """Draw the tray grid, highlighting review-required cells in translucent red.

    By default (without cell_results), this preserves the original plain grid.
    Red review cells use the exact same locally fitted polygons as measurements.
    """
    overlay = image.copy()
    # Cell colors are mutually exclusive. A REVIEW flag takes priority over
    # ordinary empty/seedling status; STAKE_OCCUPIED is always yellow and not
    # a review flag (the occluded cell is intentionally left unmeasured).
    colors = {'SEEDLING': (45, 185, 50), 'NO_SEEDLING': (0, 220, 255)}
    tint = overlay.copy()
    outlined = []
    for cell in cell_results or []:
        polygon = _review_cell_polygon(grid, cell.row, cell.column)
        if polygon is None:
            continue
        if str(cell.quality_flag).startswith('REVIEW') or cell.status not in ('SEEDLING', 'NO_SEEDLING'):
            color = (0, 0, 255)
        elif cell.status == 'NO_SEEDLING':
            color = colors['NO_SEEDLING']
        else:
            color = colors['SEEDLING']
        cv2.fillPoly(tint, [polygon], color)
        if color == (0, 0, 255):
            outlined.append(polygon)
    if cell_results:
        overlay = cv2.addWeighted(tint, config.CELL_DISPLAY_ALPHA,
                                  overlay, 1 - config.CELL_DISPLAY_ALPHA, 0)

    if grid.mesh is not None:
        mesh = grid.mesh
        for i in range(grid.columns + 1):
            pts = np.rint(mesh[:, i, :]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [pts], False, (0, 0, 255), 2, cv2.LINE_AA)
        for j in range(grid.rows + 1):
            pts = np.rint(mesh[j, :, :]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [pts], False, (255, 0, 0), 2, cv2.LINE_AA)
    else:
        for x in grid.x_lines:
            cv2.line(overlay, (int(x), int(grid.y_lines[0])),
                     (int(x), int(grid.y_lines[-1])), (0, 0, 255), 2)
        for y in grid.y_lines:
            cv2.line(overlay, (int(grid.x_lines[0]), int(y)),
                     (int(grid.x_lines[-1]), int(y)), (255, 0, 0), 2)

    for row in range(grid.rows):
        for column in range(grid.columns):
            if grid.mesh is not None:
                corners = np.asarray([grid.mesh[row, column], grid.mesh[row, column+1],
                    grid.mesh[row+1, column+1], grid.mesh[row+1, column]], dtype=float)
                cx, cy = np.rint(np.mean(corners, axis=0)).astype(int)
                lx, ly = np.rint(corners[0]).astype(int)
            else:
                cx = int(round((grid.x_lines[column] + grid.x_lines[column + 1]) / 2))
                cy = int(round((grid.y_lines[row] + grid.y_lines[row + 1]) / 2))
                lx, ly = grid.x_lines[column], grid.y_lines[row]
            cv2.circle(overlay, (int(cx), int(cy)), 3, (0, 255, 255), -1)
            if config.DRAW_CELL_LABELS:
                cv2.putText(overlay, f"R{row+1}C{column+1}",
                    (int(lx)+4, int(ly)+14), cv2.FONT_HERSHEY_SIMPLEX,
                    .35, (255, 255, 255), 1, cv2.LINE_AA)

    # Re-outline only review cells, distinctly thicker than ordinary red grid lines.
    border_width = max(4, int(round(min(grid.pitch_x_px, grid.pitch_y_px) * 0.02)))
    for polygon in outlined:
        cv2.polylines(overlay, [polygon], True, (0, 0, 255), border_width,
                      cv2.LINE_AA)
    return overlay


def draw_leaf_overlay(image, cell_results, contour_records):
    overlay = image.copy()

    # Cell status marker in the top-left of each cell.
    for cell in cell_results:
        x0, y0, x1, y1 = cell.bounds
        if str(cell.quality_flag).startswith("REVIEW") or cell.status not in ("SEEDLING", "NO_SEEDLING"):
            marker_color = (0, 0, 255)
        elif cell.status == "NO_SEEDLING":
            marker_color = (0, 220, 255)
        else:
            marker_color = (0, 200, 0)

        cv2.rectangle(overlay, (x0 + 2, y0 + 2), (x0 + 8, y0 + 8), marker_color, -1)

    for row, column, leaf_number, contour, leaf in contour_records:
        cv2.drawContours(overlay, [contour], -1, (255, 0, 255), 2)
        label = f"{leaf_number}"
        cv2.putText(
            overlay,
            label,
            (int(round(leaf.center_x_px)), int(round(leaf.center_y_px))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return overlay


def show_result_windows(grid_overlay, leaf_mask, leaf_overlay):
    cv2.namedWindow("Detected Tray Grid", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Leaf Mask", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Leaf Measurements", cv2.WINDOW_NORMAL)

    cv2.resizeWindow("Detected Tray Grid", config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
    cv2.resizeWindow("Leaf Mask", config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
    cv2.resizeWindow("Leaf Measurements", config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

    cv2.imshow("Detected Tray Grid", grid_overlay)
    cv2.imshow("Leaf Mask", leaf_mask)
    cv2.imshow("Leaf Measurements", leaf_overlay)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
