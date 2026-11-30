"""Export tray-aligned and detailed leaf measurements to an Excel workbook."""

from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import config
from models import GridInfo


def export_excel(output_path, source_image, grid: GridInfo, cell_results):
    output_path = Path(output_path)
    workbook = Workbook()

    # ------------------------------------------------------------------
    # Sheet 1: one Excel cell == one physical tray cell.
    # No header row/column is inserted because that would break the mapping.
    # ------------------------------------------------------------------
    tray_sheet = workbook.active
    tray_sheet.title = "Tray Map"

    for cell in cell_results:
        sheet_cell = tray_sheet.cell(row=cell.row, column=cell.column)

        if cell.status == "NO_SEEDLING":
            value = "NO SEEDLING"
            fill = PatternFill("solid", fgColor="FFE699")
        elif cell.status == "SEEDLING":
            value = (
                f"Leaves: {len(cell.leaves)}\n"
                f"Area: {cell.total_leaf_area_mm2:.2f} mm^2"
            )
            fill = PatternFill("solid", fgColor="C6E0B4")
        else:
            value = cell.status
            fill = PatternFill("solid", fgColor="F4B084")

        needs_review = cell.quality_flag.startswith("REVIEW")
        if needs_review:
            value += "\nREVIEW"
            fill = PatternFill("solid", fgColor="F8696B")
        # The stake covers the cell; its correct status is empty/yellow.
        if cell.quality_flag == 'STAKE_OCCUPIED':
            value = 'NO SEEDLING\nLOT STAKE'
            fill = PatternFill("solid", fgColor="FFE699")

        sheet_cell.value = value
        sheet_cell.fill = fill
        sheet_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet_cell.font = Font(size=9, bold=needs_review,
                               color="FFFFFF" if needs_review else "000000")

    for col in range(1, grid.columns + 1):
        tray_sheet.column_dimensions[get_column_letter(col)].width = 18
    for row in range(1, grid.rows + 1):
        tray_sheet.row_dimensions[row].height = 42

    tray_sheet.freeze_panes = None

    # ------------------------------------------------------------------
    # Sheet 2: detailed leaf-by-leaf measurements.
    # ------------------------------------------------------------------
    detail = workbook.create_sheet("Leaf Measurements")
    headers = [
        "Tray Row",
        "Tray Column",
        "Excel Cell",
        "Cell Status",
        "Cell Quality",
        "Leaf #",
        "Leaf Centerline Length (mm)",
        "Leaf Max Perpendicular Width (mm)",
        "Leaf Area (mm^2)",
        "Leaf Area (px^2)",
        "Mean Leaf Color (HEX)",
        "Leaf Quality",
        "Center X (px)",
        "Center Y (px)",
        "Bounding-Box Length (mm)",
        "Bounding-Box Width (mm)",
        "Shape Measurement Method",
    ]
    detail.append(headers)

    for header_cell in detail[1]:
        header_cell.font = Font(bold=True)
        header_cell.alignment = Alignment(horizontal="center", vertical="center")

    for cell in cell_results:
        if not cell.leaves:
            detail.append([
                cell.row,
                cell.column,
                cell.excel_cell,
                cell.status,
                cell.quality_flag,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ])
            continue

        for leaf in cell.leaves:
            detail.append([
                cell.row,
                cell.column,
                cell.excel_cell,
                cell.status,
                cell.quality_flag,
                leaf.leaf_number,
                round(leaf.length_mm, 4),
                round(leaf.width_mm, 4),
                round(leaf.area_mm2, 4),
                round(leaf.area_px, 2),
                leaf.mean_hex,
                leaf.quality_flag,
                round(leaf.center_x_px, 2),
                round(leaf.center_y_px, 2),
                round(leaf.box_length_mm, 4),
                round(leaf.box_width_mm, 4),
                leaf.shape_method,
            ])

    for line in detail.iter_rows(min_row=2):
        if str(line[4].value or "").startswith("REVIEW"):
            line[4].fill = PatternFill("solid", fgColor="F8696B")
            line[4].font = Font(color="FFFFFF", bold=True)

    widths = [11, 13, 12, 14, 14, 8, 24, 28, 18, 18, 22, 24, 14, 14, 23, 23, 28]
    for index, width in enumerate(widths, start=1):
        detail.column_dimensions[get_column_letter(index)].width = width
    detail.freeze_panes = "A2"
    detail.auto_filter.ref = detail.dimensions

    # ------------------------------------------------------------------
    # One record per physical cell, convenient for statistics / comparisons.
    # ------------------------------------------------------------------
    summary = workbook.create_sheet('Cell Summary')
    summary.append(['Tray Row','Tray Column','Excel Cell','Cell Status',
                    'Foliage Area (mm^2)','Estimated Leaf Regions',
                    'Mean Foliage Color (HEX)','Quality',
                    'Accepted Foliage Pixels','Assigned Leaf Pixels',
                    'Unassigned Pixels','Mask Fragments','Review Reasons','Review Priority'])
    for header_cell in summary[1]:
        header_cell.font = Font(bold=True)
    for cell in cell_results:
        hex_color = cell.mean_hex or None
        summary.append([cell.row,cell.column,cell.excel_cell,cell.status,
                        round(cell.total_leaf_area_mm2,4),len(cell.leaves),
                        hex_color,cell.quality_flag,cell.foliage_pixels,
                        cell.foliage_pixels-cell.unassigned_pixels,
                        cell.unassigned_pixels,cell.mask_fragment_count,
                        cell.quality_reasons,cell.review_priority])
    for excel_row in summary.iter_rows(min_row=2):
        quality_cell = excel_row[7]  # Column H: Quality
        if str(quality_cell.value or "").startswith("REVIEW"):
            quality_cell.fill = PatternFill("solid", fgColor="F8696B")
            quality_cell.font = Font(color="FFFFFF", bold=True)
    for col in summary.columns:
        summary.column_dimensions[col[0].column_letter].width = max(13, min(29, len(str(col[0].value))+2))
    summary.column_dimensions["M"].width=55
    summary.freeze_panes = 'A2'
    summary.auto_filter.ref = summary.dimensions

    review=workbook.create_sheet('Review Queue')
    review.append(['Priority','Excel Cell','Reason(s)','Foliage Area mm^2',
                   'Estimated Regions','Mask Fragments','Current Status'])
    for c in sorted((c for c in cell_results if c.quality_flag.startswith('REVIEW')),
                    key=lambda x:(-x.review_priority,x.row,x.column)):
        review.append([c.review_priority,c.excel_cell,c.quality_reasons,
                       round(c.total_leaf_area_mm2,3),len(c.leaves),
                       c.mask_fragment_count,c.status])
    for col,width in zip('ABCDEFG',[12,15,65,23,22,20,24]):
        review.column_dimensions[col].width=width
    review.freeze_panes='A2'
    review.auto_filter.ref=review.dimensions
    for c in review[1]: c.font=Font(bold=True)
    for excel_row in review.iter_rows(min_row=2):
        excel_row[1].fill = PatternFill("solid", fgColor="F8696B")
        excel_row[1].font = Font(color="FFFFFF", bold=True)

    # ------------------------------------------------------------------
    # Sheet 3: calibration and run metadata.
    # ------------------------------------------------------------------
    metadata = workbook.create_sheet("Metadata")
    rows = [
        ("Source image", str(source_image)),
        ("Processed at", datetime.now().isoformat(timespec="seconds")),
        ("Detected rows", grid.rows),
        ("Detected columns", grid.columns),
        ("Detected horizontal pitch (px)", round(grid.pitch_x_px, 4)),
        ("Detected vertical pitch (px)", round(grid.pitch_y_px, 4)),
        ("Assumed physical X pitch (in)", config.CELL_PITCH_X_IN),
        ("Assumed physical Y pitch (in)", config.CELL_PITCH_Y_IN),
        ("X scale (mm/px)", round(grid.mm_per_px_x, 6)),
        ("Y scale (mm/px)", round(grid.mm_per_px_y, 6)),
        ("Green hue range", f"{config.GREEN_H_MIN}..{config.GREEN_H_MAX}"),
        ("Green saturation minimum", config.GREEN_S_MIN),
        ("Green value minimum", config.GREEN_V_MIN),
        ("Excess-green minimum", config.EXCESS_GREEN_MIN),
        ("Rectangular cell inset", "NONE: full cell region analyzed"),
        ("Wall-only exclusion enabled", config.WALL_EXCLUSION_ENABLED),
        ("Wall search fraction", config.WALL_SEARCH_FRACTION),
        ("Adaptive green detection", config.ADAPTIVE_SEGMENTATION),
        ("Adaptive NExG limits", f"{config.ADAPTIVE_EXG_MIN} .. {config.ADAPTIVE_EXG_MAX}"),
        ("Length measurement", "Approximate skeleton geodesic (box fallback)"),
        ("Width measurement", "Approximate max perpendicular skeleton cross-section"),
        ("Image orientation correction", grid.correction_mode),
        ("Automatic/manual rotation (degrees)", round(grid.rotation_deg,3)),
        ("Scale full rectified -> grid preview", round(grid.image_scale,5)),
        ("Coordinate reference", "Measurements refer to FULL-res rectified image"),
        ("Area calculation", "Accepted foliage-pixel count x mm-per-pixel X x Y"),
        ("Leaf count caution", "Leaves touching may be merged or split approximately"),
        ("v4.6 segmentation", "Texture-filtered bright-green cores; bounded, calibrated leaf-color growth"),
        ("v4.6 conservative empty rule", "No stable green core or too little supported leaf area -> empty/yellow"),
        ("v4.4 method", "Core-supported segmentation, green-fragment filtering, explicit review reasons"),
        ("Display colors", "SEEDLING green; NO_SEEDLING yellow; REVIEW red; stake cells yellow"),
        ("Per-cell area reconciliation", "Assigned area is EXACTLY equal to accepted foliage area in pixels"),
        ("Labelling status", "No human ground-truth masks; automated areas are estimates"),
        ("Shape warning", "Skeleton and perpendicular widths are ESTIMATES, not verified anatomical leaf length/width"),
        ("Scale caution", "Confirm real cell pitch before using mm measurements"),
    ]

    for key, value in rows:
        metadata.append([key, value])
    metadata.column_dimensions["A"].width = 34
    metadata.column_dimensions["B"].width = 50
    for cell in metadata["A"]:
        cell.font = Font(bold=True)

    qa=workbook.create_sheet("Quality Summary")
    qa.append(["Quality metric", "Value"])
    qa.append(["Rows", grid.rows]); qa.append(["Columns",grid.columns])
    qa.append(["Cells total",len(cell_results)])
    qa.append(["Seedling cells",sum(c.status=="SEEDLING" for c in cell_results)])
    qa.append(["No seedling cells",sum(c.status=="NO_SEEDLING" for c in cell_results)])
    qa.append(["Review cells",sum(c.quality_flag.startswith("REVIEW") for c in cell_results)])
    qa.append(["Mean estimated regions per positive cell",round(sum(len(c.leaves) for c in cell_results)/max(1,sum(c.status=="SEEDLING" for c in cell_results)),3)])
    qa.append(["Accepted mask pixels",sum(c.foliage_pixels for c in cell_results)])
    qa.append(["Assigned leaf pixels",sum(c.foliage_pixels-c.unassigned_pixels for c in cell_results)])
    qa.append(["UNASSIGNED pixels (must be zero)",sum(c.unassigned_pixels for c in cell_results)])
    qa.append(["Estimated leaf regions",sum(len(c.leaves) for c in cell_results)])
    qa.append(["Total foliage area mm^2",round(sum(c.total_leaf_area_mm2 for c in cell_results),4)])
    qa.append(["Measurement warning","Area is projected area; confirm 1-inch pitch and imaging geometry"])
    qa.column_dimensions['A'].width=39
    qa.column_dimensions['B'].width=85
    for cell in qa[1]: cell.font=Font(bold=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return output_path
