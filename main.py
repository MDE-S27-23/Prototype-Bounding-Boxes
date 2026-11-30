"""Tobacco Vision v4: full-resolution leaf analysis, compact grid detection."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

import config
from excel_export import export_excel
from grid_detection import detect_grid, grid_from_dimensions, scale_grid_to_image
from leaf_analysis import analyze_cells
from wall_mesh import refine_mesh, scale_mesh
from rectification import rectify_full_and_preview, select_corners
from visualization import draw_grid_overlay, draw_leaf_overlay, show_result_windows
from review_tools import save_review_outputs


def parse_args():
    p=argparse.ArgumentParser(description='Measure tobacco seedlings in tray photos.')
    p.add_argument('image',help='Input JPG/PNG')
    p.add_argument('--output-dir',default='output')
    p.add_argument('--cell-pitch-in',type=float,default=None,
                   help='Measured physical tray-cell center pitch in inches')
    p.add_argument('--max-dimension',type=int,default=config.GRID_PREVIEW_MAX_DIMENSION,
                   help='Grid DETECTION preview max dimension; leaves are ALWAYS measured full-res')
    p.add_argument('--rotate',default='auto',help='Auto-rotation or explicit degrees')
    p.add_argument('--corners',nargs=8,type=float,metavar='PX',
                   help='Perspective x,y corners in original-image pixels: TL TR BR BL')
    p.add_argument('--select-corners',action='store_true',help='Select outer grid corners')
    p.add_argument('--rows',type=int,default=None,help='Rows for manual four-corner grid')
    p.add_argument('--cols',type=int,default=None,help='Columns for manual four-corner grid')
    p.add_argument('--fixed-threshold',action='store_true',
                   help='Use original fixed-green gate instead of adaptive leaf detection')
    p.add_argument('--show',action='store_true')
    return p.parse_args()


def run_image(image_path,output_dir,*,cell_pitch_in=None,max_dimension=2200,
              rotation='auto',corners=None,select_corners_ui=False,
              rows=None,cols=None,show=False,fixed_threshold=False):
    if cell_pitch_in is not None:
        if cell_pitch_in<=0:
            raise ValueError('--cell-pitch-in must be positive')
        config.CELL_PITCH_X_IN=config.CELL_PITCH_Y_IN=cell_pitch_in
    if fixed_threshold:
        config.ADAPTIVE_SEGMENTATION=False
    image_path=Path(image_path)
    image=cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f'Unable to load: {image_path}')
    if select_corners_ui:
        corners=select_corners(image)
    if (rows is None)!=(cols is None):
        raise ValueError('--rows and --cols must be provided together')
    if rows is not None and (corners is None or min(rows,cols)<2):
        raise ValueError('--rows/--cols require corners and values >=2')
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)

    print('[1/4] Correcting image and detecting tray grid on preview...',flush=True)
    full,small,angle,grid_scale,mode=rectify_full_and_preview(
        image,max_dimension,rotation,corners)
    if rows is not None:
        detected=grid_from_dimensions(small.shape,rows,cols)
    else:
        detected=detect_grid(small)
    if corners is None and abs(angle)>8 and min(detected.rows,detected.columns)<9:
        raise RuntimeError('This photo may contain multiple trays or strong perspective. '
                           'Use --select-corners for one tray, optionally --rows/--cols.')
    if corners is None and config.LOCAL_WALL_GRID_REFINEMENT:
        mesh=refine_mesh(small,detected.x_lines,detected.y_lines)
        if mesh is not None:
            detected.mesh=mesh
    grid=scale_grid_to_image(detected,small.shape,full.shape)
    grid.rotation_deg=angle
    grid.correction_mode=mode
    grid.image_scale=grid_scale
    print(f'      Wall geometry: {"local mesh" if grid.mesh is not None else "straight-line fallback"}')
    print(f'      {mode}: angle {angle:+.2f}; grid {grid.rows}x{grid.columns}; '
          f'grid preview {small.shape[1]}x{small.shape[0]}; '
          f'measurements {full.shape[1]}x{full.shape[0]}')

    print('[2/4] Measuring foliage on full-resolution rectified image...',flush=True)
    cells,leaf_mask,contours,wall_mask=analyze_cells(full,grid,return_wall_mask=True)
    print(f'      Seedling cells {sum(c.status=="SEEDLING" for c in cells)}/{len(cells)}; '
          f'estimated leaf regions {sum(len(c.leaves) for c in cells)}')

    print('[3/4] Saving native-resolution verification images...',flush=True)
    grid_overlay=draw_grid_overlay(full,grid,cells)
    leaf_overlay=draw_leaf_overlay(full,cells,contours)
    for filename,content in [('rectified_image.jpg',full),
                             ('grid_overlay.png',grid_overlay),
                             ('leaf_overlay.png',leaf_overlay),
                             ('leaf_mask.png',leaf_mask),
                             ('wall_exclusion_mask.png',wall_mask)]:
        if not cv2.imwrite(str(out/filename),content):
            raise OSError(f'Could not write {out/filename}')
    # Small JPGs are easier to check on laptops; full-resolution files remain.
    for filename,overlay in [('grid_overlay_preview.jpg',grid_overlay),
                             ('leaf_overlay_preview.jpg',leaf_overlay)]:
        h,w=overlay.shape[:2]
        k=min(1.,1600./max(h,w))
        preview=cv2.resize(overlay,(round(w*k),round(h*k)),
                           interpolation=cv2.INTER_AREA) if k<1 else overlay
        cv2.imwrite(str(out/filename),preview,[cv2.IMWRITE_JPEG_QUALITY,88])

    print('[4/4] Exporting tray, review queue, and per-leaf Excel data...',flush=True)
    export_excel(out/'tobacco_measurements.xlsx',image_path,grid,cells)
    contact_count=save_review_outputs(out,full,leaf_mask,cells)
    flags=Counter(c.quality_flag for c in cells)
    pitch_x=__import__('numpy').diff(grid.x_lines)
    pitch_y=__import__('numpy').diff(grid.y_lines)
    coverage=__import__('cv2').countNonZero(leaf_mask)/leaf_mask.size
    report={
        'source_image':str(image_path), 'version':'4.6',
        'grid':{'rows':grid.rows,'columns':grid.columns,
                'mode':'local_wall_mesh' if grid.mesh is not None else 'straight_line_fallback',
                'pitch_cv_x':float(__import__('numpy').std(pitch_x)/max(1,__import__('numpy').mean(pitch_x))),
                'pitch_cv_y':float(__import__('numpy').std(pitch_y)/max(1,__import__('numpy').mean(pitch_y))),
                'rotation_deg':float(angle)},
        'cells':{'total':len(cells),'seedlings':sum(c.status=='SEEDLING' for c in cells),
                 'review':sum(c.quality_flag.startswith('REVIEW') for c in cells),
                 'quality_flags':dict(flags),
                 'contact_sheet_cells':contact_count,
                 'review_reason_counts':dict(Counter(reason.strip() for c in cells
                      for reason in c.quality_reasons.split(';') if reason.strip()))},
        'segmentation':{'total_foliage_pixels':sum(c.foliage_pixels for c in cells),
                         'unassigned_pixels':sum(c.unassigned_pixels for c in cells),
                         'total_foliage_mm2':round(sum(c.total_leaf_area_mm2 for c in cells),4),
                         'image_mask_coverage':round(coverage,6),
                         'leaf_regions_estimated':sum(len(c.leaves) for c in cells)},
        'cautions':['Area is projected and needs physical calibration',
                   'Review masks and edge cells; accuracy not ground-truth validated',
                   'Estimated leaf regions are not confirmed leaf instances',
                   'Review score is heuristic; inspect cell crops before interpreting as scientific measurements',
                   'Lot-stake occupied cells are not measured and appear yellow',
                   'v4.6 deliberately classifies unsupported or weak-green cells as empty/yellow']}
    (out/'quality_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'      Review queue: {sum(c.quality_flag.startswith("REVIEW") for c in cells)} cells; contact sheet: {contact_count}',flush=True)
    print(f'Finished: {out.resolve()}',flush=True)
    if show or config.SHOW_WINDOWS:
        show_result_windows(grid_overlay,leaf_mask,leaf_overlay)
    return grid,cells


def main():
    a=parse_args()
    corners=[(a.corners[i],a.corners[i+1]) for i in range(0,8,2)] if a.corners else None
    run_image(a.image,a.output_dir,cell_pitch_in=a.cell_pitch_in,
              max_dimension=a.max_dimension,rotation=a.rotate,corners=corners,
              select_corners_ui=a.select_corners,rows=a.rows,cols=a.cols,
              show=a.show,fixed_threshold=a.fixed_threshold)


if __name__=='__main__':
    main()
