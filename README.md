# Tobacco Vision v4.4

**New:** conservative leaf-fragment grouping, stronger background component checks and a review contact sheet / review queue. See `CHANGES_V4_4.md`.

# Tobacco Vision v4.2

**New:** per-wall local alignment, particularly near tray corners. See `CHANGES_V4_2.md` for details.

# Tobacco Vision v4.1 — edge-cell recovery, better leaf masks, and full-resolution measurements

**v4.1 improvements (built on v4 full-resolution processing):**

- **Recover edge cells:** The grid now looks for regular divider structure and dark cell interiors beyond its first/last detected lines; includes partially visible edge cells instead of stopping at the last strong divider. Blank edge cells do not need foliage to be recognized. Fully out-of-frame portions are never invented as measured pixels.
- **Ignore background during grid fitting:** When the image includes broad bright rails bordering the tray, the detector estimates cell spacing only between the rails. This reduces extra columns caused by textured tables and mounting surfaces. Without visible rails it falls back to full-frame grid analysis.
- **Leaf tips:** A conservative green mask is expanded only into connected, slightly less saturated green regions, with a strong-green requirement for accepted components. This recovers some smaller tips without accepting all greenish soil pixels.
- **Labels and soil:** Long bright, low-saturation stake labels are blocked separately. Isolated greenish background fragments without strong leaf-colored pixels are rejected.
- **Wall masking:** Only a narrower, low-chroma region near each divider is blocked; recognizable green pixels remain eligible right to the cell boundary. `wall_exclusion_mask.png` now visualizes both blocked divider and recognized label pixels.
- **Expanded rotation canvas:** Automatic rotation pads outward with **black** pixels instead of cropping the original image to the old dimensions. The output is generally larger than the original photograph, and existing image content is retained. Manual four-corner rectification is still a deliberate crop to the chosen tray rectangle.
- **Flag cropped edge cells:** The Excel `Cell Summary` quality field shows `REVIEW_PARTIAL_CELL` when a predicted outer cell extends beyond the available photograph. This indicates an incomplete measurement; missing image pixels cannot be recovered.

**Features retained from v4:**

1. **Full-resolution leaf analysis.** Grid detection uses a downscaled, rectified preview (`--max-dimension`, default 2200). The detected grid is mapped to the corrected **full-resolution** image, and all segmentation, pixel counts, and leaf length/width measurements use those native-resolution pixels. Rotation is applied *once* at full resolution. No internal measurement downscaling occurs. This uses more CPU/RAM and disk space than v3.1.
2. **No rectangular cell inset.** Removed the 9% per-side `CELL_INSET_FRACTION` crop. Each cell is analyzed right up to the centered grid line. `wall_exclusion_mask.png` shows low-saturation/non-green divider-like pixels near those lines; green candidate leaf pixels are allowed at cell boundaries. Edge-touching leaves are flagged for review.
3. **Adaptive color segmentation.** Each cell computes an Otsu threshold on normalized excess-green (NExG); it is **clamped** to conservative minimum and maximum values. HSV, LAB and green/red gates reject most soil/plastic. Small-area connected components reject residual noise. Turn off adaptive thresholding with `--fixed-threshold` for A/B comparisons.
4. **Individual leaf shape estimates.** Uses medial-axis skeletonization (scikit-image) with a longest centerline path and perpendicular boundary sampling. Length and width estimates now come from leaf shape; bounding-box estimates are **also exported**. `BOX_FALLBACK`, `ESTIMATED_SPLIT`, `REVIEW_SHAPE` and `REVIEW_BOUNDARY` indicate uncertainty, especially for touching leaves. Individual biological leaves **cannot** always be separated by conventional image processing.

## Project folder layout

Keep the tray photos inside the project itself:

```text
 tobacco_vision_v4/
     run_example.bat
     batch_run.py
     main.py
    grid_detection.py
    leaf_analysis.py
     Tray Imaging Project/
         IMG_8418.JPG
         IMG_8399.JPG
         ...
     batch_results/             (created when processing)
```

The included `Tray Imaging Project` folder is a placeholder. Add your actual JPG, JPEG, or PNG photographs there (directly in that folder, not in nested folders). No absolute `C:\Users\...` path is required. The `.bat` file and `batch_run.py` both use the project-local image folder by default.

## Install (Windows PowerShell)

Open the extracted `tobacco_vision_v4` folder and run:

```powershell
python -m pip install -r requirements.txt
```

Requires Python, OpenCV, NumPy, openpyxl, and **scikit-image**. No GPU or AI model required. The new shape measurements are traditional image processing rather than a trained U-Net.

## Analyze one photo

```powershell
python main.py "Tray Imaging Project\IMG_8418.JPG" --output-dir "output\IMG_8418"
```

Grid analysis runs at most 2200 pixels on the longest side, but leaves are measured at full resolution. To change the **grid preview** only, use `--max-dimension 1800` (small) or `--max-dimension 3200` (larger). It does not change the leaf measurement resolution.

## Analyze a whole photo folder

```powershell
python batch_run.py --output-dir "batch_results"
```

Alternatively double-click `run_example.bat`; it looks for `Tray Imaging Project` beside itself, even when you move the entire project folder to another computer or drive. Every image is processed separately. Strong perspective or multi-tray photos may need manual corner selection and `--rows 12 --cols 12`.

## Output files

- `rectified_image.jpg`: native-resolution, rotated or perspective-corrected photo
- `grid_overlay.png`: grid overlay at native resolution
- `grid_overlay_preview.jpg`: convenient smaller preview
- `leaf_overlay.png` and `leaf_overlay_preview.jpg`: estimated leaf boundaries
- `leaf_mask.png`: white accepted foliage, black background, at native resolution
- `wall_exclusion_mask.png`: white **excluded** divider-like pixels and bright label regions (NOT a leaf mask)
- `tobacco_measurements.xlsx`: Tray Map, Leaf Measurements, Cell Summary, Review Queue, Quality Summary and Metadata
- `review_queue.csv`: sortable questionable cells with reasons and priorities
- `review_contact_sheet.jpg`: original cell image alongside its foliage overlay for the first 48 high-priority review cells
- `quality_report.json`: image-level QA results, including review reason counts

Excel reports both *estimated curved centerline length / max perpendicular width* and *rotated bounding-box length / width* for each estimated leaf instance. Foliage area is calculated from the union mask's full-resolution pixel count (not by summing uncertain leaf-instance regions). The Cell Summary color is taken from the whole accepted union mask.

## Measurement calibration and limitations

**The default cell pitch of 1.0 inch is still an assumption.** Measure the real **center-to-center** tray-cell pitch and use `--cell-pitch-in 0.95` (replace `0.95` with the measured value). Incorrect physical pitch makes all mm/mm² measurements incorrect; pitch alone also does not correct perspective-dependent scale if the leaves are high above the soil plane.

Auto-rotation corrects camera roll, not all perspective or lens distortion. `--select-corners` and `--corners x1 y1 x2 y2 x3 y3 x4 y4` remain available to rectify a *single* tray. With four corners marking the outer grid rectangle, add `--rows` and `--cols` for uniform spacing if grid detection fails.

**Edge-cell warning:** the border-recovery logic is designed to be conservative, but in some highly cropped photos it can include a questionable partial row. Review the `grid_overlay_preview.jpg` for each image, especially if rows or columns vary from a known physical tray size. If your tray layout is known, set `EXPECTED_GRID_ROWS` or `EXPECTED_GRID_COLUMNS` in `config.py` to receive count-mismatch warnings; these settings do **not** forcibly reshape the grid.

**Review the output visually.** Leaf skeleton paths, individual leaf counts, and widths become less trustworthy for merged leaves, small/round cotyledons, torn masks, and visible leaf overlaps. There are no verified manual label annotations available, so the software's physical accuracy, segmentation IoU, and leaf-length error have **not** been determined. More green-looking soil/algae and low contrast images can still fool pixel classifiers. A trained leaf-segmentation model may eventually outperform these rules, but that is **not** part of this v4 release.

## Tests

```powershell
python -m unittest discover -s tests -v
```

A smoke test can run on one sample photo using the command above. Review `grid_overlay_preview.jpg` first; incorrect cell lines invalidate leaf attribution, even if `leaf_mask.png` looks good.


Windows note: `run_example.bat` checks for required packages and installs them from `requirements.txt` using the `python` command if any are missing. To install manually: `python -m pip install -r requirements.txt`.

## v4.3 changes and quality review

See **CHANGES_V4_3.md** for technical details. The important fix is that neutral-white plant labels no longer erase pale green leaves. Each photo now writes `quality_report.json`; the Excel workbook has a `Quality Summary` sheet and exact mask/leaf-area reconciliation. Processing a folder also writes `batch_results/batch_summary.csv` with possible coverage and grid warnings. These are **review flags**, not scientifically validated accuracy scores.

Use `python -m unittest discover -s tests -v` to run tests.

## Red highlighting for cells requiring review (v4.4 color update)

Whenever a cell's quality flag starts with `REVIEW`, its physical cell is
shown with a translucent red fill and bold red border in `grid_overlay.png`
and `grid_overlay_preview.jpg`. The same cell appears red with white `REVIEW`
text in the **Tray Map** Excel sheet; review indicators are also red in the
**Cell Summary**, **Leaf Measurements**, and **Review Queue** sheets.

Cells without a review flag retain their usual colors. The red highlight
follows locally fitted wall boundaries when available. This is a visual
quality-control cue, **not** an automatic correction or a claim that the
measurement is wrong. After updating the code, rerun `run_example.bat` to
regenerate previously processed images and Excel workbooks with the new colors.


## v4.5 — Soil rejection, lot-stake exclusion, and three-color cell status

v4.5 adds a component-level foliage plausibility test. Dark green-looking
potting mix is no longer automatically accepted just because a normalized
color index is positive. The test checks component brightness and green
chromaticity (LAB / normalized excess green), and leaf growth requires a
minimum brightness. These parameters are adjustable in `config.py`. They are
heuristics, not a pretrained neural network.

Neutral-white lot stakes are detected as *coherent shapes*, rather than by
counting arbitrary white specks. The cell is treated as `NO_SEEDLING` when a
stake covers a significant part of the cell. It receives
`quality_flag=STAKE_OCCUPIED`, **zero measured foliage**, and a yellow fill.
A seedling partly concealed by the stake is not measured; move the stake
outside the cell to measure that seedling.

Both the Excel **Tray Map** and the photographic `grid_overlay` now use these
exclusive colors:

- **Green** — `SEEDLING` and no `REVIEW` quality flag.
- **Yellow** — `NO_SEEDLING` and no `REVIEW` flag, including `STAKE_OCCUPIED`.
- **Red** — a `REVIEW*` quality flag (including uncertain empty cells), or an invalid cell.

The labels `STAKE_OCCUPIED` and `LOT_STAKE_EXCLUDED` appear in the Excel
workbook for auditing. The status-color overlay has subtle translucent fill;
red review cells additionally have a thicker outline. Colors on the leaf
outline overlay still mark detected foliage in magenta as before.

This update was tested on `IMG_8418.JPG`, `IMG_8402.JPG`, `IMG_8413.JPG`,
and `IMG_8425.JPG`. Accurate leaf area still requires validating masks
against hand-outlined plants and calibrating physical cell spacing.


## v4.6 — Soil-safe segmentation and conservative empty-cell detection

This version addresses the greenish-soil spill previously visible around some
seedlings. A connected area is **not** accepted as foliage merely because it
touches a leaf. The updated segmentation:

1. Finds **strong, spatially smooth leaf-color cores** (green chroma, sufficient
   brightness, and locally consistent lightness).
2. Learns reasonable green/chroma and brightness limits from those trusted
   leaf cores **within each cell**.
3. Grows only to close, locally supported, leaf-colored pixels; growth is
   limited in distance from a core, and textural noise is rejected.
4. Rejects large, ragged, weakly supported connected regions and retains
   exact foliage-area accounting for the pixels that are actually accepted.
5. Classifies a cell as **NO_SEEDLING / yellow** if it lacks sufficient clear
   foliage evidence, even when a few isolated green specks are visible.

The existing grid colors remain **green = normal seedling, yellow = empty or
stake-covered cell, red = review needed** (such as an incomplete edge cell).
Stake-occupied cells are excluded from foliage measurements even if real leaves
are partly hidden beneath the stake.

Useful tuning switches in `config.py`:

- `SOIL_SAFE_SEGMENTATION = True` — enable v4.6 (set False to use v4.5-style
  green segmentation for diagnostic comparison).
- `SOIL_SAFE_MIN_PLANT_FRACTION = 0.0035` — increasing this makes the
  seedling/empty decision more conservative; decreasing it recovers smaller
  seedlings but risks more false detections.
- `SOIL_SAFE_MAX_LAB_A`, `SOIL_SAFE_MIN_NEXG`, and `SOIL_SAFE_MIN_VALUE` —
  control leaf-colored candidate admission.
- `SOIL_SAFE_CORE_MAX_LOCAL_STD` — controls how smooth a strong leaf seed
  needs to be before it can initiate expansion.
- `SOIL_SAFE_GROW_DISTANCE_FRACTION` — maximum reach from a trusted leaf
  core; smaller values prevent soil spill but may truncate slender leaf tips.

**Limitations:** Because this remains a color/texture-based method, a green
weed or algae patch that is equally smooth and green as a tobacco leaf may be
indistinguishable without training a segmentation model. Small true seedlings
can also be marked empty when evidence is weak. Verify with hand-labeled masks
before treating foliage areas or presence rates as experimentally validated.

To process local photos, place JPG/PNG files in `Tray Imaging Project` beside
`run_example.bat`, then double-click the batch file. The batch file uses
`python`, installs missing dependencies, and saves output to `batch_results`.
