"""Automatic detection of the repeating tray-cell grid."""

import math
from typing import Tuple

import cv2
import numpy as np

import config
from models import GridInfo
from wall_mesh import scale_mesh


def _smooth_1d(values: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    return np.convolve(values.astype(np.float32), kernel, mode="same")


def _auto_pitch_limits(profile_length: int) -> Tuple[int, int]:
    if config.MIN_CELL_PITCH_PX is None:
        min_pitch = int(round(profile_length * config.AUTO_MIN_PITCH_FRACTION))
    else:
        min_pitch = int(config.MIN_CELL_PITCH_PX)

    if config.MAX_CELL_PITCH_PX is None:
        max_pitch = int(round(profile_length * config.AUTO_MAX_PITCH_FRACTION))
    else:
        max_pitch = int(config.MAX_CELL_PITCH_PX)

    min_pitch = max(8, min_pitch)
    max_pitch = min(profile_length // 2, max(max_pitch, min_pitch + 2))
    return min_pitch, max_pitch


def _estimate_pitch_from_autocorrelation(profile: np.ndarray) -> float:
    """Estimate the fundamental repeating distance in a 1D edge profile."""
    smoothed = _smooth_1d(profile, 7)
    centered = smoothed - float(np.mean(smoothed))
    autocorr = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]

    min_pitch, max_pitch = _auto_pitch_limits(len(profile))
    local_peaks = []
    for lag in range(min_pitch + 1, max_pitch):
        if autocorr[lag] >= autocorr[lag - 1] and autocorr[lag] >= autocorr[lag + 1]:
            local_peaks.append(lag)

    if not local_peaks:
        return float(min_pitch + np.argmax(autocorr[min_pitch : max_pitch + 1]))

    strongest = max(float(autocorr[p]) for p in local_peaks)
    # Prefer the smallest strong peak so a 2x or 3x harmonic does not win.
    strong_candidates = [p for p in local_peaks if autocorr[p] >= 0.55 * strongest]
    return float(min(strong_candidates) if strong_candidates else max(local_peaks, key=lambda p: autocorr[p]))


def _find_profile_peaks(profile: np.ndarray, pitch: float) -> np.ndarray:
    smooth_k = max(3, int(round(pitch * 0.08)))
    smoothed = _smooth_1d(profile, smooth_k)

    candidates = np.where(
        (smoothed[1:-1] >= smoothed[:-2]) & (smoothed[1:-1] >= smoothed[2:])
    )[0] + 1

    median = float(np.median(smoothed))
    threshold = median + 0.10 * (float(np.max(smoothed)) - median)
    candidates = [int(i) for i in candidates if smoothed[i] >= threshold]
    candidates.sort(key=lambda i: float(smoothed[i]), reverse=True)

    min_distance = max(3, int(round(pitch * 0.65)))
    kept = []
    for candidate in candidates:
        if all(abs(candidate - previous) >= min_distance for previous in kept):
            kept.append(candidate)

    return np.array(sorted(kept), dtype=np.int32)


def _refine_pitch(profile: np.ndarray, initial_pitch: float) -> float:
    peaks = _find_profile_peaks(profile, initial_pitch)
    if len(peaks) < 3:
        return initial_pitch

    spacings = np.diff(peaks).astype(np.float32)
    valid = spacings[
        (spacings > 0.75 * initial_pitch) & (spacings < 1.25 * initial_pitch)
    ]
    if len(valid) == 0:
        return initial_pitch
    return float(np.median(valid))


def _best_phase(profile: np.ndarray, pitch: float) -> float:
    """Find where the repeating line pattern begins within one pitch period."""
    smoothed = _smooth_1d(profile, max(3, int(round(pitch * 0.06))))
    n = len(smoothed)
    radius = max(1, int(round(pitch * 0.06)))
    edge_ignore = config.PHASE_IGNORE_EDGE_FRACTION * n

    phase_samples = max(80, int(round(pitch * 4)))
    best_score = -np.inf
    best_phase = 0.0

    for phase in np.linspace(0.0, pitch, phase_samples, endpoint=False):
        line_scores = []
        k_min = math.ceil((0 - phase) / pitch)
        k_max = math.floor((n - 1 - phase) / pitch)

        for k in range(k_min, k_max + 1):
            predicted = phase + k * pitch
            if predicted < edge_ignore or predicted > (n - 1 - edge_ignore):
                continue
            i = int(round(predicted))
            lo = max(0, i - radius)
            hi = min(n, i + radius + 1)
            line_scores.append(float(np.max(smoothed[lo:hi])))

        if len(line_scores) >= 3:
            score = float(np.median(line_scores))
            if score > best_score:
                best_score = score
                best_phase = float(phase)

    return best_phase


def _generate_and_refine_lines(profile: np.ndarray, pitch: float, phase: float):
    smoothed = _smooth_1d(profile, max(3, int(round(pitch * 0.06))))
    n = len(smoothed)
    radius = max(2, int(round(pitch * config.GRID_LINE_SEARCH_FRACTION)))

    k_min = math.ceil((0 - phase) / pitch)
    k_max = math.floor((n - 1 - phase) / pitch)

    positions = []
    scores = []
    for k in range(k_min, k_max + 1):
        predicted = phase + k * pitch
        i = int(round(predicted))
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        local_index = lo + int(np.argmax(smoothed[lo:hi]))
        positions.append(local_index)
        scores.append(float(smoothed[local_index]))

    # Remove duplicates created when two predicted lines refine to the same peak.
    dedup_positions = []
    dedup_scores = []
    for position, score in zip(positions, scores):
        if not dedup_positions or position != dedup_positions[-1]:
            dedup_positions.append(position)
            dedup_scores.append(score)
        elif score > dedup_scores[-1]:
            dedup_scores[-1] = score

    return np.array(dedup_positions, dtype=np.int32), np.array(dedup_scores, dtype=np.float32)


def _trim_weak_outer_lines(lines: np.ndarray, scores: np.ndarray):
    """Trim only weak endpoints; never remove weak lines from inside the grid."""
    if len(lines) <= config.MIN_GRID_LINES:
        return lines, scores

    start = 0
    end = len(lines)

    # Recompute the reference as endpoints are removed.
    while end - start > config.MIN_GRID_LINES:
        current_scores = scores[start:end]
        reference = float(np.median(current_scores))
        threshold = config.GRID_EDGE_SCORE_FRACTION * reference

        changed = False
        if scores[start] < threshold:
            start += 1
            changed = True
        if end - start > config.MIN_GRID_LINES and scores[end - 1] < threshold:
            end -= 1
            changed = True
        if not changed:
            break

    return lines[start:end], scores[start:end]


def _trim_outside_columns(image, x_lines, y_lines):
    """Trim non-tray columns using tray texture and cross-grid structure.

    Unlike the older green-density method, unplanted outer columns are kept.
    A real cell contains dark textured soil and periodic horizontal dividers;
    the wooden frame or surrounding background typically lacks that pattern.
    """
    if len(x_lines)<7 or len(y_lines)<4:
        return x_lines
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    height,width=gray.shape
    grad=np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3))
    scores=[]
    for a,b in zip(x_lines[:-1],x_lines[1:]):
        xa=max(0,round(a+.20*(b-a)))
        xb=min(width,round(b-.20*(b-a)))
        if xb<=xa:
            scores.append(0.)
            continue
        patches=[]
        for u,v in zip(y_lines[:-1],y_lines[1:]):
            ya=max(0,round(u+.20*(v-u)))
            yb=min(height,round(v-.20*(v-u)))
            if yb<=ya: continue
            p=gray[ya:yb,xa:xb]
            if p.size>20:
                patches.append(float(np.median(p))<115 and float(np.std(p))>8)
        soil=float(np.mean(patches)) if patches else 0.
        # Horizontal lines should be edge-rich relative to cell interiors.
        wall=[]
        for y in y_lines[1:-1]:
            y=int(y)
            if 3<=y<height-3:
                wall.append(float(np.mean(grad[y-3:y+4,xa:xb])))
        baseline=float(np.mean(grad[max(0,int(y_lines[0])):min(height,int(y_lines[-1])),xa:xb]))
        structure=float(np.median(wall))/max(1.,baseline) if wall else 0.
        scores.append(soil if structure>=.72 else .35*soil)
    active=[s>.43 for s in scores]
    # Only trim from the ends: keep empty *interior* soil cells in the lattice.
    first=next((i for i,on in enumerate(active) if on),None)
    last=next((i for i in range(len(active)-1,-1,-1) if active[i]),None)
    if first is None or last is None or last-first+1<5:
        return x_lines
    return x_lines[first:last+2]


def _center_lines_in_margins(
    gray: np.ndarray,
    lines: np.ndarray,
    other_lines: np.ndarray,
    axis: str,
) -> np.ndarray:
    """Move edge-based grid estimates to the *middle* of each tray wall.

    Ordinary Sobel peak finding tends to place a grid line on the left or
    right edge of a plastic divider, cutting a margin off-center. We look
    for the light band representing the divider, identify both sides at a
    local intensity threshold, and use the band's center instead.

    We estimate brightness across many perpendicular cells using a median,
    so occasional green leaves, soil flecks, or tray labels have limited
    influence. If a convincing divider is not visible, retain the original
    edge-based position rather than forcing a potentially incorrect shift.
    """
    if len(lines) < 3 or len(other_lines) < 3:
        return lines.copy()

    pitch = float(np.median(np.diff(lines)))
    if pitch < 10:
        return lines.copy()
    height, width = gray.shape
    # Use only the grid itself and trim a small amount from each end.
    # This avoids the wooden holder/background affecting the projection.
    if axis == "x":
        lo = max(0, int(other_lines[0] + .2 * np.median(np.diff(other_lines))))
        hi = min(height, int(other_lines[-1] - .2 * np.median(np.diff(other_lines))))
        region = gray[lo:hi, :]
        if region.size == 0:
            return lines.copy()
        profile = np.median(region, axis=0).astype(np.float32)
    elif axis == "y":
        lo = max(0, int(other_lines[0] + .2 * np.median(np.diff(other_lines))))
        hi = min(width, int(other_lines[-1] - .2 * np.median(np.diff(other_lines))))
        region = gray[:, lo:hi]
        if region.size == 0:
            return lines.copy()
        profile = np.median(region, axis=1).astype(np.float32)
    else:
        raise ValueError('axis must be x or y')

    smoothed = _smooth_1d(profile, max(3, round(pitch * .027)))
    count = len(smoothed)
    search = max(3, round(pitch * config.MARGIN_SEARCH_FRACTION))
    baseline_radius = max(search + 2, round(pitch * .42))
    adjusted = []

    for line in lines:
        origin = int(line)
        lo, hi = max(0, origin - search), min(count, origin + search + 1)
        if hi <= lo + 2:
            adjusted.append(origin)
            continue

        base_lo = max(0, origin - baseline_radius)
        base_hi = min(count, origin + baseline_radius + 1)
        baseline = float(np.percentile(smoothed[base_lo:base_hi], 30))
        peak = lo + int(np.argmax(smoothed[lo:hi]))
        contrast = float(smoothed[peak]) - baseline
        if contrast < config.MARGIN_MIN_CONTRAST:
            adjusted.append(origin)
            continue

        threshold = baseline + config.MARGIN_RIDGE_THRESHOLD * contrast
        left = peak
        right = peak
        while left > 0 and smoothed[left - 1] >= threshold:
            left -= 1
        while right < count - 1 and smoothed[right + 1] >= threshold:
            right += 1

        width = right - left + 1
        if not (max(2, round(.025 * pitch)) <= width <= config.MARGIN_MAX_WIDTH_FRACTION * pitch):
            adjusted.append(origin)
            continue

        midpoint = round((left + right) / 2)
        if abs(midpoint - origin) > search:
            adjusted.append(origin)
            continue
        adjusted.append(midpoint)

    # Do not turn one cell into two by dragging a weak line onto its neighbor.
    for i in range(1, len(adjusted)):
        if adjusted[i] - adjusted[i - 1] < .62 * pitch:
            adjusted[i] = int(lines[i])
    return np.asarray(adjusted, dtype=np.int32)

def _edge_strip_support(image, x_lines, y_lines, axis, lo, hi, pitch):
    """Estimate whether a strip beyond the current grid is still tray cells.

    Unlike leaf-based edge trimming, this checks the regular perpendicular
    plastic dividers plus dark, textured cell interiors, so empty cells are
    allowed. It does not infer cells from padding or a bright wooden frame.
    """
    h, w = image.shape[:2]
    if axis == 'y':
        a, b = max(0, lo), min(h, hi)
        other = np.asarray(x_lines, dtype=float)
        if b - a < max(3, pitch * config.EDGE_MIN_VISIBLE_FRACTION):
            return False
        sample = image[a:b, :, :]
        # Gradient transverse to vertical dividers.
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        deriv = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        ref_start = max(0, min(h, int(y_lines[1] if len(y_lines)>2 else y_lines[0])))
        ref_end = max(ref_start+1, min(h, int(y_lines[2] if len(y_lines)>2 else y_lines[-1])))
        ref = cv2.cvtColor(image[ref_start:ref_end], cv2.COLOR_BGR2GRAY)
        ref_grad = np.abs(cv2.Sobel(ref, cv2.CV_32F, 1, 0, ksize=3))
    else:
        a, b = max(0, lo), min(w, hi)
        other = np.asarray(y_lines, dtype=float)
        if b - a < max(3, pitch * config.EDGE_MIN_VISIBLE_FRACTION):
            return False
        sample = image[:, a:b, :]
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        deriv = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        ref_start = max(0, min(w, int(x_lines[1] if len(x_lines)>2 else x_lines[0])))
        ref_end = max(ref_start+1, min(w, int(x_lines[2] if len(x_lines)>2 else x_lines[-1])))
        ref = cv2.cvtColor(image[:, ref_start:ref_end], cv2.COLOR_BGR2GRAY)
        ref_grad = np.abs(cv2.Sobel(ref, cv2.CV_32F, 0, 1, ksize=3))
    def edge_strength(d):
        vals=[]
        length=d.shape[1] if axis=='y' else d.shape[0]
        for pos in other[1:-1]:
            pos=round(float(pos))
            if pos<2 or pos>=length-2: continue
            if axis=='y':
                vals.append(float(np.percentile(np.mean(d[:,pos-2:pos+3],axis=0),75)))
            else:
                vals.append(float(np.percentile(np.mean(d[pos-2:pos+3,:],axis=1),75)))
        return float(np.median(vals)) if vals else 0.
    observed = edge_strength(deriv)
    reference = edge_strength(ref_grad)
    if reference < 2 or observed < config.EDGE_DIVIDER_SUPPORT_RATIO*reference:
        return False
    # Most candidate cells should have the dark, textured interior of a tray.
    val = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    dark=[]
    for left,right in zip(other[:-1],other[1:]):
        x0=round(left+.22*(right-left));x1=round(right-.22*(right-left))
        if axis=='y': patch=val[:,max(0,x0):min(w,x1)]
        else: patch=val[max(0,x0):min(h,x1),:]
        if patch.size<10: continue
        dark.append(np.percentile(patch, 50)<110 and np.std(patch)>8)
    return bool(dark and np.mean(dark)>=config.EDGE_MIN_VALID_COLUMNS_FRACTION)


def _recover_outer_cells(image, x_lines, y_lines):
    """Extrapolate partial/full border cells only where the image supports them.

    Negative/out-of-frame grid coordinates are valid: downstream measurement
    clips ROIs to real pixels and labels incomplete cells for review.
    """
    x = np.asarray(x_lines,dtype=np.int32)
    y = np.asarray(y_lines,dtype=np.int32)
    h,w=image.shape[:2]
    for axis in ('y','x'):
        lines = y if axis=='y' else x
        limit = h if axis=='y' else w
        if len(lines)<3: continue
        pitch=int(round(np.median(np.diff(lines))))
        for side in ('start','end'):
            for _ in range(config.MAX_EDGE_CELL_EXTENSION):
                if side=='start':
                    candidate=int(lines[0]-pitch)
                    lo,hi=candidate,int(lines[0])
                else:
                    candidate=int(lines[-1]+pitch)
                    lo,hi=int(lines[-1]),candidate
                if hi<=0 or lo>=limit: break
                if not _edge_strip_support(image,x,y,axis,lo,hi,pitch): break
                if side=='start': lines=np.r_[candidate,lines]
                else: lines=np.r_[lines,candidate]
                if axis=='y': y=lines
                else: x=lines
        if axis=='y': y=lines
        else: x=lines
    return x,y

def _tray_horizontal_span(gray):
    """Identify the tray between bright, broad vertical support rails.

    This narrows periodic-grid estimation to the tray, rather than allowing
    textured tables, wooden holders, or the camera background to dominate.
    If no unambiguous support rails are visible, use the whole photograph.
    """
    h,w=gray.shape
    profile=np.median(gray[round(.15*h):round(.85*h)],axis=0).astype(np.float32)
    smooth=_smooth_1d(profile,max(21,round(w*.025)))
    # Broad bright bands, sufficiently separated to fit a whole tray.
    bright=smooth>max(120.,float(np.median(smooth))+46.)
    starts=np.flatnonzero(bright & ~np.r_[False,bright[:-1]])
    ends=np.flatnonzero(bright & ~np.r_[bright[1:],False])
    bands=[(int(a),int(b)) for a,b in zip(starts,ends) if b-a>=w*.028]
    left=[(a,b) for a,b in bands if b<w*.48]
    right=[(a,b) for a,b in bands if a>w*.54]
    if not left or not right:
        return 0,w
    l=max(left,key=lambda pair:pair[1])[1]
    r=min(right,key=lambda pair:pair[0])[0]
    if r-l < .32*w: return 0,w
    margin=round((r-l)/12*.18)
    return max(0,l-margin),min(w,r+margin)


def detect_grid(image: np.ndarray) -> GridInfo:
    """Detect rows/columns and physical scale from the repeating tray pattern."""
    if image is None or image.size == 0:
        raise ValueError("Empty image supplied to detect_grid().")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    grad_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    height, width = gray.shape
    y0, y1 = int(0.05 * height), max(int(0.95 * height), int(0.05 * height) + 1)
    x0, x1 = int(0.05 * width), max(int(0.95 * width), int(0.05 * width) + 1)

    # Exclude supporting wood/foam/background when a rectangular tray can be
    # bracketed by wide bright side rails. Use the SAME horizontal ROI for
    # both pitch axes, avoiding spurious harmonics from the background.
    roi_x0,roi_x1=_tray_horizontal_span(gray)
    if roi_x1-roi_x0 < 5*config.AUTO_MIN_PITCH_FRACTION*width:
        roi_x0,roi_x1=0,width
    vertical_profile=np.mean(grad_x[y0:y1,roi_x0:roi_x1],axis=0)
    horizontal_profile=np.mean(grad_y[:,roi_x0:roi_x1],axis=1)

    pitch_x = _estimate_pitch_from_autocorrelation(vertical_profile)
    pitch_y = _estimate_pitch_from_autocorrelation(horizontal_profile)
    pitch_x = _refine_pitch(vertical_profile, pitch_x)
    pitch_y = _refine_pitch(horizontal_profile, pitch_y)

    # A tray wall has two long edges; one profile can lock on half or a
    # third of the true pitch. The perpendicular direction anchors that
    # estimate when the physical cell pitch is known to be square.
    physical_ratio = config.CELL_PITCH_X_IN / config.CELL_PITCH_Y_IN
    normalized = pitch_x / (pitch_y * physical_ratio)
    if .20 <= normalized < .73:
        pitch_x = pitch_y * physical_ratio
    elif 1.38 < normalized <= 5.0:
        pitch_y = pitch_x / physical_ratio
    elif .73 <= normalized <= 1.38:
        # Weaker periodic axes often overestimate after local peak refinement.
        anchored_y = pitch_y * physical_ratio
        pitch_x = min(pitch_x, anchored_y)
        pitch_y = pitch_x / physical_ratio

    phase_x = _best_phase(vertical_profile, pitch_x)
    phase_y = _best_phase(horizontal_profile, pitch_y)

    x_lines, x_scores = _generate_and_refine_lines(vertical_profile, pitch_x, phase_x)
    x_lines = x_lines + roi_x0
    y_lines, y_scores = _generate_and_refine_lines(horizontal_profile, pitch_y, phase_y)

    x_lines, _ = _trim_weak_outer_lines(x_lines, x_scores)
    y_lines, _ = _trim_weak_outer_lines(y_lines, y_scores)
    x_lines = _trim_outside_columns(image, x_lines, y_lines)

    if config.CENTER_GRID_LINES_ON_MARGINS:
        # These profiles are measured AFTER rotation/perspective rectification,
        # so the refined divider centers remain horizontal and vertical.
        x_lines = _center_lines_in_margins(gray, x_lines, y_lines, "x")
        y_lines = _center_lines_in_margins(gray, y_lines, x_lines, "y")

    if config.RECOVER_PARTIAL_EDGE_CELLS:
        x_lines, y_lines = _recover_outer_cells(image, x_lines, y_lines)

    if config.EXPECTED_GRID_ROWS is not None and len(y_lines)-1 != config.EXPECTED_GRID_ROWS:
        print(f'WARNING: detected {len(y_lines)-1} rows, expected {config.EXPECTED_GRID_ROWS}; check grid overlay')
    if config.EXPECTED_GRID_COLUMNS is not None and len(x_lines)-1 != config.EXPECTED_GRID_COLUMNS:
        print(f'WARNING: detected {len(x_lines)-1} columns, expected {config.EXPECTED_GRID_COLUMNS}; check grid overlay')

    if len(x_lines) < config.MIN_GRID_LINES or len(y_lines) < config.MIN_GRID_LINES:
        raise RuntimeError(
            "Could not detect a reliable tray grid. Try adjusting the pitch limits in config.py."
        )

    # Extremely anisotropic pitch usually means a badly oblique perspective
    # view (or a wrong harmonic). Never silently export bogus physical area.
    if abs(config.CELL_PITCH_X_IN / config.CELL_PITCH_Y_IN - 1.) < .1 and not (.62 <= pitch_x/pitch_y <= 1.60):
        raise RuntimeError('Tray is too oblique for automatic rotation. Use --select-corners (or --corners) to correct perspective.')

    # Use median detected line-to-line distance after local refinement.
    measured_pitch_x = float(np.median(np.diff(x_lines)))
    measured_pitch_y = float(np.median(np.diff(y_lines)))

    mm_per_px_x = (config.CELL_PITCH_X_IN * config.MM_PER_INCH) / measured_pitch_x
    mm_per_px_y = (config.CELL_PITCH_Y_IN * config.MM_PER_INCH) / measured_pitch_y

    return GridInfo(
        x_lines=[int(x) for x in x_lines],
        y_lines=[int(y) for y in y_lines],
        pitch_x_px=measured_pitch_x,
        pitch_y_px=measured_pitch_y,
        mm_per_px_x=mm_per_px_x,
        mm_per_px_y=mm_per_px_y,
    )


def grid_from_dimensions(shape, rows, cols):
    """Uniform lattice for a four-corner rectification spanning the outer grid."""
    height, width = shape[:2]
    pitch_x, pitch_y = width / cols, height / rows
    return GridInfo(
        x_lines=[round(i * (width-1) / cols) for i in range(cols+1)],
        y_lines=[round(i * (height-1) / rows) for i in range(rows+1)],
        pitch_x_px=pitch_x, pitch_y_px=pitch_y,
        mm_per_px_x=config.CELL_PITCH_X_IN * config.MM_PER_INCH / pitch_x,
        mm_per_px_y=config.CELL_PITCH_Y_IN * config.MM_PER_INCH / pitch_y)


def scale_grid_to_image(grid: GridInfo, preview_shape, full_shape) -> GridInfo:
    """Convert preview grid into full-res rectified coordinates and metric pitch."""
    ph, pw = preview_shape[:2]
    fh, fw = full_shape[:2]
    if min(ph, pw, fh, fw) <= 0:
        raise ValueError('Empty image dimensions')
    sx, sy = fw / pw, fh / ph
    x = [round(v*sx) for v in grid.x_lines]
    y = [round(v*sy) for v in grid.y_lines]
    if any(b <= a for a,b in zip(x,x[1:])) or any(b <= a for a,b in zip(y,y[1:])):
        raise RuntimeError('Grid line mapping collapsed; increase grid preview resolution.')
    pitch_x = float(np.median(np.diff(x)))
    pitch_y = float(np.median(np.diff(y)))
    return GridInfo(
        x, y, pitch_x, pitch_y,
        config.CELL_PITCH_X_IN * config.MM_PER_INCH / pitch_x,
        config.CELL_PITCH_Y_IN * config.MM_PER_INCH / pitch_y,
        rotation_deg=grid.rotation_deg, correction_mode=grid.correction_mode,
        image_scale=pw / fw,
        mesh=scale_mesh(grid.mesh,preview_shape,full_shape) if grid.mesh is not None else None)
