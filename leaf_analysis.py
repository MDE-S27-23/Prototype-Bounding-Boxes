"""Full-resolution tobacco foliage segmentation and measurement.

A mask is a union of green pixels; individual leaf instances and geometry
are *estimates*, especially when cotyledons overlap. Cell borders are never
cropped inward with a fixed rectangle; only identified divider-like pixels
near a detected grid line are excluded.
"""

from typing import List
from skimage.segmentation import watershed as sk_watershed
from skimage.feature import peak_local_max

import cv2
import numpy as np
from openpyxl.utils import get_column_letter

import config
from models import CellResult, GridInfo, LeafMeasurement
from shape_analysis import measure_leaf_shape


def _green_features(roi):
    """Float green chroma cues, designed to retain pale/shadowed leaves."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    b, g, r = cv2.split(roi.astype(np.float32))
    nexg = (2.0*g-r-b)/np.maximum(b+g+r,1.)
    return hsv, lab[:,:,1], nexg, g/(r+1.)


def _green_mask(roi: np.ndarray) -> np.ndarray:
    """Identify trusted leaf cores; relaxed connected pixels are added later.

    Use combined chromatic evidence rather than requiring *all* historic
    thresholds to pass. Faint leaves can have low saturation and ExG but be
    unmistakably green relative to soil. The legacy gate is still available.
    """
    hsv, a, nexg, ratio = _green_features(roi)
    h, sat, val = cv2.split(hsv)
    if not config.ADAPTIVE_SEGMENTATION:
        b,g,r=cv2.split(roi.astype(np.float32))
        core=((h>=config.GREEN_H_MIN)&(h<=config.GREEN_H_MAX)&
              (sat>=config.GREEN_S_MIN)&(val>=config.GREEN_V_MIN)&
              (nexg>=config.NORMALIZED_EXCESS_GREEN_MIN)&
              ((2*g-r-b)>=config.EXCESS_GREEN_MIN)&
              (ratio>=config.MIN_GREEN_TO_RED_RATIO)&
              (a<=config.LAB_GREEN_A_MAX))
    else:
        valid=(h>=22)&(h<=102)&(sat>=24)&(val>=config.FOLIAGE_CORE_VALUE_FLOOR)&(ratio>1.035)&(a<=134)
        # Either strong green excess, or a modest green excess accompanied
        # by a green LAB a-coordinate. This is robust to pale cotyledons.
        core=valid & (((nexg>=.073)&(a<=132)) |
                      ((nexg>=.047)&(a<=125)&(sat>=30)))
    mask=np.uint8(core)*255
    if config.LEAF_CLOSE_KERNEL>=3:
        k=config.LEAF_CLOSE_KERNEL|1
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,
             cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    return mask


def _label_exclusion_mask(roi: np.ndarray) -> np.ndarray:
    """Only exclude demonstrably neutral-white stakes, NOT pale green leaves.

    Earlier versions used saturation <75 and brightness >132, which can
    mistake large pale tobacco cotyledons for a plant label. The extra LAB
    neutrality and green guard below are important for bright photographs.
    """
    h,w=roi.shape[:2]
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    lab=cv2.cvtColor(roi,cv2.COLOR_BGR2LAB)
    pale=np.uint8((hsv[:,:,2]>=config.LABEL_NEUTRAL_BRIGHT_MIN)&
                   (hsv[:,:,1]<=config.LABEL_NEUTRAL_SAT_MAX)&
                   (abs(lab[:,:,1].astype(np.int16)-128)<=12)&
                   (abs(lab[:,:,2].astype(np.int16)-128)<=14))*255
    scale=max(3,round(min(h,w)*.025)) | 1
    joined=cv2.morphologyEx(pale,cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(scale,scale)))
    n,labels,stats,_=cv2.connectedComponentsWithStats(joined,8)
    out=np.zeros((h,w),np.uint8)
    for i in range(1,n):
        x,y,bw,bh,area=stats[i]
        elongation=max(bw/max(1,bh),bh/max(1,bw))
        if area>=h*w*config.LABEL_MIN_AREA_FRACTION and (
                elongation>=1.6 or area>=.20*h*w):
            out[labels==i]=255
    if np.any(out):
        spread=max(3,round(min(h,w)*.010)) | 1
        out=cv2.dilate(out,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(spread,spread)))
        _,a,nexg,ratio=_green_features(roi)
        protected=(a<=122)&(ratio>1.04)&(nexg>.04)
        out[protected]=0
    return out


def _stake_occupied_cell(roi: np.ndarray, polygon=None) -> bool:
    """Identify a label/stake that obscures a tray cell, rather than measuring
    green-looking writing, reflections or foliage beside the stake as a plant.

    Requires a sizeable *neutral-white connected object*, not just a bright
    spot or a pale-green seedling. Cells covered by the marker are intentionally
    exported as NO_SEEDLING with a STAKE_OCCUPIED note, not REVIEW.
    """
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    neutral = ((hsv[:, :, 2] >= config.STAKE_WHITE_VALUE_MIN) &
               (hsv[:, :, 1] <= config.STAKE_WHITE_SAT_MAX) &
               (np.abs(lab[:, :, 1].astype(np.int16) - 128) <= 12) &
               (np.abs(lab[:, :, 2].astype(np.int16) - 128) <= 15))
    valid = np.full(roi.shape[:2], 255, np.uint8)
    if polygon is not None:
        valid[:] = 0
        cv2.fillConvexPoly(valid, polygon, 255)
    valid_count = max(1, cv2.countNonZero(valid))
    if np.count_nonzero(neutral & (valid > 0)) < config.STAKE_MIN_WHITE_FRACTION * valid_count:
        return False
    # White soil particles can be numerous in bright images. First REMOVE
    # isolated specks, then bridge small gaps in a real label's solid body.
    # A stake must be a compact coherent bright region, not a sprawling
    # network of reflective potting-mix particles across the entire cell.
    raw = np.uint8(neutral & (valid > 0)) * 255
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    joined = cv2.morphologyEx(opened, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    if n <= 1:
        return False
    biggest = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA])
    _, _, bw, bh, area = [int(v) for v in stats[biggest]]
    extent = area / max(1, bw * bh)
    return (area >= config.STAKE_MIN_CONNECTED_FRACTION * valid_count and
            extent >= config.STAKE_MIN_EXTENT)



def _component_looks_like_leaf(component, features) -> bool:
    """Reject dark/weak-green soil patches before counting them as foliage.

    Greenish potting mix can pass a normalized-ExG test because all RGB
    channels are small. Healthy leaf tissue is generally brighter and has
    consistent green LAB chroma. We use component-level robust statistics,
    leaving low-confidence candidates out of measured leaf area.
    """
    count = int(np.count_nonzero(component))
    if count < 4:
        return False
    hsv, a, nexg, ratio = features
    values = hsv[:, :, 2][component]
    aa = a[component]
    green = nexg[component]
    v_mean = float(np.mean(values))
    v_hi = float(np.percentile(values, 75))
    a_mean = float(np.mean(aa))
    exg_mean = float(np.mean(green))
    if (v_mean < config.COMPONENT_LEAF_MEAN_V_MIN and
            not (v_hi >= config.COMPONENT_LEAF_BRIGHT_QUARTILE and
                 exg_mean >= config.COMPONENT_EXCEPTIONAL_EXG)):
        return False
    if (a_mean > config.COMPONENT_LEAF_LAB_A_MAX or
            exg_mean < config.COMPONENT_LEAF_NEXG_MIN):
        return False
    return True


def _grow_leaf_tips(roi, strict, blocked):
    """Conservative hysteresis with learned per-cell green range.

    The distribution of trusted pixels determines the relaxed color cutoffs.
    Only connected components touching a core OR small nearby candidates are
    added; whole soil regions can never be admitted by an Otsu adjustment.
    """
    strict = strict.copy()
    strict[blocked>0] = 0
    if not cv2.countNonZero(strict):
        return strict
    hsv, a, nexg, ratio = _green_features(roi)
    h,sat,val = cv2.split(hsv)
    seed = strict>0
    green_ref=nexg[seed]
    a_ref=a[seed]
    threshold=float(np.clip(np.percentile(green_ref,25)*.47,.018,.056))
    a_max=int(np.clip(np.percentile(a_ref,85)+8,129,137))
    relaxed=((h>=19)&(h<=108)&(sat>=18)&(val>=config.FOLIAGE_GROW_VALUE_FLOOR)&
             (nexg>=threshold)&(ratio>=1.017)&(a<=a_max))
    relaxed[blocked>0]=False
    relaxed[seed]=True
    # A small connected-components filter is less destructive than opening
    # on a small seedling's narrow leaf tips.
    candidates=np.uint8(relaxed)*255
    n,labels,stats,_=cv2.connectedComponentsWithStats(candidates,8)
    if n<=1:
        return strict
    # A detached lobe can be recovered, but not an arbitrary green speck
    # elsewhere in the cell. Growth distance scales with cell dimensions.
    core_near=cv2.dilate(strict,cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(max(3,round(min(roi.shape[:2])*.085))|1,)*2))>0
    max_area=int(candidates.size*config.MAX_LEAF_AREA_FRACTION)
    min_near=max(3,int(candidates.size*.00022))
    keep=np.zeros(n,dtype=bool)
    for i in range(1,n):
        area=stats[i,cv2.CC_STAT_AREA]
        if area>max_area: continue
        part=(labels==i)
        touches=np.any(part&seed)
        nearby=np.any(part&core_near)
        if touches:
            keep[i]=True
        elif nearby and area>=min_near:
            # A separate weak blob needs compact geometry and consistent
            # foliage color; soil/algae specks near a leaf are not enough.
            x,y,bw,bh,component_area=stats[i]
            compactness=area/max(1,bw*bh)
            strong_fraction=np.count_nonzero(part&((nexg>.045)&(a<130)))/max(1,area)
            mean_a=float(np.mean(a[part]))
            trusted_a=float(np.median(a[seed]))
            if (compactness>=config.DETACHED_MIN_EXTENT and
                    strong_fraction>=config.DETACHED_MIN_GREEN_FRACTION and
                    abs(mean_a-trusted_a)<=config.DETACHED_MAX_LAB_A_DELTA):
                keep[i]=True
    return np.uint8(keep[labels])*255


def _soil_safe_leaf_mask(roi: np.ndarray, blocked: np.ndarray):
    """Conservative *pixel-level* leaf segmentation with seed-controlled growth.

    v4.5 grew a weak-green region whenever it touched one genuine leaf pixel.
    That allowed an entire connected patch of greenish potting mix to enter the
    mask. Here the trusted seeds must be bright, green, and spatially coherent;
    expansion pixels must match the leaf's measured chroma and brightness, have
    locally supported green neighbors, and lie close to a trusted seed.

    The same criteria apply to the final measured mask (not just to the green
    seed), and an absent/unsupported seed yields an empty mask. This is a
    deliberately conservative alternative to a trained semantic model.
    """
    h,w=roi.shape[:2]
    size=h*w
    hsv,a,nexg,ratio=_green_features(roi)
    hue,sat,val=cv2.split(hsv)
    unblocked=blocked==0
    # Flat-colored leaf interiors provide reliable seeds. Greenish soil may
    # be strongly green in RGB but has a speckled, high-frequency texture.
    lightness=cv2.cvtColor(roi,cv2.COLOR_BGR2LAB)[:,:,0].astype(np.float32)
    local_mean=cv2.boxFilter(lightness,-1,(5,5))
    local_sq=cv2.boxFilter(lightness*lightness,-1,(5,5))
    local_std=np.sqrt(np.maximum(0,local_sq-local_mean*local_mean))
    raw_core=((hue>=23)&(hue<=101)&(sat>=34)&(val>=70)&
              (nexg>=.105)&(ratio>=1.07)&(a<=121)&unblocked&
              (local_std<=config.SOIL_SAFE_CORE_MAX_LOCAL_STD))
    core=np.uint8(raw_core)*255
    # Soil color noise typically consists of isolated 1-2px spots; smooth
    # leaf interiors remain after a very small area-preserving opening.
    core=cv2.morphologyEx(core,cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    count,labels,stats,_=cv2.connectedComponentsWithStats(core,8)
    minimum=max(5,round(size*config.SOIL_SAFE_CORE_MIN_AREA_FRACTION))
    good=np.zeros(count,dtype=np.uint8)
    for i in range(1,count):
        area=stats[i,cv2.CC_STAT_AREA]
        if area>=minimum:
            good[i]=255
    seed=good[labels]
    if not np.any(seed):
        return np.zeros((h,w),np.uint8),seed

    # Photometric adaptation is based on trusted leaf centers, never on the
    # average of dark soil/soil dust within a whole cell.
    seed_pixels=seed>0
    median_a=float(np.median(a[seed_pixels]))
    exg_ref=float(np.median(nexg[seed_pixels]))
    low_v=float(np.percentile(val[seed_pixels],20))
    min_v=max(config.SOIL_SAFE_MIN_VALUE,low_v*.57)
    min_exg=max(config.SOIL_SAFE_MIN_NEXG,exg_ref*.38)
    max_a=min(config.SOIL_SAFE_MAX_LAB_A,
              median_a+config.SOIL_SAFE_MAX_COLOR_DELTA_A)
    candidates=((hue>=20)&(hue<=104)&(sat>=24)&
        (val>=min_v)&(nexg>=min_exg)&
        (ratio>=config.SOIL_SAFE_MIN_GREEN_RATIO)&(a<=max_a)&unblocked)

    # Border reflections / soil grit usually oscillate sharply in color and
    # brightness over a few pixels. Dark, weak green regions must also be
    # locally smooth, while an unmistakably green leaf is permitted to have
    # edges and veins with stronger gradients.
    strongly_green=(a<=118)&(nexg>=.13)&(val>=74)
    candidates &= ((local_std<=23) | strongly_green)
    density=cv2.boxFilter(np.uint8(candidates).astype(np.float32),-1,(5,5),
                           normalize=True)
    candidates &= ((density>=config.SOIL_SAFE_NEARBY_GREEN_FRACTION)|seed_pixels)
    # Leaf tips need not be thick, but not a loose halo of isolated soil bits.
    candidates=cv2.morphologyEx(np.uint8(candidates)*255,
        cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    candidates[seed_pixels]=255

    # A genuine leaf can extend away from the bright central lamina. Allow a
    # limited halo from each seed; do NOT allow transitive growth out through
    # an arbitrarily long connected soil blob.
    gap=max(5,int(round(min(h,w)*config.SOIL_SAFE_GROW_DISTANCE_FRACTION)))
    support=cv2.dilate(seed,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                    (gap*2+1,gap*2+1)))
    candidates[support==0]=0
    candidates[blocked>0]=0
    n,components,stats,_=cv2.connectedComponentsWithStats(candidates,8)
    keep=np.zeros(n,dtype=np.uint8)
    for i in range(1,n):
        pixels=components==i
        area=int(stats[i,cv2.CC_STAT_AREA])
        core_count=int(np.count_nonzero(pixels & seed_pixels))
        if (core_count<max(4,round(size*config.SOIL_SAFE_MIN_GREEN_CORE_FRACTION))
                or area<max(9,size*.0012)
                or area>size*config.SOIL_SAFE_MAX_REGION_AREA_FRACTION):
            continue
        # Reject ragged components. This explicitly prevents a green seed
        # being measured together with broad, dirt-textured appendages.
        component=np.uint8(pixels)*255
        contours,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours: continue
        contour=max(contours,key=cv2.contourArea)
        hull_area=max(1,cv2.contourArea(cv2.convexHull(contour)))
        solidity=cv2.contourArea(contour)/hull_area
        if solidity<config.SOIL_SAFE_MIN_SOLIDITY and area<size*.05:
            continue
        keep[i]=255
    result=keep[components]
    # A trusted seed isn't automatically a whole plant. Minimum projected
    # foliage and supported strong-green area must both be present.
    if cv2.countNonZero(result)<max(12,size*config.SOIL_SAFE_MIN_PLANT_FRACTION):
        return np.zeros_like(result),seed
    return result,seed


def _strong_green_core(roi: np.ndarray) -> np.ndarray:
    hsv,a,nexg,ratio=_green_features(roi)
    h,s,v=cv2.split(hsv)
    return np.uint8((h>=24)&(h<=99)&(s>=30)&(v>=config.FOLIAGE_STRONG_VALUE_FLOOR)&
        (nexg>=.065)&(ratio>1.055)&(a<=131))*255


def _wall_exclusion_mask(roi, pitch_x, pitch_y, polygon=None):
    """Exclude only confidently neutral plastic near the wall centerline.

    Dark soil along the edge is deliberately NOT excluded: a wide exclusion
    band near the border removed genuine leaf pixels in some sample trays.
    Black image padding and pixels outside each polygon are handled separately.
    """
    h,w=roi.shape[:2]
    excluded=np.zeros((h,w),np.uint8)
    if not config.WALL_EXCLUSION_ENABLED:
        return excluded
    hsv,a,nexg,ratio=_green_features(roi)
    sat=hsv[:,:,1]
    val=hsv[:,:,2]
    narrow_x=min(max(1,round(pitch_x*config.WALL_STRICT_BAND_FRACTION)),max(1,w//6))
    narrow_y=min(max(1,round(pitch_y*config.WALL_STRICT_BAND_FRACTION)),max(1,h//6))
    near=np.zeros((h,w),np.uint8)
    if polygon is None:
        near[:narrow_y,:]=255
        near[h-narrow_y:,:]=255
        near[:,:narrow_x]=255
        near[:,w-narrow_x:]=255
    else:
        cv2.polylines(near,[polygon.reshape(-1,1,2)],True,255,
                      max(2,2*min(narrow_x,narrow_y)+1))
    # Exclude recognizable gray plastic, never low-value soil or plausible green.
    plastic=((sat<=config.WALL_LOW_SAT_MAX+12)&(val>=38)&
             (nexg<=.052)&(a>=119)&(a<=140))
    green_guard=(ratio>1.017)&(nexg>.017)&(a<=136)
    excluded[(near>0)&plastic&(~green_guard)]=255
    return excluded


def _accepted_plant_mask(mask: np.ndarray, strong_seed=None, roi=None) -> np.ndarray:
    """Keep plausible plant(s) with leaf geometry; reject stray soil sparkle.

    No hard center cutoff: seedlings near walls must remain eligible. Keep
    detached lobes near a credible main plant, but not distant soil flecks.
    """
    h,w=mask.shape
    cell_area=float(h*w)
    min_part=max(5,int(cell_area*max(config.MIN_LEAF_AREA_FRACTION,.0008)))
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
    features = _green_features(roi) if roi is not None else None
    parts=[]
    for i in range(1,n):
        area=int(stats[i,cv2.CC_STAT_AREA])
        if not min_part<=area<=cell_area*config.MAX_LEAF_AREA_FRACTION:
            continue
        if features is not None and not _component_looks_like_leaf(labels==i, features):
            continue
        if strong_seed is not None:
            count=int(np.count_nonzero((labels==i)&(strong_seed>0)))
            if count<max(2,round(area*config.COMPONENT_MIN_STRONG_CORE_FRACTION)):
                continue
        # Sparse ragged connected objects are much more likely to be soil
        # glitter than one continuous leaf, unless a substantial region.
        bw=int(stats[i,cv2.CC_STAT_WIDTH]); bh=int(stats[i,cv2.CC_STAT_HEIGHT])
        if area < cell_area*.055 and area/max(1,bw*bh)<config.COMPONENT_MIN_EXTENT:
            continue
        cx,cy=centroids[i]
        distance=np.hypot((cx-w*.5)/max(w,1),(cy-h*.5)/max(h,1))
        score=area*(1.08-.30*min(1,distance))
        parts.append((score,area,i,cx,cy))
    if not parts:
        return np.zeros_like(mask)
    parts.sort(reverse=True)
    _, main_area, main_i, cx, cy=parts[0]
    # A single small isolated patch far from the usual planting position is
    # a review-worthy ambiguity, not sufficient proof of a seedling.
    if (main_area<cell_area*.004 and
        np.hypot((cx-w*.5)/w,(cy-h*.5)/h)>.46):
        return np.zeros_like(mask)
    keep=[main_i]
    for _,area,i,x,y in parts[1:]:
        distance=np.hypot((x-cx)/max(w,1),(y-cy)/max(h,1))
        if ((distance<=.23 and area>=max(min_part,main_area*.035)) or
            (distance<=.42 and area>=max(min_part,main_area*.14)) or
            (distance<=.55 and area>=.31*main_area)):
            keep.append(i)
    accepted=np.uint8(np.isin(labels,keep))*255
    if cv2.countNonZero(accepted)<cell_area*config.MIN_PLANT_AREA_FRACTION:
        return np.zeros_like(mask)
    return accepted


def _contour_touches_boundary(contour,width,height):
    x,y,w,h=cv2.boundingRect(contour)
    m=config.BOUNDARY_REVIEW_MARGIN_PX
    return x<=m or y<=m or x+w>=width-m or y+h>=height-m


def _bgr_to_hex(values):
    b,g,r=[max(0,min(255,round(x))) for x in values]
    return f'#{r:02X}{g:02X}{b:02X}'


def _split_component(roi, component):
    """Conservative, area-conserving estimate of individual leaf regions.

    A split is only accepted when distinct broad distance peaks create
    sufficiently large regions; each accepted component pixel belongs to
    exactly ONE region. Uncertain touching leaves are reported as merged.
    """
    if not config.SPLIT_TOUCHING_LEAVES:
        return [component],False
    area=cv2.countNonZero(component)
    if area < max(36,component.size*.008):
        return [component],False
    dist=cv2.distanceTransform(component,cv2.DIST_L2,5)
    peak=float(dist.max())
    if peak<3.0:
        return [component],False
    smooth=cv2.GaussianBlur(dist,(3,3),.8)
    # Strong peaks only, with substantial separation, reducing spurious splits.
    min_dist=max(5,round(min(component.shape[:2])*config.SPLIT_PEAK_SEPARATION_FRACTION))
    points=peak_local_max(smooth,min_distance=min_dist,threshold_abs=max(
        2.0,peak*config.CONSERVATIVE_SPLIT_PEAK_FRACTION),labels=(component>0),
        num_peaks=4,exclude_border=False)
    if len(points)<2:
        return [component],False
    points=sorted(points,key=lambda pt:float(smooth[tuple(pt)]),reverse=True)
    centers=[]
    for y,x in points:
        if all(np.hypot(x-px,y-py)>=min_dist for py,px in centers):
            centers.append((int(y),int(x)))
    if len(centers)<2:
        return [component],False
    markers=np.zeros(component.shape,np.int32)
    for i,(y,x) in enumerate(centers,1):
        markers[y,x]=i
    labels=sk_watershed(-smooth,markers,mask=component>0)
    regions=[np.uint8(labels==i)*255 for i in range(1,len(centers)+1)]
    sizes=np.asarray([cv2.countNonZero(r) for r in regions],dtype=int)
    if (sizes.sum()!=area or len(regions)>4 or
        np.min(sizes)<max(12,round(area*config.MIN_SPLIT_FRACTION_OF_COMPONENT))):
        return [component],False
    return regions,True


def _measure_region(region, roi, origin, grid, leaf_number, split, grouped=False):
    area_px=int(cv2.countNonZero(region))
    contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('Cannot measure an empty leaf region')
    biggest=max(contours,key=cv2.contourArea)
    pts=np.concatenate([c.reshape(-1,2) for c in contours],axis=0).astype(np.float32)
    pts[:,0]*=grid.mm_per_px_x
    pts[:,1]*=grid.mm_per_px_y
    rect=cv2.minAreaRect(pts.reshape(-1,1,2))
    box_length,box_width=sorted(rect[1],reverse=True)
    estimate=measure_leaf_shape(region,grid.mm_per_px_x,grid.mm_per_px_y) if config.MEASURE_CENTERLINE and not grouped else None
    if estimate is not None:
        length,width,method=estimate
        # Ragged masks/merged leaves may yield looping skeleton paths. Do not
        # export unrealistic lengths as valid shape-based measurements.
        if (length > 1.65*max(box_length, grid.mm_per_px_x) or
                width > 1.12*max(box_length,grid.mm_per_px_x) or
                length < .55*max(box_width,grid.mm_per_px_y)):
            estimate = None
    if estimate is None:
        length,width,method=box_length,box_width,'BOX_FALLBACK'
    moments=cv2.moments(region,binaryImage=True)
    cx=moments['m10']/moments['m00']
    cy=moments['m01']/moments['m00']
    color=cv2.mean(roi,mask=region)[:3]
    flag='REVIEW_GROUPED_FRAGMENTS' if grouped else ('ESTIMATED_SPLIT' if split else 'OK')
    if not grouped and _contour_touches_boundary(biggest,region.shape[1],region.shape[0]):
        flag='REVIEW_BOUNDARY_SPLIT' if split else 'REVIEW_BOUNDARY'
    elif method=='BOX_FALLBACK' and not grouped:
        flag='ESTIMATED_SPLIT' if split else 'BOX_ESTIMATE'
    return LeafMeasurement(
        leaf_number=leaf_number,length_mm=float(length),width_mm=float(width),
        area_mm2=float(area_px*grid.mm_per_px_x*grid.mm_per_px_y),
        area_px=float(area_px),center_x_px=float(origin[0]+cx),
        center_y_px=float(origin[1]+cy),mean_bgr=tuple(float(v) for v in color),
        mean_hex=_bgr_to_hex(color),quality_flag=flag,
        box_length_mm=float(box_length),box_width_mm=float(box_width),
        shape_method=method)


def _group_minor_fragments(leaf_regions, shape):
    """Assign tiny detached accepted components to a nearby large region.

    Does NOT create or erase mask pixels. Grouped regions are explicitly
    labeled as uncertain clusters, not as a confirmed individual leaf.
    """
    if len(leaf_regions)<2:
        return [(r,sp,False) for r,sp in leaf_regions]
    h,w=shape
    sizes=[cv2.countNonZero(r) for r,_ in leaf_regions]
    dominant=max(sizes)
    eligible=[i for i,a in enumerate(sizes) if a>=max(14,dominant*config.MERGE_MINOR_MAX_RELATIVE_SIZE)]
    if not eligible:
        return [(r,sp,False) for r,sp in leaf_regions]
    centers=[]
    for r,_ in leaf_regions:
        m=cv2.moments(r,binaryImage=True)
        centers.append((m['m10']/m['m00'],m['m01']/m['m00']))
    result=[(r.copy(),split,False) for r,split in leaf_regions]
    removed=set()
    for i,a in enumerate(sizes):
        if i in eligible or a>dominant*config.MERGE_MINOR_MAX_RELATIVE_SIZE:
            continue
        cx,cy=centers[i]
        j=min(eligible,key=lambda k:np.hypot((cx-centers[k][0])/w,(cy-centers[k][1])/h))
        normalized_dist=np.hypot((cx-centers[j][0])/w,(cy-centers[j][1])/h)
        if normalized_dist>config.MERGE_MINOR_MAX_DISTANCE:
            continue
        region,split,grouped=result[j]
        result[j]=(cv2.bitwise_or(region,result[i][0]),split,True)
        removed.add(i)
    return [r for i,r in enumerate(result) if i not in removed]


def analyze_cells(image: np.ndarray, grid: GridInfo, *, return_wall_mask=False):
    """Measure native-resolution foliage. Returns cells, union mask, contours.

    If return_wall_mask=True, also returns excluded-divider mask for inspection.
    """
    results: List[CellResult]=[]
    full_mask=np.zeros(image.shape[:2],np.uint8)
    full_wall=np.zeros(image.shape[:2],np.uint8) if return_wall_mask else None
    contour_records=[]
    for row in range(grid.rows):
        for col in range(grid.columns):
            polygon=None
            if grid.mesh is not None:
                corners=np.asarray([grid.mesh[row,col],grid.mesh[row,col+1],
                    grid.mesh[row+1,col+1],grid.mesh[row+1,col]],dtype=np.float32)
                left=int(np.floor(corners[:,0].min()))
                right=int(np.ceil(corners[:,0].max()))+1
                top=int(np.floor(corners[:,1].min()))
                bottom=int(np.ceil(corners[:,1].max()))+1
            else:
                left,right=grid.x_lines[col],grid.x_lines[col+1]
                top,bottom=grid.y_lines[row],grid.y_lines[row+1]
            x0,x1=max(0,left),min(image.shape[1],right)
            y0,y1=max(0,top),min(image.shape[0],bottom)
            if grid.mesh is not None and x1>x0 and y1>y0:
                polygon=np.rint(corners-np.array([x0,y0])).astype(np.int32)
            name=f'{get_column_letter(col+1)}{row+1}'
            if x1<=x0 or y1<=y0:
                results.append(CellResult(row+1,col+1,name,(left,top,right,bottom),
                                          'INVALID_CELL',quality_flag='REVIEW'))
                continue
            roi=image[y0:y1,x0:x1]   # NO RECTANGULAR INSET
            # Stake occupancy is a semantic empty-cell status, not a quality
            # error. Even a green object near the stake must not be measured
            # as a seedling in the obstructed cell.
            if _stake_occupied_cell(roi,polygon):
                if full_wall is not None:
                    full_wall[y0:y1,x0:x1] = 255
                results.append(CellResult(row+1,col+1,name,(left,top,right,bottom),
                                          'NO_SEEDLING',quality_flag='STAKE_OCCUPIED',
                                          quality_reasons='LOT_STAKE_EXCLUDED'))
                continue
            wall=_wall_exclusion_mask(roi,grid.pitch_x_px,grid.pitch_y_px,polygon)
            label=_label_exclusion_mask(roi)
            blocked=cv2.bitwise_or(wall,label)
            if polygon is not None:
                valid=np.zeros(roi.shape[:2],np.uint8)
                cv2.fillConvexPoly(valid,polygon,255)
                blocked[valid==0]=255
            if full_wall is not None:
                full_wall[y0:y1,x0:x1]=cv2.bitwise_or(full_wall[y0:y1,x0:x1],blocked)
            if config.SOIL_SAFE_SEGMENTATION and config.ADAPTIVE_SEGMENTATION:
                raw,core=_soil_safe_leaf_mask(roi,blocked)
            else:
                raw=_green_mask(roi)
                raw[blocked>0]=0
                raw=_grow_leaf_tips(roi,raw,blocked)
                core=_strong_green_core(roi)
                core[blocked>0]=0
            foliage=_accepted_plant_mask(raw,core,roi)
            if config.SOIL_SAFE_SEGMENTATION and cv2.countNonZero(foliage):
                # Weak fragments do not justify a seedling classification.
                if cv2.countNonZero(foliage)<max(12,round(roi.shape[0]*roi.shape[1]*config.SOIL_SAFE_MIN_PLANT_FRACTION)):
                    foliage[:]=0
            full_mask[y0:y1,x0:x1]=cv2.bitwise_or(full_mask[y0:y1,x0:x1],foliage)
            count,labels,stats,centers=cv2.connectedComponentsWithStats(foliage,8)
            leaf_regions=[]
            for i in range(1,count):
                part=np.uint8(labels==i)*255
                split_regions,split=_split_component(roi,part)
                for region in split_regions:
                    if cv2.countNonZero(region):
                        leaf_regions.append((region,split))
            def min_x(item):
                coords=np.where(item[0]>0)
                return int(coords[1].min()) if coords[1].size else 10**9
            leaf_regions.sort(key=min_x)
            leaf_regions=_group_minor_fragments(leaf_regions,roi.shape[:2])
            leaves=[]
            for number,(region,split,grouped) in enumerate(leaf_regions,1):
                leaf=_measure_region(region,roi,(x0,y0),grid,number,split,grouped)
                leaves.append(leaf)
                contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    contour[:,:,0]+=x0
                    contour[:,:,1]+=y0
                    contour_records.append((row+1,col+1,number,contour,leaf))
            pixels=cv2.countNonZero(foliage)
            n_frag,_=cv2.connectedComponents(np.uint8(foliage>0),8)
            fragments=max(0,n_frag-1)
            assigned=sum(int(leaf.area_px) for leaf in leaves)
            unassigned=pixels-assigned
            assert unassigned == 0, f"Internal foliage accounting error in {name}: {unassigned} pixels"
            status='SEEDLING' if pixels else 'NO_SEEDLING'
            cell_area=float(pixels*grid.mm_per_px_x*grid.mm_per_px_y)
            color=_bgr_to_hex(cv2.mean(roi,mask=foliage)[:3]) if pixels else ''
            partial=(left<0 or top<0 or right>image.shape[1] or bottom>image.shape[0])
            quality='OK'
            reasons=[]
            if any('REVIEW_BOUNDARY' in l.quality_flag for l in leaves):
                reasons.append('LEAF_TOUCHES_CELL_BOUNDARY')
            if any('GROUPED_FRAGMENTS' in l.quality_flag for l in leaves):
                reasons.append('DETACHED_PIXELS_GROUPED_WITH_NEARBY_LEAF')
            if len(leaves)>=config.REVIEW_LEAF_REGIONS_THRESHOLD:
                reasons.append('MANY_LEAF_REGIONS')
            if fragments>=config.REVIEW_FRAGMENTS_THRESHOLD:
                reasons.append('FRAGMENTED_FOLIAGE')
            if pixels and cell_area<config.REVIEW_LOW_FOLIAGE_AREA_MM2:
                reasons.append('VERY_SMALL_DETECTED_AREA')
            if pixels and cell_area>config.REVIEW_LARGE_FOLIAGE_FRACTION*grid.mm_per_px_x*grid.mm_per_px_y*roi.shape[0]*roi.shape[1]:
                reasons.append('UNUSUALLY_LARGE_FOLIAGE_REGION')
            if pixels:
                n_regions, labels2, stats2, _=cv2.connectedComponentsWithStats(foliage,8)
                largest_idx=1+int(np.argmax(stats2[1:,cv2.CC_STAT_AREA]))
                dominant_region=np.uint8(labels2==largest_idx)*255
                main_contours,_=cv2.findContours(dominant_region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if main_contours:
                    cmax=max(main_contours,key=cv2.contourArea)
                    hull_area=cv2.contourArea(cv2.convexHull(cmax))
                    solidity=cv2.contourArea(cmax)/max(1,hull_area)
                    if solidity<config.REVIEW_MIN_SOLIDITY:
                        reasons.append('IRREGULAR_MAIN_COMPONENT')
                if len(leaves)>=3 and cell_area<config.REVIEW_SMALL_MULTI_AREA_MM2:
                    reasons.append('MULTIPLE_REGIONS_WITH_LOW_AREA')
            elif cv2.countNonZero(raw)>=max(8,round(roi.shape[0]*roi.shape[1]*(
                    config.SOIL_SAFE_REJECTED_REVIEW_AREA_FRACTION if config.SOIL_SAFE_SEGMENTATION
                    else config.REVIEW_REJECTED_PIXELS_FRACTION))):
                reasons.append('GREEN_CANDIDATES_REJECTED')
            if partial:
                reasons.insert(0,'PARTIAL_EDGE_CELL')
            if reasons:
                quality='REVIEW_'+reasons[0]
            elif any('SPLIT' in l.quality_flag for l in leaves):
                quality='ESTIMATED_SPLIT'
            # Long reason strings are retained for review even when only the
            # first reason fits in the traditional Excel Quality field.
            priority=min(100,15*len(reasons)+(15 if partial else 0)+
                         (15 if 'IRREGULAR_MAIN_COMPONENT' in reasons else 0))
            results.append(CellResult(row+1,col+1,name,(left,top,right,bottom),
                                      status,leaves,cell_area,quality,color,pixels,unassigned,fragments,
                                      "; ".join(reasons),priority))
    if return_wall_mask:
        return results,full_mask,contour_records,full_wall
    return results,full_mask,contour_records
