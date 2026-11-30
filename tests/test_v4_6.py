"""v4.6 regressions for soil spill, thin tips and yellow empty cells."""
import cv2
import numpy as np

from leaf_analysis import _soil_safe_leaf_mask, analyze_cells
from models import GridInfo


def _one_cell(image):
    h,w=image.shape[:2]
    grid=GridInfo([0,w],[0,h],w,h,25.4/w,25.4/h)
    cells,mask,contours=analyze_cells(image,grid)
    return cells[0],mask


def test_genuine_leaf_with_nearby_dark_green_soil_not_measured_as_soil():
    rng=np.random.default_rng(14)
    h=w=180
    image=np.empty((h,w,3),np.uint8)
    # Grainy brown/green soil and a darker green patch touching the leaf.
    base=np.array([37,43,39],np.int16)
    image[:]=np.clip(base+rng.normal(0,13,(h,w,1)),0,255)
    blob=np.zeros((h,w),np.uint8)
    cv2.ellipse(blob,(114,101),(49,27),-20,0,360,255,-1)
    image[blob>0]=np.clip(np.array([52,67,48])+rng.normal(0,22,(np.count_nonzero(blob),1)),0,255)
    leaf=np.zeros((h,w),np.uint8)
    cv2.ellipse(leaf,(79,89),(21,13),22,0,360,255,-1)
    cv2.ellipse(leaf,(72,111),(12,19),-10,0,360,255,-1)
    image[leaf>0]=(75,151,79)
    mask,seed=_soil_safe_leaf_mask(image,np.zeros((h,w),np.uint8))
    assert cv2.countNonZero(mask)>np.count_nonzero(leaf)*.80
    # Would be much larger if the attached soil patch were admitted.
    assert cv2.countNonZero(mask)<np.count_nonzero(leaf)*1.3


def test_random_soil_not_seedling_or_review():
    rng=np.random.default_rng(9)
    image=np.clip(rng.normal((40,45,35),12,(180,180,3)),0,255).astype(np.uint8)
    for y,x in [(24,50),(100,120),(88,45),(128,63)]:
        cv2.circle(image,(x,y),2,(63,95,62),-1)
    cell,mask=_one_cell(image)
    assert cell.status=='NO_SEEDLING'
    assert cell.total_leaf_area_mm2==0
    assert cell.quality_flag=='OK'
    assert cv2.countNonZero(mask)==0


def test_pale_leaf_preserved_and_area_reconciled():
    image=np.full((180,180,3),(30,38,31),np.uint8)
    leaf=np.zeros((180,180),np.uint8)
    cv2.ellipse(leaf,(73,80),(23,14),20,0,360,255,-1)
    cv2.ellipse(leaf,(115,84),(21,14),-20,0,360,255,-1)
    cv2.ellipse(leaf,(91,110),(14,23),0,0,360,255,-1)
    image[leaf>0]=(121,179,126)  # pale leaf, not saturated neon green
    cell,mask=_one_cell(image)
    assert cell.status=='SEEDLING'
    assert cv2.countNonZero(mask)>=.80*cv2.countNonZero(leaf)
    assert cell.unassigned_pixels==0
    assert int(sum(l.area_px for l in cell.leaves))==cell.foliage_pixels


def test_very_small_green_speck_is_empty():
    image=np.full((180,180,3),(31,40,31),np.uint8)
    cv2.circle(image,(90,90),4,(65,140,70),-1)
    cell,mask=_one_cell(image)
    assert cell.status=='NO_SEEDLING'
    assert not cell.quality_flag.startswith('REVIEW')
    assert cv2.countNonZero(mask)==0
