"""Regression tests for recovered borders, conservative segmentation and canvas."""
import unittest
import numpy as np
import cv2

from rectification import _rotate_expand
from leaf_analysis import (_label_exclusion_mask, _grow_leaf_tips,
                           _accepted_plant_mask, _wall_exclusion_mask)
from models import GridInfo
from grid_detection import scale_grid_to_image


class V41Tests(unittest.TestCase):
    def test_rotation_expands_with_black_padding(self):
        im=np.zeros((80,140,3),np.uint8)
        im[3:12,3:12]=(255,255,255)
        im[67:76,125:135]=(255,255,255)
        out,mat=_rotate_expand(im,17)
        self.assertGreater(out.shape[1],im.shape[1])
        self.assertGreater(out.shape[0],im.shape[0])
        self.assertEqual(tuple(out[0,0]),(0,0,0))
        self.assertGreater(cv2.countNonZero(cv2.cvtColor(out,cv2.COLOR_BGR2GRAY)),100)

    def test_scale_preserves_outside_grid_for_partial_cells(self):
        g=GridInfo([0,50,100],[0,60,120,180],50,60,.1,.1)
        result=scale_grid_to_image(g,(150,100,3),(300,200,3))
        self.assertEqual(result.y_lines[-1],360)
        self.assertEqual(result.rows,3)

    def test_label_removed_without_erasing_green_seedling(self):
        im=np.full((130,130,3),(30,27,30),np.uint8)
        cv2.rectangle(im,(4,4),(32,112),(210,210,210),-1)
        cv2.circle(im,(85,65),13,(55,145,52),-1)
        m=_label_exclusion_mask(im)
        self.assertEqual(int(m[60,15]),255)
        self.assertEqual(int(m[65,85]),0)

    def test_green_growth_preserves_mildly_colored_tip(self):
        im=np.full((85,90,3),(35,35,35),np.uint8)
        cv2.rectangle(im,(22,34),(38,48),(40,145,40),-1)
        cv2.rectangle(im,(38,37),(55,44),(82,100,95),-1)
        strict=np.zeros(im.shape[:2],np.uint8)
        strict[34:49,22:39]=255
        grown=_grow_leaf_tips(im,strict,np.zeros_like(strict))
        self.assertGreater(cv2.countNonZero(grown),cv2.countNonZero(strict))
        self.assertEqual(int(grown[40,50]),255)

    def test_no_seed_from_isolated_soil_reflection(self):
        m=np.zeros((100,100),np.uint8)
        m[3:14,80:91]=255
        strong=np.zeros_like(m)
        self.assertEqual(cv2.countNonZero(_accepted_plant_mask(m,strong)),0)

    def test_wall_mask_protects_green_on_edge(self):
        im=np.full((130,130,3),(90,92,90),np.uint8)
        cv2.rectangle(im,(0,54),(15,78),(30,140,30),-1)
        m=_wall_exclusion_mask(im,130,130)
        self.assertEqual(int(m[65,7]),0)


if __name__=='__main__':
    unittest.main()
