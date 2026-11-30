"""v4.3 regressions based on actual image-processing failure modes."""
import unittest
import numpy as np
import cv2
from leaf_analysis import (_label_exclusion_mask,_green_mask,
                           _grow_leaf_tips,_split_component,analyze_cells)
from models import GridInfo


class TobaccoV43Tests(unittest.TestCase):
    def test_pale_green_large_leaf_is_not_a_white_label(self):
        cell=np.full((160,160,3),(43,45,43),np.uint8)
        cv2.ellipse(cell,(85,80),(37,19),20,0,360,(165,211,188),-1)
        label=_label_exclusion_mask(cell)
        self.assertEqual(int(label[80,85]),0,
                         'An earlier version incorrectly erased pale green tobacco leaves')
        core=_green_mask(cell)
        self.assertGreater(int(cv2.countNonZero(core)),900)

    def test_white_stake_blocked_but_nearby_pale_leaf_retained(self):
        im=np.full((160,160,3),(35,35,35),np.uint8)
        cv2.rectangle(im,(10,8),(43,150),(238,238,238),-1)
        cv2.ellipse(im,(105,85),(29,16),20,0,360,(154,206,181),-1)
        mask=_label_exclusion_mask(im)
        self.assertEqual(int(mask[60,24]),255)
        self.assertEqual(int(mask[85,105]),0)

    def test_split_partitions_all_mask_pixels(self):
        comp=np.zeros((130,150),np.uint8)
        for center in [(42,62),(72,43),(95,65)]:
            cv2.ellipse(comp,center,(16,10),0,0,360,255,-1)
        cv2.rectangle(comp,(40,55),(96,67),255,-1)
        regions,_=_split_component(None,comp)
        rebuilt=np.zeros_like(comp)
        for region in regions:
            self.assertEqual(cv2.countNonZero(cv2.bitwise_and(rebuilt,region)),0)
            rebuilt=cv2.bitwise_or(rebuilt,region)
        self.assertTrue(np.array_equal(rebuilt,comp))

    def test_whole_cell_pixel_balance(self):
        image=np.full((160,160,3),(44,45,44),np.uint8)
        cv2.ellipse(image,(77,70),(29,17),10,0,360,(154,206,181),-1)
        grid=GridInfo([0,160],[0,160],160.,160.,.11,.11)
        cells,mask,_,_=analyze_cells(image,grid,return_wall_mask=True)
        self.assertEqual(cells[0].status,'SEEDLING')
        self.assertEqual(cells[0].foliage_pixels,cv2.countNonZero(mask))
        self.assertEqual(cells[0].unassigned_pixels,0)
        self.assertEqual(cells[0].foliage_pixels,
                         round(sum(l.area_px for l in cells[0].leaves)))


if __name__=='__main__':
    unittest.main()
