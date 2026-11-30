"""Additional v4 tests: real full-res mapping, no inset, adaptive green, shape."""
import unittest

import cv2
import numpy as np

from grid_detection import grid_from_dimensions,scale_grid_to_image
from leaf_analysis import _accepted_plant_mask,_green_mask,_wall_exclusion_mask,analyze_cells
from models import GridInfo
from rectification import rectify_full_and_preview
from shape_analysis import measure_leaf_shape


class TobaccoV4Tests(unittest.TestCase):
    def test_full_resolution_mapping_is_preserved(self):
        im=np.zeros((1200,1800,3),np.uint8)
        native,preview,angle,scale,mode=rectify_full_and_preview(
            im,600,rotation='0')
        self.assertEqual(native.shape,im.shape)
        self.assertEqual(preview.shape[:2],(400,600))
        small_grid=grid_from_dimensions(preview.shape,3,3)
        large=scale_grid_to_image(small_grid,preview.shape,native.shape)
        self.assertEqual(large.columns,3)
        self.assertAlmostEqual(large.pitch_x_px,600,delta=3)
        self.assertAlmostEqual(large.pitch_y_px,400,delta=3)
        self.assertAlmostEqual(large.mm_per_px_x*large.pitch_x_px,25.4,places=4)

    def test_adaptive_mask_dark_and_bright_leaves_vs_soil(self):
        roi=np.full((160,160,3),(47,51,55),np.uint8)
        cv2.ellipse(roi,(50,65),(19,12),25,0,360,(40,94,43),-1)
        cv2.ellipse(roi,(110,70),(20,13),-40,0,360,(22,60,29),-1)
        mask=_green_mask(roi)
        self.assertGreater(np.count_nonzero(mask[50:75,35:65]),180)
        self.assertGreater(np.count_nonzero(mask[58:80,96:125]),100)
        self.assertEqual(np.count_nonzero(mask[110:150,10:150]),0)

    def test_edge_seedling_is_not_cropped(self):
        # Green patch crosses close to top/left bounds, where v3.1 cropped 9%.
        im=np.full((80,80,3),(48,50,52),np.uint8)
        cv2.ellipse(im,(8,12),(8,10),0,0,360,(42,124,47),-1)
        grid=GridInfo([0,80],[0,80],80.,80.,.1,.1)
        cells,mask,records,wall=analyze_cells(im,grid,return_wall_mask=True)
        self.assertEqual(cells[0].status,'SEEDLING')
        self.assertGreater(cv2.countNonZero(mask[:10,:10]),0)
        self.assertEqual(cv2.countNonZero(wall[mask>0]),0)
        self.assertAlmostEqual(cells[0].total_leaf_area_mm2,
                               cv2.countNonZero(mask)*.01,places=4)

    def test_wall_exclusion_keeps_green_leaf(self):
        im=np.full((90,90,3),(100,100,100),np.uint8)
        im[8:20,1:9]=(30,115,42)
        walls=_wall_exclusion_mask(im,90,90)
        self.assertGreater(cv2.countNonZero(walls[:10,35:60]),10)
        self.assertEqual(cv2.countNonZero(walls[8:20,1:9]),0)

    def test_shape_for_curved_leaf(self):
        mask=np.zeros((110,120),np.uint8)
        pts=np.array([[20,88],[27,60],[43,40],[65,25],[88,23]],np.int32)
        cv2.polylines(mask,[pts],False,255,thickness=13)
        shape=measure_leaf_shape(mask,.1,.1)
        self.assertIsNotNone(shape)
        length,width,method=shape
        self.assertGreater(length,7.)
        self.assertGreater(width,1.0)
        self.assertLess(width,2.5)
        self.assertEqual(method,'SKELETON_PERPENDICULAR')


if __name__=='__main__':
    unittest.main()
