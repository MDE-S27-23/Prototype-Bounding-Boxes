"""Regression tests for local divider centering and mesh-based segmentation."""
import unittest

import cv2
import numpy as np

from grid_detection import scale_grid_to_image
from models import GridInfo
from wall_mesh import refine_mesh
from leaf_analysis import _wall_exclusion_mask


class WallMeshTests(unittest.TestCase):
    def test_slanted_wall_midpoints_at_outer_corners(self):
        h,w=620,720
        image=np.full((h,w,3),40,np.uint8)
        x=np.asarray([70+i*70 for i in range(9)],dtype=int)
        y=np.asarray([65+j*70 for j in range(8)],dtype=int)
        for xx in x:
            cv2.line(image,(round(xx+.032*(0-h/2)),0),
                     (round(xx+.032*(h-1-h/2)),h-1),(97,97,97),12)
        for yy in y:
            cv2.line(image,(0,round(yy-.020*(0-w/2))),
                     (w-1,round(yy-.020*((w-1)-w/2))),(97,97,97),12)
        for j in range(len(y)-1):
            for i in range(len(x)-1):
                cv2.circle(image,(int((x[i]+x[i+1])/2),int((y[j]+y[j+1])/2)),
                           7,(38,110,40),-1)
        mesh=refine_mesh(image,x+6,y-5)
        self.assertIsNotNone(mesh)
        self.assertEqual(mesh.shape,(len(y),len(x),2))
        for j in (0,len(y)-1):
            for i in (1,4,len(x)-2):
                xtrue=x[i]+.032*(y[j]-h/2)
                ytrue=y[j]-.020*(x[i]-w/2)
                self.assertLess(abs(float(mesh[j,i,0])-xtrue),3.5)
                self.assertLess(abs(float(mesh[j,i,1])-ytrue),4.5)

    def test_mesh_coordinates_scale_to_full_resolution(self):
        grid=GridInfo([20,40,60],[10,30,50],20,20,1,1)
        grid.mesh=np.asarray([[[20,10],[40,11],[60,12]],
                              [[19,30],[40,31],[61,32]],
                              [[18,50],[40,51],[62,52]]],np.float32)
        scaled=scale_grid_to_image(grid,(100,100),(400,300))
        self.assertEqual(scaled.mesh.shape,(3,3,2))
        self.assertAlmostEqual(float(scaled.mesh[2,2,0]),186.)
        self.assertAlmostEqual(float(scaled.mesh[2,2,1]),208.)

    def test_wall_exclusion_preserves_green_leaves_at_slanted_boundary(self):
        roi=np.full((90,90,3),55,np.uint8)
        polygon=np.asarray([[9,0],[80,4],[84,89],[2,87]],dtype=np.int32)
        cv2.polylines(roi,[polygon.reshape(-1,1,2)],True,(92,92,92),9)
        cv2.circle(roi,(8,45),5,(45,130,40),-1)  # leaf right on wall
        rejected=_wall_exclusion_mask(roi,90,90,polygon)
        self.assertEqual(int(rejected[45,8]),0)
        self.assertEqual(int(rejected[35,5]),255)


if __name__=='__main__':
    unittest.main()
