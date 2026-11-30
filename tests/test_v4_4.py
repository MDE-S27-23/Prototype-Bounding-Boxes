"""Regressions for conservative grouping, review flags and review exports."""
import csv
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from leaf_analysis import _group_minor_fragments, analyze_cells
from models import GridInfo
from review_tools import save_review_outputs


class V44Tests(unittest.TestCase):
    def test_close_minor_fragment_is_grouped_without_losing_pixels(self):
        big=np.zeros((150,150),np.uint8)
        small=np.zeros_like(big)
        cv2.ellipse(big,(71,71),(22,14),0,0,360,255,-1)
        cv2.circle(small,(103,78),5,255,-1)
        original=cv2.bitwise_or(big,small)
        out=_group_minor_fragments([(big,False),(small,False)],big.shape)
        combined=np.zeros_like(big)
        for region,_,grouped in out:
            combined=cv2.bitwise_or(combined,region)
        self.assertTrue(np.array_equal(original,combined))
        self.assertEqual(len(out),1)
        self.assertTrue(out[0][2])

    def test_distant_fragment_is_not_silently_grouped(self):
        big=np.zeros((150,150),np.uint8)
        small=np.zeros_like(big)
        cv2.circle(big,(30,30),16,255,-1)
        cv2.circle(small,(140,140),5,255,-1)
        out=_group_minor_fragments([(big,False),(small,False)],big.shape)
        self.assertEqual(len(out),2)

    def test_tiny_foliage_gets_a_warning_not_ok(self):
        im=np.full((160,160,3),(36,37,36),np.uint8)
        cv2.circle(im,(80,80),7,(135,192,156),-1)
        grid=GridInfo([0,160],[0,160],160.,160.,.10,.10)
        cells,mask,_,_=analyze_cells(im,grid,return_wall_mask=True)
        cell=cells[0]
        if cell.status=='SEEDLING':
            self.assertTrue(cell.quality_flag.startswith('REVIEW'))
            self.assertIn('SMALL',cell.quality_reasons)
        else:
            self.assertEqual(cell.status,'NO_SEEDLING')

    def test_review_queue_csv_and_contact_sheet_generated(self):
        im=np.full((160,160,3),(36,37,36),np.uint8)
        cv2.circle(im,(80,80),10,(135,192,156),-1)
        grid=GridInfo([0,160],[0,160],160.,160.,.10,.10)
        cells,mask,_,_=analyze_cells(im,grid,return_wall_mask=True)
        # A manual review reason can also arise from other quality checks.
        cells[0].quality_flag='REVIEW_TEST'
        cells[0].quality_reasons='TEST_CASE'
        cells[0].review_priority=100
        with tempfile.TemporaryDirectory() as temp:
            count=save_review_outputs(temp,im,mask,cells)
            self.assertEqual(count,1)
            self.assertTrue((Path(temp)/'review_contact_sheet.jpg').is_file())
            with (Path(temp)/'review_queue.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['cell'],'A1')
            self.assertEqual(rows[0]['reasons'],'TEST_CASE')

if __name__=='__main__':
    unittest.main()
