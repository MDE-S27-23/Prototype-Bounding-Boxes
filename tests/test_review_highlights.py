"""Regression checks: flagged cells must be red in both overlay and workbook."""
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

from excel_export import export_excel
from models import CellResult, GridInfo
from visualization import draw_grid_overlay


class ReviewColorTests(unittest.TestCase):
    @staticmethod
    def example_cells():
        return [
            CellResult(row=1, column=1, excel_cell='A1', bounds=(0, 0, 100, 100),
                       status='SEEDLING', quality_flag='REVIEW_FRAGMENTED',
                       quality_reasons='TOO_MANY_FRAGMENTS', review_priority=90),
            CellResult(row=2, column=2, excel_cell='B2', bounds=(100, 100, 200, 200),
                       status='NO_SEEDLING', quality_flag='OK'),
        ]

    @staticmethod
    def grid(mesh=None):
        return GridInfo([0, 100, 200], [0, 100, 200], 100, 100, .25, .25, mesh=mesh)

    def test_red_grid_highlight_and_normal_cells_unchanged(self):
        image = np.full((200, 200, 3), 45, dtype=np.uint8)
        colored = draw_grid_overlay(image, self.grid(), self.example_cells())
        original = draw_grid_overlay(image, self.grid())
        self.assertGreater(int(colored[30, 30, 2]), 85)  # red channel
        self.assertLess(int(colored[30, 30, 0]), 50)
        self.assertGreater(int(colored[130, 130, 1]), int(original[130, 130, 1]))  # empty yellow

    def test_review_highlight_follows_skewed_wall_mesh(self):
        # As the image moves downward, the vertical wall moves right.
        mesh = np.array([[[0., 0.], [100., 0.], [200., 0.]],
                         [[12., 100.], [112., 100.], [212., 100.]],
                         [[24., 200.], [124., 200.], [224., 200.]]])
        image = np.full((210, 230, 3), 40, dtype=np.uint8)
        colored = draw_grid_overlay(image, self.grid(mesh), self.example_cells())
        # Center of the red-tinted first cell; sample away from grid lines.
        self.assertGreater(int(colored[40, 45, 2]), 80)
        self.assertLess(int(colored[40, 45, 0]), 50)
        self.assertGreater(int(colored[160, 180, 1]), 40)  # empty cell is yellow

    def test_review_excel_fill_overrides_normal_cell_status(self):
        # Inspect the actual generated XLSX using standard-library ZIP/XML.
        # Avoid assumptions about the fill's style index.
        with tempfile.TemporaryDirectory() as directory:
            xlsx = Path(directory) / 'results.xlsx'
            export_excel(xlsx, 'synthetic.jpg', self.grid(), self.example_cells())
            with zipfile.ZipFile(xlsx) as archive:
                ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
                styles = ET.fromstring(archive.read('xl/styles.xml'))
                fills = styles.find('m:fills', ns)
                xfs = styles.find('m:cellXfs', ns)
                def fill_at(sheet_filename, cell_ref):
                    root = ET.fromstring(archive.read(sheet_filename))
                    cell = root.find(f'.//m:c[@r="{cell_ref}"]', ns)
                    self.assertIsNotNone(cell, (sheet_filename, cell_ref))
                    style_id = int(cell.attrib.get('s', 0))
                    fill_id = int(xfs[style_id].attrib['fillId'])
                    color = fills[fill_id].find('m:patternFill/m:fgColor', ns)
                    return color.attrib.get('rgb', '') if color is not None else ''
                red = '00F8696B'
                self.assertTrue(fill_at('xl/worksheets/sheet1.xml', 'A1').endswith('F8696B'))
                self.assertFalse(fill_at('xl/worksheets/sheet1.xml', 'B2').endswith('F8696B'))
                self.assertTrue(fill_at('xl/worksheets/sheet2.xml', 'E2').endswith('F8696B'))
                self.assertTrue(fill_at('xl/worksheets/sheet3.xml', 'H2').endswith('F8696B'))
                self.assertTrue(fill_at('xl/worksheets/sheet4.xml', 'B2').endswith('F8696B'))


if __name__ == '__main__':
    unittest.main()
