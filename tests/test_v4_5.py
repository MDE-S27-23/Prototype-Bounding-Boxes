"""Regression tests for label-as-empty, green/yellow/red, and soil rejection."""
import tempfile
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from leaf_analysis import _stake_occupied_cell, _accepted_plant_mask
from models import CellResult, GridInfo
from visualization import draw_grid_overlay
from excel_export import export_excel


def _fill_color(z, cell_ref):
    ns={'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    ws=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    styles=ET.fromstring(z.read('xl/styles.xml'))
    cell=ws.find(f'.//m:c[@r="{cell_ref}"]',ns)
    xfs=styles.find('m:cellXfs',ns)
    fills=styles.find('m:fills',ns)
    idx=int(xfs[int(cell.attrib.get('s','0'))].attrib['fillId'])
    return fills[idx].find('m:patternFill/m:fgColor',ns).attrib.get('rgb','')


def test_stake_occupied_is_not_plant():
    roi=np.full((144,144,3),(28,35,27),np.uint8)
    cv2.rectangle(roi,(30,4),(85,141),(232,231,229),-1)
    # Neutral white synthetic label is large and spatially coherent.
    assert _stake_occupied_cell(roi)
    pale=np.full((144,144,3),(30,35,25),np.uint8)
    cv2.ellipse(pale,(65,65),(31,16),30,0,360,(150,200,149),-1)
    assert not _stake_occupied_cell(pale)


def test_dark_green_soil_rejected_but_leaf_kept():
    roi=np.full((120,120,3),(25,32,24),np.uint8)
    candidate=np.zeros((120,120),np.uint8)
    cv2.ellipse(candidate,(58,60),(24,13),10,0,360,255,-1)
    roi[candidate>0]=(28,39,27)
    rejected=_accepted_plant_mask(candidate,None,roi)
    assert cv2.countNonZero(rejected)==0
    roi[candidate>0]=(70,145,75)
    accepted=_accepted_plant_mask(candidate,None,roi)
    assert cv2.countNonZero(accepted)==cv2.countNonZero(candidate)


def test_three_cell_colors_with_yellow_stake_and_red_review():
    grid=GridInfo([0,80,160,240,320],[0,80],80,80,.3,.3)
    cells=[
        CellResult(1,1,'A1',(0,0,80,80),'SEEDLING',quality_flag='OK'),
        CellResult(1,2,'B1',(80,0,160,80),'NO_SEEDLING',quality_flag='OK'),
        CellResult(1,3,'C1',(160,0,240,80),'SEEDLING',quality_flag='REVIEW_FRAGMENTED_FOLIAGE'),
        CellResult(1,4,'D1',(240,0,320,80),'NO_SEEDLING',quality_flag='STAKE_OCCUPIED'),
    ]
    im=np.full((80,320,3),55,np.uint8)
    overlay=draw_grid_overlay(im,grid,cells)
    green=overlay[35,30];yellow=overlay[35,110];red=overlay[35,190];stake=overlay[35,270]
    assert int(green[1])>int(green[2]) and int(green[1])>int(green[0])
    assert int(yellow[1])>int(yellow[0]) and int(yellow[2])>int(yellow[0])
    assert int(red[2])>int(red[1]) and int(red[2])>int(red[0])
    assert int(stake[1])>int(stake[0]) and int(stake[2])>int(stake[0])
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'test.xlsx'
        export_excel(f,'test.jpg',grid,cells)
        with zipfile.ZipFile(f) as z:
            assert _fill_color(z,'A1').endswith('C6E0B4')
            assert _fill_color(z,'B1').endswith('FFE699')
            assert _fill_color(z,'C1').endswith('F8696B')
            assert _fill_color(z,'D1').endswith('FFE699')


def test_dark_soil_not_flagged_as_stake():
    roi=np.full((160,160,3),(35,40,35),np.uint8)
    for y in range(8,160,17):
        for x in range(8,160,16):
            cv2.circle(roi,(x,y),3,(190,190,185),-1)
    assert not _stake_occupied_cell(roi)


import unittest
class V45Tests(unittest.TestCase):
    def test_stake_classifier(self):
        test_stake_occupied_is_not_plant()
    def test_soil_rejection(self):
        test_dark_green_soil_rejected_but_leaf_kept()
    def test_tricolor_cells_and_xlsx(self):
        test_three_cell_colors_with_yellow_stake_and_red_review()
    def test_soil_white_specks_not_stake(self):
        test_dark_soil_not_flagged_as_stake()
    def test_review_overrides_empty_except_stake(self):
        grid=GridInfo([0,80,160],[0,80],80,80,.3,.3)
        c=[CellResult(1,1,'A1',(0,0,80,80),'NO_SEEDLING',quality_flag='REVIEW_GREEN_CANDIDATES_REJECTED'),
           CellResult(1,2,'B1',(80,0,160,80),'NO_SEEDLING',quality_flag='STAKE_OCCUPIED')]
        im=np.full((80,160,3),55,np.uint8)
        ov=draw_grid_overlay(im,grid,c)
        assert int(ov[35,35,2])>int(ov[35,35,1])  # review is red
        assert int(ov[35,115,1])>int(ov[35,115,0])  # stake yellow
