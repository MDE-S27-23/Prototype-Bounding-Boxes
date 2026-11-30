"""Human-readable evidence for uncertain tray cells.

These are *review aids*, not automatic corrections. The original photo and
accepted mask are shown together to make missed foliage/soil detections clear.
"""
from pathlib import Path
import csv
import cv2
import numpy as np
import config


def save_review_outputs(out_dir, image, mask, cells, *, max_cells=None):
    out_dir = Path(out_dir)
    review = sorted((c for c in cells if c.quality_flag.startswith('REVIEW')),
                    key=lambda c:(-c.review_priority,c.row,c.column))
    with (out_dir/'review_queue.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['cell','row','column','status','review_priority',
                         'quality','reasons','foliage_mm2','estimated_regions','fragments'])
        for c in review:
            writer.writerow([c.excel_cell,c.row,c.column,c.status,c.review_priority,
                             c.quality_flag,c.quality_reasons,
                             round(c.total_leaf_area_mm2,3),len(c.leaves),c.mask_fragment_count])
    nmax=config.REVIEW_CONTACT_SHEET_MAX_CELLS if max_cells is None else max_cells
    review=review[:max(0,nmax)]
    if not review:
        return 0
    tile_w,tile_h=310,166
    columns=4
    nrows=(len(review)+columns-1)//columns
    board=np.full((nrows*tile_h,columns*tile_w,3),235,np.uint8)
    for idx,c in enumerate(review):
        left,top,right,bottom=c.bounds
        x0,y0=max(0,left),max(0,top)
        x1,y1=min(image.shape[1],right),min(image.shape[0],bottom)
        if x1<=x0 or y1<=y0:
            continue
        roi=image[y0:y1,x0:x1]
        sample_mask=mask[y0:y1,x0:x1]
        h,w=roi.shape[:2]
        inset_size=142
        factor=min(inset_size/w,inset_size/h)
        new_size=(max(1,round(w*factor)),max(1,round(h*factor)))
        thumbnail=cv2.resize(roi,new_size,interpolation=cv2.INTER_AREA)
        m=cv2.resize(sample_mask,new_size,interpolation=cv2.INTER_NEAREST)
        y=idx//columns*tile_h
        x=idx%columns*tile_w
        xx=x+7+(inset_size-thumbnail.shape[1])//2
        yy=y+17+(inset_size-thumbnail.shape[0])//2
        board[yy:yy+thumbnail.shape[0],xx:xx+thumbnail.shape[1]]=thumbnail
        marked=thumbnail.copy()
        # Overlay mask as pink; preserve visible soil beneath it.
        marked[m>0]=(0.45*marked[m>0]+0.55*np.array([190,40,235])).astype(np.uint8)
        xx2=x+156+(inset_size-thumbnail.shape[1])//2
        board[yy:yy+thumbnail.shape[0],xx2:xx2+thumbnail.shape[1]]=marked
        cv2.putText(board,c.excel_cell+'  '+f'{c.total_leaf_area_mm2:.1f} mm2',
                    (x+7,y+13),cv2.FONT_HERSHEY_SIMPLEX,.37,(30,30,30),1,cv2.LINE_AA)
        note=c.quality_reasons.split(';')[0][:26]
        cv2.putText(board,note,(x+155,y+13),cv2.FONT_HERSHEY_SIMPLEX,.33,
                    (75,30,75),1,cv2.LINE_AA)
        cv2.rectangle(board,(x,y),(x+tile_w-1,y+tile_h-1),(180,180,180),1)
    cv2.imwrite(str(out_dir/'review_contact_sheet.jpg'),board,
                [cv2.IMWRITE_JPEG_QUALITY,90])
    return len(review)
