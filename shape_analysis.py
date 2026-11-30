"""Estimate curved leaf length and perpendicular width from a skeleton.

These are *estimated* 2-D shapes, not verified botanical leaf landmarks.
A split merged component may not correspond to a biological leaf.
"""

import heapq
import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

import config

_NEIGHBORS = [(dy, dx, math.hypot(dx, dy))
              for dy in (-1, 0, 1) for dx in (-1, 0, 1)
              if dx != 0 or dy != 0]


def _longest_skeleton_path(skeleton):
    """Return an approximate longest geodesic path in an 8-neighbor graph."""
    coords = [tuple(map(int, yx)) for yx in np.argwhere(skeleton)]
    if len(coords) < config.MIN_SHAPE_SKELETON_PX:
        return []
    indices = {p: i for i, p in enumerate(coords)}
    neighbors = [[] for _ in coords]
    for i,(y,x) in enumerate(coords):
        for dy,dx,d in _NEIGHBORS:
            j = indices.get((y+dy, x+dx))
            if j is not None:
                neighbors[i].append((j,d))
    endpoints = [i for i, n in enumerate(neighbors) if len(n)==1]
    if len(endpoints)<2:
        return []

    def farthest(start):
        best = [float('inf')] * len(coords)
        previous = [-1] * len(coords)
        best[start] = 0.
        heap = [(0.,start)]
        while heap:
            d,u=heapq.heappop(heap)
            if d>best[u]:
                continue
            for v,step in neighbors[u]:
                candidate=d+step
                if candidate<best[v]-1e-8:
                    best[v]=candidate
                    previous[v]=u
                    heapq.heappush(heap,(candidate,v))
        reachable=[i for i in endpoints if np.isfinite(best[i])]
        if not reachable:
            return start, previous
        return max(reachable,key=lambda i:best[i]),previous

    # Two-sweep diameter approximation; adequate for tree-like leaf skeletons.
    u,_=farthest(endpoints[0])
    v,prev=farthest(u)
    path=[]
    seen=set()
    while v>=0 and v not in seen:
        path.append(coords[v])
        seen.add(v)
        v=prev[v]
    return path[::-1]


def _normal_width_at(region, path, index, sx, sy):
    """Ray trace from skeleton in both physical-perpendicular directions."""
    a=path[max(0,index-3)]
    b=path[min(len(path)-1,index+3)]
    # tangent in mm coordinates
    tx=(b[1]-a[1])*sx
    ty=(b[0]-a[0])*sy
    if math.hypot(tx,ty)<1e-8:
        return 0.
    # Unit physical normal => convert to pixel step components.
    d=math.hypot(tx,ty)
    dx=(-ty/d)/sx
    dy=(tx/d)/sy
    step=0.5 / max(math.hypot(dx,dy),1e-9)
    h,w=region.shape
    origin_y,origin_x=path[index]
    length=[]
    # Count distance until stepping outside accepted binary region.
    for sign in (-1,1):
        t=0.
        max_t=max(h*sy,w*sx)
        while t<=max_t:
            t+=step
            x=round(origin_x+sign*dx*t)
            y=round(origin_y+sign*dy*t)
            if x<0 or x>=w or y<0 or y>=h or region[y,x]==0:
                break
        length.append(max(0.,t-step))
    return sum(length)+min(sx,sy)


def measure_leaf_shape(binary_mask, mm_per_px_x, mm_per_px_y):
    """Return (centerline mm, max perpendicular mm, method) or None.

    The region should be a single leaf instance. Input may be uint8 0/255.
    """
    if cv2.countNonZero(binary_mask)<12:
        return None
    y,x,w,h=cv2.boundingRect(binary_mask)
    local=(binary_mask[y:y+h,x:x+w]>0)
    skel=skeletonize(local)
    path=_longest_skeleton_path(skel)
    if len(path)<4:
        return None
    sx,sy=mm_per_px_x,mm_per_px_y
    length=sum(math.hypot((b[1]-a[1])*sx,(b[0]-a[0])*sy)
               for a,b in zip(path,path[1:]))
    # Measure width across normals at a set of points on the main path.
    indices=np.linspace(0,len(path)-1,min(config.SHAPE_MAX_SAMPLES,len(path)),dtype=int)
    widths=[_normal_width_at(local,path,int(i),sx,sy) for i in indices]
    width=max(widths) if widths else 0.
    if length <= 0 or width <= 0:
        return None
    return float(length),float(width),'SKELETON_PERPENDICULAR'
