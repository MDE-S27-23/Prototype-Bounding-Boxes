"""Local wall-centre lattice, retaining perspective-induced line slope.

Each vertical wall is sampled separately within individual cell ROWS, and
horizontal walls within individual cell COLUMNS. A robust straight-line fit
then tracks the physical divider across the image. It is deliberately not
assumed that dividers are at a single x or y at all positions.
"""
import cv2
import numpy as np


def _smooth(profile, width):
    k = max(3, int(round(width))) | 1
    return cv2.GaussianBlur(profile[None].astype(np.float32), (k, 1), 0)[0]


def _wall_center(profile, predicted, pitch):
    """Return a local midpoint between both ridge edges or None."""
    count = len(profile)
    radius = max(4, round(pitch * .23))
    mid = int(round(predicted))
    lo, hi = max(1, mid-radius), min(count-1,mid+radius+1)
    if hi-lo < 5:
        return None
    p = _smooth(profile, pitch * .035)
    search = p[lo:hi]
    peak = lo + int(np.argmax(search))
    baseline = float(np.percentile(p[max(0,mid-round(.42*pitch)):min(count,mid+round(.42*pitch)+1)],25))
    contrast = float(p[peak])-baseline
    if contrast < 6.0:
        return None
    threshold = baseline + .48 * contrast
    left, right = peak,peak
    while left > 0 and p[left-1] >= threshold:
        left -= 1
    while right < count-1 and p[right+1] >= threshold:
        right += 1
    width = right-left+1
    if width < max(2,round(.018*pitch)) or width > .37*pitch:
        return None
    center = (left+right)/2
    if abs(center-predicted) > .23*pitch:
        return None
    return float(center), contrast


def _fit_offsets(samples, line, dimension, pitch):
    """Fit center coordinate = intercept + slope*(other_axis - center)."""
    if len(samples) < 4:
        return float(line), None, len(samples)
    positions = np.asarray([p for p,v,s in samples],dtype=float)
    offsets = np.asarray([v-line for p,v,s in samples],dtype=float)
    weights = np.asarray([min(18.,s) for p,v,s in samples],dtype=float)
    if np.ptp(positions) < .42*dimension:
        return float(line),None,len(samples)
    center = dimension/2
    good=np.ones(len(positions),bool)
    for _ in range(3):
        if np.count_nonzero(good)<4: break
        slope,intercept=np.polyfit(positions[good]-center,offsets[good],1,w=np.sqrt(weights[good]))
        residual=offsets-(slope*(positions-center)+intercept)
        tolerance=max(2.5,.052*pitch)
        update=(np.abs(residual)<=tolerance)
        if np.array_equal(update,good):break
        if np.count_nonzero(update)<4: break
        good=update
    if np.count_nonzero(good)<4: return float(line),None,len(samples)
    slope,intercept=np.polyfit(positions[good]-center,offsets[good],1,w=np.sqrt(weights[good]))
    # A divider must not move far enough to change its cell assignment.
    max_span=abs(float(slope))*dimension/2
    if abs(intercept)+max_span > .32*pitch:
        return float(line),None,int(np.count_nonzero(good))
    return float(line+intercept), float(slope), int(np.count_nonzero(good))


def _sample_axis(gray, lines, cross_lines, axis):
    h,w=gray.shape
    n=len(lines)
    other_dim = h if axis=='x' else w
    pitch=float(np.median(np.diff(lines)))
    # In the centre of each perpendicular CELL there are no junctions, so
    # the divider's whole bright ridge is easier to see than at crossings.
    sample_positions=[]
    for a,b in zip(cross_lines[:-1],cross_lines[1:]):
        mid=(a+b)/2
        if .06*other_dim <= mid <= .94*other_dim:
            sample_positions.append(float(mid))
    fitted=[]
    supports=[]
    for i,line in enumerate(lines):
        samples=[]
        for pos in sample_positions:
            band=max(3,round(float(np.median(np.diff(cross_lines)))*.14))
            lo=max(0,int(pos)-band)
            hi=min(other_dim,int(pos)+band+1)
            if hi-lo < 4: continue
            patch=gray[lo:hi,:] if axis=='x' else gray[:,lo:hi]
            profile=np.median(patch,axis=0 if axis=='x' else 1)
            result=_wall_center(profile,float(line),pitch)
            if result is not None:
                coordinate,strength=result
                samples.append((pos,coordinate,strength))
        intercept,slope,support=_fit_offsets(samples,line,other_dim,pitch)
        fitted.append((intercept,slope))
        supports.append(support)
    # Extrapolated outer lines have no visible wall: inherit the *slope* of
    # adjacent dividers, but retain their original spacing/intercept.
    known=[i for i,pair in enumerate(fitted) if pair[1] is not None]
    for i in range(n):
        intercept,slope=fitted[i]
        if slope is None:
            if known:
                j=min(known,key=lambda k:abs(k-i))
                fitted[i]=(float(lines[i])+(fitted[j][0]-float(lines[j])),fitted[j][1])
            else:
                fitted[i]=(float(lines[i]),0.)
    return np.asarray(fitted,dtype=float),supports


def refine_mesh(image, x_lines, y_lines):
    """Return (rows+1, cols+1, 2) grid corners, or None if not supported."""
    x=np.asarray(x_lines,dtype=float)
    y=np.asarray(y_lines,dtype=float)
    if len(x)<5 or len(y)<5:
        return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    h,w=gray.shape
    vert,sv=_sample_axis(gray,x,y,'x')
    horiz,sh=_sample_axis(gray,y,x,'y')
    if sum(s>=4 for s in sv)<max(3, int(.45*len(x))) and sum(s>=4 for s in sh)<max(3,int(.45*len(y))):
        return None
    mesh=np.empty((len(y),len(x),2),dtype=np.float32)
    for j in range(len(y)):
        ybase,yslope=horiz[j]
        for i in range(len(x)):
            xbase,xslope=vert[i]
            # Intersect x=xbase+xslope*(y-h/2) and y=ybase+yslope*(x-w/2)
            det=1.-xslope*yslope
            if abs(det)<.8:
                return None
            xi=(xbase+xslope*(ybase-h/2-yslope*w/2))/det
            yi=ybase+yslope*(xi-w/2)
            mesh[j,i]=(xi,yi)
    # A valid mesh must not fold over itself or collapse adjacent cells.
    dx=np.diff(mesh[:,:,0],axis=1)
    dy=np.diff(mesh[:,:,1],axis=0)
    if (np.min(dx)<.55*np.median(np.diff(x)) or
        np.min(dy)<.55*np.median(np.diff(y)) or
        np.max(np.abs(np.diff(mesh[:,:,1],axis=1)))>.4*np.median(np.diff(y)) or
        np.max(np.abs(np.diff(mesh[:,:,0],axis=0)))>.4*np.median(np.diff(x))):
        return None
    return mesh


def scale_mesh(mesh, preview_shape, full_shape):
    ph,pw=preview_shape[:2]
    fh,fw=full_shape[:2]
    scaled=np.asarray(mesh,dtype=np.float32).copy()
    scaled[:,:,0]*=fw/pw
    scaled[:,:,1]*=fh/ph
    return scaled
