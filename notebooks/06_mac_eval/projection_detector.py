"""GPU02: projection-only column detection; reuse GPU01 OCR geometry."""
import cv2
import numpy as np
import realread as rr
import segment as seg
from detector import rects, units_for


def split_columns(res, bw):
    s, shape, cols, k = res
    out = []
    for q, x0, x1, info, kind in cols:
        w = x1-x0
        if kind == '楷書型':
            y0,y1 = min(b[1] for b in info),max(b[3] for b in info)
        else:
            y0,y1 = info[:2]
        prof = bw[y0:y1,x0:x1].mean(axis=1)
        gaps = [(a,b) for a,b in seg.runs(prof < .1)
                if a>0 and b<len(prof) and b-a>=w]
        if not gaps:
            out.append((q,x0,x1,info,kind)); continue
        for a,b in zip([0]+[b for a,b in gaps],[a for a,b in gaps]+[len(prof)]):
            if b-a < .75*w or (prof[a:b]>=.1).mean()<.5: continue
            lo,hi=y0+a,y0+b
            if kind=='楷書型':
                subset=[box for box in info if lo <= (box[1]+box[3])/2 < hi]
                if subset: out.append((q,x0,x1,subset,kind))
            else:
                out.append((q,x0,x1,(lo,hi,info[2]),kind))
    out.sort(key=lambda c:(-c[1], min(b[1] for b in c[3]) if c[4]=='楷書型' else c[3][0]))
    return s,shape,out,k


def detect(g, variant):
    if variant not in ('A','B','C'): raise ValueError(variant)
    rr.POLARITY_SEARCH=False
    seg.LOG_STROKE=variant=='B'
    res=rr._detect_columns_v1(g,work_w=900,q_min=.25)
    if variant=='C' and res[2]:
        s,shape,cols,k=res
        z=cv2.resize(g,(shape[1],shape[0]),interpolation=cv2.INTER_AREA)
        bw=seg.binarize(seg.stroke_map_big(z,k),min_area=max(12,k*2))
        _,lab,st,_=cv2.connectedComponentsWithStats(bw,connectivity=8)
        bad=(np.maximum(st[:,2],st[:,3])>.5*max(z.shape))|(st[:,cv2.CC_STAT_AREA]>.08*z.size)
        bad[0]=True
        bw=(~bad[lab] & (lab>0)).astype(np.uint8)
        res=split_columns(res,bw)
    return rects(res),units_for(g,res)
