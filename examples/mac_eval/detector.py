import cv2,numpy as np, inspect
import realread as rr, segment as seg
from types import SimpleNamespace
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersection(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):return intersection(a,b)/max(1e-9,area(a)+area(b)-intersection(a,b))
def overlap(a,b):return intersection(a,b)/max(1e-9,min(area(a),area(b)))

old=SimpleNamespace(iou=iou,overlap=overlap)
def rects(res):
 s,_,cols,_=res;out=[]
 for q,x0,x1,info,kind in cols:
  y0,y1=(min(b[1] for b in info),max(b[3] for b in info)) if kind=='楷書型' else info[:2];out.append([float(x0/s),float(y0/s),float(x1/s),float(y1/s)])
 return out
def mask_for(g):
 s,shape,cols,k=rr._detect_columns_v1(g,work_w=900)
 z=cv2.resize(g,(shape[1],shape[0]),interpolation=cv2.INTER_AREA)
 bw=seg.binarize(seg.stroke_map_big(z,k),min_area=max(12,k*2))
 _,lab,st,_=cv2.connectedComponentsWithStats(bw,connectivity=8)
 bad=(np.maximum(st[:,2],st[:,3])>.5*max(z.shape))|(st[:,cv2.CC_STAT_AREA]>.08*z.size);bad[0]=True
 return (~bad[lab] & (lab>0)).astype(np.uint8),s,rects((s,shape,cols,k))

def split(bw,s,p,mode,gap,dens):
 x0,y0,x1,y1=[int(round(v*s)) for v in p];w=x1-x0
 if w<=0 or y1<=y0:return [p]
 prof=bw[y0:y1,x0:x1].mean(1)
 gaps=[(a,b) for a,b in seg.runs(prof<dens) if a>0 and b<len(prof) and b-a>=gap*w]
 if not gaps:return [p]
 if mode=='reject':return []
 return [[p[0],(y0+a)/s,p[2],(y0+b)/s] for a,b in zip([0]+[b for a,b in gaps],[a for a,b in gaps]+[len(prof)]) if b-a>=.75*w and (mode!='quality' or (prof[a:b]>=dens).mean()>=.5)]

def apply(v2,v1,equal,bw,s,mode,gap,dens):
 out=list(v2)
 for p in v1:
  if not any(old.iou(p,q)>=.5 for q in equal):continue
  for q in split(bw,s,p,mode,gap,dens):
   if not any(old.overlap(q,r)>=.2 for r in out):out.append(q)
 return out

SCALES=(16,22,30,42,58,80,110)
def candidates(g):
 out=[]; H,W=g.shape
 for s in SCALES:
  k=rr._odd(max(5,.45*s)); gg=cv2.GaussianBlur(g,(0,0),max(1.,rr.BLUR*s)); se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
  for pol in rr.POLS:
   raw=cv2.GaussianBlur(cv2.morphologyEx(gg,cv2.MORPH_BLACKHAT if pol=='dark' else cv2.MORPH_TOPHAT,se).astype(np.float32),(0,0),1)
   lo,hi=np.percentile(raw,[50,99.5]);bw=rr.binarize(np.clip((raw-lo)/(hi-lo+1e-6),0,1),min_area=max(4,int(.004*s*s)))
   for x,y,X,Y in rr._strips(bw,s):
    w=X-x;hh=Y-y
    if not (.55*s<=w<=1.5*s and .6*w<=hh<=2.8*w and .55*s<=hh<=2.7*s):continue
    d=float(bw[y:Y,x:X].mean())
    if d<.09 or d>.8:continue
    m=max(2,round(.2*s)); bands=[bw[y:Y,max(0,x-m):x],bw[y:Y,X:min(W,X+m)],bw[max(0,y-m):y,x:X],bw[Y:min(H,Y+m),x:X]]
    if any(not t.size for t in bands):continue
    side=max(float(t.mean()) for t in bands)/d
    contrast=float(np.percentile(raw[y:Y,x:X],90)-np.median(raw[y:Y,x:X]))
    if side>.5 or contrast<8:continue
    out.append(dict(box=[int(x),int(y),int(X),int(Y)],scale=s,pol=pol,side=side,contrast=contrast,density=d))
 return out

def combine(base,cs,side,contrast,support):
 valid=[p for p in cs if p['side']<=side and p['contrast']>=contrast];ranked=[]
 for p in valid:
  n=len({q['scale'] for q in valid if q['pol']==p['pol'] and old.iou(p['box'],q['box'])>=.5})
  if n>=support:ranked.append((n,p))
 ranked.sort(key=lambda x:(-x[0],-x[1]['contrast'],x[1]['side'],x[1]['box']))
 out=list(base)
 for _,p in ranked:
  if not any(old.overlap(p['box'],q)>=.2 for q in out):out.append(p['box'])
 return out


_orig_stroke=rr._stroke
_ns=dict(vars(rr))
exec(inspect.getsource(_orig_stroke).replace('    se = cv2.getStructuringElement','    gg = np.log(gg.astype(np.float32) + 4)\n    se = cv2.getStructuringElement'),_ns)
_log_stroke=_ns['_stroke']

def units_for(g,res):
    original=rr.detect_columns
    try:
        rr.detect_columns=lambda *a,**k:res
        return {'chunk':rr.find_stele_columns(g,max_chars=4),'char':rr.find_stele_chars(g)}
    finally:rr.detect_columns=original

def detect(g,variant):
    rr.POLARITY_SEARCH=False; seg.LOG_STROKE=variant=='C';rr._stroke=_log_stroke if variant=='C' else _orig_stroke;rr.SIDE_RATIO=.5 if variant=='A' else .15
    res=rr.detect_columns_v2(g);base=rects(res); result=units_for(g,res)
    final=base
    if variant!='A':
        bw,s,v1=mask_for(g);equal=rects(rr._detect_columns_v1(g,work_w=480));p16=apply(base,v1,equal,bw,s,'quality',1.,.1);final=combine(p16,candidates(g),.15,8,2)
        # Preserve original v2 character/chunk geometry. New candidates get a local projection and the existing valley split.
        H,W=g.shape;extra=[]
        for x,y,X,Y in final[len(base):]:
            x,y=max(0,int(np.floor(x))),max(0,int(np.floor(y)));X,Y=min(W,int(np.ceil(X))),min(H,int(np.ceil(Y)))
            if X<=x or Y<=y: continue
            crop=g[y:Y,x:X];k=15
            small=cv2.resize(crop,(96,max(1,round((Y-y)*96/(X-x)))),interpolation=cv2.INTER_AREA)
            mask=seg.binarize(seg.stroke_map_big(small,k),min_area=30)
            profile=np.zeros(H,np.float32);profile[y:Y]=np.interp(np.arange(Y-y),np.linspace(0,Y-y-1,len(mask)),mask.sum(1))
            extra.append((1.,x,X,(y,Y,profile),'続け書き型'))
        more=units_for(g,(1.,g.shape,extra,None))
        for meth,rs in more.items():
            for r in rs:r['col']+=len(base)
            result[meth].extend(rs)
    # right-to-left column centre, top-to-bottom tie; A preserves original order exactly
    if variant!='A':
        order=sorted(range(len(final)),key=lambda i:(-(final[i][0]+final[i][2])/2,final[i][1]))
        rank={i:j for j,i in enumerate(order)}
        for rs in result.values():
            for r in rs:r['col']=rank[r['col']]
            rs.sort(key=lambda r:(r['col'],r.get('chunk',r.get('idx',0))))
    return final,result
