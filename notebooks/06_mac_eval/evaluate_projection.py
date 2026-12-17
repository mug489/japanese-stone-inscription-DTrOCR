from pathlib import Path
import argparse, json, time, hashlib, platform, sys, os
import numpy as np, pandas as pd, cv2
import projection_detector as detector
import synth, rawprep
ROOT=Path(__file__).resolve().parent
synth.STRIP_H,synth.STRIP_W=64,256
synth.LOG_STROKE=True
cv2.setNumThreads(2)

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_manifest(path, photos):
    d=pd.read_csv(path,keep_default_na=False); assert len(d)==32 and d.key.is_unique and d.n_truth.sum()==4569
    assert all(d.truth.str.len()==d.n_truth), 'truth length mismatch'
    paths={}
    for p in photos.rglob('*'):
        if p.is_file():paths.setdefault(p.name.casefold(),[]).append(p)
    missing=[];out=[]
    for r in d.itertuples(index=False):
        if not r.image_path:missing.append(f'{r.key}: enter the high-resolution filename in manifest.csv');continue
        p=photos/r.image_path
        if not p.is_file():
            hits=paths.get(Path(r.image_path).name.casefold(),[])
            if len(hits)==1:p=hits[0]
            else:missing.append(f'{r.key}: {r.image_path} ({len(hits)} matches)');continue
        if r.input_type not in ('raw','clahe'):raise ValueError(r.input_type)
        out.append((r,p))
    if missing:raise SystemExit('Missing or ambiguous photographs\n'+'\n'.join(missing))
    if len({p.resolve() for r,p in out})!=32:raise SystemExit('Multiple monument IDs refer to the same image.')
    return out

def prepare(r,p):
    if r.input_type=='raw':
        g,_,_=rawprep.prep_raw(str(p),2000,4032)
        if g is None:raise ValueError(f'cannot read {p}')
        # Original notebook writes JPEG quality 88 and rereads it for evaluation.
        ok,b=cv2.imencode('.jpg',g,[cv2.IMWRITE_JPEG_QUALITY,88]);assert ok
        g=cv2.imdecode(b,cv2.IMREAD_GRAYSCALE)
    else:g=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if g is None:raise ValueError(f'cannot read {p}')
    return g

def make_inputs(g,units,method):
    strips=[];records=[]
    for u in units:
        x,y,X,Y=u['box'];crop=g[y:Y,x:X]
        if not crop.size or (method=='char' and min(crop.shape)<4):continue
        sm=synth.stroke_map_rect(crop,cell=96,k=15,clean=True)
        strips.append(synth.to_strip(sm, n_cells=1) if method=='char' else synth.to_strip(sm))
        records.append(dict(col=int(u['col']),pos=int(u.get('chunk',u.get('idx',0))),box=[int(v) for v in u['box']],kind=u['kind']))
    return np.stack(strips) if strips else np.empty((0,64,256),np.uint8),records

# normalization/edit/LCS functions copied from original notebook
import unicodedata
DROP = set('／/|｜ 　\t\n\r、。，．,.・:：;；!！?？「」『』（）()［］[]【】〈〉《》〔〕"\'“”‘’-－ー〜～…‥〓')
def norm(s):
    s = unicodedata.normalize('NFKC', str(s or ''))
    return ''.join(c for c in s if c not in DROP and not c.isspace())
def ed(a, b):          # Compute edit distance a row at a time with NumPy
    if not a: return len(b)
    if not b: return len(a)
    bb = np.array([ord(c) for c in b]); prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        tmp = np.minimum(prev[1:] + 1, prev[:-1] + (bb != ord(ca)))
        cur = np.concatenate([[i], tmp]); j = np.arange(len(b) + 1)
        prev = np.minimum.accumulate(cur - j) + j
    return int(prev[-1])
def lcs(a, b):         # Count ordered matches with the longest common subsequence
    if not a or not b: return 0
    bb = np.array([ord(c) for c in b]); prev = np.zeros(len(b) + 1, int)
    for ca in a:
        cur = np.concatenate([[0], np.maximum(prev[1:], prev[:-1] + (bb == ord(ca)))])
        prev = np.maximum.accumulate(cur)
    return int(prev[-1])
def bag(a, b):         # Count unordered matches by multiset intersection
    from collections import Counter
    return sum((Counter(a) & Counter(b)).values())


def score(records,r,variant,method,secs):
    rows=[]
    for which in ('all','high_conf'):
        pred=norm(''.join(u['reading'] for u in sorted(records,key=lambda u:(u['col'],u['pos'])) if which=='all' or u['conf']>=-.5))
        truth=r.truth
        rows.append(dict(key=r.key,script=r.script,variant=variant,method=method,which=which,n_truth=len(truth),n_pred=len(pred),edit=ed(pred,truth),lcs=lcs(pred,truth),pred=pred,truth=truth,seconds=secs))
    return rows

def main():
    a=argparse.ArgumentParser();a.add_argument('--model',type=Path);a.add_argument('--photos',type=Path,required=True);a.add_argument('--manifest',type=Path,default=ROOT/'manifest.csv');a.add_argument('--out',type=Path,default=ROOT/'results');a.add_argument('--device',choices=['mps','cpu'],default='mps');a.add_argument('--batch',type=int,default=4);a.add_argument('--limit',type=int);a.add_argument('--check',action='store_true');a.add_argument('--tokenizer',default='rinna/japanese-gpt2-small');a.add_argument('--slow',action='store_true');a.add_argument('--reference',type=Path,default=ROOT/'final_results'/'run_info.json');args=a.parse_args()
    if args.batch<1 or args.limit is not None and not 1<=args.limit<=32:a.error('invalid batch/limit')
    rows=load_manifest(args.manifest,args.photos)
    print('Manifest: 32 photos, 4569 characters')
    if args.check:return
    if not args.model or not args.model.is_file():a.error('--model must be local GPT-2 v10 checkpoint')
    import torch,ocr
    if args.device=='mps' and not torch.backends.mps.is_available():raise SystemExit('MPS unavailable. Check macOS/PyTorch/Apple Silicon; use --device cpu only if intended.')
    args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()):raise SystemExit('Output directory not empty; use a new --out to avoid mixing experiments.')
    meta=dict(model=str(args.model),model_sha256=digest(args.model),manifest_sha256=digest(args.manifest),torch=torch.__version__,opencv=cv2.__version__,python=sys.version,platform=platform.platform(),device=args.device,batch=args.batch,limit=args.limit,tokenizer=args.tokenizer,precision='float32',generator='slow' if args.slow else 'fast',variants={'A':'projection v1','B':'projection v1 + log','C':'projection v1 + gap split'},photos=[dict(key=r.key,path=str(p),sha256=digest(p)) for r,p in rows])
    ref=json.loads(args.reference.read_text())
    for field in ('model_sha256','manifest_sha256','device','batch','tokenizer','precision','generator','torch','opencv','python','platform'):
        if meta[field]!=ref[field]:raise SystemExit(f'GPU01 mismatch: {field}')
    if [(x['key'],x['sha256']) for x in meta['photos']] != [(x['key'],x['sha256']) for x in ref['photos']]:raise SystemExit('GPU01 photo mismatch')
    if ref.get('limit') is not None:raise SystemExit('Reference must be the full GPU01 run')
    meta['reference_sha256']=digest(args.reference)
    print('GPU01 input/settings verification: OK',flush=True)
    (args.out/'run_info.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    ocr.load(str(args.model),args.device,args.tokenizer);gen=ocr.generate_slow if args.slow else ocr.generate_fast
    scores=[];verified=args.slow
    for r,p in rows[:args.limit]:
        g=prepare(r,p)
        for variant in ('A','B','C'):
            start=time.perf_counter();boxes,units=detector.detect(g,variant);dt=time.perf_counter()-start
            results={}
            for method in ('char','chunk'):
                start=time.perf_counter();strips,records=make_inputs(g,units[method],method)
                if len(strips) and not verified:
                    n=min(4,len(strips));slow,_=ocr.generate_slow(strips[:n],bs=min(args.batch,n));fast,_=ocr.generate_fast(strips[:n],bs=min(args.batch,n))
                    if slow!=fast:raise SystemExit('Fast/slow text mismatch: rerun all conditions with --slow and fresh --out')
                    verified=True
                if len(strips):
                    preds,confs=gen(strips,bs=args.batch)
                    for u,pr,cf in zip(records,preds,confs):u.update(reading=pr,conf=round(float(cf),3))
                elapsed=time.perf_counter()-start; scores.extend(score(records,r,variant,method,elapsed));results[method]=records
            (args.out/f'{r.key}_{variant}.json').write_text(json.dumps(dict(key=r.key,variant=variant,boxes=boxes,units=results,detect_seconds=dt),ensure_ascii=False))
            df=pd.DataFrame(scores);df.to_csv(args.out/'scores_per_photo.csv',index=False,encoding='utf-8-sig')
            print(r.key,variant,'columns',len(boxes),'detection seconds',round(dt,1),flush=True)
    s=df.groupby(['variant','method','which'],as_index=False).agg(photos=('key','size'),n_truth=('n_truth','sum'),n_pred=('n_pred','sum'),edit=('edit','sum'),lcs=('lcs','sum'),seconds=('seconds','sum'))
    s['recall']=s.lcs/s.n_truth;s['precision']=s.lcs/s.n_pred.replace(0,np.nan);s['f1']=2*s.lcs/(s.n_truth+s.n_pred);s['cer']=s.edit/s.n_truth
    s.to_csv(args.out/'summary.csv',index=False,encoding='utf-8-sig');print(s.to_string(index=False));print('COMPLETE',len(rows[:args.limit]),'photos')
if __name__=='__main__':main()
