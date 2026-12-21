import pandas as pd
import sys
from pathlib import Path
def aggregate(x):
    n,m,l=x.n_truth.sum(),x.n_pred.sum(),x.lcs.sum()
    return [len(x),n,m,l,x.edit.sum(),l/n,l/max(m,1),2*l/(n+m),(2*x.lcs/(x.n_truth+x.n_pred)).mean(),x.edit.sum()/n,(x.edit==0).mean(),(x.lcs==0).sum()]
def main(path):
    d=pd.read_csv(path,keep_default_na=False)
    keys=['model','variant','method','which']
    assert len(d)==1088 and not d.duplicated(keys+['key']).any()
    assert d.key.nunique()==68 and d.groupby('key').truth.nunique().max()==1
    assert (d.truth.str.len()==d.n_truth).all() and (d.pred.str.len()==d.n_pred).all()
    excluded=d[d.key=='IMG_9730']
    assert len(excluded)==16 and (excluded.n_truth==745).all()
    d=d[d.key!='IMG_9730'].copy()
    assert d.groupby(keys).size().eq(67).all() and d.groupby(keys).n_truth.sum().eq(6391).all()
    d=d.replace({'variant':{'改良版':'improved','標準':'standard'},'method':{'1字ずつ':'single','かたまり':'chunk'},'which':{'全部':'all','確信度高':'high'},'script':{'楷書':'regular','混在':'mixed'},'set':{'これまでの32枚':'original32','追加した写真':'additional35'}})
    metrics='photos reference predicted lcs edits recall precision micro_f1 macro_f1 cer exact_match zero_lcs'.split()
    for by in ['', 'script','set']:
        cols=keys+([by] if by else [])
        rows=[[*k,*aggregate(x)] for k,x in d.groupby(cols)]
        pd.DataFrame(rows,columns=cols+metrics).to_csv(('by_'+by if by else 'summary')+'.csv',index=False,float_format='%.9f')
if __name__=='__main__': main(sys.argv[1])
