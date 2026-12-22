"""Exact leave-many-out diagnostic for the already specified unit-weight lists.
All models and documents stay fixed. This is a post hoc sensitivity analysis.
"""
from pathlib import Path
import csv,sys
import numpy as np
from rank_report import example

TASKS=('stack','fiqa','scifact','arguana')
UNIT=2520

def columns(folder,task):
    if task=='stack':
        with np.load(folder/'ir_stack.npz',allow_pickle=False) as z:p=z['indptr']
        with np.load(folder/'ir_modern.npz',allow_pickle=False) as z:
            names=list(z['names'])
            x=z['scores'][:,[names.index('mini'),names.index('BM25')],0]
        for i,j in zip(p,p[1:]):yield x[i:j],0
    else:
        with np.load(folder/f'ext_{task}.npz',allow_pickle=False) as z:
            x=z['scores'];hit=z['docs']==z['relevant'][:,None]
        for block,b in zip(x,hit):
            pos=np.flatnonzero(b)
            assert len(pos)<=1
            yield block,int(pos[0]) if len(pos) else -1

def endpoints(x,t):
    """Raw independent extrema in multiples of 1/2520 for cutoff 10."""
    rr=lambda r:UNIT//r if r<=10 else 0
    if t==-1:return [[0,0],[0,0]]
    def bounds(a):
        v=a[t]
        return np.array([rr(np.count_nonzero(a>=v)),rr(1+np.count_nonzero(a>v))])
    a=bounds(x[:,0]);b=bounds(x[:,1])[::-1]
    return [a-b,a*(x[t,0]>0)-b*(x[t,1]>0)]

def assess(folder,task,verbose=True):
    recorded=example(folder,task=task,omissions=True)
    r=recorded['independent']
    raw=list(columns(folder,task))
    n=len(raw)
    assert recorded['queries']==n and recorded['absent_targets']==sum(t<0 for x,t in raw)
    val=np.array([endpoints(x,t) for x,t in raw],dtype='i8')
    rows=[]
    for j,code in enumerate(('unfiltered','mask_nonpositive')):
        ref=r[code]
        lo,hi=val[:,j].sum(0)
        assert ref['low']==int(lo)/(n*UNIT) and ref['high']==int(hi)/(n*UNIT)
        if lo>0:keep=val[:,j,0];sign=1
        elif hi<0:keep=-val[:,j,1];sign=-1
        else:keep=None;sign=0
        if sign:
            # Add the smallest lower margins first. A nonpositive partial sum
            # gives a feasible reduced benchmark. Keep the largest such subset.
            order=np.argsort(keep,kind='stable')
            cum=np.cumsum(keep[order])
            valid=np.flatnonzero(cum<=0)
            cuts=n-int(valid[-1])-1 if len(valid) else None
            if cuts is not None:
                assert cuts>=1 and n>cuts
                assert cum[n-cuts-1]<=0 and cum[n-cuts]>0
        else:cuts=0
        assert cuts==ref['min_deletions_to_lose_sign']
        rows.append(dict(task=task,queries=n,absent=recorded['absent_targets'],policy=code,
                  lower_units=int(lo),upper_units=int(hi),denominator=UNIT*n,
                  low=ref['low'],high=ref['high'],winner=ref['winner'],min_deletions=cuts))
    if verbose:print(task,'minimum omissions removing each sign',*[r['min_deletions'] for r in rows])
    return rows

def report(folder,stack,verbose=True):
    return [v for tag in TASKS for v in assess(stack if tag=='stack' else folder,tag,verbose)]

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    base=Path(__file__).resolve().parent
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else base
    stack=Path(sys.argv[2]) if len(sys.argv)>2 else base
    rows=report(folder,stack)
    with open('deletion.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
