"""Exact finite role reassignment for input-identical candidates.

Call with y[B,m+1], equal[B,m+1]. equal selects positions that are
interchangeable with column zero at the scorer input, including itself.
"""
from pathlib import Path
from dataclasses import dataclass
import csv,sys
import numpy as np
from repair import reciprocal

@dataclass(frozen=True)
class Range:
    fixed:np.ndarray
    uniform:np.ndarray
    minimum:np.ndarray
    maximum:np.ndarray
    size:np.ndarray
    levels_over_two:int
    ceiling:np.ndarray

def identical(y,equal):
    y=np.asarray(y)
    mask=np.asarray(equal)
    if (y.ndim!=2 or y.shape[1]<2 or not len(y) or not np.isfinite(y).all()
        or mask.shape!=y.shape or mask.dtype!=bool or not mask[:,0].all()):
        raise ValueError('one verified target-equivalent group per row required')
    y=y.astype('f8',copy=False)
    k=mask.sum(1)
    fixed=reciprocal(y)
    low=y.min(axis=1,where=mask,initial=np.inf)[:,None]
    high=y.max(axis=1,where=mask,initial=-np.inf)[:,None]
    # Include the target while counting ties, then subtract it once.
    def rr(t):return 2./(1+2*(y>t).sum(1)+(y==t).sum(1))
    minimum=rr(low);maximum=rr(high)
    n=((y==high)&mask).sum(1)
    uniform=(n*maximum+(k-n)*minimum)/k
    extra=np.flatnonzero(((y>low)&(y<high)&mask).any(axis=1))
    for i in extra:
        v=y[i,mask[i]]
        s=np.sort(y[i])
        a=s.searchsorted(v,'left');b=s.searchsorted(v,'right')
        uniform[i]=np.mean(2./(1+2*len(s)-a-b))
    H=np.r_[0.,np.cumsum(1./np.arange(1,y.shape[1]+1))]
    ceiling=H[k]/k
    assert np.all(minimum<=fixed) and np.all(fixed<=maximum)
    assert np.all(uniform<=ceiling+1e-12)
    return Range(fixed,uniform,minimum,maximum,k,len(extra),ceiling)

def detail(name,seed,l,mode,size,y,empty):
    mask=empty&empty[:,:1]
    mask[:,0]=True
    a=identical(y,mask)
    z=a.maximum>a.minimum
    return dict(data=name,seed=seed,start=l,n=len(y),mode=mode,chunk=size,
          fixed=a.fixed.mean(),uniform=a.uniform.mean(),minimum=a.minimum.mean(),
          maximum=a.maximum.mean(),ceiling=a.ceiling.mean(),
          multiple=int((a.size>1).sum()),changed=int(z.sum()),
          advantaged=int((z&(a.fixed>a.uniform+1e-14)).sum()),
          disadvantaged=int((z&(a.fixed<a.uniform-1e-14)).sum()),more_levels=a.levels_over_two)

def write(rows,name,seed):
    if not rows:raise ValueError('empty trace')
    with open(f'roles_{name}_{seed}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def summarize(partial=False):
    import pandas as pd
    g=[]
    edges=pd.read_csv('edge_verify.csv').set_index('data').reference
    caps=pd.read_csv('collision_caps.csv').query("protocol=='strict-past'").set_index('data')
    for tag in ('github','software'):
        for seed in (123,124,125):
            f=Path(f'roles_{tag}_{seed}.csv')
            if partial and not f.exists():continue
            data=pd.read_csv(f)
            assert data.data.eq(tag).all() and data.seed.eq(seed).all()
            scores=pd.read_csv(f'shapes_{tag}_{seed}.csv')
            for (mode,size),a in data.groupby(['mode','chunk'],sort=False):
                b=scores[(scores['mode']==mode)&(scores.chunk==size)]
                assert np.array_equal(a[['n','start','changed']],b[['n','start','broken_rows']])
                np.testing.assert_allclose(a.fixed,b.aligned,atol=2e-12,rtol=0)
                cap=caps.loc[tag]
                assert a.multiple.sum()==cap.forced_ties and a.n.sum()==cap.queries
                values={k:np.average(a[k],weights=a.n) for k in ['fixed','uniform','minimum','maximum','ceiling']}
                totals={k:int(a[k].sum()) for k in ['changed','advantaged','disadvantaged','more_levels']}
                assert abs(values['ceiling']-cap.max_exchangeable_expectation)<2e-12
                g.append(dict(data=tag,seed=seed,mode=mode,chunk=size,queries=a.n.sum(),
                            **values,**totals,advantage=values['fixed']-values['uniform'],
                            edge=edges[tag],straddles=values['minimum']<edges[tag]<values['maximum']))
    if g:
        t=pd.DataFrame(g)
        print(t[['data','seed','mode','chunk','fixed','uniform','minimum','maximum','changed','advantage','straddles']].round(6).to_string(index=False))
        if not partial:
            assert len(g)==24
            t.to_csv('roles_summary.csv',index=False)

def test():
    rng=np.random.default_rng(119)
    for m in (1,2,3,5,33,60):
        x=rng.integers(-3,4,size=(90,m+1))
        h=rng.random(x.shape)>.3;h[:,0]=True
        a=identical(x,h)
        for i in range(len(x)):
            # brute force on every possible role for the target
            rows=[]
            for j in np.flatnonzero(h[i]):
                y=x[i].copy()
                y[[j,0]]=y[[0,j]]
                rows.append(y)
            r=reciprocal(rows)
            np.testing.assert_allclose([r[0],r.min(),r.mean(),r.max()],
                [a.fixed[i],a.minimum[i],a.uniform[i],a.maximum[i]],atol=3e-15,rtol=0)
    y=np.array([[3,2,1],[3,3,3],[0,0,1]],dtype=float)
    a=identical(y,np.ones_like(y,dtype=bool))
    assert abs(a.uniform[0]-a.ceiling[0])<1e-15 and a.uniform[1]==.5
    print('540 groups checked by exhaustive target relabelling, including >2 score levels')
if __name__=='__main__':
    if '--test' in sys.argv:test()
    else:summarize('--partial' in sys.argv)
