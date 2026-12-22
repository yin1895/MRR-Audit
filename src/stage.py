"""Derive lower bounds on upstream positional effects from a scalar and multiplicities.

No per-query output or knowledge of which slots actually broke ties enters infer().
The probe bounds refer to the score-to-mean boundary after input alignment.
"""
import sys,csv
from fractions import Fraction as Q
from pathlib import Path
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Inference:
    min_queries:int
    ceiling:Q
    exchange_ceiling:Q
    min_advantage:Q
    previous:Q
    reachable:Q

def infer(hist,score,eta):
    """hist[k] is the integer number of queries with k interchangeable input slots.
    For a uniform per-query mean. score and eta are the readout and its aggregate error.
    previous, reachable are endpoint MRRs with r-1 and r exceptional queries.
    """
    if not hist or any(int(k)!=k or k<1 or int(n)!=n or n<0 for k,n in hist.items()):
        raise ValueError('invalid multiplicities')
    N=sum(map(int,hist.values()))
    if N<=0 or eta<0:raise ValueError('invalid inputs')
    target=Q(score)-Q(eta)
    if target>1 or Q(score)+Q(eta)<0:raise ValueError('infeasible scalar')
    H=Q(0);C=Q(0);D=Q(0)
    for k in range(1,max(hist)+1):
        H+=Q(1,k)
        n=int(hist.get(k,0))
        if n:
            C+=Q(2*n,(k+1)*N)
            D+=H*Q(n,k*N)
    cost=0;reach=C;previous=C
    # The gain 1-2/(k+1) increases with k. Fill largest classes first.
    for k in sorted(hist,reverse=True):
        if reach>=target or k==1:break
        if not hist[k]:continue
        gain=Q(k-1,(k+1)*N)
        needed=(target-reach)/gain
        use=min(int(hist[k]),-(-needed.numerator//needed.denominator))
        cost+=use;reach+=gain*use;previous=reach-gain
    if reach<target or (cost and previous>=target):
        raise AssertionError('invalid threshold bracket')
    return Inference(cost,C,D,target-D,previous,reach)

def test():
    from itertools import product
    for groups in ([1],[1,1,4],[2,2,4],[1,2,3,6,7],[7,4,3,1,5,2]):
        n=len(groups)
        h={k:groups.count(k) for k in set(groups)}
        cap=[Q(2,1+k) for k in groups]
        for t in [Q(i,60) for i in range(61)]:
            ans=infer(h,t,Q(1,1250))
            threshold=t-Q(1,1250)
            best=min(sum(z) for z in product([0,1],repeat=n)
                     if sum(x if b==0 else 1 for b,x in zip(z,cap))/n>=threshold)
            assert ans.min_queries==best
    for k in range(1,20):
        a=infer({k:1},Q(2,1+k),0)
        assert a.min_queries==0 and a.min_advantage<=0
    print('305 count bounds against all subsets and 19 tied endpoints')

def check(include_roles=True,partial=False):
    import pandas as pd
    caps=pd.read_csv('role_caps.csv').set_index('data')
    hist=pd.read_csv('role_hist.csv')
    p=pd.read_csv('pooled.csv')
    rows=[]
    for name in ('software','github'):
        table=hist[hist.data==name]
        h=dict(zip(table.k,table.queries))
        bound=p[(p.path=='repaired')&(p.data==name)].set_index('B')
        for seed in (123,124,125):
            file=Path(f'native_{name}_{seed}.csv')
            if not file.exists() and partial:continue
            a=pd.read_csv(file)
            z=bound.loc[a.n]
            assert z.exact_wiring.all() and a.n.sum()==sum(h.values())
            def agg(x):return float(np.average(x,weights=a.n))
            score=agg(a.aligned)
            edge=caps.loc[name,'edge']
            models={'unknown':agg(z.radius+z.eps)+1e-11,'equal':agg(z.gamma)+1e-11}
            for contract,eta in models.items():
                b=infer(h,score,eta)
                # Only now consult per-query counts and position averages.
                assert b.min_queries<=int(a.rows_over_local_cap.sum())<=int(a.broken_rows.sum())
                assert abs(float(b.exchange_ceiling)-caps.loc[name,'exchange_ceiling'])<1e-12
                assert abs(float(b.ceiling)-caps.loc[name,'tie_ceiling'])<1e-12
                r=dict(data=name,seed=seed,contract=contract,queries=a.n.sum(),scalar=score,eta=eta,
                   ceiling=float(b.ceiling),exchange_ceiling=float(b.exchange_ceiling),
                   lower_count=b.min_queries,direct_count=a.rows_over_local_cap.sum(),
                   measured_broken=a.broken_rows.sum(),advantage_lower=float(b.min_advantage),
                   edge=edge,forces_expectation_switch=bool(score-eta>edge+.0001 and
                     float(b.exchange_ceiling)+.0001<edge))
                if include_roles:
                    role=pd.read_csv(f'roles_{name}_{seed}.csv')
                    sample=role[(role['mode']=='split')&(role.chunk==48)]
                    assert np.array_equal(a[['n','start']],sample[['n','start']])
                    assert abs(agg(sample.fixed)-score)<=eta
                    advantage=agg(sample.fixed)-agg(sample.uniform)
                    assert advantage+1e-12>=float(b.min_advantage)
                    r['observed_advantage']=advantage
                rows.append(r)
    t=pd.DataFrame(rows)
    print(t[['data','seed','contract','scalar','eta','lower_count','direct_count','advantage_lower',
             'forces_expectation_switch']].to_string(index=False))
    if not partial:
        assert include_roles and len(t)==12
        t.to_csv('stage_summary.csv',index=False)

if __name__=='__main__':
    if '--test' in sys.argv:test()
    elif '--partial' in sys.argv:check(False,True)
    else:check()
