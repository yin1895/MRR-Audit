"""Per-seed paired differences. Compare ordinary and role-swapped scoring exactly."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def summarize(data='github',partial=False):
    rows=[]
    ref=pd.read_csv('edge_verify.csv').set_index('data').loc[data,'reference']
    z=pd.read_csv('baselines_'+data+'.csv').query("score=='recency_online'")
    rec=np.average(z.correct,weights=z.n)
    for seed in (123,124,125):
        f=Path(f'shapes_{data}_{seed}.csv')
        if partial and not f.exists():continue
        a=pd.read_csv(f)
        native=pd.read_csv(f'native_{data}_{seed}.csv')
        assert a.seed.eq(seed).all() and a.name.eq(data).all()
        assert len(a)==8*len(native)
        for (mode,size),g in a.groupby(['mode','chunk'],sort=False):
            g=g.reset_index(drop=True)
            assert np.array_equal(g[['n','start','m','empty_pairs']],native[['n','start','m','empty_pairs']])
            if (mode,size)==('split',48):
                assert np.max(abs(g.aligned-native.ref))<1e-12
                assert np.array_equal(g.broken_rows,native.broken_rows)
                assert not g.rank_changed.sum() and not g.score_changed.sum()
            mu=lambda x:np.average(x,weights=g.n)
            y=mu(g.aligned)
            q=a[(a['mode']=='split')&(a.chunk==(48 if mode=='split' else size))]
            assert np.array_equal(g.start,q.start)
            comp=mu(q.aligned)
            rows.append(dict(name=data,seed=seed,mode=mode,chunk=size,queries=g.n.sum(),mrr=y,
                  retie=mu(g.retie_empty),diff=y-comp,rank_changed=g.rank_changed.sum(),
                  logit_changed=g.score_changed.sum(),max_abs=g.max_abs.max(),max_empty_abs=g.max_empty_abs.max(),
                  empty_pairs=g.empty_pairs.sum(),negative_higher=g.neg_higher.sum(),negative_lower=g.neg_lower.sum(),
                  broken_queries=g.broken_rows.sum(),violated_query_caps=g.over_cap.sum(),
                  beats_edge=bool(y>ref),vs_edge=y-ref,vs_recency=y-rec))
    b=pd.DataFrame(rows)
    if len(b):
        print(b[['seed','mode','chunk','mrr','retie','diff','rank_changed','max_abs','max_empty_abs',
                 'broken_queries','beats_edge']].to_string(index=False))
        if not partial:
            assert len(b)==24
    return b

if __name__=='__main__':
    partial='--partial' in sys.argv
    frames=[summarize(name,partial=partial) for name in ('github','software')]
    if not partial:pd.concat(frames,ignore_index=True).to_csv('shapes_summary.csv',index=False)
