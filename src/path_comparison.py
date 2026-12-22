"""Actual per-example endpoints versus matched repairs. Also a training-free sufficient
condition for reversing the result against a *fixed*, correctly measured comparator."""
import sys,csv
from pathlib import Path
import numpy as np,pandas as pd
from statistics_blocks import sample

def one(name):
    a=pd.read_csv('full_assembly_'+name+'.csv').sort_values('batch')
    x=pd.read_csv('public_edgebank_'+name+'.csv')
    e=pd.read_csv('edge_verify.csv').set_index('data').loc[name]
    c=pd.read_csv('collision_caps.csv')
    assert np.array_equal(a[['start','n']],x[['start','n']]) and a.seed.eq(123).all()
    assert x.native_split_mrr.nunique()==1
    w=a.n.to_numpy(dtype=float)
    z=a.public_STHN.to_numpy()
    fixed=a.correct_STHN.to_numpy()
    bad=a.reducer_STHN.to_numpy()
    control=a.correct_recency.to_numpy()
    assert min(z)>=.5-1e-6 and min(bad)>=.5-1e-6
    n=len(z)
    def mu(t):return np.average(t,weights=w)
    rows=[]
    for comparator,target,ref in [('EdgeBank',x.mrr.to_numpy(),float(e.native)),
                                ('recency',control,mu(control))]:
        # Public STHN averages batches equally. Check the same comparison
        # again at common query weights as an aggregation control.
        y=np.column_stack([z-target,bad-target,fixed-target])
        low,high=sample(y,w,10,np.random.default_rng(70111))
        for j,(stage,t) in enumerate([('public',z),('reducer',bad),('correct',fixed)]):
            op=t.mean() if stage!='correct' else mu(t)
            rows.append(dict(data=name,seed=123,comparator=comparator,stage=stage,batches=n,
                queries=int(w.sum()),STHN=op,baseline=ref,gap=op-ref,common_query_gap=mu(y[:,j]),
                common_batch_gap=y[:,j].mean(),time_block_low=low[j],time_block_high=high[j],
                positive_batches=int((y[:,j]>0).sum())))
    cert=[]
    ck=pd.read_csv('sthn_'+name+'_123_2_0_0.csv')
    for mode in ['strict-past','no-outgoing-anywhere']:
        cc=c[(c.data==name)&(c.protocol==mode)].iloc[0]
        if mode=='strict-past':
            assert abs(mu(ck.cap)-cc.max_deterministic)<1e-9
        for comp,ref in [('EdgeBank',float(e.reference)),('recency',mu(control))]:
            cap=float(cc.max_deterministic)
            # Budget covers possible relative errors at the reference and
            # corrected metric entry, not arbitrary perturbations to logits.
            margin=.0001
            cert.append(dict(data=name,comparator=comp,condition=mode,
                targets_with_empty_ties=int(cc.forced_ties),total=int(cc.queries),
                correct_cap=cap,baseline=ref,broadcast_floor=.5,margin=margin,
                correct_loses_by_at_least=ref-cap,public_wins_by_at_least=.5-ref,
                forced_reversal=bool(cap+margin<ref<.5-margin)))
    return rows,cert
if __name__=='__main__':
    data=[one(v) for v in ('software','github')]
    for j,col in enumerate(['independent_paths','forced_reversal']):
        t=pd.DataFrame(data[0][j]+data[1][j])
        t.to_csv(col+'.csv',index=False)
        print(t.round(6).to_string(index=False))
