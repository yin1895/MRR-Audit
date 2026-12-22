"""Separate arithmetic changes from original input-assembly replay."""
from pathlib import Path
import numpy as np,pandas as pd
import sys
def stats(name,partial=False):
    edge=pd.read_csv('public_edgebank_'+name+'.csv')
    audit=pd.read_csv('edge_verify.csv').set_index('data').loc[name]
    recent=pd.read_csv('baselines_'+name+'.csv').query("score=='recency_online'")
    a=pd.read_csv('full_assembly_'+name+'.csv').sort_values('batch')
    n=a.n.to_numpy()
    def mu(x):return np.average(x,weights=n)
    def check(x):assert np.array_equal(a[['start','n']],x[['start','n']])
    check(edge);check(recent)
    cc=pd.read_csv('collision_caps.csv')
    cap=cc[(cc.data==name)&(cc.protocol=='strict-past')].iloc[0]
    results=[];full=[]
    for s in [123,124,125]:
        base=pd.read_csv(f'sthn_{name}_{s}_2_0_0.csv')
        check(base)
        f=Path(f'native_{name}_{s}.csv')
        if f.exists():
            x=pd.read_csv(f);check(x)
            assert x.seed.eq(s).all() and x.name.eq(name).all()
            assert (x.neg_higher+x.neg_lower+x.equal==x.empty_pairs).all()
            assert x.empty_pairs.sum()==cap.tied_negatives
            assert (abs(x.cap-base.cap)<1e-8).all() and (x.retie_empty<=x.cap+1e-12).all()
            assert np.max(abs(x.aligned-x.ref))<2e-7
            results.append(dict(name=name,seed=s,queries=n.sum(),tied_pairs=x.empty_pairs.sum(),
                equal=x.equal.sum(),negative_higher=x.neg_higher.sum(),negative_lower=x.neg_lower.sum(),
                broken_queries=x.broken_rows.sum(),violated_query_caps=x.rows_over_local_cap.sum(),
                labelled_upper=mu(x.cap),raw=mu(x.ref),raw_broadcast=mu(x.public),
                retie_empty=mu(x.retie_empty),higher_precision=mu(base.mrr),
                recency_correct_gap=mu(x.aligned)-mu(recent.correct),
                recency_broadcast_gap=mu(x.public)-mu(recent.only_bad_reducer),
                edge_correct_gap=mu(x.ref)-audit.reference,edge_broadcast_gap=mu(x.public)-audit.reference))
        elif not partial:raise FileNotFoundError(f)
        f=Path('full_assembly_'+name+('' if s==123 else '_'+str(s))+'.csv')
        if f.exists():
            q=pd.read_csv(f).sort_values('batch');check(q)
            assert q.seed.eq(s).all() and np.allclose(q.public_recency,a.public_recency,atol=1e-10,rtol=0)
            assert np.allclose(q.correct_STHN,base.mrr,atol=1e-9,rtol=0)
            assert np.allclose(q.reducer_STHN,base.example_reducer,atol=1e-9,rtol=0)
            assert (q.public_STHN>=.5-1e-6).all()
            full.append(dict(name=name,seed=s,queries=n.sum(),public=q.public_STHN.mean(),edge=audit.native,
                    checked=mu(base.mrr),shared_public_recency=q.public_recency.mean(),
                    shared_public_gap=q.public_STHN.mean()-q.public_recency.mean(),
                    shared_public_gap_weighted=mu(q.public_STHN-q.public_recency),
                    shared_checked_gap=mu(base.mrr-recent.correct.to_numpy()),
                    edgebank_public_gap=q.public_STHN.mean()-audit.native,
                    edgebank_public_gap_weighted=mu(q.public_STHN-edge.mrr.to_numpy()),
                    edgebank_checked_gap=mu(base.mrr)-audit.native))
        elif not partial:raise FileNotFoundError(f)
    return results,full
if __name__=='__main__':
    partial='--partial' in sys.argv
    tables=[stats(k,partial) for k in ('software','github')]
    for key,q in zip(['native_summary','assembly_seeds'],zip(*tables)):
        t=pd.DataFrame(q[0]+q[1])
        print(key,t.round(6).to_string(index=False))
        if not partial:
            assert len(t)==6
            t.to_csv(key+'.csv',index=False)
