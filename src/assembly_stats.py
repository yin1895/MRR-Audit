"""Report direct source replay and the fixed-logit intervention in separate columns."""
import sys
import numpy as np
import pandas as pd
from statistics_blocks import sample

def summarize(name,mode):
    t=pd.read_csv(('full_' if mode=='full' else '')+'assembly_'+name+'.csv').sort_values('batch')
    n=t.n.to_numpy()
    assert t.start.is_unique and t.batch.is_unique and t.effective_m.eq(20).all()
    if mode=='full':
        assert n.sum()=={'github':2624932,'software':223471}[name]
        assert (np.diff(t.start)==n[:-1]).all()
    else:assert len(t)==36
    pairs=['public','reducer','correct']
    gaps=np.column_stack([(t[k+'_STHN']-t[k+'_recency']) for k in pairs])
    rows=[]
    for kind,weight in [('per_query',n),('per_batch',np.ones(len(t)))]:
        def avg(a):return np.average(a,weights=weight)
        parts=np.array_split(np.arange(len(n)),2)
        if mode=='full':
            rng=np.random.default_rng(8801)
            a,b=sample(gaps,weight,10,rng)
        else:a=b=[None]*3
        for j,k in enumerate(pairs):
            x=t[k+'_STHN'].to_numpy();y=t[k+'_recency'].to_numpy()
            rows.append(dict(data=name,coverage=mode,events=n.sum(),batches=len(n),stage=k,
                 aggregation=kind,STHN=avg(x),recency=avg(y),gap=avg(x-y),
                 first_half=np.average((x-y)[parts[0]],weights=weight[parts[0]]),
                 second_half=np.average((x-y)[parts[1]],weights=weight[parts[1]]),
                 positive_batches=int((x>y).sum()),sensitivity_low=a[j],sensitivity_high=b[j]))
    return rows

if __name__=='__main__':
    frames=pd.DataFrame([z for k in ['github','software'] for mode in ['sample','full'] for z in summarize(k,mode)])
    frames.to_csv('assembly_summary.csv',index=False)
    print(frames.query("coverage=='full' and aggregation=='per_batch'").round(6).to_string(index=False))
