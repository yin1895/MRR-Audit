"""Installed TorchMetrics class vs its functional entry point. Optional full-class test."""
from pathlib import Path
from importlib.metadata import version
import warnings,sys
import numpy as np
import torch
from torchmetrics.retrieval import RetrievalMRR
from torchmetrics.functional.retrieval import retrieval_reciprocal_rank
from ir_inputs import SCORERS,TASKS
from ir_replay import output,FIELDS

def evaluate(scores,ptr,cutoff,per,accum):
    n=len(ptr)-1
    width=per or n
    q=torch.arange(n)
    ids=torch.repeat_interleave(q,torch.as_tensor(np.diff(ptr).astype('i8')))
    labels=torch.zeros(len(scores),dtype=torch.long);labels[ptr[:-1]]=1
    assert len(ids)==len(labels) and int(labels.sum())==n
    metric=RetrievalMRR(top_k=cutoff or None)
    total=0.
    for i in range(0,n,width):
        j=min(n,i+width)
        a,b=ptr[i],ptr[j]
        metric.update(scores[a:b],labels[a:b],indexes=ids[a:b])
        if not accum:
            total+=(j-i)*float(metric.compute())
            metric.reset()
    return float(metric.compute()) if accum else total/n

def run(folder):
    assert version('torchmetrics')=='1.9.0'
    torch.set_num_threads(2)
    records=[]
    for tag in TASKS:
        with np.load(folder/f'ir_{tag}.npz',allow_pickle=False) as f:
            x=f['scores'];ptr=f['indptr'].astype('i8')
        with np.load(folder/f'ir_replay_{tag}.npz',allow_pickle=False) as f:
            ref=f['out'];assert tuple(f['fields'])==FIELDS
        for k,model in enumerate(SCORERS):
            for j,cutoff in enumerate((10,0)):
                for positive in (0,1):
                    s=torch.tensor(x[:,k].copy())
                    assert s.min()>=0 and s.max()<=1 and s[s>0].min()>2.**-60
                    if positive:s[s==0]=2.**-60
                    # Compare every readout to the independently extracted function.
                    raw=[]
                    for l,h in zip(ptr[:-1],ptr[1:]):
                        targets=torch.zeros(h-l,dtype=torch.long);targets[0]=1
                        raw.append(float(retrieval_reciprocal_rank(s[l:h],targets,top_k=cutoff or None)))
                    assert np.array_equal(raw,ref[:,k,j,-2+positive])
                    base=float(np.mean(raw))
                    no_split=evaluate(s,ptr,cutoff,0,True)
                    for per in (0,1,8,32,128):
                        block=evaluate(s,ptr,cutoff,per,False) if per else no_split
                        unchanged=evaluate(s,ptr,cutoff,per,True) if per else no_split
                        assert unchanged==no_split
                        records.append(dict(data=tag,model=model,cutoff=cutoff,lift=positive,per_compute=per,
                            functional=base,one_state=no_split,blocked=block,updates_only=unchanged,
                            difference=block-no_split))
                print(tag,model,cutoff,[(a['lift'],round(a['functional'],6),round(a['one_state'],6),
                    round(a['blocked'],6)) for a in records[-10:] if a['per_compute']==1],flush=True)
    output('ir_class',records)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
