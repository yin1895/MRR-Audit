"""Natural control with no destination distinction anywhere in the row."""
import csv,sys
from pathlib import Path
import numpy as np
from repair import reciprocal

class AllEqual:
    def __init__(self,seed):
        self.seed=seed
        self.rows=[]
        self.example=None;self.nontrivial=False
    def step(self,l,E,e,mode,size,y):
        take=np.flatnonzero(e.all(1))
        if not len(take):return
        a=y[take]
        if mode=='split' and size==48:
            import torch
            v=E[torch.as_tensor(take,dtype=torch.long,device=E.device),1:]
            assert torch.equal(v,v[:,:1].expand_as(v))
            if not self.nontrivial:
                ids=take[(take//48+1)*48<=len(E)]
                changed=ids[(y[ids]!=y[ids,:1]).any(1)]
                if len(changed) or (len(ids) and self.example is None):
                    j=changed[0] if len(changed) else ids[0]
                    self.nontrivial=bool(len(changed))
                    self.example=dict(src=E[j,0].cpu().numpy().copy(),dst=E[j,1].cpu().numpy().copy(),
                                      observed=y[j].copy(),slot=int(j%48),seed=self.seed)
        rr=reciprocal(a)
        self.rows.append(dict(seed=self.seed,start=l,mode=mode,chunk=size,n=len(take),
                            rr_sum=float(rr.sum()),first=int((rr==1).sum()),last=int((rr==1/a.shape[1]).sum()),
                            unequal=int((a!=a[:,:1]).any(1).sum()),
                            max_span=float(np.ptp(a,axis=1).max())))
    def write(self):
        assert self.example is not None
        np.savez_compressed(f'example_{self.seed}.npz',**self.example)
        with open(f'equal_github_{self.seed}.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0]);w.writeheader();w.writerows(self.rows)

def summarize(partial=False):
    import pandas as pd
    rows=[]
    for seed in (123,124,125):
        f=Path(f'equal_github_{seed}.csv')
        if partial and not f.exists():continue
        mat=np.load('group_sizes_github.npz',allow_pickle=False)['queries']
        starts=pd.read_csv(f'native_github_{seed}.csv').start.to_numpy()
        for (mode,size),z in pd.read_csv(f).groupby(['mode','chunk'],sort=False):
            assert z.seed.eq(seed).all()
            ix=mat[:,-1]>0
            assert np.array_equal(z.start,starts[ix]) and np.array_equal(z.n,mat[ix,-1])
            n=z.n.sum()
            assert n==607126
            v=dict(data='github',seed=seed,mode=mode,chunk=size,queries=n,mrr=z.rr_sum.sum()/n,
                   exact=1/11,first=z['first'].sum(),last=z['last'].sum(),
                   unequal=z.unequal.sum(),max_span=z.max_span.max())
            assert v['first']+v['last']<=v['unequal']
            if not v['unequal']:assert abs(v['mrr']-1/11)<1e-12
            rows.append(v)
    if rows:
        t=pd.DataFrame(rows)
        print(t[t.chunk==48].to_string(index=False))
        if not partial:
            assert len(t)==24
            t.to_csv('equal_summary.csv',index=False)
if __name__=='__main__':summarize('--partial' in sys.argv)
