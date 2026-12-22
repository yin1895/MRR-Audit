"""Score frozen tensors with only the last projection upcast or all role IDs shuffled."""
import copy,csv
import numpy as np
import torch
from repair import reciprocal

class Controls:
    def __init__(self,head,name,seed):
        self.seeds=[9421,9422,9423,9424]
        self.streams={s:np.random.default_rng(s) for s in self.seeds}
        self.out=copy.deepcopy(head.out_fc).double()
        self.head=head
        self.name=name;self.seed=seed
        self.rows=[]

    def scores(self,E,rng):
        head=self.head
        m=E.shape[1]-2
        q=[]
        for x in E.split(48):
            b=len(x)
            if rng is None:
                a=x.transpose(0,1).reshape(-1,x.shape[2])
                s=head.src_fc(a[:b])
                p=self.out(torch.relu(s+head.dst_fc(a[b:2*b])).double())
                n=self.out(torch.relu(s.tile(m,1)+head.dst_fc(a[2*b:])).double())
                y=torch.cat([p,n]).float().reshape(m+1,b).T
            else:
                perm=rng.permuted(np.broadcast_to(np.arange(m+1),(b,m+1)),axis=1)
                t=torch.as_tensor(perm,device=x.device,dtype=torch.long)
                y=x[:,1:].gather(1,t[:,:,None].expand(-1,-1,x.shape[2]))
                a=torch.cat((x[:,0],y.transpose(0,1).reshape(-1,x.shape[2])))
                p,n=head(a,m)
                pred=torch.cat([p,n]).view(m+1,b).T
                y=torch.empty_like(pred).scatter_(1,t,pred)
            q.append(y)
        return torch.cat(q).cpu().numpy()

    def step(self,l,E,e,base):
        raw=reciprocal(base)
        pairs=e[:,:1]&e[:,1:]
        for seed in [0]+self.seeds:
            y=self.scores(E,self.streams.get(seed))
            rr=reciprocal(y)
            broken=pairs&(y[:,:1]!=y[:,1:])
            self.rows.append(dict(data=self.name,seed=self.seed,start=l,n=len(y),mode='shuffle' if seed else 'output64',
                         shuffle_seed=seed,raw=raw.mean(),mrr=rr.mean(),broken_rows=int(broken.any(1).sum()),
                         rank_changed=int((rr!=raw).sum()),changed_logits=int((y!=base).sum()),
                         max_abs=float(np.abs(y-base).max())))

    def save(self):
        with open(f'shuffle_{self.name}_{self.seed}.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0]);w.writeheader();w.writerows(self.rows)

def summarize(partial=False):
    import pandas as pd
    from pathlib import Path
    rows=[]
    for name in ('software','github'):
        for seed in (123,124,125):
            f=Path(f'shuffle_{name}_{seed}.csv')
            if partial and not f.exists():continue
            native=pd.read_csv(f'native_{name}_{seed}.csv')
            for (mode,j),a in pd.read_csv(f).groupby(['mode','shuffle_seed']):
                assert a.data.eq(name).all() and a.seed.eq(seed).all()
                assert np.array_equal(a[['start','n']],native[['start','n']])
                assert np.max(abs(a.raw.to_numpy()-native.ref.to_numpy()))<1e-12
                rows.append(dict(data=name,seed=seed,mode=mode,shuffle_seed=j,n=a.n.sum(),
                           raw=np.average(a.raw,weights=a.n),mrr=np.average(a.mrr,weights=a.n),
                           broken_rows=a.broken_rows.sum(),rank_changed=a.rank_changed.sum(),
                           changed_logits=a.changed_logits.sum(),max_abs=a.max_abs.max()))
    if rows:
        z=pd.DataFrame(rows)
        print(z.groupby(['data','seed','mode']).agg(dict(mrr=['min','mean','max'],broken_rows='mean',
             rank_changed='mean',max_abs='max')).to_string())
        if not partial:
            assert len(z)==30
            z.to_csv('shuffle_summary.csv',index=False)
if __name__=='__main__':
    import sys
    summarize('--partial' in sys.argv)
