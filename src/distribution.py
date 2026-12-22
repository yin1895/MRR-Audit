"""Reproduce the ULTRA test sampler and metric lines on FB15k-237. Simulate each
replica locally and concatenate all replicas, without starting process groups.
Use trained DistMult ranks, plus sharp witnesses for reweighting alone.
"""
from pathlib import Path
import sys,csv
from itertools import combinations
import numpy as np
import torch
from torch.utils import data as torch_data
from bridge import quoted
from cross_sources import check
from fb_data import data
from kg_check import filters

def demo(root):
    src=check(root)/'ultrarun.py'
    sampler=compile(quoted(src,127,127),'ULTRA-script/run.py','exec')
    score=compile(quoted(src,205,205),'ULTRA-script/run.py','exec')
    t,v,e,n,k=data(root)
    truths=filters(np.concatenate([t,v,e]))
    neg=np.array([[n-len(set(truths[(0,h,r)])),n-len(set(truths[(1,y,r)]))] for h,y,r in e])
    ranks={s:np.load('kg_distmult_'+str(s)+'.npz')['ranks'][:,:,1] for s in (51,52,53)}
    r=len(e);out=[];pairs=[]
    def public(rk,order):
        x={'_ranking':torch.tensor(rk[order].ravel(),dtype=torch.long)}
        exec(score,x)
        val=float(x['score'])
        assert abs(np.mean(1./rk[order])-val)<5e-7
        return val
    for ws in (1,2,4,8,16,32):
        # Default epoch (=0), default DistributedSampler shuffle and padding.
        batches=[]
        for rank in range(ws):
            ctx=dict(torch_data=torch_data,test_triplets=torch.tensor(e),world_size=ws,rank=rank)
            exec(sampler,ctx)
            ids=np.array(list(ctx['sampler']))
            batches.append(ids)
        J=np.concatenate(batches)
        counts=np.bincount(J,minlength=r)
        assert len(counts)==r and 1<=counts.min()<=counts.max()<=2
        q=(counts[:,None]/len(J)-1/r)/2
        t_loss=neg/(neg+1)
        error=max((np.maximum(q,0)*t_loss).sum(),(np.maximum(-q,0)*t_loss).sum())
        witness=max(abs((1/np.where(q>0,1,1+neg))[J].mean()-(1/np.where(q>0,1,1+neg)).mean()),
                    abs((1/np.where(q<0,1,1+neg))[J].mean()-(1/np.where(q<0,1,1+neg)).mean()))
        assert abs(witness-error)<1e-13
        val={}
        for s,rank in ranks.items():
            a=public(rank,np.arange(r))
            b=public(rank,J)
            c=float(np.mean(1./rank))
            d=float(np.mean(1./rank[J]))
            assert abs(c-d)<=error+1e-14
            out.append(dict(world=ws,seed=s,queries=2*r,triples=len(J),repeated_triples=len(J)-r,
                once_f32=a,replicas_f32=b,once=c,replicas=d,delta=d-c,
                worst=error,witness=witness))
            val[s]=(c,d)
        for i,j in combinations(val,2):
            before=val[i][1]-val[j][1];after=val[i][0]-val[j][0]
            pairs.append(dict(world=ws,seed_a=i,seed_b=j,replicas_gap=before,once_gap=after,
                worst_gap_shift=2*error,certified=abs(before)>2*error,actual_flip=before*after<0))
        print(ws,len(J)-r,round(error,8),max(abs(o['delta']) for o in out[-3:]),[a['certified'] for a in pairs[-3:]])
    for path,table in [('padding.csv',out),('padding_gaps.csv',pairs)]:
        with open(path,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
if __name__=='__main__':demo(Path(sys.argv[1]))
