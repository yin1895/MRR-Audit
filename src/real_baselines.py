"""Untrained, interpretable link predictors. No scores depend on test labels at t or later.
Evaluate the same [B,1+m] scores under two public faults, the reference and a rotation.
"""
from pathlib import Path
import time,sys,hashlib
import numpy as np
import torch
import pandas as pd
from trace import edges,test,candidates
from preflight import Bridge,released
from batching import intervals

class Counts:
    def __init__(self,who,t,N):
        # Stable chronological arrays indexed by destination. Integer timestamps.
        self.zero=int(t.min());self.dt=int(t.max())-self.zero+1
        self.ptr=np.r_[0,np.bincount(who,minlength=N).cumsum()]
        perm=np.argsort(who,kind='stable')
        self.key=who[perm].astype('i8')*self.dt+t[perm]-self.zero
        self.time=t[perm]
    def stats(self,z,now):
        base=np.take(self.ptr,z)
        end=np.searchsorted(self.key,z.astype('i8')*self.dt+(now[:,None]-self.zero))
        count=end-base
        last=np.where(count>0,self.time[end-1].astype('i8')-self.zero+1,0)
        assert ((last<=now[:,None].astype('i8')-self.zero)&(count>=0)).all()
        return count,last

def historical(a,lo,name):
    t,u,v,r=a.T
    cut=np.searchsorted(t,np.quantile(t,.70),side='right')
    N=int(a[:,1:3].max())+1
    pop=np.bincount(v[:cut],minlength=N)
    history=Counts(v,t,N)
    # Edge memory frozen on the training data, directed, no relation filter.
    keys=u[:cut].astype('i8')*N+v[:cut]
    unique,multi=np.unique(keys,return_counts=True)
    def score(b,z):
        # The same candidate scores across reducers. Recency uses integer offsets
        # and float64 to preserve the order of distinct timestamps exactly.
        yi,yj=history.stats(z,b[:,0])
        d=b[:,1,None].astype('i8')*N+z
        loc=np.minimum(len(unique)-1,np.searchsorted(unique,d))
        seen=unique[loc]==d
        ct=multi[loc]*seen
        return {'popularity_frozen':pop[z],'seen_edge_frozen':seen,
                'edge_frequency_frozen':ct,'popularity_online':yi,'recency_online':yj}
    return score

def run(root,name):
    a=edges(root,name);lo=test(a)
    neg=candidates(root,name,a)
    old=released(root,'py-tgb','0.8.0','numpy')
    bridge=Bridge(root,name)
    tic=time.perf_counter()
    score=historical(a,lo,name)
    rec=[]
    for idx,(l,r) in enumerate(intervals(lo,len(a),600)):
        x=a[l:r]
        both=np.column_stack([x[:,2],neg[l-lo:r-lo]])
        scores=score(x,both)
        for method,y in scores.items():
            y=y.astype('f8')
            p=y[:,0];z=y[:,1:]
            d2=(z>p[:,None]).sum(1)+(z>=p[:,None]).sum(1)
            exact=np.mean(2./(2+d2))
            aligned=bridge.aligned(p,z)
            assert abs(exact-aligned)<5e-7
            source=bridge.wrap(torch.from_numpy(y.T.ravel()[:,None]))[0]
            # Check the source against the closed form for a broadcast reduction.
            more=(y>p[0]).sum()
            eq=(y==p[0]).sum()-1
            calc=1-(.5*more+eq/3)/(y.size-1)
            assert abs(calc-source)<2e-6,(method,calc,source)
            pooled=float(old(p,z))
            assert abs(pooled-2./(2+d2.sum()))<2e-7
            rec.append([l,r-l,method,aligned,source,pooled,exact,calc])
        if idx%200==0 or r==len(a):print(name,idx,round(time.perf_counter()-tic,2),flush=True)
    out=pd.DataFrame(rec,columns=['start','n','score','correct','only_bad_reducer','v080','f64','broadcast_f64'])
    out.to_csv('baselines_'+name+'.csv',index=False)
    for method,z in out.groupby('score'):
        print(name,method,int(z.n.sum()),np.average(z[['correct','only_bad_reducer','v080']],axis=0,weights=z.n))
if __name__=='__main__':
    root=Path(sys.argv[1])
    for line in Path(__file__).with_name('packages.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((root/'rankv'/f).read_bytes()).hexdigest()==h
    for name in sys.argv[2:]:run(root,name)
