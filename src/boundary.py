"""Recompute the forced ties after refining empty outgoing histories with destination features."""
import sys,csv
from pathlib import Path
import numpy as np
from trace import edges,test,candidates
from real_baselines import Counts
from batching import intervals
def measure(root,name):
    a=edges(root,name);start=test(a);z=candidates(root,name,a)
    t,u,v,k=a.T
    kind=np.load(root/('thgl-'+name+'-types.npy'))
    first=np.full(len(kind),2**31-1,'i4')
    np.minimum.at(first,u,t)
    incoming=Counts(v,t,len(first))
    tags=['outgoing','plus_type','plus_type_and_indegree','plus_type_and_latest_incoming','plus_id']
    n=np.zeros(len(tags),'i8');pairs=n.copy();ceil=np.zeros(len(tags))
    different=0
    for l,r in intervals(start,len(a),600):
        subset=(first[v[l:r]]>=t[l:r])
        src=v[l:r][subset]
        neg=z[l-start:r-start][subset]
        now=t[l:r][subset]
        none=first[neg]>=now[:,None]
        same=kind[neg]==kind[src,None]
        different+=(~same).sum()
        degree,time=incoming.stats(np.column_stack([src,neg]),now)
        tested=[none,none&same,none&same&(degree[:,1:]==degree[:,:1]),
                none&same&(time[:,1:]==time[:,:1]),none&(src[:,None]==neg)]
        for j,tested_pairs in enumerate(tested):
            c=tested_pairs.sum(1)
            n[j]+=(c>0).sum();pairs[j]+=c.sum()
            ceil[j]+=(2./(2+c)).sum()+(r-l-len(c))
    ref=np.genfromtxt('edge_verify.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    e=float(ref['reference'][ref['data']==name][0])
    total=len(a)-start
    for idx,tag in enumerate(tags):
        cap=ceil[idx]/total
        yield dict(data=name,features=tag,queries=total,empty_target_mixed_type_negatives=int(different),
            forced_queries=n[idx],forced_pairs=pairs[idx],upper=cap,baseline=e,
            forced_reversal=bool(cap+.0001<e<.4999))
if __name__=='__main__':
    with open('boundary.csv','w',newline='') as f:
        w=None
        for tag in ('software','github'):
            for r in measure(Path(sys.argv[1]),tag):
                if w is None:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
                w.writerow(r);print(tag,r['features'],r['upper'],r['forced_reversal'],flush=True)
