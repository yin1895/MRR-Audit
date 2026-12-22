"""Independent CPU oracle. Check every EdgeBank batch by first time of a directed pair."""
import sys,csv,time
from pathlib import Path
import numpy as np
from trace import edges,candidates,test
from batching import intervals

def verify(root,name):
    a=edges(root,name);lo=test(a);k=candidates(root,name,a)
    t,u,v,_=a.T
    base=int(max(u.max(),v.max()))+1
    keys,where=np.unique(u.astype('i8')*base+v,return_index=True)
    first=t[where]; del where
    rows=[]
    tic=time.time()
    for ib,(l,h) in enumerate(intervals(lo,len(a),600)):
        # The target itself is included in the first column for scoring, then
        # explicitly excluded from the negative count.
        x=u[l:h,None].astype('i8')*base+np.column_stack([v[l:h],k[l-lo:h-lo]])
        loc=np.minimum(len(keys)-1,np.searchsorted(keys,x))
        seen=(keys[loc]==x)&(first[loc]<t[l:h,None])
        high=seen[:,1:].sum(axis=1)
        r=2./(2+high+(~seen[:,0])*k.shape[1])
        rows.append((l,h-l,r.mean(),r.astype('f4').mean(dtype='f8')))
        if ib%1000==0:print(name,ib,round(time.time()-tic,1),flush=True)
    z=np.array(rows)
    public=np.genfromtxt('public_edgebank_'+name+'.csv',delimiter=',',names=True)
    assert np.array_equal(public['start'],z[:,0]) and np.array_equal(public['n'],z[:,1])
    err=abs(public['mrr']-z[:,2])
    assert np.max(err)<6.1e-8
    assert np.max(abs(public['mrr']-z[:,3]))<1e-12
    return dict(data=name,events=len(a),queries=len(k),batches=len(z),
            native=public['native_split_mrr'][0],reference=np.average(z[:,2],weights=z[:,1]),
            max_abs_block=err.max(),max_abs_block_after_cast=np.max(abs(public['mrr']-z[:,3])))
if __name__=='__main__':
    out=[verify(Path(sys.argv[1]),s) for s in ('software','github')]
    with open('edge_verify.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print(out,flush=True)
