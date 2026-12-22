"""Frozen model-independent sufficient condition on all four THGL datasets.
Only two data sets have trained-ranking comparisons. All data sets use official negatives.
"""
from pathlib import Path
import csv,sys,time
import numpy as np
from trace import edges,test,candidates,verify
from batching import intervals
from bridge import Bridge
import torch

def compute(root,name):
    for suffix in ('_edgelist.csv','_test_ns.pkl'):verify(root/f'thgl-{name}{suffix}')
    a=edges(root,name)
    lo=test(a)
    z=candidates(root,name,a)
    assert len(z)==len(a)-lo and a[lo-1,0]<a[lo,0]
    t,u,v,_=a.T
    n=int(a[:,1:3].max())+1
    assert 0<=z.min()<=z.max()<n
    first=np.full(n,np.iinfo('i4').max,'i4')
    np.minimum.at(first,u,t)
    start=time.time()
    # Unbounded directed memory only needs the first event of each directed pair.
    keys,where=np.unique(u.astype('i8')*n+v,return_index=True)
    dates=t[where]
    del where
    e_sum=0.;cap_sum=0.;forced=0;duplicates=0;no_out=0
    for l in range(lo,len(a),4096):
        h=min(l+4096,len(a))
        k=z[l-lo:h-lo]
        duplicates+=int(np.count_nonzero(k==v[l:h,None]))
        now=t[l:h,None]
        empty=first[v[l:h]]>=t[l:h]
        ties=empty*(first[k]>=now).sum(1)
        no_out+=int(empty.sum())
        forced+=int((ties>0).sum())
        cap_sum+=(2./(2+ties)).sum()
        xy=u[l:h,None].astype('i8')*n+np.column_stack([v[l:h],k])
        loc=np.minimum(np.searchsorted(keys,xy),len(keys)-1)
        active=(keys[loc]==xy)&(dates[loc]<now)
        ahead=active[:,1:].sum(1)
        d2=ahead+(~active[:,0])*z.shape[1]
        e_sum+=(2./(2+d2)).sum()
    assert not duplicates
    b=Bridge(root,name)
    shape=[]
    for l,h in intervals(lo,len(a),600):
        if h-l not in shape:
            shape.append(h-l)
            nodes,times=b.layout(a[l:h],z[l-lo:h-lo])
            predicted=len(nodes)//(2+b.fixed_k)*(1+b.fixed_k)
            assert predicted>1 and len(nodes)==len(times)
            x=torch.ones(predicted,1)
            x[0]=0
            floor=b.wrap(x)[0]
            assert floor==.5
    g=cap_sum/len(z);f=e_sum/len(z)
    if name in ('software','github'):
        with open('edge_verify.csv',newline='') as file:
            y=next(r for r in csv.DictReader(file) if r['data']==name)
            assert abs(float(y['reference'])-f)<1e-11
        with open('collision_caps.csv',newline='') as file:
            y=next(r for r in csv.DictReader(file) if r['data']==name and r['protocol']=='strict-past')
            assert abs(float(y['max_deterministic'])-g)<1e-11 and forced==int(y['forced_ties'])
    print(name,len(z),g,f,floor,'seconds',round(time.time()-start,1),flush=True)
    return dict(data=name,events=len(a),nodes=n,queries=len(z),m=z.shape[1],
        batch_shapes='/'.join(map(str,shape)),empty_positive=no_out,queries_forced_tied=forced,
        targets_in_negatives=duplicates,cap=g,edge=f,floor=floor,guard=.0001,
        guaranteed=bool(g+.0001<f<floor-.0001))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    torch.set_num_threads(2)
    with open('thgl_coverage.csv','w',newline='') as f:
        w=None
        for name in ('software','github','forum','myket'):
            row=compute(Path(sys.argv[1]),name)
            if w is None:w=csv.DictWriter(f,fieldnames=row);w.writeheader()
            w.writerow(row);f.flush()
