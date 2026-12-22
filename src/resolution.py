"""Controlled sensitivity, not a prevalence estimate. Grouped f32 reciprocal means
are simulated exactly by updating the one or two affected rows. Validate selected
cases with the upstream TGB evaluator on the full 600 x 1001 matrix.
"""
import sys,time,csv
from pathlib import Path
import numpy as np
from bridge import Bridge
from robust import gen,size

def masks(name,B,m,steps,width,eps,seed):
    rng=np.random.default_rng(seed)
    if name.startswith('code50'):
        from separation import cases
        yield from cases(B,m,name.endswith('permuted'),seed)
        return
    if name=='bounded':
        R=(steps-3)//(2+(m+width-1)//width)
        for _,x,_ in gen(B,m,eps,R,seed):
            yield x[:,1:]>x[:,0,None]
        return
    for i in range(steps):
        if name=='uniform_scores':
            x=rng.random((B,m+1)) # continuous order in double
            yield x[:,1:]>x[:,0,None]
        elif name=='random_half':
            yield rng.integers(0,2,size=(B,m),dtype=np.uint8).view(bool)
        elif name=='random_sparse':
            yield rng.integers(0,2*m,size=(B,m),dtype=np.int16)<width
        elif name=='one_per_row':
            x=np.zeros((B,m),bool);x[np.arange(B),rng.integers(m,size=B)]=True
            yield x
        elif name=='repeat_order':
            yield np.zeros((B,m),bool)
        else:raise KeyError(name)

def mc(root,n=2048,seed=20261221):
    B,m=600,1000
    rng=np.random.default_rng(seed)
    a=rng.integers(B,size=n)
    b=(a+rng.integers(1,B,size=n))%B
    j=rng.integers(m,size=n)
    k=(j+rng.integers(1,m,size=n))%m
    idx=np.arange(n)
    bridge=Bridge(root,'software')
    eps=5e-7;width=size(B,m,eps)
    steps=3+20*(2+(m+width-1)//width)
    out=[]
    # These probes are all strict between each target and its own candidates.
    # Preserve only their order vs. target, which suffices for these two mutations.
    for mode in ['repeat_order','uniform_scores','random_half','one_per_row','random_sparse','bounded','code50','code50_permuted']:
        tic=time.perf_counter()
        maxgap=np.zeros((2,n))
        first=np.full((2,n),steps+1)
        clean=0.
        limit=steps if mode!='repeat_order' else 1
        for t,h in enumerate(masks(mode,B,m,limit,width,eps,seed+101),1):
            d=h.sum(1)
            correct=np.mean(1./(1.+d))
            clean32=1./(1+d).astype('f4')
            clean=max(clean,abs(float(clean32.mean())-correct))
            grid=np.broadcast_to(clean32,(n,B)).copy()
            da=d[a]-h[a,j]+h[a,k]
            db=d[b]-h[b,k]+h[b,j]
            for s,(rows,new) in enumerate(((a,da),(b,db))):
                grid[idx,rows]=1./(1+new).astype('f4')
                means=grid.mean(axis=1)
                gap=np.abs(means.astype('f8')-correct)
                maxgap[s]=np.maximum(maxgap[s],gap)
                first[s]=np.where((first[s]>steps)&(gap>eps),t,first[s])
                if t in (1,12,63,147,steps):
                    z=(2*h.astype('f4')-1)
                    c=int(np.argmax(gap))
                    z[a[c],j[c]]=z[a[c],k[c]]
                    if s:z[b[c],k[c]]=z[b[c],j[c]]
                    got=bridge.aligned(np.zeros(B,'f4'),z)
                    assert got==float(means[c]),(mode,t,got,means[c])
            if (t in (1,12,50,63,147,steps,3+(2+(m+width-1)//width))):
                for s,family in enumerate(['one_replacement','opposite_two_rows']):
                    out.append(dict(strategy=mode,mutation=family,trials=n,B=B,m=m,plan_L=width,
                        seed=seed,calls=t,tolerance=eps,detected=int((first[s]<=t).sum()),
                        clean_max_abs=clean,peak_median=np.median(maxgap[s]),peak_min=maxgap[s].min(),
                        detected_at_1e_7=int((maxgap[s]>1e-7).sum()),
                        detected_at_1e_6=int((maxgap[s]>1e-6).sum())))
        print(mode,t,(first<=t).sum(1),clean,round(time.perf_counter()-tic,1),flush=True)
        assert clean<eps
    with open('resolution.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
if __name__=='__main__':mc(Path(sys.argv[1]))
