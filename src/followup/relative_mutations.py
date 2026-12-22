"""Paired synthetic substitutions from resolution.py, under a relative readout.

Use the five probes and the fixed code, continuous orders, fair and sparse
Bernoulli masks, and the relative suite. Do not infer error frequencies.
"""
from pathlib import Path
import argparse,sys,csv
import numpy as np
from fractions import Fraction as Q
from relative_bench import Arithmetic,B,M,FIXED,BASE,GAMMA,D,E,write,patterns,code50
from relative import probes,tree_mean,target
from resolution import masks

def pairmean(y):
    assert y.dtype==np.float32 and y.ndim==2
    n=y.shape[1]
    while y.shape[1]>1:
        k=y.shape[1]//2*2
        z=y[:,:k:2]+y[:,1:k:2]
        y=z if k==y.shape[1] else np.concatenate((z,y[:,-1:]),axis=1)
    return np.divide(y[:,0],np.float32(n),dtype='f4')
def cases(kind):
    if kind in ['relative','thirds','smoke','code50']:
        it=(patterns() if kind=='smoke' else code50() if kind=='code50' else probes(D if kind=='relative' else E,BASE))
        for label,x,z in it:
            # A zero mask represents the all-tie case too, which cannot change.
            yield x[:,1:]>x[:,:1]
        return
    yield from masks(kind,B,M,44,28,5e-7,FIXED)

def main(cache,dest):
    N=2048
    rng=np.random.default_rng(20261221)
    a=rng.integers(B,size=N);b=(a+rng.integers(1,B,size=N))%B
    j=rng.integers(M,size=N);k=(j+rng.integers(1,M,size=N))%M
    row=np.arange(N);ev=Arithmetic(cache);out=[]
    for kind in ['relative','thirds','smoke','code50','uniform_scores','random_half','random_sparse','one_per_row']:
        eps=E.gamma if kind=='thirds' else GAMMA
        total={'thirds':86,'code50':50,'smoke':5}.get(kind,44)
        hits=np.zeros((2,N),int);first=np.full((2,N),total+1)
        for t,mask in enumerate(cases(kind),1):
            d=mask.sum(1)
            ref=target(d)
            y=(1./(1+d).astype('f4'))
            assert y.dtype==np.float32
            full=np.broadcast_to(y,(N,B)).copy()
            clean=tree_mean(y) if kind!='thirds' else y.mean()
            assert abs(Q(float(clean))-ref)<=eps*ref
            da=d[a]-mask[a,j]+mask[a,k]
            db=d[b]-mask[b,k]+mask[b,j]
            for fam,(q,m) in enumerate([(a,da),(b,db)]):
                full[row,q]=1./(1+m).astype('f4')
                v=pairmean(full) if kind!='thirds' else full.mean(1)
                unique,inv=np.unique(v,return_inverse=True)
                flags=np.array([abs(Q(float(y))-ref)>eps*ref for y in unique])[inv]
                hits[fam]+=flags
                first[fam]=np.where((first[fam]>total)&flags,t,first[fam])
                if t in (1,5,24,44,total):
                    sample=int(flags.argmax())
                    x=np.zeros((B,M+1),dtype='f4')
                    x[:,1:]=mask.astype('f4')*2-1
                    x[a[sample],1+j[sample]]=x[a[sample],1+k[sample]]
                    if fam:x[b[sample],1+k[sample]]=x[b[sample],1+j[sample]]
                    obs=(ev.tree(x) if kind!='thirds' else ev.stock(x))
                    assert float(obs)==float(v[sample])
            if t in (1,5,23,24,44,total):
                for fam,label in enumerate(['one_replacement','opposite_two_rows']):
                    out.append(dict(strategy=kind,mutation=label,calls=t,placements=N,detected=(first[fam]<=t).sum(),
                         min_hits=hits[fam].min(),gamma=str(eps),mean='numpy' if kind=='thirds' else 'tree'))
        assert t==total
        print(kind,total,(first<=total).sum(1),hits.min(1),flush=True)
    write(dest/'relative_sensitivity.csv',out)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path.cwd())
    a=p.parse_args()
    main(a.cache,a.out)
