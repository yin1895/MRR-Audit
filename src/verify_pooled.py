"""Independent integer verification of the local pair inequality, no numeric tolerance.
For each pool enumerate arbitrary multisets of up to k ordered comparisons. Include
self-edges and mixed positives. Bound the per-unit residual in a larger box for
out-of-role or mixed pools, and exactly enumerate single-row legal-role cases.
"""
import math,sys,csv
import numpy as np
from itertools import product,combinations_with_replacement as combos
from fractions import Fraction as Q
from pair_bound import audit
from robust import check

def local(B,m,k):
    n=B*(m+1)
    den=math.lcm(*range(1,2*max(k,m)+3))
    # All reported quantities stored at twice the common denominator.
    S=2*den
    rank=np.array([2*S//(2+l) for l in range(2*k+1)],'i8')
    def base():return np.zeros((B,m+1),int)
    up=base()+np.arange(B)[:,None]*2;dn=-up
    up[:,0]+=1;dn[:,0]+=1
    win=base();win[:,0]=1
    feats=[up,dn,win,-win]
    for i in range(B):
        x=win.copy();x[i,0]=-1;feats.append(x)
    for j in range(1,m+1):
        x=base()-1;x[:,0]=0;x[:,j]=1;feats.append(x.copy())
        x[:,j]=0;feats.append(x)
    p=np.asarray(feats).reshape(len(feats),n)
    scores=((p[:,:,None]<p[:,None,:]).astype('i2')*2+(p[:,:,None]==p[:,None,:])).reshape(len(p),n*n)
    # Include every possible ordered edge between two score slots.
    worst=10**20;total=wrong=mixed=joint=0
    for d in range(k+1):
        C=np.array(list(combos(range(n*n),d)),dtype='i4').reshape(-1,d) if d else np.zeros((1,0),'i4')
        t=rank[scores[:,C].sum(-1)]
        U=2*S-t[0]-t[1]
        R=(S-t[4:4+B]).sum(0)-(S-t[3])
        G=5*t[4+B::2]-6*t[5+B::2]+3*S//2
        assert (G>=0).all() and (R>=0).all()
        cap=U+3*R+G.sum(0)+3*(S-t[2])//2
        src=C//n;dst=C%n
        valid=((src%(m+1)==0)&(dst%(m+1)!=0)).all(1)
        split=valid&(src!=src[:,:1]).any(1)
        # Invalid or split pools: exact loss lies in [0,1], each h_i in [0,1].
        hi=np.maximum(S,(S-t[4:4+B]).sum(0))
        multi=~valid|split
        assert (cap[multi]>=hi[multi]).all()
        if multi.any():worst=min(worst,int(min(cap[multi]-hi[multi])))
        # Legal, unsplit pool, including cross-row candidates. Exhaust over all
        # comparisons to the chosen positive. No relaxation for these.
        if d:
            for idx in np.flatnonzero(valid&~split):
                rid=src[idx,0]//(m+1)
                mine=np.arange(1,m+1)+rid*(m+1)
                vals=np.unique(np.r_[mine,dst[idx]])
                z=np.array(list(product(range(3),repeat=len(vals))),int)
                a=z[:,np.searchsorted(vals,dst[idx])].sum(1)
                h=z[:,np.searchsorted(vals,mine)].sum(1)
                # h_i = h/(2+h) * (m+1)/m. Multiply through before comparing.
                rhs=(2+h)*m
                err=np.abs((S-rank[a])*rhs-(S-t[4+rid,idx])*h*(m+1))
                assert (err<=cap[idx]*rhs).all()
                joint+=len(a);worst=min(worst,int(((cap[idx]*rhs-err)//rhs).min()))
        total+=len(C);wrong+=int((~valid).sum());mixed+=int(split.sum())
    return dict(B=B,m=m,k=k,pools=total,illegal_roles=wrong,split=mixed,
                exact_states=joint,min_scaled_slack=worst,violations=0)

def mixed_checks():
    rng=np.random.default_rng(91)
    B,m=2,2
    grids=np.array(list(product([-1,0,1],repeat=6)),'i4')
    y=grids.reshape(-1,B,m+1)
    zs=(y[:,:,1:]>y[:,:,:1]).sum(2)+(y[:,:,1:]>=y[:,:,:1]).sum(2)
    den=math.lcm(*range(1,17))
    ir=np.array([den*2//i for i in range(2,17)])
    target=ir[zs].sum(1)
    results=[]
    good=[[(0,1),(0,2)],[(3,4),(3,5)]]
    tests=[good,[good[0]+good[1]],[[*good[0],(0,0)],good[1]],
           [[(0,1),(0,1)],good[1]], [good[0],good[0],good[1],good[1]]]
    for n in range(500):
        k=int(rng.integers(1,7))
        tests.append([[tuple(s) for s in rng.integers(6,size=(int(rng.integers(0,8)),2))] for j in range(k)])
    for ii,groups in enumerate(tests):
        k=len(groups)
        u=rng.integers(1,100,size=k) if ii>=5 else np.ones(k,int)
        def scaled(x):
            value=0
            for q,g in zip(u,groups):
                comp=0
                for a,b in g:comp=comp+2*(x[...,b]>x[...,a])+(x[...,b]==x[...,a])
                value+=q*ir[comp]
            return value
        calc=lambda x:Q(int(scaled(x)),int(den*u.sum()))
        v=audit(calc,B,m,eps=0,K=k if ii<5 and k>=B else 0,gamma=0)
        mx=Q(int(np.abs(2*scaled(grids)-target*u.sum()).max()),int(2*den*u.sum()))
        assert mx<=v.radius
        if ii<5:
            assert v.exact_wiring==(ii in (0,4))
            if k<=B: assert check(calc,B,m,0,12,19).passed==(ii==0)
        results.append(dict(fixture=ii,pools=k,tri_score_max=float(mx),upper=float(v.radius),witness=float(v.witness)))
    return results

def save(path,rows):
    with open(path,'w',newline='') as f:
        o=csv.DictWriter(f,fieldnames=rows[0]);o.writeheader();o.writerows(rows)
if __name__=='__main__':
    rows=[]
    for setting in [(1,1,4),(1,3,4),(2,1,4),(2,2,3),(2,3,3),(3,1,3),(3,2,3)]:
        a=local(*setting);rows.append(a);print(a,flush=True)
    save('pair_local.csv',rows)
    records=mixed_checks();save('pair_mixtures.csv',records)
    print('total',sum(x['pools'] for x in rows),'mixtures',len(records))
