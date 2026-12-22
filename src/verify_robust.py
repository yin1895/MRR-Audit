"""Enumerate small pooled programs and exact worst possible one-round escape
probability under bounded deterministic oracle errors. No simulation of a p-value.
"""
import math,csv
from fractions import Fraction as Q
from itertools import product,combinations_with_replacement as multisets
import numpy as np
from robust import size,gen

def after_order(B,m,tol):
    """Every ordered pair that survives the two tests is a target-to-own-negative
    pair, or an always-zero optimistic self-comparison. Checking singleton pools
    suffices because penalties of other comparisons are nonnegative."""
    probes=gen(B,m,tol,1,seed=1)
    a=next(probes)[1].ravel();b=next(probes)[1].ravel()
    n=len(a)
    for alpha in (Q(0),Q(1,2),Q(1)):
        for i in range(n):
            for j in range(n):
                true=(i//(m+1)==j//(m+1) and i%(m+1)==0 and j%(m+1)>0)
                d=max(alpha if v[j]==v[i] else Q(int(v[j]>v[i])) for v in (a,b))
                passable=d/(1+d)/B<=2*tol
                assert passable==(true or (i==j and not alpha))
    return 3*n*n

def masks(B,m,L):
    rows=np.array(list(product(range(2),repeat=B)),int)
    yield np.ones((1,B*m),int)
    yield np.repeat(rows,m,axis=1)
    for j in range(0,m,L):
        h=min(L,m-j)
        z=np.array(list(product(range(2),repeat=B*h)),int)
        a=np.zeros((len(z),B,m),int)
        a[:,:,j:j+h]=z.reshape(-1,B,h)
        yield a.reshape(-1,B*m)
def run(B,m,cap,tol):
    L=size(B,m,tol);p=after_order(B,m,tol)
    items=np.array([np.bincount(x,minlength=B*m) for w in range(cap+1) for x in multisets(range(B*m),w)])
    true=np.repeat(np.eye(B,dtype=int),m,axis=1)
    golden=sorted([int(np.flatnonzero((items==z).all(1))[0]) for z in true])
    scale=math.lcm(*range(1,max(cap,m)+2))
    probs=[];all_count=0;legal=0
    for K in range(1,B+1):
        ids=np.array(list(multisets(range(len(items)),K)),dtype='i4')
        ok=(ids==golden).all(1) if K==B else np.zeros(len(ids),bool)
        all_count+=len(ids);legal+=int(ok.sum())
        hits=np.ones(len(ids),'i8')
        total=1
        for j,x in enumerate(masks(B,m,L)):
            val=scale//(1+items@x.T)
            expected=(scale//(1+true@x.T)).sum(0)
            denom=scale*K*B
            for start in range(0,len(ids),600):
                z=ids[start:start+600]
                gap=np.abs(val[z].sum(1)*B-expected*K)
                allow=gap*tol.denominator<=2*tol.numerator*denom
                if j==1:allow=allow&allow[:,::-1] # complement
                hits[start:start+len(z)]*=allow.sum(1)
            total*=len(x)
        assert (hits[ok]==total).all()
        assert (hits[~ok]*2<=total).all()
        probs.append(Q(int(hits[~ok].max()),total))
    return dict(B=B,m=m,max_pairs=cap,eps=str(tol),block=L,ordered_pair_policy_checks=p,
                systems=all_count,correct=legal,incorrect=all_count-legal,
                worst_one_round=str(max(probs)),violations=0)

if __name__=='__main__':
    out=[]
    for B,m,k in [(1,3,6),(2,1,4),(2,2,5),(2,3,4),(3,2,3)]:
        for a in (Q(0),Q(1,100),Q(1,19)):
            z=run(B,m,k,a/B)
            out.append(z)
            print(z['systems'],B,m,z['eps'],z['worst_one_round'])
    with open('robust_verify.csv','w',newline='') as f:
        o=csv.DictWriter(f,fieldnames=out[0]);o.writeheader();o.writerows(out)
    print('families',sum(z['systems'] for z in out)//3,'regimes',len(out))
