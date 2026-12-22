"""Deterministic exact detection with arbitrary positive weights and pooled pairs.
The binary matrices use the d=2 recursion in Knop, Pilipczuk & Wrochna (STACS 2019,
full paper https://arxiv.org/abs/1811.01296 Lemma 7), starting from identity.
The additional step is the reduction via the two weighted reciprocal responses.
"""
from fractions import Fraction as Q
from itertools import combinations_with_replacement
import csv
import numpy as np
from bound import blocks

def matrix(m):
    if m<1:raise ValueError()
    A=np.ones((1,1),'i1')
    while A.shape[1]<m:
        k,n=A.shape
        M=np.zeros((2*k+2,2*n+k),'i1')
        M[:k,:n]=A;M[:k,n:2*n]=A;M[:k,2*n:]=np.eye(k,dtype='i1')
        M[k:2*k,:n]=A;M[k:2*k,n:2*n]=1-A
        M[-2,n:2*n]=1;M[-1,2*n:]=1
        A=M
    # Remove redundant copies, trivial rows and complements. The total count
    # is already known to be m after the two moment tests.
    A=A[:,:m].copy()
    A[A[:,0]==1]=1-A[A[:,0]==1]
    A=np.unique(A[A.any(1)],axis=0)
    return A

def probes(B,m,weights=None):
    w=[Q(1,B)]*B if weights is None else list(map(Q,weights))
    if len(w)!=B or min(w)<=0 or sum(w)!=1:raise ValueError('invalid weights')
    a,b,x=blocks(B,m)
    yield 'up',a,Q(1)
    yield 'down',b,Q(1)
    yield 'lose',-x,Q(1,m+1)
    yield 'tie',x*0,Q(2,m+2)
    x[:]=0;x[:,0]=1
    for i in range(B):
        x[i,0]=-1
        yield 'row',x.copy(),1-w[i]*Q(m,m+1)
        x[i,0]=1
    x[:,0]=0
    for mask in matrix(m):
        h=int(mask.sum())
        x[:,1:]=2*mask-1
        yield 'set',x.copy(),Q(1,1+h)
        yield 'complement',-x,Q(1,1+m-h)

def verify(fn,B,m,weights=None):
    for i,(tag,x,want) in enumerate(probes(B,m,weights),1):
        y=fn(x.ravel())
        if not isinstance(y,(Q,int)):raise ValueError('rational arithmetic only')
        if y!=want:return i,tag,y,want
    return i,'pass',None,None

def test():
    out=[]
    for m in [*range(1,11),20,100,500,1000,2000,5000]:
        A=matrix(m)
        n=0;err=0
        if m<=10:
            for mult in combinations_with_replacement(range(m),m):
                counts=np.bincount(mult,minlength=m)
                n+=1;err+=int((not np.any(A@(counts-1)))!=bool((counts==1).all()))
            assert not err
        p=2*A.shape[0]
        out.append(dict(width=m,masks=len(A),binary_calls=p,calls_B600=p+604,
                        histograms=n,incorrect=err))
    with open('exact_matrix.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    from rankcheck import Design
    d=Design([20]*5)
    assert verify(d.exact_value,5,20)[1]=='pass'
    def subtle(x):
        y=x.copy();y[10]=y[11]
        return d.exact_value(y)
    assert verify(subtle,5,20)[1]=='set'
    print('B=600, m=1000',next(a for a in out if a['width']==1000))
    print('histograms',sum(z['histograms'] for z in out))
if __name__=='__main__':test()
