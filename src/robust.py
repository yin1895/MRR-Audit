"""A one-sided test for fixed, equally weighted pools of <= B groups.
Supports optimistic, mid-rank and pessimistic ties with one common fixed convention.
A miss bound is conditional on the interface and numerical model in README.md.
"""
from fractions import Fraction as Q
from dataclasses import dataclass
from math import isfinite
import numpy as np

def size(B,m,eps):
    if B<1 or m<1 or eps<0:raise ValueError('check dimensions and tolerance')
    e=Q(eps)*B
    if e>=Q(1,18):raise ValueError('insufficient precision for grouping')
    L=0
    for h in range(1,m+1):
        if 4*e*h*(h+1)>=1 or 2*e*(h+1)*(h+2)>=1:break
        L=h
    if not L:raise ValueError('insufficient precision for a missing slot')
    return L

def gen(B,m,eps,rounds=20,seed=None):
    if B*(m+1)>2**24:
        raise ValueError('check strict order representability for this adapter')
    if rounds<1:raise ValueError('rounds must be positive')
    L=size(B,m,eps)
    rng=np.random.default_rng(seed)
    # Both orders put the positive above the negatives. Every *other* distinct
    # ordered pair is violated by at least one ordering, including negative pairs.
    x=np.arange(B*(m+1),dtype='i4').reshape(B,m+1)
    x[:,0]+=m+1
    # The highest entry of row i must be strictly lower than the first negative
    # in row i+1. The offsets actually used per row are 1, ..., m, m+1.
    yield 'asc',x.copy(),Q(1)
    x=-np.arange(B*(m+1),dtype='i4').reshape(B,m+1)
    yield 'desc',x.copy(),Q(1)
    x.fill(0);x[:,0]=-1
    yield 'all',x.copy(),Q(1,m+1)
    for r in range(rounds):
        rows=rng.integers(0,2,size=B,dtype='i4')
        x.fill(0);x[:,0]=1-2*rows
        loss=Q(m,m+1)
        want=Q(int(rows.sum()),B)
        yield 'cut-'+str(r),x.copy(),1-loss*want
        yield 'other-'+str(r),-x,1-loss*(1-want)
        for j in range(1,1+m,L):
            width=min(L,m-j+1)
            x.fill(-1);x[:,0]=0
            mask=rng.integers(0,2,size=(B,width),dtype='i4')
            x[:,j:j+width]=mask*2-1
            counts=np.bincount(mask.sum(1),minlength=width+1)
            answer=sum(Q(int(k),i+1) for i,k in enumerate(counts) if k)/B
            yield f'columns-{r}-{j}',x.copy(),answer

@dataclass
class Check:
    passed:bool
    calls:int
    key:str
    largest_error:float
    width:int
    miss_if_incorrect:float

def check(fn,B,m,eps,rounds=20,seed=None):
    eps=Q(eps);L=size(B,m,eps);worst=Q(0)
    for count,(key,x,z) in enumerate(gen(B,m,eps,rounds,seed),1):
        y=fn(x.ravel())
        if not isfinite(float(y)):
            raise ValueError('nonfinite scalar')
        y=Q(y.item() if isinstance(y,np.generic) else y)
        gap=abs(y-z)
        worst=max(worst,gap)
        if gap>eps:return Check(False,count,key,float(worst),L,0.)
    return Check(True,count,'pass',float(worst),L,2.**(-rounds))

if __name__=='__main__':
    from rankcheck import Design
    m,B=11,7
    oracle=Design([m]*B).exact_value
    print(check(oracle,B,m,0,20,31))
    def wrong(x):
        y=x.copy();y[1]=y[2];return oracle(y)
    print(check(wrong,B,m,0,20,31))
