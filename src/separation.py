"""A strong classical comparator: constrain each binary test to <=39 active slots.
It cannot certify arbitrary mixtures. See README.md for the model and cancellation."""
import numpy as np
from fractions import Fraction as Q
from math import ceil
def separating():
    pairs=[(i,(i+d)%50) for d in range(1,20) for i in range(50)]
    codes=[()]+[(i,) for i in range(50)]+pairs[:-1]
    x=np.zeros((50,1000),bool)
    for j,c in enumerate(codes):
        for i in c:x[i,j]=True
    assert len(np.unique(x.T,axis=0))==1000 and x.sum(1).max()==39
    assert ceil((2*1000-2)/(39+1))==50
    assert Q(1,600*40*41)>Q(1,10**6)>Q(1,600*41*42)
    return x
def cases(B,m,independent,seed):
    assert B==600 and m==1000
    codes=separating()
    if independent:
        perm=np.random.default_rng(seed).permuted(np.broadcast_to(np.arange(m),(B,m)),axis=1)
        for v in codes:yield v[perm]
    else:
        for v in codes:yield np.broadcast_to(v,(B,m))
if __name__=='__main__':print('max exposures',separating().sum(1).max())
