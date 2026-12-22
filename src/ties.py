"""Bounds for two fixed score vectors with the same single target and shared tie priority.
The case of a total order independent of the two scorers is distinct from argsort policies.
"""
from dataclasses import dataclass
import numpy as np
from itertools import permutations,product
import math
from fractions import Fraction as Q

@dataclass(frozen=True)
class Description:
    rank:int
    peers:np.ndarray
    ties:int

    def every(self,k):
        """Best, worst, mean for uniform random order."""
        k=k or len(self.peers)
        top=self.rank;bottom=top+self.ties
        return (1/top if top<=k else 0.,1/bottom if bottom<=k else 0.,
                math.fsum(1/i for i in range(top,min(k,bottom)+1))/(1+self.ties))

def describe(x,target=0):
    x=np.asarray(x)
    if x.ndim!=1 or not 0<=target<len(x) or not np.isfinite(x).all():
        raise ValueError('need a finite 1D vector and one target')
    mask=x==x[target];mask[target]=False
    return Description(1+int((x>x[target]).sum()),mask,int(mask.sum()))

def corners(a,b,c,k):
    """Extrema when both ranks increase together by a count in [0,c]."""
    active={0,c}
    if k:
        for x in [k-a,k-b]:
            for j in (x,x+1):
                if 0<j<c:active.add(j)
    rr=lambda j:Q(1,j) if k==0 or j<=k else Q(0)
    v=[(rr(a+i)-rr(b+i),i) for i in sorted(active)]
    return min(v),max(v)

def paired(a,b,k=0):
    if a.peers.shape!=b.peers.shape or k<0:raise ValueError('check alignment and cutoff')
    c=int((a.peers & b.peers).sum())
    low,nl=corners(a.rank+a.ties-c,b.rank,c,k)[0]
    high,nh=corners(a.rank,b.rank+b.ties-c,c,k)[1]
    return low,high,nl,nh

def witnesses(a,b,k=0,target=0):
    """Produce explicit shared orders attaining the lower and upper gaps."""
    low,high,nl,nh=paired(a,b,k)
    both=np.flatnonzero(a.peers & b.peers)
    out=[]
    for prefix,size in ((a.peers & ~b.peers,nl),(b.peers & ~a.peers,nh)):
        select=prefix.copy();select[both[:size]]=True
        left=np.flatnonzero(select)
        select[target]=True
        out.append(np.r_[left,target,np.flatnonzero(~select)])
    return out

def exhaustive():
    total=0
    for n in (2,3,4,5):
        before=[]
        for p in permutations(range(n)):
            before.append([int(p.index(t)<p.index(0)) for t in range(n)])
        before=np.array(before)
        A=[describe((0,)+x) for x in product((-1,0,1),repeat=n-1)]
        d=math.lcm(*range(1,n+1))
        for k in (0,*range(1,n)):
            tab=np.array([0]+[d//i if not k or i<=k else 0 for i in range(1,n+1)])
            rr=[tab[t.rank+before@t.peers] for t in A]
            for i,a in enumerate(A):
                for j,b in enumerate(A):
                    vals=rr[i]-rr[j]
                    lo,hi,*_=paired(a,b,k)
                    assert (lo*d,hi*d)==(vals.min(),vals.max())
                    for order,bound in zip(witnesses(a,b,k),(lo,hi)):
                        assert np.array_equal(np.sort(order),np.arange(n))
                        ids=order[:order.tolist().index(0)]
                        val=lambda s:tab[s.rank+int(s.peers[ids].sum())]
                        assert val(a)-val(b)==bound*d
                    total+=1
    print('All pairs of target-relative ternary vectors and cutoffs through 5 candidates:',total,'cases')
if __name__=='__main__':exhaustive()
