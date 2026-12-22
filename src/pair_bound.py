"""Audit pooled arbitrary ordered pairs with one scalar per call.

See README.md for the model. The bounded-count mode is conditional on a verified
upper bound on the number of uniformly averaged groups and the numeric contract.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite
import numpy as np
from bound import blocks

@dataclass
class Audit:
    calls:int
    observed_max:Q
    witness:Q
    ordering:Q
    columns:Q
    mixing:Q
    row_mass:Q
    roles:Q
    slack:Q
    radius:Q
    K:int
    gamma:Q
    order_ratio:Q
    column_ratio:Q
    split_ratio:Q
    row_ratio:Q
    exact_wiring:bool

def fp32(k):
    # <=k-1 additions, one reciprocal, normalization and spare roundings.
    n=k+5
    if n<=5 or 2*n>=2**24:raise ValueError('check K and the arithmetic model')
    return Q(n,2**24-n)

def audit(callback,B,m,eps=0,weights=None,K=0,gamma=None):
    """For eps mode, one gets a uniform absolute deviation bound for arbitrary
    positive normalized weights. In K mode *also* run the separate, conditional
    equivalence check for at most K uniformly weighted groups and uniform target.
    eps and gamma specify distinct numerical models, see README.md.
    """
    if min(B,m)<1 or eps<0 or K<0:raise ValueError('invalid parameters')
    w=[Q(1,B)]*B if weights is None else list(map(Q,weights))
    if len(w)!=B or sum(w)!=1 or min(w)<=0 or (K and len(set(w))!=1):
        raise ValueError('check weights')
    if K and K<B:raise ValueError('fewer groups than rows precludes exact equivalence')
    gm=Q(0) if not K else (fp32(K) if gamma is None else Q(gamma))
    if not 0<=gm<1:raise ValueError('relative error')
    eps=Q(eps)
    calls=0;worst=Q(0)
    def get(x,target):
        nonlocal calls,worst
        calls+=1
        y=callback(x.ravel().copy())
        if not isfinite(float(y)):raise ValueError('invalid result')
        y=Q(y.item() if isinstance(y,np.generic) else y)
        if not 0<=y<=1+max(eps,gm):raise ValueError('out of range')
        worst=max(worst,abs(y-target))
        return y
    def low(y):return max(Q(0),y/(1+gm))
    def high(y):return min(Q(1),y/(1-gm))
    up,down,x=blocks(B,m)
    u0=get(up,1);u1=get(down,1)
    U=2-u0-u1
    r1=2*K*(2-low(u0)-low(u1))
    z=get(x,1)
    g=Q(0);r2=Q(0)
    for j in range(1,m+1):
        x[:,j]=1
        a=get(x,Q(1,2))
        x[:,j]=0
        b=get(x,Q(2,3))
        x[:,j]=-1
        g+=5*a-6*b+Q(3,2)
        r2=max(r2,6*K*(5*high(a)-6*low(b)+Q(3,2)))
    x[:]=0;x[:,0]=-1
    t=Q(m,m+1)
    lost=get(x,1-t)
    x[:,0]=1
    f=[]
    for i in range(B):
        x[i,0]=-1
        f.append(get(x,1-w[i]*t))
        x[i,0]=1
    d=[1-y-q*t for y,q in zip(f,w)]
    W=max(sum(max(y,0) for y in d),sum(max(-y,0) for y in d))
    R=sum(1-y for y in f)-(1-lost)
    role=Q(3,2)*(1-z)
    slack=eps*(2+11*m+3*(B+1)+B+Q(3,2))
    cap=min(Q(1),max(Q(0),U+g+3*R+W+role+slack))
    raw=worst
    r3=r4=Q(0)
    if K:
        # Separate bits, no reliance on the per-scalar absolute eps budget here.
        # These extra calls are not used in the quantitative bound.
        for bit in range((B-1).bit_length()):
            select=((np.arange(B)>>bit)&1).astype(bool)
            x[:,0]=np.where(select,-1,1)
            mass=Q(int(select.sum()),B)
            a=get(x,1-t*mass)
            b=get(-x,1-t*(1-mass))
            r3=max(r3,3*K*(1+high(lost)-low(a)-low(b)))
        r4=K*(high(max(f))-low(min(f)))/t
    ok=bool(K and max(r1,r2,r3,r4)<1)
    return Audit(calls,worst,max(Q(0),raw-eps),U,g,R,W,role,slack,cap,
                 K,gm,r1,r2,r3,r4,ok)

def demo():
    B,m=3,4
    def ref(x):
        y=x.reshape(B,m+1)
        d=((y[:,1:]>=y[:,0,None]).sum(1)+(y[:,1:]>y[:,0,None]).sum(1))
        return sum(Q(2,2+int(t)) for t in d)/B
    def pooled(x):
        y=x.reshape(B,m+1)
        d=(y[:,1:]>=y[:,0,None]).sum()+(y[:,1:]>y[:,0,None]).sum()
        return Q(2,2+int(d))
    a=audit(ref,B,m,K=B)
    b=audit(pooled,B,m,K=B)
    assert a.radius==0 and a.exact_wiring and b.witness>0 and not b.exact_wiring
    print('correct',a.calls,'calls, radius',a.radius,'pooled, witness',b.witness)
if __name__=='__main__':demo()
