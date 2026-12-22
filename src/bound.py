"""All-input MRR error bound from scalar responses. See README.md for assumptions."""
from fractions import Fraction as Q
from dataclasses import dataclass
from math import isqrt,isfinite
import numpy as np

@dataclass
class Bound:
    calls:int
    witness:float
    ownership:float
    columns:float
    weight:float
    invalid:float
    slack:float
    radius:float
    miss:float

def blocks(B,m):
    """Each callback receives flat semantic slots [positive, negatives] per query."""
    shape=(B,m+1)
    win=np.full(shape,-1,'i4');win[:,0]=0
    order=2*np.broadcast_to(np.arange(B,dtype='i4')[:,None],shape).copy()
    left=order.copy();left[:,0]+=1
    right=-order;right[:,0]+=1
    return left,right,win

def certificate(callback,B,m,weights=None,eps=0.,rounds=0,seed=167):
    """If eps=0 and the oracle returns rationals, all non-sketch arithmetic is exact.
    eps bounds an individual scalar's numerical error. rounds>0 estimates row mass
    via random signs, with the stated miss probability conditional on fixed wiring.
    """
    if B<1 or m<1 or eps<0 or rounds<0:raise ValueError('invalid dimensions')
    w=([Q(1,B)]*B if weights is None else list(map(Q,weights)))
    if len(w)!=B or sum(w)!=1 or min(w)<=0:raise ValueError('invalid weights')
    eps=Q(eps)
    calls=0;worst=Q(0)
    def get(x,target):
        nonlocal calls,worst
        calls+=1
        y=callback(x.ravel().copy())
        if not isfinite(float(y)) or not -eps<=y<=1+eps:
            raise ValueError('scalar not an MRR')
        if isinstance(y,np.generic):y=y.item()
        y=Q(y)
        worst=max(worst,abs(target-y))
        return y

    left,right,win=blocks(B,m)
    u=2-get(left,1)-get(right,1)
    z=get(win,1)
    g=Q(0)
    for j in range(1,m+1):
        win[:,j]=1
        a=get(win,Q(1,2))
        win[:,j]=0
        b=get(win,Q(2,3))
        g+=5*a-6*b+Q(3,2)
        win[:,j]=-1
    t=Q(m,m+1)
    bad=min(1,3*max(0,1-z+eps))

    penalty=(2+11*m)*eps
    if not rounds:
        probes=np.zeros_like(win);probes[:,0]=1
        plus=minus=Q(0)
        for i in range(B):
            probes[i,0]=-1
            a=z-get(probes,1-w[i]*t)-w[i]*t
            plus+=max(a,0);minus+=max(-a,0)
            probes[i,0]=1
        mass=max(plus,minus)
        penalty+=2*B*eps
        extra=Q(max(0,3-m),2)*bad
        miss=0
    else:
        # Bound invalid groups separately. For valid ones the paired signs measure
        # their row weights linearly irrespective of the number of opponents.
        rng=np.random.default_rng(seed)
        maxsign=Q(0)
        all_lost=get(-win,1-t)
        p=np.zeros_like(win)
        for k in range(rounds):
            A=rng.integers(2,size=B).astype(bool)
            p[:,0]=np.where(A,-1,1)
            q=sum((w[i] for i in np.flatnonzero(A)),Q(0))*t
            va=get(p,1-q);vb=get(-p,1-t+q)
            maxsign=max(maxsign,abs(vb-va-2*q+t))
        mass=(abs(1-all_lost-t)+eps+bad+(isqrt(2*B-1)+1)*(maxsign+2*eps+bad))/2
        extra=bad
        miss=(11/12)**rounds
    cap=min(1,max(0,u+g+mass+extra+penalty))
    return Bound(calls,max(0,worst-eps),u,g,mass,extra,penalty,cap,miss)

def fixed_certificate(callback,B,m,weights=None,eps=0):
    """Sharper formula ONLY if each unit takes a true positive token and exactly m
    negative tokens (arbitrary rows, with replacement), with average ties."""
    w=[Q(1,B)]*B if weights is None else list(map(Q,weights))
    if len(w)!=B or sum(w)!=1 or min(w)<=0:raise ValueError('invalid weights')
    left,right,x=blocks(B,m)
    def get(a):
        r=callback(a.ravel().copy())
        if not isfinite(float(r)) or not -eps<=r<=1+eps:raise ValueError('invalid MRR')
        return Q(r.item() if isinstance(r,np.generic) else r)
    u=2-get(left)-get(right)
    d=Q(0)
    for j in range(1,m+1):
        x[:,j]=1
        d+=get(x)-Q(1,2)
        x[:,j]=-1
    W=Q(0)
    x=x*0;x[:,0]=1
    for i in range(B):
        x[i,0]=-1
        W+=abs(1-get(x)-w[i]*Q(m,m+1))/2
        x[i,0]=1
    return min(1,max(0,u+Q(3,2)*d+W+Q(eps)*(2+Q(3*m+B,2))))
