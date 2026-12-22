"""Scalar equivalence tests under a relative readout contract.

The input is a fresh binary32 matrix with one target in column zero. As in
audit_mrr.randomized, there must be <=B equally weighted groups, fixed pairs,
and a fixed shared tie rule (0, 1/2, or 1). An implementation chosen after
seeing a deterministic test seed is NOT covered by the probability bound.
The arithmetic model must be established separately. This file uses NumPy.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb,isfinite
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import robust

def tree_gamma(B,precision=24):
    """Exact ranks, one reciprocal, balanced sum, one division, no exceptional arithmetic."""
    if not isinstance(B,int) or not isinstance(precision,int) or min(B,precision)<1:
        raise ValueError('B and precision must be positive integers')
    ops=(B-1).bit_length()+2
    if B>2**precision or ops>=2**precision:raise ValueError('unsupported arithmetic')
    return Q(ops,2**precision-ops)

@dataclass(frozen=True)
class Design:
    B:int
    m:int
    gamma:Q
    risk_bits:int
    rounds:int
    blocks:int
    width:int
    low:int
    high:int
    detect:Q

    @property
    def cuts(self):return min((self.B-1).bit_length(),self.risk_bits)

    @property
    def calls(self):return 3+2*self.cuts+self.blocks*self.rounds

    @property
    def risk(self):
        mix=Q(0) if self.cuts==(self.B-1).bit_length() else Q(1,2**self.cuts)
        return max(mix,(1-self.detect)**self.rounds)

def design(B,m,gamma,risk_bits=20,window=None,parts=1):
    """Default uses fixed background columns. Optional window on balanced blocks.

    A window (a,b) conditions each row of the active block to have a..b ones.
    Both separation conditions are checked exactly. Low-probability windows
    are declined to keep rejection sampling economical.
    """
    g=Q(gamma)
    if any(not isinstance(v,int) for v in (B,m,risk_bits)) or B<1 or m<2 or risk_bits<2:
        raise ValueError('bad dimensions or risk level')
    if B*(m+1)>2**24:raise ValueError('strict orders not representable in this adapter')
    if g<0 or B*g>=Q(1,18):raise ValueError('relative error outside theorem')
    if type(parts)!=int or not 1<=parts<=m:raise ValueError('bad number of parts')
    if window is None:
        if parts!=1:raise ValueError('parts requires a window')
        t=m//2 if g==0 else min(m//2,int(Q(1,16)/(B*g)))
        a,b=t,2*t
        blocks=(m+t-1)//t
        detect=Q(1,2)
    else:
        t=m
        a,b=window
        if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=m:
            raise ValueError('bad window')
        blocks=parts
        detect=Q(1)
        for length in {m//parts,(m+parts-1)//parts}:
            if b>length:raise ValueError('window exceeds block')
            total=sum(comb(length,k) for k in range(a,b+1))
            if 100*total<2**length:raise ValueError('impractical rejection probability')
            mass=Q(sum(comb(length-1,k-1) for k in range(a+1,b+1)),total)
            detect=min(detect,mass)
    if Q(a+1,B*b*(b+1))<=4*g/(1+g)**2:raise ValueError('insufficient omission contrast')
    if Q(a+1,B*(b+1)*(b+2))<=2*g/(1+g):raise ValueError('insufficient duplicate contrast')
    rounds=risk_bits
    if not 0<detect<=Q(1,2):raise AssertionError('pair mass')
    while (1-detect)**rounds>Q(1,2**risk_bits):rounds+=1
    d=Design(B,m,g,risk_bits,rounds,blocks,t,a,b,detect)
    assert d.risk<=Q(1,2**risk_bits)
    return d

def target(nums):
    hist=np.bincount(np.asarray(nums,dtype='i8'))
    return sum(Q(int(v),i+1) for i,v in enumerate(hist) if v)/len(nums)

def fresh_mask(rng,B,m,low,high):
    mask=np.empty((B,m),dtype=np.int8)
    todo=np.arange(B)
    while len(todo):
        z=rng.integers(2,size=(len(todo),m),dtype=np.int8)
        count=z.sum(axis=1)
        good=(count>=low)&(count<=high)
        mask[todo[good]]=z[good]
        todo=todo[~good]
    return mask

def probes(d,seed=None):
    """Precondition d is an immutable Design made by design()."""
    B,m,t=d.B,d.m,d.width
    rng=np.random.default_rng(seed)
    # The strict orders and the common all-lose input.
    std=robust.gen(B,m,0,1,seed=0)
    for _ in range(3):
        name,x,y=next(std)
        yield name,x.astype('f4'),y
    loss=Q(m,m+1)
    for i in range(d.cuts):
        if d.cuts==(B-1).bit_length():
            split=((np.arange(B)>>i)&1)
        else:
            split=rng.integers(2,size=B)
        x=np.zeros((B,m+1),dtype='f4')
        x[:,0]=1-2*split
        n=int(split.sum())
        # Yield fresh arrays, even if the callback modifies its input.
        yield 'cut-'+str(i),x.copy(),1-loss*Q(n,B)
        yield 'complement-'+str(i),-x,1-loss*Q(B-n,B)
    starts=([idx*m//d.blocks for idx in range(d.blocks+1)]
            if t==m else list(range(0,m,t))+[m])
    assert len(starts)==d.blocks+1
    for trial in range(d.rounds):
        for j,end in zip(starts,starts[1:]):
            x=np.full((B,m+1),-1,dtype='f4')
            x[:,0]=0
            if t==m:
                z=fresh_mask(rng,B,end-j,d.low,d.high)
                x[:,1+j:1+end]=2*z-1
                count=z.sum(1)
            else:
                k=min(t,m-j)
                # Next t columns modulo m are disjoint from this block.
                support=(np.arange(t)+j+k)%m
                x[:,support+1]=1
                z=rng.integers(2,size=(B,k),dtype=np.int8)
                x[:,1+j:1+j+k]=2*z-1
                count=t+z.sum(1)
            assert int(count.min())>=d.low and int(count.max())<=d.high
            yield f'columns-{trial}-{j}',x,target(count)

@dataclass(frozen=True)
class Result:
    passed:bool
    calls:int
    last_test:str
    largest_rel:float
    miss_bound:float

def audit(callback,d,seed=None):
    """Test |output - target| <= gamma * target with exact rational references."""
    biggest=Q(0)
    for count,(name,x,want) in enumerate(probes(d,seed),1):
        y=callback(x)
        if isinstance(y,np.generic):y=y.item()
        if not isfinite(float(y)):raise ValueError('nonfinite response')
        err=abs(Q(y)-want)/want
        biggest=max(biggest,err)
        if err>d.gamma:return Result(False,count,name,float(biggest),0.)
    assert count==d.calls
    return Result(True,count,'pass',float(biggest),float(d.risk))

def tree_mean(values):
    """Specified binary32 summation, no reliance on an undocumented default tree."""
    v=np.asarray(values)
    if v.ndim!=1 or not len(v) or v.dtype!=np.float32 or not np.isfinite(v).all():
        raise ValueError('expected a finite binary32 vector')
    b=len(v)
    if b>2**24:raise ValueError('normalizer not covered')
    while len(v)>1:
        n=len(v)//2*2
        new=np.add(v[:n:2],v[1:n:2],dtype=np.float32)
        v=np.concatenate((new,v[-1:])) if n<len(v) else new
    return np.divide(v[0],np.float32(b),dtype=np.float32)

def reference(x):
    pos=x[:,:1]
    twice=(x[:,1:]>pos).sum(1)+(x[:,1:]>=pos).sum(1)
    if int(twice.max())+2>2**24:raise ValueError('rank outside exact range')
    r=(1+.5*twice).astype('f4')
    return tree_mean(np.divide(np.float32(1),r,dtype='f4'))

if __name__=='__main__':
    d=design(600,1000,tree_gamma(600),window=(430,500))
    print('gamma',float(d.gamma),'detect >=',float(d.detect),'rounds',d.rounds,'calls',d.calls)
    print('Replay with a fixed seed',audit(reference,d,seed=20261222))
