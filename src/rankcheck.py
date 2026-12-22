"""Scalar tests of average-tie MRR over fixed lists. No framework dependencies beyond numpy.

An adapter accepts a flat array of *semantic* score slots in query order:
[p0,n00,...,n0m, p1,n10,...]. It returns the scalar MRR computed via its actual path.
'deterministic' describes the probes, not the arithmetic. Only exact arithmetic with
atol=0 and the assumptions in README.md support an exact certificate.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Callable
import numpy as np

@dataclass(frozen=True)
class Finding:
    check: str
    expected: object
    obtained: object
    error: float

@dataclass
class Report:
    calls: int
    failures: list
    @property
    def ok(self):return not self.failures

class Design:
    def __init__(self,sizes,weights=None):
        self.m=np.asarray(sizes,dtype='i8')
        if self.m.ndim!=1 or not len(self.m) or np.any(self.m<=0):
            raise ValueError('One or more negatives per query required')
        if not np.array_equal(sizes,self.m):
            raise ValueError('Fanouts must be integers')
        self.n=len(self.m);self.lengths=self.m+1
        self.start=np.r_[0,self.lengths.cumsum()[:-1]]
        self.total=int(self.lengths.sum())
        if weights is None:self.w=[Q(1,self.n)]*self.n
        else:self.w=[Q(w) for w in weights]
        if len(self.w)!=self.n or min(self.w)<=0 or sum(self.w)!=1:
            raise ValueError('Weights must be positive rationals summing to 1')
        self.own=np.repeat(np.arange(self.n),self.lengths)
        self.col=np.arange(self.total)-self.start[self.own]
        self.neg=np.flatnonzero(self.col)
        self.fan=np.unique(self.m)
        self.loss=[w*Q(int(m),int(m)+1) for m,w in zip(self.m,self.w)]
        self.tie=[w*Q(int(m),int(m)+2) for m,w in zip(self.m,self.w)]
        self.homogeneous=len(self.fan)==1

    def exact_value(self,x):
        """Independent slow rational oracle for testing the probe generator."""
        assert len(x)==self.total
        s=Q(0)
        for i,j,w in zip(self.start,self.m,self.w):
            z=x[i+1:i+j+1]
            h=2*int(np.count_nonzero(z>x[i]))+int(np.count_nonzero(z==x[i]))
            s+=w*Q(2,2+h)
        return s

    def probes(self,strategy='deterministic',rounds=32,seed=101):
        if strategy not in ('deterministic','randomized') or rounds<1:raise ValueError(strategy)
        a=2*self.own
        hi=a.copy();hi[self.start]+=1
        lo=-a;lo[self.start]+=1
        yield 'forward',hi,Q(1)
        yield 'reverse',lo,Q(1)
        # Bucket moments. Global moments suffice in randomized mode,
        # followed by checks of the separate losses of individual queries.
        win=np.full(self.total,-1,dtype='i4');win[self.start]=0
        lose=-win
        if strategy=='deterministic':
            for m in self.fan:
                take=self.m==m
                rows=take[self.own]
                x=win.copy();x[rows]=lose[rows]
                yield f'width-{m}',x,1-sum(self.loss[i] for i in np.flatnonzero(take))
                x=win.copy();x[rows]=0
                yield f'tie-{m}',x,1-sum(self.tie[i] for i in np.flatnonzero(take))
            # The last row of each fanout group follows by subtraction.
            last=set(int(np.flatnonzero(self.m==j)[-1]) for j in self.fan)
            for i in range(self.n):
                if i in last:continue
                p=self.start[i]+1
                x=win.copy();x[p:p+self.m[i]]=1
                yield f'row-{i}',x,1-self.loss[i]
            # Expose one true negative slot (one per applicable row).
            for j in range(1,int(self.m.max())+1):
                valid=np.flatnonzero(self.m>=j)
                x=win.copy()
                x[self.start[valid]+j]=1
                yield f'slot-{j}',x,1-sum(self.w[i] for i in valid)/2
            return

        yield 'width-all',lose,1-sum(self.loss)
        yield 'tie-all',win*0,1-sum(self.tie)
        rng=np.random.default_rng(seed)
        for turn in range(rounds):
            state=rng.integers(3,size=self.n)
            x=np.array([-1,1,0],dtype='i4')[state[self.own]]
            x[self.start]=0
            yield f'mass-{turn}',x,1-sum((Q(0),a,b)[r] for r,a,b in zip(state,self.loss,self.tie))
            # Independent uniform balanced signs in each query. For an odd number
            # of negatives the extra slot ties the positive.
            x=np.zeros(self.total,dtype='i4')
            for m0 in self.fan:
                m=int(m0);rows=self.start[self.m==m]
                base=np.zeros(m,dtype='i4')
                base[:m//2]=1;base[m//2:2*(m//2)]=-1
                z=rng.permuted(np.broadcast_to(base,(len(rows),m)),axis=1)
                x[rows[:,None]+np.arange(1,m+1)]=z
            yield f'half-{turn}',x,1-sum(self.tie)
            yield f'complement-{turn}',-x,1-sum(self.tie)

    def audit(self,callback:Callable,strategy='deterministic',rounds=32,seed=101,atol=0.,stop=True):
        findings=[]
        for count,(key,x,ideal) in enumerate(self.probes(strategy,rounds,seed),1):
            try:
                got=callback(x)
                if isinstance(got,(Q,int)):
                    gap=float(abs(ideal-got));bad=(ideal!=got if atol==0 else gap>atol)
                else:
                    gap=abs(float(ideal)-float(got));bad=not np.isfinite(gap) or gap>atol
                if bad:findings.append(Finding(key,ideal,got,gap))
            except Exception as exc:
                findings.append(Finding(key,ideal,type(exc).__name__+' '+str(exc)[:100],float('inf')))
            if stop and findings:break
        return Report(count,findings)

def scalar_reference(design,x):
    z=x[design.start][design.own]
    loss=(x>z).astype('f8')+.5*(x==z)
    loss[design.start]=0
    rr=1/(1+np.add.reduceat(loss,design.start))
    return np.average(rr,weights=np.asarray(design.w,dtype='f8'))

if __name__=='__main__':
    d=Design([2,5,2])
    print('reference',d.audit(d.exact_value))
    def wrong(x):
        y=x.copy();y[1],y[-1]=x[-1],x[1]
        return d.exact_value(y)
    print('swapped candidates',d.audit(wrong))
