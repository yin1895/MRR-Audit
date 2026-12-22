"""NumPy-only interface for the tests in the paper.

A batch callback accepts a fresh [B, m+1] array of exactly representable scores,
with the positive in column 0. It returns one scalar. The caller must insert
those values before the operation being tested. See README for the contracts.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite
from typing import Optional
import numpy as np
import robust
from pair_bound import audit as pooled,fp32
from repair import reciprocal
from selection_guard import compare as validation_choice
from followup.relative import design as design_relative, audit as _run_relative
from followup.relative import tree_gamma, tree_mean
from followup.groups import audit as _run_budget, loose as loose_gamma

def scalar(y):
    if isinstance(y,np.generic):y=y.item()
    if not isfinite(float(y)):raise ValueError('nonfinite scalar')
    return Q(y)

def _shape(B,m):
    if min(B,m)<1 or B*(m+1)>2**24:
        raise ValueError('invalid shape or strict ordering not representable in float32')

def _wrap(fn,B,m):
    return lambda flat:scalar(fn(np.asarray(flat,dtype='f4').reshape(B,m+1).copy()))

@dataclass(frozen=True)
class Probe:
    name:str
    expected:Q
    observed:Q
    error:Q
    passed:bool

def smoke(fn,B,m,eps,tie='average'):
    """Five cheap checks. Passing establishes only these five outcomes."""
    _shape(B,m)
    eps=scalar(eps)
    if eps<0:raise ValueError('negative tolerance')
    alpha=dict(average=Q(1,2),optimistic=0,pessimistic=1)
    if tie not in alpha:raise ValueError('tie rule must be specified')
    win=np.zeros((B,m+1),dtype='f4');win[:,0]=1
    order=robust.gen(B,m,0,rounds=1,seed=0)
    tests=[('win',win,Q(1)),('loss',-win,Q(1,m+1)),
           ('tie',win*0,Q(1)/(1+alpha[tie]*m)),next(order),next(order)]
    cb=_wrap(fn,B,m)
    out=[]
    for key,x,z in tests:
        obs=cb(x)
        out.append(Probe(key,z,obs,abs(obs-z),abs(obs-z)<=eps))
    return out

def randomized(fn,B,m,eps,rounds=20,seed=None):
    """Thm. 1. Requires a confirmed common tie rule and <=B uniform groups.
    Supply fresh randomness after fixing the implementation. A fixed seed is
    suitable for replay only. A failing response violates the joint contract.
    """
    _shape(B,m)
    return robust.check(_wrap(fn,B,m),B,m,scalar(eps),rounds,seed)

def relative_test(fn, B, m, gamma, *, risk_bits=20, window=None, parts=1, seed=None):
    """Per-program test using relative resolution and at most B equal groups.

    Assumes a common fixed tie rule and a fixed multiset of comparisons. gamma
    must cover the actual relative error for every input. The miss bound refers
    to fresh randomness drawn AFTER fixing fn. A seed requests a replay only.
    """
    _shape(B,m)
    d=design_relative(B,m,scalar(gamma),risk_bits,window,parts)
    return _run_relative(fn,d,seed=seed)


def budget_test(fn, B, m, gamma, M, *, initial_limit=None, first_error=None,
                tight_limit=None, risk_bits=20, window=None, parts=1, seed=None):
    """Allow more than B equally weighted ranks with an established pair budget.

    M is an external upper bound on total comparisons, including repetitions.
    M alone does not constrain the number of empty groups. By default gamma
    must hold for every allowed K. To assert a sharper gamma only for K <= H,
    pass tight_limit=H, a justified initial_limit and first_error(h) valid for
    every possible cap. No assumption is inferred just from input dimensions.
    Returns 'pass', 'mismatch' or 'unresolved'. A seed is for replay only.
    """
    _shape(B,m)
    d=design_relative(B,m,scalar(gamma),risk_bits,window,parts)
    return _run_budget(fn,d,M,initial_limit=initial_limit,first_error=first_error,
                       tight_limit=tight_limit,seed=seed)


@dataclass(frozen=True)
class Result:
    calls:int
    observed_max:Q
    status:str
    structural_bound:Q
    reported_bound:Q
    terminal_verified:bool

    def compare(self,observed_difference,other=None):
        """Abstain at equality. If both models use the same pipeline, omit other."""
        b=self.reported_bound+(self if other is None else other).reported_bound
        z=scalar(observed_difference)
        return 'unresolved' if abs(z)<=b else ('first' if z>0 else 'second')

def certify(fn,B,m,eps,*,uniform_limit=0,relative_error=None):
    """Average ties, fixed weighted pools, uniform target. See Thm. 2.
    eps is a guaranteed absolute per-call bound. Specifying uniform_limit
    additionally asserts a known cap on equally weighted terminal ranks and
    the relative error model in the appendix. The bound covers fresh readouts.
    """
    _shape(B,m)
    e=scalar(eps)
    if e<0 or uniform_limit<0:raise ValueError('negative error or count')
    gamma=None
    if uniform_limit:
        gamma=fp32(uniform_limit) if relative_error is None else scalar(relative_error)
    elif relative_error is not None:
        raise ValueError('the relative model requires a known group limit')
    a=pooled(_wrap(fn,B,m),B,m,e,K=uniform_limit,gamma=gamma)
    if a.observed_max>e:
        if a.exact_wiring:
            raise ValueError('incompatible error budgets or violated assumptions')
        status='counterexample'
    elif a.exact_wiring or a.radius==0:
        status='equivalent under the contract'
    else:status='bounded only'
    bound=Q(0) if a.exact_wiring else a.radius
    extra=min(e,gamma) if a.exact_wiring else e
    return Result(a.calls,a.observed_max,status,bound,bound+extra,bool(a.exact_wiring))

@dataclass(frozen=True)
class MassBound:
    calls:int
    estimated_masses:tuple
    worst_lower:Q
    worst_upper:Q
    gap_upper:Q

def split(target,loss,read,eps):
    """Class-conditional weights must be known and unchanged. Pass rational
    target masses and mean all-lose losses. read(i) makes class i lose, all
    others win. gap_upper includes uncertainty in two final scalar readouts.
    """
    target,loss=tuple(map(scalar,target)),tuple(map(scalar,loss))
    e=scalar(eps)
    if (e<0 or not target or len(target)!=len(loss) or sum(target)!=1 or
        min(target)<=0 or min(loss)<=0 or max(loss)>1):raise ValueError('invalid classes')
    b=loss.index(min(loss))
    estimated=[Q(0)]*len(target)
    slack=Q(0)
    for i,L in enumerate(loss):
        if i==b:continue
        obs=scalar(read(i))
        if not 1-L-e<=obs<=1+e:raise ValueError('class response outside permitted range')
        estimated[i]=(1-obs)/L
        slack+=e*(1+loss[b]/L)
    estimated[b]=1-sum(estimated)
    z=[(a-t)*L for a,t,L in zip(estimated,target,loss)]
    p=sum(max(x,0) for x in z);n=sum(max(-x,0) for x in z)
    return MassBound(len(target)-1,tuple(estimated),max(Q(0),max(p,n)-slack),
                     min(Q(1),max(p,n)+slack),min(Q(2),p+n+slack)+2*e)

def role_check(score,destinations,negative=1):
    """Compare a scoring callback before and after swapping two roles.
    The callback closes over fixed source inputs. The test is diagnostic only.
    """
    x=np.asarray(destinations)
    if x.ndim<2 or not 1<=negative<x.shape[1] or len(x)==0:raise ValueError('invalid swap')
    a=np.asarray(score(x.copy())).copy()
    other=x.copy()
    other[:,[0,negative]]=other[:,[negative,0]]
    b=np.asarray(score(other)).copy()
    if a.shape!=b.shape or a.shape!=x.shape[:2]:raise ValueError('one logit per slot required')
    b[:,[0,negative]]=b[:,[negative,0]]
    u=reciprocal(a);v=reciprocal(b)
    return dict(queries=len(x),scores_changed=int((a!=b).sum()),ranks_changed=int((u!=v).sum()),
                before=float(u.mean()),after=float(v.mean()),
                max_change=float(np.max(abs(a.astype('f8')-b.astype('f8')))))

def demo():
    def reference(x):return reciprocal(x).mean()
    def broadcast(x):
        y=x.T.ravel()
        return reciprocal(np.column_stack((np.full_like(y[1:],y[0]),y[1:]))).mean()
    for fn in (reference,broadcast):
        print(fn.__name__,[p.name for p in smoke(fn,4,7,1e-12) if not p.passed])
        a=certify(fn,4,7,1e-12)
        print(a.status,'calls',a.calls,'radius',float(a.reported_bound),
              'winner for +0.01',a.compare(.01))
    print(randomized(reference,4,7,1e-12,seed=333))
    print('Relative',relative_test(reference,4,7,1e-12,seed=333))
    for fn in (reference,broadcast):
        a=budget_test(fn,4,7,1e-12,32,seed=333)
        print('Budget',fn.__name__,a.status,a.test,a.calls)
    print('Unequal batches',split([Q(3,4),Q(1,4)],[Q(1,2)]*2,lambda i:Q(3,4),0))

if __name__=='__main__':demo()
