"""Self-contained tests for audit_mrr. Run without -O."""
from fractions import Fraction as Q
from itertools import product
import numpy as np
from audit_mrr import smoke,randomized,certify,split,role_check
from repair import reciprocal
from audit_mrr import relative_test,budget_test,loose_gamma,tree_gamma

def oracle(x,tie='average'):
    a={'average':Q(1,2),'optimistic':Q(0),'pessimistic':Q(1)}[tie]
    return sum(Q(1)/(1+sum(int(n>p)+a*int(n==p) for n in row)) for p,*row in x)/len(x)

def run():
    for tie in ('average','optimistic','pessimistic'):
        fn=lambda x:oracle(x,tie)
        assert all(y.passed for y in smoke(fn,4,8,0,tie))
        z=randomized(fn,4,8,0,seed=4)
        assert z.passed and z.calls==63
        assert relative_test(fn,4,8,0,seed=4).passed
        assert budget_test(fn,4,8,0,36,seed=4).status=='pass'
    def wrong(x):
        x[0,1]=x[0,2]
        return oracle(x)
    assert all(y.passed for y in smoke(wrong,4,7,0))
    assert not randomized(wrong,4,7,0,seed=482).passed
    a=certify(oracle,4,7,0,uniform_limit=4,relative_error=0)
    assert a.terminal_verified and a.structural_bound==0 and a.compare(0)=='unresolved'
    assert a.compare(Q(-1,100))=='second'
    b=certify(wrong,4,7,0)
    assert b.status=='counterexample' and b.observed_max>0
    def broadcast(x):
        y=x.T.ravel()
        return oracle(np.column_stack([np.full_like(y[1:],y[0]),y[1:]]))
    assert not relative_test(wrong,4,7,0,seed=50).passed
    assert budget_test(wrong,4,7,0,32,seed=50).status=='mismatch'
    z=budget_test(broadcast,2,3,0,8,seed=4)
    assert z.status=='mismatch' and z.calls==1 and z.miss_bound is None
    y=budget_test(oracle,6,2,tree_gamma(6),18,initial_limit=18,
                  first_error=loose_gamma,tight_limit=6,seed=4)
    assert y.status=='unresolved' and y.calls==1
    y=budget_test(oracle,6,2,tree_gamma(9),18,initial_limit=18,
                  first_error=loose_gamma,tight_limit=9,seed=4)
    assert y.status=='pass' and y.miss_bound<=Q(1,2**20) and y.extra>0
    c=certify(broadcast,2,3,0)
    assert c.status=='counterexample' and c.compare(.02)=='unresolved'
    for values in product(range(2),repeat=8):
        x=np.array(values).reshape(2,4)
        assert abs(broadcast(x)-oracle(x))<=c.structural_bound
    for n in (1,2,8):
        t=[Q(1,n)]*n
        w=[Q(2*i+2,n*(n+1)) for i in range(n)]
        loss=[Q(i+1,i+2) for i in range(n)]
        for eps in (Q(0),Q(1,100000)):
            a=split(t,loss,lambda i:1-w[i]*loss[i]+eps*(-1)**i,eps)
            assert a.calls==n-1
            errors=[sum((x-y)*L*m for x,y,L,m in zip(w,t,loss,v)) for v in product([0,1],repeat=n)]
            assert a.worst_lower<=max(map(abs,errors))<=a.worst_upper
            assert max(errors)-min(errors)+2*eps<=a.gap_upper
            if not eps:
                assert list(a.estimated_masses)==w
                assert a.worst_upper==max(map(abs,errors))
                assert a.gap_upper==max(errors)-min(errors)
    x=np.ones((8,9),'f4')
    def asym(z):
        z[:,0]=np.nextafter(z[:,0],np.float32(2))
        return z
    e=role_check(asym,x)
    assert e['ranks_changed']==8 and e['before']==1. and e['after']<.2
    assert role_check(lambda z:z.copy(),x)['ranks_changed']==0
    for fn in (lambda:smoke(oracle,0,2,0),lambda:smoke(oracle,2,3,0,'sort'),
               lambda:certify(lambda x:np.nan,3,4,0),lambda:certify(oracle,4,3,0,uniform_limit=1),
               lambda:split([1,1],[1,1],lambda i:1,0),lambda:role_check(asym,x,0)):
        try:fn()
        except ValueError:pass
        else:raise AssertionError('missing input guard')
    print('API checks passed: three conventions, hidden duplication, pooling, split weights, role swap, invalid inputs')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    run()
