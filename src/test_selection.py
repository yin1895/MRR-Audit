"""Exhaustive small instances, arithmetic boundaries and invalid inputs."""
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement
import numpy as np
from selection_guard import compare, envelope


def exhaustive():
    settings = 0
    for n in range(1,7):
        for k in combinations_with_replacement((1,2,3,5,11),n):
            u = [Q(2,size+1) for size in k]
            maxima = []
            for h in range(n+1):
                best = max((h+sum(z))/n for z in combinations(u,n-h))
                maxima.append(best)
            for threshold in (Q(0),Q(1),Q(1,2),Q(5,8),maxima[n//2]):
                for h,value in enumerate(maxima):
                    measured = envelope(k,threshold,h)
                    assert measured.upper==value and measured.clean==maxima[0]
                    assert measured.first_unresolved==next(j for j,x in enumerate(maxima)
                                                          if x>=threshold)
                    settings += 1
    print('exception-count checks',settings)


def examples():
    v = np.repeat(10,12)
    t = np.repeat(13,12)
    out = compare(v,t,('.35','.42'),'.55',validation_exceptions=1,test_exceptions=2)
    assert out.forced and out.guaranteed_loss==Q(11,20)-(2+Q(10,7))/12
    assert not compare(v,t,('.3','.5'),'.55').forced
    assert not compare(v,t,('.3','.45'),'.55',column_error='.05').forced
    assert not compare(v,t,('2/11','.4'),'.55').forced
    assert not compare(v,t,('.3','.4'),'.55',aligned_error='.15').forced
    assert compare(v,t,('.3','.4'),'1/7').guaranteed_loss is None
    assert compare(v,t,('.3','.4'),'.55',test_exceptions=12).guaranteed_loss is None
    assert compare(v,t,('.3','.4'),'.55',validation_exceptions=12).guaranteed_loss is None
    for k,x,e in (([],1,0),([0],1,0),([2.5],1,0),([[1]],1,0),([2],1,2),
                  ([2],1.1,0),([2],1,-1),([2],1,True)):
        try:
            envelope(k,x,e)
        except ValueError:
            continue
        raise AssertionError((k,x,e))
    try:
        compare(v,t,('.4','.3'),'.55')
    except ValueError:
        return
    raise AssertionError('reversed interval accepted')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    examples()
    exhaustive()
