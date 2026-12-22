"""Subset-free worst-case sensitivity of a two-family validation choice.

Inputs are sizes of verified equivalence groups including each target.
The caller must substantiate all ties outside the stated exceptions, and
the column formula must apply to the model compared against the independent
reference. Validation and test means weight queries uniformly. The reported
cost bound is on mathematical test MRR, not on a stochastic future sample.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from numbers import Integral
from pathlib import Path
import argparse
import numpy as np


def _q(x):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError('supply a finite probability')
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, Integral):
        x = int(x)
    z = Q(x)
    if z < 0 or z > 1:
        raise ValueError('bound outside [0,1]')
    return z


def _sizes(k):
    v = np.asarray(k)
    if v.ndim != 1 or not len(v) or v.dtype.kind not in 'iu' or v.min() < 1:
        raise ValueError('expected positive integer group sizes including the target')
    sizes, count = np.unique(v, return_counts=True)
    return [(int(a),int(b)) for a,b in zip(sizes[::-1],count[::-1],strict=True)]


@dataclass(frozen=True)
class Envelope:
    n: int
    exceptions: int
    clean: Q
    upper: Q
    first_unresolved: int


def envelope(k, threshold, exceptions=0):
    """Largest possible uniform mean with at most this many exceptional rows.

    first_unresolved is the least exception count permitting a mathematical
    score >= threshold. An exceptional row is free to rank its target first.
    """
    groups = _sizes(k)
    n = sum(c for s,c in groups)
    if not isinstance(exceptions, Integral) or isinstance(exceptions,(bool,np.bool_)):
        raise ValueError('expected an integer exception bound')
    h = int(exceptions)
    if not 0 <= h <= n:
        raise ValueError('invalid exception bound')
    if isinstance(threshold,np.floating):
        threshold = float(threshold)
    threshold = Q(threshold)
    if threshold > 1:
        raise ValueError('threshold exceeds one')
    clean = sum(Q(2*c, s+1) for s,c in groups)
    need = threshold*n-clean
    first = 0
    extra = Q(0)
    left = h
    for size,count in groups:
        gain = Q(size-1,size+1)
        take = min(count,left)
        extra += take*gain
        left -= take
        if need > 0 and gain:
            take = min(count, -(-need//gain))
            need -= take*gain
            first += take
    assert need <= 0 and left == 0
    return Envelope(n,h,clean/n,(clean+extra)/n,first)


@dataclass(frozen=True)
class Choice:
    validation: Envelope
    test: Envelope
    column_above: bool
    aligned_below: bool
    forced: bool
    test_difference_lower: Q
    guaranteed_loss: Q | None


def compare(validation_sizes, test_sizes, baseline_val, baseline_test_lower, *,
            validation_exceptions=0, test_exceptions=0, column_error=0, aligned_error=0):
    """baseline_val=(lower,upper) bounds the validation number used to select.
    Use the actual comparison's error bounds on the audited validation means.
    The test lower endpoint concerns the baseline's mathematical mean.
    A None loss means no forced strictly positive cost has been established.
    """
    lo, hi = map(_q, baseline_val)
    if lo > hi:
        raise ValueError('reversed reference interval')
    lower = _q(baseline_test_lower)
    e1, e2 = _q(column_error), _q(aligned_error)
    val = envelope(validation_sizes, lo-e2, validation_exceptions)
    test = envelope(test_sizes, lower, test_exceptions)
    left = Q(1,2)-e1 > hi
    right = val.upper+e2 < lo
    forced = left and right
    delta = lower-test.upper
    return Choice(val,test,left,right,forced,delta,delta if forced and delta>0 else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sizes',type=Path,help='NPZ with one integer array per split, val and test')
    p.add_argument('--val',nargs=2,required=True,metavar=('LOW','HIGH'))
    p.add_argument('--test-lower',required=True)
    p.add_argument('--val-exceptions',type=int,default=0)
    p.add_argument('--test-exceptions',type=int,default=0)
    p.add_argument('--column-error',default='0')
    p.add_argument('--aligned-error',default='0')
    a=p.parse_args()
    with np.load(a.sizes,allow_pickle=False) as data:
        z=compare(data['val'],data['test'],a.val,a.test_lower,
                  validation_exceptions=a.val_exceptions,test_exceptions=a.test_exceptions,
                  column_error=a.column_error,aligned_error=a.aligned_error)
    for k,w in [('validation',z.validation),('test',z.test)]:
        print(k,'ceiling',float(w.upper),'first exception count losing strict separation',
              w.first_unresolved)
    print('validation change forced',z.forced)
    print('positive test loss lower bound',
          float(z.guaranteed_loss) if z.guaranteed_loss is not None else 'unresolved')
