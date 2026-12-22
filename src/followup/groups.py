"""Relative tests using a comparison budget in place of an observed terminal length.

The program is fixed before test randomness. All terminal reciprocal ranks have
equal weight. M bounds the TOTAL NUMBER OF PAIRS, including repeated occurrences.
It is not inferred from the input shape. The declared error model must be valid.
The optional first probe can use a coarser contract, see audit() below.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isfinite
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import relative as rel
else:
    import relative as rel


@dataclass(frozen=True)
class Result:
    status: str
    calls: int
    test: str
    first: Q
    limits: tuple
    extra: int
    miss_bound: Q | None


def scalar(y):
    if isinstance(y, np.generic):
        y = y.item()
    if not isfinite(float(y)):
        raise ValueError('nonfinite scalar')
    return Q(y)


def loose(h):
    """For an exact-rank binary32 reduction, with at most h terminal entries.
    Round-to-nearest, no range exceptions or approximate reciprocals. Every
    summand traverses <= h-1 ordinary additions, plus division and reciprocal.
    """
    if type(h) != int or h < 1 or 2*(h+5) >= 2**24:
        raise ValueError('supply a supported terminal cap or a uniform contract')
    return Q(h+5, 2**24-h-5)


def jensen(y, M, gamma):
    """The all-lose reading and |y-F|<=gamma F imply this upper limit on K.
    Return None if this response gives no finite upper bound.
    """
    y, gamma = scalar(y), scalar(gamma)
    if type(M) != int or M < 1 or not 0 <= gamma < 1 or y < 0:
        raise ValueError('invalid data or budget')
    return None if y >= 1-gamma else int(M*y/(1-gamma-y))


def tighten(y, M, h0=None, budget=loose):
    """Re-interpret ONE observation. Each update is justified by the last.
    budget(h) bounds relative error when K <= h. budget(None) must cover any K
    if the optional initial cap h0 is not supplied.
    """
    if h0 is not None and (type(h0) != int or h0 < 1):
        raise ValueError('bad initial cap')
    h = h0
    history = [h]
    while True:
        g = scalar(budget(h))
        hh = jensen(y, M, g)
        if hh is None or (h is not None and hh >= h):
            return tuple(history), g
        if hh < 1:
            raise ValueError('observation contradicts the count or precision assumptions')
        history.append(hh)
        h = hh


def extra_design(B, m, M, risk_bits, h=None):
    """Additional sparse calls and risk upper bound after a successful gate."""
    if type(M) != int or M < B*m:
        raise ValueError('budget must contain the reference program')
    if h is not None and h <= B:
        return 0, Q(0)
    if h is not None and 6*h <= 7*B:
        return risk_bits, Q(1, 2**risk_bits)
    if M > B*(m+1):
        raise ValueError('need M <= B(m+1) or a smaller group cap')
    # For the broad class, P(no low-incidence opponent) <= (M/(2Bm))**B.
    # Cap the exponent DOWN to avoid large integers. Since m>=2 this still
    # gives a detection probability at least 1/8 for every B.
    miss = (1+Q(M, 2*B*m)**min(B, 32))/2
    target = Q(1, 2**risk_bits)
    t, bound = 1, miss
    while bound > target:
        t += 1
        bound *= miss
    return t, bound


def sparse(B, m, count, rng):
    """Pick a uniform opponent per row, then independently toggle each one."""
    for i in range(count):
        j = rng.integers(1, m+1, size=B)
        bits = rng.integers(0, 2, size=B)
        x = np.full((B, m+1), -1, dtype='f4')
        x[:, 0] = 0
        x[np.arange(B), j] = 2*bits-1
        yield f'one-per-row-{i}', x, 1-Q(int(bits.sum()), 2*B)


def audit(callback, d, M, *, initial_limit=None, first_error=None,
          tight_limit=None, seed=None):
    """Use d from relative.design(). A pass has a per-program miss bound.
    Assumptions include the comparison budget M and the same fixed K in all calls.

    By default d.gamma must hold for every allowed K. Alternatively supply a
    valid first_error(h) model for the all-lose call at every possible K<=h,
    and tight_limit indicating that d.gamma holds for K<=tight_limit. For
    example initial_limit=M additionally asserts at most M groups, including
    empty ones. A failed tightening can abstain. A coarse contradiction on
    the first call uses the justified coarse error only. A preset seed is for
    replay, not a source of fresh randomness against a known implementation.
    """
    B, m, g = d.B, d.m, d.gamma
    if type(M) != int or M < B*m:
        raise ValueError('invalid total comparison budget')
    if tight_limit is not None:
        if type(tight_limit) != int or tight_limit < B or first_error is None:
            raise ValueError('supply an unconditional first-call model and a valid cap')
    first = np.zeros((B, m+1), dtype='f4')
    first[:, 0] = -1
    want = Q(1, m+1)
    y = scalar(callback(first))
    limits, coarse = tighten(y, M, initial_limit, (lambda h: g) if first_error is None else first_error)
    h = limits[-1]
    if abs(y-want) > coarse*want:
        return Result('mismatch', 1, 'all-coarse', y, limits, 0, None)
    if tight_limit is not None and (h is None or h > tight_limit):
        return Result('unresolved', 1, 'arithmetic', y, limits, 0, None)
    if abs(y-want) > g*want:
        return Result('mismatch', 1, 'all-tight', y, limits, 0, None)
    if (h is None or h > B) and (B*g >= Q(1, 56) or
            ((h is None or 6*h > 7*B) and M > B*(m+1))):
        return Result('unresolved', 1, 'scope', y, limits, 0, None)
    count, bound = extra_design(B, m, M, d.risk_bits, h)
    calls = 1
    src = np.random.SeedSequence(seed)
    rng, repeat = [np.random.default_rng(q) for q in src.spawn(2)]
    for key, x, expected in rel.probes(d, seed=repeat):
        if key == 'all':
            assert expected == want
            continue
        calls += 1
        if abs(scalar(callback(x))-expected) > g*expected:
            return Result('mismatch', calls, key, y, limits, 0, None)
    for j, (key, x, expected) in enumerate(sparse(B, m, count, rng), 1):
        calls += 1
        if abs(scalar(callback(x))-expected) > g*expected:
            return Result('mismatch', calls, key, y, limits, j, None)
    assert calls == d.calls+count
    return Result('pass', calls, 'all-tests', y, limits, count, max(d.risk, bound))
