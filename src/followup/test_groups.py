"""Exact finite cases for comparison-budget tests. Each count is a setting,
not an independent source failure. See README.md for the study design.
"""
from collections import Counter
from itertools import combinations_with_replacement as multi, product, islice
from fractions import Fraction as Q
from math import lcm, comb
from pathlib import Path
import argparse
import numpy as np
import relative
import groups
from native_summary import table

HERE = Path(__file__).resolve().parent


def each(size, cap, lengths):
    """Unordered groups of unordered pairs, including empty groups."""
    ends = [int(np.searchsorted(lengths, n, side='right')) for n in range(cap+1)]
    def rec(k, lo, budget, prefix):
        if k == 0:
            yield prefix
            return
        stop = ends[budget//k]
        for j in range(lo, stop):
            yield from rec(k-1, j, budget-lengths[j], prefix+(j,))
    return rec(size, 0, cap, ())


def blocks(stream, step=4096):
    while True:
        part = list(islice(stream, step))
        if not part:
            break
        yield np.array(part, dtype='i8')


def cases(b, m):
    # Draw a column even when a bit is off. Count equiprobable draws.
    picks = np.array(list(product(product(range(m), [0, 1]), repeat=b)))
    x = np.full((len(picks), b, m+1), -1, 'i8')
    x[:, :, 0] = 0
    x[np.arange(len(picks))[:, None], np.arange(b), picks[:, :, 0]+1] = 2*picks[:, :, 1]-1
    return x.reshape(len(picks), -1), 2*b-picks[:, :, 1].sum(1)


def wide(b, m, k, cap, roles):
    """Every program in the given cap, not just one-pair replacements.
    Scale all ranks exactly. Absolute mathematical distance <= 2/(57 B)
    is necessary for an undetected call in either precision model.
    """
    assert k*6 > b*7 and cap <= b*(m+1)
    n = b*(m+1)
    pair = list(product(range(n), repeat=2)) if roles else [
        (i, i+j) for i in range(0, n, m+1) for j in range(1, m+1)]
    pu, pv = np.array(pair).T
    x, ref = cases(b, m)
    scale = lcm(*range(1, 2*cap+3))
    assert 2*b*k*scale*57*b < 2**63
    ref = ref[None, :]*scale*k
    sets = [c for s in range(cap+1) for c in multi(range(len(pair)), s)]
    lengths = [len(c) for c in sets]
    terms = np.array([np.bincount(c, minlength=len(pair)) for c in sets], 'i8')
    miss = (1+Q(b*(m+1), 2*b*m)**b)/2
    out = []
    for tie in ([0, 1, 2] if roles else [1]):
        # The order of u,v matters. Include reversed pairs and loops in roles mode.
        d2 = 2*(x[:, pv] > x[:, pu])+tie*(x[:, pv] == x[:, pu])
        denom = 2+terms@d2.T
        assert ((scale*2) % denom == 0).all()
        vals = 2*scale//denom
        maxpass = -1
        count = 0
        for idx in blocks(each(k, cap, lengths)):
            total = vals[idx].sum(1)
            possible = abs(2*b*total-ref)*57 <= 4*k*scale
            maxpass = max(maxpass, int(possible.sum(1).max()))
            count += len(idx)
        assert Q(maxpass, len(x)) <= miss
        out.append(dict(family='ordered' if roles else 'own', B=b, m=m, K=k,
                        budget=cap, tie='irrelevant' if not roles else str(Q(tie, 2)),
                        systems=count, outcomes=len(x), worst=str(Q(maxpass, len(x))),
                        bound=str(miss)))
    return out


def close():
    # B=6, K=7. Choose one group per row plus one more group in row zero.
    # A zero count includes an unused group or one ignoring the selected column.
    # Exhaust all seven chosen-slot multiplicities with sum <=18. If a row has
    # no group at all, its zero coefficient already yields the one-bit argument.
    b, k, m, cap = 6, 7, 2, 18
    masks = np.array(list(product([0, 1], repeat=b)), 'i8').T
    scale = lcm(*range(1, cap+2))
    assert 2*b*k*scale*57*b < 2**63
    def all_counts(length, budget, prefix=()):
        if length == 0:
            yield prefix
            return
        for c in range(budget+1):
            yield from all_counts(length-1, budget-c, prefix+(c,))
    n = 0
    best = -1
    for counts in blocks(all_counts(k, cap)):
        vals = scale-scale//(counts+1)
        vals[:, 0] += vals[:, b]
        error = abs((2*b*vals[:, :b]-k*scale)@masks)
        possible = error*57 <= 4*k*scale
        best = max(best, int(possible.sum(1).max()))
        n += len(vals)
    assert n == comb(k+cap, k)
    assert Q(best, 2**b) <= Q(1, 2)
    return dict(family='conditional multiplicity', B=b, m=m, K=k,
                budget=cap, tie='irrelevant', systems=n, outcomes=2**b,
                worst=str(Q(best, 2**b)), bound='1/2')


def edge_tests():
    for b, m in [(1, 2), (2, 3), (6, 2), (17, 7), (2, 100), (7, 41)]:
        M = b*(m+1)
        d = relative.design(b, m, Q(1, 57*b))
        for rngseed in [0, 1, 26]:
            def clean(x):
                return relative.target((x[:, 1:] > x[:, :1]).sum(1))*(1+d.gamma)
            z = groups.audit(clean, d, M, seed=rngseed)
            assert z.status == 'pass' and z.miss_bound <= Q(1, 2**20)
            def pooled(x):
                return Q(1, 1+int((x[:, 1:] > x[:, :1]).sum()))
            if b > 1:
                assert groups.audit(pooled, d, M, seed=rngseed).status == 'mismatch'
            if b >= m:
                def pad(x):
                    v = (x[:, 1:] > x[:, :1]).sum(1)
                    return relative.target(np.r_[v, v[:1]])
                assert (b+1)*m <= M
                assert groups.audit(pad, d, M, seed=rngseed).status == 'mismatch'
        count, risk = groups.extra_design(b, m, M, 20)
        assert 1 <= count <= 104 and risk <= Q(1, 2**20)
        for H in [1, b, b+1, M]:
            for loss in [0, M//H, 1]:
                # Mathematical extreme at exactly equal group sizes.
                if loss*H > M:
                    continue
                y = (1-groups.loose(H))*Q(1, loss+1)
                h = groups.jensen(y, M, groups.loose(H))
                assert h is None or h >= H
    d = relative.design(6, 2, Q(1, 600))
    exact = lambda x: relative.target((x[:, 1:] > x[:, :1]).sum(1))
    assert groups.audit(exact, d, 18, initial_limit=18, first_error=groups.loose,
                        tight_limit=6, seed=2).status == 'unresolved'
    assert groups.audit(exact, d, 24, seed=2).status == 'unresolved'
    # Beyond the budget there can be exact replicas of the intended function.
    def copies(x):
        return relative.target(np.tile((x[:, 1:] > x[:, :1]).sum(1), 2))
    assert groups.audit(copies, d, 24, seed=2).status == 'unresolved'
    assert groups.audit(exact, relative.design(6, 2, Q(1, 120)), 18,
                        seed=2).status == 'unresolved'
    print('clean, wrong and unsupported examples passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    edge_tests()
    rows = []
    for k in (2, 3, 4):
        rows += wide(1, 2, k, 3, True)
    for k in (3, 4, 7):
        rows += wide(2, 2, k, 3, True)
    for k in range(3, 8):
        rows += wide(2, 2, k, 6, False)
    rows.append(close())
    table(HERE/'groups_verify.csv', rows, check=not a.write)
    for row in rows:
        print(row)
    print('settings', sum(r['systems'] for r in rows))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    main()
