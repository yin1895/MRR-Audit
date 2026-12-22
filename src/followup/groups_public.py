"""Run the comparison-budget test on two pinned calls across all THGL fit shapes."""
from fractions import Fraction as Q
from pathlib import Path
import csv
import argparse
import numpy as np
import relative
import groups

HERE = Path(__file__).resolve().parent
SEED = 20261222
SHAPES = {'software': (1000, (6, 265, 600)), 'github': (20, (555, 577, 600))}


def setup(b, m, arithmetic):
    # No group count readout. The case H>=B admits an extra group on GitHub.
    upper = b if m == 1000 else (7*b)//6
    if arithmetic == 'tree':
        g = relative.tree_gamma(upper)
    else:
        assert arithmetic == 'numpy'
        g = Q(32, 2**24-32)
    if m == 20:
        w, n = (4, 16), 1
    elif arithmetic == 'tree' or b <= 200:
        w, n = (430, 500), 1
    elif b <= 300:
        w, n = (190, 250), 2
    else:
        w, n = (143, 175), 3
    return relative.design(b, m, g, window=w, parts=n), upper


def run(cache):
    import torch
    from bridge import Bridge, quoted
    from sources import check
    torch.set_num_threads(1)
    src = check(cache) / 'tgb/linkproppred/evaluate.py'
    calc = compile(quoted(src, 106, 111), str(src), 'exec')
    out = []
    for task, (m, shapes) in SHAPES.items():
        obj = Bridge(cache, task)
        for b in shapes:
            M = b*(m+1)
            for arith in ['tree', 'numpy']:
                d, upper = setup(b, m, arith)
                for mode in ['column', 'rows']:
                    def callback(x):
                        assert x.shape == (b, m+1)
                        if mode == 'column':
                            val, pos, neg = obj.wrap(torch.from_numpy(x.T.flatten()[:, None]))
                            assert neg == (M-1, 1)
                            return val
                        if arith == 'numpy':
                            return obj.aligned(x[:, 0], x[:, 1:])
                        ns = dict(y_pred_pos=x[:, 0], y_pred_neg=x[:, 1:], k_value=10, np=np)
                        exec(calc, ns)
                        r = ns['mrr_list']
                        assert r.dtype == np.float32 and r.shape == (b,)
                        return relative.tree_mean(r)
                    t = groups.audit(callback, d, M, initial_limit=M, first_error=groups.loose,
                                     tight_limit=upper, seed=SEED)
                    assert t.status == ('mismatch' if mode == 'column' else 'pass')
                    row = dict(task=task, B=b, m=m, M=M, arithmetic=arith, path=mode,
                               gamma=str(d.gamma), threshold=upper, screen=t.test,
                               first=str(t.first), tightened=' '.join(map(str, t.limits)),
                               extra=t.extra, total=t.calls, status=t.status,
                               miss='' if t.miss_bound is None else float(t.miss_bound))
                    out.append(row)
                    print(task, b, arith, mode, t.limits, t.test, t.calls, flush=True)
    return out


def check(path):
    from native_summary import read
    r = read(path)
    seen = set()
    for t in r:
        task, mode, arith = t['task'], t['path'], t['arithmetic']
        b, m, M = (int(t[k]) for k in ('B', 'm', 'M'))
        assert b in SHAPES[task][1] and m == SHAPES[task][0] and M == b*(m+1)
        assert arith in ('tree', 'numpy') and mode in ('rows', 'column')
        key = (task, b, arith, mode)
        assert key not in seen
        seen.add(key)
        d, upper = setup(b, m, arith)
        assert Q(t['gamma']) == d.gamma and int(t['threshold']) == upper
        y = Q(t['first'])
        history, coarse = groups.tighten(y, M, M)
        assert history == tuple(map(int, t['tightened'].split()))
        if mode == 'column':
            # The remaining B-1 target scores are tied with the first positive.
            exact = 1 - Q(m*b, 2*(M-1)) - Q(b-1, 3*(M-1))
            assert abs(y-exact) <= coarse*exact and abs(y*(m+1)-1) > coarse
            assert int(t['total']) == 1 and t['status'] == 'mismatch'
            assert t['screen'] == 'all-coarse' and t['miss'] == ''
        else:
            assert t['status'] == 'pass' and t['screen'] == 'all-tests'
            assert b <= history[-1] <= upper and abs(y*(m+1)-1) <= d.gamma
            assert (history[-1] == b) == (task == 'software')
            n, risk = groups.extra_design(b, m, M, d.risk_bits, history[-1])
            assert int(t['extra']) == n and int(t['total']) == n+d.calls
            assert float(t['miss']) == float(max(risk, d.risk)) <= 2**-20
    assert len(seen) == 24
    print('all shapes, public column call and aligned reductions checked')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cache', type=Path)
    group.add_argument('--check', action='store_true')
    a = parser.parse_args()
    dest = HERE / 'groups_public.csv'
    if a.cache:
        from native_summary import table
        table(dest, run(a.cache))
    check(dest)
