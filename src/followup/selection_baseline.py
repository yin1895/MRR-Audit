"""Validation baselines. Restrict all lookups to strictly earlier timestamps."""
from pathlib import Path
import argparse
import numpy as np
import torch
from selection_data import load, HERE
from native_summary import table
from edge_control import run as public
from real_baselines import Counts
from bridge import Bridge


def run(cache, dest):
    torch.set_num_threads(2)
    a, z, spans = load(cache)
    low, high = spans[0][0], spans[-1][1]
    n = int(a[:, 1:3].max()) + 1
    logs = public(cache, 'software', (a, z, low, high), dest/'selection_edge.csv')
    t, u, v, _ = a[:high].astype('i8').T
    assert np.all(np.diff(t) >= 0)
    keys, first = np.unique(u*n+v, return_index=True)
    history = Counts(v, t, n)
    bridge = Bridge(cache, 'software')
    rows = []
    rank, bank = [], []
    for b, (l, h) in enumerate(spans):
        sides = np.column_stack([v[l:h], z[l-low:h-low]])
        x = u[l:h, None]*n+sides
        loc = np.minimum(len(keys)-1, np.searchsorted(keys, x))
        seen = (keys[loc] == x) & (t[first[loc]] < t[l:h, None])
        d = seen[:, 1:].sum(1) + (~seen[:, 0])*z.shape[1]
        assert np.array_equal((2/(2+d)).astype('f4'), logs[l-low:h-low])
        bank.append(d.astype('u2'))
        _, y = history.stats(sides, t[l:h])
        y = y.astype('f8')
        p, q = y[:, 0], y[:, 1:]
        d = (q > p[:, None]).sum(1) + (q >= p[:, None]).sum(1)
        rank.append(d.astype('u2'))
        mrr = bridge.aligned(p, q)
        assert abs(mrr - (2/(2+d)).mean()) < 5e-7
        col = bridge.wrap(torch.from_numpy(y.T.ravel()[:, None]))[0]
        higher, equal = int((y > p[0]).sum()), int((y == p[0]).sum())-1
        assert abs(1-(higher/2+equal/3)/(y.size-1)-col) < 5e-7
        rows.append(dict(start=l, n=h-l, correct=mrr, only_bad_reducer=col,
                         higher=higher, tied=equal, size=y.size-1))
        if b % 40 == 0:
            print('verified through', h-low, flush=True)
    table(dest/'selection_rec.csv', rows)
    np.savez_compressed(dest/'selection_baselines.npz', recency=np.concatenate(rank),
                        edge=np.concatenate(bank))
    print('verified', len(z), 'public EdgeBank vs first occurrence', logs.mean(dtype='f8'),
          'recency', (2/(2+np.concatenate(rank).astype('i4'))).mean(), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--out', type=Path, default=HERE)
    a = p.parse_args()
    run(a.cache, a.out)
