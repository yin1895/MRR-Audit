"""Check the effect of omitting test positives adjacent in the training graph.
Preserve all predictions. The main report always includes the whole test split.
"""
from pathlib import Path
from itertools import combinations
import argparse
import json
import numpy as np

from citation_inputs import filehash, N
from citation_versions import name, TAGS, RELEASES, HERE
from citation_report import pair, bounds
from native_summary import table


def extract(cache, dest):
    base = cache / 'ogb'
    digests = json.loads((base / 'ready.json').read_text(encoding='utf8'))
    def get(key):
        path = base/(key+'.npy')
        assert filehash(path) == digests[key]
        return np.load(path, allow_pickle=False, mmap_mode='r')
    train, src, can, ptr, adj = map(get, ('train', 'queries', 'candidates', 'ptr', 'adj'))
    dst = can[:, 0]
    assert len(np.unique(src)) == len(src) == 86596 and can.shape == (len(src), 1001)
    assert not np.any(can[:, :1] == can[:, 1:])
    assert train.shape == (30387995, 2) and ptr.shape == (N+1,) and adj.shape == (60703760,)
    # The OGB edge list need not have sorted (u,v) pairs. Use exact int64 keys.
    code = train[:, 0]*N + train[:, 1]
    code.sort()
    def contains(u, v):
        keys = u*N+v
        return code[np.minimum(np.searchsorted(code, keys), len(code)-1)] == keys
    direct = contains(src, dst)
    reverse = contains(dst, src)
    observed = np.fromiter((v in adj[ptr[u]:ptr[u+1]] for u, v in zip(src, dst, strict=True)),
                           dtype=bool)
    assert np.array_equal(observed, direct | reverse)
    print('direct, reverse, adjacent', direct.sum(), reverse.sum(), observed.sum())
    assert not direct.any() and reverse.sum() == 67
    np.savez_compressed(dest/'citation_adjacent.npz', direct=direct, reverse=reverse)
    (dest/'citation_inputs.txt').write_text(json.dumps(digests, indent=2)+'\n', encoding='utf8')


def read_mask(folder):
    with np.load(folder/'citation_adjacent.npz', allow_pickle=False) as z:
        a, b = z['direct'], z['reverse']
    assert a.dtype == b.dtype == np.bool_ and len(a) == len(b) == 86596
    assert not a.any() and b.sum() == 67
    return ~(a | b)


def reduced(folder, keep, tag):
    rows = []
    for v in RELEASES:
        with np.load(name(folder, tag, v), allow_pickle=False) as z:
            a = dict(z)
        assert str(a['tag']) == tag
        rows.append(a['raw'])
        if v == '1.7.3':
            target, ties = a['target'], a['ties']
    def chunk(mask):
        x = bounds([t[mask] for t in rows], target[mask], ties[mask])
        g, e = ties[mask].astype('i8').T
        return dict(tag=tag, n=int(mask.sum()), ogb=np.mean(2/(2+2*g+e)), **x)
    a = chunk(keep)
    b = chunk(~keep)
    c = chunk(np.ones_like(keep))
    for key in ('exact_old', 'exact_new', 'ogb'):
        delta = a[key] - c[key]
        assert abs(delta) <= b['n']/c['n']
        assert abs(a[key]*a['n']+b[key]*b['n']-c[key]*c['n']) < 1e-9
        a[key+'_removed'] = b[key]
        a[key+'_delta'] = delta
    print(tag, 'reduced', a['n'], round(a['exact_old'], 6), round(a['exact_new'], 6))
    return a, c


def checks(folder, dest, tags=TAGS):
    keep = read_mask(folder)
    results = [reduced(folder, keep, tag) for tag in tags]
    pairs = []
    for (a, c), (b, d) in combinations(results, 2):
        small, large = pair(a, b), pair(c, d)
        for key in ('flips', 'all_ties', 'both_margins'):
            small[key+'_all_queries'] = large[key]
        pairs.append(small)
    for k, rows in [('models', [r[0] for r in results]), ('pairs', pairs)]:
        if rows:
            table((dest or folder)/('citation_subset_'+k+'.csv'), rows, check=not dest)
    print('subset', len(pairs), 'flips changed',
          sum(r['flips'] != r['flips_all_queries'] for r in pairs))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', default=HERE, type=Path)
    p.add_argument('--tags', nargs='+', choices=TAGS, default=TAGS)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument('--check', action='store_true')
    op.add_argument('--extract', type=Path)
    op.add_argument('--write', type=Path)
    args = p.parse_args()
    if args.extract:
        extract(args.extract, args.folder)
    else:
        if args.check:
            assert args.tags == TAGS
        else:
            args.write.mkdir(exist_ok=True, parents=True)
        checks(args.folder, args.write, args.tags)
