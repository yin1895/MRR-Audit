"""Verify training, public test calls, samples and both weightings without Torch."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from native_summary import (HERE, ALL, DESIGN, CHECK, read, table, per, gather,
                            reference, input_checks, summarize)
SEEDS = (1, 2, 3)


def checked_fits(dest, prefix='refit_'):
    hashes = set()
    for seed in SEEDS:
        f = dest / f'{prefix}{seed}'
        curve = read(f.with_suffix('.csv'))
        assert [int(t['epoch']) for t in curve] == [1, 1, 2, 2]
        assert [t['mode'] for t in curve] == ['train', 'valid'] * 2
        opt = min(curve[1::2], key=lambda t: float(t['loss']))
        for t in curve:
            assert int(t['seed']) == seed and int(t['selected']) == (t['epoch'] == opt['epoch'])
            assert 0 <= float(t['auc']) <= 1 and 0 <= float(t['ap']) <= 1
            assert 0 <= float(t['loss']) < np.inf
        for v, w in zip(curve[::2], curve[1::2], strict=True):
            assert v['digest'] == w['digest'] and len(bytes.fromhex(v['digest'])) == 32
        h = hashlib.sha256()
        with np.load(f.with_suffix('.npz'), allow_pickle=False) as z:
            assert len(z.files) == len(set(z.files)) == 32
            for k, v in z.items():
                assert np.isfinite(v).all()
                h.update(k.encode('utf8'))
                h.update(v.tobytes())
        assert h.hexdigest() == opt['digest'] and opt['digest'] not in hashes
        hashes.add(opt['digest'])
        print('selected by validation loss', seed, opt['epoch'], round(float(opt['loss']), 6))


def function(folder, by, prefix='refit_', checks_at=(1, 373)):
    rows = read(folder / (prefix+'function.csv'))
    seen = set()
    checks = []
    for r in rows:
        key = int(r['index']), int(r['seed'])
        assert key not in seen
        seen.add(key)
        u = by[*key, 'released']
        for k in ('seed', 'start', 'n', 'index', 'opponents'):
            assert r[k] == u[k]
        diff = float(u['column']) - float(r['column'])
        higher = int(u['higher']) - int(r['higher'])
        tied = int(u['tied']) - int(r['tied'])
        exact = 1 - (int(r['higher']) / 2 + int(r['tied']) / 3) / int(r['opponents'])
        assert abs(float(r['column']) - exact) <= 5e-7
        checks.append(dict(seed=key[1], index=key[0], column_delta=diff, higher_delta=higher,
                           tied_delta=tied, first_delta=float(u['first']) - float(r['first']),
                           digest_equal=u['digest'] == r['digest']))
    assert seen == {(i, seed) for i in checks_at for seed in SEEDS}
    return checks


def run(src, dest, partial):
    layout, edge, rec, _ = reference()
    checked_fits(dest)
    idx = ALL
    if src:
        if partial:
            idx = tuple(i for i in ALL if (src / f'eval_{i:03}.npz').exists())
        gather(src, dest, (idx,), ('eval',), seeds=SEEDS, prefix='refit_')
        table(dest / 'refit_function.csv', read(src / 'refit_function.csv'))
    detail = {}
    by = per('eval', dest, idx, layout, {}, detail, seeds=SEEDS, prefix='refit_')
    input_checks(dest, layout, by, idx, CHECK, seeds=SEEDS)
    checks = function(dest, by)
    panels = [('preview', idx)] if partial else [('all', idx), ('design16', DESIGN), ('checked18', CHECK)]
    means, diagnostics, blocks = [], [], []
    for tag, ids in panels:
        for seed in SEEDS:
            vals, d, b = summarize(tag, ids, layout, by, detail, edge, rec, None, seed)
            means.extend(vals)
            diagnostics.append(d)
            blocks.extend(b)
            print(tag, seed, tuple(round(vals[0][x], 6) for x in
                   ['released', 'slice', 'aligned', 'recency', 'edge']),
                   'pairs', d['equal_peers'], 'broken', d['split_broken'], d['joint_broken'],
                   d['double_broken'], 'blocks', sum(y['fixed_reversal'] for y in b),
                   sum(y['pipeline_reversal'] for y in b))
    for tag, rows in [('summary', means), ('diagnostics', diagnostics), ('blocks', blocks),
                      ('agreement', checks)]:
        if rows:
            table(dest / ('refit_' + tag + '.csv'), rows, check=not src)
    print('checked batches', len(idx), 'test() column equal',
          sum(r['column_delta'] == 0 for r in checks), 'of', len(checks),
          'test() digest equal', sum(r['digest_equal'] for r in checks))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect', type=Path)
    g.add_argument('--check', action='store_true')
    p.add_argument('--folder', type=Path, default=HERE)
    p.add_argument('--partial', action='store_true', help='preview in a separate folder')
    a = p.parse_args()
    if a.partial and (not a.collect or a.folder.resolve() == HERE):
        p.error('preview requires --collect and another folder')
    run(a.collect, a.folder, a.partial)
