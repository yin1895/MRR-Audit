"""Reconstruct validation rankings, record choices before importing the test summary,
then report realized consequences. NumPy only. See README.md.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from native_summary import (HERE, read, table, per, gather, input_checks, summarize)
from refit_summary import checked_fits, SEEDS, function

CHECKS = (0, 1, 372)
ALL = tuple(range(373))
PREFIX = 'selection_'
RULES = (
    ('edge', 'released', 'batch', 'edge'),
    ('edge', 'aligned', 'query', 'edge'),
    ('edge', 'slice', 'query', 'edge'),
    ('edge', 'released', 'query', 'edge'),
    ('edge', 'aligned', 'batch', 'edge'),
    ('recency', 'aligned', 'query', 'recency'),
    ('recency', 'slice', 'query', 'recency_slice'),
)


def baselines(dest):
    info = json.loads((dest/'selection_inputs.txt').read_text(encoding='utf8'))
    layout = [(1042866, 534)]+[(1043400+600*j, 600) for j in range(371)]+[(1266000, 335)]
    assert [info['events'], info['batches'], info['collisions'], info['m']] == [223469, 373, 0, 1000]
    assert [info['first'], info['last']] == [[1042866, 1043400], [1266000, 1266335]]
    assert 0 < info['validation_keys'] <= info['events']
    edge = read(dest/'selection_edge.csv')
    rec = read(dest/'selection_rec.csv')
    for rows in (edge, rec):
        assert [(int(r['start']), int(r['n'])) for r in rows] == layout
    with np.load(dest/'selection_baselines.npz', allow_pickle=False) as f:
        assert set(f) == {'edge', 'recency'}
        for name, rows, key in [('edge', edge, 'mrr'), ('recency', rec, 'correct')]:
            d = f[name].astype('i4')
            assert d.shape == (223469,) and np.all((0 <= d) & (d <= 2000))
            rr = 2/(2+d)
            for (start, b), row in zip(layout, rows, strict=True):
                q = rr[start-1042866:start-1042866+b]
                assert abs(q.mean() - float(row[key])) < 5e-7
                if name == 'edge':
                    assert q.astype('f4').mean(dtype='f8') == float(row[key])
                    assert abs(float(row['native_split_mrr']) - float(edge[0]['native_split_mrr'])) < 1e-12
                else:
                    s, h, t = [int(row[v]) for v in ['size','higher','tied']]
                    assert h+t <= s == b*1001-1 and min(h, t) >= 0
                    assert abs(1-(h/2+t/3)/s - float(row['only_bad_reducer'])) <= 5e-7
            if name == 'edge':
                assert abs(rr.mean()-float(edge[0]['native_split_mrr'])) < 5e-7
    print('validation', info['events'], 'events, keys', info['validation_keys'])
    return layout, edge, rec


def score(rows, seed, key, weight='query'):
    seeds = SEEDS if seed == 'mean' else (seed,)
    values = [float(r[key]) for r in rows if r['panel']=='all' and r['weight']==weight and
              int(r['seed']) in seeds]
    assert len(values) == len(seeds) and np.isfinite(values).all()
    return float(np.mean(values))


def choose(rows):
    policy = []
    for seed in ('mean', *SEEDS):
        for baseline, pipeline, how, alternative in RULES:
            left = score(rows, seed, pipeline, how)
            right = score(rows, seed, alternative)
            decision = 'sthn' if left > right else baseline if left < right else 'unresolved'
            policy.append(dict(seed=seed, baseline=baseline, pipeline=pipeline, weight=how,
                               other_pipeline=alternative, sthn_val=left, baseline_val=right,
                               val_gap=left-right, choice=decision))
    return policy


def consequences(choices, test):
    rows = []
    for q in choices:
        seed = q['seed']
        alternative = q['baseline']
        x = score(test, seed, 'aligned')
        y = score(test, seed, alternative)
        values = {'sthn':x, alternative:y}
        [ref] = [r for r in choices if r['seed']==seed and r['baseline']==alternative and
                 r['pipeline']=='aligned' and r['weight']=='query']
        selected = values.get(q['choice'])
        repaired = values.get(ref['choice'])
        cost = '' if selected is None or repaired is None else repaired-selected
        rows.append(dict(**q, sthn_test=x, baseline_test=y, test_gap=x-y,
                         selected_test='' if selected is None else selected,
                         reference_choice=ref['choice'],
                         changed=ref['choice']!=q['choice'],
                         reference_test='' if repaired is None else repaired,
                         cost_against_reference=cost))
    return rows


def run(src, dest, partial=False, decisions_only=False):
    if src:
        for suffix in ('state', 'checked', 'function'):
            f = PREFIX + suffix + '.csv'
            table(dest/f, read(src/f))
    layout, edge, rec = baselines(dest)
    checked_fits(dest)
    idx = ALL if not partial else tuple(i for i in ALL if (src/f'eval_{i:03d}.npz').exists())
    if src:
        gather(src, dest, (idx,), ('eval',), seeds=SEEDS, prefix=PREFIX)
    data = {}
    by = per('eval', dest, idx, layout, {}, data, seeds=SEEDS, prefix=PREFIX)
    input_checks(dest, layout, by, idx, CHECKS, SEEDS, prefix=PREFIX)
    checks = function(dest, by, PREFIX, CHECKS)
    print('direct val()', len(checks), 'exact scalar matches',sum(c['column_delta']==0 for c in checks),
          'exact digests', sum(c['digest_equal'] for c in checks))
    summary, diagnostics, blocks = [], [], []
    for seed in SEEDS:
        v, d, b = summarize('preview' if partial else 'all', idx, layout, by, data, edge, rec, None, seed)
        summary.extend(v)
        diagnostics.append(d)
        blocks.extend(b)
        print(seed, len(idx), {k: round(v[0][k],5) for k in
              ('released','slice','aligned','edge','recency','recency_slice')})
    for name, rows in [('summary', summary), ('diagnostics',diagnostics), ('blocks', blocks),
                       ('agreement', checks)]:
        if rows:
            table(dest/(PREFIX+name+'.csv'), rows, check=not src)
    if partial:
        return
    decisions = choose(summary)
    path = dest/'selection_policy.csv'
    table(path, decisions, check=not src)
    print('selection policy SHA256', hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    if decisions_only:
        return
    outcomes = consequences(decisions, read(dest/'refit_summary.csv'))
    table(dest/'selection_outcomes.csv', outcomes, check=not src)
    for r in outcomes:
        if r['seed']=='mean':
            print(r['baseline'], r['pipeline'], r['weight'], round(r['val_gap'],6),
                  r['choice'], r['cost_against_reference'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect', type=Path)
    g.add_argument('--check', action='store_true')
    p.add_argument('--folder', type=Path, default=HERE)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--decisions-only', action='store_true')
    a = p.parse_args()
    if a.partial and (not a.collect or a.folder.resolve()==HERE):
        p.error('preview requires --collect and another folder')
    run(a.collect, a.folder, a.partial, a.decisions_only)
