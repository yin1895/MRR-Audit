"""Read-only checks of the recorded follow-up studies. Requires Python and NumPy.

Run from any directory. No model library, network, or benchmark cache is used.
Use --exhaustive for the two additional enumerations (longer).
"""
import argparse
import csv
from fractions import Fraction as Q
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

import numpy as np

import relative

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def rows(file):
    with (HERE / file).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def complexity():
    tree = relative.tree_gamma(600)
    stock = Q(32, 2**24 - 32)
    plans = dict(anchors=relative.design(600, 1000, tree),
                 single=relative.design(600, 1000, tree, window=(430, 500)),
                 thirds=relative.design(600, 1000, stock, window=(143, 175), parts=3))
    for r in rows('relative_designs.csv'):
        d = plans.pop(r['strategy'])
        assert Q(r['gamma']) == d.gamma
        for name in ('B', 'm', 'low', 'high', 'blocks', 'cuts', 'rounds', 'calls'):
            assert int(r[name]) == getattr(d, name)
        assert float(r['miss_at_most']) == float(d.risk) <= 2**-20
        assert float(r['p_at_least']) == float(d.detect)
    assert not plans
    for i, r in enumerate(rows('relative_stock.csv'), 1):
        assert i == int(r['K'])
        assert int(r['tests']) == int(r['equal']) == 16
        assert 0 <= float(r['max_rel']) < float(stock)
    assert i == 700
    for name, total, obs, upper in (
        ('relative', 533287, 'worst_round', 'proved'),
        ('groups', 890944, 'worst', 'bound'),
    ):
        data = rows(name + '_verify.csv')
        assert sum(int(r['systems']) for r in data) == total
        assert all(0 <= Q(r[obs]) <= Q(r[upper]) <= 1 for r in data)
    expected = dict(relative=44, code50=50, thirds=86, uniform_scores=44,
                    random_half=44, random_sparse=44, one_per_row=44, smoke=5)
    for mutation in ('one_replacement', 'opposite_two_rows'):
        data = rows('relative_sensitivity.csv')
        for strategy, final in expected.items():
            series = [r for r in data if r['strategy'] == strategy and r['mutation'] == mutation]
            assert int(series[-1]['calls']) == final
            assert [int(r['calls']) for r in series] == sorted(set(int(r['calls']) for r in series))
            hits = [int(r['detected']) for r in series]
            assert hits == sorted(hits) and 0 <= hits[0] <= hits[-1] <= 2048
            for r in series:
                assert int(r['placements']) == 2048
                assert Q(r['gamma']) == (stock if strategy == 'thirds' else tree)
                assert (int(r['min_hits']) > 0) == (int(r['detected']) == 2048)
            if strategy == 'smoke':
                assert hits[-1] == 0
            elif strategy in ('one_per_row', 'random_sparse'):
                assert 0 < hits[-1] < 2048
            else:
                assert hits[-1] == 2048
    found = {}
    for r in rows('relative_collision.csv'):
        found[r['suite']] = int(r['detected'])
        assert 0 <= int(r['detected']) <= int(r['different_math']) <= int(r['calls'])
        assert (int(r['first']) > 0) == (int(r['detected']) > 0)
        assert len({int(r[k]) for k in ('extra_1', 'extra_2', 'omitted_1', 'omitted_2')}) == 4
    assert found == dict(smoke=0, fixed50=0, fresh50=8, absolute=44, relative=15,
                         split_relative=34, witness=1)
    timing = rows('relative_cost.csv')
    for name, calls in dict(direct=1, smoke=5, code50=50, abs5=763, absG=923, anchor=163,
                            relative=44, stock_44=44, stock_86=86).items():
        data = [r for r in timing if r['strategy'] == name]
        assert sorted(int(r['seed']) for r in data) == list(range(20261222, 20261227))
        assert all(int(r['calls']) == calls for r in data)
        times = [float(r['seconds']) for r in data]
        assert all(math.isfinite(t) and t > 0 for t in times)
        print(f'{name:10s} {calls:3d} calls, median {1000*statistics.median(times):.3f} ms')
    assert len(timing) == 45
    print('Scalar test plans, small-instance summaries and recorded stress tests passed.')


def citation_checkpoints():
    shapes = None
    digests = set()
    for seed in (123, 124, 125):
        for steps in (512, 4096):
            with np.load(HERE / f'citation_loss_{seed}_{steps}.npz', allow_pickle=False) as a:
                x = a['loss']
                h = a['pairs_sha256'].item()
                assert re.fullmatch(r'[0-9a-f]{64}', h) and h not in digests
                digests.add(h)
                assert x.shape == (steps,) and np.isfinite(x).all() and (x >= 0).all()
                if steps == 512:
                    short = x
                else:
                    np.testing.assert_array_equal(x[:512], short)
            with np.load(HERE / f'citation_fit_{seed}_{steps}.npz', allow_pickle=False) as a:
                spec = {name: a[name].shape for name in a.files}
                assert len(spec) == 15 and spec['layers.0.lin_l.weight'] == (256, 128)
                assert shapes is None or shapes == spec
                shapes = spec
                assert all(np.isfinite(a[name]).all() for name in a.files)
    print('Six GraphBolt checkpoints and matching training prefixes checked.')


def run(name, *args, cwd=HERE):
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(PARENT), OPENBLAS_NUM_THREADS='1')
    p = subprocess.run([sys.executable, '-B', str(HERE / (name + '.py')), *args],
                       env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode('utf8', errors='replace').strip()
    if p.returncode:
        print(out, file=sys.stderr)
        raise SystemExit(f'{name} exited with status {p.returncode}')
    print(name, 'OK', out.splitlines()[-1][:125] if out else '', flush=True)


def transferred():
    """Check the subset contrast and count failures of the joint-call control."""
    data=rows('native_summary.csv')
    earlier=rows('native_earlier.csv')
    sub=rows('native_agreement.csv')
    assert len(earlier)==36 and len(sub)==54
    different=[(int(e['index']),int(e['seed']),e['mode']) for e in earlier if e['digest_equal']!='True']
    print('earlier logit digest differences',different)
    by={(r['panel'],int(r['seed'])):r for r in data if r['weight']=='query'}
    with np.load(HERE/'native_eval.npz',allow_pickle=False) as z:
        assert list(z['index'])==list(range(374))
        for k in (123,124,125):
            x=dict(zip(z['columns'],z['seed'+str(k)].T,strict=True))
            assert x['rank'].shape==(223471,)
            assert np.array_equal(x['rank'],x['fixed'])
            complete=x['joint_broken'][265:-6].reshape(372,600)
            n_outside=np.count_nonzero(complete.reshape(-1,150)[:,:148])
            print('transferred',k,'unequal pairs',*(int(x[a].sum()) for a in
                  ('split_broken','joint_broken','double_broken')),
                  'outside last two of 150 within full batches',n_outside,
                  'different joint and double ranks',np.count_nonzero(x['joint']!=x['double']))
            for tag in ('design16','all'):
                r=by[tag,k]
                assert int(r['queries'])=={'design16':9600,'all':223471}[tag]
                a,b,c,d=map(float,(r['aligned'],r['slice'],r['recency'],r['recency_slice']))
                assert abs(float(r['fixed_gap'])-(a-c))<1e-12
                assert abs(float(r['slice_gap'])-(b-c))<1e-12
                assert abs(float(r['shared_slice_gap'])-(b-d))<1e-12
                if tag=='all':
                    assert abs(a-x['rank'].mean())<5e-7
                print('   ',tag,'column on one side / both sides, sign changes',
                      (a-c)*(b-c)<0,(a-c)*(b-d)<0)


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exhaustive', action='store_true')
    parser.add_argument('--only', choices=('theory', 'inputs', 'temporal', 'retrieval'),
                        help='restrict this run to a particular group of checks')
    args = parser.parse_args()
    if args.only in (None, 'theory'):
        complexity()
        run('groups_public', '--check')
        run('../test_selection')
        if args.exhaustive:
            with tempfile.TemporaryDirectory() as temp:
                run('test_relative', cwd=temp)
                assert (Path(temp) / 'relative_verify.csv').read_bytes() == (
                    HERE / 'relative_verify.csv').read_bytes()
            run('test_groups')
    if args.only in (None, 'inputs'):
        for name in ('mode_witness', 'selection_bounds', 'history_check', 'prefix_check'):
            run(name, '--check')
        citation_checkpoints()
    if args.only in (None, 'temporal'):
        for name in ('prefix_effects', 'native_summary', 'refit_summary', 'selection_summary',
                     'paired_summary', 'dropout_summary', 'choice_report'):
            run(name, '--check')
        transferred()
        run('memory_summary')
    if args.only in (None, 'retrieval'):
        for name in ('depth_report', 'depth_repeat', 'citation_report', 'citation_subset'):
            run(name, '--check')
    print('All requested checks passed.')


if __name__ == '__main__':
    main()
