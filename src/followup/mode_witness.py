"""Check the module returned by the June example, without explicitly enabling training.

The fixture uses small training and loss-validation prefixes and two six-event
ranking batches. Only the mode flags and repeatability have meaning here.
"""
from pathlib import Path
import argparse
import contextlib
import copy
import csv
import hashlib
import re
import tempfile


def observe(cache, dest, ns, best, stream, selected, threads):
    import torch
    from native_path import batch_feed, reduce, write, test_start, candidates, TAG
    from native_fit import digest
    from selection_data import load
    def state():
        return hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest()
    assert all(q.training for q in best.modules())
    control = copy.deepcopy(best).eval()
    a, val, spans = load(cache)
    test = candidates(cache, TAG, a)
    assert torch.equal(stream, torch.random.get_rng_state())
    rows = []
    for model, label in ((best, 'returned'), (control, 'eval')):
        for split, lo, neg in (('val', spans[0][0], val), ('test', test_start(a), test)):
            start = lo + len(neg) - 6
            for repeat in (1, 2):
                assert digest(model) == selected['digest']
                _, _, sampler = batch_feed(ns, a[start:start+6], neg[-6:], start, split)
                calls, values = [], []
                def record(module, args, value):
                    calls.append((module.training, torch.is_grad_enabled(), torch.get_num_threads()))
                    values.append(value[1].detach())
                handle = model.register_forward_hook(record)
                torch.set_num_threads(threads)
                before = state()
                result = ns['test'](None, None, model, sampler, split)
                after = state()
                handle.remove()
                assert len(calls) == len(values) == len(result[-1]) == 1
                active, grad, workers = calls[0]
                metrics = reduce(ns, values[0])
                assert metrics['column'] == float(result[0])
                assert digest(model) == selected['digest']
                rows.append(dict(seed=1, epoch=selected['epoch'], parameter=selected['digest'],
                                 split=split, start=start, n=6, branch=label, repeat=repeat,
                                 training=int(active), grad=int(grad), threads=workers,
                                 before=before, after=after, **metrics))
    write(dest/'mode_witness.csv', rows)


def verify(home):
    with (home/'mode_witness.csv').open(newline='', encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    assert len({r['parameter'] for r in rows}) == 1
    assert len({r['epoch'] for r in rows}) == 1
    for i, r in enumerate(rows):
        active = i < 4
        val = i % 4 < 2
        for field in ('parameter', 'before', 'after', 'digest'):
            assert re.fullmatch('[a-f0-9]{64}', r[field])
        assert r['seed'] == '1' and r['epoch'] in ('1','2')
        assert r['branch'] == ('returned' if active else 'eval')
        assert r['split'] == ('val' if val else 'test')
        assert int(r['start']) == (1266335-6 if val else 1266335+223471-6)
        assert int(r['n']) == 6 and int(r['repeat']) == i%2 + 1
        assert int(r['training']) == active and not int(r['grad']) and int(r['threads']) >= 1
        assert (r['before'] != r['after']) == active
        if i:
            assert r['before'] == rows[i-1]['after']
        if i%2:
            assert (r['digest'] != rows[i-1]['digest']) == active
        higher, tied, n = [int(r[k]) for k in ('higher','tied','opponents')]
        assert n == 6*1002//22*21-1 and min(higher,tied)>=0 and higher+tied<=n
        assert abs(float(r['column']) - (1-(higher/2+tied/3)/n)) < 5e-7
    print('Returned model has training enabled under no_grad on both splits. '
          'Repeated logits change only for that model. Four matched contrasts checked.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--cache', type=Path)
    g.add_argument('--check', action='store_true')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    dest = a.out.resolve()
    if a.cache:
        import torch
        from native_fit import run
        assert torch.__version__ == '2.10.0+cpu'
        torch.set_num_threads(1)
        cache = a.cache.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as s, contextlib.chdir(s):
            run(cache, dest, 1, 1, True, observe)
    verify(dest)
