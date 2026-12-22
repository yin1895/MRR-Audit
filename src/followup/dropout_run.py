"""Training-mode sensitivity of the pinned STHN caller.

Start from the saved state of the CPU generator immediately after training.
One job runs a validation/test sequence for one set of weights and one
layout. Checkpoints permit resuming after interruptions. The two layouts have
different root counts and do not purport to draw the same dropout masks.
"""
from pathlib import Path
import argparse
import contextlib
import tempfile
import gc
import hashlib
import resource
import time
import torch
import numpy as np
from selection_data import load, HERE
from full_native import (context, setup, stream, hashes, table, write, blocks, candidates,
                         test_start, TAG)
from native_summary import HASHES
from native_path import batch_feed, reduce, network
from native_fit import digest, SEEDS
from refit_eval import parameters

DRAWS = (20261222, 20261223, 20261224, 20261225)


def h(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def initialized(ns, fits, seed, random_seed):
    saved = parameters(fits, seed, "return_")
    ns['weight_reader'] = lambda name, k: saved
    m = network(ns, seed).train()
    assert all(q.training for q in m.modules())
    if random_seed:
        torch.manual_seed(random_seed)
    else:
        with np.load(fits/f'dropout_start_{seed}.npz', allow_pickle=False) as f:
            assert str(f['digest']) == digest(m)
            assert list(f['keys']) == [k for k, _ in m.named_modules()]
            assert f['training'].all()
            torch.random.set_rng_state(torch.from_numpy(f['state'].copy()))
    return m


def direct(ns, model, batch, neg, start, split, threads):
    _, _, feed = batch_feed(ns, batch, neg, start, split)
    raw, modes = [], []
    def check(m, args, y):
        modes.append((m.training, torch.is_grad_enabled(), torch.get_num_threads()))
        raw.append(y[1])
    handle = model.register_forward_hook(check)
    torch.set_num_threads(threads)
    result = ns['test'](None, None, model, feed, split)
    handle.remove()
    assert len(raw) == len(result[-1]) == 1 and modes[0][:2] == (True, False)
    d = reduce(ns, raw[0])
    assert d['column'] == float(result[0])
    return d, modes[0][2]


def diagnose(ns, logits, hidden, sizes, b):
    scores = logits.numpy().reshape(1001, b).T
    p, n = scores[:, 0], scores[:, 1:]
    d2 = (n > p[:, None]).sum(1) + (n >= p[:, None]).sum(1)
    val = float(ns['evaluator'].eval(dict(y_pred_pos=p, y_pred_neg=n,
                                           eval_metric=['mrr']))['mrr'])
    assert abs((2/(2+d2)).mean()-val) <= 5e-7
    empty = sizes.reshape(1002, b).T[:, 1:] == 0
    peers = empty[:, 1:] & empty[:, :1]
    x = hidden[b:].view(1001, b, 100).transpose(0, 1).view(torch.int32)
    same = (x[:, 1:] == x[:, :1]).all(-1).numpy() & peers
    broken = (n != p[:, None])
    z = np.column_stack((d2, peers.sum(1), same.sum(1), (peers & broken).sum(1),
                         (same & broken).sum(1)))
    assert z.min() >= 0 and z.max() <= 2000
    return val, z.astype('u2')


@torch.no_grad()
def forward(ns, sampler, model, batch, neg, start, split, index, aligned, check, threads, *, active=True):
    t = time.monotonic()
    before = torch.random.get_rng_state().clone()
    x, sizes, _ = stream(ns, batch, neg, aligned, sampler)
    ids = hashes(x, sizes)
    torch.set_num_threads(threads)
    features = []
    handle = model.base_model.register_forward_hook(lambda m, v, y: features.append(y))
    assert torch.equal(before, torch.random.get_rng_state())
    assert model.training == active and not torch.is_grad_enabled()
    _, logits, _ = model(x, 1000 if aligned else 20, None)
    handle.remove()
    after = torch.random.get_rng_state().clone()
    assert (not torch.equal(before, after)) == active and len(features) == 1
    results = reduce(ns, logits)
    details = np.zeros((0, 5), dtype='u2')
    mrr = ''
    if aligned:
        mrr, details = diagnose(ns, logits, features[0], sizes, len(batch))
    row = dict(split=split, index=index, start=start, n=len(batch), training=active, grad=False,
               layout='aligned' if aligned else 'released', before=h(before), after=h(after),
               slots=x[2], roots=len(sizes), sampler_edges=int(sizes.sum()),
               **dict(zip(HASHES, ids)), **results, mrr=mrr,
               direct='', direct_digest='', direct_threads='', direct_state='')
    del x, features, logits
    if check and not aligned:
        torch.random.set_rng_state(before)
        rr, workers = direct(ns, model, batch, neg, start, split, threads)
        actual = torch.random.get_rng_state().clone()
        row.update(direct=rr['column'], direct_digest=rr['digest'],
                   direct_threads=workers, direct_state=h(actual))
        assert torch.equal(after, actual), (h(after), h(actual))
        print('direct', split, index, row['column'], rr['column'], workers,
              rr['digest']==row['digest'], flush=True)
        torch.random.set_rng_state(after)
    assert torch.equal(after, torch.random.get_rng_state())
    print('mode', split, index, aligned, row['column'], mrr,
          'time', round(time.monotonic()-t, 2), 'peakMiB',
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, flush=True)
    return row, details, after

def run(args, cache, dest, fits):
    torch.set_num_threads(args.threads)
    a, validation, spans = load(cache)
    test = candidates(cache, TAG, a)
    splits = [('val', validation, spans), ('test', test, blocks(a)[0])]
    ns, src = context(cache)
    graph = setup(cache, ns, src, a)
    sampler = ns['get_parallel_sampler'](graph, 50)[0]
    seed = args.seed
    active = initialized(ns, fits, seed, 271828 if args.fixture else args.draw)
    if args.matched_eval:
        active.eval()
    parameter_hash = digest(active)
    aligned = args.layout == 'aligned'
    if args.fixture:
        l, r = splits[1][2][-1]
        batch = a[l:r]
        ng = test[l-test_start(a):]
        assert len(ng) == len(batch) == 6
        for branch in (False, True):
            a1, _, state = forward(ns, sampler, active, batch, ng, l, 'test',
                                   373, branch, True, args.threads)
            a2, _, _ = forward(ns, sampler, active, batch, ng, l, 'test',
                               373, branch, True, args.threads)
            assert a1['after'] == a2['before'] and a1['digest'] != a2['digest']
            if not branch:
                assert all(r['direct'] == r['column'] for r in (a1, a2))
        assert digest(active) == parameter_hash
        return
    if args.matched_eval:
        dest = dest/'paired'
    path = dest / f'{seed}_{args.layout}_{args.draw}'
    path.mkdir(parents=True, exist_ok=True)
    for split, neg, spans in splits:
        lo = spans[0][0]
        total = len(spans)
        selected = list(range(total))
        if args.draw:
            selected = [0]+[1+j*(total-3)//15 for j in range(16)]+[total-1]
        for idx in selected[args.stripe::args.stripes]:
            l, r = spans[idx]
            base = path / f'{split}_{idx:03d}'
            log, data = base.with_suffix('.csv'), base.with_suffix('.npz')
            if data.is_file():
                row, = table(log)
                assert row['before'] == h(torch.random.get_rng_state())
                assert row['parameter_hash'] == parameter_hash
                with np.load(data, allow_pickle=False) as f:
                    torch.random.set_rng_state(torch.from_numpy(f['state'].copy()))
                assert h(torch.random.get_rng_state()) == row['after']
                continue
            check = not args.matched_eval and not args.draw and ((seed == 1 and idx in (0, 1, total-1)) or
                                      (split == 'test' and idx == total-1))
            row, details, after = forward(ns, sampler, active, a[l:r], neg[l-lo:r-lo],
                                           l, split, idx, aligned, check, args.threads, active=not args.matched_eval)
            write(log, [dict(seed=seed, draw=args.draw, parameter_hash=parameter_hash, **row)])
            tmp = base.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, details=details, state=after.numpy())
            tmp.replace(data)
            gc.collect()
    assert digest(active) == parameter_hash


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--shards', type=Path, required=True)
    p.add_argument('--fits', type=Path, default=HERE)
    p.add_argument('--seed', type=int, choices=SEEDS, default=1)
    p.add_argument('--layout', choices=('released','aligned'), default='released')
    p.add_argument('--draw', choices=(0, *DRAWS), type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--matched-eval', action='store_true', help='deterministic control on the same returned weights')
    p.add_argument('--stripes', type=int, default=1)
    p.add_argument('--stripe', type=int, default=0)
    a = p.parse_args()
    assert 0 <= a.stripe < a.stripes
    assert a.stripes==1 or a.matched_eval
    assert not a.matched_eval or (not a.draw and not a.fixture)
    assert a.draw == 0 or a.seed == 1
    assert torch.__version__ == '2.10.0+cpu'
    cache, dest, fits = map(Path.resolve, (a.cache, a.shards, a.fits))
    with tempfile.TemporaryDirectory(dir=cache) as s, contextlib.chdir(s):
        run(a, cache, dest, fits)
