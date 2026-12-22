"""Process every archived validation query for the retrospective choice study."""
from pathlib import Path
import argparse
import contextlib
import tempfile
import time
import torch
import numpy as np
from selection_data import load, HERE
from full_native import context, setup, verify_input, evaluate, write, table
from native_state import sequential
from refit_eval import SEEDS, parameters, network, digest, test

CHECKS = (0, 1, 372)


@torch.inference_mode()
def run(args, cache, shards, fits):
    events, neg, spans = load(cache)
    assert len(spans) == 373
    lo = spans[0][0]
    ns, src = context(cache)
    graph = setup(cache, ns, src, events)
    if args.stage == 'state':
        return sequential(ns, graph, events, neg, lo, spans, shards/'selection_state.csv')
    sampler, _ = ns['get_parallel_sampler'](graph, 50)
    if args.stage == 'check':
        rows = []
        for k in CHECKS:
            l, h = spans[k]
            for aligned in (False, True):
                rows.append(verify_input(ns, sampler, events[l:h], neg[l-lo:h-lo], l, aligned,
                                         shards, k, split='val'))
        write(shards/'selection_checked.csv', rows)
        return
    saved = {k: parameters(fits, k) for k in SEEDS}
    ns['weight_reader'] = lambda name, k: saved[k]
    for k in SEEDS:
        best = min(table(fits/f'refit_{k}.csv')[1::2], key=lambda r: float(r['loss']))
        assert int(best['selected']) == 1 and best['digest'] == digest(network(ns, k))
    if args.stage == 'function':
        return test(ns, events, neg, lo, spans, args.threads, cache, shards,
                    CHECKS, 'val', 'selection_')
    order = list(CHECKS) + [i for i in range(len(spans)) if i not in CHECKS]
    for k in order[args.stripe::args.stripes]:
        dest = shards/f'eval_{k:03d}.npz'
        if dest.exists():
            continue
        l, h = spans[k]
        tic = time.monotonic()
        rows, vals = evaluate(ns, sampler, events[l:h], neg[l-lo:h-lo], l, args.threads, SEEDS)
        write(dest.with_suffix('.csv'), rows)
        tmp = dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **vals)
        tmp.replace(dest)
        print('done validation', k, round(time.monotonic()-tic, 2), time.ctime(), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--shards', type=Path, required=True)
    p.add_argument('--fits', type=Path, default=HERE)
    p.add_argument('--stage', choices=('state', 'check', 'function', 'score'), required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--stripe', type=int, default=0)
    p.add_argument('--stripes', type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.stripe < a.stripes and (a.stage == 'score' or a.stripes == 1)
    cache, dest, fits = map(Path.resolve, (a.cache, a.shards, a.fits))
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    with tempfile.TemporaryDirectory(dir=cache) as tmp, contextlib.chdir(tmp):
        run(a, cache, dest, fits)
