"""Run the released EdgeReMIND functions on Software in a private Linux CPU process.

Load three pinned modules. The TGM logging adapter and unused type names are
supplied in memory. Feed the training index, trainer, validation selector and
test scorer the event slices and official negatives directly.
"""
import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import requests
import numpy as np
import torch
from selection_data import load, HERE
from trace import candidates
from native_summary import table

REV = '41c0db2df31bf4ab60e6e4fec8176932314e3ec8'
FILES = {
    'edgeremind': '532ef29a085e6dd585fbff2de9dd4efe26e507dc',
    'edgeremind_index': '909478da14868726a877ce660edaf580a5f9e128',
    'edgeremind_benchmark': '11a279607a7c043f12184dea39a0bb3053a479c6',
    'caller': 'db96ec9e6766e415a8debdda088a42a6fe689e9b',
}
SEED = 1337
BS = 200


def obtain(cache, name):
    root = cache/'memory'/REV
    root.mkdir(parents=True, exist_ok=True)
    file = root/(name+'.py')
    source = 'examples/linkproppred/thgl/edgeremind.py' if name=='caller' else (
             'tgm/nn/modules/'+name+'.py')
    if not file.is_file():
        response = requests.get(f'https://raw.githubusercontent.com/BryantPollard/EdgeReMIND/{REV}/{source}',
                                timeout=45)
        response.raise_for_status()
        data = response.content
    else:
        data = file.read_bytes()
    assert hashlib.sha1(f'blob {len(data)}'.encode('ascii')+b'\0'+data).hexdigest()==FILES[name]
    if not file.exists():
        file.write_bytes(data)
    return file


def definitions(cache):
    def module(name, **attrs):
        m = ModuleType(name)
        vars(m).update(**attrs)
        sys.modules[name] = m
        return m
    assert 'tgm' not in sys.modules
    for name in ('tgm','tgm.nn','tgm.nn.modules','tgm.util'):
        module(name, __path__=[])
    module('tgm.util.logging', _get_logger=logging.getLogger)
    module('tgm.core', DGBatch=SimpleNamespace, DGraph=SimpleNamespace)
    modules = []
    for name in FILES:
        f = obtain(cache, name)
        if name == 'caller':
            code = f.read_text(encoding='utf8')
            for token in ('epochs=30,', 'smooth_window=3,', 'bsize=200,', 'k=20,',
                          'feature_bsize=200,', 'opt_bsize=1024,', 'n_timescales=3,',
                          '1.0 / (7 * 86400)', 'geometric_factor=2.0,'):
                assert token in code, token
            continue
        spec = importlib.util.spec_from_file_location('tgm.nn.modules.'+name, f)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        modules.append(m)
    return modules


def tensors(a, neg=None):
    t, u, v, r = torch.tensor(a.astype('i8')).T
    out = SimpleNamespace(edge_time=t, edge_src=u, edge_dst=v, edge_type=r)
    if neg is not None:
        out.neg_batch_list = torch.tensor(neg.astype('i8'))
    return out


class Batches:
    def __init__(self, events, neg):
        self.a, self.z = events, neg
        assert len(events)==len(neg)

    def __iter__(self):
        for i in range(0, len(self.z), BS):
            yield tensors(self.a[i:i+BS], self.z[i:i+BS])


def evaluate(alg, idx, model, index, events, lo, spans, workers):
    theta = model.theta.detach().cpu().numpy()
    assert theta.shape==(14,15) and np.isfinite(theta).all()
    data = {}
    rows = []
    for name, neg in spans:
        a = events[lo:lo+len(neg)]
        t, u, v, r = a.astype('i8').T
        before_block = lo + (np.arange(len(a))//BS)*BS
        strict = np.searchsorted(events[:, 0], t, side='left')
        assert strict.min() >= lo and (strict <= np.arange(lo, lo+len(neg))).all()
        assert (events[strict-1,0] < t).all() and (events[strict,0]==t).all()
        raw = alg.evaluate_parallel(Batches(a, neg), index, theta, lo, BS, workers)
        print(name,'full driver MRR',raw,flush=True)
        for rule, cut in (('batch',before_block),('earlier',strict)):
            rr = idx.parallel_evaluate(index, theta, u, r, t, cut, v, neg, num_workers=workers)
            d = np.rint(2/rr-2).astype('i8')
            m = neg.shape[1]
            assert np.all((0<=d) & (d<=2*m))
            assert np.array_equal(rr, 2/(2+d))
            if rule=='batch':
                assert abs(raw-rr.mean()) < 1e-12
            # Check positions, source/destination order and mid-ranks directly.
            for j in np.linspace(0, len(a)-1, 101, dtype='i8'):
                ids = np.r_[v[j], neg[j]].astype('i8')
                features = index.query_features(int(u[j]), int(r[j]), int(t[j]), int(cut[j]), ids)
                scores = features @ theta[r[j]]
                assert np.isfinite(scores).all()
                assert (scores[1:] > scores[0]).sum()+(scores[1:] >= scores[0]).sum()==d[j]
            data[name+'_'+rule] = d.astype('u2')
            rows.append(dict(split=name, prefix=rule, queries=len(a), mrr=rr.mean(), native_mrr=raw,
                             changed=int((d!=data[name+'_batch']).sum()),
                             before=int((cut<before_block).sum()),
                             after=int((cut>before_block).sum())))
            print(rows[-1],flush=True)
        lo += len(a)
    return rows, data

def run(cache, dest, workers, fixture, score_only):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    mod, idx, alg = definitions(cache)
    alg.tqdm = lambda x: x
    a, val, seq = load(cache)
    test = candidates(cache, 'software', a)
    lo, hi = seq[0][0], seq[-1][1]
    assert (lo, hi) == (1042866, 1266335)
    first = int(a[:,1:3].min())
    last = int(a[:,1:3].max())
    if fixture:
        a = np.vstack((a[lo-1200:lo+250], a[hi:hi+250]))
        val, test = val[:250], test[:250]
        lo, hi = 1200, 1450
    train, valid, testing = map(tensors, (a[:lo], a[lo:hi], a[hi:]))
    bank = idx.calibrate_bank_lambdas(train.edge_src.numpy(), train.edge_dst.numpy(),
               train.edge_time.numpy(), train.edge_type.numpy(), n_timescales=3, geometric_factor=2.)
    model = mod.EdgeReMINDPredictor(num_relations=14, decay_rate_srd=1./(7*86400),
                     decay_rate_d=None, init_weights=(1.,1e-3,1e-2,2.,1e-2,0.), bank_lambdas=bank)
    tr = mod.EdgeReMINDTrainer(model, first_dst=first, last_dst=last, k=20, feature_bsize=200,
                                max_train_queries=2_000_000, seed=SEED)
    index, n_train, n_val = alg.build_full_index(train, valid, testing, 1./(7*86400), None,
                                               bank_lambdas=bank)
    assert (n_train, n_val) == (lo, hi-lo)
    fit = dest/'memory_fit.npz'
    curve = dest/'memory_curve.txt'
    if not score_only:
        label, best = alg.train_learned(model, tr, index, train, Batches(a[lo:hi], val),
                num_relations=14, first_dst=first, last_dst=last, num_workers=workers,
                epochs=3 if fixture else 30, lr=.001, opt_bsize=1024, n_train=n_train,
                bsize=BS, patience=0, min_delta=1e-3, shrinkage=0., smooth_window=3,
                val_curve_path=str(curve))
        np.savez_compressed(fit, bank=bank, theta=model.theta.detach().cpu().numpy(),
                            best=best, seed=SEED, selected=label, rev=REV)
    with np.load(fit, allow_pickle=False) as f:
        assert str(f['rev']) == REV and np.array_equal(f['bank'],bank)
        choices = json.loads(curve.read_text())
        assert choices['best_label']==str(f['selected']) and float(f['best'])==choices['best_raw_val_mrr']
        model.theta = torch.tensor(f['theta'].copy())
        best = float(f['best'])
    gc.collect()
    rows, payload = evaluate(alg, idx, model, index, a, lo, [('val',val),('test',test)], workers)
    assert abs(rows[0]['mrr']-best)<1e-12
    table(dest/'memory_metrics.csv',rows)
    np.savez_compressed(dest/'memory_ranks.npz',**payload)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--score-only', action='store_true')
    args = p.parse_args()
    cache = args.cache.resolve()
    if args.fixture:
        with tempfile.TemporaryDirectory(dir=cache) as root:
            run(cache, Path(root), args.workers, True, False)
    else:
        run(cache, args.out.resolve(), args.workers, False, args.score_only)
