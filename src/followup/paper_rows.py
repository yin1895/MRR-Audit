"""Read the checked CSVs and typeset numerical rows of the additional tables.

With --paper, check the row contents in the LaTeX source. The other checks
validate the CSVs themselves. This helper never modifies the paper or inputs.
"""
from pathlib import Path
import argparse
import csv
import math
import re


def rows(folder, stem):
    with (folder / (stem + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def one(data, **where):
    row, = [r for r in data if all(r[k] == str(v) for k, v in where.items())]
    return row


def num(x, digits=4, signed=False):
    value = float(x)
    if not math.isfinite(value) or abs(value) > 1:
        raise ValueError(x)
    t = format(value, ('+' if signed else '') + '.' + str(digits) + 'f')
    t = re.sub(r'^([+-]?)0\.', r'\1.', t)
    return '$' + t + '$'


def interval(r, field):
    a, b = (num(r[field + '_' + u], 4, True).strip('$') for u in ('p025', 'p975'))
    return '$[' + a + ',' + b + ']$'


def n(x):
    return f'{int(x):,}'


def depth(folder):
    data = rows(folder, 'depth_pairs')
    assert len(data) == 72
    for key, label in [('scifact', 'SciFact'), ('arguana', 'ArguAna'), ('fiqa', 'FiQA'), ('quora', 'Quora')]:
        for d in (10, 50, 100):
            group = [r for r in data if r['task'] == key and r['depth'] == str(d)]
            assert len(group) == 6
            a = one(group, A='mini', B='bm25')
            counts = [sum(r[k] == 'True' for r in group) for k in ('flip', 'all_and_margin', 'boot_opposite')]
            assert a['primary'] == str(d == 100)
            yield (label, str(d), n(a['hits']), num(a['before'], 5, True), interval(a, 'old'),
                   num(a['after'], 5, True), interval(a, 'new'), num(a['ir_gap'], 5, True),
                   '/'.join(map(str, counts)))


def citation(folder):
    data = rows(folder, 'citation_models')
    assert len(data) == 7
    for steps in (4096, 512, 0):
        for seed in ((123, 124, 125) if steps else (0,)):
            r = one(data, tag=f's{seed}_{steps}' if steps else 'cosine')
            yield (n(steps) if steps else 'Cosine', str(seed) if seed else '--',
                   num(r['before'], 5), num(r['after'], 5),
                   n(r['changed']), n(r['removed_first']))


MODES = {'eval': 'A, off', 'paired': 'B, off', 'active': 'B, on'}


def choice(folder):
    data = rows(folder, 'choice_modes')
    for mode, label in MODES.items():
        base = dict(mode=mode, seed='mean', baseline='edge')
        r, c, a = [one(data, **base, pipeline=p, weight=w)
                   for p, w in [('released', 'batch'), ('slice', 'query'), ('aligned', 'query')]]
        assert r['choice'] == c['choice'] == 'sthn'
        assert r['cost'] == c['cost']
        if r['repaired_choice'] == 'edge':
            assert abs(float(r['cost']) - (float(r['reference_test']) - float(r['aligned_eval_test']))) < 1.e-12
        elif r['repaired_choice'] == 'sthn':
            assert float(r['cost']) == 0
        else:
            assert r['repaired_choice'] == 'unresolved' and r['cost'] == ''
        yield (label, num(r['sthn_val']), num(c['sthn_val']), num(a['sthn_val']),
               num(r['aligned_eval_test']), num(r['cost']) if r['cost'] else '--')


def seeds(folder):
    data = rows(folder, 'choice_modes')
    errors = rows(folder, 'choice_robustness')
    for mode, label in MODES.items():
        for seed in (1, 2, 3):
            base = dict(mode=mode, seed=seed, baseline='edge')
            r, c, a = [one(data, **base, pipeline=p, weight=w)
                       for p, w in [('released', 'batch'), ('slice', 'query'), ('aligned', 'query')]]
            q = one(errors, mode=mode, seed=seed)
            yield (label, str(seed), num(r['sthn_val']), num(c['sthn_val']), num(a['sthn_val']),
                   num(a['sthn_apparent_test']), num(r['aligned_eval_test']), n(q['val_h']), n(q['test_h']),
                   num(math.floor(math.nextafter(10000*float(q['cost_lower']), -math.inf))/10000)
                   if q['cost_lower'] else '--')


def memory(folder):
    data = rows(folder, 'memory_metrics')
    for split, name in [('val', 'Validation'), ('test', 'Test')]:
        a = one(data, split=split, prefix='batch')
        b = one(data, split=split, prefix='earlier')
        yield (name, num(a['mrr'], 5), num(b['mrr'], 5), n(b['before']), n(b['after']), n(b['changed']))


def prefix(folder):
    data = rows(folder, 'prefix_effects')
    for arm, label in [('source', 'Source'), ('through', 'All')]:
        for seed in (1, 2, 3):
            r = one(data, arm=arm, seed=seed)
            yield (label, str(seed), n(r['ranks']), n(r['improve']), n(r['worse']),
                   n(r['crossed_1e5']), num(r['delta'], 5, True))


def transfer(folder):
    data = rows(folder, 'native_summary')
    diag = rows(folder, 'native_diagnostics')
    for seed in (123, 124, 125):
        b = one(data, panel='all', seed=seed, weight='batch')
        q = one(data, panel='all', seed=seed, weight='query')
        s = one(diag, panel='all', seed=seed)
        yield (str(seed), num(b['released']), num(q['slice']), num(q['aligned']),
               num(s['joint']), num(s['double']))


TABLES = dict(choice=choice, seeds=seeds, memory=memory, prefix=prefix,
              transfer=transfer, depth=depth, citation=citation)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--only', choices=TABLES, nargs='+', default=tuple(TABLES))
    p.add_argument('--paper', type=Path, help='optional unpacked paper source directory')
    a = p.parse_args()
    for name in a.only:
        print('%', name)
        out = [' & '.join(v) + r'\\' for v in TABLES[name](a.folder)]
        if not a.paper:
            print('\n'.join(out))
            continue
        tex = 'experiments' if name == 'choice' else 'audit' if name in ('depth', 'citation') else 'protocol'
        s = (a.paper / (tex + '.tex')).read_text(encoding='utf8')
        part = s.split('% rows ' + name + '\n', 1)[1].split('% end ' + name + '\n', 1)[0]
        lines = [v.strip() for v in part.splitlines() if v.strip() and v.strip() != r'\midrule']
        if out != lines:
            raise ValueError((name, out, lines))
        print(len(out), 'rows match', tex + '.tex')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    main()
