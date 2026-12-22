"""Build the public aggregate tables from a completed run in a new directory.

No individual query IDs, traces, predictions, checkpoint arrays or private
metadata files are exported. Inspect new tables before any redistribution.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

FOLLOWUP = (
    'choice_modes', 'choice_ceilings', 'choice_robustness', 'selection_bounds',
    'selection_summary', 'selection_policy', 'selection_outcomes', 'refit_summary',
    'paired_summary', 'dropout_summary', 'dropout_dispersion',
    'prefix_effects', 'memory_metrics', 'native_summary', 'native_diagnostics',
    'relative_cost', 'depth_pairs', 'citation_models', 'citation_pairs', 'citation_subset_pairs',
)
PARENT = ('simple', 'triage', 'role_caps', 'weight_pairs', 'weight_cert')


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    records = list(rows)
    if not records:
        raise ValueError(f'No data for {path.name}')
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def histograms(path):
    with np.load(path / 'selection_groups.npz', allow_pickle=False) as f:
        for split in ('val', 'test'):
            for i, key in [(0, 'prior_empty'), (4, 'second_rounded')]:
                sizes, counts = np.unique(f[split][:, i], return_counts=True)
                for size, n in zip(sizes, counts, strict=True):
                    yield dict(split=split, criterion=key, size=int(size), queries=int(n))


def fixed(path):
    for task in ('software', 'github'):
        ref = [v for v in read(path / f'baselines_{task}.csv') if v['score']=='recency_online']
        n = sum(int(v['n']) for v in ref)
        for seed in (123, 124, 125):
            fitted = read(path / f'sthn_{task}_{seed}_2_0_0.csv')
            if [(r['start'], r['n']) for r in ref] != [(r['start'], r['n']) for r in fitted]:
                raise ValueError('Inconsistent batches')
            for layout, key, other in [('column','example_reducer','only_bad_reducer'),
                                       ('rows','mrr','correct')]:
                a = sum(int(r['n'])*float(r[key]) for r in fitted)/n
                b = sum(int(r['n'])*float(r[other]) for r in ref)/n
                yield dict(task=task, seed=seed, layout=layout, queries=n, sthn=a, recency=b)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path, help='reconstructed parent results with a followup/ subfolder')
    ap.add_argument('out', type=Path, help='a new empty directory')
    args = ap.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        ap.error('use a fresh directory')
    parent = args.run
    follow = parent / 'followup'
    write(dest / 'sizes.csv', histograms(follow))
    write(dest / 'fixed.csv', fixed(parent))
    for directory, names in ((parent, PARENT), (follow, FOLLOWUP)):
        for name in names:
            records = read(directory / (name + '.csv'))
            for row in records:
                row.pop('score_digest', None)
            write(dest / (name + '.csv'), records)


if __name__ == '__main__':
    main()
