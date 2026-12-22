"""Validation and test guarantees use different inequalities. Verify counts offline."""
from pathlib import Path
import argparse
import numpy as np
from native_summary import HERE, read, table

SPLITS = ('val', 'test')
RULES = ('prior_empty', 'never_source', 'degree_le_one','second_prior','second_rounded')


def prepare(cache, dest):
    from selection_data import load
    from trace import candidates
    a, validation, seq = load(cache)
    test = candidates(cache, 'software', a)
    n = int(a[:, 1:3].max())+1
    first = np.full(n, np.iinfo('i4').max, dtype='i4')
    np.minimum.at(first, a[:, 1], a[:, 0])
    degree = np.bincount(a[:, 1], minlength=n)
    out = {}
    lo = seq[0][0]
    for label, z in zip(SPLITS, (validation, test), strict=True):
        # A first/second record check using the prefix through this split only.
        # The comparison to each row's time removes unavailable suffix records.
        prefix = a[:lo+len(z)]
        assert np.all(np.diff(prefix[:, 0]) >= 0)
        pcount = np.bincount(prefix[:, 1], minlength=n)
        perm = np.argsort(prefix[:, 1], kind='stable')
        second = np.full(n, np.iinfo('i4').max, dtype='i4')
        ids = np.flatnonzero(pcount>=2)
        starts = pcount.cumsum()-pcount
        at = perm[starts[ids]+1]
        assert np.array_equal(prefix[at,1],ids)
        second[ids] = prefix[at,0]
        assert (first<=second).all()
        rounded = second.astype('f4')
        k = np.empty((len(z), len(RULES)), dtype='u2')
        for i in range(0,len(z),2048):
            b = a[lo+i:lo+min(i+2048,len(z))]
            t = b[:, :1]
            x = np.column_stack([b[:,2],z[i:i+len(b)]])
            count = degree[x]
            masks = [first[x]>=t, count==0, count<=1, second[x]>=t, rounded[x]>=t.astype('f4')]
            assert not (masks[1] & ~masks[0]).any()
            for j, empty in enumerate(masks):
                k[i:i+len(b),j] = 1+(empty[:,0]*empty[:,1:].sum(1))
        out[label] = k
        lo += len(z)
    assert lo==len(a)
    np.savez_compressed(dest/'selection_groups.npz',**out)


def limits(dest, check):
    refs = [read(dest/'selection_edge.csv'), read(HERE.parent/'public_edgebank_software.csv')]
    previous = read(HERE.parent/'role_caps.csv')[0]
    prev_deg = read(HERE.parent/'support_sampler.csv')[0]
    assert previous['data']==prev_deg['data']=='software'
    rows=[]
    H = np.r_[0., np.cumsum(1./np.arange(1,1002))]
    with np.load(dest/'selection_groups.npz', allow_pickle=False) as f:
        assert set(f)==set(SPLITS)
        for label,n,r in zip(SPLITS, (223469,223471), refs, strict=True):
            k = f[label].astype('i8')
            assert k.shape == (n,len(RULES)) and k.min()>=1 and k.max()<=1001
            assert (k[:,1]<=k[:,0]).all() and (k[:,1]<=k[:,2]).all()
            assert (k[:,3]>=np.maximum(k[:,0],k[:,2])).all() and (k[:,4]>=k[:,3]).all()
            weights = [int(v['n']) for v in r]
            assert sum(weights)==n
            baseline = np.average([float(v['mrr']) for v in r], weights=weights)
            for j,rule in enumerate(RULES):
                h=k[:,j]
                u=2/(h+1)
                perm=H[h]/h
                batch=np.add.reduceat(u,np.r_[0,np.cumsum(weights)[:-1]])/weights
                assert np.all(u<=perm+1e-12) and u.max()<=1
                if label=='test' and j in (0,2):
                    expected=previous if j==0 else prev_deg
                    assert abs(u.mean()-float(expected['tie_ceiling']))<1e-12
                    assert abs(perm.mean()-float(expected['exchange_ceiling']))<1e-12
                row=dict(split=label,population=n,criterion=rule,
                         queries_with_peer=np.count_nonzero(h>1),peers=int((h-1).sum()),
                         tie=u.mean(),equal_batch=batch.mean(),exchange=perm.mean(),edge=baseline,
                         room=baseline-u.mean(),column_room=.5-baseline)
                print(label,rule,'tie',round(row['tie'],6),'roles',round(row['exchange'],6),
                      'edge',round(row['edge'],6),'margin',round(row['room'],6))
                rows.append(row)
    table(dest/'selection_bounds.csv',rows,check=check)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--cache',type=Path)
    g.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,default=HERE)
    a=p.parse_args()
    if a.cache:
        prepare(a.cache,a.out)
    limits(a.out,a.check)
