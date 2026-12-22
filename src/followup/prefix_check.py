"""Does deleting strictly later edges change a history at the source?

The source block is chronological. This argument must not be used as-is for
destinations that also appear in other blocks at nonmonotone query times.
"""
from pathlib import Path
import argparse
import numpy as np
from native_summary import read, table, HERE

COLS = ('full', 'present', 'past', 'eligible', 'integer')
NAMES = ('val', 'test')


def cuts(g, u, t):
    # One integer key per (source, time). This dataset uses Unix seconds.
    times = np.asarray(g['ts']).astype('i8')
    assert np.all((0 < times) & (times < 2**31))
    ptr = g['indptr'].astype('i8')
    shift = np.int64(2**32)
    assert u.max() < 2**31-1
    offset = np.repeat(np.arange(len(ptr)-1,dtype='i8')*shift, np.diff(ptr))
    physical = offset + times
    rounded = offset + times.astype('f4').astype('i8')
    assert (np.diff(physical)>=0).all() and (np.diff(rounded)>=0).all()
    now = u.astype('i8')*shift + t
    f32 = t.astype('f4')
    assert (f32-np.float32(1e-7)==f32).all()
    key = u.astype('i8')*shift + f32.astype('i8')
    left = ptr[u]
    right = ptr[u+1]
    lo = rounded.searchsorted(key,'left')
    hi = rounded.searchsorted(key,'right')
    incl = physical.searchsorted(now,'right')
    excl = physical.searchsorted(now,'left')
    assert np.all((left<=lo)&(lo<=excl)&(excl<incl)&(incl<=hi)&(hi<=right))
    # Exclusive upper index x. The sampler skips adjacency position zero
    # and tests the LAST 50 positions before filtering by converted time.
    def size(x):
        return (lo-np.maximum(left+1,x-50)).clip(min=0)
    counts = np.column_stack((size(hi),size(incl),size(excl),size(lo),
                              (excl-left-1).clip(0,50))).astype('u1')
    assert np.all(counts[:,1:]>=counts[:,:-1])
    return counts, (left,lo,hi,incl,excl)


def check_eids(g,sampler,u,t,k,lo):
    # Simultaneous calls at equal binary32 time preserve the pointer sequence.
    rounded = t.astype('f4')
    runs = np.r_[0,1+np.flatnonzero(np.diff(rounded)),len(u)]
    sampler.reset()
    for a,b in zip(runs,runs[1:]):
        sampler.sample(u[a:b].tolist(),rounded[a:b].tolist())
        ret = sampler.get_ret()[0]
        n = k[a:b].astype('i8')
        j = np.repeat(np.arange(b-a),n)
        loc = np.arange(len(j))-(n.cumsum()-n)[j]
        sel = lo[a:b][j]-1-loc
        assert np.array_equal(ret.row(),j)
        assert np.array_equal(ret.eid(),g['eid'][sel])
        assert np.all(g['ts'][sel] < t[a:b][j])


def truncated(g,ns,t,counts,positions):
    # Give each changed query an isolated adjacency ending at its own cutoff.
    # Only the last 51 records are needed: 50 inspected plus the first if short.
    # Keep original edge IDs and times. Destination labels are immaterial at one hop.
    left,lo,hi,incl,excl=positions
    ids=np.flatnonzero(counts[:,0]!=counts[:,2])
    if len(ids)==0:
        return 0
    for stage,cut in enumerate((hi,incl,excl)):
        right=cut[ids]
        n=np.minimum(51,right-left[ids])
        ptr=np.r_[0,np.cumsum(n)]
        root=np.repeat(np.arange(len(ids)),n)
        sel=(right-n)[root]+np.arange(len(root))-ptr[root]
        graph=dict(indptr=ptr.astype('i4'),indices=root.astype('i4'),
                   eid=g['eid'][sel],ts=g['ts'][sel])
        s=ns['get_parallel_sampler'](graph,50)[0]
        s.reset()
        s.sample(np.arange(len(ids)).tolist(),t[ids].astype('f4').tolist())
        obj=s.get_ret()[0]
        n=counts[ids,stage].astype('i8')
        j=np.repeat(np.arange(len(ids)),n)
        pos=lo[ids][j]-1-(np.arange(len(j))-(n.cumsum()-n)[j])
        assert np.array_equal(obj.row(),j)
        assert np.array_equal(obj.eid(),g['eid'][pos])
        assert np.all(g['ts'][pos]<t[ids][j])
    return len(ids)


def run(cache,folder):
    from full_native import context,setup,TAG,edges,test_start
    import torch
    torch.set_num_threads(1)
    ns,base=context(cache)
    a=edges(cache,TAG)
    g=setup(cache,ns,base,a)
    sampler=ns['get_parallel_sampler'](g,50)[0]
    payload={}
    for split,x in zip(NAMES,(a[1042866:test_start(a)],a[test_start(a):])):
        t,u=x[:,:2].astype('i8').T
        counts,positions=cuts(g,u,t)
        check_eids(g,sampler,u,t,counts[:,0],positions[1])
        n=truncated(g,ns,t,counts,positions)
        print(split,'full ordered and three compact C++ checks for',n,flush=True)
        payload[split]=counts
    np.savez_compressed(folder/'prefix_lengths.npz',columns=COLS,**payload)


def verify(folder,check):
    history=read(folder/'history_checks.csv')
    dest=[]
    with np.load(folder/'prefix_lengths.npz',allow_pickle=False) as z:
        assert tuple(z['columns'])==COLS
        for split,n in zip(NAMES,(223469,223471)):
            c=z[split].astype('i8')
            assert c.shape==(n,5) and c.min()>=0 and c.max()<=50
            assert np.all(c[:,1:]>=c[:,:-1])
            blocks=[x for x in history if x['split']==split]
            starts=np.r_[0,np.cumsum([int(x['n']) for x in blocks])]
            assert starts[-1]==n
            for r,a,b in zip(blocks,starts[:-1],starts[1:],strict=True):
                assert (c[a:b,0]==0).sum()==int(r['source_empty'])
                assert ((c[a:b,0]==0)&(c[a:b,3]>0)).sum()==int(r['source_miss'])
            for i,j,label in [(0,1,'later'),(1,2,'same'),(2,3,'earlier_rounded'),
                              (3,4,'time_filter'),(0,2,'nonpast')]:
                delta=c[:,j]-c[:,i]
                changed=delta>0
                saved=(c[:,i]==0)&(c[:,j]>0)
                row=dict(split=split,removed=label,n=n,changed=changed.sum(),
                         restored=delta.sum(),empty_to_nonempty=saved.sum(),
                         max_restored=delta.max(),
                         batches=sum(int(changed[a:b].any()) for a,b in zip(starts,starts[1:])))
                print(row,flush=True)
                dest.append(row)
    table(folder/'prefix_summary.csv',dest,check=check)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    op=p.add_mutually_exclusive_group(required=True)
    op.add_argument('--cache',type=Path)
    op.add_argument('--check',action='store_true')
    p.add_argument('--folder',type=Path,default=HERE)
    a=p.parse_args()
    if a.cache:
        run(a.cache,a.folder)
    verify(a.folder,a.check)
