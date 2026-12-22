"""Check the second-event argument against every aligned sampler occurrence.

Use an independent construction of the first two event times and compare the
length stream by digest with the scored batches. 'miss' is additional empty
histories beyond the second-event sufficient condition.
"""
from pathlib import Path
import argparse
import contextlib
import tempfile
import numpy as np
from native_summary import HERE, table, read

TYPES = ('source','target','negative')
FIELDS = ('occurrences','none','only_first','rounded','miss','empty')


def run(cache, dest):
    from selection_data import load
    from full_native import context, setup, stream, hashes, blocks, candidates, TAG
    from native_state import Sequential
    import torch
    torch.set_num_threads(1)
    events, validation, seq = load(cache)
    test = candidates(cache, TAG, events)
    ns, base = context(cache)
    graph = setup(cache, ns, base, events)
    n = int(events[:, 1:3].max())+1
    rows = []
    with np.load(dest/'selection_groups.npz',allow_pickle=False) as archive:
        for split, neg, spans in (('val', validation, seq), ('test', test, blocks(events)[0])):
            low, high = spans[0][0], spans[-1][1]
            sampler = Sequential(ns['get_parallel_sampler'](graph,50)[0])
            times = np.full((n,2),np.iinfo('i4').max,dtype='i4')
            # Read records in file order, including separate records at equal times.
            where = np.zeros(n,'i1')
            for t,u in events[:high,:2]:
                j = where[u]
                if j<2:
                    times[u,j] = t
                    where[u] += 1
            assert np.all(times[:,0]<=times[:,1])
            rounded = times[:,1].astype('f4')
            labels = archive[split].astype('i8')
            for idx,(l,r) in enumerate(spans):
                ev = events[l:r]
                ng = neg[l-low:r-low]
                x,s,_ = stream(ns,ev,ng,True,sampler)
                hh = hashes(x,s)[-1]
                del x
                ids = np.column_stack((ev[:,1:3],ng))
                empty = s.reshape(1002,r-l).T==0
                t = ev[:,0,None]
                first = times[ids,0]>=t
                second = times[ids,1]>=t
                reduced = rounded[ids]>=t.astype('f4')
                assert not (first & ~second).any()
                assert not (second & ~reduced).any()
                assert not (reduced & ~empty).any(), (split,l,'sampling contradiction')
                for j,mask in ((0,first),(3,second),(4,reduced)):
                    k = 1 + mask[:,1]*mask[:,2:].sum(1)
                    assert np.array_equal(k,labels[l-low:r-low,j])
                peers = empty[:,1]*empty[:,2:].sum(1)
                assert np.all(peers+1>=labels[l-low:r-low,4])
                row = dict(split=split,index=idx,start=l,n=r-l,history_lengths=hh,
                           peer_sum=peers.sum(), cap=(2/(2+peers)).mean())
                for name,w in zip(TYPES, (slice(0,1),slice(1,2),slice(2,None)), strict=True):
                    vals = (empty[:,w].size,first[:,w].sum(),(second[:,w]&~first[:,w]).sum(),
                            (reduced[:,w]&~second[:,w]).sum(),(empty[:,w]&~reduced[:,w]).sum(),
                            empty[:,w].sum())
                    row.update({name+'_'+k:int(v) for k,v in zip(FIELDS,vals,strict=True)})
                rows.append(row)
                if idx%50==0:
                    print('checked',split,idx,'of',len(spans),flush=True)
    table(dest/'history_checks.csv',rows)


def verify(folder, check):
    totals = []
    rows = read(folder/'history_checks.csv')
    assert len(rows)==747
    with np.load(folder/'selection_groups.npz',allow_pickle=False) as f:
        for split, prefix, low in (('val','selection_',1042866),('test','native_',1266335)):
            segment = [r for r in rows if r['split']==split]
            traces = [r for r in read(folder/(prefix+'state.csv')) if r['layout']=='aligned']
            k = f[split].astype('i8')
            assert len(segment)==(373 if split=='val' else 374)
            q = 0
            cap = 0.
            for r,v in zip(segment,traces,strict=True):
                assert all(r[key]==v[key] for key in ['index','start','n','history_lengths'])
                b = int(r['n'])
                assert int(r['start'])==low+q
                assert (k[q:q+b,4]-1).sum() <= int(r['peer_sum'])
                assert float(r['cap']) <= (2/(1+k[q:q+b,4])).mean()+1e-12
                cap += float(r['cap'])*b
                q += b
                for kind, m in zip(TYPES, (1,1,1000), strict=True):
                    n, a, b1, c, d, empty = [int(r[kind+'_'+key]) for key in FIELDS]
                    assert n==m*b and min(a,b1,c,d)>=0 and a+b1+c+d==empty<=n
            assert q==len(k)
            for name in TYPES:
                d = {key:sum(int(r[name+'_'+key]) for r in segment) for key in FIELDS}
                totals.append(dict(split=split,kind=name,**d))
                print(split,name,d)
            print('aligned actual empty ceiling',split,cap/q)
    table(folder/'history_totals.csv',totals,check=check)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--cache',type=Path)
    g.add_argument('--write',action='store_true')
    g.add_argument('--check',action='store_true')
    p.add_argument('--folder',type=Path,default=HERE)
    a = p.parse_args()
    if a.cache:
        dest,cache = a.folder.resolve(),a.cache.resolve()
        with tempfile.TemporaryDirectory(dir=cache) as root,contextlib.chdir(root):
            run(cache,dest)
    else:
        verify(a.folder,a.check)
