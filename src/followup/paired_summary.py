"""Match deterministic outcomes to the exact parameters used in active runs.

The primary (first) fits and returned (repeat) fits remain distinct records.
A repeated parameter hash permits reusing an evaluation on the same inputs.
"""
from pathlib import Path
import argparse
import numpy as np
from native_summary import read, table, HERE, HASHES
from refit_summary import SEEDS, checked_fits
from dropout_summary import COLUMNS, LAYOUTS, SPLITS, init, sources, schedule
from selection_summary import score

PRE = dict(val='selection_',test='refit_')


def fit_pairs(dest):
    checked_fits(dest)
    checked_fits(dest,'return_')
    params,_ = init(dest)
    rows=[]
    for k in SEEDS:
        a,b=[read(dest/f'{p}_{k}.csv') for p in ('refit','return')]
        v,w=[next(r for r in z if r['selected']=='1' and r['mode']=='valid') for z in (a,b)]
        assert params[k]==w['digest']
        with np.load(dest/f'refit_{k}.npz',allow_pickle=False) as before:
            with np.load(dest/f'return_{k}.npz',allow_pickle=False) as after:
                assert before.files==after.files
                err=[np.abs(before[t].astype('f8')-after[t]) for t in before.files]
        equal=v['digest']==w['digest']
        assert equal==all(not np.any(e) for e in err)
        rows.append(dict(seed=k,first_epoch=v['epoch'],repeat_epoch=w['epoch'],
                         first_loss=float(v['loss']),repeat_loss=float(w['loss']),
                         first_hash=v['digest'],repeat_hash=w['digest'],reuse=equal,
                         identical_curve=a==b,max_change=max(x.max() for x in err),
                         changed=sum(np.count_nonzero(x) for x in err)))
    return rows


def gather(src, dest, pairs):
    obs=[]
    z={}
    for pair in pairs:
        if pair['reuse']:
            continue
        k=pair['seed']
        for name in SPLITS:
            for kind in LAYOUTS:
                path=src/'paired'/f'{k}_{kind}_0'
                logs=[]
                for j in schedule(name,0):
                    file=path/f'{name}_{j:03d}'
                    r,=read(file.with_suffix('.csv'))
                    obs.append(r)
                    with np.load(file.with_suffix('.npz'),allow_pickle=False) as dat:
                        if kind=='aligned':
                            logs.append(dat['details'])
                        else:
                            assert dat['details'].shape==(0,len(COLUMNS))
                if logs:
                    z[name+str(k)]=np.concatenate(logs)
    if obs:
        table(dest/'paired_batches.csv',obs)
        np.savez_compressed(dest/'paired_ranks.npz',columns=COLUMNS,**z)


def replay(ref, k, name, digest, logs, arrays):
    ranks=arrays[name+str(k)].astype('i8')
    n=223469 if name=='val' else 223471
    assert ranks.shape==(n,len(COLUMNS))
    d,empty,equal,broken,dist=ranks.T
    assert ranks.min()>=0 and d.max()<=2000 and empty.max()<=1000
    assert ((equal<=empty)&(broken<=empty)&(dist<=equal)&(dist<=broken)).all()
    assert np.all(broken-dist<=empty-equal)
    rank=2/(2+d)
    assert np.all((rank<=2/(2+empty))|(broken>0))
    spans=[]
    columns=dict(released=[],slice=[],aligned=[])
    for kind in LAYOUTS:
        offset=0
        for j in schedule(name,0):
            key=name,j,kind
            x=next(logs)
            assert (x['split'],int(x['index']),x['layout'])==key
            assert int(x['seed'])==k and x['parameter_hash']==digest
            assert x['training']==x['grad']=='False' and not x['direct']
            assert x['before']==x['after'] and len(bytes.fromhex(x['digest']))==32
            assert all(x[v]==ref[key][v] for v in (*HASHES,'start','n','roots'))
            assert x['slots']==ref[key]['kept'] and x['sampler_edges']==ref[key]['edges']
            b=int(x['n'])
            width=20 if kind=='released' else 1000
            nn=1002*b//(width+2)*(width+1)-1
            h,t=map(int,(x['higher'],x['tied']))
            assert int(x['opponents'])==nn and min(h,t)>=0 and h+t<=nn
            assert abs(float(x['column'])-(1-(h/2+t/3)/nn))<5e-7
            if kind=='released':
                spans.append(b)
                columns['released'].append(float(x['column']))
            else:
                assert spans[j]==b
                columns['slice'].append(float(x['column']))
                mrr=float(x['mrr'])
                assert abs(mrr-rank[offset:offset+b].mean())<5e-7
                columns['aligned'].append(mrr)
            offset+=b
        assert offset==n
    data={}
    for weight,w in [('query',spans),('batch',np.ones(len(spans)))]:
        data[weight]={s:np.average(v,weights=w) for s,v in columns.items()}
    return data,np.count_nonzero(broken)


def run(src,dest):
    pairs=fit_pairs(dest)
    table(dest/'paired_fits.csv',pairs,check=not src)
    if src:
        gather(src,dest,pairs)
    ref=sources(dest)
    warm=[x['seed'] for x in pairs if not x['reuse']]
    logs=iter(read(dest/'paired_batches.csv') if warm else [])
    arrays={}
    if warm:
        with np.load(dest/'paired_ranks.npz',allow_pickle=False) as f:
            assert tuple(f['columns'])==COLUMNS
            arrays={x:f[x] for x in f if x!='columns'}
        assert set(arrays)=={s+str(k) for k in warm for s in SPLITS}
    result=[]
    for pair in pairs:
        k=pair['seed']
        for split in SPLITS:
            if pair['reuse']:
                z=read(dest/(PRE[split]+'summary.csv'))
                data={w:{c:score(z,k,c,w) for c in ('released','slice','aligned')}
                      for w in ('query','batch')}
                v,=[j for j in read(dest/(PRE[split]+'diagnostics.csv'))
                    if j['panel']=='all' and int(j['seed'])==k]
                broken=int(v['unequal_empty_n'])
            else:
                data,broken=replay(ref,k,split,pair['repeat_hash'],logs,arrays)
            for how,columns in data.items():
                result.append(dict(panel='all',seed=k,split=split,weight=how,
                                   reuse=pair['reuse'],unequal_empty_n=broken,**columns))
            print(k,split,'using same fits',pair['reuse'],'aligned',data['query']['aligned'])
    assert next(logs,None) is None
    table(dest/'paired_summary.csv',result,check=not src)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect',type=Path,help='dropout shard directory')
    g.add_argument('--check',action='store_true')
    p.add_argument('--folder',type=Path,default=HERE)
    a=p.parse_args()
    run(a.collect,a.folder)
