"""Check CPU generator continuity, ranks, input identity and extra forward draws.

The portable record includes state digests and the original post-training states.
The per-row array stores twice the comparison sum followed by empty-history
and input-identical pair counts and the two corresponding broken counts.
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from native_summary import read, table, HERE, HASHES
from refit_summary import SEEDS, checked_fits

DRAWS = (20261222,20261223,20261224,20261225)
SPLITS = ('val','test')
LAYOUTS = ('released','aligned')
COLUMNS = ('d2','empty','equal','empty_broken','equal_broken')


def cases():
    return [(s,0) for s in SEEDS]+[(1,d) for d in DRAWS]


def schedule(split, draw):
    n = 373 if split=='val' else 374
    return [0]+[1+j*(n-3)//15 for j in range(16)]+[n-1] if draw else range(n)


def field(seed,draw,split):
    return f's{seed}_{draw}_{split}'


def gather(src,dest):
    arrays={}
    rows=[]
    for seed,draw in cases():
        for layout in LAYOUTS:
            path=src/f'{seed}_{layout}_{draw}'
            for split in SPLITS:
                parts=[]
                for i in schedule(split,draw):
                    base=path/f'{split}_{i:03d}'
                    r,=read(base.with_suffix('.csv'))
                    with np.load(base.with_suffix('.npz'),allow_pickle=False) as f:
                        assert hashlib.sha256(f['state'].tobytes()).hexdigest()==r['after']
                        details=f['details']
                    assert (r['split'], int(r['index']), int(r['seed']), int(r['draw']),
                            r['layout']) == (split,i,seed,draw,layout)
                    if layout=='aligned':
                        parts.append(details)
                    else:
                        assert details.shape==(0,len(COLUMNS))
                    rows.append(r)
                if parts:
                    arrays[field(seed,draw,split)]=np.concatenate(parts)
    table(dest/'dropout_batches.csv',rows)
    np.savez_compressed(dest/'dropout_ranks.npz',columns=np.asarray(COLUMNS),**arrays)


def sources(dest):
    a={}
    for name,prefix in zip(SPLITS,('selection_','native_'),strict=True):
        for r in read(dest/(prefix+'state.csv')):
            k=name,int(r['index']),r['layout']
            assert k not in a
            a[k]=r
    assert len(a)==(373+374)*2
    return a


def init(dest):
    params={}
    rng={}
    for seed in SEEDS:
        with np.load(dest/f'dropout_start_{seed}.npz',allow_pickle=False) as f:
            assert f['state'].ndim==1 and f['state'].dtype==np.uint8
            assert len(f['keys'])==len(f['training'])>1 and f['keys'][0]==''
            assert f['training'].dtype==np.bool_ and f['training'].all()
            rng[seed]=hashlib.sha256(f['state'].tobytes()).hexdigest()
            params[seed]=str(f['digest'])
            assert next(r for r in read(dest/f'return_{seed}.csv')
                        if r['selected']=='1')['digest']==params[seed]
    assert len(set(rng.values()))==len(SEEDS)
    return params,rng


def verify(dest):
    checked_fits(dest,'return_')
    params,rng=init(dest)
    records=iter(read(dest/'dropout_batches.csv'))
    archive=sources(dest)
    summaries=[]
    direct=[]
    consumed={'columns'}
    starts={}
    with np.load(dest/'dropout_ranks.npz',allow_pickle=False) as logs:
        assert tuple(logs['columns'])==COLUMNS
        for seed,draw in cases():
            baseline={}
            for layout in LAYOUTS:
                previous=rng[seed] if not draw else None
                for split in SPLITS:
                    data=[]
                    key=field(seed,draw,split)
                    q=0
                    for idx in schedule(split,draw):
                        r=next(records)
                        match=(int(r['seed']),int(r['draw']),r['layout'],r['split'],int(r['index']))
                        assert match==(seed,draw,layout,split,idx)
                        assert r['training']=='True' and r['grad']=='False'
                        assert r['parameter_hash']==params[seed]
                        assert all(len(bytes.fromhex(r[k]))==32 for k in ('before','after','digest'))
                        if previous is not None:
                            assert r['before']==previous
                        else:
                            assert r['before']==starts.setdefault(draw,r['before'])
                        assert r['before']!=r['after']
                        previous=r['after']
                        ref=archive[split,idx,layout]
                        for k in (*HASHES,'start','n','roots'):
                            assert r[k]==ref[k]
                        assert r['slots']==ref['kept'] and r['sampler_edges']==ref['edges']
                        b=int(r['n'])
                        assert int(r['roots'])==1002*b
                        width=20 if layout=='released' else 1000
                        n=(1002*b)//(width+2)*(width+1)-1
                        high,tie=map(int,(r['higher'],r['tied']))
                        assert int(r['opponents'])==n and high+tie<=n and min(high,tie)>=0
                        assert abs(float(r['column'])-(1-(high/2+tie/3)/n))<=5e-7
                        chosen=(seed==1 and idx in (0,1,372 if split=='val' else 373)) or (
                               split=='test' and idx==373)
                        checked=not draw and layout=='released' and chosen
                        assert bool(r['direct'])==checked
                        if checked:
                            assert r['after']==r['direct_state']
                            direct.append(dict(seed=seed,split=split,index=idx,
                                direct_threads=int(r['direct_threads']),
                                delta=float(r['column'])-float(r['direct']),
                                same_logits=r['digest']==r['direct_digest']))
                        assert bool(r['mrr'])==(layout=='aligned')
                        data.append(r)
                        q+=b
                    if layout=='released':
                        baseline[split]=data
                        continue
                    z=logs[key].astype('i8')
                    consumed.add(key)
                    assert z.shape==(q,len(COLUMNS))
                    d,empty,equal,broken,dist=z.T
                    assert (z>=0).all() and (d<=2000).all() and (empty<=1000).all()
                    assert ((equal<=empty)&(broken<=empty)&(dist<=equal)&(dist<=broken)).all()
                    assert np.all(broken-dist<=empty-equal)
                    rank=2/(2+d)
                    assert np.all((rank<=2/(2+empty))|(broken>0))
                    n=np.array([int(t['n']) for t in data])
                    v=np.add.reduceat(rank,np.r_[0,n.cumsum()[:-1]])/n
                    assert max(abs(v-np.array([float(r['mrr']) for r in data])))<5e-7
                    for how,w in [('query',n),('batch',np.ones_like(n))]:
                        item=dict(panel='draw' if draw else 'all',seed=seed,draw=draw,
                                  split=split,weight=how,batches=len(n),queries=q)
                        for name,src,col in [('released',baseline[split],'column'),
                                             ('slice',data,'column'),('aligned',data,'mrr')]:
                            item[name]=np.average([float(y[col]) for y in src],weights=w)
                        for j,t in enumerate(COLUMNS[1:],1):
                            item[t]=int(z[:,j].sum())
                            item[t+'_n']=int((z[:,j]>0).sum())
                        item['above_empty']=np.count_nonzero(rank>2/(2+empty))
                        summaries.append(item)
        assert consumed==set(logs.files)
    assert next(records,None) is None
    assert len(direct)==8 and len(set(starts.values()))==len(DRAWS)
    return summaries,direct

def summarize(values):
    rows=[]
    for draw_sample in [False,True]:
        for split in SPLITS:
            for weight in ('batch','query'):
                group=[r for r in values if bool(r['draw'])==draw_sample and
                       r['split']==split and r['weight']==weight]
                assert len(group)==(4 if draw_sample else 3)
                for k in ('released','slice','aligned'):
                    z=np.array([float(r[k]) for r in group])
                    rows.append(dict(vary='forward_seed' if draw_sample else 'fit',
                                     split=split,weight=weight,method=k,runs=len(z),
                                     queries=group[0]['queries'],mean=z.mean(),
                                     minimum=z.min(),maximum=z.max(),sd=z.std(ddof=1)))
    return rows


def run(src,dest):
    if src:
        gather(src,dest)
    raw,checks=verify(dest)
    means=summarize(raw)
    for tag,rows in [('summary',raw),('checks',checks),('dispersion',means)]:
        table(dest/('dropout_'+tag+'.csv'),rows,check=not src)
    for r in means:
        if (r['weight']=='batch') == (r['method']=='released'):
            print(r['vary'],r['split'],r['method'],round(r['mean'],7),round(r['sd'],7))
    print('direct',len(checks),'same logits',sum(r['same_logits'] for r in checks),
          'max discrepancy',max(abs(r['delta']) for r in checks))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect',type=Path)
    g.add_argument('--check',action='store_true')
    p.add_argument('--folder',type=Path,default=HERE)
    a=p.parse_args()
    run(a.collect,a.folder)
