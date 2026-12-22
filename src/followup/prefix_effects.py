"""Aggregate the paired source-cutoff diagnostic without Torch or graph data."""
from pathlib import Path
import argparse
import numpy as np
from native_summary import read, table, HERE

SEEDS=(1,2,3)
BATCH=32
ARMS=('full','source','through')
OBS=('higher','tied','changed_logits','crossed','crossed_1e5','target','largest','stable_changed')
META=('query','source_full','source_cut','dest_changed','scale_changed','unscaled',
      'scale_outside','checked','source_added','dest_added','n_edges')


def collect(path,dest,fixture):
    meta,obs,hashes=[],[],[]
    for i in range(0,32 if fixture else 4908,BATCH):
        with np.load(path/f'block_{i:04d}.npz',allow_pickle=False) as f:
            if i:
                assert np.array_equal(fits,f['fits'])
            fits=f['fits']
            meta.append(f['meta'])
            obs.append(f['obs'])
            hashes.append(str(f['digest']))
    np.savez_compressed(dest/'prefix_effects.npz',meta=np.concatenate(meta),
             obs=np.concatenate(obs),fits=fits,hashes=np.asarray(hashes),
             arms=ARMS,meta_keys=META,obs_keys=OBS)


def audit(dest,fits,check,fixture=False):
    with np.load(fits/'prefix_lengths.npz',allow_pickle=False) as z:
        lengths=z['test']
    target=np.flatnonzero(lengths[:,0]!=lengths[:,1])
    selected=target[np.linspace(0,len(target)-1,7,dtype=int)]
    if fixture:
        target=target[:32]
    n=len(target)
    with np.load(dest/'prefix_effects.npz',allow_pickle=False) as f:
        assert tuple(f['arms'])==ARMS and tuple(f['meta_keys'])==META and tuple(f['obs_keys'])==OBS
        for k,h in zip(SEEDS,f['fits'],strict=True):
            best,=[x for x in read(fits/f'refit_{k}.csv') if x['selected']=='1' and x['mode']=='valid']
            assert h==best['digest']
        assert len(f['hashes'])==(n+BATCH-1)//BATCH
        assert all(len(bytes.fromhex(h))==32 for h in f['hashes'])
        meta=f['meta']; obs=f['obs']
    assert meta.shape==(n,len(META)) and obs.shape==(n,3,3,len(OBS))
    assert np.isfinite(obs).all()
    a=dict(zip(META,meta.T,strict=True))
    assert np.array_equal(a['query'],target)
    assert np.array_equal(meta[:,1:3],lengths[target,:2])
    assert np.array_equal(a['checked'],np.isin(target,selected).astype(int))
    assert (a['source_added']==a['source_cut']-a['source_full']).all()
    assert a['source_added'].min()>0 and a['dest_added'].min()>=0
    assert np.array_equal(a['dest_added']>0,a['dest_changed']>0)
    assert np.array_equal(a['unscaled'],a['n_edges']==0)
    assert set(np.unique(a['scale_changed']))<={0,1}
    assert np.all(a['n_edges']>=a['source_full'])
    assert (obs[:,:,:,:5]==np.rint(obs[:,:,:,:5])).all()
    assert np.all((obs[:,:,:,:5]>=0)&(obs[:,:,:,:5]<=1001))
    assert (obs[:,:,:,0]+obs[:,:,:,1]<=1000).all()
    assert (obs[:,:,:,3]>=obs[:,:,:,4]).all() and (obs[:,:,:,7]<=obs[:,:,:,2]).all()
    assert not obs[:,:,0,[2,3,4,6,7]].any()
    fixed=(a['scale_changed']==0)&(a['dest_changed']==0)
    assert np.array_equal(obs[fixed,:,1],obs[fixed,:,2])
    # Descriptive subset. Isolate changes with neither a destination change
    # nor an extrapolation beyond the unmodified transform's input range.
    unchanged = fixed & (a['scale_outside'] == 0) & (a['unscaled'] == 0)
    assert np.any(unchanged)
    print('queries',n,'direct',a['checked'].sum(),'destinations also change',int((a['dest_changed']>0).sum()),
          'scale changes',a['scale_changed'].sum(),'outside',(a['scale_outside']>0).sum(),
          'empty',a['unscaled'].sum())
    rows=[]
    for j,k in enumerate(SEEDS):
        old=obs[:,j,0]
        d0=2*old[:,0]+old[:,1]
        r0=2/(2+d0)
        for i,label in enumerate(ARMS[1:],1):
            data=obs[:,j,i]
            d1=2*data[:,0]+data[:,1]
            r1=2/(2+d1)
            strict=(data[:,1]==0)&(old[:,1]==0)
            row=dict(seed=k,arm=label,n=n,logits=(data[:,2]>0).sum(),ranks=(d0!=d1).sum(),
                     improve=(r1>r0).sum(),worse=(r1<r0).sum(),
                     crossed=(data[:,3]>0).sum(),crossed_1e5=(data[:,4]>0).sum(),
                     untied=strict.sum(),untied_change=((d0!=d1)&strict).sum(),
                     stable_n=unchanged.sum(), stable_ranks=(unchanged & (d0!=d1)).sum(),
                     stable_crossed_1e5=(unchanged & (data[:,4]>0)).sum(),
                     stable_untied=(unchanged & strict & (d0!=d1)).sum(),
                     stable_delta=(r1-r0)[unchanged].mean(),
                     before=r0.mean(),after=r1.mean(),delta=(r1-r0).mean(),
                     largest_abs=np.max(np.abs(r1-r0)),max_logit=data[:,6].max())
            assert row['ranks']==row['improve']+row['worse']<=row['logits']
            assert row['crossed_1e5']<=row['crossed']<=row['logits']
            assert row['untied_change']<=row['crossed']
            rows.append(row)
            print(k,label,row['ranks'],'changed',row['crossed_1e5'],'strict',round(row['delta'],7))
    table(dest/'prefix_effects.csv',rows,check=check)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect',type=Path)
    g.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--fits',type=Path,default=HERE)
    p.add_argument('--fixture',action='store_true')
    a=p.parse_args()
    if a.fixture:
        assert a.out.resolve()!=HERE
    if a.collect:
        a.out.mkdir(exist_ok=True,parents=True)
        collect(a.collect,a.out,a.fixture)
    audit(a.out,a.fits,a.check,a.fixture)
