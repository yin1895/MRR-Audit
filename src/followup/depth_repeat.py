"""Distinguish reranking drift from a change in tie order at the same depth.

The first study's outputs are in the parent folder. A second invocation of
its own external_report.py on its original scores uses the new CPU runtime.
We check both against the depth-ten prefix of the larger reranking job.
Only cached arrays and NumPy are needed to verify this table.
"""
from pathlib import Path
from shutil import copyfile
import argparse
import numpy as np
from depth_report import HERE, TASKS, bounds, resample, SCALE, table, units, load

VERSIONS=(173,174)
def saved(p,task):
    with np.load(p,allow_pickle=False) as f:
        z=f[task+'_rr']
        assert z.shape[1:]==(2,2)
        assert np.max(abs(z.mean(axis=0,dtype='f8')-f[task+'_means']))<3e-7
        return units(z)

def audit(folder,task):
    view=load(task,folder)
    rel,docs=view['relevant'],view['docs'][:,:10]
    with np.load(folder.parent/f'ext_{task}.npz',allow_pickle=False) as f:
        assert np.array_equal(f['docs'],docs)
        assert np.array_equal(f['relevant'],rel)
        q=f['scores']
    reports=[]
    for v in VERSIONS:
        old=saved(folder.parent/f'ext_tm{v}.npz',task)
        again=saved(folder/f'shallow_{v}.npz',task)
        with np.load(folder/f'outputs_{task}_{v}.npz',allow_pickle=False) as f:
            prefix=np.column_stack([units(f[f'10_{key}_raw']) for key in ('mini','bm25')])
        reports.append((old,again,prefix))
    for i in range(2):
        old,new=reports[0][i],reports[1][i]
        assert np.array_equal(old[:,:,0],old[:,:,1])
        assert np.array_equal(new[:,:,1],old[:,:,1])
    draws=[]
    changes={}
    for index,(old,again,prefix) in enumerate(reports):
        d={}
        for j,model in enumerate(('mini','bm25')):
            a=bounds(q[:,:,j],docs,rel)
            b=bounds(view[model][:,:10],docs,rel)
            different=old[:,j,0]!=again[:,j,0]
            nz=a['positive'] if index else np.ones(len(rel),bool)
            for raw in (old[:,j,0],again[:,j,0]):
                assert np.all((a['lo']*nz<=raw)&(raw<=a['hi']*nz))
            assert not np.any(different & ((a['eq']<2)|~a['valid']))
            d[model+'_changed']=int(different.sum())
            d[model+'_prefix_diffs']=int(np.count_nonzero(again[:,j,0]!=prefix[:,j]))
            d[model+'_possible_rank_diffs']=int(np.count_nonzero(
               (a['lo']!=b['lo'])|(a['hi']!=b['hi'])|(a['positive']!=b['positive'])))
        changes[index]=d
        draws.append(np.column_stack([u[:,0]-u[:,1] for u in
                                  (old[:,:,0],again[:,:,0],prefix)]))
    pairs=np.stack(draws,axis=-1)
    seed=20261222+TASKS.index(task)
    b=resample(pairs,seed)/(len(rel)*SCALE)
    means=pairs.mean(axis=0)/SCALE
    left,right=np.quantile(b,[.025,.975],axis=0,method='linear')
    for i,v in enumerate(VERSIONS):
        out=dict(task=task,version=v,queries=len(rel),bootstrap_seed=seed,**changes[i])
        for j,name in enumerate(('archived','replay','prefix')):
            out.update({name:means[j,i],name+'_lo':left[j,i],name+'_hi':right[j,i]})
        print(task,v,'changes',list(changes[i].values()),'gaps',means[:,i].round(8),
              'lower endpoints',left[:,i].round(8))
        yield out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--collect',type=Path)
    g.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.collect:
        for v in VERSIONS:
            copyfile(a.collect/f'ext_tm{v}.npz',a.folder/f'shallow_{v}.npz')
    result=[r for task in ('fiqa','scifact','arguana') for r in audit(a.folder,task)]
    table(a.folder/'depth_repeat.csv',result,a.check)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
