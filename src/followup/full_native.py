"""Full trace extension. The same one-hop C++ sampler handles equal-time runs.

The archive of summarized batches is the portable evidence. The temporary shard
directory contains no source texts. Run from the followup directory. See README.
"""
from pathlib import Path
from types import SimpleNamespace
import os,sys,tempfile,contextlib,argparse,csv,json,hashlib,time,resource,gc
import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from native_path import (context,setup,compare_workers,sample,eval_released,controlled,
    intervals,edges,candidates,test_start,Histories,loaded_refs,write,SEEDS,TAG,HERE)
from native_diag import KEYS

COLUMNS=('rank','empty_cap','unequal_empty')+KEYS

def blocks(a):
    seq=[tuple(map(int,p)) for p in intervals(test_start(a),len(a),600)]
    ids=[j for j,(l,r) in enumerate(seq) if r-l==600]
    picks=[ids[k*(len(ids)-1)//15] for k in range(16)]
    assert len(seq)==374 and len(ids)==372 and seq[-1][1]-seq[-1][0]==6
    return seq,picks

def stream(ns,batch,negative,aligned,sampler):
    """Coalesce contiguous roots of the same rounded time before C++ calls.

    The original updates a monotone upper pointer one root at a time. Several
    updates of the same node to the same time are idempotent. No time is moved
    across any other time. Unique one-hop EIDs make the per-root lexicographic
    sort and the subtraction of the edge time from the root time sufficient.
    """
    b=len(batch);m=negative.shape[1]
    nodes=np.concatenate((batch[:,1],batch[:,2],(negative.T if aligned else negative).ravel())).astype('i4')
    times=np.tile(batch[:,0],m+2).astype('f4')
    assert len(nodes)==len(times)
    w=m if aligned else 20
    keep=len(nodes)//(w+2)*(w+2)
    sampler.reset()
    split=np.r_[0,1+np.flatnonzero(np.diff(times)),len(times)]
    rr=[];ee=[];tt=[];vv=[]
    for l,r in zip(split,split[1:]):
        sampler.sample(nodes[l:r].tolist(),times[l:r].tolist())
        ret=sampler.get_ret()[0]
        e=ret.eid()
        if len(e):
            row=ret.row()+int(l)
            dst=ret.col()
            t=ret.ts()[dst]
            v=ret.nodes()[dst]
            assert (t<times[row]).all()
            rr.append(row);ee.append(e);tt.append(t);vv.append(v)
    row,eid,ets,dst=map(np.concatenate,(rr,ee,tt,vv))
    size=np.bincount(row,minlength=len(nodes)).astype('i4')
    assert size.max(initial=0)<=50
    # Same row means same root, time and node, so remaining keys are (ts,dst,eid).
    order=np.lexsort((-eid,-dst,-ets,row))
    order=order[row[order]<keep]
    row=row[order];eid=eid[order];dt=times[row]-ets[order]
    assert np.all(dt>0) and (np.diff(row)>=0).all()
    assert not ((np.diff(row)==0)&(np.diff(eid)==0)).any()
    # Keep the script's Tensor-to-sklearn boundary (NumPy input can round differently).
    dt=torch.from_numpy(dt).float()
    scaler=MinMaxScaler()
    scaler.fit(dt.reshape(-1,1))
    scaled=scaler.transform(dt.reshape(-1,1)).ravel().astype(np.float32)*1000
    start=np.cumsum(size,dtype=np.int64)-size
    idx=row.astype('i8')*50+np.arange(len(row))-start[row]
    feats=ns['edge_feats'][eid]
    return [feats,torch.from_numpy(scaled),keep,torch.from_numpy(idx)],size,len(split)-1

def hashes(inputs,size):
    arrays=[inputs[0].numpy(),inputs[1].numpy(),np.asarray([inputs[2]],dtype='i8'),
            inputs[3].numpy(),size]
    return [hashlib.sha256(v.tobytes()).hexdigest() for v in arrays]

def table(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))

def verify_input(ns,sampler,batch,negative,start,mode,folder,idx,split='test'):
    t=time.monotonic()
    x,s,nrun=stream(ns,batch,negative,mode,sampler)
    h=hashes(x,s)
    y,q,_=sample(ns,batch,negative,start,mode,split)
    assert h==hashes(y,q)
    assert np.array_equal(s,q) and all(torch.equal(a,b) if torch.is_tensor(a) else a==b for a,b in zip(x,y))
    z=dict(index=idx,start=start,n=len(batch),layout='aligned' if mode else 'released',
           runs=nrun,roots=len(s),edges=int(s.sum()),kept=x[2],tested=1,
           **dict(zip(('features','time','count','position','history_lengths'),h)))
    print('validated',idx,mode,len(s),sum(s.astype('i8')),round(time.monotonic()-t,1),flush=True)
    return z

def evaluate(ns,sampler,batch,negative,start,threads,seeds=SEEDS):
    rows=[];info={}
    for mode in [False,True]:
        t=time.monotonic()
        x,s,nrun=stream(ns,batch,negative,mode,sampler)
        ids=hashes(x,s)
        print('stream',start,mode,nrun,int(s.sum()),round(time.monotonic()-t,1),flush=True)
        for seed in seeds:
            row,z=eval_released(ns,x,s,start,seed,mode,len(batch),threads,0)
            row.update(**dict(zip(('features','time','count','position','history_lengths'),ids)))
            rows.append(row)
            if z is not None:
                assert z.shape==(len(batch),len(COLUMNS))
                info['seed'+str(seed)]=z
            print(seed,row['mode'],row['column'],row['mrr'],round(time.monotonic()-t,1),
                  'peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
        del x,s
        gc.collect()
    return rows,info

def validation(ns,sampler,a,neg,lo,seq,picks,idx,out):
    start,stop=seq[idx]
    batch=a[start:stop];negative=neg[start-lo:stop-lo]
    rows=[verify_input(ns,sampler,batch,negative,start,m,out,idx) for m in [False,True]]
    write(out/f'checked_{idx:03d}.csv',rows)

def strict_subset(ns,strict,a,neg,lo,seq,idx,out,threads):
    l,r=seq[idx];batch=a[l:r];ng=neg[l-lo:r-lo]
    rows=[];val={}
    for seed in SEEDS:
        row,z=controlled(ns,strict,batch,ng,l,seed,threads)
        rows.append(row);val['seed'+str(seed)]=z
    write(out/f'strict_{idx:03d}.csv',rows)
    np.savez_compressed(out/f'strict_{idx:03d}.npz',**val)

@torch.inference_mode()
def run(cache,out,stage,stripe,stripes,which,threads):
    torch.set_num_threads(threads)
    a=edges(cache,TAG)
    neg=candidates(cache,TAG,a)
    lo=test_start(a)
    seq,picks=blocks(a)
    ns,base=context(cache)
    g=setup(cache,ns,base,a)
    if stage=='check':compare_workers(ns,g,a)
    sampler,_=ns['get_parallel_sampler'](g,50)
    strict=None
    if stage=='strict':
        end=np.searchsorted(a[:,0],np.quantile(a[:,0],.70),side='right')
        strict=Histories(a,end,torch.device('cpu'),0)
    order=[len(seq)-1,0]+picks
    if stage=='score':order+=[i for i in range(len(seq)) if i not in order]
    if which:order=which
    target=order[stripe::stripes]
    print(stage,'indices',len(target),'first',target[:6],flush=True)
    for idx in target:
        start,stop=seq[idx]
        t=time.monotonic()
        if stage=='check':
            if (out/f'checked_{idx:03d}.csv').exists():continue
            validation(ns,sampler,a,neg,lo,seq,picks,idx,out)
        elif stage=='strict':
            if (out/f'strict_{idx:03d}.npz').exists():continue
            strict_subset(ns,strict,a,neg,lo,seq,idx,out,threads)
        else:
            path=out/f'eval_{idx:03d}.npz'
            if path.exists():continue
            rows,vals=evaluate(ns,sampler,a[start:stop],neg[start-lo:stop-lo],start,threads)
            write(path.with_suffix('.csv'),rows)
            temp=path.with_suffix('.tmp.npz')
            np.savez_compressed(temp,**vals);temp.replace(path)
        print('done',stage,idx,round(time.monotonic()-t,2),time.ctime(),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--shards',type=Path,required=True)
    ap.add_argument('--stage',choices=['check','strict','score'],required=True)
    ap.add_argument('--stripe',type=int,default=0)
    ap.add_argument('--stripes',type=int,default=1)
    ap.add_argument('--which',type=int,nargs='+')
    ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args()
    if not __debug__:raise RuntimeError('enable assertions')
    assert 0<=args.stripe<args.stripes
    cache=args.cache.resolve();out=args.shards.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as td,contextlib.chdir(td):
        run(cache,out,args.stage,args.stripe,args.stripes,args.which,args.threads)

if __name__=='__main__':main()
