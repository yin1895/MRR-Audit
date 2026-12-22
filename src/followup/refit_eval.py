"""Rescore the matched Software fits, checking the public test function on two batches."""
from pathlib import Path
import os,time,argparse,sys,tempfile,contextlib,gc
import torch,numpy as np
from native_fit import SEEDS,digest
from full_native import (context,setup,table,edges,candidates,test_start,blocks,evaluate,write,TAG)
from native_path import network,sample,reduce

def parameters(folder,seed,prefix="refit_"):
    with np.load(folder/f'{prefix}{seed}.npz',allow_pickle=False) as f:
        return {k:torch.from_numpy(f[k]) for k in f.files}

def test(ns,a,neg,lo,seq,threads,cache,out,indices=(373,1),split='test',prefix='refit_'):
    rows=[]
    for idx in indices:
        l,r=seq[idx]
        batch=a[l:r];negative=neg[l-lo:r-lo]
        x,counts,feed=sample(ns,batch,negative,l,False,split)
        for seed in SEEDS:
            torch.set_num_threads(threads)
            model=network(ns,seed)
            results=[]
            def capture(_m,_x,y):
                results.append(y[1])
            h=model.register_forward_hook(capture)
            rr=ns['test'](None,None,model,feed,split)
            h.remove()
            assert len(rr[-1])==len(results)==1
            row=reduce(ns,results[0])
            assert float(rr[0])==row['column']
            print('raw test()',idx,l,seed,row['column'],flush=True)
            rows.append(dict(index=idx,seed=seed,start=l,n=r-l,**row))
        del x,counts,feed
        gc.collect()
    write(out/(prefix+'function.csv'),rows)

@torch.inference_mode()
def main(a):
    torch.set_num_threads(a.threads)
    root=a.cache.resolve();dest=a.shards.resolve();fits=a.fits.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as f,contextlib.chdir(f):
        events=edges(root,TAG);neg=candidates(root,TAG,events)
        lo=test_start(events)
        seq,pick=blocks(events)
        ns,src=context(root);g=setup(root,ns,src,events)
        states={seed:parameters(fits,seed) for seed in SEEDS}
        ns['weight_reader']=lambda name,k:states[k]
        for k in SEEDS:
            log=table(fits/f'refit_{k}.csv')
            best=min(log[1::2],key=lambda v:float(v['loss']))
            net=network(ns,k)
            assert int(best['selected'])==1 and best['digest']==digest(net)
        if a.function:
            test(ns,events,neg,lo,seq,a.threads,root,dest)
            return
        sampler,_=ns['get_parallel_sampler'](g,50)
        order=[373,0]+pick
        order+=[i for i in range(len(seq)) if i not in order]
        for idx in order[a.stripe::a.stripes]:
            path=dest/f'eval_{idx:03d}.npz'
            if path.exists():continue
            t=time.monotonic()
            l,r=seq[idx]
            rows,vals=evaluate(ns,sampler,events[l:r],neg[l-lo:r-lo],l,a.threads,SEEDS)
            write(path.with_suffix('.csv'),rows)
            temp=path.with_suffix('.tmp.npz')
            np.savez_compressed(temp,**vals);temp.replace(path)
            print('done refit',idx,round(time.monotonic()-t,2),time.ctime(),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--shards',required=True,type=Path)
    p.add_argument('--fits',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--stripe',type=int,default=0)
    p.add_argument('--stripes',type=int,default=1)
    p.add_argument('--function',action='store_true')
    a=p.parse_args()
    assert 0<=a.stripe<a.stripes
    main(a)
