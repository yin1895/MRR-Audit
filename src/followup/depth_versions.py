"""Run the two wheel classes and an independent RR@10 provider, in separate processes."""
from pathlib import Path
import sys, argparse
import numpy as np
from depth import HERE, TASKS, VIEWS, DEPTHS
from ir_versions import RELEASES, wheel

METHODS=(*RELEASES,'ir')
def named(task,method,folder=HERE):
    return folder/('outputs_'+task+'_'+method.replace('.','')+'.npz')

def load(task,folder):
    with np.load(folder/('pool_'+task+'.npz'),allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    for model in VIEWS[:-1]:
        with np.load(folder/('depth_'+task+'_'+model+'.npz'),allow_pickle=False) as f:
            d[model]=f['raw']
            d[model+'_stats']=f['stats']
    return d

def ordinal(x):
    """Map all distinct within-query scores to 1/K,2/K,...,1."""
    out=np.empty_like(x)
    for i,z in enumerate(x):
        v,r=np.unique(z,return_inverse=True)
        out[i]=(r+1)/len(v)
        assert np.array_equal(r,np.unique(out[i],return_inverse=True)[1])
    assert (out>0).all() and out.max()==1
    return out

def bind_tm(cache,ver):
    path=wheel(cache,ver)
    sys.path.insert(0,str(path))
    import torch, torchmetrics
    from torchmetrics.retrieval import RetrievalMRR
    assert torchmetrics.__version__==ver and str(path) in str(torchmetrics.__file__)
    torch.set_num_threads(2)
    def binder(pool,target):
        ids=torch.arange(len(pool)).repeat_interleave(pool.shape[1])
        labels=torch.tensor((pool==target[:,None]).ravel(),dtype=torch.long)
        def evaluate(score):
            log=[]
            def capture(v,dim=None):
                log.append(v.detach().cpu().numpy().copy())
                return v.mean() if dim is None else v.mean(dim=dim)
            pred=torch.tensor(score.ravel().copy())
            def metric(**kw):
                m=RetrievalMRR(top_k=10,empty_target_action='neg',**kw)
                m.update(pred,labels,indexes=ids)
                return float(m.compute())
            val=metric()
            assert val==metric(aggregation=capture) and len(log)==1 and log[0].shape==(len(pool),)
            return val,log[0]
        return evaluate
    return binder

def bind_ir():
    import ir_measures as im
    from importlib.metadata import version
    assert version('ir_measures')=='0.4.3'
    def binder(pool,target):
        # The missing-document sentinel is never a candidate.
        doc=lambda i:f'{i:08}' if i>=0 else 'absent'
        qrels={str(q):{doc(i):1} for q,i in enumerate(target)}
        ev=im.evaluator([im.RR@10],qrels)
        assert ev.__class__.__name__=='MsMarcoEvaluator'
        keys=[[doc(i) for i in row] for row in pool]
        def evaluate(score):
            run={str(q):dict(zip(row,map(float,s))) for q,(row,s) in enumerate(zip(keys,score))}
            ret=np.full(len(pool),np.nan)
            for x in ev.iter_calc(run):
                i=int(x.query_id)
                assert x.measure==im.RR@10 and np.isnan(ret[i])
                ret[i]=x.value
            assert np.isfinite(ret).all()
            return ret.mean(),ret
        return evaluate
    return binder

def run(task,method,binder,folder,dest):
    raw=load(task,folder)
    result={}
    for depth in DEPTHS:
        evaluate=binder(raw['docs'][:,:depth],raw['relevant'])
        for tag in VIEWS:
            x=np.ascontiguousarray(raw[tag][:,:depth])
            views=dict(raw=x,pos=ordinal(x))
            if method!='ir' and tag in ('mini','tiny'):
                import torch
                y=torch.sigmoid(torch.from_numpy(x)).numpy()
                views['sigmoid']=y
                result[f'{depth}_{tag}_input']=y
            for mode,data in views.items():
                key=f'{depth}_{tag}_{mode}'
                avg,out=evaluate(data)
                result[key]=out
                result[key+'_mean']=np.float64(avg)
                print(method,task,key,'%.9f'%avg,flush=True)
    np.savez_compressed(named(task,method,dest),**result)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method',required=True,choices=METHODS)
    ap.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--folder',type=Path,default=HERE)
    ap.add_argument('--out',type=Path,default=Path.cwd())
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.method!='ir' and a.cache is None:ap.error('pass --cache for TorchMetrics')
    binder=bind_ir() if a.method=='ir' else bind_tm(a.cache,a.method)
    for task in a.tasks:
        run(task,a.method,binder,a.folder,a.out)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
