"""Fit a fresh Software model with the pinned June training routine on CPU."""
from pathlib import Path
import sys,time,os,random,argparse,copy,tempfile,contextlib,csv,hashlib,resource
from types import ModuleType
import numpy as np
import torch
import pandas as pd
from torchmetrics.classification import BinaryAUROC,BinaryAveragePrecision
from native_path import context,setup,Quiet,edges,test_start,TAG,select,write,MODEL,CALLER

SEEDS=(1,2,3)
class IntegerTargets:
    """Adapt only the AUROC and AP reporting interface. BCE receives the originals."""
    def __init__(self,metric):self.metric=metric
    def reset(self):return self.metric.reset()
    def update(self,pred,label):
        assert torch.all((label==0)|(label==1))
        return self.metric.update(pred,label.long())
    def compute(self):return self.metric.compute()

class Show(Quiet):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.total=kw.get('total',0);self.desc='';self.i=0
    def set_description(self,s):self.desc=s
    def update(self,*a):
        self.i+=1
        if not self.i%200 or self.i==1 or self.i==self.total:
            print(self.desc,self.i,self.total,'peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,time.ctime(),flush=True)

def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode('utf8'));h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def run(cache,dest,seed,threads,fixture,witness=None):
    ns,src=context(cache)
    ns.update(tqdm=Show,random=random,time=time,copy=copy,argparse=argparse,
             BinaryAUROC=lambda **kw:IntegerTargets(BinaryAUROC(**kw)),
             BinaryAveragePrecision=lambda **kw:IntegerTargets(BinaryAveragePrecision(**kw)))
    select(src/MODEL,['get_random_inds','set_seed','link_pred_train','run'],ns)
    select(src/CALLER,['print_model_info','get_args','load_model'],ns)
    a=edges(cache,TAG)
    tr=np.searchsorted(a[:,0],np.quantile(a[:,0],.7),side='right')
    va=test_start(a)
    assert tr==1042866 and va==1266335
    g=setup(cache,ns,src,a)
    df=pd.DataFrame(a.astype('i8'),columns=['time','src','dst','label'])
    old=sys.argv
    try:
        sys.argv=['sthn.py','--seed',str(seed),'--num_run','1']
        opt=ns['get_args']()
    finally:sys.argv=old
    opt.use_graph_structure=True;opt.use_onehot_node_feats=False;opt.ignore_node_feats=False
    opt.use_type_feats=True;opt.use_cached_subgraph=True;opt.device=torch.device('cpu')
    opt.node_feat_dims=0;opt.edge_feat_dims=14;opt.num_edgeType=14
    opt.num_nodes=len(g['indptr'])-1;opt.num_edges=len(df)
    assert (opt.batch_size,opt.epochs,opt.neg_samples,opt.extra_neg_samples)==(600,2,1,5)
    idx=df.index.to_numpy()
    opt.train_mask=idx<(2400 if fixture else tr)
    opt.val_mask=(idx>=tr)&(idx<(tr+1200 if fixture else va))
    opt.test_mask=idx>=va
    # Supply only the named definitions used by the two local imports in load_model.
    path=ModuleType('tgb_modules.sthn')
    path.STHN_Interface=ns['STHN_Interface']
    path.link_pred_train=ns['link_pred_train']
    sys.modules[path.__name__]=path
    ns['set_seed'](seed)
    model,opt,main=ns['load_model'](opt)
    assert main is ns['link_pred_train']
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    log=[]
    raw=ns['run']
    def record(*args,**kw):
        torch.set_num_threads(threads)
        auc,ap,loss,elapsed=raw(*args,**kw)
        rec=dict(seed=seed,epoch=1+len(log)//2,mode=kw['mode'],auc=float(auc),ap=float(ap),loss=float(loss),
                 digest=digest(args[0]))
        assert np.isfinite([float(auc),float(ap),float(loss)]).all()
        log.append(rec)
        print('record',rec,'time',round(elapsed,2),flush=True)
        return auc,ap,loss,elapsed
    ns['run']=record
    name=f'refit_{seed}'
    print('start',seed,fixture,'train',int(opt.train_mask.sum()),'val',int(opt.val_mask.sum()),
          'weights',digest(model),time.ctime(),flush=True)
    best=main(model,opt,g,df,None,ns['edge_feats'])
    # Snapshot before any further stochastic call, including new model initializations.
    stream=torch.random.get_rng_state().clone()
    assert best.training and all(q.training for q in best.modules())
    print('return mode',best.training,'modules',sum(1 for _ in best.modules()),
          'state',hashlib.sha256(stream.numpy().tobytes()).hexdigest(),flush=True)
    assert len(log)==4 and [r['mode'] for r in log]==['train','valid']*2
    selected=min(log[1::2],key=lambda r:r['loss'])
    assert selected['digest']==digest(best)
    assert all(u['digest']==v['digest'] for u,v in zip(log[::2],log[1::2]))
    print('selected',seed,selected,time.ctime(),flush=True)
    if witness is not None:
        assert fixture and seed==1
        witness(cache,dest,ns,best,stream,selected,threads)
    if not fixture:
        for row in log:row['selected']=int(row['epoch']==selected['epoch'])
        write(dest/(name+'.csv'),log)
        np.savez_compressed(dest/f'dropout_start_{seed}.npz',state=stream.numpy(),
                 keys=np.asarray([k for k,q in best.named_modules()]),
                 training=np.asarray([q.training for k,q in best.named_modules()]),
                 digest=np.asarray(selected['digest']))
        arrays={k:v.detach().cpu().numpy() for k,v in best.state_dict().items()}
        assert len(arrays)==32 and all(np.isfinite(z).all() for z in arrays.values())
        f=dest/(name+'.npz')
        np.savez_compressed(f,**arrays)
        with np.load(f,allow_pickle=False) as h:
            assert all(np.array_equal(arrays[k],h[k]) for k in h.files)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True,choices=SEEDS)
    p.add_argument('--out',type=Path,default=Path.cwd())
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--fixture',action='store_true')
    a=p.parse_args()
    assert torch.__version__=='2.10.0+cpu'
    torch.set_num_threads(a.threads)
    out=a.out.resolve();cache=a.cache.resolve()
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder,contextlib.chdir(folder):
        run(cache,out,a.seed,a.threads,a.fixture)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
