"""Execute full-length MRR on the exact same saved Citation2 logits in two processes."""
from pathlib import Path
import argparse,sys,json,time,gc
import numpy as np
from citation_inputs import SEEDS,STEPS,filehash
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from ir_versions import wheel,RELEASES
TAGS=['cosine']+[f's{seed}_{step}' for seed in SEEDS for step in STEPS]

def name(out,tag,v):return out/('citation_'+tag+'_'+v.replace('.','')+'.npz')
def load(cache,tag):
    d=cache/'ogb'
    meta=json.loads((d/(tag+'.json')).read_text(encoding='utf8'))
    path=d/(tag+'.npy')
    assert meta['tag']==tag and filehash(path)==meta['sha256']
    x=np.load(path,allow_pickle=False)
    assert x.dtype==np.float32 and x.shape==(meta['query_count'],1001)
    assert np.isfinite(x).all() and x.size==meta['pairs']
    return meta,x

def ordinal(x):
    out=np.empty_like(x)
    for j in range(0,len(x),1024):
        a=x[j:j+1024]
        order=np.argsort(a,axis=1,kind='stable')
        cache=np.take_along_axis(a,order,axis=1)
        idx=np.ones(cache.shape,dtype='i4')
        idx[:,1:]=(cache[:,1:]>cache[:,:-1])
        np.cumsum(idx,axis=1,out=idx)
        p=(idx/idx[:,[-1]]).astype('f4')
        assert (p>0).all() and ((p[:,1:]>p[:,:-1])==(cache[:,1:]>cache[:,:-1])).all()
        np.put_along_axis(out[j:j+1024],order,p,axis=1)
    return out

def tie_data(x):
    p=x[:,:1]
    return np.column_stack(((x[:,1:]>p).sum(1),(x[:,1:]==p).sum(1))).astype('u2')
def all_compares(x,y):
    out=[]
    for j in range(0,len(x),512):
        a=x[j:j+512];b=y[j:j+512]
        order=np.argsort(a,axis=1,kind='stable')
        def sign(z):
            v=np.take_along_axis(z,order,axis=1)
            return np.sign(v[:,1:]-v[:,:-1])
        p=sign(a);q=sign(b)
        out.append(np.stack(((p!=q).any(1),(q<0).any(1),
                        (np.sign(a[:,1:]-a[:,:1])!=np.sign(b[:,1:]-b[:,:1])).any(1)),axis=1))
    return np.concatenate(out)

def ogb(cache,x):
    import torch,os,pandas as pd,hashlib
    from bridge import select
    base=cache/'rankv'/'ogb-1.3.6'
    validated=[]
    for line in (HERE.parent/'packages.sha256').read_text().splitlines():
        h,f=line.split()
        if f.startswith('ogb-1.3.6/'):
            assert filehash(cache/'rankv'/f)==h
            validated.append(f.split('/')[-1])
    assert 'evaluate.py' in validated and 'master.csv' in validated
    src=base/'evaluate.py'
    ns=dict(__file__=str(src),pd=pd,os=os,np=np,torch=torch)
    select(src,['Evaluator'],ns)
    ev=ns['Evaluator']('ogbl-citation2')
    u=torch.from_numpy(x)
    ret=ev.eval(dict(y_pred_pos=u[:,0],y_pred_neg=u[:,1:]))
    return ret['mrr_list'].numpy().copy()

def test(x,meta,cache,v,dest):
    import torch
    from torchmetrics.retrieval import RetrievalMRR
    tag=meta['tag'];n=len(x)
    labels=torch.zeros(x.shape,dtype=torch.long);labels[:,0]=1
    labels=labels.flatten()
    ids=torch.arange(n).repeat_interleave(x.shape[1])
    outcome=dict(score_digest=np.array(meta['sha256']),tag=np.array(tag),
                 test_n=np.int64(n),source=np.float64(-1 if meta['source_call'] is None else meta['source_call']))
    def run(view,a):
        tic=time.monotonic()
        scores=torch.from_numpy(a.flatten())
        total=float(RetrievalMRR()(scores,labels,ids))
        assert total>=0
        log=[]
        def observe(values,dim=None):
            log.append(values.detach().numpy().copy())
            return values.mean() if dim is None else values.mean(dim=dim)
        m=RetrievalMRR(aggregation=observe)
        m.update(scores,labels,indexes=ids)
        check=float(m.compute())
        assert total==check and len(log)==1 and len(log[0])==n
        assert abs(total-log[0].astype('f8').mean())<3e-7
        outcome[view]=log[0];outcome[view+'_mean']=np.float64(total)
        print(tag,v,view,'%.8f'%total,'elapsed',round(time.monotonic()-tic,2),flush=True)
    run('raw',x)
    if v=='1.7.3':
        if meta['source_call'] is not None:assert outcome['raw_mean']==meta['source_call']
        outcome['official']=ogb(cache,x)
        outcome['target']=x[:,0].copy()
        outcome['ties']=tie_data(x)
        print(tag,'OGB',outcome['official'].astype('f8').mean(),flush=True)
    if tag!='cosine':
        y=torch.sigmoid(torch.from_numpy(x)).numpy()
        run('sigmoid',y)
        if v=='1.7.3':
            outcome['sig_target']=y[:,0].copy()
            outcome['sig_ties']=tie_data(y)
            outcome['sig_changes']=all_compares(x,y)
        del y
    run('ordinal',ordinal(x))
    assert np.isfinite(outcome['raw']).all()
    np.savez_compressed(name(dest,tag,v),**outcome)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--version',choices=RELEASES,required=True)
    ap.add_argument('--tags',nargs='+',choices=TAGS,default=TAGS)
    ap.add_argument('--out',type=Path,default=Path.cwd())
    ap.add_argument('--fixture',action='store_true')
    a=ap.parse_args()
    path=wheel(a.cache,a.version)
    sys.path.insert(0,str(path))
    import torch,torchmetrics
    assert str(path) in str(torchmetrics.__file__) and torchmetrics.__version__==a.version
    assert torch.__version__=='2.4.0+cpu'
    torch.set_num_threads(4)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.fixture:
        x=np.random.default_rng(8).normal(size=(25,1001)).astype('f4')
        x[0,:]=0.;x[1,:]=-.5;x[2,1]=x[2,0];x[3,0]=15.
        test(x,dict(tag='fixture',sha256='demo',source_call=None),a.cache,a.version,a.out)
        return
    for tag in a.tags:
        meta,x=load(a.cache,tag)
        test(x,meta,a.cache,a.version,a.out)
        del x;gc.collect()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    main()
