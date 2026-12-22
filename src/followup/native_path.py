"""Run the linked June 2024 Software example with the six-file input cache.

Real sampler, public graph builder, list packing, feature construction, model, weights
from controlled fits, and evaluation operations. CPU-only. The raw branch preserves
the width. The paired alternative changes only negative ordering, width and reduction.
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Optional,Union
import sys,os,time,itertools,hashlib,gc,tempfile,subprocess,sysconfig,argparse,csv,contextlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn,Tensor
from sklearn.preprocessing import MinMaxScaler
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from linked import SNAPSHOTS,read,CALLER,EVAL,MODEL
from sources import check
from bridge import select,quoted
from trace import edges,candidates,test as test_start
from weights_io import available
from batching import intervals
from repair import reciprocal
from sthn_control import Histories,evalbatch
from copy import deepcopy
from native_diag import diagnostics

TAG='software'
SEEDS=(123,124,125)

def compile_extension(cache,source):
    import pybind11,importlib.util
    path=Path.cwd()/('sampler_core'+sysconfig.get_config_var('EXT_SUFFIX'))
    cmd=['g++','-O3','-fopenmp','-shared','-std=c++17','-fPIC','-I'+pybind11.get_include(),
         '-I'+sysconfig.get_path('include'),str(source),'-o',str(path)]
    subprocess.run(cmd,check=True)
    spec=importlib.util.spec_from_file_location('sampler_core',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ParallelSampler

class Quiet:
    def __init__(self,it=None,**kw):self.it=it
    def __iter__(self):return iter(self.it)
    def set_description(self,*a):pass
    def update(self,*a):pass
    def close(self,*a):pass

class NoSharedGraphFile:
    """Redirect the public function's hardcoded /tmp output to memory."""
    def __getattr__(self,key):return getattr(np,key)
    def savez(self,name,**kw):
        assert name=='/tmp/ext_full.npz'
        self.graph=kw
    def load(self,name):
        assert name=='/tmp/ext_full.npz'
        return self.graph

def context(cache):
    rev=SNAPSHOTS[1]
    base=read(cache/'linked',rev)
    early=read(cache/'linked',SNAPSHOTS[0])
    assert all((early/f).read_bytes()==(base/f).read_bytes() for f in (CALLER,EVAL,MODEL,'sampler_core.cpp'))
    public=check(cache)
    cls=compile_extension(cache,base/'sampler_core.cpp')
    ns=dict(torch=torch,nn=nn,np=np,os=os,F=F,tqdm=Quiet,Tensor=Tensor,Union=Union,Optional=Optional,
            pd=pd,MinMaxScaler=MinMaxScaler,DATA_EVAL_METRIC_DICT={'thgl-software':'mrr'},metric='mrr')
    choices=['get_emb','PositionalEncoding1D','Summer','TimeEncode','FeedForward','TransformerBlock',
             '_MultiheadAttention','_ScaledDotProductAttention','FeatEncode','Patch_Encoding',
             'EdgePredictor_per_node','STHN_Interface','get_parallel_sampler','NegLinkSampler',
             'fetch_subgraph','get_mini_batch','pre_compute_subgraphs','get_inputs_for_ind',
             'get_all_inds','construct_mini_batch_giant_graph']
    select(base/MODEL,choices,ns)
    select(base/EVAL,['Evaluator'],ns)
    select(base/CALLER,['test'],ns)
    select(public/'tgb/linkproppred/thg_negative_sampler.py',['THGNegativeEdgeSampler'],ns)
    ns['evaluator']=ns['Evaluator']('thgl-software')
    ns['reduce']=compile(quoted(base/CALLER,314,319),str(base/CALLER),'exec')
    def factory(*args):
        assert args[4]==32 and args[5:]==(1,1,[50],True,False,1,0)
        return cls(*args[:4],ns['workers'],*args[5:])
    ns['ParallelSampler']=factory
    ns['workers']=1
    return ns,base

def network(ns,k):
    cfg=dict(per_graph_size=50,time_channels=100,input_channels=14,hidden_channels=100,
             out_channels=100,num_layers=1,dropout=.1,channel_expansion_factor=2,
             window_size=5,use_single_layer=False)
    model=ns['STHN_Interface'](cfg,dict(dim_in_time=100,dim_in_node=0,predict_class=1))
    reader=ns.get('weight_reader',available)
    model.load_state_dict(reader(TAG,k),strict=True)
    return model.cpu().eval()

def setup(cache,ns,base,a):
    packed=cache/'software-june-graph.npz'
    if not packed.exists():
        d=dict(np=NoSharedGraphFile(),pd=pd,tqdm=Quiet,itertools=itertools)
        select(base/CALLER,['load_graph'],d)
        t,u,v,y=a.astype('i8').T
        g,_=d['load_graph'](SimpleNamespace(t=t,src=u,dst=v,edge_type=y))
        np.savez(packed,**g)
    with np.load(packed,allow_pickle=False) as f:g={k:f[k] for k in f.files}
    i=g['eid']
    assert np.array_equal(np.sort(i),np.arange(len(a)))
    assert np.array_equal(g['ts'],a[i,0]) and np.array_equal(g['indices'],a[i,2])
    assert np.array_equal(np.repeat(np.arange(len(g['indptr'])-1),np.diff(g['indptr'])),a[i,1])
    assert ((np.diff(g['ts'])>=0)|(np.diff(a[i,1])>0)).all()
    ns['g']=g
    ns['node_feats']=None
    ns['edge_feats']=F.one_hot(torch.tensor(a[:,3],dtype=torch.long),num_classes=14)
    return g

def compare_workers(ns,g,a):
    """Real single-root calls in order with the published setting and with one worker."""
    samples=a[np.linspace(test_start(a),len(a)-1,128,dtype=int)]
    answers=[]
    for nw in [32,1]:
        ns['workers']=nw
        s,_=ns['get_parallel_sampler'](g,50)
        s.reset()
        results=[]
        for t,u,v,_ in samples:
            for node in (u,v):
                s.sample([node],[np.float32(t)])
                obj=s.get_ret()[0]; results.append((obj.eid().tobytes(),obj.ts().tobytes()))
        answers.append(results)
    assert answers[0]==answers[1] and any(y[0] for y in answers[0])
    assert ns['workers']==1
    print('matched worker calls',len(answers[0]),flush=True)

def batch_feed(ns,batch,negative,start,split='test'):
    assert split in ('val','test')
    b=len(batch)
    m=negative.shape[1]
    df=pd.DataFrame(batch.astype('i8'),columns=['time','src','dst','label'],index=np.arange(start,start+b))
    args=SimpleNamespace(test_mask=np.ones(len(df),dtype=bool),val_mask=np.ones(len(df),dtype=bool),batch_size=600,use_cached_subgraph=True,
        use_graph_structure=True,predict_class=False,device=torch.device('cpu'),max_edges=50,
        num_neighbors=50,sampled_num_hops=1,data='thgl-software')
    ns.update(df=df,args=args)
    typ=ns['THGNegativeEdgeSampler']
    real=typ.__new__(typ)
    real.eval_set={split:{(t,u,r):n for (t,u,v,r),n in zip(batch,negative)}}
    return args,df,real


def sample(ns,batch,negative,start,aligned,split='test'):
    b,m=negative.shape
    args,df,real=batch_feed(ns,batch,negative,start,split)
    class Feed:
        def query_batch(self,*args,**kw):
            raw=np.array(real.query_batch(*args,**kw))
            assert np.array_equal(raw,negative)
            return list(raw.T) if aligned else list(raw)
    data=ns['pre_compute_subgraphs'](args,ns['g'],df,'test' if split=='test' else 'valid',negative_sampler=Feed(),split_mode=split)
    rows=data[0][0]
    assert len(data[0])==1 and len(rows)==(2+m)*b
    roots=np.fromiter((z['root_node'] for z in rows),dtype='i4')
    times=np.fromiter((z['root_time'] for z in rows),dtype='f4')
    ideal=np.r_[batch[:,1],batch[:,2],(negative.T if aligned else negative).ravel()]
    assert np.array_equal(roots,ideal)
    assert np.array_equal(times,np.tile(batch[:,0],m+2).astype('f4'))
    size=np.fromiter((z['num_edges'] for z in rows),dtype='i4')
    assert size.max(initial=0)<=50
    width=m if aligned else 20
    inputs,other,_=ns['get_inputs_for_ind'](data,'test' if split=='test' else 'tgb-val',width,width,None,ns['edge_feats'],df,0,0,args)
    assert other is None and inputs[2]==len(rows)//(width+2)*(width+2)
    assert inputs[0].shape[0]==inputs[1].numel()==size[:inputs[2]].sum()
    return inputs,size,real

def reduce(ns,pred):
    job=dict(pred=pred,perf_list=[])
    exec(ns['reduce'],ns,job)
    y=pred.detach().numpy().ravel()
    n=len(y)-1
    higher=int(np.sum(y[1:]>y[0])); tied=int(np.sum(y[1:]==y[0]))
    val=float(job['perf_list'][0]); exact=1-(higher/2+tied/3)/n
    assert np.isfinite(y).all() and abs(val-exact)<5e-7
    return dict(column=val,higher=higher,tied=tied,opponents=n,first=float(y[0]),
                digest=hashlib.sha256(y.tobytes()).hexdigest())

def perturb(head,h,w,b,aligned):
    """Change only the cached target representations to first negative representations."""
    j=torch.arange(b)
    copy=h.clone()
    copy[b:2*b]=h[2*b+j*(1 if aligned else 1000)]
    vectors=int((copy!=h).any(1).sum())
    a=torch.cat(head(h,w)).flatten()
    z=torch.cat(head(copy,w)).flatten()
    changed=torch.nonzero(a!=z).flatten()
    groups=len(h)//(w+2)
    if aligned:
        assert groups==b and int(changed.numel())<=vectors and (changed<b).all()
    else:
        assert groups>=2*b and (changed%groups>=b).all() and (changed%groups<2*b).all()
        assert len(changed)<=vectors*(w+1) and a[0]==z[0]
    return a,dict(changed_inputs=vectors,changed_logits=len(changed),first_changed=int(a[0]!=z[0]))

def loaded_refs():
    def get(fname):
        with (HERE.parent/fname).open(encoding='utf8') as f:return list(csv.DictReader(f))
    ev={int(r['start']):float(r['mrr']) for r in get('public_edgebank_software.csv')}
    mem={int(r['start']):(float(r['correct']),float(r['only_bad_reducer']))
         for r in get('baselines_software.csv') if r['score']=='recency_online'}
    return ev,mem

def write(path,rows):
    dst=path.with_suffix('.tmp')
    with dst.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    dst.replace(path)

def eval_released(ns,inputs,hist,start,seed,aligned,b,threads,slice_size=0):
    w=1000 if aligned else 20
    net=network(ns,seed)
    torch.set_num_threads(threads)
    if not slice_size:
        track=[]
        def capture(_m,_x,y):track.append(y)
        hook=net.base_model.register_forward_hook(capture)
        _,pred,_=net(inputs,w,None)
        hook.remove()
        h=track.pop()
    else:
        edge,dt,total,take=inputs
        pieces=[]
        for l in range(0,total,slice_size):
            r=min(total,l+slice_size)
            i,j=torch.searchsorted(take,torch.tensor([50*l,50*r])).tolist()
            pieces.append(net.base_model(edge[i:j],dt[i:j],r-l,take[i:j]-50*l))
        h=torch.cat(pieces)
        pred=torch.cat(net.edge_predictor(h,w))
    probes=reduce(ns,pred)
    v,diag=perturb(net.edge_predictor,h,w,b,aligned)
    assert torch.equal(v,pred.flatten())
    mode='aligned' if aligned else 'released'
    row=dict(start=start,n=b,seed=seed,mode=mode,encode_chunk=slice_size,
             slots=inputs[2],roots=len(hist),empty=int((hist==0).sum()),
             sampler_edges=int(hist.sum()),**probes,**diag)
    if aligned:
        y=pred.numpy().reshape(w+1,b).T
        empty=hist.reshape(w+2,b).T[:,1:]==0
        peers=empty[:,1:]&empty[:,0,None]
        broken=((y[:,1:]!=y[:,0,None])&peers).sum(1)
        ranks=reciprocal(y)
        cap=2/(2+peers.sum(1))
        val=float(ns['evaluator'].eval(dict(y_pred_pos=y[:,0],y_pred_neg=y[:,1:],eval_metric=['mrr']))['mrr'])
        assert abs(val-ranks.mean())<5e-7
        row.update(mrr=val,cap=float(cap.mean()),peers=int(peers.sum()),
                   unequal=int(broken.sum()),above=int((ranks>cap).sum()))
        info=np.column_stack((ranks,cap,broken,diagnostics(net,h,hist,b,y)))
    else:
        row.update(mrr='',cap='',peers='',unequal='',above='')
        info=None
    return row,info

def controlled(ns,g,batch,neg,start,seed,threads):
    torch.set_num_threads(threads)
    net=network(ns,seed)
    empty=net.base_model(g.eye[:0],g.eye.new_empty((0,)),1,g.offsets[:0])
    y,ties,_=evalbatch(net,g,batch,neg,empty,deepcopy(net.edge_predictor).double())
    raw=reduce(ns,torch.from_numpy(y.T.ravel()[:,None]))
    rank=reciprocal(y); cap=2/(2+ties)
    assert np.all(rank<=cap)
    return dict(start=start,n=len(batch),seed=seed,mode='strict',encode_chunk=4096,
                slots=(neg.shape[1]+2)*len(batch),roots=(neg.shape[1]+2)*len(batch),
                empty='',sampler_edges='',**raw,changed_inputs='',changed_logits='',first_changed='',
                mrr=float(rank.mean()),cap=float(cap.mean()),peers=int(ties.sum()),unequal=0,above=0),np.stack(
                    [rank,cap,np.zeros_like(rank)],axis=-1)

@torch.inference_mode()
def run(cache,out,indices,threads,chunk):
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    ns,base=context(cache)
    a=edges(cache,TAG);neg=candidates(cache,TAG,a)
    lo=test_start(a);end=np.searchsorted(a[:,0],np.quantile(a[:,0],.70),side='right')
    all_blocks=list(intervals(lo,len(a),600))
    full=[(int(l),int(r)) for l,r in all_blocks if r-l==600]
    positions=np.arange(16)*(len(full)-1)//15
    picks=[full[j] for j in positions]+[tuple(map(int,all_blocks[-1]))]
    print('selected',picks,flush=True)
    setup(cache,ns,base,a)
    compare_workers(ns,ns['g'],a)
    strict=Histories(a,end,torch.device('cpu'),0)
    bank,rec=loaded_refs()
    for n in indices:
        t=time.monotonic();l,r=picks[n];b=r-l;batch=a[l:r];ng=neg[l-lo:r-lo]
        print('index',n,l,r,time.ctime(),flush=True)
        target=out/f'sampled_{n:02d}.csv'
        data={};rows=[]
        for aligned in [False,True]:
            inputs,size,feed=sample(ns,batch,ng,l,aligned)
            print('sampled',aligned,inputs[2],size.sum(),time.monotonic()-t,flush=True)
            for seed in SEEDS:
                row,z=eval_released(ns,inputs,size,l,seed,aligned,b,threads,chunk if b==600 else 0)
                if z is not None:data['aligned_'+str(seed)]=z
                if b==6 and not aligned:
                    rerun=ns['test'](None,None,network(ns,seed),feed,'test')
                    assert float(rerun[0])==row['column'] and len(rerun[-1])==1
                print(seed,row['mode'],row['column'],row['mrr'],time.monotonic()-t,flush=True)
                rows.append(row)
            del inputs,size,feed
            gc.collect()
        for seed in SEEDS:
            row,arr=controlled(ns,strict,batch,ng,l,seed,threads)
            print(seed,'strict',row['column'],row['mrr'],time.monotonic()-t,flush=True)
            data['strict_'+str(seed)]=arr
            rows.append(row)
        for row in rows:
            row.update(edgebank=bank[l],recency=rec[l][0],recency_column=rec[l][1])
        write(target,rows)
        np.savez_compressed(out/f'sampled_{n:02d}.npz',**data)
        print('complete',n,'elapsed',time.monotonic()-t,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=Path.cwd())
    ap.add_argument('--indices',type=int,nargs='+',default=[16]+list(range(16)))
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--chunk',type=int,default=0)
    a=ap.parse_args()
    if not __debug__:raise RuntimeError('require assertions')
    if any(not 0<=i<=16 for i in a.indices):raise ValueError('index outside protocol')
    cache=a.cache.resolve(); out=a.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=cache) as td,contextlib.chdir(td):
        run(cache,out,a.indices,a.threads,a.chunk)

if __name__=='__main__':main()
